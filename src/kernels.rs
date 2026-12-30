//! Low-level numeric kernels with runtime CPU feature dispatch.

use crate::quant;
use rayon::prelude::*;
use std::sync::OnceLock;

pub type DotFn = fn(&[f32], &[f32]) -> f32;
pub type DequantFn = fn(u32, &[u8], &mut [f32]);
pub type AxpyFn = fn(&mut [f32], &[f32], f32);

static DOT_FN: OnceLock<DotFn> = OnceLock::new();
static DEQUANT_FN: OnceLock<DequantFn> = OnceLock::new();
static AXPY_FN: OnceLock<AxpyFn> = OnceLock::new();

/// Avoid CPU floating-point assists for tiny attention probabilities. Values
/// below the normal f32 range are insignificant for inference but can make
/// SIMD multiplication orders of magnitude slower. MXCSR is per-thread.
pub fn configure_compute_thread() {
    #[cfg(target_arch = "x86_64")]
    #[allow(deprecated)]
    unsafe {
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        // SAFETY: SSE2/MXCSR are part of the x86_64 baseline. Preserve rounding
        // and exception masks, setting only flush-to-zero/denormals-are-zero.
        _mm_setcsr(_mm_getcsr() | 0x8040);
    }
}

pub fn dot_fn() -> DotFn {
    *DOT_FN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return dot_avx2_safe;
            }
        }
        dot_scalar
    })
}

pub fn dequant_fn() -> DequantFn {
    *DEQUANT_FN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
                && std::is_x86_feature_detected!("f16c")
            {
                return dequant_avx2_safe;
            }
        }
        quant::dequant_block_scalar
    })
}

pub fn axpy_fn() -> AxpyFn {
    *AXPY_FN.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return axpy_avx2_safe;
            }
        }
        axpy_scalar
    })
}

pub fn axpy_scalar(acc: &mut [f32], x: &[f32], weight: f32) {
    let n = acc.len().min(x.len());
    for i in 0..n {
        acc[i] += weight * x[i];
    }
}

/// Fast quantized matrix multiplication for the common GGUF block formats.
///
/// `weight` is row-major with `rows` rows of `cols` elements stored in the
/// normal GGML blocked layout. Returns `None` when the CPU or quantization
/// type is not covered by the optimized AVX2/FMA/F16C kernels; callers then
/// use the generic scalar/dequant fallback.
///
/// For a single input vector the kernel fuses dequantization into the dot
/// product to avoid materializing f32 rows. For multi-token batches (prefill)
/// each weight block is dequantized once and reused across all input vectors.
pub fn quant_matmul(
    ty: u32,
    weight: &[u8],
    rows: usize,
    cols: usize,
    xs: &[&[f32]],
) -> Option<Vec<Vec<f32>>> {
    if xs.is_empty() || xs.iter().any(|x| x.len() != cols) {
        return None;
    }
    let supported = match ty {
        quant::GGML_TYPE_Q8_0 => cols % 32 == 0,
        quant::GGML_TYPE_Q4_K | quant::GGML_TYPE_Q6_K => cols % 256 == 0,
        _ => false,
    };
    // Qwen3.5 mixed quants use Q5_K for DeltaNet projections. Reuse the
    // panel GEMM path even though their dequantizer is currently scalar.
    let prefill_supported = supported || (ty == quant::GGML_TYPE_Q5_K && cols % 256 == 0);
    if prefill_supported && xs.len() >= 8 {
        return Some(quant_prefill_gemm(ty, weight, rows, cols, xs));
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            if supported {
                return Some(unsafe { avx2::quant_matmul(ty, weight, rows, cols, xs) });
            }
        }
    }
    let _ = (ty, weight, rows, cols, xs);
    None
}

/// Checked strided f32 GEMM. The Rust microkernel selects CPU features at
/// runtime; parallelism stays in our rayon pool (no nested BLAS thread pool).
pub fn gemm(
    shape: [usize; 3],
    alpha: f32,
    a: &[f32],
    a_stride: [usize; 2],
    b: &[f32],
    b_stride: [usize; 2],
    out: &mut [f32],
) {
    let [m, k, n] = shape;
    assert_eq!(out.len(), m.checked_mul(n).expect("matrix size overflow"));
    if m == 0 || n == 0 || k == 0 {
        out.fill(0.0);
        return;
    }
    let check = |data: &[f32], rows: usize, cols: usize, stride: [usize; 2]| {
        let last = (rows - 1)
            .checked_mul(stride[0])
            .and_then(|r| {
                (cols - 1)
                    .checked_mul(stride[1])
                    .and_then(|c| r.checked_add(c))
            })
            .expect("matrix stride overflow");
        assert!(last < data.len(), "matrix view exceeds storage");
        assert!(stride.iter().all(|&s| s <= isize::MAX as usize));
    };
    check(a, m, k, a_stride);
    check(b, k, n, b_stride);
    // SAFETY: input extents are checked above. Output is a separate, exclusive
    // row-major slice of exactly m*n elements with non-overlapping rows.
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            alpha,
            a.as_ptr(),
            a_stride[0] as isize,
            a_stride[1] as isize,
            b.as_ptr(),
            b_stride[0] as isize,
            b_stride[1] as isize,
            0.0,
            out.as_mut_ptr(),
            n as isize,
            1,
        );
    }
}

fn quant_prefill_gemm(
    ty: u32,
    weight: &[u8],
    rows: usize,
    cols: usize,
    xs: &[&[f32]],
) -> Vec<Vec<f32>> {
    let (be, bb) = quant::block_info(ty).unwrap();
    let row_bytes = cols / be * bb;
    assert_eq!(weight.len(), rows * row_bytes);
    let batch = xs.len();
    let activations: Vec<f32> = xs.iter().flat_map(|x| x.iter().copied()).collect();
    let dequant = dequant_fn();
    let mut flat = vec![0.0; rows * batch];
    let panel_rows = (rows.div_ceil(rayon::current_num_threads()).div_ceil(64) * 64).clamp(64, 256);
    flat.par_chunks_mut(panel_rows * batch)
        .enumerate()
        .for_each_init(Vec::new, |panel: &mut Vec<f32>, (ci, out)| {
            let nr = out.len() / batch;
            panel.resize(nr * cols, 0.0);
            let src = &weight[ci * panel_rows * row_bytes..][..nr * row_bytes];
            for (block, dst) in src.chunks_exact(bb).zip(panel.chunks_exact_mut(be)) {
                dequant(ty, block, dst);
            }
            // C = dequantized_weight_panel * activations^T.
            gemm(
                [nr, cols, batch],
                1.0,
                panel,
                [cols, 1],
                &activations,
                [1, cols],
                out,
            );
        });
    let mut result = vec![vec![0.0; rows]; batch];
    for r in 0..rows {
        for b in 0..batch {
            result[b][r] = flat[r * batch + b];
        }
    }
    result
}

pub fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0f32; 8];
    let n = a.len().min(b.len());
    let chunks = n / 8;
    for c in 0..chunks {
        let base = c * 8;
        for k in 0..8 {
            acc[k] += a[base + k] * b[base + k];
        }
    }
    let mut sum: f32 = acc.iter().sum();
    for i in chunks * 8..n {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 16)),
                _mm256_loadu_ps(bp.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 24)),
                _mm256_loadu_ps(bp.add(i + 24)),
                acc3,
            );
            i += 32;
        }
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            i += 8;
        }
        let sumv = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut sum = hsum256(sumv);
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub unsafe fn hsum256(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s);
        let sums = _mm_add_ps(s, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let sums = _mm_add_ss(sums, shuf2);
        _mm_cvtss_f32(sums)
    }

    #[inline]
    #[target_feature(enable = "f16c")]
    pub unsafe fn f16_ptr(src: *const u8) -> f32 {
        let bits = (src as *const u16).read_unaligned();
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
    }

    /// Store 16 unsigned 16-bit lanes as f32: lane * scale - mins.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn store16_u16(vals: __m256i, scale: __m256, mins: __m256, dst: *mut f32) {
        let lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(vals));
        let hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(vals, 1));
        let flo = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(lo), scale), mins);
        let fhi = _mm256_sub_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(hi), scale), mins);
        _mm256_storeu_ps(dst, flo);
        _mm256_storeu_ps(dst.add(8), fhi);
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dequant_q8_0_ptr(src: *const u8, dst: *mut f32) {
        let d = _mm256_set1_ps(f16_ptr(src));
        let qs = src.add(2) as *const i8;
        for chunk in 0..4 {
            let bytes = _mm_loadl_epi64(qs.add(chunk * 8) as *const __m128i);
            let i32s = _mm256_cvtepi8_epi32(bytes);
            let floats = _mm256_cvtepi32_ps(i32s);
            _mm256_storeu_ps(dst.add(chunk * 8), _mm256_mul_ps(floats, d));
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dequant_q4_k_ptr(src: *const u8, dst: *mut f32) {
        let d = f16_ptr(src);
        let dmin = f16_ptr(src.add(2));
        let scales = std::slice::from_raw_parts(src.add(4), 12);
        let qs = src.add(16);
        let mask = _mm256_set1_epi16(0x0F);
        for chunk in 0..4usize {
            let is = chunk * 2;
            let (sc1, m1) = quant::get_scale_min_k4(is, scales);
            let (sc2, m2) = quant::get_scale_min_k4(is + 1, scales);
            let dv1 = _mm256_set1_ps(d * sc1 as f32);
            let mv1 = _mm256_set1_ps(dmin * m1 as f32);
            let dv2 = _mm256_set1_ps(d * sc2 as f32);
            let mv2 = _mm256_set1_ps(dmin * m2 as f32);
            let qptr = qs.add(chunk * 32);
            let out = dst.add(chunk * 64);
            for half in 0..2usize {
                let raw = _mm_loadu_si128(qptr.add(half * 16) as *const __m128i);
                let wide = _mm256_cvtepu8_epi16(raw);
                let lo = _mm256_and_si256(wide, mask);
                let hi = _mm256_srli_epi16(wide, 4);
                store16_u16(lo, dv1, mv1, out.add(half * 16));
                store16_u16(hi, dv2, mv2, out.add(32 + half * 16));
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dequant_q6_k_ptr(src: *const u8, dst: *mut f32) {
        let d = f16_ptr(src.add(208));
        let ql = src;
        let qh = src.add(128);
        let sc = src.add(192) as *const i8;
        let mask4 = _mm256_set1_epi32(0x0F);
        let mask2 = _mm256_set1_epi32(0x03);
        let c32 = _mm256_set1_epi32(32);
        for half in 0..2usize {
            let y = half * 128;
            for l in (0..32usize).step_by(8) {
                let is = l / 16;
                let ql0b = _mm_loadl_epi64(ql.add(half * 64 + l) as *const __m128i);
                let ql1b = _mm_loadl_epi64(ql.add(half * 64 + l + 32) as *const __m128i);
                let qhb = _mm_loadl_epi64(qh.add(half * 32 + l) as *const __m128i);
                let ql0 = _mm256_cvtepu8_epi32(ql0b);
                let ql1 = _mm256_cvtepu8_epi32(ql1b);
                let qh32 = _mm256_cvtepu8_epi32(qhb);

                let q1i = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(ql0, mask4),
                        _mm256_slli_epi32(_mm256_and_si256(qh32, mask2), 4),
                    ),
                    c32,
                );
                let q2i = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(ql1, mask4),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh32, 2), mask2), 4),
                    ),
                    c32,
                );
                let q3i = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi32(ql0, 4), mask4),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh32, 4), mask2), 4),
                    ),
                    c32,
                );
                let q4i = _mm256_sub_epi32(
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi32(ql1, 4), mask4),
                        _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh32, 6), mask2), 4),
                    ),
                    c32,
                );

                let s0 = _mm256_set1_ps(d * *sc.add(half * 8 + is) as f32);
                let s1 = _mm256_set1_ps(d * *sc.add(half * 8 + is + 2) as f32);
                let s2 = _mm256_set1_ps(d * *sc.add(half * 8 + is + 4) as f32);
                let s3 = _mm256_set1_ps(d * *sc.add(half * 8 + is + 6) as f32);
                _mm256_storeu_ps(dst.add(y + l), _mm256_mul_ps(_mm256_cvtepi32_ps(q1i), s0));
                _mm256_storeu_ps(
                    dst.add(y + l + 32),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q2i), s1),
                );
                _mm256_storeu_ps(
                    dst.add(y + l + 64),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q3i), s2),
                );
                _mm256_storeu_ps(
                    dst.add(y + l + 96),
                    _mm256_mul_ps(_mm256_cvtepi32_ps(q4i), s3),
                );
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dequant_avx2(ty: u32, src: &[u8], dst: &mut [f32]) {
        match ty {
            quant::GGML_TYPE_Q8_0 => dequant_q8_0_ptr(src.as_ptr(), dst.as_mut_ptr()),
            quant::GGML_TYPE_Q4_K => dequant_q4_k_ptr(src.as_ptr(), dst.as_mut_ptr()),
            quant::GGML_TYPE_Q6_K => dequant_q6_k_ptr(src.as_ptr(), dst.as_mut_ptr()),
            _ => quant::dequant_block_scalar(ty, src, dst),
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q8_0_row(src: *const u8, xp: *const f32, blocks: usize) -> f32 {
        let mut total = 0.0f32;
        for blk in 0..blocks {
            let b = src.add(blk * 34);
            let d = f16_ptr(b);
            let qs = b.add(2) as *const i8;
            let xb = xp.add(blk * 32);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let q0 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(qs as *const __m128i));
            let q1 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(8) as *const __m128i));
            let q2 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(16) as *const __m128i));
            let q3 = _mm256_cvtepi8_epi32(_mm_loadl_epi64(qs.add(24) as *const __m128i));
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q0), _mm256_loadu_ps(xb), a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q1), _mm256_loadu_ps(xb.add(8)), a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q2), _mm256_loadu_ps(xb.add(16)), a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q3), _mm256_loadu_ps(xb.add(24)), a3);
            let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            total += hsum256(s) * d;
        }
        total
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q4_k_row(src: *const u8, xp: *const f32, sums: *const f32, blocks: usize) -> f32 {
        let mut total = 0.0f32;
        let mask = _mm256_set1_epi32(0x0F);
        for blk in 0..blocks {
            let b = src.add(blk * 144);
            let d = f16_ptr(b);
            let dmin = f16_ptr(b.add(2));
            let scales = std::slice::from_raw_parts(b.add(4), 12);
            let qs = b.add(16);
            let xb = xp.add(blk * 256);
            let sb = sums.add(blk * 8);
            for chunk in 0..4usize {
                let (sc1, m1) = quant::get_scale_min_k4(chunk * 2, scales);
                let (sc2, m2) = quant::get_scale_min_k4(chunk * 2 + 1, scales);
                let dv1 = d * sc1 as f32;
                let mv1 = dmin * m1 as f32;
                let dv2 = d * sc2 as f32;
                let mv2 = dmin * m2 as f32;
                let qptr = qs.add(chunk * 32);
                let xlo = xb.add(chunk * 64);
                let xhi = xlo.add(32);
                let mut acc_lo = _mm256_setzero_ps();
                let mut acc_hi = _mm256_setzero_ps();
                for j in 0..4usize {
                    let raw = _mm_loadl_epi64(qptr.add(j * 8) as *const __m128i);
                    let qi = _mm256_cvtepu8_epi32(raw);
                    let lo = _mm256_and_si256(qi, mask);
                    let hi = _mm256_srli_epi32(qi, 4);
                    let xlv = _mm256_loadu_ps(xlo.add(j * 8));
                    let xhv = _mm256_loadu_ps(xhi.add(j * 8));
                    acc_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(lo), xlv, acc_lo);
                    acc_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(hi), xhv, acc_hi);
                }
                let sum_lo = hsum256(acc_lo);
                let sum_hi = hsum256(acc_hi);
                total += dv1 * sum_lo - mv1 * *sb.add(chunk * 2);
                total += dv2 * sum_hi - mv2 * *sb.add(chunk * 2 + 1);
            }
        }
        total
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dot_q6_k_row(src: *const u8, xp: *const f32, blocks: usize) -> f32 {
        let mut total = 0.0f32;
        let mask4 = _mm256_set1_epi32(0x0F);
        let mask2 = _mm256_set1_epi32(0x03);
        let c32 = _mm256_set1_epi32(32);
        for blk in 0..blocks {
            let b = src.add(blk * 210);
            let d = f16_ptr(b.add(208));
            let ql = b;
            let qh = b.add(128);
            let sc = b.add(192) as *const i8;
            let xb = xp.add(blk * 256);
            let mut acc = _mm256_setzero_ps();
            for half in 0..2usize {
                let y = half * 128;
                for l in (0..32usize).step_by(8) {
                    let is = l / 16;
                    let ql0b = _mm_loadl_epi64(ql.add(half * 64 + l) as *const __m128i);
                    let ql1b = _mm_loadl_epi64(ql.add(half * 64 + l + 32) as *const __m128i);
                    let qhb = _mm_loadl_epi64(qh.add(half * 32 + l) as *const __m128i);
                    let ql0 = _mm256_cvtepu8_epi32(ql0b);
                    let ql1 = _mm256_cvtepu8_epi32(ql1b);
                    let qh32 = _mm256_cvtepu8_epi32(qhb);

                    let q1i = _mm256_sub_epi32(
                        _mm256_or_si256(
                            _mm256_and_si256(ql0, mask4),
                            _mm256_slli_epi32(_mm256_and_si256(qh32, mask2), 4),
                        ),
                        c32,
                    );
                    let q2i = _mm256_sub_epi32(
                        _mm256_or_si256(
                            _mm256_and_si256(ql1, mask4),
                            _mm256_slli_epi32(
                                _mm256_and_si256(_mm256_srli_epi32(qh32, 2), mask2),
                                4,
                            ),
                        ),
                        c32,
                    );
                    let q3i = _mm256_sub_epi32(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi32(ql0, 4), mask4),
                            _mm256_slli_epi32(
                                _mm256_and_si256(_mm256_srli_epi32(qh32, 4), mask2),
                                4,
                            ),
                        ),
                        c32,
                    );
                    let q4i = _mm256_sub_epi32(
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi32(ql1, 4), mask4),
                            _mm256_slli_epi32(
                                _mm256_and_si256(_mm256_srli_epi32(qh32, 6), mask2),
                                4,
                            ),
                        ),
                        c32,
                    );
                    let s0 = _mm256_set1_ps(*sc.add(half * 8 + is) as f32);
                    let s1 = _mm256_set1_ps(*sc.add(half * 8 + is + 2) as f32);
                    let s2 = _mm256_set1_ps(*sc.add(half * 8 + is + 4) as f32);
                    let s3 = _mm256_set1_ps(*sc.add(half * 8 + is + 6) as f32);
                    acc = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(q1i), s0),
                        _mm256_loadu_ps(xb.add(y + l)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(q2i), s1),
                        _mm256_loadu_ps(xb.add(y + l + 32)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(q3i), s2),
                        _mm256_loadu_ps(xb.add(y + l + 64)),
                        acc,
                    );
                    acc = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_cvtepi32_ps(q4i), s3),
                        _mm256_loadu_ps(xb.add(y + l + 96)),
                        acc,
                    );
                }
            }
            total += hsum256(acc) * d;
        }
        total
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn rows_q8_0(
        weight: &[u8],
        row_bytes: usize,
        x: &[f32],
        _sums: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let blocks = x.len() / 32;
        let xp = x.as_ptr();
        for (r, slot) in out.iter_mut().enumerate() {
            let row = weight.as_ptr().add(r * row_bytes);
            *slot = dot_q8_0_row(row, xp, blocks);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn rows_q4_k(
        weight: &[u8],
        row_bytes: usize,
        x: &[f32],
        sums: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let blocks = x.len() / 256;
        let xp = x.as_ptr();
        let sp = sums.unwrap().as_ptr();
        for (r, slot) in out.iter_mut().enumerate() {
            let row = weight.as_ptr().add(r * row_bytes);
            *slot = dot_q4_k_row(row, xp, sp, blocks);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn rows_q6_k(
        weight: &[u8],
        row_bytes: usize,
        x: &[f32],
        _sums: Option<&[f32]>,
        out: &mut [f32],
    ) {
        let blocks = x.len() / 256;
        let xp = x.as_ptr();
        for (r, slot) in out.iter_mut().enumerate() {
            let row = weight.as_ptr().add(r * row_bytes);
            *slot = dot_q6_k_row(row, xp, blocks);
        }
    }

    macro_rules! dot_block {
        ($buf:expr, $xp:expr, $n:expr) => {{
            let bp = $buf as *const f32;
            let xp = $xp as *const f32;
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i < $n {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(bp.add(i)), _mm256_loadu_ps(xp.add(i)), a0);
                a1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(bp.add(i + 8)),
                    _mm256_loadu_ps(xp.add(i + 8)),
                    a1,
                );
                a2 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(bp.add(i + 16)),
                    _mm256_loadu_ps(xp.add(i + 16)),
                    a2,
                );
                a3 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(bp.add(i + 24)),
                    _mm256_loadu_ps(xp.add(i + 24)),
                    a3,
                );
                i += 32;
            }
            let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
            hsum256(s)
        }};
    }

    macro_rules! fma_row8 {
        ($acc:ident, $r:expr, $x:expr, $off:expr, $be:expr, $wp:expr) => {
            $acc = _mm256_fmadd_ps(_mm256_loadu_ps($wp.add($r * $be + $off)), $x, $acc);
        };
    }

    /// Batched matmul with an 8-row register tile. For each 256-element (or
    /// 32-element for Q8_0) block we dequantize eight weight rows into a small
    /// L1 buffer, then reuse each activation block across all eight rows. This
    /// cuts activation loads by 8x and reduces L1/L2 pressure during prefill.
    macro_rules! batch_rows {
        ($name:ident, $block_bytes:expr, $block_elems:expr, $dequant:ident) => {
            #[target_feature(enable = "avx2,fma,f16c")]
            pub unsafe fn $name(weight: &[u8], row_bytes: usize, xs: &[&[f32]], out: &mut [f32]) {
                let batch = xs.len();
                let rows = out.len() / batch;
                let blocks = xs[0].len() / $block_elems;
                let xptrs: Vec<*const f32> = xs.iter().map(|x| x.as_ptr()).collect();
                let wp = weight.as_ptr();
                let mut wbuf = [0f32; 8 * $block_elems];
                let wbuf_ptr = wbuf.as_mut_ptr();

                let mut r0 = 0usize;
                while r0 + 8 <= rows {
                    for blk in 0..blocks {
                        for r in 0..8usize {
                            let row = wp.add((r0 + r) * row_bytes + blk * $block_bytes);
                            $dequant(row, wbuf_ptr.add(r * $block_elems));
                        }
                        let out_base = out.as_mut_ptr().add(r0 * batch);
                        for b in 0..batch {
                            let xb = xptrs[b].add(blk * $block_elems);
                            let mut acc0 = _mm256_setzero_ps();
                            let mut acc1 = _mm256_setzero_ps();
                            let mut acc2 = _mm256_setzero_ps();
                            let mut acc3 = _mm256_setzero_ps();
                            let mut acc4 = _mm256_setzero_ps();
                            let mut acc5 = _mm256_setzero_ps();
                            let mut acc6 = _mm256_setzero_ps();
                            let mut acc7 = _mm256_setzero_ps();
                            let mut i = 0usize;
                            while i < $block_elems {
                                let x0 = _mm256_loadu_ps(xb.add(i));
                                fma_row8!(acc0, 0, x0, i, $block_elems, wbuf_ptr);
                                fma_row8!(acc1, 1, x0, i, $block_elems, wbuf_ptr);
                                fma_row8!(acc2, 2, x0, i, $block_elems, wbuf_ptr);
                                fma_row8!(acc3, 3, x0, i, $block_elems, wbuf_ptr);
                                fma_row8!(acc4, 4, x0, i, $block_elems, wbuf_ptr);
                                fma_row8!(acc5, 5, x0, i, $block_elems, wbuf_ptr);
                                fma_row8!(acc6, 6, x0, i, $block_elems, wbuf_ptr);
                                fma_row8!(acc7, 7, x0, i, $block_elems, wbuf_ptr);
                                let x1 = _mm256_loadu_ps(xb.add(i + 8));
                                fma_row8!(acc0, 0, x1, i + 8, $block_elems, wbuf_ptr);
                                fma_row8!(acc1, 1, x1, i + 8, $block_elems, wbuf_ptr);
                                fma_row8!(acc2, 2, x1, i + 8, $block_elems, wbuf_ptr);
                                fma_row8!(acc3, 3, x1, i + 8, $block_elems, wbuf_ptr);
                                fma_row8!(acc4, 4, x1, i + 8, $block_elems, wbuf_ptr);
                                fma_row8!(acc5, 5, x1, i + 8, $block_elems, wbuf_ptr);
                                fma_row8!(acc6, 6, x1, i + 8, $block_elems, wbuf_ptr);
                                fma_row8!(acc7, 7, x1, i + 8, $block_elems, wbuf_ptr);
                                i += 16;
                            }
                            let dst = out_base.add(b);
                            *dst.add(0 * batch) += hsum256(acc0);
                            *dst.add(1 * batch) += hsum256(acc1);
                            *dst.add(2 * batch) += hsum256(acc2);
                            *dst.add(3 * batch) += hsum256(acc3);
                            *dst.add(4 * batch) += hsum256(acc4);
                            *dst.add(5 * batch) += hsum256(acc5);
                            *dst.add(6 * batch) += hsum256(acc6);
                            *dst.add(7 * batch) += hsum256(acc7);
                        }
                    }
                    r0 += 8;
                }

                // Remaining rows (rows not divisible by 8): scalar-row tiles.
                while r0 < rows {
                    let out_row = out.as_mut_ptr().add(r0 * batch);
                    for blk in 0..blocks {
                        $dequant(wp.add(r0 * row_bytes + blk * $block_bytes), wbuf_ptr);
                        for b in 0..batch {
                            let xb = xptrs[b].add(blk * $block_elems);
                            *out_row.add(b) += dot_block!(wbuf_ptr, xb, $block_elems);
                        }
                    }
                    r0 += 1;
                }
            }
        };
    }

    batch_rows!(rows_batch_q8_0, 34, 32, dequant_q8_0_ptr);
    batch_rows!(rows_batch_q4_k, 144, 256, dequant_q4_k_ptr);
    batch_rows!(rows_batch_q6_k, 210, 256, dequant_q6_k_ptr);

    fn subblock_sums_32(x: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len() / 32);
        for chunk in x.chunks_exact(32) {
            let mut s = 0.0f32;
            for &v in chunk {
                s += v;
            }
            out.push(s);
        }
        out
    }

    #[inline]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_avx2(acc: &mut [f32], x: &[f32], weight: f32) {
        let n = acc.len().min(x.len());
        let ap = acc.as_mut_ptr();
        let xp = x.as_ptr();
        let w = _mm256_set1_ps(weight);
        let mut i = 0usize;
        while i + 32 <= n {
            let a0 = _mm256_loadu_ps(ap.add(i));
            let a1 = _mm256_loadu_ps(ap.add(i + 8));
            let a2 = _mm256_loadu_ps(ap.add(i + 16));
            let a3 = _mm256_loadu_ps(ap.add(i + 24));
            _mm256_storeu_ps(
                ap.add(i),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(xp.add(i)), a0),
            );
            _mm256_storeu_ps(
                ap.add(i + 8),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(xp.add(i + 8)), a1),
            );
            _mm256_storeu_ps(
                ap.add(i + 16),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(xp.add(i + 16)), a2),
            );
            _mm256_storeu_ps(
                ap.add(i + 24),
                _mm256_fmadd_ps(w, _mm256_loadu_ps(xp.add(i + 24)), a3),
            );
            i += 32;
        }
        while i + 8 <= n {
            let a = _mm256_loadu_ps(ap.add(i));
            _mm256_storeu_ps(ap.add(i), _mm256_fmadd_ps(w, _mm256_loadu_ps(xp.add(i)), a));
            i += 8;
        }
        while i < n {
            *ap.add(i) += weight * *xp.add(i);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn quant_matmul(
        ty: u32,
        weight: &[u8],
        rows: usize,
        cols: usize,
        xs: &[&[f32]],
    ) -> Vec<Vec<f32>> {
        let (be, bb) = quant::block_info(ty).unwrap();
        let row_bytes = cols / be * bb;
        assert_eq!(
            weight.len(),
            rows * row_bytes,
            "quantized weight size mismatch"
        );
        let threads = rayon::current_num_threads().max(1);
        let target_tasks = (threads * 2).max(1);
        let raw_chunk = rows.div_ceil(target_tasks).max(1);
        let chunk_rows = raw_chunk.div_ceil(8) * 8;
        let batch = xs.len();

        if batch == 1 {
            let x = xs[0];
            let sums = if ty == quant::GGML_TYPE_Q4_K {
                Some(subblock_sums_32(x))
            } else {
                None
            };
            type RowFn = unsafe fn(&[u8], usize, &[f32], Option<&[f32]>, &mut [f32]);
            let row_fn: RowFn = match ty {
                quant::GGML_TYPE_Q8_0 => rows_q8_0,
                quant::GGML_TYPE_Q4_K => rows_q4_k,
                quant::GGML_TYPE_Q6_K => rows_q6_k,
                _ => unreachable!(),
            };
            let mut out = vec![0f32; rows];
            out.par_chunks_mut(chunk_rows)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let start = ci * chunk_rows;
                    let bytes = &weight[start * row_bytes..(start + chunk.len()) * row_bytes];
                    unsafe {
                        row_fn(bytes, row_bytes, x, sums.as_deref(), chunk);
                    }
                });
            return vec![out];
        }

        type BatchFn = unsafe fn(&[u8], usize, &[&[f32]], &mut [f32]);
        let batch_fn: BatchFn = match ty {
            quant::GGML_TYPE_Q8_0 => rows_batch_q8_0,
            quant::GGML_TYPE_Q4_K => rows_batch_q4_k,
            quant::GGML_TYPE_Q6_K => rows_batch_q6_k,
            _ => unreachable!(),
        };
        let mut out = vec![0f32; rows * batch];
        out.par_chunks_mut(chunk_rows * batch)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let rows_in_chunk = chunk.len() / batch;
                let start = ci * chunk_rows;
                let bytes = &weight[start * row_bytes..(start + rows_in_chunk) * row_bytes];
                unsafe {
                    batch_fn(bytes, row_bytes, xs, chunk);
                }
            });
        let mut res = vec![vec![0f32; rows]; batch];
        for r in 0..rows {
            let base = r * batch;
            for b in 0..batch {
                res[b][r] = out[base + b];
            }
        }
        res
    }
}

#[cfg(target_arch = "x86_64")]
fn dot_avx2_safe(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: selected only after runtime AVX2+FMA detection.
    unsafe { avx2::dot_avx2(a, b) }
}

#[cfg(target_arch = "x86_64")]
fn dequant_avx2_safe(ty: u32, src: &[u8], dst: &mut [f32]) {
    // SAFETY: selected only after runtime AVX2+FMA+F16C detection.
    unsafe { avx2::dequant_avx2(ty, src, dst) }
}

#[cfg(target_arch = "x86_64")]
fn axpy_avx2_safe(acc: &mut [f32], x: &[f32], weight: f32) {
    // SAFETY: selected only after runtime AVX2+FMA detection.
    unsafe { avx2::axpy_avx2(acc, x, weight) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatched_axpy_matches_reference_including_tails() {
        for n in [0, 1, 7, 8, 15, 31, 32, 33, 127, 128, 131] {
            for weight in [-2.5, 0.0, 0.03125, 1.0] {
                let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.1).sin()).collect();
                let mut actual: Vec<f32> = (0..n + 1).map(|i| (i as f32 * 0.3).cos()).collect();
                let initial = actual.clone();
                axpy_fn()(&mut actual, &x, weight);
                for i in 0..n {
                    let expected = initial[i] as f64 + weight as f64 * x[i] as f64;
                    assert!((actual[i] as f64 - expected).abs() < 1e-6);
                }
                assert_eq!(actual[n], initial[n], "must not write past x's length");
            }
        }
    }

    fn lcg(state: &mut u64) -> u8 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*state >> 33) as u8
    }

    fn block_bytes(ty: u32, state: &mut u64) -> Vec<u8> {
        let (be, bb) = quant::block_info(ty).unwrap();
        assert_eq!(be, 256 * 0 + be);
        let mut b = vec![0u8; bb];
        for x in &mut b {
            *x = lcg(state);
        }
        let d_one = half::f16::from_f32(0.01).to_bits().to_le_bytes();
        match ty {
            quant::GGML_TYPE_Q8_0 => {
                b[..2].copy_from_slice(&half::f16::from_f32(0.02).to_bits().to_le_bytes());
            }
            quant::GGML_TYPE_Q4_K | quant::GGML_TYPE_Q5_K => {
                b[..2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
                b[2..4].copy_from_slice(&half::f16::from_f32(0.005).to_bits().to_le_bytes());
            }
            quant::GGML_TYPE_Q6_K => {
                // Keep Q6 scales within a small signed range.
                for i in 0..16 {
                    b[192 + i] = (b[192 + i] % 11).wrapping_sub(5) as i8 as u8;
                }
                b[208..210].copy_from_slice(&d_one);
            }
            _ => unreachable!(),
        }
        b
    }

    #[test]
    fn fused_quant_matmul_matches_scalar() {
        let types = [
            quant::GGML_TYPE_Q8_0,
            quant::GGML_TYPE_Q4_K,
            quant::GGML_TYPE_Q5_K,
            quant::GGML_TYPE_Q6_K,
        ];
        for ty in types {
            let (be, bb) = quant::block_info(ty).unwrap();
            let cols = 512usize;
            let rows = 67usize;
            let blocks_per_row = cols / be;
            let row_bytes = blocks_per_row * bb;
            let mut state = 0x1234_5678_9abc_def0u64 ^ ty as u64;
            let mut weight = Vec::with_capacity(rows * row_bytes);
            for _ in 0..rows * blocks_per_row {
                weight.extend_from_slice(&block_bytes(ty, &mut state));
            }
            let mut xs_owned: Vec<Vec<f32>> = Vec::new();
            for b in 0..33usize {
                let mut x = Vec::with_capacity(cols);
                for i in 0..cols {
                    let v = ((i as f32 * 0.017 + b as f32 * 0.31).sin()) * 0.9;
                    x.push(v);
                }
                xs_owned.push(x);
            }
            let xs_refs: Vec<&[f32]> = xs_owned.iter().map(|v| v.as_slice()).collect();
            for batch in [1usize, 2, 4, 8, 33] {
                let xs = &xs_refs[..batch];
                if ty == quant::GGML_TYPE_Q5_K && batch < 8 {
                    assert!(quant_matmul(ty, &weight, rows, cols, xs).is_none());
                    continue;
                }
                let fast = quant_matmul(ty, &weight, rows, cols, xs)
                    .expect("AVX2/FMA/F16C kernel available on test host");
                assert_eq!(fast.len(), batch);
                let mut buf = vec![0f32; be];
                let mut worst = 0.0f32;
                for r in 0..rows {
                    let row = &weight[r * row_bytes..(r + 1) * row_bytes];
                    for b in 0..batch {
                        let mut expect = 0.0f32;
                        for blk in 0..blocks_per_row {
                            quant::dequant_block_scalar(
                                ty,
                                &row[blk * bb..(blk + 1) * bb],
                                &mut buf,
                            );
                            let xb = &xs[b][blk * be..(blk + 1) * be];
                            expect += dot_scalar(&buf, xb);
                        }
                        let got = fast[b][r];
                        let err = (got - expect).abs();
                        worst = worst.max(err);
                        let tol = 2e-3 * (1.0 + expect.abs());
                        assert!(
                            err <= tol,
                            "ty={ty} batch={batch} row={r} b={b}: got {got} expect {expect} err {err}"
                        );
                    }
                }
                eprintln!("ty={ty} batch={batch} max_abs_err={worst:e}");
            }
        }
    }
}
