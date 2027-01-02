use half::f16;

// GGML tensor type identifiers.
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_BF16: u32 = 30;

/// Returns (elements per block, bytes per block) for a supported quant type.
pub fn block_info(ty: u32) -> Option<(usize, usize)> {
    match ty {
        GGML_TYPE_F32 => Some((1, 4)),
        GGML_TYPE_F16 | GGML_TYPE_BF16 => Some((1, 2)),
        GGML_TYPE_Q4_0 => Some((32, 18)),
        GGML_TYPE_Q4_1 => Some((32, 20)),
        GGML_TYPE_Q5_0 => Some((32, 22)),
        GGML_TYPE_Q5_1 => Some((32, 24)),
        GGML_TYPE_Q8_0 => Some((32, 34)),
        GGML_TYPE_Q4_K => Some((256, 144)),
        GGML_TYPE_Q5_K => Some((256, 176)),
        GGML_TYPE_Q6_K => Some((256, 210)),
        _ => None,
    }
}

pub fn type_name(ty: u32) -> &'static str {
    match ty {
        GGML_TYPE_F32 => "f32",
        GGML_TYPE_F16 => "f16",
        GGML_TYPE_Q4_0 => "q4_0",
        GGML_TYPE_Q4_1 => "q4_1",
        GGML_TYPE_Q5_0 => "q5_0",
        GGML_TYPE_Q5_1 => "q5_1",
        GGML_TYPE_Q8_0 => "q8_0",
        GGML_TYPE_Q4_K => "q4_K",
        GGML_TYPE_Q5_K => "q5_K",
        GGML_TYPE_Q6_K => "q6_K",
        GGML_TYPE_BF16 => "bf16",
        _ => "unknown",
    }
}

pub fn is_supported(ty: u32) -> bool {
    block_info(ty).is_some()
}

/// Total byte size of a tensor with `nelems` elements.
pub fn tensor_nbytes(ty: u32, nelems: u64) -> Option<u64> {
    let (be, bb) = block_info(ty)?;
    let be = be as u64;
    if nelems % be != 0 {
        return None;
    }
    (nelems / be).checked_mul(bb as u64)
}

#[inline]
fn rd_f16(src: &[u8], off: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([src[off], src[off + 1]])).to_f32()
}

#[inline]
fn rd_u16(src: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([src[off], src[off + 1]])
}

#[inline]
fn rd_u32(src: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
}

/// Reference scalar dequantization of one block into f32 values.
/// `dst` must have room for `block_info(ty).0` elements.
pub fn dequant_block_scalar(ty: u32, src: &[u8], dst: &mut [f32]) {
    match ty {
        GGML_TYPE_F32 => {
            dst[0] = f32::from_bits(rd_u32(src, 0));
        }
        GGML_TYPE_F16 => {
            dst[0] = rd_f16(src, 0);
        }
        GGML_TYPE_BF16 => {
            dst[0] = f32::from_bits((rd_u16(src, 0) as u32) << 16);
        }
        GGML_TYPE_Q4_0 => {
            let d = rd_f16(src, 0);
            let qs = &src[2..18];
            for j in 0..16 {
                let q = qs[j];
                dst[j] = ((q & 0x0F) as i32 - 8) as f32 * d;
                dst[j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
            }
        }
        GGML_TYPE_Q4_1 => {
            let d = rd_f16(src, 0);
            let m = rd_f16(src, 2);
            let qs = &src[4..20];
            for j in 0..16 {
                let q = qs[j];
                dst[j] = (q & 0x0F) as f32 * d + m;
                dst[j + 16] = (q >> 4) as f32 * d + m;
            }
        }
        GGML_TYPE_Q5_0 => {
            let d = rd_f16(src, 0);
            let qh = rd_u32(src, 2);
            let qs = &src[6..22];
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let x0 = ((qs[j] & 0x0F) as u32 | xh0) as i32 - 16;
                let x1 = ((qs[j] >> 4) as u32 | xh1) as i32 - 16;
                dst[j] = x0 as f32 * d;
                dst[j + 16] = x1 as f32 * d;
            }
        }
        GGML_TYPE_Q5_1 => {
            let d = rd_f16(src, 0);
            let m = rd_f16(src, 2);
            let qh = rd_u32(src, 4);
            let qs = &src[8..24];
            for j in 0..16 {
                let xh0 = ((qh >> j) << 4) & 0x10;
                let xh1 = (qh >> (j + 12)) & 0x10;
                let x0 = (qs[j] & 0x0F) as u32 | xh0;
                let x1 = (qs[j] >> 4) as u32 | xh1;
                dst[j] = x0 as f32 * d + m;
                dst[j + 16] = x1 as f32 * d + m;
            }
        }
        GGML_TYPE_Q8_0 => {
            let d = rd_f16(src, 0);
            let qs = &src[2..34];
            for j in 0..32 {
                dst[j] = qs[j] as i8 as f32 * d;
            }
        }
        GGML_TYPE_Q4_K => {
            let d = rd_f16(src, 0);
            let dmin = rd_f16(src, 2);
            let scales = &src[4..16];
            let qs = &src[16..144];
            let mut is = 0usize;
            let mut qoff = 0usize;
            let mut y = 0usize;
            for _chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * sc1 as f32;
                let min1 = dmin * m1 as f32;
                let d2 = d * sc2 as f32;
                let min2 = dmin * m2 as f32;
                let q = &qs[qoff..qoff + 32];
                for l in 0..32 {
                    dst[y + l] = d1 * (q[l] & 0x0F) as f32 - min1;
                }
                for l in 0..32 {
                    dst[y + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                }
                qoff += 32;
                is += 2;
                y += 64;
            }
        }
        GGML_TYPE_Q5_K => {
            let d = rd_f16(src, 0);
            let dmin = rd_f16(src, 2);
            let scales = &src[4..16];
            let qh = &src[16..48];
            let qs = &src[48..176];
            let mut is = 0usize;
            let mut u1: u8 = 1;
            let mut u2: u8 = 2;
            let mut qoff = 0usize;
            let mut y = 0usize;
            for _chunk in 0..4 {
                let (sc1, m1) = get_scale_min_k4(is, scales);
                let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                let d1 = d * sc1 as f32;
                let min1 = dmin * m1 as f32;
                let d2 = d * sc2 as f32;
                let min2 = dmin * m2 as f32;
                let q = &qs[qoff..qoff + 32];
                for l in 0..32 {
                    let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
                    dst[y + l] = d1 * ((q[l] & 0x0F) as f32 + hi as f32) - min1;
                }
                for l in 0..32 {
                    let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
                    dst[y + 32 + l] = d2 * ((q[l] >> 4) as f32 + hi as f32) - min2;
                }
                qoff += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
                y += 64;
            }
        }
        GGML_TYPE_Q6_K => {
            let d = rd_f16(src, 208); // d is at the end (offset 208)
            let ql = &src[0..128];
            let qh = &src[128..192];
            let sc = &src[192..208];
            for half in 0..2 {
                let y = half * 128;
                let ql = &ql[half * 64..half * 64 + 64];
                let qh = &qh[half * 32..half * 32 + 32];
                let sc = &sc[half * 8..half * 8 + 8];
                for l in 0..32 {
                    let is = l / 16;
                    let q1 = (((ql[l] & 0x0F) as u8) | (((qh[l] >> 0) & 3) << 4)) as i8 - 32;
                    let q2 = (((ql[l + 32] & 0x0F) as u8) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                    let q3 = (((ql[l] >> 4) as u8) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                    let q4 = (((ql[l + 32] >> 4) as u8) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                    dst[y + l] = d * sc[is] as i8 as f32 * q1 as f32;
                    dst[y + l + 32] = d * sc[is + 2] as i8 as f32 * q2 as f32;
                    dst[y + l + 64] = d * sc[is + 4] as i8 as f32 * q3 as f32;
                    dst[y + l + 96] = d * sc[is + 6] as i8 as f32 * q4 as f32;
                }
            }
        }
        other => panic!(
            "dequant_block_scalar: unsupported quant type {}",
            type_name(other)
        ),
    }
}

#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}
