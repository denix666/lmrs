//! Host KV storage shared by CPU inference and CUDA RAM offload.
use crate::{options::KvType, quant};
use anyhow::{Context, Result, ensure};
use half::f16;
use std::borrow::Cow;

pub fn zeros<T: Clone + Default>(len: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .context("cannot reserve host memory")?;
    data.resize(len, T::default());
    Ok(data)
}

pub enum HostData {
    F32(Vec<f32>),
    F16(Vec<f16>),
    Q8(Vec<u8>),
}
pub struct HostTensor {
    pub rows: usize,
    pub width: usize,
    pub data: HostData,
}
pub struct HostKv {
    pub k: HostTensor,
    pub v: HostTensor,
}

impl HostKv {
    pub fn new(rows: usize, width: usize, kind: KvType) -> Result<Self> {
        Ok(Self {
            k: HostTensor::new(rows, width, kind)?,
            v: HostTensor::new(rows, width, kind)?,
        })
    }
}

impl HostTensor {
    pub fn new(rows: usize, width: usize, kind: KvType) -> Result<Self> {
        let elements = rows
            .checked_mul(width)
            .context("KV element count overflow")?;
        let data = match kind {
            KvType::F32 => HostData::F32(zeros(elements)?),
            KvType::F16 => HostData::F16(zeros(elements)?),
            KvType::Q8 => HostData::Q8(zeros(
                rows.checked_mul(width.div_ceil(32) * 34)
                    .context("KV byte count overflow")?,
            )?),
            KvType::Auto => anyhow::bail!("KV type must be resolved before allocation"),
        };
        Ok(Self { rows, width, data })
    }
    pub fn write(&mut self, row: usize, values: &[f32]) -> Result<()> {
        ensure!(
            row < self.rows && values.len() == self.width,
            "invalid KV row"
        );
        ensure!(values.iter().all(|v| v.is_finite()), "non-finite KV value");
        match &mut self.data {
            HostData::F32(data) => {
                data[row * self.width..(row + 1) * self.width].copy_from_slice(values)
            }
            HostData::F16(data) => {
                for (dst, &v) in data[row * self.width..(row + 1) * self.width]
                    .iter_mut()
                    .zip(values)
                {
                    *dst = f16::from_f32(v);
                    ensure!(dst.is_finite(), "KV value exceeds FP16 range");
                }
            }
            HostData::Q8(data) => {
                let stride = self.width.div_ceil(32) * 34;
                for (src, dst) in values
                    .chunks(32)
                    .zip(data[row * stride..(row + 1) * stride].chunks_exact_mut(34))
                {
                    encode_q8(src, dst)?;
                }
            }
        }
        Ok(())
    }
    #[cfg(feature = "cuda")]
    pub fn write_half(&mut self, row: usize, values: &[f16]) -> Result<()> {
        ensure!(
            row < self.rows && values.len() == self.width,
            "invalid KV row"
        );
        if let HostData::F16(data) = &mut self.data {
            ensure!(values.iter().all(|v| v.is_finite()), "non-finite KV value");
            data[row * self.width..(row + 1) * self.width].copy_from_slice(values);
            return Ok(());
        }
        self.write(row, &values.iter().map(|v| v.to_f32()).collect::<Vec<_>>())
    }
    pub fn read_f32(&self, start: usize, count: usize) -> Cow<'_, [f32]> {
        assert!(start <= self.rows && count <= self.rows - start);
        match &self.data {
            HostData::F32(data) => {
                Cow::Borrowed(&data[start * self.width..(start + count) * self.width])
            }
            HostData::F16(data) => Cow::Owned(
                data[start * self.width..(start + count) * self.width]
                    .iter()
                    .map(|v| v.to_f32())
                    .collect(),
            ),
            HostData::Q8(data) => {
                let stride = self.width.div_ceil(32) * 34;
                let mut out = vec![0.0; count * self.width];
                let mut block = [0.0; 32];
                for row in 0..count {
                    for (bi, src) in data[(start + row) * stride..(start + row + 1) * stride]
                        .chunks_exact(34)
                        .enumerate()
                    {
                        quant::dequant_block_scalar(quant::GGML_TYPE_Q8_0, src, &mut block);
                        let n = (self.width - bi * 32).min(32);
                        out[row * self.width + bi * 32..row * self.width + bi * 32 + n]
                            .copy_from_slice(&block[..n]);
                    }
                }
                Cow::Owned(out)
            }
        }
    }
}

/// Q8_0-compatible block with a positive FP16 scale and 32 signed bytes.
pub fn encode_q8(values: &[f32], out: &mut [u8]) -> Result<()> {
    ensure!(values.len() <= 32 && out.len() == 34, "invalid Q8 block");
    let max = values.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let scale = max / 127.0;
    let mut d = f16::from_f32(scale);
    ensure!(d.is_finite(), "KV value exceeds Q8 scale range");
    // Round the scale toward zero so dequantizing a maximum finite FP16 value
    // cannot overflow FP16 in CUDA staging buffers.
    if d.to_f32() > scale && d.to_bits() > 0 {
        d = f16::from_bits(d.to_bits() - 1);
    }
    out.fill(0);
    out[..2].copy_from_slice(&d.to_bits().to_le_bytes());
    if d.to_f32() > 0.0 {
        for (dst, &v) in out[2..].iter_mut().zip(values) {
            *dst = (v / d.to_f32()).round_ties_even().clamp(-127.0, 127.0) as i8 as u8;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn host_formats_preserve_rows_and_bound_quantization_error() {
        for width in [7, 32, 128] {
            for kind in [KvType::F32, KvType::F16, KvType::Q8] {
                let mut tensor = HostTensor::new(5, width, kind).unwrap();
                let values: Vec<_> = (0..width).map(|i| (i as f32 * 0.13).sin() * 3.0).collect();
                tensor.write(3, &values).unwrap();
                assert!(tensor.read_f32(0, 3).iter().all(|&x| x == 0.0));
                for (a, b) in tensor.read_f32(3, 1).iter().zip(&values) {
                    assert!((a - b).abs() < 0.025);
                }
                tensor.write(3, &vec![0.0; width]).unwrap();
                assert!(tensor.read_f32(0, 5).iter().all(|&x| x == 0.0));
            }
        }
    }
}
