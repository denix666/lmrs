use crate::quant;
use anyhow::{Context, Result, anyhow, bail, ensure};
use memmap2::Mmap;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::Path;

/// A metadata or array value stored in a GGUF file.
#[derive(Debug, Clone)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetaValue::U8(v) => Some(*v as u64),
            MetaValue::U16(v) => Some(*v as u64),
            MetaValue::U32(v) => Some(*v as u64),
            MetaValue::U64(v) => Some(*v),
            MetaValue::I8(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I16(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I32(v) if *v >= 0 => Some(*v as u64),
            MetaValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            MetaValue::I8(v) => Some(*v as i64),
            MetaValue::I16(v) => Some(*v as i64),
            MetaValue::I32(v) => Some(*v as i64),
            MetaValue::I64(v) => Some(*v),
            MetaValue::U8(v) => Some(*v as i64),
            MetaValue::U16(v) => Some(*v as i64),
            MetaValue::U32(v) => Some(*v as i64),
            MetaValue::U64(v) if *v <= i64::MAX as u64 => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            MetaValue::F32(v) => Some(*v as f64),
            MetaValue::F64(v) => Some(*v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetaValue::Bool(v) => Some(*v),
            _ => self.as_u64().map(|v| v != 0),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_strings(&self) -> Option<Vec<String>> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_str()?.to_string());
        }
        Some(out)
    }

    pub fn as_i64s(&self) -> Option<Vec<i64>> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_i64()?);
        }
        Some(out)
    }

    pub fn as_u64s(&self) -> Option<Vec<u64>> {
        let arr = self.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_u64()?);
        }
        Some(out)
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimensions, fastest (contiguous) dimension first.
    pub dims: Vec<u64>,
    pub ty: u32,
    /// Byte offset in the file (data_offset + offset).
    pub file_offset: usize,
    /// Validated size in bytes on disk.
    pub byte_len: usize,
}

impl TensorInfo {
    pub fn ne(&self, i: usize) -> usize {
        self.dims.get(i).copied().unwrap_or(1) as usize
    }
}

pub struct Gguf {
    pub mmap: Mmap,
    pub version: u32,
    pub metadata: BTreeMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
    remaining_values: usize,
    remaining_string_bytes: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            remaining_values: 8_000_000,
            remaining_string_bytes: 256 * 1024 * 1024,
        }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("GGUF offset overflow"))?;
        ensure!(
            end <= self.data.len(),
            "unexpected end of GGUF file at byte {} (needed {} more)",
            self.pos,
            n
        );
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }
    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> Result<String> {
        let len = usize::try_from(self.u64()?).context("GGUF string length overflow")?;
        ensure!(len <= 8 * 1024 * 1024, "GGUF string exceeds 8 MiB");
        self.remaining_string_bytes = self
            .remaining_string_bytes
            .checked_sub(len)
            .context("GGUF aggregate string byte budget exceeded")?;
        let bytes = self.take(len)?;
        Ok(std::str::from_utf8(bytes)
            .context("GGUF string is not UTF-8")?
            .to_owned())
    }
}

fn read_value(r: &mut Reader, ty: u32, depth: usize) -> Result<MetaValue> {
    r.remaining_values = r
        .remaining_values
        .checked_sub(1)
        .context("GGUF metadata value budget exceeded")?;
    if depth > 4 {
        bail!("GGUF metadata nesting too deep");
    }
    let value = match ty {
        0 => MetaValue::U8(r.u8()?),
        1 => MetaValue::I8(r.i8()?),
        2 => MetaValue::U16(r.u16()?),
        3 => MetaValue::I16(r.i16()?),
        4 => MetaValue::U32(r.u32()?),
        5 => MetaValue::I32(r.i32()?),
        6 => MetaValue::F32(r.f32()?),
        7 => {
            let value = r.u8()?;
            ensure!(value <= 1, "invalid GGUF boolean");
            MetaValue::Bool(value != 0)
        }
        8 => MetaValue::String(r.string()?),
        9 => {
            let elem_ty = r.u32()?;
            ensure!(
                elem_ty <= 12,
                "unsupported GGUF array element type {elem_ty}"
            );
            let count = usize::try_from(r.u64()?).context("GGUF array length overflow")?;
            // Guard against corrupted metadata that would allocate gigabytes.
            ensure!(
                count <= r.remaining_values && count <= r.data.len() - r.pos,
                "GGUF array too large: {count}"
            );
            let mut items = Vec::with_capacity(count.min(4096));
            for _ in 0..count {
                items.push(read_value(r, elem_ty, depth + 1)?);
            }
            MetaValue::Array(items)
        }
        10 => MetaValue::U64(r.u64()?),
        11 => MetaValue::I64(r.i64()?),
        12 => MetaValue::F64(r.f64()?),
        other => bail!("unsupported GGUF metadata value type {other}"),
    };
    Ok(value)
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: the file is not modified while mapped; GGUF is read-only for us.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_mmap(mmap)
    }

    pub fn from_mmap(mmap: Mmap) -> Result<Self> {
        let mut r = Reader::new(&mmap);
        let magic = r.take(4)?;
        ensure!(magic == b"GGUF", "not a GGUF file (bad magic)");
        let version = r.u32()?;
        ensure!(
            version == 2 || version == 3,
            "unsupported GGUF version {version} (only v2/v3 are supported)"
        );
        let tensor_count = usize::try_from(r.u64()?).context("GGUF tensor count overflow")?;
        let kv_count = usize::try_from(r.u64()?).context("GGUF metadata count overflow")?;
        ensure!(tensor_count <= 1_000_000, "unreasonable tensor count");
        ensure!(kv_count <= 1_000_000, "unreasonable metadata count");

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = r.string()?;
            let ty = r.u32()?;
            let value = read_value(&mut r, ty, 0)?;
            ensure!(
                !metadata.contains_key(&key),
                "duplicate GGUF metadata key {key:?}"
            );
            metadata.insert(key, value);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(value) => usize::try_from(value.as_u64().context("invalid GGUF alignment")?)
                .context("GGUF alignment overflow")?,
            None => 32,
        };
        ensure!(
            alignment.is_power_of_two(),
            "GGUF alignment must be a positive power of two"
        );

        let mut raw_tensors = Vec::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            ensure!(
                (1..=8).contains(&n_dims),
                "tensor {name} has invalid dimension count {n_dims}"
            );
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let dim = r.u64()?;
                ensure!(
                    dim > 0 && usize::try_from(dim).is_ok(),
                    "tensor {name} has invalid dimension {dim}"
                );
                dims.push(dim);
            }
            let ty = r.u32()?;
            let offset = r.u64()?;
            raw_tensors.push((name, dims, ty, offset));
        }

        let data_offset = align_up(r.pos, alignment)?;
        ensure!(
            data_offset <= mmap.len(),
            "GGUF tensor data starts past end of file"
        );

        let mut tensors = Vec::with_capacity(tensor_count);
        let mut index = HashMap::with_capacity(tensor_count);
        for (name, dims, ty, offset) in raw_tensors {
            let (block, _) = quant::block_info(ty)
                .with_context(|| format!("tensor {name} uses unsupported GGML type {ty}"))?;
            ensure!(
                dims[0] % block as u64 == 0,
                "tensor {name} row is not divisible by its quantization block"
            );
            let n_elements = dims
                .iter()
                .try_fold(1u64, |n, &dim| n.checked_mul(dim))
                .with_context(|| format!("tensor {name} dimension product overflow"))?;
            let byte_len = usize::try_from(
                quant::tensor_nbytes(ty, n_elements)
                    .with_context(|| format!("tensor {name} byte size overflow"))?,
            )
            .context("tensor size exceeds address space")?;
            let offset = usize::try_from(offset).context("tensor offset exceeds address space")?;
            ensure!(
                offset % alignment == 0,
                "tensor {name} offset is not aligned"
            );
            let file_offset = data_offset
                .checked_add(offset)
                .ok_or_else(|| anyhow!("tensor {name} offset overflow"))?;
            let end = file_offset
                .checked_add(byte_len)
                .context("tensor range overflow")?;
            if end > mmap.len() {
                // Truncated download or unsupported offset table; reject early.
                bail!(
                    "tensor {name} extends past end of file (offset {}, len {}, file {})",
                    file_offset,
                    byte_len,
                    mmap.len()
                );
            }
            let idx = tensors.len();
            ensure!(!index.contains_key(&name), "duplicate GGUF tensor {name:?}");
            index.insert(name.clone(), idx);
            tensors.push(TensorInfo {
                name,
                dims,
                ty,
                file_offset,
                byte_len,
            });
        }

        let mut ranges = tensors
            .iter()
            .map(|t| (t.file_offset, t.file_offset + t.byte_len))
            .collect::<Vec<_>>();
        ranges.sort_unstable();
        ensure!(
            ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0),
            "overlapping GGUF tensor data"
        );

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            index,
        })
    }

    pub fn get(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(|v| v.as_u64())
    }
    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.get_u64(key).and_then(|v| u32::try_from(v).ok())
    }
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(|v| v.as_f64())
    }
    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(|v| v.as_bool())
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| v.as_str())
    }
    pub fn get_strings(&self, key: &str) -> Option<Vec<String>> {
        self.get(key).and_then(|v| v.as_strings())
    }
    pub fn get_i64s(&self, key: &str) -> Option<Vec<i64>> {
        self.get(key).and_then(|v| v.as_i64s())
    }

    pub fn arch(&self) -> &str {
        self.get_str("general.architecture").unwrap_or("")
    }

    pub fn arch_u32(&self, suffix: &str) -> Option<u32> {
        let key = format!("{}.{}", self.arch(), suffix);
        self.get_u32(&key)
    }
    pub fn arch_f64(&self, suffix: &str) -> Option<f64> {
        let key = format!("{}.{}", self.arch(), suffix);
        self.get_f64(&key)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        &self.mmap[t.file_offset..t.file_offset + t.byte_len]
    }
}

fn align_up(value: usize, alignment: usize) -> Result<usize> {
    ensure!(alignment.is_power_of_two(), "invalid GGUF alignment");
    Ok(value
        .checked_add(alignment - 1)
        .context("GGUF alignment overflow")?
        & !(alignment - 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string(out: &mut Vec<u8>, text: &str) {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.as_bytes());
    }

    fn fixture(metadata: &[(&str, u32)], tensors: &[(&str, &[u64], u32, u64)]) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((tensors.len() as u64).to_le_bytes());
        out.extend((metadata.len() as u64).to_le_bytes());
        for &(key, value) in metadata {
            string(&mut out, key);
            out.extend(4u32.to_le_bytes());
            out.extend(value.to_le_bytes());
        }
        for &(name, dims, ty, offset) in tensors {
            string(&mut out, name);
            out.extend((dims.len() as u32).to_le_bytes());
            for dim in dims {
                out.extend(dim.to_le_bytes());
            }
            out.extend(ty.to_le_bytes());
            out.extend(offset.to_le_bytes());
        }
        out.resize((out.len() + 31) / 32 * 32 + 64, 0);
        out
    }

    fn parse(bytes: &[u8]) -> Result<Gguf> {
        let mut map = memmap2::MmapMut::map_anon(bytes.len().max(1))?;
        map[..bytes.len()].copy_from_slice(bytes);
        Gguf::from_mmap(map.make_read_only()?)
    }

    #[test]
    fn rejects_invalid_tensor_layouts_without_large_allocations() {
        for tensors in [
            vec![("x", vec![0], 0, 0)],
            vec![("x", vec![], 0, 0)],
            vec![("x", vec![u64::MAX, 2], 0, 0)],
            vec![("x", vec![u64::MAX / 2], 0, 0)],
            vec![("x", vec![1], 0, u64::MAX - 31)],
            vec![("x", vec![1], 0, 1)],
            vec![("x", vec![1], 999, 0)],
            vec![("x", vec![16, 2], quant::GGML_TYPE_Q8_0, 0)],
            vec![("x", vec![1], 0, 0), ("x", vec![1], 0, 32)],
            vec![("x", vec![16], 0, 0), ("y", vec![1], 0, 32)],
        ] {
            let entries = tensors
                .iter()
                .map(|(n, d, t, o)| (*n, d.as_slice(), *t, *o))
                .collect::<Vec<_>>();
            assert!(parse(&fixture(&[], &entries)).is_err(), "{tensors:?}");
        }
        assert!(parse(&fixture(&[], &[("x", &[8], 0, 0), ("y", &[8], 0, 32)])).is_ok());
    }

    #[test]
    fn rejects_duplicate_metadata_invalid_alignment_and_truncation() {
        assert!(parse(&fixture(&[("a", 1), ("a", 2)], &[])).is_err());
        for alignment in [0, 3, u32::MAX] {
            assert!(parse(&fixture(&[("general.alignment", alignment)], &[])).is_err());
        }
        assert!(align_up(usize::MAX, 32).is_err());
        assert_eq!(quant::tensor_nbytes(quant::GGML_TYPE_F32, u64::MAX), None);
        let bytes = fixture(&[], &[("x", &[16], 0, 0)]);
        for end in 1..bytes.len() {
            assert!(parse(&bytes[..end]).is_err(), "prefix {end}");
        }
    }
}
