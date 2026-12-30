use crate::quant;
use anyhow::{Result, anyhow, bail, ensure};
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
    /// Size in bytes on disk (0 if the quant type is unknown).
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
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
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
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn read_value(r: &mut Reader, ty: u32, depth: usize) -> Result<MetaValue> {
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
        7 => MetaValue::Bool(r.u8()? != 0),
        8 => MetaValue::String(r.string()?),
        9 => {
            let elem_ty = r.u32()?;
            let count = r.u64()? as usize;
            // Guard against corrupted metadata that would allocate gigabytes.
            ensure!(count <= 200_000_000, "GGUF array too large: {count}");
            let mut items = Vec::with_capacity(count.min(1_000_000));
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
        let tensor_count = r.u64()? as usize;
        let kv_count = r.u64()? as usize;
        ensure!(tensor_count <= 1_000_000, "unreasonable tensor count");
        ensure!(kv_count <= 1_000_000, "unreasonable metadata count");

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = r.string()?;
            let ty = r.u32()?;
            let value = read_value(&mut r, ty, 0)?;
            metadata.insert(key, value);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .filter(|&v| v > 0 && v.is_power_of_two())
            .unwrap_or(32);

        let mut raw_tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            ensure!(n_dims <= 8, "tensor {name} has too many dimensions");
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let ty = r.u32()?;
            let offset = r.u64()?;
            raw_tensors.push((name, dims, ty, offset));
        }

        let data_offset = align_up(r.pos, alignment);
        ensure!(
            data_offset <= mmap.len(),
            "GGUF tensor data starts past end of file"
        );

        let mut tensors = Vec::with_capacity(tensor_count);
        let mut index = HashMap::with_capacity(tensor_count);
        for (name, dims, ty, offset) in raw_tensors {
            let n_elements: u64 = dims.iter().copied().product();
            let byte_len = quant::tensor_nbytes(ty, n_elements).unwrap_or(0) as usize;
            let file_offset = data_offset
                .checked_add(offset as usize)
                .ok_or_else(|| anyhow!("tensor {name} offset overflow"))?;
            if byte_len > 0 && file_offset + byte_len > mmap.len() {
                // Truncated download or unsupported offset table; reject early.
                bail!(
                    "tensor {name} extends past end of file (offset {}, len {}, file {})",
                    file_offset,
                    byte_len,
                    mmap.len()
                );
            }
            let idx = tensors.len();
            index.insert(name.clone(), idx);
            tensors.push(TensorInfo {
                name,
                dims,
                ty,
                file_offset,
                byte_len,
            });
        }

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

pub fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) & !(alignment - 1)
}
