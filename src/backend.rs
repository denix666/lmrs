use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    #[default]
    Auto,
    Cpu,
    Cuda,
}

#[derive(Debug, Clone)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub free_bytes: usize,
    pub total_bytes: usize,
    pub compute_major: i32,
    pub compute_minor: i32,
}

impl GpuInfo {
    pub fn supported(&self) -> bool {
        (self.compute_major, self.compute_minor) >= (6, 1)
    }
}

pub fn select_devices(
    available: &[GpuInfo],
    selection: Option<&str>,
    legacy: usize,
) -> Result<Vec<GpuInfo>> {
    let supported: Vec<_> = available.iter().filter(|g| g.supported()).collect();
    let ids = match selection {
        Some(text) => {
            let normalized = crate::options::parse_gpu_devices(text).map_err(anyhow::Error::msg)?;
            if normalized == "auto" {
                let mut ordered = supported.clone();
                ordered.sort_by(|a, b| b.free_bytes.cmp(&a.free_bytes).then(a.index.cmp(&b.index)));
                ordered.iter().map(|g| g.index).collect::<Vec<_>>()
            } else {
                normalized
                    .split(',')
                    .map(|s| s.parse::<usize>().unwrap())
                    .collect()
            }
        }
        None => vec![legacy],
    };
    ensure!(!ids.is_empty(), "no supported CUDA devices are available");
    ids.into_iter()
        .map(|id| {
            supported
                .iter()
                .find(|g| g.index == id)
                .map(|g| (*g).clone())
                .with_context(|| format!("CUDA device {id} is unavailable or unsupported"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pascal_61_is_supported_but_60_and_maxwell_are_not() {
        let mut gpu = GpuInfo {
            index: 0,
            name: "Pascal".into(),
            free_bytes: 1,
            total_bytes: 1,
            compute_major: 6,
            compute_minor: 1,
        };
        assert!(gpu.supported());
        assert!(select_devices(&[gpu.clone()], None, 0).is_ok());
        gpu.compute_minor = 0;
        assert!(!gpu.supported());
        gpu.compute_major = 5;
        gpu.compute_minor = 2;
        assert!(!gpu.supported());
    }
    #[test]
    fn selection_preserves_explicit_order_and_legacy_ordinal() {
        let gpu = |index, compute_major| GpuInfo {
            index,
            compute_major,
            compute_minor: 0,
            name: "test".into(),
            free_bytes: 1,
            total_bytes: 2,
        };
        let devices = vec![gpu(0, 7), gpu(2, 12), gpu(3, 6)];
        assert_eq!(
            select_devices(&devices, Some("2,0"), 0)
                .unwrap()
                .iter()
                .map(|g| g.index)
                .collect::<Vec<_>>(),
            [2, 0]
        );
        assert_eq!(select_devices(&devices, Some("auto"), 0).unwrap().len(), 2);
        assert_eq!(select_devices(&devices, None, 2).unwrap()[0].index, 2);
        for selection in ["0,0", "1", "3", ""] {
            assert!(select_devices(&devices, Some(selection), 0).is_err());
        }
    }
}

pub fn devices() -> Result<Vec<GpuInfo>> {
    #[cfg(feature = "cuda")]
    {
        crate::cuda::devices()
    }
    #[cfg(not(feature = "cuda"))]
    {
        Ok(Vec::new())
    }
}
