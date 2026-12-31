//! Persistent long-context policy and explicit command-line overrides.
use anyhow::{Result, ensure};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum RopeScaling {
    #[default]
    Auto,
    None,
    Linear,
    Yarn,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum KvType {
    #[default]
    Auto,
    F32,
    F16,
    Q8,
}

impl KvType {
    pub fn resolved(self, cuda: bool) -> Self {
        if self == Self::Auto {
            if cuda { Self::F16 } else { Self::F32 }
        } else {
            self
        }
    }
    pub fn row_bytes(self, width: usize) -> Option<usize> {
        match self {
            Self::F32 => width.checked_mul(4),
            Self::F16 => width.checked_mul(2),
            Self::Q8 => width.div_ceil(32).checked_mul(34),
            Self::Auto => None,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum GpuWeightType {
    #[default]
    Auto,
    F16,
    Q8,
    Native,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum GpuTransfer {
    #[default]
    Auto,
    Host,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum GpuSplit {
    #[default]
    Auto,
    Layer,
    Tensor,
    Expert,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuLayerPolicy {
    All,
    Auto,
}

/// A positive GPU suffix length, or a named placement policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum GpuLayers {
    Count(usize),
    Policy(GpuLayerPolicy),
}

impl Default for GpuLayers {
    fn default() -> Self {
        Self::Policy(GpuLayerPolicy::All)
    }
}

pub fn parse_gpu_layers(text: &str) -> std::result::Result<GpuLayers, String> {
    match text.trim().to_ascii_lowercase().as_str() {
        "all" => Ok(GpuLayers::Policy(GpuLayerPolicy::All)),
        "auto" => Ok(GpuLayers::Policy(GpuLayerPolicy::Auto)),
        number => number
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
            .map(GpuLayers::Count)
            .ok_or_else(|| "expected all, auto, or a positive GPU layer count; use --backend cpu for CPU-only inference".into()),
    }
}

pub fn parse_gpu_devices(text: &str) -> std::result::Result<String, String> {
    if text.trim().eq_ignore_ascii_case("auto") {
        return Ok("auto".into());
    }
    let ids = text
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| "expected auto or comma-separated CUDA ordinals, e.g. 0,1".to_string())?;
    let mut seen = std::collections::HashSet::new();
    if ids.is_empty() || !ids.iter().all(|id| seen.insert(*id)) {
        return Err("GPU ordinals must be unique".into());
    }
    Ok(ids
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(","))
}

#[derive(Debug, Clone)]
pub struct GpuValues(pub Vec<usize>);

#[derive(Debug, Clone, Copy)]
pub struct AutoFloat(pub Option<f64>);
pub fn parse_auto_float(text: &str) -> std::result::Result<AutoFloat, String> {
    if text.trim().eq_ignore_ascii_case("auto") {
        return Ok(AutoFloat(None));
    }
    let value = text
        .trim()
        .parse::<f64>()
        .map_err(|_| "expected a positive number or auto".to_string())?;
    if !value.is_finite() || value <= 0.0 {
        return Err("expected a finite positive number or auto".into());
    }
    Ok(AutoFloat(Some(value)))
}
#[derive(Debug, Clone, Copy)]
pub struct AutoContext(pub Option<usize>);
pub fn parse_auto_context(text: &str) -> std::result::Result<AutoContext, String> {
    if text.trim().eq_ignore_ascii_case("auto") {
        Ok(AutoContext(None))
    } else {
        parse_context(text).map(|n| AutoContext(Some(n)))
    }
}
#[derive(Debug, Clone, Copy)]
pub struct MemoryLimit(pub Option<usize>);
pub fn parse_memory_limit(text: &str) -> std::result::Result<MemoryLimit, String> {
    if text.trim().eq_ignore_ascii_case("auto") {
        return Ok(MemoryLimit(None));
    }
    let value = text
        .trim()
        .parse::<usize>()
        .map_err(|_| "expected a positive MiB count or auto".to_string())?;
    if value == 0 || value.checked_mul(1024 * 1024).is_none() {
        return Err("invalid MiB limit".into());
    }
    Ok(MemoryLimit(Some(value)))
}
pub fn parse_gpu_values(text: &str) -> std::result::Result<GpuValues, String> {
    if text.trim().eq_ignore_ascii_case("auto") {
        return Ok(GpuValues(Vec::new()));
    }
    let values = text
        .split(',')
        .map(|s| s.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|_| "expected auto or comma-separated positive values".to_string())?;
    if values.iter().any(|&v| v == 0) {
        return Err("values must be positive".into());
    }
    Ok(GpuValues(values))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextOptions {
    pub gpu_split: GpuSplit,
    pub gpu_layers: GpuLayers,
    pub gpu_devices: Option<String>,
    pub gpu_memory_mib_per_device: Vec<usize>,
    pub gpu_layer_split: Vec<usize>,
    pub gpu_transfer: GpuTransfer,
    pub rope_scaling: RopeScaling,
    pub rope_factor: Option<f64>,
    pub rope_original_ctx: Option<usize>,
    pub yarn_beta_fast: f64,
    pub yarn_beta_slow: f64,
    pub yarn_attention_factor: Option<f64>,
    pub kv_cache_type: KvType,
    pub gpu_weight_type: GpuWeightType,
    pub ram_offload: bool,
    pub gpu_memory_mib: Option<usize>,
    pub ram_memory_mib: Option<usize>,
    pub attention_block_size: usize,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            gpu_split: GpuSplit::Auto,
            gpu_layers: GpuLayers::default(),
            gpu_devices: None,
            gpu_memory_mib_per_device: Vec::new(),
            gpu_layer_split: Vec::new(),
            gpu_transfer: GpuTransfer::Auto,
            rope_scaling: RopeScaling::Auto,
            rope_factor: None,
            rope_original_ctx: None,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_attention_factor: None,
            kv_cache_type: KvType::Auto,
            gpu_weight_type: GpuWeightType::Auto,
            ram_offload: false,
            gpu_memory_mib: None,
            ram_memory_mib: None,
            attention_block_size: 16384,
        }
    }
}

impl ContextOptions {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !matches!(self.gpu_layers, GpuLayers::Count(0)),
            "gpu_layers must be positive; use the CPU backend for CPU-only inference"
        );
        if self.gpu_layers != GpuLayers::default() {
            ensure!(
                matches!(self.gpu_split, GpuSplit::Auto | GpuSplit::Layer)
                    && self.gpu_layer_split.is_empty(),
                "mixed CPU/GPU placement requires auto/layer splitting without gpu_layer_split"
            );
        }
        ensure!(
            self.gpu_layer_split.is_empty()
                || matches!(self.gpu_split, GpuSplit::Auto | GpuSplit::Layer),
            "gpu_layer_split is only valid with auto/layer splitting"
        );
        if let Some(devices) = &self.gpu_devices {
            parse_gpu_devices(devices).map_err(anyhow::Error::msg)?;
        }
        ensure!(
            self.gpu_layer_split.iter().all(|&n| n > 0),
            "each GPU layer count must be positive"
        );
        ensure!(
            self.gpu_memory_mib_per_device
                .iter()
                .all(|&n| n > 0 && n.checked_mul(1024 * 1024).is_some()),
            "per-GPU memory budgets must be positive MiB values"
        );
        ensure!(
            self.rope_factor.is_none_or(|v| v.is_finite() && v >= 1.0),
            "rope_factor must be finite and >= 1"
        );
        ensure!(
            self.rope_original_ctx
                .is_none_or(|n| n > 0 && n <= u32::MAX as usize),
            "invalid rope_original_ctx"
        );
        ensure!(
            self.yarn_beta_fast.is_finite()
                && self.yarn_beta_slow.is_finite()
                && self.yarn_beta_slow > 0.0
                && self.yarn_beta_fast > self.yarn_beta_slow,
            "YaRN requires beta_fast > beta_slow > 0"
        );
        ensure!(
            self.yarn_attention_factor
                .is_none_or(|v| v.is_finite() && v > 0.0),
            "invalid yarn_attention_factor"
        );
        ensure!(
            (256..=65536).contains(&self.attention_block_size),
            "attention_block_size must be between 256 and 65536"
        );
        for budget in [self.gpu_memory_mib, self.ram_memory_mib]
            .into_iter()
            .flatten()
        {
            ensure!(
                budget > 0 && budget.checked_mul(1024 * 1024).is_some(),
                "memory budgets must be positive MiB values"
            );
        }
        Ok(())
    }
}

pub fn parse_context(text: &str) -> std::result::Result<usize, String> {
    let text = text.trim().to_ascii_lowercase();
    let (number, multiplier) = if let Some(s) = text.strip_suffix('k') {
        (s, 1024usize)
    } else if let Some(s) = text.strip_suffix('m') {
        (s, 1024usize * 1024)
    } else {
        (text.as_str(), 1)
    };
    number
        .parse::<usize>()
        .ok()
        .and_then(|n| n.checked_mul(multiplier))
        .filter(|&n| n > 0 && n <= u32::MAX as usize)
        .ok_or_else(|| "expected a positive token count, e.g. 131072 or 128k".into())
}

#[derive(Args, Debug, Default)]
pub struct ContextArgs {
    /// Distribute layer ranges, matrix rows, or MoE experts across GPUs
    #[arg(long, value_enum)]
    pub gpu_split: Option<GpuSplit>,
    /// GPU suffix layers: all (default), auto-fit, or a positive count; CPU runs the prefix
    #[arg(long, value_parser = parse_gpu_layers)]
    pub gpu_layers: Option<GpuLayers>,
    /// CUDA ordinals sharing one model: auto uses all supported GPUs
    #[arg(long,value_parser=parse_gpu_devices,conflicts_with="gpu_device")]
    pub gpu_devices: Option<String>,
    /// Per-device VRAM ceilings in selected-device order, in MiB
    #[arg(long,value_parser=parse_gpu_values)]
    pub gpu_memory_mib_per_device: Option<GpuValues>,
    /// Explicit contiguous layer counts in selected-device order
    #[arg(long,value_parser=parse_gpu_values)]
    pub gpu_layer_split: Option<GpuValues>,
    /// Cross-device transport: automatic peer access or forced host staging
    #[arg(long, value_enum)]
    pub gpu_transfer: Option<GpuTransfer>,
    #[arg(long, value_enum)]
    pub rope_scaling: Option<RopeScaling>,
    #[arg(long,value_parser=parse_auto_float)]
    pub rope_factor: Option<AutoFloat>,
    #[arg(long, value_parser = parse_auto_context)]
    pub rope_original_ctx: Option<AutoContext>,
    #[arg(long)]
    pub yarn_beta_fast: Option<f64>,
    #[arg(long)]
    pub yarn_beta_slow: Option<f64>,
    #[arg(long,value_parser=parse_auto_float)]
    pub yarn_attention_factor: Option<AutoFloat>,
    #[arg(long, value_enum)]
    pub kv_cache_type: Option<KvType>,
    #[arg(long, value_enum)]
    pub gpu_weight_type: Option<GpuWeightType>,
    /// Allow KV layers that do not fit VRAM to reside in system RAM
    #[arg(long, conflicts_with = "no_ram_offload")]
    pub ram_offload: bool,
    /// Require the complete CUDA KV cache to fit VRAM
    #[arg(long)]
    pub no_ram_offload: bool,
    /// Common VRAM ceiling per selected GPU, in MiB
    #[arg(long,value_parser=parse_memory_limit)]
    pub gpu_memory_mib: Option<MemoryLimit>,
    /// Maximum system RAM budget for this instance, in MiB
    #[arg(long,value_parser=parse_memory_limit)]
    pub ram_memory_mib: Option<MemoryLimit>,
    #[arg(long)]
    pub attention_block_size: Option<usize>,
}

impl ContextArgs {
    pub fn apply(&self, options: &mut ContextOptions) {
        if let Some(v) = &self.gpu_devices {
            options.gpu_devices = Some(v.clone());
        }
        if let Some(v) = &self.gpu_memory_mib_per_device {
            options.gpu_memory_mib_per_device = v.0.clone();
        }
        if let Some(v) = &self.gpu_layer_split {
            options.gpu_layer_split = v.0.clone();
        }
        macro_rules! copy { ($($f:ident),*) => { $(if let Some(v) = self.$f { options.$f = v; })* }; }
        copy!(
            gpu_split,
            gpu_layers,
            gpu_transfer,
            rope_scaling,
            yarn_beta_fast,
            yarn_beta_slow,
            kv_cache_type,
            gpu_weight_type,
            attention_block_size
        );
        if let Some(value) = self.rope_factor {
            options.rope_factor = value.0;
        }
        if let Some(value) = self.rope_original_ctx {
            options.rope_original_ctx = value.0;
        }
        if let Some(value) = self.yarn_attention_factor {
            options.yarn_attention_factor = value.0;
        }
        if let Some(value) = self.gpu_memory_mib {
            options.gpu_memory_mib = value.0;
        }
        if let Some(value) = self.ram_memory_mib {
            options.ram_memory_mib = value.0;
        }
        if self.ram_offload {
            options.ram_offload = true;
        }
        if self.no_ram_offload {
            options.ram_offload = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn explicit_auto_resets_saved_optional_limits_without_resetting_other_policy() {
        let mut options = ContextOptions {
            gpu_devices: Some("1,0".into()),
            gpu_memory_mib: Some(14500),
            ram_memory_mib: Some(24576),
            rope_factor: Some(8.0),
            rope_original_ctx: Some(32768),
            yarn_attention_factor: Some(1.2),
            kv_cache_type: KvType::Q8,
            ram_offload: true,
            ..Default::default()
        };
        ContextArgs {
            gpu_memory_mib: Some(parse_memory_limit("auto").unwrap()),
            ram_memory_mib: Some(parse_memory_limit("auto").unwrap()),
            rope_factor: Some(parse_auto_float("auto").unwrap()),
            rope_original_ctx: Some(parse_auto_context("auto").unwrap()),
            yarn_attention_factor: Some(parse_auto_float("auto").unwrap()),
            ..Default::default()
        }
        .apply(&mut options);
        assert!(
            options.gpu_memory_mib.is_none()
                && options.ram_memory_mib.is_none()
                && options.rope_factor.is_none()
                && options.rope_original_ctx.is_none()
                && options.yarn_attention_factor.is_none()
        );
        assert_eq!(options.gpu_devices.as_deref(), Some("1,0"));
        assert_eq!(options.kv_cache_type, KvType::Q8);
        assert!(options.ram_offload);
        assert!(parse_memory_limit("0").is_err());
        assert!(parse_auto_float("NaN").is_err());
    }
    #[test]
    fn context_sizes_and_explicit_offload_override() {
        assert_eq!(parse_context("512k").unwrap(), 524288);
        assert_eq!(parse_context("2M").unwrap(), 2097152);
        assert!(parse_context("999999999999999999999999m").is_err());
        assert!(parse_context("0").is_err());
        let mut o = ContextOptions {
            ram_offload: true,
            ..Default::default()
        };
        ContextArgs::default().apply(&mut o);
        assert!(o.ram_offload);
        ContextArgs {
            no_ram_offload: true,
            ..Default::default()
        }
        .apply(&mut o);
        assert!(!o.ram_offload);
    }
}
