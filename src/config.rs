use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Persistent user configuration stored at ~/.config/lmrs/config.toml.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    #[serde(flatten)]
    pub context: crate::options::ContextOptions,
    /// Compute backend. Auto selects a GPU when available, otherwise CPU.
    pub backend: crate::backend::Backend,
    /// CUDA device ordinal (as shown by detect).
    pub gpu_device: usize,
    /// Selected catalog model id. `None` until the user picks one.
    pub model: Option<String>,
    /// Address the OpenAI-compatible HTTP server binds to.
    pub host: String,
    /// TCP port of the HTTP server.
    pub port: u16,
    /// Context size used for KV cache allocation.
    pub ctx_size: usize,
    /// Number of concurrent generation slots (each has its own KV cache).
    pub slots: usize,
    /// Worker threads for compute. 0 means auto (all logical CPUs).
    pub threads: usize,
    /// Default thinking mode for Qwen3 when a request does not specify it.
    pub enable_thinking: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            context: crate::options::ContextOptions::default(),
            backend: crate::backend::Backend::Auto,
            gpu_device: 0,
            model: None,
            host: "127.0.0.1".to_string(),
            port: 8080,
            ctx_size: 16384,
            slots: 2,
            threads: 0,
            enable_thinking: false,
        }
    }
}

pub fn home_dir() -> Result<PathBuf> {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .context("HOME environment variable is not set")
}

pub fn config_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_CONFIG_HOME") {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir).join("lmrs"));
        }
    }
    Ok(home_dir()?.join(".config").join("lmrs"))
}

pub fn config_path() -> Result<PathBuf> {
    Ok(config_dir()?.join("config.toml"))
}

pub fn data_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("XDG_DATA_HOME") {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir).join("lmrs"));
        }
    }
    Ok(home_dir()?.join(".local").join("share").join("lmrs"))
}

pub fn models_dir() -> Result<PathBuf> {
    Ok(data_dir()?.join("models"))
}

pub fn ensure_models_dir() -> Result<PathBuf> {
    let dir = models_dir()?;
    fs::create_dir_all(&dir).with_context(|| format!("failed to create {}", dir.display()))?;
    Ok(dir)
}

pub fn model_path(models_dir: &Path, id: &str) -> PathBuf {
    models_dir.join(format!("{id}.gguf"))
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.host.trim().is_empty(), "host must not be empty");
        ensure!(
            (64..=u32::MAX as usize).contains(&self.ctx_size),
            "ctx_size must be between 64 and 4294967295"
        );
        ensure!(self.slots > 0, "slots must be at least 1");
        ensure!(
            self.model.as_ref().is_none_or(|m| !m.trim().is_empty()),
            "model must not be empty"
        );
        self.context.validate()
    }

    /// Load config.toml, or return defaults if it does not exist yet.
    pub fn load() -> Result<Self> {
        let path = config_path()?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        toml::from_str(&text).with_context(|| format!("failed to parse {}", path.display()))
    }

    /// Save config.toml atomically, creating parent directories.
    pub fn save(&self) -> Result<()> {
        let path = config_path()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        let text = toml::to_string_pretty(self).context("failed to serialize config")?;
        let tmp = path.with_extension("toml.tmp");
        fs::write(&tmp, text).with_context(|| format!("failed to write {}", tmp.display()))?;
        fs::rename(&tmp, &path)
            .with_context(|| format!("failed to rename {} to {}", tmp.display(), path.display()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_context_settings_survive_flat_toml_roundtrip() {
        let text = "ctx_size=524288\nslots=1\nrope_scaling='yarn'\nrope_original_ctx=32768\nrope_factor=16.0\nkv_cache_type='q8'\ngpu_weight_type='q8'\nram_offload=true\ngpu_memory_mib=16384\nram_memory_mib=65536\nattention_block_size=4096";
        let cfg: Config = toml::from_str(text).unwrap();
        cfg.validate().unwrap();
        let encoded = toml::to_string_pretty(&cfg).unwrap();
        assert!(!encoded.contains("[context]"));
        let mut restored: Config = toml::from_str(&encoded).unwrap();
        crate::options::ContextArgs {
            no_ram_offload: true,
            ..Default::default()
        }
        .apply(&mut restored.context);
        assert!(!restored.context.ram_offload);
        assert_eq!(restored.ctx_size, 524288);
        assert_eq!(restored.context.rope_factor, Some(16.0));
        assert_eq!(restored.context.gpu_memory_mib, Some(16384));
        assert_eq!(restored.context.ram_memory_mib, Some(65536));
        assert_eq!(restored.context.kv_cache_type, crate::options::KvType::Q8);
    }

    #[test]
    fn reject_invalid_saved_settings_instead_of_silently_clamping() {
        assert!(Config::default().validate().is_ok());
        for input in [
            "slots=0",
            "ctx_size=63",
            "ctx_size=4294967296",
            "host=' '",
            "model=''",
        ] {
            let cfg: Config = toml::from_str(input).unwrap();
            assert!(
                cfg.validate().is_err(),
                "accepted invalid settings: {input}"
            );
        }
    }
}
