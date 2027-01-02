use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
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
    /// Selected catalog model id or absolute local GGUF path. `None` until selected.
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
    /// Default thinking mode for supported models when a request does not specify it.
    pub enable_thinking: bool,
    /// Default sampling temperature when an API request does not specify one.
    pub temperature: f64,
    pub serving: crate::serving::ServingOptions,
    /// Additional explicit API identifiers for the one loaded model.
    pub model_aliases: Vec<String>,
    /// Constrain advertised tool names/arguments unless a request overrides it.
    pub constrain_tools: bool,
    pub quality_profile: crate::quality::Profile,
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
            temperature: crate::sampler::DEFAULT_TEMPERATURE,
            serving: crate::serving::ServingOptions::default(),
            model_aliases: Vec::new(),
            constrain_tools: false,
            quality_profile: crate::quality::Profile::default(),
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

/// Raw configuration captured before tuning, including malformed TOML. Only
/// listener settings are read from it; commit rejects concurrent replacements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigSnapshot {
    pub bytes: Option<Vec<u8>>,
    target: PathBuf,
}

impl ConfigSnapshot {
    pub fn read(path: &Path) -> Result<Self> {
        let bytes = match fs::read(path) {
            Ok(bytes) => Some(bytes),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(error).with_context(|| format!("read {}", path.display())),
        };
        let target = match fs::symlink_metadata(path) {
            Ok(meta) if meta.file_type().is_symlink() => path.canonicalize()?,
            _ => path.to_path_buf(),
        };
        Ok(Self { bytes, target })
    }

    pub fn fresh_config(&self) -> Config {
        #[derive(Deserialize)]
        struct Listener {
            host: Option<String>,
            port: Option<u16>,
        }
        let mut cfg = Config::default();
        if let Some(listener) = self
            .bytes
            .as_deref()
            .and_then(|bytes| std::str::from_utf8(bytes).ok())
            .and_then(|text| toml::from_str::<Listener>(text).ok())
        {
            if let Some(host) = listener.host.filter(|host| !host.trim().is_empty()) {
                cfg.host = host;
            }
            if let Some(port) = listener.port {
                cfg.port = port;
            }
        }
        cfg
    }
}

fn writable_options() -> OpenOptions {
    let mut options = OpenOptions::new();
    options.write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options
}

fn unique_file(parent: &Path, name: &str) -> Result<(PathBuf, File)> {
    for index in 0..1000 {
        let path = parent.join(if index == 0 {
            name.to_string()
        } else {
            format!("{name}_{index}")
        });
        match writable_options().create_new(true).open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error).with_context(|| format!("create {}", path.display())),
        }
    }
    anyhow::bail!("cannot create a unique configuration backup/temporary file")
}

fn save_at(
    cfg: &Config,
    path: &Path,
    expected: Option<&ConfigSnapshot>,
    stamp: &str,
) -> Result<Option<PathBuf>> {
    cfg.validate()?;
    let text = toml::to_string_pretty(cfg).context("serialize configuration")?;
    let parent = path.parent().context("configuration path has no parent")?;
    fs::create_dir_all(parent)?;
    let lock = writable_options()
        .create(true)
        .truncate(false)
        .open(parent.join(".config.lock"))?;
    lock.try_lock()
        .context("configuration is being written by another process; retry")?;
    let current = ConfigSnapshot::read(path)?;
    if let Some(expected) = expected {
        ensure!(
            current == *expected,
            "configuration changed during optimization; original file preserved, rerun --optimize"
        );
    }
    let backup = if expected.is_some() {
        if let Some(bytes) = &current.bytes {
            let (backup, mut file) = unique_file(parent, &format!("config.bak_{stamp}"))?;
            file.write_all(bytes)?;
            file.sync_all()?;
            Some(backup)
        } else {
            None
        }
    } else {
        None
    };
    let target_parent = current
        .target
        .parent()
        .context("configuration target has no parent")?;
    let (temporary, mut file) = unique_file(
        target_parent,
        &format!(".config.tmp_{stamp}_{}", std::process::id()),
    )?;
    file.write_all(text.as_bytes())?;
    file.sync_all()?;
    drop(file);
    ensure!(
        ConfigSnapshot::read(path)? == current,
        "configuration changed while preparing replacement; original file preserved"
    );
    #[cfg(unix)]
    File::open(parent)?
        .sync_all()
        .context("synchronize configuration backup directory")?;
    // Publish only after the backup and replacement contents are durable.
    fs::rename(&temporary, &current.target).with_context(|| {
        format!(
            "replace {}; prepared file retained at {}",
            path.display(),
            temporary.display()
        )
    })?;
    #[cfg(unix)]
    {
        File::open(parent)?
            .sync_all()
            .context("configuration installed, but directory synchronization failed")?;
        if target_parent != parent {
            File::open(target_parent)?.sync_all()?;
        }
    }
    Ok(backup)
}

impl Config {
    pub fn validate(&self) -> Result<()> {
        self.serving.validate()?;
        let aliases = self
            .model_aliases
            .iter()
            .collect::<std::collections::HashSet<_>>();
        ensure!(
            aliases.len() == self.model_aliases.len()
                && aliases.len() <= 64
                && aliases
                    .iter()
                    .all(|name| !name.trim().is_empty() && name.len() <= 256),
            "invalid or duplicate model aliases"
        );
        ensure!(!self.host.trim().is_empty(), "host must not be empty");
        ensure!(
            (64..=u32::MAX as usize).contains(&self.ctx_size),
            "ctx_size must be between 64 and 4294967295"
        );
        ensure!(self.slots > 0, "slots must be at least 1");
        ensure!(
            crate::sampler::valid_temperature(self.temperature),
            "temperature must be finite and between 0 and 2"
        );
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
        save_at(
            self,
            &path,
            None,
            &chrono::Local::now()
                .format("%Y-%m-%d_%H-%M-%S%.3f%z")
                .to_string(),
        )?;
        Ok(())
    }

    pub fn save_optimized(&self, snapshot: &ConfigSnapshot) -> Result<Option<PathBuf>> {
        ensure!(
            self.ctx_size >= crate::optimize::MIN_CONTEXT,
            "optimized context must be at least 32k"
        );
        save_at(
            self,
            &config_path()?,
            Some(snapshot),
            &chrono::Local::now()
                .format("%Y-%m-%d_%H-%M-%S%.3f%z")
                .to_string(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_and_quality_settings_survive_configuration_roundtrip() {
        let cfg = Config {
            model_aliases: vec!["local".into(), "probe".into()],
            constrain_tools: true,
            quality_profile: crate::quality::Profile::Agent,
            ..Default::default()
        };
        let restored: Config = toml::from_str(&toml::to_string(&cfg).unwrap()).unwrap();
        restored.validate().unwrap();
        assert_eq!(restored.model_aliases, cfg.model_aliases);
        assert!(restored.constrain_tools);
        assert_eq!(restored.quality_profile, crate::quality::Profile::Agent);
        let mut duplicate = restored;
        duplicate.model_aliases.push("probe".into());
        assert!(duplicate.validate().is_err());
    }

    #[test]
    fn temperature_is_backward_compatible_persistent_and_validated() {
        let old: Config = toml::from_str("model='local-model'\nctx_size=32768\n").unwrap();
        assert_eq!(old.temperature, 1.0);
        for temperature in [0.0, 0.2, 0.4, 0.7, 2.0] {
            let cfg = Config {
                temperature,
                ..old.clone()
            };
            cfg.validate().unwrap();
            let saved = toml::to_string_pretty(&cfg).unwrap();
            let parsed: Config = toml::from_str(&saved).unwrap();
            assert_eq!(parsed.temperature, temperature);
        }
        for temperature in [-0.1, 2.01, f64::NAN, f64::INFINITY] {
            assert!(
                Config {
                    temperature,
                    ..old.clone()
                }
                .validate()
                .is_err()
            );
        }
    }

    fn persistence_path() -> PathBuf {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::var_os("LMRS_TEST_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let directory = root.join(format!(
            "lmrs-config-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        fs::create_dir_all(&directory).unwrap();
        directory.join("config.toml")
    }

    #[test]
    fn optimized_save_preserves_raw_backup_and_resets_compute_settings() {
        let path = persistence_path();
        let original = b"# keep this exact backup\nhost='127.0.0.1'\nport=12345\nmodel='old-model'\nbackend='cpu'\nctx_size=512\nthreads=99\nslots=7\ngpu_memory_mib=1\ntemperature=nan\n";
        fs::write(&path, original).unwrap();
        let snapshot = ConfigSnapshot::read(&path).unwrap();
        let mut cfg = snapshot.fresh_config();
        assert_eq!((cfg.host.as_str(), cfg.port), ("127.0.0.1", 12345));
        assert!(cfg.model.is_none() && cfg.context.gpu_memory_mib.is_none());
        assert_eq!((cfg.threads, cfg.slots), (0, 2));
        assert_eq!(cfg.temperature, 1.0);
        cfg.ctx_size = crate::optimize::MIN_CONTEXT;
        cfg.model = Some("qwen3.5-2b-q4_k_m".into());
        cfg.temperature = 0.2;
        let stamp = "2026-12-31_12-30-00.000+0200";
        let backup = save_at(&cfg, &path, Some(&snapshot), stamp)
            .unwrap()
            .unwrap();
        assert_eq!(
            backup.file_name().unwrap(),
            format!("config.bak_{stamp}").as_str()
        );
        assert_eq!(fs::read(&backup).unwrap(), original);
        let saved: Config = toml::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!((saved.ctx_size, saved.port), (32768, 12345));
        assert_eq!(saved.model, cfg.model);
        assert_eq!(saved.temperature, 0.2);

        let second = ConfigSnapshot::read(&path).unwrap();
        cfg.threads = 6;
        let second_backup = save_at(&cfg, &path, Some(&second), stamp).unwrap().unwrap();
        assert_ne!(backup, second_backup);
        assert_eq!(fs::read(&backup).unwrap(), original);
        assert_eq!(fs::read(second_backup).unwrap(), second.bytes.unwrap());
    }

    #[test]
    fn optimized_save_handles_invalid_or_absent_config_and_rejects_races() {
        let path = persistence_path();
        let absent = ConfigSnapshot::read(&path).unwrap();
        let cfg = Config {
            ctx_size: crate::optimize::MIN_CONTEXT,
            ..Default::default()
        };
        assert!(
            save_at(&cfg, &path, Some(&absent), "first")
                .unwrap()
                .is_none()
        );
        let malformed = b"invalid TOML\xff\x00";
        fs::write(&path, malformed).unwrap();
        let snapshot = ConfigSnapshot::read(&path).unwrap();
        assert_eq!(snapshot.fresh_config().port, 8080);
        let backup = save_at(&cfg, &path, Some(&snapshot), "malformed")
            .unwrap()
            .unwrap();
        assert_eq!(fs::read(backup).unwrap(), malformed);
        let stale = ConfigSnapshot::read(&path).unwrap();
        fs::write(&path, "port=9999\n").unwrap();
        assert!(save_at(&cfg, &path, Some(&stale), "race").is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "port=9999\n");
        assert!(!path.parent().unwrap().join("config.bak_race").exists());
        let invalid = Config { ctx_size: 0, ..cfg };
        let current = ConfigSnapshot::read(&path).unwrap();
        assert!(save_at(&invalid, &path, Some(&current), "invalid").is_err());
        assert_eq!(ConfigSnapshot::read(&path).unwrap(), current);
    }

    #[test]
    fn optimized_save_respects_another_writer_lock() {
        let path = persistence_path();
        fs::write(&path, "port=9090\n").unwrap();
        let snapshot = ConfigSnapshot::read(&path).unwrap();
        let lock = writable_options()
            .create(true)
            .truncate(false)
            .open(path.parent().unwrap().join(".config.lock"))
            .unwrap();
        lock.lock().unwrap();
        let cfg = Config {
            ctx_size: crate::optimize::MIN_CONTEXT,
            ..Default::default()
        };
        assert!(save_at(&cfg, &path, Some(&snapshot), "locked").is_err());
        assert_eq!(ConfigSnapshot::read(&path).unwrap(), snapshot);
        drop(lock);
        assert!(
            save_at(&cfg, &path, Some(&snapshot), "unlocked")
                .unwrap()
                .is_some()
        );
    }

    #[cfg(unix)]
    #[test]
    fn optimized_save_preserves_configuration_symlink() {
        let path = persistence_path();
        let target = path.parent().unwrap().join("settings.toml");
        fs::write(&target, "port=9091\n").unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();
        let snapshot = ConfigSnapshot::read(&path).unwrap();
        let cfg = Config {
            ctx_size: crate::optimize::MIN_CONTEXT,
            ..snapshot.fresh_config()
        };
        let backup = save_at(&cfg, &path, Some(&snapshot), "linked")
            .unwrap()
            .unwrap();
        assert!(
            fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(fs::read(backup).unwrap(), b"port=9091\n");
        assert_eq!(fs::read(&target).unwrap(), fs::read(&path).unwrap());
    }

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
    fn gpu_layer_policy_roundtrips_and_overrides_saved_placement() {
        use crate::options::{ContextArgs, GpuLayers, parse_gpu_layers};
        for value in ["'all'", "'auto'", "12"] {
            let cfg: Config =
                toml::from_str(&format!("gpu_layers={value}\nctx_size=45000\nslots=2")).unwrap();
            cfg.validate().unwrap();
            let mut restored: Config = toml::from_str(&toml::to_string(&cfg).unwrap()).unwrap();
            assert_eq!(restored.context.gpu_layers, cfg.context.gpu_layers);
            ContextArgs {
                gpu_layers: Some(parse_gpu_layers("all").unwrap()),
                ..Default::default()
            }
            .apply(&mut restored.context);
            assert_eq!(restored.context.gpu_layers, GpuLayers::default());
            assert_eq!((restored.ctx_size, restored.slots), (45000, 2));
        }
        for text in ["0", "-1", "bogus", "999999999999999999999999"] {
            assert!(parse_gpu_layers(text).is_err());
        }
        for text in [
            "gpu_layers=0",
            "gpu_layers='auto'\ngpu_split='tensor'",
            "gpu_layers=4\ngpu_layer_split=[4]",
        ] {
            assert!(toml::from_str::<Config>(text).unwrap().validate().is_err());
        }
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
