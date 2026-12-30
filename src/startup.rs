//! First-run model selection and persistent server startup.

use crate::backend::{self, Backend, GpuInfo};
use crate::catalog::{self, ModelSpec};
use crate::config::{self, Config};
use crate::download;
use crate::engine;
use crate::hardware::{Hardware, human_bytes};
use crate::model::Model;
use crate::server;
use anyhow::{Context, Result, bail};
use clap::Args;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Args, Debug, Default)]
pub struct ServerArgs {
    /// Print a capacity plan without allocating caches, saving config or serving
    #[arg(long)]
    pub memory_plan: bool,
    #[command(flatten)]
    pub context_options: crate::options::ContextArgs,
    /// Compute backend (auto detects CUDA, otherwise uses CPU)
    #[arg(long, value_enum, conflicts_with = "select_backend")]
    pub backend: Option<Backend>,
    /// CUDA device ordinal
    #[arg(long)]
    pub gpu_device: Option<usize>,
    /// Reopen the CPU/GPU selection menu
    #[arg(long,conflicts_with_all=["gpu_device","gpu_devices"])]
    pub select_backend: bool,
    /// Catalog model id or path to a local GGUF file
    #[arg(long)]
    pub model: Option<String>,
    /// Choose a model interactively, even when one is already saved
    #[arg(long, conflicts_with = "model")]
    pub select_model: bool,
    #[arg(long)]
    pub host: Option<String>,
    #[arg(long)]
    pub port: Option<u16>,
    #[arg(long, value_parser=crate::options::parse_context)]
    pub ctx_size: Option<usize>,
    #[arg(long)]
    pub slots: Option<usize>,
    /// Compute threads (0 = auto: all logical CPUs)
    #[arg(long)]
    pub threads: Option<usize>,
    /// Enable Qwen3 thinking by default
    #[arg(long, conflicts_with = "no_thinking")]
    pub thinking: bool,
    /// Disable Qwen3 thinking by default
    #[arg(long)]
    pub no_thinking: bool,
}

impl ServerArgs {
    fn apply(self, mut cfg: Config) -> Config {
        if self.gpu_device.is_some() || self.select_backend {
            cfg.context.gpu_devices = None;
            cfg.context.gpu_memory_mib_per_device.clear();
            cfg.context.gpu_layer_split.clear();
        }
        self.context_options.apply(&mut cfg.context);
        if let Some(backend) = self.backend {
            cfg.backend = backend;
        }
        if let Some(device) = self.gpu_device {
            cfg.gpu_device = device;
        }
        if self.select_backend {
            cfg.backend = Backend::Auto;
        }
        if let Some(model) = self.model {
            cfg.model = Some(model);
        }
        if self.select_model {
            cfg.model = None;
        }
        if let Some(host) = self.host {
            cfg.host = host;
        }
        if let Some(port) = self.port {
            cfg.port = port;
        }
        if let Some(ctx) = self.ctx_size {
            cfg.ctx_size = ctx;
        }
        if let Some(slots) = self.slots {
            cfg.slots = slots;
        }
        if let Some(threads) = self.threads {
            cfg.threads = threads;
        }
        if self.thinking {
            cfg.enable_thinking = true;
        }
        if self.no_thinking {
            cfg.enable_thinking = false;
        }
        cfg
    }
}

pub fn run(args: ServerArgs) -> Result<()> {
    let plan_only = args.memory_plan;
    let mut cfg = args.apply(Config::load()?);
    cfg.validate()?;
    let models_dir = config::ensure_models_dir()?;
    let hw = Hardware::detect();
    eprintln!("Configuration: {}", config::config_path()?.display());
    eprintln!("Models: {}", models_dir.display());
    eprintln!("Hardware:");
    for line in hw.summary_lines_with_gpus(cfg.backend != Backend::Cpu) {
        eprintln!("  {line}");
    }
    let gpus = select_backend(&mut cfg)?;
    eprintln!(
        "Selected backend: {:?}{}",
        cfg.backend,
        gpus.iter()
            .map(|g| format!(" {} ({})", g.index, g.name))
            .collect::<Vec<_>>()
            .join(",")
    );

    if cfg.model.is_none() {
        if !io::stdin().is_terminal() {
            bail!(
                "no model selected; run lmrs in a terminal to choose one, or pass --model <id> (see `lmrs models`)"
            );
        }
        let ram_budget = cfg
            .context
            .ram_memory_mib
            .map(|m| {
                (m as u64)
                    .saturating_mul(1024 * 1024)
                    .min(hw.mem_available_bytes)
            })
            .unwrap_or(hw.mem_available_bytes * 9 / 10);
        let gpu_budget = if gpus.is_empty() {
            None
        } else {
            Some(
                gpus.iter()
                    .enumerate()
                    .map(|(i, g)| {
                        cfg.context
                            .gpu_memory_mib_per_device
                            .get(i)
                            .copied()
                            .or(cfg.context.gpu_memory_mib)
                            .map(|m| {
                                (m as u64)
                                    .saturating_mul(1024 * 1024)
                                    .min(g.free_bytes as u64)
                            })
                            .unwrap_or(g.free_bytes as u64)
                    })
                    .fold(0u64, u64::saturating_add),
            )
        };
        let candidates: Vec<_> = if let Some(gpu_budget) = gpu_budget {
            catalog::CATALOG
                .iter()
                .filter(|m| {
                    if m.cpu_only {
                        return false;
                    }
                    let (vram, ram) = catalog::estimate_on_devices(
                        m,
                        cfg.ctx_size,
                        cfg.slots,
                        &cfg.context,
                        &gpus,
                    );
                    vram <= gpu_budget && ram <= ram_budget
                })
                .collect()
        } else {
            catalog::CATALOG
                .iter()
                .filter(|m| {
                    catalog::estimate_with_options(m, cfg.ctx_size, cfg.slots, &cfg.context, None).1
                        <= ram_budget
                })
                .collect()
        };
        let choices = candidates;
        if choices.is_empty() {
            bail!(
                "no catalog model fits the available memory at ctx={} and slots={}; reduce --ctx-size or --slots",
                cfg.ctx_size,
                cfg.slots
            );
        }
        eprintln!(
            "\nRecommended {:?} models (context {}, {} slot(s)):",
            cfg.backend, cfg.ctx_size, cfg.slots
        );
        for (i, spec) in choices.iter().enumerate() {
            let estimates =
                catalog::estimate_on_devices(spec, cfg.ctx_size, cfg.slots, &cfg.context, &gpus);
            let memory = if !gpus.is_empty() {
                estimates.0
            } else {
                estimates.1
            };
            let speed = if !gpus.is_empty() {
                format!("CUDA; RAM {}", human_bytes(estimates.1))
            } else if spec.cpu_only {
                "CPU hybrid; benchmark for throughput".to_string()
            } else if spec.recurrent_layers > 0 {
                "Hybrid model; benchmark for throughput".to_string()
            } else {
                format!("~{:.1} tok/s", hw.est_tokens_per_sec(spec.size_bytes))
            };
            eprintln!(
                "  {}. {:<20} disk {:>10}, {} {:>10}, {}{}",
                i + 1,
                spec.id,
                human_bytes(spec.size_bytes),
                if !gpus.is_empty() { "VRAM" } else { "RAM" },
                human_bytes(memory),
                speed,
                if download::is_downloaded(spec, &models_dir) {
                    " (downloaded)"
                } else {
                    ""
                }
            );
        }
        if gpus.is_empty() {
            eprintln!(
                "Speed estimates are for short-context decode; longer prompts take more time."
            );
        }
        cfg.model = Some(
            choose_model(&mut io::stdin().lock(), &mut io::stderr().lock(), &choices)?
                .id
                .to_string(),
        );
    }

    let query = cfg.model.as_deref().context("no model selected")?;
    let rt = tokio::runtime::Runtime::new().context("failed to start async runtime")?;
    let (path, model_id) = if let Some(spec) = catalog::find_model(query) {
        let path = rt.block_on(download::download_model(spec, &models_dir))?;
        cfg.model = Some(spec.id.to_string());
        (path, spec.id.to_string())
    } else {
        // Resolve a custom file once so later launches can use another cwd.
        let path = PathBuf::from(query).canonicalize().with_context(|| {
            format!("unknown model or missing GGUF file {query:?}; see `lmrs models`")
        })?;
        let model_id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("local-model")
            .to_string();
        cfg.model = Some(
            path.to_str()
                .context("model path is not valid UTF-8")?
                .to_string(),
        );
        (path, model_id)
    };
    rt.block_on(start(&path, &model_id, cfg, &hw, &gpus, plan_only))
}

fn select_backend(cfg: &mut Config) -> Result<Vec<GpuInfo>> {
    if cfg.backend == Backend::Cpu {
        return Ok(Vec::new());
    }
    let gpus = match backend::devices() {
        Ok(gpus) => gpus
            .into_iter()
            .filter(|g| g.supported())
            .collect::<Vec<_>>(),
        Err(err) if cfg.backend == Backend::Auto => {
            eprintln!("CUDA unavailable: {err:#}; selecting CPU");
            Vec::new()
        }
        Err(err) => return Err(err),
    };
    if gpus.is_empty() {
        if cfg.backend == Backend::Cuda {
            bail!("no supported CUDA GPU is available; use --backend cpu or a CUDA-enabled build");
        }
        cfg.backend = Backend::Cpu;
        return Ok(Vec::new());
    }
    if cfg.backend == Backend::Auto
        && cfg.context.gpu_devices.is_none()
        && io::stdin().is_terminal()
    {
        eprintln!("\nCompute device:\n  0. CPU");
        for (i, gpu) in gpus.iter().enumerate() {
            eprintln!(
                "  {}. CUDA {}: {} ({} free / {} VRAM)",
                i + 1,
                gpu.index,
                gpu.name,
                human_bytes(gpu.free_bytes as u64),
                human_bytes(gpu.total_bytes as u64)
            );
        }
        eprintln!("  all. All listed GPUs (one model distributed across devices)");
        let selected = choose_devices(&mut io::stdin().lock(), &mut io::stderr().lock(), &gpus)?;
        if let Some(first) = selected.first() {
            cfg.gpu_device = first.index;
            cfg.context.gpu_devices = Some(
                selected
                    .iter()
                    .map(|g| g.index.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
            );
            cfg.backend = Backend::Cuda;
        } else {
            cfg.backend = Backend::Cpu;
            return Ok(Vec::new());
        }
    }
    if cfg.backend == Backend::Auto && cfg.context.gpu_devices.is_none() && gpus.len() > 1 {
        cfg.context.gpu_devices = Some("auto".into());
    }
    cfg.backend = Backend::Cuda;
    let selected =
        backend::select_devices(&gpus, cfg.context.gpu_devices.as_deref(), cfg.gpu_device)?;
    anyhow::ensure!(
        cfg.context.gpu_memory_mib_per_device.is_empty()
            || cfg.context.gpu_memory_mib_per_device.len() == selected.len(),
        "per-GPU budgets must match selected devices"
    );
    cfg.gpu_device = selected[0].index;
    Ok(selected)
}

fn choose_devices<'a>(
    input: &mut impl BufRead,
    output: &mut impl Write,
    gpus: &'a [GpuInfo],
) -> Result<Vec<&'a GpuInfo>> {
    loop {
        let default = if gpus.len() > 1 { "all" } else { "1" };
        write!(
            output,
            "Select device(s) [{default}] (e.g. 1,2; 0 for CPU, q to cancel): "
        )?;
        output.flush()?;
        let mut line = String::new();
        if input.read_line(&mut line)? == 0 || matches!(line.trim(), "q" | "quit") {
            bail!("device selection cancelled");
        }
        let value = if line.trim().is_empty() {
            default
        } else {
            line.trim()
        };
        if value == "0" {
            return Ok(Vec::new());
        }
        if value.eq_ignore_ascii_case("all") {
            return Ok(gpus.iter().collect());
        }
        if let Ok(indices) = value
            .split(',')
            .map(|s| s.trim().parse::<usize>())
            .collect::<std::result::Result<Vec<_>, _>>()
        {
            let mut seen = std::collections::HashSet::new();
            if indices
                .iter()
                .all(|&i| i > 0 && i <= gpus.len() && seen.insert(i))
            {
                return Ok(indices.into_iter().map(|i| &gpus[i - 1]).collect());
            }
        }
        writeln!(
            output,
            "Enter 0 for CPU, all, or unique GPU menu numbers from 1 to {}.",
            gpus.len()
        )?;
    }
}

fn choose_model<'a>(
    input: &mut impl BufRead,
    output: &mut impl Write,
    choices: &[&'a ModelSpec],
) -> Result<&'a ModelSpec> {
    loop {
        write!(output, "Select a model [1] (number or id, q to cancel): ")?;
        output.flush()?;
        let mut line = String::new();
        if input.read_line(&mut line)? == 0 || matches!(line.trim(), "q" | "quit") {
            bail!("model selection cancelled");
        }
        let selection = line.trim();
        let model = if selection.is_empty() {
            choices.first().copied()
        } else if let Ok(number) = selection.parse::<usize>() {
            number.checked_sub(1).and_then(|i| choices.get(i)).copied()
        } else {
            choices.iter().find(|m| m.id == selection).copied()
        };
        if let Some(model) = model {
            return Ok(model);
        }
        writeln!(
            output,
            "Enter a number from 1 to {}, a listed model id, or q.",
            choices.len()
        )?;
    }
}

async fn start(
    path: &Path,
    model_id: &str,
    mut cfg: Config,
    hw: &Hardware,
    selected_gpus: &[GpuInfo],
    plan_only: bool,
) -> Result<()> {
    // Reserve the endpoint before allocating model/KV memory. Failed startup
    // must not replace a previously working configuration.
    let listener = if plan_only {
        None
    } else {
        Some(
            tokio::net::TcpListener::bind((cfg.host.as_str(), cfg.port))
                .await
                .with_context(|| format!("failed to bind {}:{}", cfg.host, cfg.port))?,
        )
    };
    let threads = if cfg.threads == 0 {
        hw.default_threads()
    } else {
        cfg.threads
    };
    eprintln!(
        "Loading {} from {} (ctx={}, slots={}, threads={})...",
        model_id,
        path.display(),
        cfg.ctx_size,
        cfg.slots,
        threads
    );
    let started = Instant::now();
    let mut runtime_options = cfg.context.clone();
    let dynamic_devices = cfg
        .context
        .gpu_devices
        .as_deref()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("auto"))
        && cfg.context.gpu_memory_mib_per_device.is_empty()
        && cfg.context.gpu_layer_split.is_empty();
    if !selected_gpus.is_empty() && !dynamic_devices {
        runtime_options.gpu_devices = Some(
            selected_gpus
                .iter()
                .map(|g| g.index.to_string())
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    let mut model = Model::open_with_options(path, cfg.ctx_size, runtime_options)?;
    if plan_only {
        eprintln!("RoPE: {:?}", model.rope.info);
        model
            .estimate_memory(cfg.backend, cfg.gpu_device, cfg.slots)?
            .report();
        return Ok(());
    }
    model.set_backend(cfg.backend, cfg.gpu_device, cfg.slots)?;
    let loaded_secs = started.elapsed().as_secs_f64();
    cfg.ctx_size = model.max_ctx;
    eprintln!(
        "RoPE: {:?}, factor {:.4}, original context {}, configured context {}",
        model.rope.info.scaling,
        model.rope.info.factor,
        model.rope.info.original_context,
        model.max_ctx
    );
    if model.max_ctx > 131072.max(model.rope.info.model_context) {
        eprintln!("Long-context extrapolation: validate model quality for your workload.");
    }
    let model_cfg = &model.cfg;
    let kv_bytes = model
        .memory_plan
        .as_ref()
        .context("missing memory plan")?
        .kv_bytes as u64;
    let model_bytes = model.gguf.mmap.len() as u64;
    eprintln!(
        "Model loaded in {:.2}s ({} layers, hidden {}, {} heads / {} KV heads, vocab {})",
        loaded_secs,
        model_cfg.n_layers,
        model_cfg.hidden_size,
        model_cfg.n_heads,
        model_cfg.n_kv_heads,
        model_cfg.vocab_size
    );
    eprintln!(
        "Memory: model file {}, KV cache {} total for {} slot(s) at ctx {} ({:?})",
        human_bytes(model_bytes),
        human_bytes(kv_bytes),
        cfg.slots,
        cfg.ctx_size,
        cfg.backend
    );
    if cfg.backend == Backend::Cpu && model_bytes.saturating_add(kv_bytes) > hw.mem_available_bytes
    {
        eprintln!(
            "warning: model + KV cache ({}) exceeds currently available RAM ({}); reduce ctx_size/slots or free memory",
            human_bytes(model_bytes.saturating_add(kv_bytes)),
            human_bytes(hw.mem_available_bytes)
        );
    }
    let engine = engine::spawn_engine(model, model_id.to_string(), cfg.slots, threads)?;
    cfg.save()?;
    eprintln!(
        "Saved configuration to {}",
        config::config_path()?.display()
    );
    server::run_server(
        engine,
        listener.context("listener was not bound")?,
        cfg.enable_thinking,
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_selection_and_saved_overrides() {
        let devices = vec![GpuInfo {
            index: 2,
            name: "Test GPU".into(),
            free_bytes: 16 << 30,
            total_bytes: 16 << 30,
            compute_major: 7,
            compute_minor: 5,
        }];
        assert!(
            choose_devices(&mut "0\n".as_bytes(), &mut Vec::new(), &devices)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            choose_devices(&mut "bad\n99\n\n".as_bytes(), &mut Vec::new(), &devices).unwrap()[0]
                .index,
            2
        );
        assert!(choose_devices(&mut "q\n".as_bytes(), &mut Vec::new(), &devices).is_err());
        let cfg = ServerArgs {
            backend: Some(Backend::Cuda),
            gpu_device: Some(2),
            ..Default::default()
        }
        .apply(Config::default());
        let loaded: Config = toml::from_str(&toml::to_string(&cfg).unwrap()).unwrap();
        assert_eq!(loaded.backend, Backend::Cuda);
        assert_eq!(loaded.gpu_device, 2);
        assert_eq!(
            ServerArgs::default().apply(loaded.clone()).backend,
            Backend::Cuda
        );
        assert_eq!(
            ServerArgs {
                select_backend: true,
                ..Default::default()
            }
            .apply(loaded)
            .backend,
            Backend::Auto
        );
    }

    #[test]
    fn explicit_options_override_saved_values_without_resetting_others() {
        let saved: Config = toml::from_str("model='qwen3-4b-q4_k_m'\nport=9090\nctx_size=8192\nslots=1\nthreads=6\nenable_thinking=true").unwrap();
        let untouched = ServerArgs::default().apply(saved.clone());
        assert_eq!(
            toml::to_string(&untouched).unwrap(),
            toml::to_string(&saved).unwrap()
        );
        let cfg = ServerArgs {
            model: Some("qwen3-0.6b-q8_0".into()),
            port: Some(8081),
            threads: Some(0),
            no_thinking: true,
            ..Default::default()
        }
        .apply(saved);
        assert_eq!(cfg.model.as_deref(), Some("qwen3-0.6b-q8_0"));
        assert_eq!(
            (cfg.port, cfg.ctx_size, cfg.slots, cfg.threads),
            (8081, 8192, 1, 0)
        );
        assert!(!cfg.enable_thinking);
        let cfg = ServerArgs {
            thinking: true,
            select_model: true,
            ..Default::default()
        }
        .apply(cfg);
        assert!(cfg.enable_thinking && cfg.model.is_none());
        assert_eq!(cfg.port, 8081);
    }

    #[test]
    fn selection_handles_default_invalid_input_ids_and_cancellation() {
        let choices = vec![&catalog::CATALOG[0], &catalog::CATALOG[1]];
        for (input, expected) in [("\n", 0), ("0\n999\n2\n", 1), ("qwen3-0.6b-q8_0\n", 0)] {
            assert_eq!(
                choose_model(&mut input.as_bytes(), &mut Vec::new(), &choices)
                    .unwrap()
                    .id,
                choices[expected].id
            );
        }
        for input in ["", "q\n"] {
            assert!(choose_model(&mut input.as_bytes(), &mut Vec::new(), &choices).is_err());
        }
    }
}
