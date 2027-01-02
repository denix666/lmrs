//! Hardware-independent, measured setup. Existing compute settings are never
//! inputs to the search; a configuration is committed only by successful startup.
use crate::{
    backend::{self, Backend, GpuInfo},
    bench,
    catalog::{self, ModelSpec},
    config::{self, Config, ConfigSnapshot},
    download,
    hardware::{Hardware, human_bytes},
    memory::MemoryPlan,
    model::Model,
    options::{ContextOptions, GpuLayerPolicy, GpuLayers, GpuSplit, GpuWeightType, KvType},
    startup::ServerArgs,
};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeSet, HashSet},
    io::{self, BufRead, IsTerminal, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

pub const MIN_CONTEXT: usize = 32 * 1024;
const MIB: u64 = 1024 * 1024;
const BASE_TRIAL_LIMIT: usize = 64;
const TRIAL_TIMEOUT: Duration = Duration::from_secs(120);
const TARGET_DECODE: f64 = 5.0;
const TARGET_PREFILL: f64 = 20.0;

fn minimum_context(requested: Option<usize>) -> Result<usize> {
    let context = requested.unwrap_or(MIN_CONTEXT);
    ensure!(
        context >= MIN_CONTEXT,
        "--optimize never considers contexts below 32768 (32k) tokens"
    );
    Ok(context)
}

pub struct Optimization {
    pub config: Config,
    pub snapshot: ConfigSnapshot,
}

#[derive(Serialize, Deserialize)]
struct ProbeRequest {
    config: Config,
    model_path: PathBuf,
    prompt_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Measurement {
    prompt_tokens: usize,
    decode_steps: usize,
    prefill_tps: f64,
    decode_tps: f64,
    prefill_seconds: f64,
    memory: MemoryPlan,
}

#[derive(Clone, Serialize)]
struct Evaluation {
    config: Config,
    measurements: Vec<Measurement>,
    verification_failed: bool,
}

impl Evaluation {
    fn rates(&self) -> (f64, f64) {
        self.measurements
            .iter()
            .fold((f64::INFINITY, f64::INFINITY), |(p, d), m| {
                (p.min(m.prefill_tps), d.min(m.decode_tps))
            })
    }
    fn responsive(&self) -> bool {
        let (p, d) = self.rates();
        p >= TARGET_PREFILL && d >= TARGET_DECODE
    }
    fn reply_cost(&self) -> f64 {
        let (p, d) = self.rates();
        // A representative 512-token prompt and 64-token answer, not a promise
        // of latency at the configured maximum context. Prefer F16 over lossy
        // Q8 KV unless its measured advantage is meaningful.
        (512.0 / p.max(0.001) + 64.0 / d.max(0.001))
            * if self.config.context.kv_cache_type == KvType::Q8 {
                1.08
            } else {
                1.0
            }
    }
}

#[derive(Serialize)]
struct Failure {
    model: String,
    profile: String,
    error: String,
}

struct Planned {
    config: Config,
    memory: MemoryPlan,
}

#[derive(Debug)]
struct Candidate {
    selection: String,
    path: PathBuf,
    spec: Option<&'static ModelSpec>,
    n_layers: usize,
}

impl Candidate {
    fn catalog(spec: &'static ModelSpec, models_dir: &Path) -> Self {
        Self {
            selection: spec.id.into(),
            path: config::model_path(models_dir, spec.id),
            spec: Some(spec),
            n_layers: spec.n_layers,
        }
    }

    fn needs_download(&self, models_dir: &Path) -> bool {
        self.spec
            .is_some_and(|spec| !download::is_downloaded(spec, models_dir))
    }
}

fn select_candidates(
    query: Option<&str>,
    models_dir: &Path,
    hw: &Hardware,
    gpus: &[GpuInfo],
    minimum: usize,
) -> Result<Vec<Candidate>> {
    let Some(query) = query else {
        return Ok(model_candidates(hw, gpus, minimum)
            .into_iter()
            .map(|spec| Candidate::catalog(spec, models_dir))
            .collect());
    };
    if let Some(spec) = catalog::find_model(query) {
        ensure!(
            minimum <= spec.context as usize,
            "selected model {} supports {} context tokens, below the requested minimum {minimum}",
            spec.id,
            spec.context
        );
        // Explicit selection bypasses the catalog's capacity screen and family
        // deduplication. Exact plans still enforce all memory budgets.
        return Ok(vec![Candidate::catalog(spec, models_dir)]);
    }
    let path = Path::new(query).canonicalize().with_context(|| {
        format!("unknown model or missing GGUF file {query:?}; see `lmrs models`")
    })?;
    ensure!(
        path.is_file(),
        "model path is not a file: {}",
        path.display()
    );
    let selection = path
        .to_str()
        .context("model path is not valid UTF-8")?
        .to_string();
    let model = Model::open(&path, MIN_CONTEXT)
        .with_context(|| format!("cannot optimize local GGUF {}", path.display()))?;
    ensure!(
        model.cfg.context_len >= minimum,
        "selected model supports {} context tokens, below the requested minimum {minimum}",
        model.cfg.context_len
    );
    Ok(vec![Candidate {
        selection,
        path,
        spec: None,
        n_layers: model.cfg.n_layers,
    }])
}

fn candidate_path<'a>(candidates: &'a [Candidate], cfg: &Config) -> Result<&'a Path> {
    let selection = cfg.model.as_deref().context("missing selected model")?;
    candidates
        .iter()
        .find(|candidate| candidate.selection == selection)
        .map(|candidate| candidate.path.as_path())
        .context("profile references a model outside the optimization candidates")
}

fn confirm(
    input: &mut impl BufRead,
    output: &mut impl Write,
    prompt: &str,
    default: bool,
) -> Result<bool> {
    loop {
        write!(
            output,
            "{prompt} [{}]: ",
            if default { "Y/n" } else { "y/N" }
        )?;
        output.flush()?;
        let mut line = String::new();
        ensure!(
            input.read_line(&mut line)? > 0,
            "optimization cancelled: input closed"
        );
        match line.trim().to_ascii_lowercase().as_str() {
            "" => return Ok(default),
            "y" | "yes" => return Ok(true),
            "n" | "no" => return Ok(false),
            "q" | "quit" => bail!("optimization cancelled; configuration preserved"),
            _ => writeln!(output, "Enter yes, no, or q to cancel.")?,
        }
    }
}

fn limits(hw: &Hardware, gpu: Option<&GpuInfo>) -> usize {
    let bytes = gpu.map_or(hw.mem_available_bytes * 4 / 5, |g| {
        let free = g.free_bytes as u64;
        free.saturating_sub((free / 10).max(128 * MIB))
    });
    (bytes / MIB).min(usize::MAX as u64) as usize
}

fn thread_counts(hw: &Hardware) -> Vec<usize> {
    let logical = hw.logical_cores.max(1);
    let physical = hw.physical_cores.max(1).min(logical);
    let mut counts = vec![physical.div_ceil(2), physical, logical.div_ceil(2), logical];
    counts.sort_unstable();
    counts.dedup();
    counts
}

fn device_groups(gpus: &[GpuInfo], layers: usize) -> Vec<Vec<GpuInfo>> {
    let mut ordered: Vec<_> = gpus
        .iter()
        .filter(|g| g.supported() && g.free_bytes > crate::memory::RESERVE)
        .cloned()
        .collect();
    ordered.sort_by(|a, b| b.free_bytes.cmp(&a.free_bytes).then(a.index.cmp(&b.index)));
    let mut groups: Vec<_> = ordered.iter().map(|g| vec![g.clone()]).collect();
    let maximum = ordered.len().min(layers);
    for n in 2..=maximum {
        groups.push(ordered[..n].to_vec());
    }
    // Include non-prefix pairs on ordinary multi-card hosts. Larger farms get
    // every individual GPU and capacity-ordered prefix without exponential search.
    if layers >= 2 {
        for a in 0..ordered.len().min(8) {
            for b in a + 1..ordered.len().min(8) {
                groups.push(vec![ordered[a].clone(), ordered[b].clone()]);
            }
        }
    }
    let mut seen = BTreeSet::new();
    groups.retain(|group| seen.insert(group.iter().map(|g| g.index).collect::<Vec<_>>()));
    groups
}

fn fresh_profile(base: &Config, candidate: &Candidate, hw: &Hardware, context: usize) -> Config {
    Config {
        host: base.host.clone(),
        port: base.port,
        model_aliases: base.model_aliases.clone(),
        constrain_tools: base.constrain_tools,
        quality_profile: base.quality_profile,
        backend: Backend::Cpu,
        model: Some(candidate.selection.clone()),
        ctx_size: context,
        slots: 1,
        threads: hw.physical_cores.max(1).min(hw.logical_cores.max(1)),
        context: ContextOptions {
            kv_cache_type: KvType::F16,
            gpu_weight_type: GpuWeightType::Native,
            ram_memory_mib: Some(limits(hw, None).max(1)),
            attention_block_size: 4096,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn raw_profiles(
    base: &Config,
    candidate: &Candidate,
    hw: &Hardware,
    gpus: &[GpuInfo],
    context: usize,
) -> Vec<Config> {
    let cpu = fresh_profile(base, candidate, hw, context);
    let mut profiles = Vec::new();
    for kv in [KvType::F16, KvType::Q8] {
        let mut cfg = cpu.clone();
        cfg.context.kv_cache_type = kv;
        profiles.push(cfg);
    }
    for group in device_groups(gpus, candidate.n_layers) {
        if group.iter().any(|g| limits(hw, Some(g)) == 0) {
            continue;
        }
        let mut cfg = cpu.clone();
        cfg.backend = Backend::Cuda;
        cfg.gpu_device = group[0].index;
        cfg.context.gpu_devices = Some(
            group
                .iter()
                .map(|g| g.index.to_string())
                .collect::<Vec<_>>()
                .join(","),
        );
        cfg.context.gpu_memory_mib_per_device = group.iter().map(|g| limits(hw, Some(g))).collect();
        cfg.context.gpu_layers = if group.len() == 1 {
            GpuLayers::Policy(GpuLayerPolicy::Auto)
        } else {
            GpuLayers::default()
        };
        let splits = if group.len() == 1 {
            vec![GpuSplit::Layer]
        } else {
            vec![GpuSplit::Auto, GpuSplit::Layer, GpuSplit::Tensor]
        };
        for split in splits {
            for kv in [KvType::F16, KvType::Q8] {
                for offload in [false, true] {
                    let mut candidate = cfg.clone();
                    candidate.context.gpu_split = split;
                    candidate.context.kv_cache_type = kv;
                    candidate.context.ram_offload = offload;
                    profiles.push(candidate);
                }
            }
        }
    }
    profiles
}

fn gpu_host_kv(plan: &MemoryPlan) -> usize {
    plan.devices
        .iter()
        .flat_map(|d| &d.kv_on_gpu)
        .filter(|&&v| !v)
        .count()
}

fn freeze_plan(mut cfg: Config, plan: &MemoryPlan) -> Config {
    cfg.context.kv_cache_type = plan.kv_type;
    if cfg.backend == Backend::Cuda {
        cfg.context.gpu_weight_type = plan.gpu_weight_type;
        cfg.context.gpu_split = plan.gpu_split;
        cfg.context.ram_offload = gpu_host_kv(plan) > 0;
        cfg.context.gpu_layers = if plan.cpu_layers > 0 {
            GpuLayers::Count(plan.gpu_layers)
        } else {
            GpuLayers::default()
        };
        if plan.gpu_split == GpuSplit::Layer && plan.devices.len() > 1 {
            cfg.context.gpu_layer_split = plan
                .devices
                .iter()
                .map(|d| d.layer_end - d.layer_start)
                .collect();
        }
    }
    cfg
}

fn plan_profiles(path: &Path, profiles: Vec<Config>) -> Result<Vec<Planned>> {
    let mut model = Model::open(path, MIN_CONTEXT)?;
    ensure!(
        model.tok.protocol().supports_tools()
            || profiles
                .iter()
                .all(|cfg| cfg.quality_profile != crate::quality::Profile::Agent),
        "agent profile requires a model with a native tool protocol"
    );
    ensure!(
        model.cfg.context_len >= MIN_CONTEXT,
        "selected model supports {} context tokens, below the optimizer minimum {MIN_CONTEXT}",
        model.cfg.context_len
    );
    let mut planned = Vec::new();
    let mut unique = HashSet::new();
    for cfg in profiles {
        ensure!(
            cfg.ctx_size >= MIN_CONTEXT,
            "optimizer generated a context below 32k"
        );
        if cfg.ctx_size > model.cfg.context_len {
            continue;
        }
        model.set_context(cfg.ctx_size, cfg.context.clone())?;
        if let Ok(memory) = model.estimate_memory(cfg.backend, cfg.gpu_device, cfg.slots) {
            let cfg = freeze_plan(cfg, &memory);
            if unique.insert(serde_json::to_string(&cfg)?) {
                planned.push(Planned {
                    config: cfg,
                    memory,
                });
            }
        }
    }
    Ok(planned)
}

fn initial_plans(
    mut plans: Vec<Planned>,
    calibration: &[Evaluation],
    baseline: bool,
) -> Vec<Planned> {
    plans.sort_by_key(|p| {
        (
            p.memory.cpu_layers,
            gpu_host_kv(&p.memory),
            p.memory.kv_type == KvType::Q8,
            p.memory.required_ram_bytes,
        )
    });
    let cpu_cost = calibration
        .iter()
        .filter(|e| !e.verification_failed && e.config.backend == Backend::Cpu)
        .map(Evaluation::reply_cost)
        .reduce(f64::min)
        .unwrap_or(100.0);
    let device_cost = |index: usize| {
        let device = index.to_string();
        calibration
            .iter()
            .filter(|e| {
                !e.verification_failed
                    && e.config.context.gpu_devices.as_deref() == Some(device.as_str())
            })
            .map(Evaluation::reply_cost)
            .reduce(f64::min)
            .unwrap_or(cpu_cost)
    };
    if !baseline {
        let cost = |p: &Planned| {
            if p.config.backend == Backend::Cpu {
                return cpu_cost;
            }
            let total = p.memory.cpu_layers + p.memory.gpu_layers;
            let cpu_fraction = p.memory.cpu_layers as f64 / total.max(1) as f64;
            let gpu_cost = p
                .memory
                .devices
                .iter()
                .map(|d| device_cost(d.index) * (d.layer_end - d.layer_start).max(1) as f64)
                .sum::<f64>()
                / p.memory
                    .devices
                    .iter()
                    .map(|d| (d.layer_end - d.layer_start).max(1))
                    .sum::<usize>()
                    .max(1) as f64;
            cpu_cost * cpu_fraction + gpu_cost * (1.0 - cpu_fraction)
        };
        plans.sort_by(|a, b| cost(a).total_cmp(&cost(b)));
    }
    // Calibrate individual GPUs before selecting layouts for larger models.
    // Later rounds keep CPU, resident/staged single-GPU, layer multi-GPU and
    // parallel multi-GPU representatives, leaving room for other model sizes.
    let mut seen = HashSet::new();
    plans
        .into_iter()
        .filter(|p| {
            let key = if p.config.backend == Backend::Cpu {
                "cpu".into()
            } else if p.memory.devices.len() == 1 && baseline {
                format!("gpu-{}", p.memory.devices[0].index)
            } else if p.memory.devices.len() == 1 {
                format!("single-staged-{}", gpu_host_kv(&p.memory) > 0)
            } else {
                format!("multi-parallel-{}", p.memory.gpu_split != GpuSplit::Layer)
            };
            seen.insert(key)
        })
        .collect()
}

fn model_candidates(hw: &Hardware, gpus: &[GpuInfo], context: usize) -> Vec<&'static ModelSpec> {
    let capacity = (limits(hw, None) as u64 * MIB).saturating_add(
        gpus.iter()
            .filter(|g| g.supported())
            .map(|g| limits(hw, Some(g)) as u64 * MIB)
            .sum::<u64>(),
    );
    let mut models: Vec<_> = catalog::CATALOG
        .iter()
        .filter(|m| {
            if context > m.context as usize {
                return false;
            }
            let kv = (m.n_layers - m.recurrent_layers) as u64
                * m.n_kv_heads as u64
                * context as u64
                * KvType::Q8.row_bytes(m.head_dim).unwrap_or(usize::MAX) as u64
                * 2;
            // Only an optimistic capacity screen. Actual plans, never this estimate,
            // decide whether a downloaded model can be benchmarked or installed.
            m.size_bytes
                .saturating_add(kv)
                .saturating_add(m.recurrent_bytes(false))
                <= capacity
        })
        .collect();
    models.sort_by(|a, b| {
        b.params_b
            .total_cmp(&a.params_b)
            .then(a.size_bytes.cmp(&b.size_bytes))
    });
    let mut families = HashSet::new();
    models.retain(|m| families.insert((m.params_b.to_bits(), m.n_layers, m.recurrent_layers)));
    // Calibrate a compact capable baseline first, then try larger model classes.
    if let Some(index) = models
        .iter()
        .enumerate()
        .filter(|(_, m)| m.params_b >= 2.0)
        .min_by_key(|(_, m)| m.size_bytes)
        .map(|(i, _)| i)
    {
        let baseline = models.remove(index);
        models.insert(0, baseline);
    }
    models
}

fn profile_label(cfg: &Config) -> String {
    format!(
        "{:?}, GPU {}, {:?} split, {:?} weights, {:?} KV, {:?} GPU layers, block {}, {} threads, {} context, {} slot(s){}",
        cfg.backend,
        cfg.context.gpu_devices.as_deref().unwrap_or("none"),
        cfg.context.gpu_split,
        cfg.context.gpu_weight_type,
        cfg.context.kv_cache_type,
        cfg.context.gpu_layers,
        cfg.context.attention_block_size,
        cfg.threads,
        cfg.ctx_size,
        cfg.slots,
        if cfg.context.ram_offload {
            ", RAM KV staging"
        } else {
            ""
        }
    )
}

/// Each worker has its own thread pool, CUDA allocations and deadline.
fn measure(cfg: &Config, path: &Path, prompt_tokens: usize) -> Result<Measurement> {
    let request = ProbeRequest {
        config: cfg.clone(),
        model_path: path.into(),
        prompt_tokens,
    };
    let measured: Measurement = run_worker("optimize-probe", &request, TRIAL_TIMEOUT)?;
    ensure!(
        measured.memory.context == cfg.ctx_size
            && measured.memory.slots == cfg.slots
            && measured.memory.context >= MIN_CONTEXT
            && measured.decode_steps > 0
            && measured.prefill_tps.is_finite()
            && measured.prefill_tps > 0.0
            && measured.decode_tps.is_finite()
            && measured.decode_tps > 0.0,
        "benchmark did not produce a valid complete measurement"
    );
    Ok(measured)
}

pub(crate) fn run_worker<T: serde::de::DeserializeOwned>(
    command: &str,
    request: &impl Serialize,
    timeout: Duration,
) -> Result<T> {
    let mut child = Command::new(std::env::current_exe()?)
        .arg(command)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_remove("LMRS_PROFILE")
        .env_remove("LMRS_TRACE_TOKENS")
        .spawn()
        .context("start isolated optimization worker")?;
    let stdout = child.stdout.take().context("missing benchmark output")?;
    let stderr = child
        .stderr
        .take()
        .context("missing benchmark diagnostics")?;
    fn drain(mut reader: impl Read) -> io::Result<(Vec<u8>, bool)> {
        let mut saved = Vec::new();
        let mut overflow = false;
        const LIMIT: usize = 8 * 1024 * 1024;
        let mut buffer = [0u8; 8192];
        loop {
            let n = reader.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            let keep = n.min(LIMIT.saturating_sub(saved.len()));
            saved.extend_from_slice(&buffer[..keep]);
            overflow |= keep < n;
        }
        Ok((saved, overflow))
    }
    let out = std::thread::spawn(move || drain(stdout));
    let err = std::thread::spawn(move || drain(stderr));
    let input_result = (|| -> Result<()> {
        let mut input = child.stdin.take().context("missing benchmark input")?;
        input.write_all(&serde_json::to_vec(request)?)?;
        Ok(())
    })();
    let started = Instant::now();
    let status = loop {
        if input_result.is_err() || started.elapsed() >= timeout {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = out.join();
                let _ = err.join();
                return Err(error.into());
            }
        }
    };
    let output = out
        .join()
        .map_err(|_| anyhow::anyhow!("benchmark output reader failed"))??;
    let diagnostics = err
        .join()
        .map_err(|_| anyhow::anyhow!("benchmark diagnostic reader failed"))??;
    input_result?;
    let status = status.with_context(|| {
        format!(
            "{command} exceeded its {}-second trial limit",
            timeout.as_secs()
        )
    })?;
    ensure!(
        status.success(),
        "{command} failed: {}",
        String::from_utf8_lossy(&diagnostics.0)
    );
    ensure!(
        !output.1,
        "{command} report exceeded the 8 MiB output budget"
    );
    serde_json::from_slice(&output.0).context("invalid optimization worker result")
}

pub fn probe() -> Result<()> {
    let request: ProbeRequest = serde_json::from_reader(io::stdin().lock())?;
    request.config.validate()?;
    ensure!(
        request.config.ctx_size >= MIN_CONTEXT,
        "optimization requires at least 32k context"
    );
    ensure!(
        (128..=512).contains(&request.prompt_tokens),
        "invalid optimization probe length"
    );
    let cfg = request.config;
    let result = bench::run_profile(
        &request.model_path,
        32,
        request.prompt_tokens,
        cfg.threads,
        cfg.backend,
        cfg.gpu_device,
        cfg.context,
        Some(cfg.ctx_size),
        cfg.slots,
    )?;
    ensure!(
        !result.text.trim().is_empty() && result.decode_steps > 0,
        "model produced no usable benchmark output"
    );
    let measurement = Measurement {
        prompt_tokens: result.prompt_tokens,
        decode_steps: result.decode_steps,
        prefill_tps: result.prompt_tokens as f64 / result.prefill_secs.max(1e-9),
        decode_tps: result.decode_steps as f64 / result.decode_secs.max(1e-9),
        prefill_seconds: result.prefill_secs,
        memory: result.memory,
    };
    serde_json::to_writer(io::stdout().lock(), &measurement)?;
    Ok(())
}

fn capacity_priority(cfg: &Config) -> f32 {
    cfg.model
        .as_deref()
        .and_then(catalog::find_model)
        .map_or(0.0, |m| m.params_b)
}

fn better(a: &Evaluation, b: &Evaluation) -> bool {
    if a.responsive() != b.responsive() {
        return a.responsive();
    }
    if a.responsive() && capacity_priority(&a.config) != capacity_priority(&b.config) {
        return capacity_priority(&a.config) > capacity_priority(&b.config);
    }
    let (ac, bc) = (a.reply_cost(), b.reply_cost());
    if (ac - bc).abs() <= bc * 0.03 {
        if a.config.ctx_size != b.config.ctx_size {
            return a.config.ctx_size > b.config.ctx_size;
        }
        if a.config.slots != b.config.slots {
            return a.config.slots > b.config.slots;
        }
    }
    ac < bc
}

fn best_verified_index(evaluations: &[Evaluation]) -> Option<usize> {
    evaluations
        .iter()
        .enumerate()
        .filter(|(_, e)| !e.verification_failed && e.measurements.len() > 1)
        .fold(None::<usize>, |best, (i, candidate)| {
            if best.is_none_or(|j| better(candidate, &evaluations[j])) {
                Some(i)
            } else {
                best
            }
        })
}

fn next_verification(evaluations: &[Evaluation]) -> Option<usize> {
    let verified = best_verified_index(evaluations);
    let attempts = |model: &Option<String>| {
        evaluations
            .iter()
            .filter(|e| {
                e.config.model == *model && (e.measurements.len() > 1 || e.verification_failed)
            })
            .count()
    };
    evaluations
        .iter()
        .enumerate()
        .filter(|(_, e)| {
            !e.verification_failed
                && e.measurements.len() == 1
                && verified.is_none_or(|i| better(e, &evaluations[i]))
        })
        .fold(None::<usize>, |best, (i, candidate)| {
            if best.is_none_or(|j| {
                let count = attempts(&candidate.config.model);
                let previous = attempts(&evaluations[j].config.model);
                count < previous || (count == previous && better(candidate, &evaluations[j]))
            }) {
                Some(i)
            } else {
                best
            }
        })
}

fn verify_candidates(
    evaluations: &mut [Evaluation],
    failures: &mut Vec<Failure>,
    trials: &mut usize,
    trial_limit: usize,
    maximum: usize,
    mut probe: impl FnMut(&Config) -> Result<Measurement>,
) -> Option<usize> {
    for _ in 0..maximum.min(trial_limit.saturating_sub(*trials)) {
        let Some(i) = next_verification(evaluations) else {
            break;
        };
        let cfg = evaluations[i].config.clone();
        eprintln!(
            "Verifying {} with a longer prompt...",
            cfg.model.as_deref().unwrap_or("model")
        );
        *trials += 1;
        match probe(&cfg) {
            Ok(measurement) => evaluations[i].measurements.push(measurement),
            Err(error) => {
                evaluations[i].verification_failed = true;
                failures.push(Failure {
                    model: cfg.model.unwrap_or_default(),
                    profile: "longer-prompt verification".into(),
                    error: format!("{error:#}"),
                });
            }
        }
    }
    best_verified_index(evaluations)
}

fn refinements(best: &Evaluation, hw: &Hardware) -> Vec<Config> {
    let mut variants = Vec::new();
    for threads in thread_counts(hw) {
        let mut cfg = best.config.clone();
        cfg.threads = threads;
        variants.push(cfg);
    }
    for block in [1024, 16384] {
        let mut cfg = best.config.clone();
        cfg.context.attention_block_size = block;
        variants.push(cfg);
    }
    for kv in [KvType::F16, KvType::Q8] {
        let mut cfg = best.config.clone();
        cfg.context.kv_cache_type = kv;
        variants.push(cfg);
    }
    if best.config.backend == Backend::Cpu {
        let mut cfg = best.config.clone();
        cfg.context.kv_cache_type = KvType::F32;
        variants.push(cfg);
    } else {
        for weight in [GpuWeightType::Native, GpuWeightType::F16] {
            let mut cfg = best.config.clone();
            cfg.context.gpu_weight_type = weight;
            if best.measurements[0].memory.devices.len() == 1 {
                cfg.context.gpu_layers = GpuLayers::Policy(GpuLayerPolicy::Auto);
            }
            variants.push(cfg);
        }
        if best.measurements[0].memory.devices.len() > 1 {
            for split in [GpuSplit::Layer, GpuSplit::Tensor, GpuSplit::Expert] {
                let mut cfg = best.config.clone();
                cfg.context.gpu_layer_split.clear();
                cfg.context.gpu_split = split;
                variants.push(cfg);
            }
        } else if let GpuLayers::Count(count) = best.config.context.gpu_layers {
            let mut cfg = best.config.clone();
            cfg.context.gpu_layers = GpuLayers::Count((count * 3 / 4).max(1));
            variants.push(cfg);
        }
    }
    let mut parallel = best.config.clone();
    parallel.slots = 2;
    variants.push(parallel);
    if let Some(larger) = best.config.ctx_size.checked_mul(2) {
        let mut cfg = best.config.clone();
        cfg.ctx_size = larger;
        variants.push(cfg);
    }
    for cfg in &mut variants {
        if best.measurements[0].memory.devices.len() > 1 && cfg.context.gpu_split == GpuSplit::Layer
        {
            cfg.context.gpu_layer_split.clear();
        }
    }
    variants
}

pub fn run(args: &ServerArgs) -> Result<Optimization> {
    ensure!(
        io::stdin().is_terminal(),
        "--optimize is an interactive setup wizard; run it in a terminal"
    );
    let minimum = minimum_context(args.ctx_size)?;
    let snapshot = ConfigSnapshot::read(&config::config_path()?)?;
    let mut base = snapshot.fresh_config();
    base.model_aliases = args.model_aliases.clone();
    base.constrain_tools = args.constrain_tools;
    base.quality_profile = args.quality_profile.unwrap_or_default();
    if let Some(host) = &args.host {
        base.host = host.clone();
    }
    if let Some(port) = args.port {
        base.port = port;
    }
    base.ctx_size = minimum;
    base.validate()?;
    // Fail before downloads/measurements if successful startup would be blocked.
    drop(std::net::TcpListener::bind((base.host.as_str(), base.port)).with_context(||
        format!("cannot start on {}:{}; stop the process using this address before --optimize. For the provided user service: systemctl --user stop lmrs.service. Use --port to select a different address", base.host, base.port))?);
    let hw = Hardware::detect();
    let gpus = match backend::devices() {
        Ok(gpus) => gpus
            .into_iter()
            .filter(GpuInfo::supported)
            .collect::<Vec<_>>(),
        Err(error) => {
            eprintln!("CUDA unavailable ({error:#}); evaluating CPU profiles.");
            Vec::new()
        }
    };
    eprintln!("\nAutomatic setup: fresh compute settings; minimum context {minimum} tokens.");
    for line in hw.summary_lines_with_gpus(!gpus.is_empty()) {
        eprintln!("  {line}");
    }
    eprintln!(
        "Using current free memory with RAM/VRAM headroom. Other running workloads affect the result."
    );
    let models_dir = config::ensure_models_dir()?;
    let candidates = select_candidates(args.model.as_deref(), &models_dir, &hw, &gpus, minimum)?;
    let fixed_model = args.model.is_some();
    if fixed_model {
        eprintln!(
            "Optimizing only the selected model: {}",
            candidates[0].selection
        );
    }
    let trial_limit = BASE_TRIAL_LIMIT.max(gpus.len() + candidates.len() * 7 + 26);
    eprintln!(
        "Comparing CPU, individual GPUs and supported multi-GPU layouts. Up to {trial_limit} bounded benchmarks."
    );
    ensure!(
        !candidates.is_empty(),
        "no catalog model has a plausible memory fit at {minimum} tokens; free memory or use more capable hardware"
    );
    let missing: Vec<_> = candidates
        .iter()
        .filter(|m| m.needs_download(&models_dir))
        .filter_map(|m| m.spec)
        .collect();
    let mut input = io::stdin().lock();
    let mut output = io::stderr().lock();
    let allow_download = if missing.is_empty() {
        false
    } else {
        writeln!(output, "Missing candidates (downloaded only if needed):")?;
        for model in &missing {
            writeln!(output, "  {}: {}", model.id, human_bytes(model.size_bytes))?;
        }
        let maximum = missing
            .iter()
            .fold(0u64, |sum, model| sum.saturating_add(model.size_bytes));
        writeln!(
            output,
            "  Maximum download: {}. Candidates are downloaded lazily, only while needed.",
            human_bytes(maximum)
        )?;
        confirm(
            &mut input,
            &mut output,
            if fixed_model {
                "Download the selected model? No cancels optimization"
            } else {
                "Allow downloading candidates for comparison? No uses existing models only"
            },
            false,
        )?
    };
    ensure!(
        !fixed_model || missing.is_empty() || allow_download,
        "selected model is not downloaded; optimization cancelled; configuration preserved"
    );
    ensure!(
        confirm(
            &mut input,
            &mut output,
            "Start hardware measurements? This can take several minutes",
            true
        )?,
        "optimization cancelled; configuration preserved"
    );
    drop(output);
    let rt = tokio::runtime::Runtime::new()?;
    let mut evaluations = Vec::new();
    let mut calibration = Vec::new();
    let mut failures = Vec::new();
    let mut trials = 0;
    let mut attempted = HashSet::new();
    for (model_index, candidate) in candidates.iter().enumerate() {
        let selection = candidate.selection.as_str();
        if trials >= trial_limit - 26 {
            break;
        }
        if model_index > 0
            && best_verified_index(&evaluations).is_some_and(|i| {
                evaluations[i].responsive()
                    && candidate.spec.is_some_and(|spec| {
                        capacity_priority(&evaluations[i].config) >= spec.params_b
                    })
            })
        {
            continue;
        }
        let path = &candidate.path;
        if let Some(spec) = candidate
            .spec
            .filter(|_| candidate.needs_download(&models_dir))
        {
            let oversized_partial = std::fs::metadata(models_dir.join(format!("{}.part", spec.id)))
                .is_ok_and(|metadata| metadata.len() > spec.size_bytes);
            if path.exists() || oversized_partial {
                eprintln!(
                    "Skipping {}: an existing file has an unexpected size; it has been preserved.",
                    spec.id
                );
                failures.push(Failure { model: spec.id.into(), profile: "download".into(), error: "Existing model/partial file has an unexpected size; preserved without replacement".into() });
                continue;
            }
            if !allow_download {
                continue;
            }
            match rt.block_on(download::download_model(spec, &models_dir)) {
                Ok(_) => {}
                Err(error) => {
                    eprintln!("Skipping {}: {error:#}", spec.id);
                    failures.push(Failure {
                        model: spec.id.into(),
                        profile: "download".into(),
                        error: format!("{error:#}"),
                    });
                    continue;
                }
            }
        }
        eprintln!("\nPlanning {selection} at {minimum} tokens...");
        let plans = match plan_profiles(path, raw_profiles(&base, candidate, &hw, &gpus, minimum)) {
            Ok(plans) => initial_plans(plans, &calibration, calibration.is_empty()),
            Err(error) => {
                eprintln!("  Cannot plan {selection}: {error:#}");
                failures.push(Failure {
                    model: selection.into(),
                    profile: "planning".into(),
                    error: format!("{error:#}"),
                });
                continue;
            }
        };
        if plans.is_empty() {
            eprintln!("  No exact memory plan fits the available resources.");
            failures.push(Failure {
                model: selection.into(),
                profile: "capacity".into(),
                error: "No exact memory plan fits the current resources and context requirement"
                    .into(),
            });
        }
        let first_result = evaluations.len();
        for plan in plans {
            if trials >= trial_limit - 26 {
                break;
            }
            let key = serde_json::to_string(&plan.config)?;
            if !attempted.insert(key) {
                continue;
            }
            trials += 1;
            evaluate(
                &plan.config,
                path,
                trials,
                trial_limit,
                &mut evaluations,
                &mut failures,
            );
        }
        verify_candidates(
            &mut evaluations,
            &mut failures,
            &mut trials,
            trial_limit,
            2,
            |cfg| measure(cfg, candidate_path(&candidates, cfg)?, 512),
        );
        if calibration.is_empty() {
            calibration.extend(
                evaluations[first_result..]
                    .iter()
                    .filter(|e| !e.verification_failed)
                    .cloned(),
            );
        }
    }
    best_verified_index(&evaluations).with_context(|| {
        format!(
            "no benchmark{} passed longer-prompt verification at >={minimum} tokens; original configuration preserved",
            if fixed_model { format!(" for {}", candidates[0].selection) } else { String::new() }
        )
    })?;
    // Coordinate refinement combines improvements instead of comparing only
    // one-parameter changes to the original profile. Keep a verified fallback.
    for _ in 0..2 {
        let best = best_verified_index(&evaluations).context("missing verified profile")?;
        let winner = evaluations[best].clone();
        let path = candidate_path(&candidates, &winner.config)?;
        let before = trials;
        for plan in plan_profiles(path, refinements(&winner, &hw))? {
            if trials >= trial_limit - 4 {
                break;
            }
            if !attempted.insert(serde_json::to_string(&plan.config)?) {
                continue;
            }
            trials += 1;
            evaluate(
                &plan.config,
                path,
                trials,
                trial_limit,
                &mut evaluations,
                &mut failures,
            );
        }
        verify_candidates(
            &mut evaluations,
            &mut failures,
            &mut trials,
            trial_limit,
            3,
            |cfg| measure(cfg, candidate_path(&candidates, cfg)?, 512),
        );
        if trials == before {
            break;
        }
    }
    let i = best_verified_index(&evaluations).context("no verified optimized profile")?;
    let mut selected = evaluations[i].clone();
    let temperature_calibration = crate::calibration::run(
        &selected.config,
        candidate_path(&candidates, &selected.config)?,
    )?;
    selected.config.temperature = temperature_calibration.selected_temperature;
    let (prefill, decode) = selected.rates();
    let plan = &selected.measurements.last().unwrap().memory;
    eprintln!(
        "\nRecommended: {}",
        selected.config.model.as_deref().unwrap()
    );
    eprintln!("  {}", profile_label(&selected.config));
    let calibrated = temperature_calibration.selected();
    eprintln!(
        "  Default temperature: {}; control checks: {}/{} passed.",
        selected.config.temperature,
        calibrated.passed(),
        calibrated.samples.len()
    );
    if calibrated.passed() < calibrated.samples.len() {
        eprintln!(
            "  Some control checks failed. This is the best measured candidate, not a fully passing agent profile."
        );
    }
    if let Some(validation) = &temperature_calibration.validation {
        eprintln!(
            "  Independent validation: {}/{} passed ({:?} profile).",
            validation.passed(),
            validation.samples.len(),
            validation.profile
        );
    } else if let Some(error) = &temperature_calibration.validation_failure {
        eprintln!("  Independent validation unavailable: {error}");
    }
    if !calibrated.supports_tools {
        eprintln!(
            "  This model has no native tool protocol; temperature checks covered text and JSON only."
        );
    }
    eprintln!(
        "  CPU {} / GPU {} layers; RAM {}; VRAM {}",
        plan.cpu_layers,
        plan.gpu_layers,
        human_bytes(plan.required_ram_bytes as u64),
        human_bytes(plan.required_gpu_bytes as u64)
    );
    eprintln!(
        "  Measured prefill {prefill:.1} tok/s; generation {decode:.2} tok/s (conservative repeats)."
    );
    if selected.responsive() {
        if fixed_model {
            eprintln!(
                "  Best verified profile for the selected model; meets the interactive targets ({TARGET_DECODE} decode / {TARGET_PREFILL} prefill tok/s)."
            );
        } else {
            eprintln!(
                "  Largest verified model class meeting the interactive targets ({TARGET_DECODE} decode / {TARGET_PREFILL} prefill tok/s)."
            );
        }
    } else {
        eprintln!(
            "  No verified profile met the interactive targets; this is the fastest verified option."
        );
    }
    if !fixed_model {
        eprintln!(
            "  Model class is a catalog capacity heuristic, not a guarantee of answer quality."
        );
    }
    let host = if selected.config.host.parse::<std::net::Ipv6Addr>().is_ok() {
        format!("[{}]", selected.config.host)
    } else {
        selected.config.host.clone()
    };
    eprintln!("  API: http://{host}:{}/v1", selected.config.port);
    ensure!(
        confirm(
            &mut input,
            &mut io::stderr().lock(),
            "Apply this profile, back up the current config and start the server?",
            true
        )?,
        "optimization cancelled; configuration preserved"
    );
    let report = serde_json::json!({
        "schema_version": 2, "lmrs_version": env!("CARGO_PKG_VERSION"),
        "minimum_context": minimum, "cpu": hw.cpu_model, "physical_cores": hw.physical_cores,
        "logical_cores": hw.logical_cores, "available_ram": hw.mem_available_bytes,
        "gpus": gpus.iter().map(|g| serde_json::json!({"index":g.index,"name":g.name,"free_bytes":g.free_bytes,"total_bytes":g.total_bytes})).collect::<Vec<_>>(),
        "selected": selected, "evaluations": evaluations, "failures": failures, "trials": trials,
        "allow_download": allow_download, "candidates": candidates.iter().map(|m| &m.selection).collect::<Vec<_>>(),
        "requested_model": args.model,
        "temperature_calibration": temperature_calibration,
        "scope": if fixed_model {
            "Bounded hardware-profile search for the selected model and short interactive benchmarks; no maximum-context quality guarantee."
        } else {
            "Bounded catalog search and short interactive benchmarks; no maximum-context quality guarantee."
        }
    });
    let parent = config::config_dir()?;
    std::fs::create_dir_all(&parent)?;
    let report_path = parent.join(format!(
        "optimization_{}_{}.json",
        chrono::Local::now().format("%Y-%m-%d_%H-%M-%S%.3f%z"),
        std::process::id()
    ));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&report_path)?;
    serde_json::to_writer_pretty(&mut file, &report)?;
    file.sync_all()?;
    eprintln!("Measurement report: {}", report_path.display());
    Ok(Optimization {
        config: selected.config.clone(),
        snapshot,
    })
}

fn evaluate(
    cfg: &Config,
    path: &Path,
    trial: usize,
    trial_limit: usize,
    evaluations: &mut Vec<Evaluation>,
    failures: &mut Vec<Failure>,
) {
    let label = profile_label(cfg);
    eprintln!(
        "  Trial {trial}/{trial_limit}: {} — {label}",
        cfg.model.as_deref().unwrap_or("model")
    );
    match measure(cfg, path, 128) {
        Ok(measurement) => {
            eprintln!(
                "    prefill {:.1} tok/s; generation {:.2} tok/s",
                measurement.prefill_tps, measurement.decode_tps
            );
            evaluations.push(Evaluation {
                config: cfg.clone(),
                measurements: vec![measurement],
                verification_failed: false,
            });
        }
        Err(error) => {
            eprintln!("    Skipped: {error:#}");
            failures.push(Failure {
                model: cfg.model.clone().unwrap_or_default(),
                profile: label,
                error: format!("{error:#}"),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hardware() -> Hardware {
        Hardware {
            cpu_model: "portable test CPU".into(),
            physical_cores: 12,
            logical_cores: 24,
            avx2: true,
            fma: true,
            avx512f: false,
            avx512vnni: false,
            avx_vnni: false,
            mem_total_bytes: 64 << 30,
            mem_available_bytes: 48 << 30,
            disk_free_bytes: 128 << 30,
        }
    }

    fn gpu(index: usize, gib: usize) -> GpuInfo {
        GpuInfo {
            index,
            name: format!("GPU {index}"),
            free_bytes: gib << 30,
            total_bytes: gib << 30,
            compute_major: 8,
            compute_minor: 0,
        }
    }

    #[test]
    fn optimization_never_lowers_context_and_ignores_saved_compute_policy() {
        assert_eq!(minimum_context(None).unwrap(), 32768);
        assert_eq!(minimum_context(Some(65536)).unwrap(), 65536);
        for n in [0, 64, 8192, 32767] {
            assert!(minimum_context(Some(n)).is_err());
        }
        let mut old = Config {
            host: "127.0.0.2".into(),
            port: 9090,
            model: Some("unrelated".into()),
            ctx_size: 128,
            slots: 7,
            threads: 1,
            ..Default::default()
        };
        old.context.gpu_memory_mib = Some(1);
        old.context.ram_memory_mib = Some(1);
        old.context.gpu_layer_split = vec![99];
        let spec = catalog::find_model("qwen3.5-9b-q4_k_m").unwrap();
        let candidate = Candidate::catalog(spec, Path::new("models"));
        for context in [32768, 65536] {
            for cfg in raw_profiles(&old, &candidate, &hardware(), &[], context) {
                cfg.validate().unwrap();
                assert_eq!((cfg.ctx_size, cfg.slots, cfg.threads), (context, 1, 12));
                assert_eq!((cfg.host.as_str(), cfg.port), ("127.0.0.2", 9090));
                assert_eq!(cfg.model.as_deref(), Some(spec.id));
                assert!(cfg.context.gpu_layer_split.is_empty());
                assert!(cfg.context.ram_memory_mib.unwrap() > 1);
                assert_eq!(cfg.backend, Backend::Cpu);
            }
        }
    }

    #[test]
    fn asymmetric_gpu_profiles_cover_nonzero_ordinals_and_supported_multi_gpu_modes() {
        let hw = hardware();
        let cards = [gpu(2, 8), gpu(5, 24), gpu(9, 16)];
        let spec = catalog::find_model("qwen3.6-35b-a3b-q4_k_m").unwrap();
        let candidate = Candidate::catalog(spec, Path::new("models"));
        let profiles = raw_profiles(&Config::default(), &candidate, &hw, &cards, MIN_CONTEXT);
        let selections: HashSet<_> = profiles
            .iter()
            .filter_map(|cfg| cfg.context.gpu_devices.as_deref())
            .collect();
        for expected in ["2", "5", "9", "5,9", "5,9,2"] {
            assert!(selections.contains(expected));
        }
        assert!(
            profiles
                .iter()
                .any(|cfg| cfg.context.gpu_split == GpuSplit::Tensor)
        );
        for cfg in profiles.iter().filter(|cfg| cfg.backend == Backend::Cuda) {
            cfg.validate().unwrap();
            let ids = cfg
                .context
                .gpu_devices
                .as_ref()
                .unwrap()
                .split(',')
                .map(|id| id.parse::<usize>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(cfg.gpu_device, ids[0]);
            assert_eq!(cfg.context.gpu_memory_mib_per_device.len(), ids.len());
            for (id, budget) in ids.iter().zip(&cfg.context.gpu_memory_mib_per_device) {
                let card = cards.iter().find(|g| g.index == *id).unwrap();
                assert_eq!(*budget, limits(&hw, Some(card)));
            }
            if ids.len() == 1 {
                assert_eq!(
                    cfg.context.gpu_layers,
                    GpuLayers::Policy(GpuLayerPolicy::Auto)
                );
            } else {
                assert_eq!(cfg.context.gpu_layers, GpuLayers::default());
            }
        }
        let mut unsupported = gpu(0, 48);
        unsupported.compute_major = 5;
        assert!(device_groups(&[unsupported], 32).is_empty());
        assert_eq!(
            device_groups(&cards, 2)
                .iter()
                .filter(|g| g.len() > 1)
                .count(),
            3
        );
    }

    #[test]
    fn model_screen_handles_low_memory_and_native_context_limits() {
        let mut hw = hardware();
        hw.mem_available_bytes = 128 * MIB;
        assert!(model_candidates(&hw, &[], MIN_CONTEXT).is_empty());
        hw.mem_available_bytes = 3 << 30;
        let candidates = model_candidates(&hw, &[], MIN_CONTEXT);
        assert!(candidates.iter().any(|m| m.id == "qwen3.5-2b-q4_k_m"));
        assert!(candidates.iter().all(|m| m.params_b < 14.0));
        assert!(model_candidates(&hardware(), &[gpu(7, 80)], 1 << 20).is_empty());
    }

    #[test]
    fn fixed_catalog_selection_preserves_quantization_without_capacity_fallback() {
        let mut hw = hardware();
        hw.mem_available_bytes = 128 * MIB;
        let models_dir = Path::new("models");
        assert!(
            select_candidates(None, models_dir, &hw, &[], MIN_CONTEXT)
                .unwrap()
                .is_empty()
        );
        let spec = catalog::find_model("qwen3-4b-q8_0").unwrap();
        for query in [spec.id, spec.filename, spec.name] {
            let candidates =
                select_candidates(Some(query), models_dir, &hw, &[], MIN_CONTEXT).unwrap();
            assert_eq!(candidates.len(), 1);
            assert_eq!(candidates[0].selection, spec.id);
            for cfg in raw_profiles(&Config::default(), &candidates[0], &hw, &[], MIN_CONTEXT) {
                assert_eq!(cfg.model.as_deref(), Some(spec.id));
                assert_eq!(
                    candidate_path(&candidates, &cfg).unwrap(),
                    config::model_path(models_dir, spec.id)
                );
            }
        }
        assert!(
            select_candidates(Some(spec.id), models_dir, &hw, &[], 65536)
                .unwrap_err()
                .to_string()
                .contains("below the requested minimum")
        );
        assert!(
            select_candidates(Some("unknown-model-id"), models_dir, &hw, &[], MIN_CONTEXT).is_err()
        );
    }

    #[test]
    fn local_model_uses_exact_metadata_and_keeps_its_path_through_refinement() {
        let path = crate::test_fixture::hybrid_dense_model_with_context(true, 65536);
        let models_dir = path.parent().unwrap().join("unused-catalog");
        let candidates =
            select_candidates(path.to_str(), &models_dir, &hardware(), &[], MIN_CONTEXT).unwrap();
        assert_eq!(candidates.len(), 1);
        let candidate = &candidates[0];
        assert_eq!(candidate.path, path.canonicalize().unwrap());
        assert_eq!(candidate.selection, candidate.path.to_str().unwrap());
        assert_eq!(candidate.n_layers, 4);
        assert!(candidate.spec.is_none());
        assert!(!candidate.needs_download(&models_dir));
        let profiles = raw_profiles(&Config::default(), candidate, &hardware(), &[], MIN_CONTEXT);
        let plans = plan_profiles(&candidate.path, profiles).unwrap();
        assert!(!plans.is_empty());
        let mut best = evaluation(&candidate.selection, 100.0, 12.0);
        best.config = plans[0].config.clone();
        best.measurements[0].memory = plans[0].memory.clone();
        let refined = plan_profiles(
            candidate_path(&candidates, &best.config).unwrap(),
            refinements(&best, &hardware()),
        )
        .unwrap();
        assert!(refined.iter().any(|p| p.config.ctx_size == 65536));
        for plan in refined {
            assert_eq!(
                plan.config.model.as_deref(),
                Some(candidate.selection.as_str())
            );
            assert!(plan.config.ctx_size >= MIN_CONTEXT);
            assert_eq!(
                candidate_path(&candidates, &plan.config).unwrap(),
                candidate.path
            );
        }
        best.config.model = Some("qwen3.5-2b-q4_k_m".into());
        assert!(candidate_path(&candidates, &best.config).is_err());
        assert!(
            select_candidates(path.to_str(), &models_dir, &hardware(), &[], 131072)
                .unwrap_err()
                .to_string()
                .contains("below the requested minimum")
        );
    }

    #[test]
    fn fixed_local_model_rejects_small_context_and_non_model_paths() {
        let path = crate::test_fixture::hybrid_dense_model(false);
        let directory = path.parent().unwrap();
        let error =
            select_candidates(path.to_str(), directory, &hardware(), &[], MIN_CONTEXT).unwrap_err();
        assert!(error.to_string().contains("below the requested minimum"));
        assert!(
            select_candidates(directory.to_str(), directory, &hardware(), &[], MIN_CONTEXT)
                .unwrap_err()
                .to_string()
                .contains("not a file")
        );
        let invalid = path.with_extension("invalid.gguf");
        std::fs::write(&invalid, b"not a GGUF model").unwrap();
        assert!(
            select_candidates(invalid.to_str(), directory, &hardware(), &[], MIN_CONTEXT)
                .unwrap_err()
                .to_string()
                .contains("cannot optimize local GGUF")
        );
    }

    fn evaluation(id: &str, prefill: f64, decode: f64) -> Evaluation {
        let cfg = Config {
            model: Some(id.into()),
            ctx_size: MIN_CONTEXT,
            slots: 1,
            backend: Backend::Cpu,
            ..Default::default()
        };
        let shape = crate::model::ModelConfig {
            hidden_size: 32,
            n_layers: 4,
            n_heads: 4,
            n_kv_heads: 1,
            head_dim: 8,
            q_dim: 32,
            kv_dim: 8,
            n_ff: 64,
            vocab_size: 259,
            rms_eps: 1e-6,
            rope_theta: 10000.0,
            rope_dim: 4,
            context_len: MIN_CONTEXT,
            tie_word_embeddings: true,
        };
        let memory = MemoryPlan::build(
            &shape,
            MIN_CONTEXT,
            1,
            &cfg.context,
            false,
            0,
            1024,
            0,
            0,
            8 << 30,
            0,
        )
        .unwrap();
        Evaluation {
            config: cfg,
            verification_failed: false,
            measurements: vec![Measurement {
                prompt_tokens: 159,
                decode_steps: 31,
                prefill_tps: prefill,
                decode_tps: decode,
                prefill_seconds: 159.0 / prefill,
                memory,
            }],
        }
    }

    #[test]
    fn balanced_ranking_uses_measured_responsiveness_and_conservative_repeats() {
        let small = evaluation("qwen3.5-2b-q4_k_m", 100.0, 12.0);
        let slow_large = evaluation("qwen3.5-9b-q4_k_m", 14.0, 2.3);
        assert!(better(&small, &slow_large));
        let mut fast_large = evaluation("qwen3.5-9b-q4_k_m", 60.0, 10.0);
        assert!(better(&fast_large, &small));
        fast_large
            .measurements
            .push(slow_large.measurements[0].clone());
        assert!(!fast_large.responsive());
        assert!(better(&small, &fast_large));
        let slow_small = evaluation("qwen3.5-2b-q4_k_m", 12.0, 3.0);
        assert!(better(&slow_small, &slow_large));
        assert_eq!(thread_counts(&hardware()), vec![6, 12, 24]);
        let mut single = hardware();
        single.physical_cores = 0;
        single.logical_cores = 1;
        assert_eq!(thread_counts(&single), vec![1]);
    }

    #[test]
    fn verification_does_not_hide_fast_fallback_behind_slow_large_variants() {
        let large = evaluation("qwen3-4b-q4_k_m", 58.0, 5.5);
        let small = evaluation("qwen3.5-2b-q4_k_m", 125.0, 11.8);
        let mut evaluations = vec![large.clone(), large.clone(), large, small];
        let mut failures = Vec::new();
        let mut trials = 0;
        let mut order = Vec::new();
        let winner =
            verify_candidates(&mut evaluations, &mut failures, &mut trials, 10, 3, |cfg| {
                let id = cfg.model.as_deref().unwrap();
                order.push(id.to_string());
                Ok(
                    evaluation(id, 70.0, if id.contains("4b") { 4.8 } else { 11.5 })
                        .measurements
                        .remove(0),
                )
            })
            .unwrap();
        assert_eq!(order[0], "qwen3-4b-q4_k_m");
        assert_eq!(order[1], "qwen3.5-2b-q4_k_m");
        assert_eq!(
            evaluations[winner].config.model.as_deref(),
            Some("qwen3.5-2b-q4_k_m")
        );
        assert!(evaluations[winner].responsive());
        assert!(failures.is_empty());
    }

    #[test]
    fn failed_long_probe_retains_an_already_verified_fallback() {
        let mut baseline = evaluation("qwen3.5-2b-q4_k_m", 100.0, 12.0);
        baseline.measurements.push(baseline.measurements[0].clone());
        let fast_large = evaluation("qwen3.5-9b-q4_k_m", 70.0, 10.0);
        let mut evaluations = vec![baseline, fast_large];
        let mut failures = Vec::new();
        let winner = verify_candidates(&mut evaluations, &mut failures, &mut 0, 10, 3, |_| {
            Err(anyhow::anyhow!("simulated worker failure"))
        })
        .unwrap();
        assert_eq!(winner, 0);
        assert!(evaluations[1].verification_failed);
        assert_eq!(failures.len(), 1);
        assert!(next_verification(&evaluations).is_none());
    }

    #[test]
    fn gpu_calibration_selects_measured_speed_instead_of_device_number() {
        let make = |index, prefill, decode| {
            let mut e = evaluation("qwen3.5-2b-q4_k_m", prefill, decode);
            e.config.backend = Backend::Cuda;
            e.config.gpu_device = index;
            e.config.context.gpu_devices = Some(index.to_string());
            let p = &mut e.measurements[0].memory;
            p.cpu_layers = 0;
            p.gpu_layers = 4;
            p.devices = vec![crate::memory::DeviceMemoryPlan {
                recurrent_layers: 0,
                index,
                name: format!("GPU {index}"),
                layer_start: 0,
                layer_end: 4,
                kv_on_gpu: vec![true; 4],
                weights_bytes: 1024,
                workspace_bytes: 1024,
                persistent_bytes: 0,
                required_bytes: 2048,
                budget_bytes: 4096,
            }];
            e
        };
        let slow = make(5, 30.0, 8.0);
        let fast = make(2, 100.0, 30.0);
        let plans = || {
            vec![
                Planned {
                    config: slow.config.clone(),
                    memory: slow.measurements[0].memory.clone(),
                },
                Planned {
                    config: fast.config.clone(),
                    memory: fast.measurements[0].memory.clone(),
                },
            ]
        };
        assert_eq!(initial_plans(plans(), &[], true).len(), 2);
        let selected = initial_plans(plans(), &[slow, fast], false);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].config.gpu_device, 2);
    }

    #[test]
    fn wizard_confirmation_handles_decline_invalid_input_and_eof() {
        assert!(!confirm(&mut "\n".as_bytes(), &mut Vec::new(), "download", false).unwrap());
        assert!(
            confirm(
                &mut "invalid\nyes\n".as_bytes(),
                &mut Vec::new(),
                "apply",
                false
            )
            .unwrap()
        );
        for input in ["", "q\n"] {
            assert!(confirm(&mut input.as_bytes(), &mut Vec::new(), "apply", true).is_err());
        }
    }
}
