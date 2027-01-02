//! Bounded, model-specific temperature calibration for text/tool agent requests.
//! Control tools are descriptions only: their calls are validated, never executed.
use crate::{
    bench,
    chat::Message,
    config::Config,
    constraints::{GuidanceFactory, ToolChoice},
    model::{ForwardGroup, KvCache, Model},
    optimize::{self, MIN_CONTEXT},
    parser::Delta,
    quality::{self, Case, Expected, Partition, Profile},
    sampler::{Sampler, SamplingParams},
    tokenizer::ByteDecoder,
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    io,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

const TEMPERATURES: [f64; 4] = [0.0, 0.2, 0.4, 0.7];
const SEEDS: [u64; 2] = [42, 2027];
const MAX_TOKENS: usize = 96;
const TIMEOUT: Duration = Duration::from_secs(300);
fn default_token_budget() -> usize {
    MAX_TOKENS
}

#[derive(Serialize, Deserialize)]
struct ProbeRequest {
    config: Config,
    model_path: PathBuf,
    #[serde(default)]
    partition: Partition,
    #[serde(default)]
    cases: Option<Vec<Case>>,
    #[serde(default = "default_token_budget")]
    max_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ToolCall {
    name: String,
    arguments: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    raw_arguments: Option<String>,
}

impl ToolCall {
    fn from_output(name: String, raw: String) -> Self {
        match serde_json::from_str(&raw) {
            Ok(arguments) => Self {
                name,
                arguments,
                raw_arguments: None,
            },
            Err(_) => Self {
                name,
                arguments: Value::Null,
                raw_arguments: Some(raw),
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Sample {
    test: String,
    seed: u64,
    passed: bool,
    failure: Option<String>,
    completion_tokens: usize,
    completed: bool,
    content: String,
    reasoning_content: String,
    tool_calls: Vec<ToolCall>,
    malformed_tool_calls: usize,
    repaired_tool_calls: usize,
    #[serde(default)]
    unknown_tool_calls: usize,
    prompt_tokens: usize,
    elapsed_seconds: f64,
    continuations: Vec<Sample>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Trial {
    pub temperature: f64,
    pub context: usize,
    pub slots: usize,
    pub supports_tools: bool,
    pub samples: Vec<Sample>,
    elapsed_seconds: f64,
    pub profile: Profile,
    pub partition: Partition,
    pub manifest: Value,
    pub max_tokens_per_round: usize,
}

impl Trial {
    pub fn passed(&self) -> usize {
        self.samples.iter().filter(|s| s.passed).count()
    }

    fn validate(
        &self,
        temperature: f64,
        context: usize,
        slots: usize,
        profile: Profile,
        partition: Partition,
        custom: Option<&[Case]>,
    ) -> Result<()> {
        ensure!(
            self.temperature == temperature
                && self.context == context
                && self.context >= MIN_CONTEXT
                && self.slots == slots
                && slots > 0
                && self.elapsed_seconds.is_finite()
                && self.elapsed_seconds >= 0.0,
            "temperature worker returned a mismatched profile"
        );
        ensure!(
            self.profile == profile && self.partition == partition,
            "quality worker returned the wrong profile/partition"
        );
        ensure!(
            (1..=4096).contains(&self.max_tokens_per_round),
            "invalid quality token budget"
        );
        let builtin = quality::suite(profile, partition, self.supports_tools);
        let cases = custom.unwrap_or(&builtin);
        quality::validate(cases)?;
        ensure!(
            self.manifest.get("suite_sha256").and_then(Value::as_str)
                == Some(quality::suite_fingerprint(cases)?.as_str()),
            "quality worker used a different task suite"
        );
        ensure!(
            self.samples.len() == cases.len() * SEEDS.len(),
            "incomplete calibration trial"
        );
        let mut seen = HashSet::new();
        for sample in &self.samples {
            let case = cases
                .iter()
                .find(|c| c.name == sample.test)
                .context("unknown calibration test")?;
            ensure!(
                SEEDS.contains(&sample.seed)
                    && seen.insert((sample.test.as_str(), sample.seed))
                    && sample.completion_tokens <= self.max_tokens_per_round,
                "invalid calibration sample"
            );
            ensure!(
                sample.continuations.len() <= case.follow_ups.len()
                    && sample.elapsed_seconds.is_finite()
                    && sample.elapsed_seconds >= 0.0
                    && sample
                        .continuations
                        .iter()
                        .enumerate()
                        .all(|(index, step)| step.seed == sample.seed
                            && step.test == format!("{}:step{}", sample.test, index + 2)
                            && step.completion_tokens <= self.max_tokens_per_round
                            && step.continuations.is_empty()
                            && step.elapsed_seconds.is_finite()
                            && step.elapsed_seconds >= 0.0),
                "invalid quality continuation report"
            );
            let failure = assess(case, sample);
            ensure!(
                sample.passed == failure.is_none() && sample.failure == failure,
                "invalid calibration assessment"
            );
        }
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct ProbeFailure {
    temperature: f64,
    error: String,
}

#[derive(Debug, Serialize)]
pub struct Calibration {
    suite_version: u32,
    seeds: [u64; 2],
    pub selected_temperature: f64,
    pub trials: Vec<Trial>,
    pub failures: Vec<ProbeFailure>,
    pub profile: Profile,
    pub validation: Option<Trial>,
    pub validation_failure: Option<String>,
    pub artifact: Option<quality::Artifact>,
}

impl Calibration {
    pub fn selected(&self) -> &Trial {
        self.trials
            .iter()
            .find(|t| t.temperature == self.selected_temperature)
            .expect("selected calibration trial")
    }
}

fn better(a: &Trial, b: &Trial) -> bool {
    let (a_score, b_score) = (a.passed() * b.samples.len(), b.passed() * a.samples.len());
    a_score > b_score || (a_score == b_score && a.temperature < b.temperature)
}

fn search(
    context: usize,
    slots: usize,
    profile: Profile,
    mut probe: impl FnMut(f64) -> Result<Trial>,
) -> Result<Calibration> {
    let mut trials = Vec::new();
    let mut failures = Vec::new();
    for temperature in TEMPERATURES {
        eprintln!("  Temperature {temperature}: running text, JSON and supported tool checks...");
        match probe(temperature).and_then(|trial| {
            trial.validate(
                temperature,
                context,
                slots,
                profile,
                Partition::Tuning,
                None,
            )?;
            ensure!(
                trial.max_tokens_per_round == MAX_TOKENS,
                "temperature worker changed the token budget"
            );
            Ok(trial)
        }) {
            Ok(trial) => {
                eprintln!(
                    "    {}/{} checks passed ({:.1}s)",
                    trial.passed(),
                    trial.samples.len(),
                    trial.elapsed_seconds
                );
                trials.push(trial);
            }
            Err(error) => {
                eprintln!("    Skipped: {error:#}");
                failures.push(ProbeFailure {
                    temperature,
                    error: format!("{error:#}"),
                });
            }
        }
    }
    let selected = trials
        .iter()
        .reduce(|best, trial| if better(trial, best) { trial } else { best })
        .context("no temperature calibration worker completed; original configuration preserved")?;
    Ok(Calibration {
        suite_version: quality::SUITE_VERSION,
        seeds: SEEDS,
        selected_temperature: selected.temperature,
        trials,
        failures,
        profile,
        validation: None,
        validation_failure: None,
        artifact: None,
    })
}

pub fn run(cfg: &Config, path: &Path) -> Result<Calibration> {
    eprintln!("\nCalibrating the server's default temperature for agent requests.");
    eprintln!(
        "Four bounded workers, two fixed seeds per check; up to 300 seconds per temperature."
    );
    let artifact = quality::fingerprint(path)?;
    let mut result = search(
        cfg.ctx_size,
        cfg.slots,
        cfg.quality_profile,
        |temperature| {
            let mut config = cfg.clone();
            config.temperature = temperature;
            optimize::run_worker(
                "optimize-temperature-probe",
                &ProbeRequest {
                    config,
                    model_path: path.into(),
                    partition: Partition::Tuning,
                    cases: None,
                    max_tokens: MAX_TOKENS,
                },
                TIMEOUT,
            )
        },
    )?;
    let mut selected = cfg.clone();
    selected.temperature = result.selected_temperature;
    eprintln!("Checking the selected temperature on the independent validation partition...");
    match evaluate_isolated(&selected, path, Partition::Validation, None, MAX_TOKENS) {
        Ok(validation) => {
            eprintln!(
                "  Validation: {}/{} checks passed (selection is unchanged).",
                validation.passed(),
                validation.samples.len()
            );
            result.validation = Some(validation);
        }
        Err(error) => {
            eprintln!("  Validation worker failed: {error:#}");
            result.validation_failure = Some(format!("{error:#}"));
        }
    }
    result.artifact = Some(artifact);
    Ok(result)
}

#[cfg(test)]
fn suite(supports_tools: bool) -> Vec<Case> {
    quality::suite(Profile::Balanced, Partition::Tuning, supports_tools)
}

fn assess(case: &Case, sample: &Sample) -> Option<String> {
    if let Some(error) = assess_output(&case.expected, sample) {
        return Some(error);
    }
    if sample.continuations.len() != case.follow_ups.len() {
        return Some("incomplete multi-step task".into());
    }
    for (index, (step, output)) in case
        .follow_ups
        .iter()
        .zip(&sample.continuations)
        .enumerate()
    {
        if let Some(error) = assess_output(&step.expected, output) {
            return Some(format!("step {}: {error}", index + 2));
        }
    }
    None
}

fn assess_output(expected: &Expected, sample: &Sample) -> Option<String> {
    if !sample.completed {
        return Some("generation did not complete within its token/byte budget".into());
    }
    if sample.malformed_tool_calls > 0 {
        return Some("malformed tool call".into());
    }
    if sample
        .tool_calls
        .iter()
        .any(|call| call.raw_arguments.is_some())
    {
        return Some("invalid tool argument JSON".into());
    }
    if sample.unknown_tool_calls > 0 {
        return Some("unknown tool name".into());
    }
    let matches = match expected {
        Expected::Text(expected) => {
            sample.tool_calls.is_empty() && sample.content.trim() == *expected
        }
        Expected::Json(expected) => {
            let actual = match crate::schema::parse_unique(sample.content.trim()) {
                Ok(value) => value,
                Err(_) => return Some("response is not valid JSON".into()),
            };
            sample.tool_calls.is_empty() && quality::json_equivalent(&actual, expected)
        }
        Expected::Tool { name, arguments } => {
            sample.tool_calls.len() == 1
                && sample.tool_calls[0].name == *name
                && quality::json_equivalent(&sample.tool_calls[0].arguments, arguments)
        }
    };
    (!matches).then(|| {
        match expected {
            Expected::Text(_) => "incorrect answer or extra text",
            Expected::Json(_) => "JSON value does not match the expected answer",
            Expected::Tool { .. } => "expected one matching tool call with the required arguments",
        }
        .into()
    })
}

fn prompt(model: &Model, case: &Case, messages: &[Message], thinking: bool) -> Result<String> {
    let tools = (!case.tools.is_empty()).then_some(case.tools.as_slice());
    Ok(model
        .tok
        .protocol()
        .render(
            messages,
            tools,
            crate::protocol::ChatOptions {
                thinking,
                preserve_thinking: false,
                response_schema: case.schema.as_ref(),
            },
        )?
        .text)
}

fn forward(
    model: &Model,
    caches: &mut [KvCache],
    tokens: &[u32],
    position: usize,
    want: bool,
) -> Result<Option<Vec<f32>>> {
    model
        .forward(
            caches,
            &[ForwardGroup {
                slot: 0,
                tokens,
                start_pos: position,
            }],
            &[want],
        )?
        .pop()
        .context("calibration forward pass returned no sequence")
}

fn generate(
    model: &Model,
    caches: &mut [KvCache],
    cfg: &Config,
    case: &Case,
    seed: u64,
    messages: &[Message],
    guidance: &GuidanceFactory,
    max_tokens: usize,
) -> Result<Sample> {
    let started = Instant::now();
    model.restore_cache(caches, 0, 0)?;
    let tokens = model
        .tok
        .encode(&prompt(model, case, messages, cfg.enable_thinking)?);
    ensure!(
        !tokens.is_empty()
            && tokens
                .len()
                .checked_add(max_tokens)
                .is_some_and(|total| total <= cfg.ctx_size),
        "calibration prompt does not fit the selected context"
    );
    let mut logits = Vec::new();
    for (index, chunk) in tokens.chunks(crate::engine::PREFILL_CHUNK).enumerate() {
        let position = index * crate::engine::PREFILL_CHUNK;
        if let Some(next) = forward(
            model,
            caches,
            chunk,
            position,
            position + chunk.len() == tokens.len(),
        )? {
            logits = next;
        }
    }
    ensure!(!logits.is_empty(), "missing calibration logits");
    let mut sampler = Sampler::new(Some(seed));
    let params = SamplingParams {
        temperature: cfg.temperature as f32,
        seed: Some(seed),
        ..Default::default()
    };
    let protocol = model.tok.protocol();
    let mut constraint = if let Some(schema) = &case.schema {
        let mut constraint = guidance.compile(
            &model.tok,
            crate::constraints::json_grammar(protocol, cfg.enable_thinking, schema)?,
            true,
        )?;
        constraint.validate_json(schema)?;
        Some(constraint)
    } else if cfg.constrain_tools && !case.tools.is_empty() {
        let tools = crate::constraints::validate_tools(&case.tools)?;
        let mut constraint = guidance.compile(
            &model.tok,
            crate::constraints::tool_grammar(
                protocol,
                cfg.enable_thinking,
                &tools,
                &ToolChoice::Auto,
                true,
            )?,
            false,
        )?;
        constraint.validate_tools(&tools, &ToolChoice::Auto, true)?;
        Some(constraint)
    } else {
        None
    };
    let mut parser = protocol.parser(
        protocol.starts_in_reasoning(cfg.enable_thinking),
        &case.tools,
        case.schema.is_some(),
    );
    let prior_ids = messages
        .iter()
        .flat_map(|message| {
            message
                .tool_calls
                .iter()
                .flatten()
                .filter_map(|call| call.id.clone())
        })
        .collect::<Vec<_>>();
    parser.reserve_tool_call_ids(&prior_ids);
    let mut decoder = ByteDecoder::new();
    let mut generated = Vec::new();
    let mut deltas = Vec::new();
    let mut completed = false;
    let mut output_bytes = 0;
    for _ in 0..max_tokens {
        ensure!(
            logits.iter().all(|value| value.is_finite()),
            "quality worker received non-finite model logits"
        );
        if let Some(constraint) = &mut constraint {
            constraint.mask(&mut logits)?;
        }
        let token = sampler.sample(&logits, &params, &generated);
        if let Some(constraint) = &mut constraint {
            constraint.consume(token)?;
        }
        if model.tok.is_eos(token) {
            completed = true;
            break;
        }
        generated.push(token);
        let bytes = model.tok.token_to_bytes(token);
        output_bytes += bytes.len();
        if output_bytes > 16 * 1024 {
            break;
        }
        deltas.extend(parser.feed(&decoder.push(bytes)));
        if generated.len() == max_tokens {
            break;
        }
        logits = forward(
            model,
            caches,
            &[token],
            tokens.len() + generated.len() - 1,
            true,
        )?
        .context("missing decode logits")?;
    }
    deltas.extend(parser.feed(&decoder.finish()));
    deltas.extend(parser.finish_with_eos(completed));
    let stats = parser.tool_parse_stats();
    let mut sample = Sample {
        test: case.name.clone(),
        seed,
        passed: false,
        failure: None,
        completion_tokens: generated.len(),
        completed,
        content: String::new(),
        reasoning_content: String::new(),
        tool_calls: Vec::new(),
        malformed_tool_calls: stats.malformed,
        repaired_tool_calls: stats.repaired,
        unknown_tool_calls: stats.unknown,
        prompt_tokens: tokens.len(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        continuations: Vec::new(),
    };
    for delta in deltas {
        if let Some(constraint) = &mut constraint {
            constraint.observe(&delta)?;
        }
        match delta {
            Delta::Content(text) => sample.content.push_str(&text),
            Delta::ToolCall {
                name, arguments, ..
            } => sample
                .tool_calls
                .push(ToolCall::from_output(name, arguments)),
            Delta::Reasoning(text) => sample.reasoning_content.push_str(&text),
        }
    }
    if completed {
        if let Some(constraint) = &constraint {
            constraint.validate_complete()?;
        }
    }
    sample.failure = assess_output(&case.expected, &sample);
    sample.passed = sample.failure.is_none();
    Ok(sample)
}

fn generate_case(
    model: &Model,
    caches: &mut [KvCache],
    cfg: &Config,
    case: &Case,
    seed: u64,
    guidance: &GuidanceFactory,
    max_tokens: usize,
) -> Result<Sample> {
    let started = Instant::now();
    let mut messages = case.messages();
    let mut sample = generate(
        model, caches, cfg, case, seed, &messages, guidance, max_tokens,
    )?;
    if sample.failure.is_none() {
        for (index, next) in case.follow_ups.iter().enumerate() {
            let previous = sample.continuations.last().unwrap_or(&sample);
            if previous.failure.is_some() {
                break;
            }
            ensure!(
                previous.tool_calls.len() == 1,
                "quality follow-up requires exactly one preceding call"
            );
            let call = &previous.tool_calls[0];
            let id = format!("eval{index:05}");
            messages.push(serde_json::from_value(json!({"role":"assistant","content":previous.content,
                "reasoning_content":previous.reasoning_content,"tool_calls":[{"id":id,"type":"function",
                    "function":{"name":call.name,"arguments":call.arguments.to_string()}}]}))?);
            messages.push(serde_json::from_value(
                json!({"role":"tool","tool_call_id":id,"content":next.tool_result.to_string()}),
            )?);
            if let Some(update) = &next.user_update {
                messages.push(serde_json::from_value(
                    json!({"role":"user","content":update}),
                )?);
            }
            let next_case = case.follow_up_case(index, messages.clone());
            sample.continuations.push(generate(
                model, caches, cfg, &next_case, seed, &messages, guidance, max_tokens,
            )?);
        }
    }
    sample.failure = assess(case, &sample);
    sample.passed = sample.failure.is_none();
    sample.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(sample)
}

fn evaluate(request: ProbeRequest) -> Result<Trial> {
    ensure!(
        (1..=4096).contains(&request.max_tokens),
        "quality token budget must be 1..4096"
    );
    let cfg = request.config;
    cfg.validate()?;
    ensure!(
        cfg.ctx_size >= MIN_CONTEXT,
        "temperature calibration requires at least 32k context"
    );
    let started = Instant::now();
    let threads = if cfg.threads == 0 {
        std::thread::available_parallelism().map_or(1, usize::from)
    } else {
        cfg.threads
    };
    bench::init_threads(threads);
    let mut model =
        Model::open_with_options(&request.model_path, cfg.ctx_size, cfg.context.clone())?;
    let supports_tools = model.tok.protocol().supports_tools();
    ensure!(
        cfg.quality_profile != Profile::Agent || supports_tools,
        "agent quality profile requires a native tool protocol"
    );
    model.set_backend(cfg.backend, cfg.gpu_device, cfg.slots)?;
    let memory = model
        .memory_plan
        .as_ref()
        .context("missing calibration memory plan")?;
    ensure!(
        memory.context == cfg.ctx_size && memory.slots == cfg.slots,
        "calibration allocation does not match the selected profile"
    );
    let mut caches = (0..cfg.slots)
        .map(|_| model.new_cache(cfg.ctx_size))
        .collect::<Result<Vec<_>>>()?;
    let mut samples = Vec::new();
    let cases = request
        .cases
        .unwrap_or_else(|| quality::suite(cfg.quality_profile, request.partition, supports_tools));
    quality::validate(&cases)?;
    let guidance = GuidanceFactory::default();
    for case in &cases {
        for seed in SEEDS {
            samples.push(generate_case(
                &model,
                &mut caches,
                &cfg,
                case,
                seed,
                &guidance,
                request.max_tokens,
            )?);
        }
    }
    Ok(Trial {
        temperature: cfg.temperature,
        context: cfg.ctx_size,
        slots: cfg.slots,
        supports_tools,
        samples,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        profile: cfg.quality_profile,
        partition: request.partition,
        max_tokens_per_round: request.max_tokens,
        manifest: json!({"engine_version":env!("CARGO_PKG_VERSION"),"protocol":model.tok.protocol(),
            "architecture":model.gguf.arch(),"backend":model.backend_name(),"device":model.device_name(),
            "cpu":crate::hardware::Hardware::detect().cpu_model,"threads":threads,
            "memory":memory,"constrain_tools":cfg.constrain_tools,"cache_policy":"cold_each_round",
            "sampling":{"temperature":cfg.temperature,"top_p":1.0,"top_k":0,"repetition_penalty":1.0},
            "dependencies_sha256":quality::dependency_fingerprint(),
            "suite_sha256":quality::suite_fingerprint(&cases)?}),
    })
}

fn evaluate_isolated(
    cfg: &Config,
    path: &Path,
    partition: Partition,
    cases: Option<&[Case]>,
    max_tokens: usize,
) -> Result<Trial> {
    let trial: Trial = optimize::run_worker(
        "optimize-temperature-probe",
        &ProbeRequest {
            config: cfg.clone(),
            model_path: path.into(),
            partition,
            cases: cases.map(|v| v.to_vec()),
            max_tokens,
        },
        TIMEOUT,
    )?;
    trial.validate(
        cfg.temperature,
        cfg.ctx_size,
        cfg.slots,
        cfg.quality_profile,
        partition,
        cases,
    )?;
    ensure!(
        trial.max_tokens_per_round == max_tokens,
        "quality worker changed the token budget"
    );
    Ok(trial)
}

#[derive(clap::Args, Debug)]
pub struct EvalArgs {
    #[arg(long)]
    model: Option<String>,
    #[arg(long, value_enum)]
    quality_profile: Option<Profile>,
    #[arg(long, value_enum, default_value = "validation")]
    partition: Partition,
    /// JSON array of custom task cases (maximum 64 KiB)
    #[arg(long)]
    suite: Option<PathBuf>,
    /// Write a new report file; otherwise print JSON to stdout
    #[arg(long)]
    report: Option<PathBuf>,
    /// Fail the command when the successful-case fraction is lower than this value
    #[arg(long)]
    min_pass_rate: Option<f64>,
    /// Maximum generated tokens per round (1..4096)
    #[arg(long, default_value_t = MAX_TOKENS)]
    max_tokens_per_round: usize,
    #[arg(long, value_enum)]
    backend: Option<crate::backend::Backend>,
    #[arg(long)]
    gpu_device: Option<usize>,
    #[command(flatten)]
    context_options: crate::options::ContextArgs,
    #[arg(long, value_parser = crate::options::parse_context)]
    ctx_size: Option<usize>,
    #[arg(long)]
    slots: Option<usize>,
    #[arg(long)]
    threads: Option<usize>,
    #[arg(long, value_parser = crate::sampler::parse_temperature)]
    temperature: Option<f64>,
    #[arg(long, conflicts_with = "no_thinking")]
    thinking: bool,
    #[arg(long)]
    no_thinking: bool,
    #[arg(long)]
    constrain_tools: bool,
}

pub fn run_evaluation(args: EvalArgs) -> Result<()> {
    ensure!(
        (1..=4096).contains(&args.max_tokens_per_round),
        "max-tokens-per-round must be in 1..4096"
    );
    ensure!(
        args.min_pass_rate
            .is_none_or(|v| v.is_finite() && (0.0..=1.0).contains(&v)),
        "min-pass-rate must be in [0,1]"
    );
    ensure!(
        args.report.as_ref().is_none_or(|path| !path.exists()),
        "quality report already exists; choose a new report path"
    );
    let mut cfg = Config::load()?;
    cfg.ctx_size = cfg.ctx_size.max(MIN_CONTEXT);
    let options = crate::startup::ServerArgs {
        model: args.model,
        quality_profile: args.quality_profile,
        backend: args.backend,
        gpu_device: args.gpu_device,
        context_options: args.context_options,
        ctx_size: args.ctx_size,
        slots: args.slots,
        threads: args.threads,
        temperature: args.temperature,
        thinking: args.thinking,
        no_thinking: args.no_thinking,
        constrain_tools: args.constrain_tools,
        ..Default::default()
    };
    cfg = options.apply(cfg);
    cfg.validate()?;
    let path = crate::resolve_model_path(
        cfg.model
            .as_deref()
            .context("evaluate requires --model or a saved model")?,
    )?;
    let cases = args.suite.as_deref().map(quality::load_suite).transpose()?;
    let artifact = quality::fingerprint(&path)?;
    let trial = evaluate_isolated(
        &cfg,
        &path,
        args.partition,
        cases.as_deref(),
        args.max_tokens_per_round,
    )?;
    let report = json!({"schema_version":1,"suite_version":quality::SUITE_VERSION,"artifact":artifact,
        "config":cfg,"seeds":SEEDS,"max_tokens_per_round":args.max_tokens_per_round,"worker_deadline_seconds":TIMEOUT.as_secs(),
        "cases":cases.unwrap_or_else(|| quality::suite(cfg.quality_profile, args.partition, trial.supports_tools)),"result":trial});
    if let Some(path) = args.report {
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .with_context(|| format!("create new report {}", path.display()))?;
        serde_json::to_writer_pretty(&mut file, &report)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        eprintln!("Quality report: {}", path.display());
    } else {
        serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    }
    let rate = trial.passed() as f64 / trial.samples.len().max(1) as f64;
    eprintln!(
        "Quality: {}/{} cases passed ({:.1}%).",
        trial.passed(),
        trial.samples.len(),
        rate * 100.0
    );
    ensure!(
        args.min_pass_rate.is_none_or(|minimum| rate >= minimum),
        "quality score is below the requested minimum"
    );
    Ok(())
}

pub fn probe() -> Result<()> {
    let request: ProbeRequest = serde_json::from_reader(io::stdin().lock())?;
    let trial = evaluate(request)?;
    serde_json::to_writer(io::stdout().lock(), &trial)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_step_quality_requires_the_final_result_and_correct_tool_arguments() {
        let path = crate::test_fixture::tool_feedback_model(
            "probe",
            "{\"query\":\"example\"}",
            "RECOVERED",
            false,
        );
        crate::bench::init_threads(4);
        let model = Model::open(&path, MIN_CONTEXT).unwrap();
        let cfg = Config {
            ctx_size: MIN_CONTEXT,
            slots: 1,
            temperature: 0.0,
            ..Default::default()
        };
        let mut caches = vec![model.new_cache(MIN_CONTEXT).unwrap()];
        let guidance = GuidanceFactory::default();
        let mut case = Case::simple(
            "feedback",
            "Call probe, then acknowledge the result.",
            Expected::Tool {
                name: "probe".into(),
                arguments: json!({"query":"example"}),
            },
        );
        case.tools = vec![
            json!({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}),
        ];
        case.follow_ups.push(quality::FollowUp {
            tool_result: json!({"ok":true}),
            user_update: None,
            tools: Vec::new(),
            schema: None,
            expected: Expected::Text("RECOVERED".into()),
        });
        let sample =
            generate_case(&model, &mut caches, &cfg, &case, 42, &guidance, MAX_TOKENS).unwrap();
        assert!(sample.passed, "{sample:?}");
        assert_eq!(sample.continuations.len(), 1);
        assert_eq!(sample.continuations[0].content, "RECOVERED");
        case.follow_ups[0].expected = Expected::Text("WRONG".into());
        assert_eq!(
            assess(&case, &sample).as_deref(),
            Some("step 2: incorrect answer or extra text")
        );
        case.expected = Expected::Tool {
            name: "probe".into(),
            arguments: json!({"query":"wrong"}),
        };
        let sample =
            generate_case(&model, &mut caches, &cfg, &case, 42, &guidance, MAX_TOKENS).unwrap();
        assert!(!sample.passed);
        assert!(sample.continuations.is_empty());
    }

    #[test]
    fn validation_partition_cannot_be_used_to_select_temperature() {
        let result = search(MIN_CONTEXT, 1, Profile::Balanced, |temperature| {
            let mut candidate = trial(temperature, 8, true);
            candidate.partition = Partition::Validation;
            Ok(candidate)
        });
        assert!(result.is_err());
        let mut candidate = trial(0.0, 8, true);
        candidate.manifest["suite_sha256"] = json!("wrong-suite");
        assert!(
            candidate
                .validate(
                    0.0,
                    MIN_CONTEXT,
                    1,
                    Profile::Balanced,
                    Partition::Tuning,
                    None
                )
                .is_err()
        );
    }

    fn trial(temperature: f64, passed: usize, supports_tools: bool) -> Trial {
        let mut samples = Vec::new();
        for case in suite(supports_tools) {
            for seed in SEEDS {
                let mut sample = Sample {
                    test: case.name.clone(),
                    seed,
                    passed: false,
                    failure: None,
                    completion_tokens: 10,
                    completed: true,
                    content: String::new(),
                    reasoning_content: String::new(),
                    prompt_tokens: 10,
                    elapsed_seconds: 0.1,
                    continuations: Vec::new(),
                    tool_calls: vec![],
                    malformed_tool_calls: 0,
                    repaired_tool_calls: 0,
                    unknown_tool_calls: 0,
                };
                if samples.len() < passed {
                    match &case.expected {
                        Expected::Text(text) => sample.content = text.clone(),
                        Expected::Json(value) => sample.content = value.to_string(),
                        Expected::Tool { name, arguments } => sample.tool_calls.push(ToolCall {
                            name: name.clone(),
                            arguments: arguments.clone(),
                            raw_arguments: None,
                        }),
                    }
                } else {
                    sample.content = "wrong answer".into();
                }
                sample.failure = assess(&case, &sample);
                sample.passed = sample.failure.is_none();
                samples.push(sample);
            }
        }
        Trial {
            temperature,
            context: MIN_CONTEXT,
            slots: 1,
            supports_tools,
            samples,
            elapsed_seconds: 1.0,
            profile: Profile::Balanced,
            max_tokens_per_round: MAX_TOKENS,
            partition: Partition::Tuning,
            manifest: json!({"suite_sha256":quality::suite_fingerprint(&suite(supports_tools)).unwrap()}),
        }
    }

    #[test]
    fn ranking_prefers_success_rate_then_lower_temperature() {
        let result = search(MIN_CONTEXT, 1, Profile::Balanced, |t| {
            Ok(trial(
                t,
                if t == 0.0 {
                    4
                } else if t == 0.7 {
                    5
                } else {
                    7
                },
                true,
            ))
        })
        .unwrap();
        assert_eq!(result.selected_temperature, 0.2);
        assert_eq!(result.selected().passed(), 7);
        assert_eq!(result.trials.len(), 4);
        let perfect = search(MIN_CONTEXT, 1, Profile::Balanced, |t| Ok(trial(t, 8, true))).unwrap();
        assert_eq!(perfect.selected_temperature, 0.0);
        let failed_checks =
            search(MIN_CONTEXT, 1, Profile::Balanced, |t| Ok(trial(t, 0, true))).unwrap();
        assert_eq!(failed_checks.selected().passed(), 0);
        assert_eq!(failed_checks.selected_temperature, 0.0);
    }

    #[test]
    fn failed_and_incomplete_workers_cannot_win_calibration() {
        let result = search(MIN_CONTEXT, 1, Profile::Balanced, |t| {
            if t == 0.0 {
                anyhow::bail!("worker timed out");
            }
            let mut candidate = trial(t, 8, true);
            if t == 0.2 {
                candidate.samples.pop();
            }
            Ok(candidate)
        })
        .unwrap();
        assert_eq!(result.selected_temperature, 0.4);
        assert_eq!(result.failures.len(), 2);
        assert!(
            search(MIN_CONTEXT, 1, Profile::Balanced, |_| anyhow::bail!(
                "worker failure"
            ))
            .is_err()
        );
        let mut repeated = trial(0.0, 8, true);
        repeated.samples[1] = repeated.samples[0].clone();
        assert!(
            repeated
                .validate(
                    0.0,
                    MIN_CONTEXT,
                    1,
                    Profile::Balanced,
                    Partition::Tuning,
                    None
                )
                .is_err()
        );
        let mut wrong_context = trial(0.0, 8, true);
        wrong_context.context = 16384;
        assert!(
            wrong_context
                .validate(
                    0.0,
                    MIN_CONTEXT,
                    1,
                    Profile::Balanced,
                    Partition::Tuning,
                    None
                )
                .is_err()
        );
        let text_only = search(MIN_CONTEXT, 1, Profile::Balanced, |t| {
            Ok(trial(t, 4, false))
        })
        .unwrap();
        assert!(!text_only.selected().supports_tools);
        assert_eq!(text_only.selected().samples.len(), 4);
    }

    #[test]
    fn checks_require_complete_correct_answers_and_real_tool_calls() {
        let cases = suite(true);
        let mut sample = trial(0.0, 8, true).samples.remove(2);
        sample.content = " {\"count\": 3, \"ok\": true} \n".into();
        assert!(assess(&cases[1], &sample).is_none());
        sample.content = "```json\n{\"count\":3,\"ok\":true}\n```".into();
        assert!(assess(&cases[1], &sample).is_some());
        let mut tool = trial(0.0, 8, true).samples.remove(4);
        assert!(assess(&cases[2], &tool).is_none());
        tool.unknown_tool_calls = 1;
        assert_eq!(
            assess(&cases[2], &tool).as_deref(),
            Some("unknown tool name")
        );
        tool.unknown_tool_calls = 0;
        tool.completed = false;
        assert!(assess(&cases[2], &tool).is_some());
        tool.completed = true;
        tool.tool_calls[0].arguments = json!({"city":"Paris"});
        assert!(assess(&cases[2], &tool).is_some());
        tool.tool_calls.clear();
        tool.content = "I will call get_weather for Vilnius".into();
        assert!(assess(&cases[2], &tool).is_some());
    }

    #[test]
    fn invalid_argument_json_is_a_failed_sample_not_a_worker_failure() {
        let raw = r#"{"city":"bad "quotes""}"#;
        let mut candidate = trial(0.0, 8, true);
        let sample = &mut candidate.samples[4];
        sample.tool_calls = vec![ToolCall::from_output("get_weather".into(), raw.into())];
        sample.failure = assess(&suite(true)[2], sample);
        sample.passed = sample.failure.is_none();
        assert_eq!(
            sample.failure.as_deref(),
            Some("invalid tool argument JSON")
        );
        assert_eq!(sample.tool_calls[0].raw_arguments.as_deref(), Some(raw));
        candidate
            .validate(
                0.0,
                MIN_CONTEXT,
                1,
                Profile::Balanced,
                Partition::Tuning,
                None,
            )
            .unwrap();
        assert_eq!(candidate.passed(), 7);
    }
}
