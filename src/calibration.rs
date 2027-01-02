//! Bounded, model-specific temperature calibration for text/tool agent requests.
//! Control tools are descriptions only: their calls are validated, never executed.
use crate::{
    bench,
    chat::{self, Message},
    config::Config,
    mistral,
    model::{ForwardGroup, KvCache, Model},
    optimize::{self, MIN_CONTEXT},
    parser::{Delta, OutputParser},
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

#[derive(Serialize, Deserialize)]
struct ProbeRequest {
    config: Config,
    model_path: PathBuf,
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
    tool_calls: Vec<ToolCall>,
    malformed_tool_calls: usize,
    repaired_tool_calls: usize,
    #[serde(default)]
    unknown_tool_calls: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Trial {
    pub temperature: f64,
    pub context: usize,
    pub slots: usize,
    pub supports_tools: bool,
    pub samples: Vec<Sample>,
    elapsed_seconds: f64,
}

impl Trial {
    pub fn passed(&self) -> usize {
        self.samples.iter().filter(|s| s.passed).count()
    }

    fn validate(&self, temperature: f64, context: usize, slots: usize) -> Result<()> {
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
        let cases = suite(self.supports_tools);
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
                    && sample.completion_tokens <= MAX_TOKENS,
                "invalid calibration sample"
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
    mut probe: impl FnMut(f64) -> Result<Trial>,
) -> Result<Calibration> {
    let mut trials = Vec::new();
    let mut failures = Vec::new();
    for temperature in TEMPERATURES {
        eprintln!("  Temperature {temperature}: running text, JSON and supported tool checks...");
        match probe(temperature).and_then(|trial| {
            trial.validate(temperature, context, slots)?;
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
        suite_version: 1,
        seeds: SEEDS,
        selected_temperature: selected.temperature,
        trials,
        failures,
    })
}

pub fn run(cfg: &Config, path: &Path) -> Result<Calibration> {
    eprintln!("\nCalibrating the server's default temperature for agent requests.");
    eprintln!(
        "Four bounded workers, two fixed seeds per check; up to 300 seconds per temperature."
    );
    search(cfg.ctx_size, cfg.slots, |temperature| {
        let mut config = cfg.clone();
        config.temperature = temperature;
        optimize::run_worker(
            "optimize-temperature-probe",
            &ProbeRequest {
                config,
                model_path: path.into(),
            },
            TIMEOUT,
        )
    })
}

enum Expected {
    Text(&'static str),
    Json(Value),
    Tool {
        name: &'static str,
        arguments: Value,
    },
}

struct Case {
    name: &'static str,
    prompt: &'static str,
    tools: Vec<Value>,
    expected: Expected,
}

fn suite(supports_tools: bool) -> Vec<Case> {
    let mut cases = vec![
        Case {
            name: "arithmetic",
            prompt: "What is 17 + 25? Reply with the number only.",
            tools: vec![],
            expected: Expected::Text("42"),
        },
        Case {
            name: "json",
            prompt: "Return exactly one JSON object with keys ok and count. Set ok to true and count to 3. Do not add Markdown or explanations.",
            tools: vec![],
            expected: Expected::Json(json!({"ok":true,"count":3})),
        },
    ];
    if !supports_tools {
        return cases;
    }
    let tools = vec![
        json!({"type":"function","function":{"name":"get_weather","description":"Get current weather in a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}),
        json!({"type":"function","function":{"name":"get_disk_space","description":"Check free disk space at a path.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}),
        json!({"type":"function","function":{"name":"plan_tasks","description":"Record the ordered steps of a coding task.","parameters":{"type":"object","properties":{"steps":{"type":"array","items":{"type":"string","enum":["create_project","implement_game","build_game"]}}},"required":["steps"],"additionalProperties":false}}}),
        json!({"type":"function","function":{"name":"write_file","description":"Write a text file.","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"],"additionalProperties":false}}}),
    ];
    cases.push(Case {
        name: "tool_selection",
        prompt: "What's the current weather in Vilnius?",
        tools: tools.clone(),
        expected: Expected::Tool {
            name: "get_weather",
            arguments: json!({"city":"Vilnius"}),
        },
    });
    cases.push(Case { name: "agent_plan", prompt: "Create a Rust Snake game using macroquad. First call plan_tasks with these steps in this order: create_project, implement_game, build_game. Only make that tool call on this turn; do not write files yet.", tools, expected: Expected::Tool { name:"plan_tasks", arguments:json!({"steps":["create_project","implement_game","build_game"]}) } });
    cases
}

fn assess(case: &Case, sample: &Sample) -> Option<String> {
    if !sample.completed {
        return Some(format!("generation reached the {MAX_TOKENS}-token limit"));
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
    let matches = match &case.expected {
        Expected::Text(expected) => {
            sample.tool_calls.is_empty() && sample.content.trim() == *expected
        }
        Expected::Json(expected) => {
            sample.tool_calls.is_empty()
                && serde_json::from_str::<Value>(sample.content.trim())
                    .is_ok_and(|actual| actual == *expected)
        }
        Expected::Tool { name, arguments } => {
            sample.tool_calls.len() == 1
                && sample.tool_calls[0].name == *name
                && sample.tool_calls[0].arguments == *arguments
        }
    };
    (!matches).then(|| {
        match case.expected {
            Expected::Text(_) => "incorrect answer or extra text",
            Expected::Json(_) => "response is not the required JSON object",
            Expected::Tool { .. } => "expected one matching tool call with the required arguments",
        }
        .into()
    })
}

fn prompt(model: &Model, case: &Case, thinking: bool) -> Result<String> {
    let messages: Vec<Message> = vec![serde_json::from_value(
        json!({"role":"user","content":case.prompt}),
    )?];
    let tools = (!case.tools.is_empty()).then_some(case.tools.as_slice());
    if let Some(format) = model.tok.mistral_format() {
        return mistral::render(format, &messages, tools);
    }
    if matches!(model.gguf.arch(), "qwen35" | "qwen35moe") {
        return Ok(chat::render_qwen35(&messages, tools, thinking, false)?.text);
    }
    Ok(chat::render_prompt(&messages, tools, thinking))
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
) -> Result<Sample> {
    model.restore_cache(caches, 0, 0)?;
    let tokens = model.tok.encode(&prompt(model, case, cfg.enable_thinking)?);
    ensure!(
        !tokens.is_empty() && tokens.len() + MAX_TOKENS <= cfg.ctx_size,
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
    let mut parser = match model.tok.mistral_format() {
        Some(format) => OutputParser::for_mistral(format, &case.tools),
        None => {
            OutputParser::for_request(cfg.enable_thinking && model.hybrid.is_some(), &case.tools)
        }
    };
    let mut decoder = ByteDecoder::new();
    let mut generated = Vec::new();
    let mut deltas = Vec::new();
    let mut completed = false;
    for _ in 0..MAX_TOKENS {
        let token = sampler.sample(&logits, &params, &generated);
        if model.tok.is_eos(token) {
            completed = true;
            break;
        }
        generated.push(token);
        deltas.extend(parser.feed(&decoder.push(model.tok.token_to_bytes(token))));
        if generated.len() == MAX_TOKENS {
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
        test: case.name.into(),
        seed,
        passed: false,
        failure: None,
        completion_tokens: generated.len(),
        completed,
        content: String::new(),
        tool_calls: Vec::new(),
        malformed_tool_calls: stats.malformed,
        repaired_tool_calls: stats.repaired,
        unknown_tool_calls: stats.unknown,
    };
    for delta in deltas {
        match delta {
            Delta::Content(text) => sample.content.push_str(&text),
            Delta::ToolCall {
                name, arguments, ..
            } => sample
                .tool_calls
                .push(ToolCall::from_output(name, arguments)),
            Delta::Reasoning(_) => {}
        }
    }
    sample.failure = assess(case, &sample);
    sample.passed = sample.failure.is_none();
    Ok(sample)
}

fn evaluate(request: ProbeRequest) -> Result<Trial> {
    let cfg = request.config;
    cfg.validate()?;
    ensure!(
        cfg.ctx_size >= MIN_CONTEXT,
        "temperature calibration requires at least 32k context"
    );
    ensure!(
        TEMPERATURES.contains(&cfg.temperature),
        "unsupported calibration temperature"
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
    model.set_backend(cfg.backend, cfg.gpu_device, cfg.slots)?;
    let memory = model
        .memory_plan
        .as_ref()
        .context("missing calibration memory plan")?;
    ensure!(
        memory.context == cfg.ctx_size && memory.slots == cfg.slots,
        "calibration allocation does not match the selected profile"
    );
    let supports_tools = model.tok.mistral_format() != Some(mistral::Format::Legacy);
    let mut caches = (0..cfg.slots)
        .map(|_| model.new_cache(cfg.ctx_size))
        .collect::<Result<Vec<_>>>()?;
    let mut samples = Vec::new();
    for case in suite(supports_tools) {
        for seed in SEEDS {
            samples.push(generate(&model, &mut caches, &cfg, &case, seed)?);
        }
    }
    Ok(Trial {
        temperature: cfg.temperature,
        context: cfg.ctx_size,
        slots: cfg.slots,
        supports_tools,
        samples,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    })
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

    fn trial(temperature: f64, passed: usize, supports_tools: bool) -> Trial {
        let mut samples = Vec::new();
        for case in suite(supports_tools) {
            for seed in SEEDS {
                let mut sample = Sample {
                    test: case.name.into(),
                    seed,
                    passed: false,
                    failure: None,
                    completion_tokens: 10,
                    completed: true,
                    content: String::new(),
                    tool_calls: vec![],
                    malformed_tool_calls: 0,
                    repaired_tool_calls: 0,
                    unknown_tool_calls: 0,
                };
                if samples.len() < passed {
                    match &case.expected {
                        Expected::Text(text) => sample.content = (*text).into(),
                        Expected::Json(value) => sample.content = value.to_string(),
                        Expected::Tool { name, arguments } => sample.tool_calls.push(ToolCall {
                            name: (*name).into(),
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
        }
    }

    #[test]
    fn ranking_prefers_success_rate_then_lower_temperature() {
        let result = search(MIN_CONTEXT, 1, |t| {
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
        let perfect = search(MIN_CONTEXT, 1, |t| Ok(trial(t, 8, true))).unwrap();
        assert_eq!(perfect.selected_temperature, 0.0);
        let failed_checks = search(MIN_CONTEXT, 1, |t| Ok(trial(t, 0, true))).unwrap();
        assert_eq!(failed_checks.selected().passed(), 0);
        assert_eq!(failed_checks.selected_temperature, 0.0);
    }

    #[test]
    fn failed_and_incomplete_workers_cannot_win_calibration() {
        let result = search(MIN_CONTEXT, 1, |t| {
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
        assert!(search(MIN_CONTEXT, 1, |_| anyhow::bail!("worker failure")).is_err());
        let mut repeated = trial(0.0, 8, true);
        repeated.samples[1] = repeated.samples[0].clone();
        assert!(repeated.validate(0.0, MIN_CONTEXT, 1).is_err());
        let mut wrong_context = trial(0.0, 8, true);
        wrong_context.context = 16384;
        assert!(wrong_context.validate(0.0, MIN_CONTEXT, 1).is_err());
        let text_only = search(MIN_CONTEXT, 1, |t| Ok(trial(t, 4, false))).unwrap();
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
        candidate.validate(0.0, MIN_CONTEXT, 1).unwrap();
        assert_eq!(candidate.passed(), 7);
    }
}
