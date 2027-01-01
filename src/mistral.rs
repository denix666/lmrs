//! Text chat and tool protocols for Mistral 7B and Ministral 3 Instruct.
use crate::{
    chat::Message,
    gguf::Gguf,
    parser::{Delta, ToolParseStats},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{HashMap, HashSet},
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Legacy,
    ToolsJson,
    Tekken,
}

impl Format {
    pub fn from_gguf(g: &Gguf, tokens: &HashMap<String, u32>) -> Result<Option<Self>> {
        match g.arch() {
            "llama" => {
                ensure!(
                    g.get_str("tokenizer.ggml.model") == Some("llama"),
                    "Mistral 7B requires SentencePiece BPE"
                );
                Ok(Some(if tokens.contains_key("[TOOL_CALLS]") {
                    Self::ToolsJson
                } else {
                    Self::Legacy
                }))
            }
            "mistral3" => {
                ensure!(
                    g.get_str("tokenizer.ggml.pre") == Some("tekken"),
                    "Ministral 3 requires the Tekken tokenizer"
                );
                for token in [
                    "[INST]",
                    "[/INST]",
                    "[ARGS]",
                    "[TOOL_CALLS]",
                    "[SYSTEM_PROMPT]",
                    "[/SYSTEM_PROMPT]",
                ] {
                    ensure!(
                        tokens.contains_key(token),
                        "missing Ministral 3 special token {token}"
                    );
                }
                Ok(Some(Self::Tekken))
            }
            _ => Ok(None),
        }
    }
}

fn arguments(value: &Value) -> Result<Value> {
    let value = match value {
        Value::String(s) if s.trim().is_empty() => json!({}),
        Value::String(s) => serde_json::from_str(s).context("tool arguments are not valid JSON")?,
        Value::Null => json!({}),
        value => value.clone(),
    };
    ensure!(value.is_object(), "tool arguments must be a JSON object");
    Ok(value)
}

/// BOS is supplied by the tokenizer, never duplicated in the rendered text.
pub fn render(format: Format, messages: &[Message], tools: Option<&[Value]>) -> Result<String> {
    ensure!(!messages.is_empty(), "messages must not be empty");
    let leading = messages
        .iter()
        .take_while(|m| matches!(m.role.as_str(), "system" | "developer"))
        .count();
    let system = messages[..leading]
        .iter()
        .map(Message::content_text)
        .collect::<Vec<_>>()
        .join("\n\n");
    let messages = &messages[leading..];
    let last_user = messages
        .iter()
        .rposition(|m| m.role == "user")
        .context("Mistral needs a user message")?;
    ensure!(
        messages
            .last()
            .is_some_and(|m| matches!(m.role.as_str(), "user" | "tool")),
        "Mistral generation must follow a user message or tool result"
    );
    let tools = tools.filter(|t| !t.is_empty());
    if format == Format::Legacy {
        ensure!(
            tools.is_none()
                && messages
                    .iter()
                    .all(|m| m.role != "tool" && m.tool_calls.as_ref().is_none_or(Vec::is_empty)),
            "Mistral 7B v0.2 does not support tool calls; use v0.3 or Ministral 3"
        );
    }
    let serialize = crate::chat::json_for_hf_template;
    let mut prompt = String::new();
    if format == Format::Tekken {
        if leading > 0 {
            prompt.push_str(&format!("[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]"));
        }
        if let Some(tools) = tools {
            prompt.push_str(&format!(
                "[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]",
                serialize(&json!(tools))
            ));
        }
    }
    let mut expect_user = true;
    let mut ids = HashMap::<String, String>::new();
    let mut pending = HashSet::new();
    for (index, message) in messages.iter().enumerate() {
        let content = message.content_text();
        let calls = message
            .tool_calls
            .as_deref()
            .filter(|calls| !calls.is_empty());
        match message.role.as_str() {
            "user" => {
                ensure!(
                    expect_user && calls.is_none() && pending.is_empty(),
                    "Mistral conversation roles must alternate user/assistant, with matched tool calls/results"
                );
                expect_user = false;
                if format == Format::ToolsJson && index == last_user {
                    if let Some(tools) = tools {
                        prompt.push_str(&format!(
                            "[AVAILABLE_TOOLS]{}[/AVAILABLE_TOOLS]",
                            serialize(&json!(tools))
                        ));
                    }
                }
                // SentencePiece adds its own metaspace prefix after control tokens.
                prompt.push_str(if format == Format::Legacy {
                    "[INST] "
                } else {
                    "[INST]"
                });
                if !system.is_empty()
                    && ((format == Format::Legacy && index == 0)
                        || (format == Format::ToolsJson && index == last_user))
                {
                    prompt.push_str(&system);
                    prompt.push_str("\n\n");
                }
                prompt.push_str(&content);
                prompt.push_str(if format == Format::Legacy {
                    " [/INST]"
                } else {
                    "[/INST]"
                });
            }
            "assistant" => {
                ensure!(
                    !expect_user && pending.is_empty(),
                    "assistant message has no preceding user or completed tool results"
                );
                if let Some(calls) = calls {
                    let mut serialized = Vec::new();
                    if format == Format::Tekken {
                        prompt.push_str(&content);
                    }
                    for call in calls {
                        ensure!(
                            call.kind == "function" && !call.function.name.is_empty(),
                            "invalid function call"
                        );
                        let id = call
                            .id
                            .as_deref()
                            .context("tool call must have an id for matching its result")?;
                        ensure!(!ids.contains_key(id), "duplicate tool call id {id:?}");
                        let short_id = format!("{:09}", ids.len());
                        ids.insert(id.into(), short_id.clone());
                        pending.insert(id.to_string());
                        let args = arguments(&call.function.arguments)?;
                        if format == Format::Tekken {
                            prompt.push_str(&format!(
                                "[TOOL_CALLS]{}[ARGS]{}",
                                call.function.name,
                                serialize(&args)
                            ));
                        } else {
                            serialized.push(
                                json!({"name":call.function.name,"arguments":args,"id":short_id}),
                            );
                        }
                    }
                    if format == Format::ToolsJson {
                        prompt.push_str(&format!("[TOOL_CALLS]{}", serialize(&json!(serialized))));
                    }
                } else {
                    expect_user = true;
                    prompt.push_str(&content);
                }
                prompt.push_str("</s>");
            }
            "tool" => {
                let id = message
                    .tool_call_id
                    .as_deref()
                    .context("tool result requires tool_call_id")?;
                ensure!(
                    pending.remove(id),
                    "tool result has no pending call with id {id:?}"
                );
                prompt.push_str("[TOOL_RESULTS]");
                if format == Format::Tekken {
                    prompt.push_str(&content);
                } else {
                    let content =
                        serde_json::from_str::<Value>(&content).unwrap_or(Value::String(content));
                    prompt.push_str(&serialize(&json!({"content":content,"call_id":ids[id]})));
                }
                prompt.push_str("[/TOOL_RESULTS]");
            }
            role => anyhow::bail!(
                "unsupported Mistral message role {role:?}; system/developer messages must precede the conversation"
            ),
        }
    }
    ensure!(
        pending.is_empty(),
        "missing results for one or more tool calls"
    );
    Ok(prompt)
}

const TOOL: &str = "[TOOL_CALLS]";
const ARGS: &str = "[ARGS]";

pub struct Parser {
    format: Format,
    names: HashSet<String>,
    pending: String,
    in_tool: bool,
    calls: usize,
    stats: ToolParseStats,
}

impl Parser {
    pub fn new(format: Format, tools: &[Value]) -> Self {
        Self {
            format,
            names: tools
                .iter()
                .filter_map(|tool| {
                    tool.get("function")
                        .unwrap_or(tool)
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .collect(),
            pending: String::new(),
            in_tool: false,
            calls: 0,
            stats: ToolParseStats::default(),
        }
    }
    pub fn calls(&self) -> usize {
        self.calls
    }
    pub fn stats(&self) -> ToolParseStats {
        self.stats
    }

    pub fn feed(&mut self, text: &str, finish: bool) -> Vec<Delta> {
        self.pending.push_str(text);
        let mut out = Vec::new();
        loop {
            if !self.in_tool {
                if self.format != Format::Legacy {
                    if let Some(index) = self.pending.find(TOOL) {
                        if index > 0 {
                            out.push(Delta::Content(self.pending[..index].into()));
                        }
                        self.pending.drain(..index + TOOL.len());
                        self.in_tool = true;
                        continue;
                    }
                }
                let keep = if finish || self.format == Format::Legacy {
                    0
                } else {
                    (1..TOOL.len())
                        .rev()
                        .find(|&n| self.pending.ends_with(&TOOL[..n]))
                        .unwrap_or(0)
                };
                let emit = self.pending.len() - keep;
                if emit > 0 {
                    out.push(Delta::Content(self.pending.drain(..emit).collect()));
                }
                break;
            }
            let parsed = if self.format == Format::Tekken {
                self.pending.find(ARGS).map(|pos| {
                    (
                        Some(self.pending[..pos].trim().to_string()),
                        pos + ARGS.len(),
                    )
                })
            } else {
                Some((None, 0))
            };
            let mut complete = None;
            if let Some((name, start)) = parsed {
                let mut stream =
                    serde_json::Deserializer::from_str(&self.pending[start..]).into_iter::<Value>();
                if let Some(Ok(value)) = stream.next() {
                    complete = Some((name, value, start + stream.byte_offset()));
                }
            }
            if let Some((name, value, end)) = complete {
                let values = match name {
                    Some(name) => vec![json!({"name":name,"arguments":value})],
                    None => value.as_array().cloned().unwrap_or_default(),
                };
                let valid = !values.is_empty()
                    && values.iter().all(|call| {
                        call.get("name")
                            .and_then(Value::as_str)
                            .is_some_and(|n| self.names.contains(n))
                            && call.get("arguments").is_some_and(Value::is_object)
                    });
                if valid {
                    static SEQUENCE: AtomicU64 = AtomicU64::new(1);
                    for call in values {
                        let id = format!("{:09x}", SEQUENCE.fetch_add(1, Ordering::Relaxed));
                        out.push(Delta::ToolCall {
                            index: self.calls,
                            id,
                            name: call["name"].as_str().unwrap().into(),
                            arguments: call["arguments"].to_string(),
                        });
                        self.calls += 1;
                    }
                } else {
                    self.stats.malformed += 1;
                    out.push(Delta::Content(format!("{TOOL}{}", &self.pending[..end])));
                }
                self.pending.drain(..end);
                self.in_tool = false;
                continue;
            }
            if finish {
                self.stats.malformed += 1;
                out.push(Delta::Content(format!(
                    "{TOOL}{}",
                    std::mem::take(&mut self.pending)
                )));
                self.in_tool = false;
            }
            break;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn messages(value: Value) -> Vec<Message> {
        serde_json::from_value(value).unwrap()
    }
    fn tools() -> Vec<Value> {
        vec![
            json!({"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}),
        ]
    }

    #[test]
    fn mistral_formats_preserve_system_history_and_tool_associations() {
        let history = messages(json!([
            {"role":"system","content":"Be concise."}, {"role":"user","content":"Weather?"},
            {"role":"assistant","tool_calls":[{"id":"call_external-long-id","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Vilnius\"}"}}]},
            {"role":"tool","tool_call_id":"call_external-long-id","content":"Sunny"}
        ]));
        let text = render(Format::ToolsJson, &history, Some(&tools())).unwrap();
        assert!(text.contains("[INST]Be concise.\n\nWeather?[/INST]"));
        assert!(text.contains("[TOOL_CALLS][{\"name\": \"weather\", \"arguments\": {\"city\": \"Vilnius\"}, \"id\": \"000000000\"}]</s>"));
        assert!(text.ends_with(
            "[TOOL_RESULTS]{\"content\": \"Sunny\", \"call_id\": \"000000000\"}[/TOOL_RESULTS]"
        ));
        let text = render(Format::Tekken, &history, Some(&tools())).unwrap();
        assert!(text.starts_with("[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT][AVAILABLE_TOOLS]"));
        assert!(
            text.contains(
                "[INST]Weather?[/INST][TOOL_CALLS]weather[ARGS]{\"city\": \"Vilnius\"}</s>"
            )
        );
        assert!(text.ends_with("[TOOL_RESULTS]Sunny[/TOOL_RESULTS]"));
        assert!(!text.contains("<s>") && !text.contains("im_start"));
        assert!(render(Format::Legacy, &history, None).is_err());
        let history = messages(
            json!([{"role":"system","content":"Brief."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"},{"role":"user","content":"Again"}]),
        );
        assert_eq!(
            render(Format::Legacy, &history, None).unwrap(),
            "[INST] Brief.\n\nHi [/INST]Hello</s>[INST] Again [/INST]"
        );
    }

    #[test]
    fn mistral_rejects_unmatched_tools_and_invalid_conversation_roles() {
        for value in [
            json!([]),
            json!([{"role":"system","content":"Only system"}]),
            json!([{"role":"user","content":"Hi"},{"role":"user","content":"Again"}]),
            json!([{"role":"user","content":"Hi"},{"role":"tool","tool_call_id":"unknown","content":"Bad"}]),
            json!([{"role":"user","content":"Hi"},{"role":"system","content":"Late"}]),
        ] {
            for format in [Format::Legacy, Format::ToolsJson, Format::Tekken] {
                assert!(render(format, &messages(value.clone()), None).is_err());
            }
        }
    }

    #[test]
    fn mistral_streaming_tools_handle_fragmentation_and_never_emit_partial_calls() {
        for (format, text) in [
            (
                Format::ToolsJson,
                "Checking.[TOOL_CALLS] [{\"name\":\"weather\",\"arguments\":{\"city\":\"Vilnius\",\"note\":\"[TOOL_CALLS]\"}}]",
            ),
            (
                Format::Tekken,
                "Checking.[TOOL_CALLS]weather[ARGS]{\"city\":\"Vilnius\",\"note\":\"[TOOL_CALLS]\"}",
            ),
        ] {
            let mut parser = crate::parser::OutputParser::for_mistral(format, &tools());
            let mut deltas = Vec::new();
            for ch in text.chars() {
                deltas.extend(parser.feed(&ch.to_string()));
            }
            deltas.extend(parser.finish());
            assert_eq!(parser.tool_calls(), 1);
            assert_eq!(parser.tool_parse_stats().malformed, 0);
            let content = deltas
                .iter()
                .filter_map(|d| {
                    if let Delta::Content(s) = d {
                        Some(s.as_str())
                    } else {
                        None
                    }
                })
                .collect::<String>();
            assert_eq!(content, "Checking.");
            let call = deltas
                .iter()
                .find(|d| matches!(d, Delta::ToolCall { .. }))
                .unwrap();
            let Delta::ToolCall {
                index,
                id,
                name,
                arguments,
            } = call
            else {
                unreachable!()
            };
            assert_eq!(*index, 0);
            assert_eq!(id.len(), 9);
            assert_eq!(name, "weather");
            assert_eq!(
                serde_json::from_str::<Value>(arguments).unwrap()["city"],
                "Vilnius"
            );
        }
        for text in [
            "[TOOL_CALLS]weather[ARGS]{\"city\":",
            "[TOOL_CALLS]unknown[ARGS]{}",
        ] {
            let mut parser = crate::parser::OutputParser::for_mistral(Format::Tekken, &tools());
            let mut deltas = parser.feed(text);
            deltas.extend(parser.finish());
            assert_eq!(parser.tool_calls(), 0);
            assert_eq!(parser.tool_parse_stats().malformed, 1);
            assert!(deltas.iter().all(|d| matches!(d, Delta::Content(_))));
        }
    }

    #[test]
    fn mistral_parallel_tools_and_literal_think_tags_survive_streaming() {
        let mut parser = crate::parser::OutputParser::for_mistral(Format::Tekken, &tools());
        let mut out = parser.feed("<think>literal</think>[TOOL_CALLS]weather[ARGS]{}");
        out.extend(parser.feed("[TOOL_CALLS]weather[ARGS]{\"city\":\"Kaunas\"}"));
        out.extend(parser.finish());
        assert_eq!(parser.tool_calls(), 2);
        assert!(
            out.iter()
                .any(|d| matches!(d, Delta::Content(s) if s == "<think>literal</think>"))
        );
        assert!(!out.iter().any(|d| matches!(d, Delta::Reasoning(_))));
    }

    fn forward(
        model: &crate::model::Model,
        caches: &mut [crate::model::KvCache],
        tokens: &[u32],
        position: usize,
    ) -> Vec<f32> {
        model
            .forward(
                caches,
                &[crate::model::ForwardGroup {
                    slot: 0,
                    tokens,
                    start_pos: position,
                }],
                &[true],
            )
            .unwrap()
            .pop()
            .unwrap()
            .unwrap()
    }

    #[test]
    fn dense_mistral_prefill_decode_and_gqa_match_across_chunk_sizes() {
        use crate::{
            model::Model,
            options::{ContextOptions, KvType},
        };
        crate::bench::init_threads(4);
        for format in [Format::Legacy, Format::ToolsJson, Format::Tekken] {
            let path = crate::test_fixture::mistral_model(format, false);
            let model = Model::open_with_options(
                &path,
                64,
                ContextOptions {
                    kv_cache_type: KvType::F32,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(model.tok.mistral_format(), Some(format));
            assert!(
                model
                    .layers
                    .iter()
                    .all(|l| l.attn_q_norm.is_empty() && l.attn_k_norm.is_empty())
            );
            assert_ne!(model.cfg.q_dim, model.cfg.hidden_size);
            assert_eq!(model.output.is_none(), format == Format::Tekken);
            let tokens: Vec<u32> = (40..80).collect();
            let mut full = vec![model.new_cache(64).unwrap()];
            let expected = forward(&model, &mut full, &tokens, 0);
            for chunk in [1, 7, 16] {
                let mut caches = vec![model.new_cache(64).unwrap()];
                let mut actual = Vec::new();
                for (i, part) in tokens.chunks(chunk).enumerate() {
                    actual = forward(&model, &mut caches, part, i * chunk);
                }
                let error = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(error < 2e-5, "{format:?} chunk={chunk}, error={error}");
            }
        }
    }

    #[test]
    #[ignore = "writes synthetic GGUF models for independent llama.cpp validation"]
    fn export_mistral_reference_fixtures() {
        let root = std::path::PathBuf::from(std::env::var("LMRS_MISTRAL_REFERENCE_DIR").unwrap());
        std::fs::create_dir_all(&root).unwrap();
        for (name, format) in [
            ("legacy", Format::Legacy),
            ("tools", Format::ToolsJson),
            ("tekken", Format::Tekken),
        ] {
            let path = crate::test_fixture::mistral_model(format, false);
            std::fs::copy(path, root.join(format!("{name}.gguf"))).unwrap();
        }
    }

    #[test]
    #[ignore = "requires LMRS_MISTRAL_LOGITS from an independent inference reference"]
    fn mistral_matches_reference_probabilities() {
        use crate::{
            model::Model,
            options::{ContextOptions, KvType},
        };
        crate::bench::init_threads(6);
        let input = std::env::var("LMRS_MISTRAL_LOGITS").unwrap();
        let models: Value = serde_json::from_slice(&std::fs::read(input).unwrap()).unwrap();
        for entry in models.as_array().unwrap() {
            let context = entry["context"].as_u64().unwrap() as usize;
            let path = std::path::Path::new(entry["model"].as_str().unwrap());
            let model = Model::open_with_options(
                path,
                context,
                ContextOptions {
                    kv_cache_type: KvType::F32,
                    ..Default::default()
                },
            )
            .unwrap();
            for case in entry["cases"].as_array().unwrap() {
                let tokens: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
                let mut caches = vec![model.new_cache(context).unwrap()];
                let mut logits = Vec::new();
                for (i, chunk) in tokens.chunks(128).enumerate() {
                    logits = forward(&model, &mut caches, chunk, i * 128);
                }
                let generated: Vec<u32> =
                    serde_json::from_value(case["response"]["tokens"].clone()).unwrap();
                let mut position = 0;
                for (i, step) in case["response"]["completion_probabilities"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .enumerate()
                {
                    // llama-server can combine UTF-8 fragments into one visible
                    // probability event. Advance through every actual token.
                    let offset = step["generated_offset"].as_u64().unwrap() as usize;
                    while position < offset {
                        logits = forward(
                            &model,
                            &mut caches,
                            &generated[position..position + 1],
                            tokens.len() + position,
                        );
                        position += 1;
                    }
                    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum: f64 = logits.iter().map(|&v| ((v - max) as f64).exp()).sum();
                    let mut error = 0.0f64;
                    let mut total = 0.0;
                    let top = step["top_logprobs"].as_array().unwrap();
                    assert!(top.len() >= 10);
                    for token in top {
                        let id = token["id"].as_u64().unwrap() as usize;
                        let expected = token["logprob"].as_f64().unwrap().exp();
                        let difference = (((logits[id] - max) as f64).exp() / sum - expected).abs();
                        error = error.max(difference);
                        total += difference;
                    }
                    eprintln!(
                        "{} step={i} max_probability_error={error:.7} top_l1={total:.7}",
                        path.display()
                    );
                    assert!(error < 0.003 && total < 0.01);
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA; verifies Mistral rotary layout, optional Q/K norms and mixed placement"]
    fn mistral_cuda_and_mixed_match_cpu() {
        use crate::{
            backend::Backend,
            model::Model,
            options::{ContextOptions, GpuLayers, GpuWeightType, KvType},
        };
        crate::bench::init_threads(4);
        for format in [Format::ToolsJson, Format::Tekken] {
            for quantized in [false, true] {
                let path = crate::test_fixture::mistral_model(format, quantized);
                let options = ContextOptions {
                    kv_cache_type: KvType::F16,
                    gpu_weight_type: GpuWeightType::Native,
                    ..Default::default()
                };
                let cpu = Model::open_with_options(&path, 64, options.clone()).unwrap();
                let tokens: Vec<u32> = (40..80).collect();
                let mut caches = vec![cpu.new_cache(64).unwrap()];
                let expected = forward(&cpu, &mut caches, &tokens, 0);
                for layers in [GpuLayers::default(), GpuLayers::Count(1)] {
                    let mut gpu = Model::open_with_options(
                        &path,
                        64,
                        ContextOptions {
                            gpu_layers: layers,
                            ..options.clone()
                        },
                    )
                    .unwrap();
                    gpu.set_backend(Backend::Cuda, 0, 1).unwrap();
                    for chunk in [1, 13, 40] {
                        let mut caches = vec![gpu.new_cache(64).unwrap()];
                        let mut actual = Vec::new();
                        for (i, part) in tokens.chunks(chunk).enumerate() {
                            actual = forward(&gpu, &mut caches, part, i * chunk);
                        }
                        let error = actual
                            .iter()
                            .zip(&expected)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        eprintln!(
                            "{format:?}, quantized={quantized}, layers={layers:?}, chunk={chunk}: error={error}"
                        );
                        assert!(error < 0.03);
                    }
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and LMRS_MISTRAL_MODEL; validates trained weights at 32k capacity"]
    fn mistral_trained_cuda_matches_cpu() {
        use crate::{
            backend::Backend,
            model::Model,
            options::{ContextOptions, GpuLayerPolicy, GpuLayers, GpuWeightType, KvType},
        };
        crate::bench::init_threads(6);
        let path = std::env::var("LMRS_MISTRAL_MODEL").unwrap();
        let options = ContextOptions {
            kv_cache_type: KvType::F16,
            gpu_weight_type: GpuWeightType::Native,
            ..Default::default()
        };
        let cpu =
            Model::open_with_options(std::path::Path::new(&path), 32768, options.clone()).unwrap();
        let format = cpu.tok.mistral_format().unwrap();
        let prompt = render(
            format,
            &messages(
                json!([{"role":"user","content":"What is 17 + 25? Answer with the number only."}]),
            ),
            None,
        )
        .unwrap();
        let tokens = cpu.tok.encode(&prompt);
        let mut caches = vec![cpu.new_cache(32768).unwrap()];
        let mut expected = vec![forward(&cpu, &mut caches, &tokens, 0)];
        let mut generated = Vec::new();
        for step in 0..2 {
            let next = expected
                .last()
                .unwrap()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            generated.push(next);
            expected.push(forward(&cpu, &mut caches, &[next], tokens.len() + step));
        }
        drop(caches);
        drop(cpu);
        let mut gpu = Model::open_with_options(
            std::path::Path::new(&path),
            32768,
            ContextOptions {
                gpu_layers: if format == Format::Tekken {
                    GpuLayers::default()
                } else {
                    GpuLayers::Policy(GpuLayerPolicy::Auto)
                },
                ram_offload: format == Format::Tekken,
                ..options
            },
        )
        .unwrap();
        gpu.set_backend(Backend::Cuda, 0, 1).unwrap();
        let mut caches = vec![gpu.new_cache(32768).unwrap()];
        let mut actual = forward(&gpu, &mut caches, &tokens, 0);
        let probabilities = |values: &[f32]| {
            let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f64> = values.iter().map(|&v| ((v - max) as f64).exp()).collect();
            let sum: f64 = weights.iter().sum();
            weights.into_iter().map(|w| w / sum).collect::<Vec<_>>()
        };
        for (step, reference) in expected.iter().enumerate() {
            let reference = probabilities(reference);
            let measured = probabilities(&actual);
            let error = reference
                .iter()
                .zip(&measured)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            let l1: f64 = reference
                .iter()
                .zip(&measured)
                .map(|(a, b)| (a - b).abs())
                .sum();
            eprintln!(
                "trained {format:?}, backend={}, step={step}, max_probability_error={error:.7}, l1={l1:.7}",
                gpu.backend_name()
            );
            assert!(error < 0.005 && l1 < 0.02);
            if step < generated.len() {
                actual = forward(
                    &gpu,
                    &mut caches,
                    &generated[step..step + 1],
                    tokens.len() + step,
                );
            }
        }
    }
}
