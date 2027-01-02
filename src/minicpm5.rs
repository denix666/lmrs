//! MiniCPM5 text chat and native XML function calls.
use crate::{
    chat::{Message, json_for_hf_template},
    gguf::Gguf,
};
use anyhow::{Result, ensure};
use serde_json::{Map, Value};
use std::collections::HashMap;

pub const TOOL_OPEN: &str = "<function";
pub const TOOL_CLOSE: &str = "</function>";

pub fn is_model(g: &Gguf) -> bool {
    g.arch() == "llama" && g.get_str("tokenizer.ggml.pre") == Some("minicpm5")
}

pub fn output_token(token: &str) -> bool {
    matches!(
        token,
        "<function" | "</function>" | "<param" | "</param>" | "<think>" | "</think>"
    )
}

pub fn attribute(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('\r', "&#13;")
        .replace('\n', "&#10;")
        .replace('\t', "&#9;")
}

pub(crate) fn string_parameter(schema: &Value) -> bool {
    schema.get("type").and_then(Value::as_str) == Some("string")
        || schema.get("const").is_some_and(Value::is_string)
        || schema
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|items| !items.is_empty() && items.iter().all(Value::is_string))
}

fn cdata(value: &str) -> String {
    format!("<![CDATA[{}]]>", value.replace("]]>", "]]]]><![CDATA[>"))
}

/// Jinja renders non-string parameters using Python literals, including nested
/// dictionaries/lists. Match that representation without executing Python.
fn python_literal(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(value) => value.to_string(),
        Value::String(value) => {
            let quote = if value.contains('\'') && !value.contains('"') {
                '"'
            } else {
                '\''
            };
            let mut result = String::from(quote);
            for ch in value.chars() {
                match ch {
                    '\\' => result.push_str("\\\\"),
                    '\n' => result.push_str("\\n"),
                    '\r' => result.push_str("\\r"),
                    '\t' => result.push_str("\\t"),
                    ch if ch == quote => {
                        result.push('\\');
                        result.push(ch);
                    }
                    ch if ch.is_control()
                        || matches!(
                            unicode_general_category::get_general_category(ch),
                            unicode_general_category::GeneralCategory::Format
                                | unicode_general_category::GeneralCategory::Unassigned
                                | unicode_general_category::GeneralCategory::LineSeparator
                                | unicode_general_category::GeneralCategory::ParagraphSeparator
                        )
                        || (ch != ' ' && ch.is_whitespace()) =>
                    {
                        let n = ch as u32;
                        result.push_str(&if n <= 255 {
                            format!("\\x{n:02x}")
                        } else if n <= 65535 {
                            format!("\\u{n:04x}")
                        } else {
                            format!("\\U{n:08x}")
                        });
                    }
                    ch => result.push(ch),
                }
            }
            result.push(quote);
            result
        }
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(python_literal)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(values) => format!(
            "{{{}}}",
            values
                .iter()
                .map(|(key, value)| format!(
                    "{}: {}",
                    python_literal(&Value::String(key.clone())),
                    python_literal(value)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn render_call(name: &str, arguments: &Value, output: &mut String) {
    output.push_str(&format!("<function name=\"{}\">", attribute(name)));
    let parsed;
    let arguments = if let Value::String(raw) = arguments {
        parsed = serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.clone()));
        &parsed
    } else {
        arguments
    };
    if let Value::Object(values) = arguments {
        for (key, value) in values {
            output.push_str(&format!("<param name=\"{}\">", attribute(key)));
            if let Value::String(text) = value {
                if text.contains(['<', '&', '\n']) || text.contains("]]>") {
                    output.push_str(&cdata(text));
                } else {
                    output.push_str(text);
                }
            } else {
                let literal = python_literal(value);
                if literal.contains(['<', '&']) || literal.contains("]]>") {
                    output.push_str(&cdata(&literal));
                } else {
                    output.push_str(&literal);
                }
            }
            output.push_str("</param>");
        }
    } else if !arguments.is_null() {
        // Preserve rejected arguments for the client's error-feedback turn.
        output.push_str(&cdata(
            arguments
                .as_str()
                .map_or_else(|| python_literal(arguments), str::to_owned)
                .as_str(),
        ));
    }
    output.push_str(TOOL_CLOSE);
}

pub fn render(messages: &[Message], tools: Option<&[Value]>, thinking: bool) -> Result<String> {
    ensure!(!messages.is_empty(), "messages must not be empty");
    let mut output = String::from("<s>");
    let first_system = matches!(messages[0].role.as_str(), "system" | "developer");
    if let Some(tools) = tools.filter(|tools| !tools.is_empty()) {
        let mut definitions = String::from(
            "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>",
        );
        for tool in tools {
            definitions.push('\n');
            definitions.push_str(&json_for_hf_template(tool));
        }
        definitions.push_str("\n</tools>\n\nTool usage guidelines:\n- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n- When calling a function, return an XML object within <function ... </function> using:\n<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>");
        let system = if first_system {
            let text = messages[0].content_text();
            if text.contains("<tool_def_sep>") {
                text.replace("<tool_def_sep>", &definitions)
            } else {
                format!("{text}\n\n{definitions}")
            }
        } else {
            definitions
        };
        output.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
    } else if first_system {
        output.push_str(&format!(
            "<|im_start|>system\n{}<|im_end|>\n",
            messages[0].content_text()
        ));
    }
    for (index, message) in messages.iter().enumerate() {
        let content = message.content_text();
        match message.role.as_str() {
            "system" | "developer" if index == 0 => {}
            "user" | "system" | "developer" => {
                let role = if message.role == "developer" {
                    "system"
                } else {
                    message.role.as_str()
                };
                output.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
            }
            "assistant" => {
                let mut content = content.as_str();
                let reasoning = if let Some(reasoning) = message.reasoning_content.as_deref() {
                    reasoning
                } else if content.contains("</think>") {
                    let reasoning = content
                        .split("</think>")
                        .next()
                        .unwrap()
                        .trim_end_matches('\n')
                        .rsplit("<think>")
                        .next()
                        .unwrap()
                        .trim_start_matches('\n');
                    content = content
                        .rsplit("</think>")
                        .next()
                        .unwrap()
                        .trim_start_matches('\n');
                    reasoning
                } else {
                    ""
                };
                output.push_str("<|im_start|>assistant\n");
                if !reasoning.is_empty() {
                    output.push_str(&format!(
                        "<think>\n{}\n</think>\n\n{}",
                        reasoning.trim_matches('\n'),
                        content.trim_start_matches('\n')
                    ));
                } else if !content.contains("<think>") && !content.contains("</think>") {
                    output.push_str(&format!(
                        "<think>\n\n</think>\n\n{}",
                        content.trim_start_matches('\n')
                    ));
                } else {
                    output.push_str(content);
                }
                for (call_index, call) in message.tool_calls.iter().flatten().enumerate() {
                    if call_index > 0 || !content.is_empty() {
                        output.push('\n');
                    }
                    render_call(&call.function.name, &call.function.arguments, &mut output);
                }
                output.push_str("<|im_end|>\n");
            }
            "tool" => {
                if index == 0 || messages[index - 1].role != "tool" {
                    output.push_str("<|im_start|>user");
                }
                output.push_str(&format!("\n<tool_response>\n{content}\n</tool_response>"));
                if index + 1 == messages.len() || messages[index + 1].role != "tool" {
                    output.push_str("<|im_end|>\n");
                }
            }
            role => anyhow::bail!("unsupported MiniCPM5 message role {role:?}"),
        }
    }
    output.push_str("<|im_start|>assistant\n");
    output.push_str(if thinking {
        "<think>\n"
    } else {
        "<think>\n\n</think>\n\n"
    });
    Ok(output)
}

/// Find the closing frame without interpreting tags inside CDATA as syntax.
pub fn close_position(text: &str) -> Option<usize> {
    let mut start = 0;
    loop {
        let rest = &text[start..];
        let end = rest.find(TOOL_CLOSE)?;
        if let Some(cdata) = rest.find("<![CDATA[").filter(|&i| i < end) {
            let content = start + cdata + 9;
            start = content + text[content..].find("]]>")? + 3;
        } else {
            return Some(start + end);
        }
    }
}

/// Decode JSON or the Python literal subset emitted by the native template.
/// Identifiers, calls, expressions and duplicate dictionary keys are rejected.
fn parse_literal(text: &str) -> Option<Value> {
    if let Ok(value) = crate::schema::parse_unique(text) {
        return Some(value);
    }
    let mut chars = text.chars().peekable();
    let mut json = String::with_capacity(text.len());
    while let Some(ch) = chars.next() {
        if ch == '\'' || ch == '"' {
            let quote = ch;
            let mut value = String::new();
            loop {
                let ch = chars.next()?;
                if ch == quote {
                    break;
                }
                if ch == '\\' {
                    value.push(match chars.next()? {
                        'n' => '\n',
                        'r' => '\r',
                        't' => '\t',
                        'b' => '\u{8}',
                        'f' => '\u{c}',
                        ch @ ('\\' | '\'' | '"') => ch,
                        kind @ ('x' | 'u' | 'U') => {
                            let digits = match kind {
                                'x' => 2,
                                'u' => 4,
                                _ => 8,
                            };
                            let mut code = 0u32;
                            for _ in 0..digits {
                                code = code
                                    .checked_mul(16)?
                                    .checked_add(chars.next()?.to_digit(16)?)?;
                            }
                            char::from_u32(code)?
                        }
                        _ => return None,
                    });
                } else if ch.is_control() {
                    return None;
                } else {
                    value.push(ch);
                }
            }
            json.push_str(&serde_json::to_string(&value).ok()?);
        } else if ch.is_ascii_alphabetic() {
            let mut word = String::from(ch);
            while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                word.push(chars.next()?);
            }
            json.push_str(match word.as_str() {
                "True" => "true",
                "False" => "false",
                "None" => "null",
                "true" => "true",
                "false" => "false",
                "null" => "null",
                "e" | "E" => "e",
                _ => return None,
            });
        } else {
            json.push(ch);
        }
    }
    crate::schema::parse_unique(&json).ok()
}

pub fn parse_call(raw: &str, schemas: &HashMap<String, Value>) -> Option<(String, String)> {
    let document = roxmltree::Document::parse_with_options(
        raw,
        roxmltree::ParsingOptions {
            allow_dtd: false,
            nodes_limit: 4096,
            ..Default::default()
        },
    )
    .ok()?;
    let root = document.root_element();
    if !root.has_tag_name("function")
        || root.tag_name().namespace().is_some()
        || root.attributes().len() != 1
        || root
            .attributes()
            .any(|attribute| attribute.namespace().is_some())
    {
        return None;
    }
    let name = root.attribute("name")?;
    if name.trim().is_empty() {
        return None;
    }
    let mut arguments = Map::new();
    for parameter in root.children() {
        if parameter.is_text() && parameter.text()?.trim().is_empty() {
            continue;
        }
        if !parameter.has_tag_name("param")
            || parameter.tag_name().namespace().is_some()
            || parameter.attributes().len() != 1
            || parameter
                .attributes()
                .any(|attribute| attribute.namespace().is_some())
        {
            return None;
        }
        let key = parameter.attribute("name")?;
        if key.is_empty() || arguments.contains_key(key) {
            return None;
        }
        let mut text = String::new();
        for child in parameter.children() {
            if !child.is_text() {
                return None;
            }
            text.push_str(child.text()?);
        }
        let schema = schemas
            .get(name)
            .and_then(|s| s.get("properties"))
            .and_then(|p| p.get(key))
            .unwrap_or(&Value::Null);
        let value = if string_parameter(schema) {
            Value::String(text)
        } else {
            parse_literal(text.trim()).unwrap_or(Value::String(text))
        };
        arguments.insert(key.into(), value);
    }
    Some((name.into(), serde_json::to_string(&arguments).ok()?))
}

/// Recover one observed native-format error after the entire frame closes.
/// Only the missing attribute separator is inserted; names and values remain
/// unchanged, and unknown functions do not qualify for syntax repair.
pub fn repair_call(raw: &str, schemas: &HashMap<String, Value>) -> Option<(String, String)> {
    let rest = raw.strip_prefix("<functionname=")?;
    let parsed = parse_call(&format!("<function name={rest}"), schemas)?;
    schemas.contains_key(&parsed.0).then_some(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        parser::Delta,
        protocol::{ChatOptions, Protocol},
    };
    use serde_json::json;

    fn forward(
        model: &crate::model::Model,
        cache: &mut [crate::model::KvCache],
        tokens: &[u32],
        start: usize,
    ) -> Vec<f32> {
        model
            .forward(
                cache,
                &[crate::model::ForwardGroup {
                    slot: 0,
                    tokens,
                    start_pos: start,
                }],
                &[true],
            )
            .unwrap()
            .remove(0)
            .unwrap()
    }

    fn probabilities(logits: &[f32]) -> Vec<f64> {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights = logits
            .iter()
            .map(|&v| ((v - max) as f64).exp())
            .collect::<Vec<_>>();
        let sum: f64 = weights.iter().sum();
        weights.into_iter().map(|v| v / sum).collect()
    }

    #[test]
    #[ignore = "requires LMRS_MINICPM5_REFERENCE with independent inference-vectors.json"]
    fn minicpm5_matches_reference_probabilities() {
        crate::bench::init_threads(6);
        let root = std::path::PathBuf::from(std::env::var("LMRS_MINICPM5_REFERENCE").unwrap());
        let data: Value =
            serde_json::from_slice(&std::fs::read(root.join("inference-vectors.json")).unwrap())
                .unwrap();
        let context = data["context"].as_u64().unwrap() as usize;
        let model = crate::model::Model::open_with_options(
            std::path::Path::new(data["model"].as_str().unwrap()),
            context,
            crate::options::ContextOptions {
                kv_cache_type: crate::options::KvType::F32,
                ..Default::default()
            },
        )
        .unwrap();
        for (index, case) in data["cases"].as_array().unwrap().iter().enumerate() {
            let tokens: Vec<u32> = serde_json::from_value(case["tokens"].clone()).unwrap();
            let generated: Vec<u32> =
                serde_json::from_value(case["response"]["tokens"].clone()).unwrap();
            let mut cache = vec![model.new_cache(context).unwrap()];
            let mut logits = Vec::new();
            for (i, part) in tokens.chunks(128).enumerate() {
                logits = forward(&model, &mut cache, part, i * 128);
            }
            let mut position = 0;
            for step in case["response"]["completion_probabilities"]
                .as_array()
                .unwrap()
            {
                let offset = step["generated_offset"].as_u64().unwrap() as usize;
                while position < offset {
                    logits = forward(
                        &model,
                        &mut cache,
                        &generated[position..position + 1],
                        tokens.len() + position,
                    );
                    position += 1;
                }
                let probabilities = probabilities(&logits);
                let top = step["top_logprobs"].as_array().unwrap();
                assert!(top.len() >= 10);
                let mut maximum = 0.0f64;
                let mut total = 0.0;
                for token in top {
                    let id = token["id"].as_u64().unwrap() as usize;
                    let difference =
                        (probabilities[id] - token["logprob"].as_f64().unwrap().exp()).abs();
                    maximum = maximum.max(difference);
                    total += difference;
                }
                eprintln!(
                    "MiniCPM5 reference case={index}, step={offset}, max_probability_error={maximum:.7}, top_l1={total:.7}"
                );
                assert!(maximum < 0.003 && total < 0.01);
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and LMRS_MINICPM5_MODEL; trained CPU/CUDA/mixed replay at 32k capacity"]
    fn minicpm5_trained_cuda_and_mixed_match_cpu() {
        use crate::{
            backend::Backend,
            model::Model,
            options::{ContextOptions, GpuLayers, GpuWeightType, KvType},
        };
        crate::bench::init_threads(6);
        let path = std::env::var("LMRS_MINICPM5_MODEL").unwrap();
        let options = ContextOptions {
            kv_cache_type: KvType::F16,
            gpu_weight_type: GpuWeightType::Native,
            ..Default::default()
        };
        let cpu =
            Model::open_with_options(std::path::Path::new(&path), 32768, options.clone()).unwrap();
        let messages: Vec<Message> = serde_json::from_value(
            json!([{"role":"user","content":"Explain how a rainbow forms in one short paragraph."}]),
        )
        .unwrap();
        let tokens = cpu.tok.encode(&render(&messages, None, false).unwrap());
        let mut cache = vec![cpu.new_cache(32768).unwrap()];
        let mut expected = vec![forward(&cpu, &mut cache, &tokens, 0)];
        let mut generated = Vec::new();
        for step in 0..3 {
            let next = expected
                .last()
                .unwrap()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            if cpu.tok.is_eos(next) {
                break;
            }
            generated.push(next);
            expected.push(forward(&cpu, &mut cache, &[next], tokens.len() + step));
        }
        drop(cache);
        let n_layers = cpu.cfg.n_layers;
        drop(cpu);
        for layers in [GpuLayers::default(), GpuLayers::Count(n_layers / 2)] {
            let mut gpu = Model::open_with_options(
                std::path::Path::new(&path),
                32768,
                ContextOptions {
                    gpu_layers: layers,
                    ram_offload: true,
                    ..options.clone()
                },
            )
            .unwrap();
            gpu.set_backend(Backend::Cuda, 0, 1).unwrap();
            let mut cache = vec![gpu.new_cache(32768).unwrap()];
            for chunk in [tokens.len(), 13] {
                let mut actual = Vec::new();
                for (i, part) in tokens.chunks(chunk).enumerate() {
                    actual = forward(&gpu, &mut cache, part, i * chunk);
                }
                for (step, reference) in expected.iter().enumerate() {
                    let a = probabilities(&actual);
                    let b = probabilities(reference);
                    let error = a
                        .iter()
                        .zip(&b)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max);
                    let l1: f64 = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum();
                    eprintln!(
                        "MiniCPM5 backend={}, chunk={chunk}, step={step}, max_probability_error={error:.7}, l1={l1:.7}",
                        gpu.backend_name()
                    );
                    assert!(error < 0.005 && l1 < 0.02);
                    if step < generated.len() {
                        actual = forward(
                            &gpu,
                            &mut cache,
                            &generated[step..step + 1],
                            tokens.len() + step,
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires LMRS_MINICPM5_REFERENCE with pinned GGUF and official tokenizer/template vectors"]
    fn official_minicpm5_tokenizer_and_template_vectors() {
        let root = std::path::PathBuf::from(std::env::var("LMRS_MINICPM5_REFERENCE").unwrap());
        let g = Gguf::open(&root.join("MiniCPM5-2B-Q4_K_M.gguf")).unwrap();
        let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        let vectors: Value =
            serde_json::from_slice(&std::fs::read(root.join("vectors.json")).unwrap()).unwrap();
        assert_eq!(tokenizer.protocol(), Protocol::MiniCpm5);
        for case in vectors["texts"].as_array().unwrap() {
            let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(
                tokenizer.encode(case["text"].as_str().unwrap()),
                expected,
                "text={:?}",
                case["text"]
            );
        }
        for case in vectors["chats"].as_array().unwrap() {
            let messages: Vec<Message> = serde_json::from_value(case["messages"].clone()).unwrap();
            let prompt = Protocol::MiniCpm5
                .render(
                    &messages,
                    case["tools"].as_array().map(Vec::as_slice),
                    ChatOptions {
                        thinking: case["thinking"].as_bool().unwrap(),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(prompt.text, case["prompt"].as_str().unwrap());
            let expected: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
            assert_eq!(tokenizer.encode(&prompt.text), expected);
        }
        for token in [
            "<function",
            "</function>",
            "<param",
            "</param>",
            "<think>",
            "</think>",
        ] {
            let ids = tokenizer.encode(token);
            assert_eq!(ids.len(), 1);
            assert_eq!(tokenizer.token_bytes(ids[0]), token.as_bytes());
        }
        assert!(tokenizer.is_eos(1) && tokenizer.is_eos(130073));
    }

    #[test]
    fn minicpm5_xml_preserves_cdata_types_feedback_and_stream_boundaries() {
        let tools = vec![
            json!({"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"code":{"type":"string"},"count":{"type":"integer"},"ok":{"type":"boolean"},"data":{"type":"object"}}}}}),
        ];
        let text = "thinking</think>\n<function name=\"edit\"><param name=\"code\"><![CDATA[x < y && literal </function>\n]]></param><param name=\"count\">7</param><param name=\"ok\">True</param><param name=\"data\">{'items': [None, 'Я', 3.5], 'ok': False}</param></function>";
        for chunk in [1, 2, 7, 8192] {
            let mut parser = Protocol::MiniCpm5.parser(true, &tools, false);
            let chars = text.chars().collect::<Vec<_>>();
            let mut deltas = Vec::new();
            for part in chars.chunks(chunk) {
                deltas.extend(parser.feed(&part.iter().collect::<String>()));
            }
            deltas.extend(parser.finish());
            let calls = deltas
                .iter()
                .filter_map(|d| {
                    if let Delta::ToolCall {
                        name, arguments, ..
                    } = d
                    {
                        Some((name, arguments))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].0, "edit");
            let args: Value = serde_json::from_str(calls[0].1).unwrap();
            assert_eq!(
                args,
                json!({"code":"x < y && literal </function>\n","count":7,"ok":true,"data":{"items":[null,"Я",3.5],"ok":false}})
            );
            assert_eq!(parser.tool_parse_stats().malformed, 0);
        }
        let mut parser = Protocol::MiniCpm5.parser(false, &tools, false);
        let deltas = parser
            .feed("<function name=\"unknown\"><param name=\"count\">wrong</param></function>");
        assert!(matches!(&deltas[0],Delta::ToolCall{name,..} if name=="unknown"));
        assert_eq!(parser.tool_parse_stats().unknown, 1);
        for raw in [
            "<function name=\"edit\"><param name=\"code\">unfinished",
            "<function name=\"edit\"><param name=\"code\">a</param><param name=\"code\">b</param></function>",
        ] {
            let mut parser = Protocol::MiniCpm5.parser(false, &tools, false);
            let mut deltas = parser.feed(raw);
            deltas.extend(parser.finish_with_eos(false));
            assert_eq!(parser.tool_calls(), 0);
            assert_eq!(
                deltas
                    .into_iter()
                    .map(|d| if let Delta::Content(s) = d {
                        s
                    } else {
                        panic!()
                    })
                    .collect::<String>(),
                raw
            );
        }
        let mut disabled = Protocol::MiniCpm5.parser(false, &[], false);
        disabled.feed("<function name=\"edit\"></function>");
        disabled.finish();
        assert_eq!(disabled.tool_calls(), 0);
    }

    #[test]
    fn minicpm5_python_literals_are_data_and_dense_loader_uses_llama_layout() {
        let values = json!({"yes":true,"no":false,"empty":null,"items":["it's","a\"b","<>&","Я\t\u{00a0}",3.5]});
        assert_eq!(parse_literal(&python_literal(&values)), Some(values));
        for invalid in [
            "__import__('os')",
            "[x for x in y]",
            "{'a': 1, 'a': 2}",
            "{'a': float('nan')}",
        ] {
            assert!(parse_literal(invalid).is_none());
        }
        assert!(parse_call("<!DOCTYPE function><function name=\"x\"/>", &HashMap::new()).is_none());
        let path = crate::test_fixture::minicpm5_model(false);
        let model = crate::model::Model::open(&path, 64).unwrap();
        assert_eq!(model.tok.protocol(), Protocol::MiniCpm5);
        assert!(model.rope.interleaved && model.layers[0].attn_q_norm.is_empty());
        assert_eq!(model.tok.encode("<s>").len(), 1);
    }

    #[test]
    fn minicpm5_history_roundtrips_xml_sensitive_nested_values_and_string_enums() {
        let args = json!({"text":"literal ]]> suffix", "numeric_string":"123", "flag_string":"true",
            "data":{"values":["<param> & </function>",true,null]}});
        let schemas = HashMap::from([(
            "edit".into(),
            json!({"properties":{
            "text":{"type":"string"},"numeric_string":{"const":"123"},"flag_string":{"enum":["true","false"]},"data":{"type":"object"}}}),
        )]);
        let mut raw = String::new();
        render_call("edit", &args, &mut raw);
        assert_eq!(
            close_position(raw.strip_prefix(TOOL_OPEN).unwrap()),
            Some(raw.len() - TOOL_OPEN.len() - TOOL_CLOSE.len())
        );
        let (name, arguments) = parse_call(&raw, &schemas).unwrap();
        assert_eq!(name, "edit");
        assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(), args);
    }

    #[test]
    fn minicpm5_recovers_only_a_completed_known_call_missing_one_separator() {
        let tools = vec![
            json!({"type":"function","function":{"name":"discover_tools","parameters":{"type":"object","properties":{"service":{"type":"string"}}}}}),
        ];
        let raw =
            "<functionname=\"discover_tools\"><param name=\"service\">pipeline</param></function>";
        let mut parser = Protocol::MiniCpm5.parser(false, &tools, false);
        let mut deltas = Vec::new();
        for ch in raw.chars() {
            deltas.extend(parser.feed(&ch.to_string()));
        }
        deltas.extend(parser.finish());
        let [
            Delta::ToolCall {
                name, arguments, ..
            },
        ] = deltas.as_slice()
        else {
            panic!("{deltas:?}");
        };
        assert_eq!(name, "discover_tools");
        assert_eq!(
            serde_json::from_str::<Value>(arguments).unwrap(),
            json!({"service":"pipeline"})
        );
        assert_eq!(parser.tool_parse_stats().repaired, 1);
        for input in [
            raw.replace("discover_tools", "unknown"),
            raw.strip_suffix(TOOL_CLOSE).unwrap().into(),
        ] {
            let mut parser = Protocol::MiniCpm5.parser(false, &tools, false);
            let mut deltas = parser.feed(&input);
            deltas.extend(parser.finish_with_eos(true));
            assert_eq!(parser.tool_calls(), 0);
            assert_eq!(parser.tool_parse_stats().repaired, 0);
            assert_eq!(
                deltas
                    .into_iter()
                    .map(|d| if let Delta::Content(s) = d {
                        s
                    } else {
                        panic!()
                    })
                    .collect::<String>(),
                input
            );
        }
    }
}
