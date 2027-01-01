use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// OpenAI-compatible chat message.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: Option<MessageContent>,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ContentPart {
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub text: Option<String>,
}

impl Message {
    /// Flatten message content to plain text. Non-text parts are ignored.
    pub fn content_text(&self) -> String {
        match &self.content {
            None => String::new(),
            Some(MessageContent::Text(s)) => s.clone(),
            Some(MessageContent::Parts(parts)) => parts
                .iter()
                .filter(|p| p.kind == "text" || p.kind.is_empty())
                .filter_map(|p| p.text.as_deref())
                .collect::<Vec<_>>()
                .join(""),
        }
    }
    fn normalized_role(&self) -> &str {
        match self.role.as_str() {
            "developer" => "system",
            other => other,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCall {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(rename = "type", default = "default_function_type")]
    pub kind: String,
    pub function: FunctionCall,
}

fn default_function_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FunctionCall {
    pub name: String,
    /// Usually a JSON string per OpenAI spec, but accept objects too.
    #[serde(default)]
    pub arguments: Value,
}

/// Serialize JSON the way Python/Jinja's `tojson` filter does in the official
/// Qwen3 template: sorted object keys, spaces after `:` and `,`, ASCII-only
/// output, and HTML-safe escapes for `<`, `>`, `&`, and `'`.
fn json_for_template(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => {
            let mut out = String::with_capacity(s.len() + 2);
            out.push('"');
            for ch in s.chars() {
                match ch {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\u{08}' => out.push_str("\\b"),
                    '\u{0c}' => out.push_str("\\f"),
                    '<' => out.push_str("\\u003c"),
                    '>' => out.push_str("\\u003e"),
                    '&' => out.push_str("\\u0026"),
                    '\'' => out.push_str("\\u0027"),
                    c if (c as u32) < 0x20 => {
                        out.push_str(&format!("\\u{:04x}", c as u32));
                    }
                    c if (c as u32) < 0x7f => out.push(c),
                    c => {
                        let mut buf = [0u16; 2];
                        for unit in c.encode_utf16(&mut buf) {
                            out.push_str(&format!("\\u{:04x}", unit));
                        }
                    }
                }
            }
            out.push('"');
            out
        }
        Value::Array(items) => {
            let mut out = String::from("[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&json_for_template(item));
            }
            out.push(']');
            out
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = String::from("{");
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&json_for_template(&Value::String((*key).clone())));
                out.push_str(": ");
                out.push_str(&json_for_template(&map[*key]));
            }
            out.push('}');
            out
        }
    }
}

/// Transformers overrides Jinja's tojson: Unicode and HTML remain literal,
/// object insertion order is preserved, and separators include spaces.
pub(crate) fn json_for_hf_template(value: &Value) -> String {
    match value {
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(json_for_hf_template)
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Object(values) => format!(
            "{{{}}}",
            values
                .iter()
                .map(|(k, v)| format!(
                    "{}: {}",
                    serde_json::to_string(k).unwrap(),
                    json_for_hf_template(v)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        value => serde_json::to_string(value).unwrap(),
    }
}

/// Hardcoded Qwen3 chat template (mirrors the official `chat_template` Jinja).
pub fn render_prompt(
    messages: &[Message],
    tools: Option<&[Value]>,
    enable_thinking: bool,
) -> String {
    let mut s = String::new();
    let has_tools = tools.map(|t| !t.is_empty()).unwrap_or(false);
    let first_is_system = messages
        .first()
        .map(|m| m.normalized_role() == "system")
        .unwrap_or(false);

    if has_tools {
        s.push_str("<|im_start|>system\n");
        if first_is_system {
            s.push_str(&messages[0].content_text());
            s.push_str("\n\n");
        }
        s.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
        for tool in tools.unwrap() {
            s.push('\n');
            s.push_str(&json_for_template(tool));
        }
        s.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n");
    } else if first_is_system {
        s.push_str("<|im_start|>system\n");
        s.push_str(&messages[0].content_text());
        s.push_str("<|im_end|>\n");
    }

    // Find the index of the last real user query.
    let mut last_query_index: Option<usize> = messages.len().checked_sub(1);
    for (i, m) in messages.iter().enumerate().rev() {
        let content = m.content_text();
        let is_wrapped_tool_response =
            content.starts_with("<tool_response>") && content.ends_with("</tool_response>");
        if m.normalized_role() == "user" && !is_wrapped_tool_response {
            last_query_index = Some(i);
            break;
        }
    }
    let last_query_index = last_query_index.unwrap_or(0);

    for (i, msg) in messages.iter().enumerate() {
        let role = msg.normalized_role();
        let content = msg.content_text();
        if role == "user" || (role == "system" && i != 0) {
            s.push_str("<|im_start|>");
            s.push_str(role);
            s.push('\n');
            s.push_str(&content);
            s.push_str("<|im_end|>\n");
        } else if role == "assistant" {
            let mut content_out = content.clone();
            let reasoning = if let Some(rc) = &msg.reasoning_content {
                rc.clone()
            } else if content.contains("</think>") {
                let parts: Vec<&str> = content.split("</think>").collect();
                let before = parts[0].trim_end_matches('\n');
                let reasoning_part = before
                    .split("<think>")
                    .last()
                    .unwrap_or("")
                    .trim_start_matches('\n')
                    .to_string();
                content_out = parts
                    .last()
                    .unwrap_or(&"")
                    .trim_start_matches('\n')
                    .to_string();
                reasoning_part
            } else {
                String::new()
            };
            let is_last = i + 1 == messages.len();
            if i > last_query_index {
                if is_last || !reasoning.is_empty() {
                    s.push_str("<|im_start|>assistant\n thinking\n");
                    s.push_str(reasoning.trim_matches('\n'));
                    s.push_str("\n</think>\n\n");
                    s.push_str(content_out.trim_start_matches('\n'));
                } else {
                    s.push_str("<|im_start|>assistant\n");
                    s.push_str(&content_out);
                }
            } else {
                s.push_str("<|im_start|>assistant\n");
                s.push_str(&content_out);
            }
            if let Some(tool_calls) = &msg.tool_calls {
                for (ti, tc) in tool_calls.iter().enumerate() {
                    if (ti == 0 && !content_out.is_empty()) || ti > 0 {
                        s.push('\n');
                    }
                    s.push_str("<tool_call>\n{\"name\": \"");
                    s.push_str(&tc.function.name);
                    s.push_str("\", \"arguments\": ");
                    let args = match &tc.function.arguments {
                        Value::String(s) => {
                            if s.trim().is_empty() {
                                "{}".to_string()
                            } else {
                                s.clone()
                            }
                        }
                        Value::Null => "{}".to_string(),
                        other => json_for_template(other),
                    };
                    s.push_str(&args);
                    s.push_str("}\n</tool_call>");
                }
            }
            s.push_str("<|im_end|>\n");
        } else if role == "tool" {
            let prev_is_tool = i > 0 && messages[i - 1].normalized_role() == "tool";
            let next_is_tool =
                i + 1 < messages.len() && messages[i + 1].normalized_role() == "tool";
            if !prev_is_tool {
                s.push_str("<|im_start|>user");
            }
            s.push_str("\n<tool_response>\n");
            s.push_str(&content);
            s.push_str("\n</tool_response>");
            if !next_is_tool {
                s.push_str("<|im_end|>\n");
            }
        }
    }

    s.push_str("<|im_start|>assistant\n");
    if !enable_thinking {
        s.push_str("<think>\n\n</think>\n\n");
    }
    s
}

pub struct RenderedPrompt {
    pub text: String,
    /// Byte boundary before the first assistant reasoning block in this turn.
    /// It survives removal of reasoning when a subsequent user turn is rendered.
    pub turn_prefix_bytes: usize,
}

/// Text-only rendering of the Qwen3.5/3.6 templates. Qwen3.5 uses
/// preserve_thinking=false. Leading developer
/// messages are combined with the initial system message for OpenAI clients.
pub fn render_qwen35(
    messages: &[Message],
    tools: Option<&[Value]>,
    thinking: bool,
    preserve_thinking: bool,
) -> Result<RenderedPrompt> {
    ensure!(!messages.is_empty(), "no messages provided");
    let mut normalized = Vec::new();
    let mut system = Vec::new();
    for message in messages {
        if message.normalized_role() == "system" {
            ensure!(
                normalized.is_empty(),
                "system/developer messages must precede the conversation"
            );
            system.push(message.content_text());
        } else {
            normalized.push(message);
        }
    }
    let has_system = !system.is_empty();
    let system = system.join("\n\n");
    let system = system.trim();
    let last_query = normalized
        .iter()
        .rposition(|m| {
            m.role == "user" && {
                let s = m.content_text();
                let s = s.trim();
                !(s.starts_with("<tool_response>") && s.ends_with("</tool_response>"))
            }
        })
        .context("no user query found in messages")?;
    let mut out = String::new();
    if let Some(tools) = tools.filter(|v| !v.is_empty()) {
        out.push_str(
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>",
        );
        for tool in tools {
            out.push('\n');
            out.push_str(&json_for_hf_template(tool));
        }
        out.push_str("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>");
        if !system.is_empty() {
            out.push_str("\n\n");
            out.push_str(system);
        }
        out.push_str("<|im_end|>\n");
    } else if has_system {
        out.push_str("<|im_start|>system\n");
        out.push_str(system);
        out.push_str("<|im_end|>\n");
    }
    let mut turn_prefix_bytes = None;
    for (i, message) in normalized.iter().enumerate() {
        let text = message.content_text();
        let mut content = text.trim();
        match message.role.as_str() {
            "user" => {
                out.push_str("<|im_start|>user\n");
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            "assistant" => {
                let reasoning = if let Some(reasoning) = &message.reasoning_content {
                    reasoning.as_str()
                } else if let Some((before, _)) = content.split_once("</think>") {
                    let after = content.rsplit_once("</think>").unwrap().1;
                    content = after.trim_start_matches('\n');
                    before
                        .trim_end_matches('\n')
                        .rsplit("<think>")
                        .next()
                        .unwrap_or("")
                        .trim_start_matches('\n')
                } else {
                    ""
                };
                out.push_str("<|im_start|>assistant\n");
                if i > last_query && turn_prefix_bytes.is_none() {
                    turn_prefix_bytes = Some(out.len());
                }
                if preserve_thinking || i > last_query {
                    out.push_str("<think>\n");
                    out.push_str(reasoning.trim());
                    out.push_str("\n</think>\n\n");
                }
                out.push_str(content);
                if let Some(calls) = &message.tool_calls {
                    for (ci, call) in calls.iter().enumerate() {
                        if ci > 0 {
                            out.push('\n');
                        } else if !content.trim().is_empty() {
                            out.push_str("\n\n");
                        }
                        out.push_str("<tool_call>\n<function=");
                        out.push_str(&call.function.name);
                        out.push_str(">\n");
                        let parsed = match &call.function.arguments {
                            Value::String(s) => serde_json::from_str(s)
                                .context("tool-call arguments must contain a JSON object")?,
                            Value::Null => json!({}),
                            v => v.clone(),
                        };
                        let arguments = parsed
                            .as_object()
                            .context("tool-call arguments must be an object")?;
                        for (name, value) in arguments {
                            out.push_str("<parameter=");
                            out.push_str(name);
                            out.push_str(">\n");
                            if let Value::String(text) = value {
                                out.push_str(text);
                            } else {
                                out.push_str(&json_for_hf_template(value));
                            }
                            out.push_str("\n</parameter>\n");
                        }
                        out.push_str("</function>\n</tool_call>");
                    }
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => {
                if i == 0 || normalized[i - 1].role != "tool" {
                    out.push_str("<|im_start|>user");
                }
                out.push_str("\n<tool_response>\n");
                out.push_str(content);
                out.push_str("\n</tool_response>");
                if i + 1 == normalized.len() || normalized[i + 1].role != "tool" {
                    out.push_str("<|im_end|>\n");
                }
            }
            role => anyhow::bail!("unsupported message role {role:?}"),
        }
    }
    out.push_str("<|im_start|>assistant\n");
    let turn_prefix_bytes = turn_prefix_bytes.unwrap_or(out.len());
    out.push_str(if thinking {
        "<think>\n"
    } else {
        "<think>\n\n</think>\n\n"
    });
    Ok(RenderedPrompt {
        text: out,
        turn_prefix_bytes,
    })
}

/// OpenAI-style error body.
pub fn error_body(message: &str, kind: &str, code: Option<&str>) -> Value {
    json!({
        "error": {
            "message": message,
            "type": kind,
            "param": null,
            "code": code,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> Message {
        Message {
            role: role.to_string(),
            content: Some(MessageContent::Text(content.to_string())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }
    }

    #[test]
    fn qwen35_template_thinking_preservation_and_xml_calls() {
        let plain = vec![msg("system", "  Base  "), msg("user", " hello ")];
        assert_eq!(
            render_qwen35(&plain, None, false, false).unwrap().text,
            "<|im_start|>system\nBase<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let mut assistant = msg("assistant", "");
        assistant.reasoning_content = Some(" old reasoning ".into());
        assistant.tool_calls = Some(vec![ToolCall {
            id: Some("1".into()),
            kind: "function".into(),
            function: FunctionCall {
                name: "edit".into(),
                arguments: json!({"code":"  x\n  y"}),
            },
        }]);
        let messages = vec![
            msg("user", "edit"),
            assistant,
            msg("tool", "done"),
            msg("user", "Next"),
        ];
        let tools = [
            json!({"type":"function","function":{"name":"edit","parameters":{"type":"object","properties":{"code":{"type":"string"}}}}}),
        ];
        let prompt = render_qwen35(&messages, Some(&tools), true, false)
            .unwrap()
            .text;
        assert!(!prompt.contains("old reasoning"));
        assert!(prompt.contains("<parameter=code>\n  x\n  y\n</parameter>"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n"));
        let preserved = render_qwen35(&messages, Some(&tools), true, true)
            .unwrap()
            .text;
        assert!(preserved.contains("<think>\nold reasoning\n</think>"));
        assert!(
            render_qwen35(
                &[msg("user", "hi"), msg("system", "late")],
                None,
                false,
                false
            )
            .is_err()
        );
    }

    #[test]
    fn json_for_template_matches_jinja_escaping() {
        let v = json!({"b": 1, "a": "x<y>&'"});
        assert_eq!(
            json_for_template(&v),
            "{\"a\": \"x\\u003cy\\u003e\\u0026\\u0027\", \"b\": 1}"
        );
    }

    #[test]
    fn renders_system_developer_and_no_thinking_suffix() {
        let messages = vec![msg("developer", "Be brief."), msg("user", "Hi")];
        let prompt = render_prompt(&messages, None, false);
        assert!(prompt.starts_with("<|im_start|>system\nBe brief.<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
    }

    #[test]
    fn renders_tools_section() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object"}
            }
        })];
        let messages = vec![msg("user", "Weather?")];
        let prompt = render_prompt(&messages, Some(&tools), true);
        assert!(prompt.contains("# Tools"));
        assert!(prompt.contains("\"name\": \"get_weather\""));
        assert!(prompt.ends_with("<|im_start|>assistant\n"));
    }
}
