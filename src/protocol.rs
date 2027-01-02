//! Model-specific chat contracts shared by serving, calibration and benchmarks.
use crate::{
    chat::{self, Message, MessageContent},
    mistral,
    parser::OutputParser,
};
use anyhow::{Result, bail, ensure};
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Protocol {
    Qwen3,
    Qwen35,
    Qwen36,
    MistralLegacy,
    MistralJson,
    Ministral,
    #[serde(rename = "minicpm5")]
    MiniCpm5,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ChatOptions<'a> {
    pub thinking: bool,
    pub preserve_thinking: bool,
    pub response_schema: Option<&'a Value>,
}

pub struct Prompt {
    pub text: String,
    pub turn_prefix_bytes: Option<usize>,
}

impl Protocol {
    pub fn from_architecture(architecture: &str, format: Option<mistral::Format>) -> Result<Self> {
        Ok(match (architecture, format) {
            ("qwen3", None) => Self::Qwen3,
            ("qwen35", None) => Self::Qwen35,
            ("qwen35moe", None) => Self::Qwen36,
            ("llama", Some(mistral::Format::Legacy)) => Self::MistralLegacy,
            ("llama", Some(mistral::Format::ToolsJson)) => Self::MistralJson,
            ("mistral3", Some(mistral::Format::Tekken)) => Self::Ministral,
            _ => bail!("no chat protocol for architecture {architecture:?}"),
        })
    }

    pub fn mistral_format(self) -> Option<mistral::Format> {
        match self {
            Self::MistralLegacy => Some(mistral::Format::Legacy),
            Self::MistralJson => Some(mistral::Format::ToolsJson),
            Self::Ministral => Some(mistral::Format::Tekken),
            _ => None,
        }
    }

    pub fn supports_tools(self) -> bool {
        self != Self::MistralLegacy
    }
    pub fn supports_thinking(self) -> bool {
        matches!(
            self,
            Self::Qwen3 | Self::Qwen35 | Self::Qwen36 | Self::MiniCpm5
        )
    }
    pub fn starts_in_reasoning(self, thinking: bool) -> bool {
        thinking && matches!(self, Self::Qwen35 | Self::Qwen36 | Self::MiniCpm5)
    }

    pub fn capabilities(self) -> Value {
        json!({"protocol":self,"tools":self.supports_tools(),"reasoning":self.supports_thinking(),
            "preserve_thinking":self == Self::Qwen36,"input":["text"],"output":["text"],
            "response_formats":["text","json_object","json_schema"],
            "constrained_tools":self.supports_tools(),
            "xml_tool_schema_subset":matches!(self, Self::Qwen35 | Self::Qwen36 | Self::MiniCpm5)})
    }

    pub fn render(
        self,
        messages: &[Message],
        tools: Option<&[Value]>,
        options: ChatOptions<'_>,
    ) -> Result<Prompt> {
        ensure!(!messages.is_empty(), "messages must not be empty");
        ensure!(
            messages.iter().all(|m| matches!(
                m.role.as_str(),
                "system" | "developer" | "user" | "assistant" | "tool"
            )),
            "unsupported message role"
        );
        validate_history(messages)?;
        let ordered = order_tool_results(messages);
        let messages = ordered.as_ref();
        ensure!(
            self.supports_tools() || tools.is_none_or(|t| t.is_empty()),
            "this model does not support tool calls"
        );
        let mut augmented;
        let messages = if let Some(schema) = options.response_schema {
            ensure!(
                tools.is_none_or(|t| t.is_empty()),
                "structured final content requires no active tools"
            );
            augmented = messages.to_vec();
            let instruction = format!(
                "Return the final answer as JSON matching this schema. Do not wrap the JSON in Markdown.\n{}",
                serde_json::to_string(schema)?
            );
            if let Some(first) = augmented
                .first_mut()
                .filter(|m| matches!(m.role.as_str(), "system" | "developer"))
            {
                first.content = Some(MessageContent::Text(format!(
                    "{}\n\n{instruction}",
                    first.content_text()
                )));
            } else {
                augmented.insert(
                    0,
                    serde_json::from_value(json!({"role":"system","content":instruction}))?,
                );
            }
            augmented.as_slice()
        } else {
            messages
        };
        if self == Self::MiniCpm5 {
            return Ok(Prompt {
                text: crate::minicpm5::render(messages, tools, options.thinking)?,
                turn_prefix_bytes: None,
            });
        }
        if let Some(format) = self.mistral_format() {
            return Ok(Prompt {
                text: mistral::render(format, messages, tools)?,
                turn_prefix_bytes: None,
            });
        }
        if matches!(self, Self::Qwen35 | Self::Qwen36) {
            let prompt = chat::render_qwen35(
                messages,
                tools,
                options.thinking,
                options.preserve_thinking && self == Self::Qwen36,
            )?;
            return Ok(Prompt {
                text: prompt.text,
                turn_prefix_bytes: Some(prompt.turn_prefix_bytes),
            });
        }
        Ok(Prompt {
            text: chat::render_prompt(messages, tools, options.thinking),
            turn_prefix_bytes: None,
        })
    }

    pub fn parser(
        self,
        initial_reasoning: bool,
        tools: &[Value],
        json_output: bool,
    ) -> OutputParser {
        if json_output {
            return OutputParser::for_request(initial_reasoning, &[]);
        }
        if self == Self::MiniCpm5 {
            return OutputParser::for_minicpm5(initial_reasoning, tools);
        }
        match self.mistral_format() {
            Some(format) => OutputParser::for_mistral(format, tools),
            None => OutputParser::for_request(initial_reasoning, tools),
        }
    }
}

fn validate_history(messages: &[Message]) -> Result<()> {
    let mut pending = std::collections::HashSet::new();
    for message in messages {
        ensure!(
            !matches!(&message.content, Some(MessageContent::Parts(parts)) if parts.iter().any(|p| p.kind != "text" && !p.kind.is_empty())),
            "only text message content is supported"
        );
        let calls = message.tool_calls.as_deref().unwrap_or_default();
        ensure!(
            message.role == "assistant" || calls.is_empty(),
            "tool_calls require an assistant message"
        );
        if message.role == "tool" {
            let id = message
                .tool_call_id
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("tool result requires tool_call_id"))?;
            ensure!(
                pending.remove(id),
                "tool result has no pending call with id {id:?}"
            );
        } else {
            ensure!(
                pending.is_empty(),
                "missing tool results before the next conversation message"
            );
            for call in calls {
                let id = call
                    .id
                    .as_deref()
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| anyhow::anyhow!("tool call requires an id"))?;
                ensure!(
                    call.kind == "function" && !call.function.name.trim().is_empty(),
                    "invalid historical function call"
                );
                ensure!(
                    pending.insert(id),
                    "duplicate tool call id in one pending group"
                );
            }
        }
    }
    ensure!(pending.is_empty(), "missing tool results at end of history");
    Ok(())
}

/// Native protocols without result IDs associate parallel results by position.
/// Canonicalize completed groups using the API IDs before rendering any family.
fn order_tool_results(messages: &[Message]) -> std::borrow::Cow<'_, [Message]> {
    let mut ordered = std::borrow::Cow::Borrowed(messages);
    for (index, message) in messages.iter().enumerate() {
        let calls = message.tool_calls.as_deref().unwrap_or_default();
        if calls.len() <= 1 {
            continue;
        }
        // validate_history has already checked membership and completeness.
        let group = &messages[index + 1..index + 1 + calls.len()];
        if calls
            .iter()
            .zip(group)
            .all(|(call, result)| call.id == result.tool_call_id)
        {
            continue;
        }
        let positions = calls
            .iter()
            .enumerate()
            .map(|(position, call)| (call.id.as_deref().unwrap(), position))
            .collect::<std::collections::HashMap<_, _>>();
        ordered.to_mut()[index + 1..index + 1 + calls.len()]
            .sort_by_key(|result| positions[result.tool_call_id.as_deref().unwrap()]);
    }
    ordered
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_results_keep_call_associations_regardless_of_arrival_order() {
        let ordered: Vec<Message> = serde_json::from_value(json!([
            {"role":"user","content":"Get weather in two cities."},
            {"role":"assistant","tool_calls":[
                {"id":"call-a","function":{"name":"weather","arguments":"{\"city\":\"Vilnius\"}"}},
                {"id":"call-b","function":{"name":"weather","arguments":"{\"city\":\"Riga\"}"}}
            ]},
            {"role":"tool","tool_call_id":"call-a","content":"Sunny"},
            {"role":"tool","tool_call_id":"call-b","content":"Rain"}
        ]))
        .unwrap();
        let mut reversed = ordered.clone();
        reversed.swap(2, 3);
        for protocol in [
            Protocol::Qwen3,
            Protocol::Qwen35,
            Protocol::Qwen36,
            Protocol::MistralJson,
            Protocol::Ministral,
            Protocol::MiniCpm5,
        ] {
            let reference = protocol
                .render(&ordered, None, ChatOptions::default())
                .unwrap();
            let actual = protocol
                .render(&reversed, None, ChatOptions::default())
                .unwrap();
            assert_eq!(reference.text, actual.text, "{protocol:?}");
            assert_eq!(reference.turn_prefix_bytes, actual.turn_prefix_bytes);
            assert!(actual.text.find("Sunny").unwrap() < actual.text.find("Rain").unwrap());
        }
        reversed[2].tool_call_id = Some("not-pending".into());
        assert!(
            Protocol::Qwen3
                .render(&reversed, None, ChatOptions::default())
                .is_err()
        );
    }

    #[test]
    fn shared_adapter_preserves_existing_native_templates_and_capabilities() {
        let messages = serde_json::from_value::<Vec<Message>>(json!([
            {"role":"system","content":"Be concise."}, {"role":"user","content":"Hi"}
        ]))
        .unwrap();
        for protocol in [
            Protocol::Qwen3,
            Protocol::Qwen35,
            Protocol::Qwen36,
            Protocol::MistralLegacy,
            Protocol::MistralJson,
            Protocol::Ministral,
        ] {
            for thinking in [false, true] {
                let options = ChatOptions {
                    thinking,
                    preserve_thinking: true,
                    response_schema: None,
                };
                let actual = protocol.render(&messages, None, options).unwrap();
                let expected = if let Some(format) = protocol.mistral_format() {
                    mistral::render(format, &messages, None).unwrap()
                } else if protocol == Protocol::Qwen3 {
                    chat::render_prompt(&messages, None, thinking)
                } else {
                    chat::render_qwen35(&messages, None, thinking, protocol == Protocol::Qwen36)
                        .unwrap()
                        .text
                };
                assert_eq!(actual.text, expected);
                assert_eq!(
                    actual.turn_prefix_bytes.is_some(),
                    matches!(protocol, Protocol::Qwen35 | Protocol::Qwen36)
                );
            }
        }
        assert!(!Protocol::MistralLegacy.supports_tools());
        assert!(!Protocol::Ministral.supports_thinking());
        assert!(Protocol::from_architecture("unknown", None).is_err());
    }
}
