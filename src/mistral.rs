//! Text chat and tool protocols for Mistral 7B and Ministral 3 Instruct.
use crate::{
    chat::{Message, MessageContent},
    gguf::Gguf,
    parser::{Delta, ToolParseStats},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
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

/// Rejected calls must remain replayable together with the client's error.
/// The optional raw text preserves malformed native Tekken arguments verbatim.
fn history_arguments(value: &Value) -> (Value, Option<&str>) {
    match value {
        Value::String(raw) => match serde_json::from_str(raw) {
            Ok(value) => (value, None),
            Err(_) => (Value::String(raw.clone()), Some(raw)),
        },
        Value::Null => (json!({}), None),
        value => (value.clone(), None),
    }
}

/// OpenAI histories can contain consecutive user items, including wrapped
/// tool-catalog updates. Preserve their order within one native user turn.
fn coalesce_user_messages(messages: &[Message]) -> Result<Vec<Cow<'_, Message>>> {
    let mut normalized: Vec<Cow<'_, Message>> = Vec::with_capacity(messages.len());
    for message in messages {
        if message.role == "user" {
            ensure!(
                message.tool_calls.as_ref().is_none_or(Vec::is_empty),
                "Mistral user messages cannot contain tool_calls"
            );
            if let Some(previous) = normalized.last_mut().filter(|m| m.role == "user") {
                let content = format!("{}\n\n{}", previous.content_text(), message.content_text());
                previous.to_mut().content = Some(MessageContent::Text(content));
                continue;
            }
        }
        normalized.push(Cow::Borrowed(message));
    }
    Ok(normalized)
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
    let messages = coalesce_user_messages(&messages[leading..])?;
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
    #[derive(Clone, Copy)]
    enum TurnState {
        User,
        Assistant,
        ToolResults,
        AfterTools,
    }
    let mut turn = TurnState::User;
    // Correlate results within their pending group. Older servers could reuse
    // public IDs after a restart; native prompt IDs remain unique across groups.
    let mut pending = HashMap::<String, String>::new();
    let mut call_sequence = 0usize;
    for (index, message) in messages.iter().enumerate() {
        let content = message.content_text();
        let calls = message
            .tool_calls
            .as_deref()
            .filter(|calls| !calls.is_empty());
        match message.role.as_str() {
            "user" => {
                ensure!(
                    matches!(turn, TurnState::User | TurnState::AfterTools)
                        && calls.is_none()
                        && pending.is_empty(),
                    "Mistral conversation roles must alternate user/assistant, with matched tool calls/results"
                );
                turn = TurnState::Assistant;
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
                    matches!(turn, TurnState::Assistant | TurnState::AfterTools)
                        && pending.is_empty(),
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
                        ensure!(
                            !pending.contains_key(id),
                            "duplicate tool call id {id:?} in the same tool group"
                        );
                        let short_id = format!("{call_sequence:09}");
                        call_sequence += 1;
                        pending.insert(id.to_string(), short_id.clone());
                        let (args, raw) = history_arguments(&call.function.arguments);
                        if format == Format::Tekken {
                            prompt.push_str(&format!(
                                "[TOOL_CALLS]{}[ARGS]{}",
                                call.function.name,
                                raw.map(str::to_string).unwrap_or_else(|| serialize(&args))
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
                    turn = TurnState::ToolResults;
                } else {
                    turn = TurnState::User;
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
                    matches!(turn, TurnState::ToolResults),
                    "tool result has no pending call with id {id:?}"
                );
                let short_id = pending
                    .remove(id)
                    .with_context(|| format!("tool result has no pending call with id {id:?}"))?;
                prompt.push_str("[TOOL_RESULTS]");
                if format == Format::Tekken {
                    prompt.push_str(&content);
                } else {
                    let content =
                        serde_json::from_str::<Value>(&content).unwrap_or(Value::String(content));
                    prompt.push_str(&serialize(&json!({"content":content,"call_id":short_id})));
                }
                prompt.push_str("[/TOOL_RESULTS]");
                if pending.is_empty() {
                    // A complete tool group can be followed by an assistant
                    // continuation or a user instruction/steering update.
                    turn = TurnState::AfterTools;
                }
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
    used_ids: HashSet<String>,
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
            used_ids: HashSet::new(),
            pending: String::new(),
            in_tool: false,
            calls: 0,
            stats: ToolParseStats::default(),
        }
    }
    pub fn calls(&self) -> usize {
        self.calls
    }
    pub fn reserve_ids(&mut self, ids: &[String]) {
        self.used_ids.extend(ids.iter().cloned());
    }

    fn next_id(&mut self, mut generate: impl FnMut() -> String) -> String {
        loop {
            let id = generate();
            if self.used_ids.insert(id.clone()) {
                return id;
            }
        }
    }
    pub fn stats(&self) -> ToolParseStats {
        self.stats
    }

    fn emit_call(&mut self, name: &str, arguments: String, out: &mut Vec<Delta>) {
        if !self.names.contains(name) {
            self.stats.unknown += 1;
        }
        let id = self.next_id(crate::parser::next_mistral_tool_call_id);
        out.push(Delta::ToolCall {
            index: self.calls,
            id,
            name: name.into(),
            arguments,
        });
        self.calls += 1;
    }

    pub fn feed(&mut self, text: &str) -> Vec<Delta> {
        self.pending.push_str(text);
        self.process(false, false)
    }

    pub fn finish(&mut self, reached_eos: bool) -> Vec<Delta> {
        self.process(true, reached_eos)
    }

    fn process(&mut self, finish: bool, reached_eos: bool) -> Vec<Delta> {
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
            if let Some((name, start)) = &parsed {
                let mut stream = serde_json::Deserializer::from_str(&self.pending[*start..])
                    .into_iter::<Value>();
                if let Some(Ok(value)) = stream.next() {
                    // Defer native scalar/array arguments to finalization so a
                    // prefix such as `1` of `123` cannot trigger an early call.
                    if name.is_none() || value.is_object() {
                        complete = Some((name.clone(), value, start + stream.byte_offset()));
                    }
                }
            }
            if let Some((name, value, end)) = complete {
                let values = match name {
                    Some(name) => vec![json!({"name":name,"arguments":value})],
                    None => value.as_array().cloned().unwrap_or_default(),
                };
                let valid = !self.names.is_empty()
                    && !values.is_empty()
                    && values.iter().all(|call| {
                        call.get("name")
                            .and_then(Value::as_str)
                            .is_some_and(|n| !n.trim().is_empty())
                            && call.get("arguments").is_some()
                    });
                if valid {
                    for call in values {
                        let name = call["name"].as_str().unwrap();
                        self.emit_call(name, call["arguments"].to_string(), &mut out);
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
                let native_header = parsed
                    .and_then(|(name, start)| name.map(|name| (name, start)))
                    .filter(|(name, _)| !name.trim().is_empty());
                if let Some((name, start)) =
                    native_header.filter(|_| reached_eos && !self.names.is_empty())
                {
                    let raw_arguments = self.pending[start..].to_string();
                    if serde_json::from_str::<Value>(&raw_arguments).is_err() {
                        self.stats.malformed += 1;
                    }
                    // Arguments are opaque here. The client validates them and
                    // can return a model-visible error without running the tool.
                    self.emit_call(&name, raw_arguments, &mut out);
                    self.pending.clear();
                } else {
                    self.stats.malformed += 1;
                    out.push(Delta::Content(format!(
                        "{TOOL}{}",
                        std::mem::take(&mut self.pending)
                    )));
                }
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
            json!([{"role":"user","content":"Hi","tool_calls":[{"id":"bad","function":{"name":"weather","arguments":{}}}]}]),
            json!([{"role":"user","content":"Hi"},{"role":"tool","tool_call_id":"unknown","content":"Bad"}]),
            json!([{"role":"user","content":"Hi"},{"role":"system","content":"Late"}]),
        ] {
            for format in [Format::Legacy, Format::ToolsJson, Format::Tekken] {
                assert!(render(format, &messages(value.clone()), None).is_err());
            }
        }
    }

    #[test]
    fn tool_catalog_update_and_user_request_share_one_native_turn() {
        let update = "<system-update>The Code Mode tool catalog has changed. New tools: atlassian-jira.</system-update>";
        let question = "List my open Jira issues.";
        let history = messages(json!([
            {"role":"system","content":"Initial policy."},
            {"role":"user","content":"Hello"},
            {"role":"assistant","content":"Hi"},
            {"role":"user","content":[{"type":"text","text":update}]},
            {"role":"user","content":question}
        ]));
        for format in [Format::Legacy, Format::ToolsJson, Format::Tekken] {
            let prompt = render(format, &history, None).unwrap();
            assert!(prompt.contains(&format!("{update}\n\n{question}")));
            assert_eq!(prompt.matches("[INST]").count(), 2);
            assert_eq!(prompt.matches("[/INST]").count(), 2);
            assert_eq!(prompt.matches("</s>").count(), 1);
            if format == Format::Tekken {
                assert!(prompt.starts_with("[SYSTEM_PROMPT]Initial policy.[/SYSTEM_PROMPT]"));
                assert_eq!(prompt.matches("[SYSTEM_PROMPT]").count(), 1);
            }
        }
        assert_eq!(history.len(), 5);
        assert_eq!(history[3].content_text(), update);
        assert_eq!(history[4].content_text(), question);
    }

    #[test]
    fn consecutive_user_text_and_parts_preserve_order_and_whitespace() {
        let history = messages(json!([
            {"role":"user","content":"First "},
            {"role":"user","content":[{"type":"text","text":"second"},{"type":"text","text":" part"}]},
            {"role":"user","content":" third"}
        ]));
        for format in [Format::ToolsJson, Format::Tekken] {
            assert_eq!(
                render(format, &history, None).unwrap(),
                "[INST]First \n\nsecond part\n\n third[/INST]"
            );
        }
        assert_eq!(
            render(Format::Legacy, &history, None).unwrap(),
            "[INST] First \n\nsecond part\n\n third [/INST]"
        );
    }

    #[test]
    fn user_coalescing_retains_completed_and_pending_tool_associations() {
        let history = messages(json!([
            {"role":"user","content":"Weather?"},
            {"role":"assistant","tool_calls":[{"id":"external-long-id","function":{"name":"weather","arguments":{"city":"Vilnius"}}}]},
            {"role":"tool","tool_call_id":"external-long-id","content":"Sunny"},
            {"role":"assistant","content":"Sunny."},
            {"role":"user","content":"<system-update>New tools.</system-update>"},
            {"role":"user","content":"Next task."}
        ]));
        for format in [Format::ToolsJson, Format::Tekken] {
            let prompt = render(format, &history, Some(&tools())).unwrap();
            assert!(prompt.contains("[TOOL_RESULTS]"));
            assert!(prompt.contains("<system-update>New tools.</system-update>\n\nNext task."));
            let pending: Vec<_> = history[..2].iter().chain(&history[4..]).cloned().collect();
            assert!(render(format, &pending, Some(&tools())).is_err());
            let mut wrong_id = history.clone();
            wrong_id[2].tool_call_id = Some("unknown-call".into());
            assert!(render(format, &wrong_id, Some(&tools())).is_err());
            let mut wrong_role = history.clone();
            wrong_role[5].tool_calls = history[1].tool_calls.clone();
            assert!(render(format, &wrong_role, Some(&tools())).is_err());
        }
    }

    #[test]
    fn instruction_update_after_completed_tool_can_continue_the_agent_turn() {
        let update =
            "<system-update>The Context7 server instructions have changed.</system-update>";
        let history = messages(json!([
            {"role":"user","content":"Create a Snake game."},
            {"role":"assistant","tool_calls":[{"id":"todo-1","function":{"name":"todowrite","arguments":{"todos":[{"content":"Create the project","status":"pending"}]}}}]},
            {"role":"tool","tool_call_id":"todo-1","content":"Todos updated: 0/1 completed"},
            {"role":"user","content":update}
        ]));
        for format in [Format::ToolsJson, Format::Tekken] {
            let prompt = render(format, &history, None).unwrap();
            assert!(prompt.contains(&format!("[/TOOL_RESULTS][INST]{update}[/INST]")));
            assert_eq!(prompt.matches("</s>").count(), 1);
            assert_eq!(prompt.matches("[INST]").count(), 2);
        }
    }

    #[test]
    fn completed_tools_allow_chained_calls_or_user_steering() {
        let first = messages(json!([
            {"role":"user","content":"Compare the weather."},
            {"role":"assistant","tool_calls":[{"id":"call-1","function":{"name":"weather","arguments":{"city":"Vilnius"}}}]},
            {"role":"tool","tool_call_id":"call-1","content":"Sunny"}
        ]));
        let next = messages(json!([
            {"role":"assistant","tool_calls":[{"id":"call-2","function":{"name":"weather","arguments":{"city":"Kaunas"}}}]},
            {"role":"tool","tool_call_id":"call-2","content":"Cloudy"}
        ]));
        for format in [Format::ToolsJson, Format::Tekken] {
            let mut continuation = first.clone();
            continuation.extend(next.clone());
            assert!(render(format, &continuation, Some(&tools())).is_ok());
            let mut steered = first.clone();
            steered.extend(messages(json!([
                {"role":"user","content":"<system-update>Updated instructions.</system-update>"},
                {"role":"user","content":"Also check Kaunas."}
            ])));
            steered.extend(next.clone());
            let prompt = render(format, &steered, Some(&tools())).unwrap();
            assert_eq!(prompt.matches("[TOOL_RESULTS]").count(), 2);
            assert!(prompt.contains(
                "<system-update>Updated instructions.</system-update>\n\nAlso check Kaunas."
            ));
        }
    }

    #[test]
    fn all_parallel_tool_results_are_required_before_a_user_update() {
        let start = messages(json!([
            {"role":"user","content":"Check two cities."},
            {"role":"assistant","tool_calls":[
                {"id":"city-1","function":{"name":"weather","arguments":{"city":"Vilnius"}}},
                {"id":"city-2","function":{"name":"weather","arguments":{"city":"Kaunas"}}}
            ]},
            {"role":"tool","tool_call_id":"city-2","content":"Cloudy"}
        ]));
        let update =
            messages(json!([{ "role":"user", "content":"Continue with updated instructions." }]));
        for format in [Format::ToolsJson, Format::Tekken] {
            let mut incomplete = start.clone();
            incomplete.extend(update.clone());
            assert!(render(format, &incomplete, Some(&tools())).is_err());
            let mut complete = start.clone();
            complete.extend(messages(
                json!([{ "role":"tool", "tool_call_id":"city-1", "content":"Sunny" }]),
            ));
            complete.extend(update.clone());
            assert!(render(format, &complete, Some(&tools())).is_ok());
            let mut duplicate = start.clone();
            duplicate.push(start[2].clone());
            duplicate.extend(update.clone());
            assert!(render(format, &duplicate, Some(&tools())).is_err());
        }
    }

    #[test]
    fn completed_call_ids_can_be_reused_after_a_server_restart() {
        let history = messages(json!([
            {"role":"user","content":"Weather?"},
            {"role":"assistant","tool_calls":[{"id":"000000001","function":{"name":"weather","arguments":{"city":"Vilnius"}}}]},
            {"role":"tool","tool_call_id":"000000001","content":"Sunny"},
            {"role":"assistant","content":"Sunny."},
            {"role":"user","content":"List my open issues."},
            {"role":"assistant","tool_calls":[{"id":"000000001","function":{"name":"skill","arguments":{"id":"atlassian-jira"}}}]},
            {"role":"tool","tool_call_id":"000000001","content":"Unknown skill: atlassian-jira"}
        ]));
        let json_prompt = render(Format::ToolsJson, &history, None).unwrap();
        assert!(json_prompt.contains("\"id\": \"000000000\""));
        assert!(json_prompt.contains("\"call_id\": \"000000000\""));
        assert!(json_prompt.contains("\"id\": \"000000001\""));
        assert!(json_prompt.contains("\"call_id\": \"000000001\""));
        assert!(json_prompt.contains("Unknown skill: atlassian-jira"));
        let tekken = render(Format::Tekken, &history, None).unwrap();
        assert!(tekken.contains("[TOOL_RESULTS]Sunny[/TOOL_RESULTS]"));
        assert!(tekken.contains("[TOOL_RESULTS]Unknown skill: atlassian-jira[/TOOL_RESULTS]"));
    }

    #[test]
    fn duplicate_ids_inside_one_pending_group_remain_invalid() {
        let repeated = messages(json!([
            {"role":"user","content":"Check two cities."},
            {"role":"assistant","tool_calls":[
                {"id":"same","function":{"name":"weather","arguments":{"city":"Vilnius"}}},
                {"id":"same","function":{"name":"weather","arguments":{"city":"Kaunas"}}}
            ]},
            {"role":"tool","tool_call_id":"same","content":"Sunny"}
        ]));
        for format in [Format::ToolsJson, Format::Tekken] {
            assert!(
                render(format, &repeated, None)
                    .unwrap_err()
                    .to_string()
                    .contains("same tool group")
            );
        }
    }

    #[test]
    fn compact_ids_skip_history_and_current_response_collisions() {
        let mut parser = Parser::new(Format::Tekken, &tools());
        parser.reserve_ids(&["000000001".into(), "000000002".into()]);
        let mut candidates = ["000000001", "000000002", "Ab12Cd34E"].into_iter();
        assert_eq!(
            parser.next_id(|| candidates.next().unwrap().into()),
            "Ab12Cd34E"
        );
        let mut candidates = ["Ab12Cd34E", "Fg56Hi78J"].into_iter();
        assert_eq!(
            parser.next_id(|| candidates.next().unwrap().into()),
            "Fg56Hi78J"
        );
    }

    #[test]
    fn new_response_parsers_emit_distinct_alphanumeric_ids() {
        let mut previous = Vec::new();
        for _ in 0..16 {
            let mut parser = crate::parser::OutputParser::for_mistral(Format::Tekken, &tools());
            parser.reserve_tool_call_ids(&previous);
            let mut output = parser.feed("[TOOL_CALLS]weather[ARGS]{\"city\":\"Vilnius\"}");
            output.extend(parser.finish());
            let id = output
                .into_iter()
                .find_map(|delta| match delta {
                    Delta::ToolCall { id, .. } => Some(id),
                    _ => None,
                })
                .unwrap();
            assert_eq!(id.len(), 9);
            assert!(id.bytes().all(|b| b.is_ascii_alphanumeric()));
            assert!(!previous.contains(&id));
            previous.push(id);
        }
    }

    #[test]
    fn mistral_streaming_tools_handle_fragmentation_and_token_limits() {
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
            "[TOOL_CALLS][ARGS]{}",
            "[TOOL_CALLS]weather[ARGS][]",
        ] {
            let mut parser = crate::parser::OutputParser::for_mistral(Format::Tekken, &tools());
            let mut deltas = parser.feed(text);
            deltas.extend(parser.finish_with_eos(false));
            assert_eq!(parser.tool_calls(), 0);
            assert_eq!(parser.tool_parse_stats().malformed, 1);
            assert!(deltas.iter().all(|d| matches!(d, Delta::Content(_))));
        }
    }

    #[test]
    fn malformed_native_arguments_are_preserved_for_client_validation() {
        let available = [json!({"type":"function","function":{"name":"shell"}})];
        let raw = r#"{"command":"printf "quoted""}"#;
        let text = format!("[TOOL_CALLS]shell[ARGS]{raw}");
        let mut parser = crate::parser::OutputParser::for_mistral(Format::Tekken, &available);
        let mut deltas = Vec::new();
        for ch in text.chars() {
            deltas.extend(parser.feed(&ch.to_string()));
        }
        assert!(deltas.is_empty());
        deltas.extend(parser.finish_with_eos(true));
        assert_eq!(parser.tool_calls(), 1);
        assert_eq!(parser.tool_parse_stats().malformed, 1);
        assert_eq!(parser.tool_parse_stats().unknown, 0);
        let Delta::ToolCall {
            name, arguments, ..
        } = &deltas[0]
        else {
            panic!("expected structured error feedback")
        };
        assert_eq!(name, "shell");
        assert_eq!(arguments, raw);
        assert!(serde_json::from_str::<Value>(arguments).is_err());
        assert!(parser.finish().is_empty());
    }

    #[test]
    fn malformed_argument_feedback_requires_tools_and_natural_eos() {
        let available = [json!({"type":"function","function":{"name":"shell"}})];
        for (tools, reached_eos) in [(&available[..], false), (&[][..], true)] {
            let mut parser = crate::parser::OutputParser::for_mistral(Format::Tekken, tools);
            let mut deltas = parser.feed("[TOOL_CALLS]shell[ARGS]{\"command\":");
            deltas.extend(parser.finish_with_eos(reached_eos));
            assert_eq!(parser.tool_calls(), 0);
            assert!(deltas.iter().all(|d| matches!(d, Delta::Content(_))));
        }
    }

    #[test]
    fn native_scalar_argument_prefixes_wait_for_generation_end() {
        let available = [json!({"type":"function","function":{"name":"shell"}})];
        let mut parser = crate::parser::OutputParser::for_mistral(Format::Tekken, &available);
        assert!(parser.feed("[TOOL_CALLS]shell[ARGS]1").is_empty());
        assert!(parser.feed("23").is_empty());
        let deltas = parser.finish();
        let Delta::ToolCall { arguments, .. } = &deltas[0] else {
            panic!("expected opaque arguments")
        };
        assert_eq!(arguments, "123");
        assert_eq!(parser.tool_parse_stats().malformed, 0);
    }

    #[test]
    fn non_object_arguments_reach_the_client_schema_validator() {
        for value in [
            json!([]),
            json!(123),
            json!("text"),
            json!(null),
            json!(true),
        ] {
            for (format, text) in [
                (Format::Tekken, format!("[TOOL_CALLS]weather[ARGS]{value}")),
                (
                    Format::ToolsJson,
                    format!(
                        "[TOOL_CALLS]{}",
                        json!([{"name":"weather","arguments":value}])
                    ),
                ),
            ] {
                let mut parser = crate::parser::OutputParser::for_mistral(format, &tools());
                let mut deltas = parser.feed(&text);
                deltas.extend(parser.finish());
                assert_eq!(parser.tool_calls(), 1);
                assert_eq!(parser.tool_parse_stats().malformed, 0);
                let Delta::ToolCall { arguments, .. } = &deltas[0] else {
                    panic!("expected structured arguments for schema validation")
                };
                assert_eq!(serde_json::from_str::<Value>(arguments).unwrap(), value);
            }
        }
    }

    #[test]
    fn rejected_arguments_and_error_results_remain_replayable() {
        for raw in [r#"{"command":"printf "quoted""}"#, "", "[]", "123"] {
            let history = messages(json!([
                {"role":"user","content":"Run the probe."},
                {"role":"assistant","tool_calls":[{"id":"rejected-1","function":{"name":"shell","arguments":raw}}]},
                {"role":"tool","tool_call_id":"rejected-1","content":"Invalid tool arguments"}
            ]));
            let prompt = render(Format::Tekken, &history, None).unwrap();
            assert!(prompt.contains(&format!("[ARGS]{raw}</s>")));
            assert!(prompt.ends_with("[TOOL_RESULTS]Invalid tool arguments[/TOOL_RESULTS]"));
            assert!(render(Format::ToolsJson, &history, None).is_ok());
        }
    }

    #[test]
    fn unknown_tools_remain_structured_for_client_error_feedback() {
        for (format, text) in [
            (
                Format::Tekken,
                "[TOOL_CALLS]atlassian-jira[ARGS]{\"query\":\"example\"}",
            ),
            (
                Format::ToolsJson,
                "[TOOL_CALLS][{\"name\":\"atlassian-jira\",\"arguments\":{\"query\":\"example\"}}]",
            ),
        ] {
            let mut parser = crate::parser::OutputParser::for_mistral(format, &tools());
            let mut deltas = Vec::new();
            for character in text.chars() {
                deltas.extend(parser.feed(&character.to_string()));
            }
            deltas.extend(parser.finish());
            assert_eq!(parser.tool_calls(), 1);
            assert_eq!(parser.tool_parse_stats().unknown, 1);
            assert_eq!(parser.tool_parse_stats().malformed, 0);
            assert_eq!(deltas.len(), 1);
            let Delta::ToolCall {
                name, arguments, ..
            } = &deltas[0]
            else {
                panic!("expected a structured call")
            };
            assert_eq!(name, "atlassian-jira");
            assert_eq!(
                serde_json::from_str::<Value>(arguments).unwrap(),
                json!({"query":"example"})
            );
        }
    }

    #[test]
    fn empty_tool_registry_does_not_enable_generated_calls() {
        for (format, text) in [
            (Format::Tekken, "[TOOL_CALLS]weather[ARGS]{}"),
            (
                Format::ToolsJson,
                "[TOOL_CALLS][{\"name\":\"weather\",\"arguments\":{}}]",
            ),
        ] {
            let mut parser = crate::parser::OutputParser::for_mistral(format, &[]);
            let mut deltas = parser.feed(text);
            deltas.extend(parser.finish());
            assert_eq!(parser.tool_calls(), 0);
            assert_eq!(parser.tool_parse_stats().unknown, 0);
            assert!(deltas.iter().all(|d| matches!(d, Delta::Content(_))));
        }
    }

    #[test]
    fn mixed_known_and_unknown_calls_are_forwarded_individually() {
        let mut parser = crate::parser::OutputParser::for_mistral(Format::ToolsJson, &tools());
        let mut deltas = parser.feed("[TOOL_CALLS][{\"name\":\"weather\",\"arguments\":{\"city\":\"Vilnius\"}},{\"name\":\"missing_tool\",\"arguments\":{}}]");
        deltas.extend(parser.finish());
        assert_eq!(parser.tool_calls(), 2);
        assert_eq!(parser.tool_parse_stats().unknown, 1);
        assert_eq!(parser.tool_parse_stats().malformed, 0);
        assert!(deltas.iter().all(|d| matches!(d, Delta::ToolCall { .. })));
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
    #[ignore = "writes a scripted GGUF for the isolated client-feedback acceptance test"]
    fn export_unknown_tool_feedback_fixture() {
        let name = std::env::var("LMRS_TOOL_FEEDBACK_NAME")
            .unwrap_or_else(|_| "lmrs_missing_tool_probe".into());
        let arguments = std::env::var("LMRS_TOOL_FEEDBACK_ARGUMENTS")
            .unwrap_or_else(|_| "{\"query\":\"example\"}".into());
        let acknowledgement = std::env::var("LMRS_TOOL_FEEDBACK_REPLY")
            .unwrap_or_else(|_| "RECOVERED_UNKNOWN_TOOL".into());
        let repeat = std::env::var_os("LMRS_TOOL_FEEDBACK_REPEAT").is_some();
        let path =
            crate::test_fixture::tool_feedback_model(&name, &arguments, &acknowledgement, repeat);
        std::fs::copy(path, std::env::var("LMRS_TOOL_FEEDBACK_FIXTURE").unwrap()).unwrap();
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
