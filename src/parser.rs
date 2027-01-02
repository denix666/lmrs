//! Streaming output parser for Qwen3 responses and stop-string filtering.

use serde_json::Value;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const TOOL_OPEN: &str = "<tool_call>";
const TOOL_CLOSE: &str = "</tool_call>";

/// One incremental piece emitted by the parser.
#[derive(Debug, Clone)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

/// Filters text so that generation stops once any stop string appears.
pub struct StopGate {
    pending: String,
    stops: Vec<String>,
    max_chars: usize,
    stopped: bool,
}

impl StopGate {
    pub fn new(stops: Vec<String>) -> Self {
        let stops: Vec<String> = stops.into_iter().filter(|s| !s.is_empty()).collect();
        let max_chars = stops.iter().map(|s| s.chars().count()).max().unwrap_or(0);
        Self {
            pending: String::new(),
            stops,
            max_chars,
            stopped: false,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    /// Feed decoded text. Returns text that is safe to emit and whether a stop
    /// string was matched (in which case the returned text ends before it).
    pub fn push(&mut self, text: &str) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (text.to_string(), false);
        }
        self.pending.push_str(text);
        let mut best: Option<usize> = None;
        for stop in &self.stops {
            if let Some(pos) = self.pending.find(stop.as_str()) {
                best = Some(best.map_or(pos, |b| b.min(pos)));
            }
        }
        if let Some(pos) = best {
            let out = self.pending[..pos].to_string();
            self.pending.clear();
            self.stopped = true;
            return (out, true);
        }
        let keep = self.max_chars.saturating_sub(1);
        let total_chars = self.pending.chars().count();
        if total_chars > keep {
            let emit_chars = total_chars - keep;
            let split = self
                .pending
                .char_indices()
                .nth(emit_chars)
                .map(|(i, _)| i)
                .unwrap_or(self.pending.len());
            let out = self.pending[..split].to_string();
            self.pending.drain(..split);
            (out, false)
        } else {
            (String::new(), false)
        }
    }

    /// Emit whatever is still held back at the end of generation.
    pub fn flush(&mut self) -> String {
        let out = std::mem::take(&mut self.pending);
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Undecided,
    Reasoning,
    Content,
    ToolCall,
}

/// Stateful parser turning raw generated text into reasoning, content and tool
/// calls. Handles tags split across token boundaries.
pub struct OutputParser {
    mistral: Option<crate::mistral::Parser>,
    minicpm5: bool,
    tool_schemas: HashMap<String, Value>,
    tool_stats: ToolParseStats,
    buf: String,
    mode: Mode,
    skip_leading_newlines: bool,
    trim_before_content: bool,
    tool_index: usize,
    finished: bool,
    parse_tools: bool,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ToolParseStats {
    pub repaired: usize,
    pub malformed: usize,
    pub unknown: usize,
}

impl OutputParser {
    pub fn new() -> Self {
        Self {
            mistral: None,
            minicpm5: false,
            tool_schemas: HashMap::new(),
            tool_stats: ToolParseStats::default(),
            buf: String::new(),
            mode: Mode::Undecided,
            skip_leading_newlines: false,
            trim_before_content: false,
            tool_index: 0,
            finished: false,
            parse_tools: true,
        }
    }

    pub fn tool_calls(&self) -> usize {
        self.mistral.as_ref().map_or(self.tool_index, |p| p.calls())
    }

    pub fn tool_parse_stats(&self) -> ToolParseStats {
        self.mistral.as_ref().map_or(self.tool_stats, |p| p.stats())
    }

    pub fn for_request(initial_reasoning: bool, tools: &[Value]) -> Self {
        let mut parser = Self::new();
        parser.parse_tools = !tools.is_empty();
        if initial_reasoning {
            parser.mode = Mode::Reasoning;
            parser.skip_leading_newlines = true;
        }
        for tool in tools {
            let function = tool.get("function").unwrap_or(tool);
            if let Some(name) = function.get("name").and_then(Value::as_str) {
                parser.tool_schemas.insert(
                    name.into(),
                    function.get("parameters").cloned().unwrap_or(Value::Null),
                );
            }
        }
        parser
    }

    pub fn for_mistral(format: crate::mistral::Format, tools: &[Value]) -> Self {
        let mut parser = Self::new();
        parser.mistral = Some(crate::mistral::Parser::new(format, tools));
        parser
    }

    pub fn for_minicpm5(initial_reasoning: bool, tools: &[Value]) -> Self {
        let mut parser = Self::for_request(initial_reasoning, tools);
        parser.minicpm5 = true;
        parser
    }

    fn tool_open(&self) -> &'static str {
        if self.minicpm5 {
            crate::minicpm5::TOOL_OPEN
        } else {
            TOOL_OPEN
        }
    }

    pub fn reserve_tool_call_ids(&mut self, ids: &[String]) {
        if let Some(parser) = &mut self.mistral {
            parser.reserve_ids(ids);
        }
    }

    pub fn feed(&mut self, text: &str) -> Vec<Delta> {
        if self.finished {
            return Vec::new();
        }
        if let Some(parser) = &mut self.mistral {
            return parser.feed(text);
        }
        self.buf.push_str(text);
        let mut out = Vec::new();
        self.process(false, &mut out);
        out
    }

    #[cfg(test)]
    pub fn finish(&mut self) -> Vec<Delta> {
        self.finish_with_eos(true)
    }

    /// Only natural EOS permits forwarding buffered native tool arguments.
    pub fn finish_with_eos(&mut self, reached_eos: bool) -> Vec<Delta> {
        if self.finished {
            return Vec::new();
        }
        if let Some(parser) = &mut self.mistral {
            self.finished = true;
            return parser.finish(reached_eos);
        }
        let mut out = Vec::new();
        self.process(true, &mut out);
        self.finished = true;
        out
    }

    fn process(&mut self, finish: bool, out: &mut Vec<Delta>) {
        loop {
            match self.mode {
                Mode::Undecided => {
                    while self.buf.starts_with('\n') {
                        self.buf.drain(..1);
                    }
                    if self.buf.is_empty() {
                        if finish {
                            self.mode = Mode::Content;
                            continue;
                        }
                        return;
                    }
                    if self.buf.starts_with(THINK_OPEN) {
                        self.buf.drain(..THINK_OPEN.len());
                        self.mode = Mode::Reasoning;
                        self.skip_leading_newlines = true;
                        continue;
                    }
                    if self.buf.starts_with(THINK_CLOSE) {
                        self.buf.drain(..THINK_CLOSE.len());
                        self.mode = Mode::Content;
                        self.skip_leading_newlines = true;
                        continue;
                    }
                    let is_partial = (THINK_OPEN.starts_with(self.buf.as_str())
                        || THINK_CLOSE.starts_with(self.buf.as_str()))
                        && !finish;
                    if is_partial {
                        return;
                    }
                    self.mode = Mode::Content;
                }
                Mode::Reasoning => {
                    if self.skip_leading_newlines {
                        while self.buf.starts_with('\n') {
                            self.buf.drain(..1);
                        }
                        if self.buf.is_empty() && !finish {
                            return;
                        }
                        self.skip_leading_newlines = false;
                    }
                    if let Some(pos) = self.buf.find(THINK_CLOSE) {
                        if pos > 0 {
                            let text = self.buf[..pos].to_string();
                            self.buf.drain(..pos);
                            if !text.is_empty() {
                                out.push(Delta::Reasoning(text));
                            }
                        }
                        self.buf.drain(..THINK_CLOSE.len());
                        self.mode = Mode::Content;
                        self.skip_leading_newlines = true;
                        continue;
                    }
                    if finish {
                        let text = std::mem::take(&mut self.buf);
                        if !text.is_empty() {
                            out.push(Delta::Reasoning(text));
                        }
                        self.mode = Mode::Content;
                        return;
                    }
                    let keep = partial_suffix_len(&self.buf, THINK_CLOSE);
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let text: String = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        if !text.is_empty() {
                            out.push(Delta::Reasoning(text));
                        }
                    }
                    return;
                }
                Mode::Content => {
                    if self.skip_leading_newlines {
                        while self.buf.starts_with('\n') {
                            self.buf.drain(..1);
                        }
                        if self.buf.is_empty() && !finish {
                            return;
                        }
                        self.skip_leading_newlines = false;
                    }
                    if self.trim_before_content {
                        let trimmed = self.buf.trim_start();
                        if trimmed.is_empty() {
                            if !finish {
                                return;
                            }
                            self.buf.clear();
                            return;
                        }
                        let ws = self.buf.len() - trimmed.len();
                        self.buf.drain(..ws);
                        self.trim_before_content = false;
                    }
                    if self.buf.is_empty() {
                        if finish {
                            return;
                        }
                        return;
                    }
                    let tool_open = self.tool_open();
                    if let Some(pos) = self.buf.find(tool_open).filter(|_| self.parse_tools) {
                        if pos > 0 {
                            let text: String = self.buf[..pos].to_string();
                            self.buf.drain(..pos);
                            if !text.is_empty() {
                                out.push(Delta::Content(text));
                            }
                        }
                        self.buf.drain(..tool_open.len());
                        self.mode = Mode::ToolCall;
                        continue;
                    }
                    if finish {
                        let text = std::mem::take(&mut self.buf);
                        if !text.is_empty() {
                            out.push(Delta::Content(text));
                        }
                        return;
                    }
                    let keep = partial_suffix_len(&self.buf, tool_open);
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        let text: String = self.buf[..emit_len].to_string();
                        self.buf.drain(..emit_len);
                        if !text.is_empty() {
                            out.push(Delta::Content(text));
                        }
                    }
                    return;
                }
                Mode::ToolCall => {
                    let close = if self.minicpm5 {
                        crate::minicpm5::close_position(&self.buf)
                    } else {
                        tool_close_position(&self.buf)
                    };
                    if let Some(pos) = close {
                        let (raw, close_len) = if self.minicpm5 {
                            (
                                format!(
                                    "{}{}{}",
                                    crate::minicpm5::TOOL_OPEN,
                                    &self.buf[..pos],
                                    crate::minicpm5::TOOL_CLOSE
                                ),
                                crate::minicpm5::TOOL_CLOSE.len(),
                            )
                        } else {
                            (self.buf[..pos].trim().to_string(), TOOL_CLOSE.len())
                        };
                        self.buf.drain(..pos + close_len);
                        self.emit_tool(&raw, true, out);
                        self.mode = Mode::Content;
                        self.trim_before_content = true;
                        continue;
                    }
                    if finish {
                        let raw = if self.minicpm5 {
                            format!("{}{}", crate::minicpm5::TOOL_OPEN, self.buf)
                        } else {
                            self.buf.trim().to_string()
                        };
                        self.buf.clear();
                        if !raw.is_empty() {
                            self.emit_tool(&raw, false, out);
                        }
                        self.mode = Mode::Content;
                        self.trim_before_content = true;
                        return;
                    }
                    return;
                }
            }
        }
    }

    fn emit_tool(&mut self, raw: &str, closed: bool, out: &mut Vec<Delta>) {
        let mut parsed = if self.minicpm5 {
            closed
                .then(|| crate::minicpm5::parse_call(raw, &self.tool_schemas))
                .flatten()
        } else if raw.trim_start().starts_with("<function=") {
            parse_xml_tool_call(raw, &self.tool_schemas)
        } else {
            parse_tool_call(raw)
        };
        // Only recover explicitly terminated calls. At EOS/token-limit an open
        // payload may be missing argument data, not just punctuation.
        if parsed.is_none() && closed {
            parsed = if self.minicpm5 {
                crate::minicpm5::repair_call(raw, &self.tool_schemas)
            } else {
                repair_completed_tool_json(raw, &self.tool_schemas)
            };
            if parsed.is_some() {
                self.tool_stats.repaired += 1;
            }
        }
        match parsed {
            Some((name, arguments)) => {
                if !self.tool_schemas.is_empty() && !self.tool_schemas.contains_key(&name) {
                    self.tool_stats.unknown += 1;
                }
                let index = self.tool_index;
                self.tool_index += 1;
                let id = next_tool_call_id();
                out.push(Delta::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                });
            }
            None => {
                if !raw.is_empty() {
                    self.tool_stats.malformed += 1;
                    // Malformed tool call: surface the raw text rather than dropping it.
                    out.push(Delta::Content(if self.minicpm5 {
                        raw.to_owned()
                    } else {
                        format!("<tool_call>\n{raw}\n</tool_call>")
                    }));
                }
            }
        }
    }
}

/// JSON string contents may contain the native closing tag literally.
fn tool_close_position(text: &str) -> Option<usize> {
    if text.trim_start().starts_with("<function=") {
        return text.find(TOOL_CLOSE);
    }
    let mut quoted = false;
    let mut escaped = false;
    for (index, byte) in text.bytes().enumerate() {
        if quoted {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                quoted = false;
            }
        } else if byte == b'"' {
            quoted = true;
        } else if byte == b'<' && text[index..].starts_with(TOOL_CLOSE) {
            return Some(index);
        }
    }
    None
}

/// Insert at most two missing closing delimiters. Strings, keys, values and
/// existing punctuation are preserved; the result still needs strict parsing.
fn close_missing_json_delimiters(raw: &str) -> Option<String> {
    const MAX_INSERTIONS: usize = 2;
    const MAX_DEPTH: usize = 128;
    if raw.len() > 1024 * 1024 || !raw.trim_start().starts_with('{') {
        return None;
    }
    let mut closers = Vec::new();
    let mut out = String::with_capacity(raw.len() + MAX_INSERTIONS);
    let mut quoted = false;
    let mut escaped = false;
    let mut inserted = 0;
    for ch in raw.chars() {
        if quoted {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                quoted = false;
            }
            continue;
        }
        match ch {
            '"' => quoted = true,
            '{' | '[' => {
                if closers.len() >= MAX_DEPTH {
                    return None;
                }
                closers.push(if ch == '{' { '}' } else { ']' });
            }
            '}' | ']' => {
                if !closers.contains(&ch) {
                    return None;
                }
                while closers.last() != Some(&ch) {
                    inserted += 1;
                    if inserted > MAX_INSERTIONS {
                        return None;
                    }
                    out.push(closers.pop()?);
                }
                closers.pop()?;
            }
            _ => {}
        }
        out.push(ch);
    }
    if quoted {
        return None;
    }
    while let Some(closer) = closers.pop() {
        inserted += 1;
        if inserted > MAX_INSERTIONS {
            return None;
        }
        out.push(closer);
    }
    if inserted == 0 { None } else { Some(out) }
}

fn repair_completed_tool_json(
    raw: &str,
    schemas: &HashMap<String, Value>,
) -> Option<(String, String)> {
    let repaired = close_missing_json_delimiters(raw)?;
    let value: Value = serde_json::from_str(&repaired).ok()?;
    let object = value.as_object()?;
    let args = object
        .get("arguments")
        .or_else(|| object.get("parameters"))
        .or_else(|| object.get("function").and_then(|f| f.get("arguments")))?;
    if !args.is_object() {
        return None;
    }
    let call = parse_tool_call(&repaired)?;
    if !schemas.contains_key(&call.0) {
        return None;
    }
    Some(call)
}

/// Longest suffix of `s` that is a proper prefix of ASCII `tag`.
fn partial_suffix_len(s: &str, tag: &str) -> usize {
    let bytes = s.as_bytes();
    let tag_bytes = tag.as_bytes();
    let max = (tag_bytes.len() - 1).min(bytes.len());
    for k in (1..=max).rev() {
        if bytes[bytes.len() - k..] == tag_bytes[..k] {
            return k;
        }
    }
    0
}

fn parse_tool_call(raw: &str) -> Option<(String, String)> {
    fn extract(value: Value) -> Option<(String, String)> {
        let obj = value.as_object()?;
        let name = obj
            .get("name")
            .or_else(|| obj.get("function").and_then(|f| f.get("name")))?
            .as_str()?
            .to_string();
        let args_val = obj
            .get("arguments")
            .or_else(|| obj.get("parameters"))
            .or_else(|| {
                obj.get("function")
                    .and_then(|f| f.get("arguments").or_else(|| f.get("parameters")))
            });
        let arguments = match args_val {
            None | Some(Value::Null) => "{}".to_string(),
            Some(Value::String(s)) => {
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    "{}".to_string()
                } else if serde_json::from_str::<Value>(trimmed).is_ok() {
                    trimmed.to_string()
                } else {
                    // Keep invalid string arguments as a JSON string so the
                    // returned arguments field is always valid JSON.
                    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string())
                }
            }
            Some(other) => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
        };
        Some((name, arguments))
    }

    if let Ok(value) = serde_json::from_str::<Value>(raw.trim()) {
        if let Some(found) = extract(value) {
            return Some(found);
        }
    }
    // Try to recover the first JSON object embedded in surrounding text.
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    if end > start {
        if let Ok(value) = serde_json::from_str::<Value>(&raw[start..=end]) {
            if let Some(found) = extract(value) {
                return Some(found);
            }
        }
    }
    None
}

fn schema_matches(value: &Value, schema: &Value) -> bool {
    for union in ["anyOf", "oneOf"] {
        if let Some(choices) = schema.get(union).and_then(Value::as_array) {
            return choices.iter().any(|s| schema_matches(value, s));
        }
    }
    let kind = |name: &str| match name {
        "string" => value.is_string(),
        "number" => value.is_number(),
        "integer" => value.is_i64() || value.is_u64(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => false,
    };
    match schema.get("type") {
        Some(Value::String(name)) => kind(name),
        Some(Value::Array(types)) => types.iter().filter_map(Value::as_str).any(kind),
        _ => true,
    }
}

fn parse_xml_tool_call(raw: &str, schemas: &HashMap<String, Value>) -> Option<(String, String)> {
    let (name, body) = raw.trim().strip_prefix("<function=")?.split_once('>')?;
    let name = name.trim();
    if name.is_empty() || name.contains(['<', '\n', '\r']) {
        return None;
    }
    let mut body = body.trim_end().strip_suffix("</function>")?;
    let mut arguments = serde_json::Map::new();
    while !body.trim().is_empty() {
        let (key, rest) = body
            .trim_start()
            .strip_prefix("<parameter=")?
            .split_once('>')?;
        let key = key.trim();
        if key.is_empty() || arguments.contains_key(key) {
            return None;
        }
        let (value, rest) = rest.split_once("</parameter>")?;
        let value = value
            .strip_prefix("\r\n")
            .or_else(|| value.strip_prefix('\n'))
            .unwrap_or(value);
        let value = value
            .strip_suffix("\r\n")
            .or_else(|| value.strip_suffix('\n'))
            .unwrap_or(value);
        let schema = schemas
            .get(name)
            .and_then(|s| s.get("properties"))
            .and_then(|s| s.get(key))
            .unwrap_or(&Value::Null);
        let parsed = if schema.get("type").and_then(Value::as_str) == Some("string") {
            Value::String(value.into())
        } else if let Ok(parsed) = serde_json::from_str::<Value>(value.trim()) {
            if schema_matches(&parsed, schema) {
                parsed
            } else {
                let text = Value::String(value.into());
                if !schema_matches(&text, schema) {
                    return None;
                }
                text
            }
        } else {
            let text = Value::String(value.into());
            if !schema_matches(&text, schema) {
                return None;
            }
            text
        };
        arguments.insert(key.into(), parsed);
        body = rest;
    }
    Some((name.into(), serde_json::to_string(&arguments).ok()?))
}

fn next_tool_call_nonce() -> u64 {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    static SEED: AtomicU64 = AtomicU64::new(0);
    let mut seed = SEED.load(Ordering::Relaxed);
    if seed == 0 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x1234_5678);
        seed = nanos ^ (std::process::id() as u64).rotate_left(17);
        if seed == 0 {
            seed = 0x9E37_79B9_7F4A_7C15;
        }
        let _ = SEED.compare_exchange(0, seed, Ordering::Relaxed, Ordering::Relaxed);
        seed = SEED.load(Ordering::Relaxed);
    }
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    seed.wrapping_add(n.wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

fn next_tool_call_id() -> String {
    format!("call_{:016x}", next_tool_call_nonce())
}

pub(crate) fn next_mistral_tool_call_id() -> String {
    const ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    let mut value = next_tool_call_nonce();
    let mut id = [b'0'; 9];
    for character in id.iter_mut().rev() {
        *character = ALPHABET[(value % 62) as usize];
        value /= 62;
    }
    String::from_utf8(id.to_vec()).expect("ASCII tool call id")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn disabled_tools_and_json_string_delimiters_remain_unambiguous() {
        let text = r#"<tool_call>{"name":"echo","arguments":{"text":"</tool_call> and \"quoted\""}}</tool_call>"#;
        let tools = [json!({"function":{"name":"echo"}})];
        let mut parser = OutputParser::for_request(false, &tools);
        let mut output = Vec::new();
        for character in text.chars() {
            output.extend(parser.feed(&character.to_string()));
        }
        output.extend(parser.finish());
        assert_eq!(parser.tool_calls(), 1);
        let Delta::ToolCall { arguments, .. } = &output[0] else {
            panic!("missing call")
        };
        assert_eq!(
            serde_json::from_str::<Value>(arguments).unwrap()["text"],
            "</tool_call> and \"quoted\""
        );
        let mut parser = OutputParser::for_request(false, &[]);
        let mut output = parser.feed(text);
        output.extend(parser.finish());
        assert_eq!(parser.tool_calls(), 0);
        assert_eq!(
            output
                .into_iter()
                .filter_map(|d| match d {
                    Delta::Content(s) => Some(s),
                    _ => None,
                })
                .collect::<String>(),
            text
        );
    }

    #[test]
    fn unknown_json_tool_calls_are_forwarded_and_counted() {
        let mut parser = OutputParser::for_request(
            false,
            &[json!({"type":"function","function":{"name":"weather"}})],
        );
        let mut deltas =
            parser.feed("<tool_call>{\"name\":\"missing_tool\",\"arguments\":{}}</tool_call>");
        deltas.extend(parser.finish());
        assert_eq!(parser.tool_calls(), 1);
        assert_eq!(parser.tool_parse_stats().unknown, 1);
        assert_eq!(parser.tool_parse_stats().malformed, 0);
        assert!(matches!(&deltas[0], Delta::ToolCall { name, .. } if name == "missing_tool"));
    }

    fn known_question() -> OutputParser {
        OutputParser::for_request(
            false,
            &[
                json!({"type":"function","function":{"name":"question","parameters":{"type":"object","properties":{"questions":{"type":"array"}}}}}),
            ],
        )
    }

    #[test]
    fn completed_question_with_missing_array_and_root_closers_is_recovered() {
        // Exact model output from the interrupted Snake-development session.
        let raw = r#"{"name": "question", "arguments": {"questions":[{"question":"Вы хотите использовать библиотеку macroquad для реализации игры 'Змейка'?","header":"Использовать macroquad","options":[{"label":"Да","description":"Использовать macroquad для реализации игры"},{"label":"Нет","description":"Не использовать macroquad"}],"multiple":false}}"#;
        let mut parser = known_question();
        let mut deltas = Vec::new();
        for ch in format!("<tool_call>\n{raw}\n</tool_call>").chars() {
            deltas.extend(parser.feed(&ch.to_string()));
        }
        deltas.extend(parser.finish());
        let (_, content, calls) = collect(deltas);
        assert!(content.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, "question");
        let args: Value = serde_json::from_str(&calls[0].2).unwrap();
        assert_eq!(args["questions"].as_array().unwrap().len(), 1);
        assert_eq!(args["questions"][0]["options"][1]["label"], "Нет");
        assert_eq!(args["questions"][0]["multiple"], false);
        assert_eq!(parser.tool_parse_stats().repaired, 1);
        assert_eq!(parser.tool_parse_stats().malformed, 0);
    }

    #[test]
    fn repair_preserves_strings_and_does_not_rename_argument_keys() {
        let arguments = json!({"text":"literal }] braces, \"quotes\", \\ path and Кириллица"});
        let valid = serde_json::to_string(&json!({"name":"echo","arguments":arguments})).unwrap();
        let raw = &valid[..valid.len() - 2];
        let mut parser = OutputParser::for_request(
            false,
            &[json!({"function":{"name":"echo","parameters":{"type":"object"}}})],
        );
        let mut deltas = parser.feed(&format!("<tool_call>{raw}</tool_call>"));
        deltas.extend(parser.finish());
        let (_, content, calls) = collect(deltas);
        assert!(content.is_empty());
        assert_eq!(calls.len(), 1);
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].2).unwrap(),
            arguments
        );

        let mut parser = known_question();
        let wrong_key =
            json!({"name":"question","arguments":{"questions":[{"options":[{".label":"Нет"}]}]}})
                .to_string();
        let (_, _, calls) = collect(parser.feed(&format!("<tool_call>{wrong_key}</tool_call>")));
        let args: Value = serde_json::from_str(&calls[0].2).unwrap();
        assert_eq!(args["questions"][0]["options"][0][".label"], "Нет");
        assert!(args["questions"][0]["options"][0].get("label").is_none());
        assert_eq!(parser.tool_parse_stats().repaired, 0);
    }

    #[test]
    fn incomplete_or_ambiguous_calls_remain_text() {
        for raw in [
            r#"{"name":"question","arguments":{"questions":[{"question":"unterminated}}"#,
            r#"{"name":"question","arguments":{"questions":[{"question":"x""#,
            r#"{"name":"question","arguments":{"questions":[],}}"#,
            r#"{"name":"question","arguments":{"questions":[1 2]}}"#,
            r#"{"name":"question","arguments":{}}}"#,
            r#"{"name":"unknown_tool","arguments":{"questions":[]}"#,
            r#"{"name":"question""#,
        ] {
            let mut parser = known_question();
            let mut deltas = parser.feed(&format!("<tool_call>{raw}</tool_call>"));
            deltas.extend(parser.finish());
            let (_, content, calls) = collect(deltas);
            assert!(calls.is_empty(), "unexpected recovery: {raw}");
            assert!(content.contains(raw));
            assert_eq!(parser.tool_parse_stats().malformed, 1);
            assert_eq!(parser.tool_parse_stats().repaired, 0);
        }
        // A missing explicit closing tag is not permission to complete a
        // payload truncated by cancellation or the generation token limit.
        let mut parser = known_question();
        let mut deltas =
            parser.feed("<tool_call>{\"name\":\"question\",\"arguments\":{\"questions\":[]}");
        deltas.extend(parser.finish());
        let (_, _, calls) = collect(deltas);
        assert!(calls.is_empty());
        assert_eq!(parser.tool_parse_stats().repaired, 0);
    }

    #[test]
    fn qwen35_xml_tools_preserve_schema_types_and_fragmented_reasoning() {
        let tools = [
            json!({"function":{"name":"edit","parameters":{"properties":{"path":{"type":"string"},"count":{"type":"integer"},"code":{"type":"string"}}}}}),
        ];
        let mut parser = OutputParser::for_request(true, &tools);
        let text = "Check.\n</think>\n\n<tool_call>\n<function=edit>\n<parameter=path>\n001\n</parameter>\n<parameter=count>\n3\n</parameter>\n<parameter=code>\n  {\"name\":\"wrong\",\"arguments\":{}}\n  next\n</parameter>\n</function>\n</tool_call>";
        let mut deltas = Vec::new();
        for ch in text.chars() {
            deltas.extend(parser.feed(&ch.to_string()));
        }
        deltas.extend(parser.finish());
        let reasoning = deltas
            .iter()
            .filter_map(|d| {
                if let Delta::Reasoning(s) = d {
                    Some(s.as_str())
                } else {
                    None
                }
            })
            .collect::<String>();
        assert_eq!(reasoning, "Check.\n");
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
        let arguments: Value = serde_json::from_str(calls[0].1).unwrap();
        assert_eq!(arguments["path"], "001");
        assert_eq!(arguments["count"], 3);
        assert_eq!(
            arguments["code"],
            "  {\"name\":\"wrong\",\"arguments\":{}}\n  next"
        );
        let malformed = "<function=edit><parameter=count>not-a-number</parameter></function>";
        assert!(parse_xml_tool_call(malformed, &parser.tool_schemas).is_none());
    }

    fn collect(deltas: Vec<Delta>) -> (String, String, Vec<(usize, String, String)>) {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tools = Vec::new();
        for d in deltas {
            match d {
                Delta::Reasoning(t) => reasoning.push_str(&t),
                Delta::Content(t) => content.push_str(&t),
                Delta::ToolCall {
                    index,
                    name,
                    arguments,
                    ..
                } => tools.push((index, name, arguments)),
            }
        }
        (reasoning, content, tools)
    }

    #[test]
    fn splits_thinking_tags_across_chunks() {
        let mut p = OutputParser::new();
        let mut all = Vec::new();
        for chunk in [
            "<thi",
            "nk>\n\nLet me ",
            "think",
            "\n</th",
            "ink>\n\nHel",
            "lo",
        ] {
            all.extend(p.feed(chunk));
        }
        all.extend(p.finish());
        let (reasoning, content, tools) = collect(all);
        assert_eq!(reasoning.trim(), "Let me think");
        assert_eq!(content, "Hello");
        assert!(tools.is_empty());
    }

    #[test]
    fn parses_tool_call_and_trailing_content() {
        let mut p = OutputParser::new();
        let mut all = Vec::new();
        for chunk in [
            "Hello <tool_c",
            "all>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Vilnius\"}}\n</tool_",
            "call>\n\nDone",
        ] {
            all.extend(p.feed(chunk));
        }
        all.extend(p.finish());
        let (_, content, tools) = collect(all);
        assert_eq!(content, "Hello Done");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].0, 0);
        assert_eq!(tools[0].1, "get_weather");
        let args: Value = serde_json::from_str(&tools[0].2).unwrap();
        assert_eq!(args["city"], "Vilnius");
    }

    #[test]
    fn malformed_tool_json_falls_back_to_content() {
        let mut p = OutputParser::new();
        let mut all = p.feed("<tool_call>\nnot json\n</tool_call>");
        all.extend(p.finish());
        let (_, content, tools) = collect(all);
        assert!(tools.is_empty());
        assert!(content.contains("not json"));
    }

    #[test]
    fn stop_gate_matches_across_chunks() {
        let mut gate = StopGate::new(vec!["END".to_string()]);
        let (a, hit1) = gate.push("abcE");
        assert_eq!(a, "ab");
        assert!(!hit1);
        let (b, hit2) = gate.push("NDxyz");
        assert_eq!(b, "c");
        assert!(hit2);
        assert!(gate.is_stopped());
    }
}
