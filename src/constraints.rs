//! Token-level structured output using llguidance, independent of the backend.
use crate::{protocol::Protocol, tokenizer::Tokenizer};
use anyhow::{Context, Result, bail, ensure};
use llguidance::{
    Matcher, ParserFactory,
    api::TopLevelGrammar,
    toktrie::{ApproximateTokEnv, TokEnv, TokRxInfo, TokTrie},
};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    sync::{Arc, OnceLock},
};

pub const MAX_SCHEMA_BYTES: usize = 256 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    Named(String),
}

impl ToolChoice {
    pub fn parse(value: Option<&Value>) -> Result<Self> {
        Ok(match value {
            None | Some(Value::Null) => Self::Auto,
            Some(Value::String(s)) if s == "none" => Self::None,
            Some(Value::String(s)) if s == "auto" => Self::Auto,
            Some(Value::String(s)) if s == "required" => Self::Required,
            Some(Value::Object(obj))
                if obj.get("type").and_then(Value::as_str) == Some("function") =>
            {
                Self::Named(
                    obj.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .context("tool_choice.function.name is required")?
                        .into(),
                )
            }
            _ => bail!("unsupported tool_choice; use auto, none, required or a named function"),
        })
    }
    pub fn required(&self) -> bool {
        matches!(self, Self::Required | Self::Named(_))
    }
}

#[derive(Debug, Clone)]
pub struct ToolSchema {
    pub name: String,
    pub parameters: Value,
    pub strict: bool,
}

pub fn validate_tools(tools: &[Value]) -> Result<Vec<ToolSchema>> {
    ensure!(
        tools.len() <= 128,
        "at most 128 tools can be advertised in a request"
    );
    let mut names = HashSet::new();
    tools
        .iter()
        .map(|tool| {
            ensure!(
                tool.get("type").is_none_or(|v| v == "function"),
                "only function tools are supported"
            );
            let function = tool.get("function").unwrap_or(tool);
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .context("tool function name is required")?;
            ensure!(
                !name.is_empty()
                    && name.len() <= 256
                    && !name
                        .chars()
                        .any(|c| c.is_whitespace() || c.is_control() || "<>[]".contains(c)),
                "invalid tool function name"
            );
            ensure!(names.insert(name), "duplicate tool function name {name:?}");
            let parameters = function
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| json!({"type":"object"}));
            ensure!(
                parameters.is_object() || parameters.is_boolean(),
                "tool parameters must be a JSON schema"
            );
            let strict = match function.get("strict") {
                None => false,
                Some(Value::Bool(value)) => *value,
                _ => bail!("tool strict must be a boolean"),
            };
            Ok(ToolSchema {
                name: name.into(),
                parameters,
                strict,
            })
        })
        .collect()
}

pub fn response_schema(format: Option<&Value>) -> Result<Option<Value>> {
    let Some(format) = format.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    match format.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type":"object"}))),
        Some("json_schema") => {
            let definition = format
                .get("json_schema")
                .context("response_format.json_schema is required")?;
            ensure!(
                definition
                    .get("name")
                    .and_then(Value::as_str)
                    .is_some_and(|s| !s.is_empty()),
                "response JSON schema requires a name"
            );
            if let Some(strict) = definition.get("strict") {
                ensure!(strict.is_boolean(), "json_schema.strict must be a boolean");
            }
            Ok(Some(
                definition
                    .get("schema")
                    .context("response JSON schema requires schema")?
                    .clone(),
            ))
        }
        _ => bail!("unsupported response_format; use text, json_object or json_schema"),
    }
}

#[derive(Default)]
pub struct GuidanceFactory {
    factory: OnceLock<std::result::Result<Arc<ParserFactory>, String>>,
}

impl GuidanceFactory {
    fn get(&self, tokenizer: &Tokenizer) -> Result<&Arc<ParserFactory>> {
        self.factory
            .get_or_init(|| {
                Self::create(tokenizer)
                    .map(Arc::new)
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|error| anyhow::anyhow!("constraint tokenizer initialization failed: {error}"))
    }

    fn create(tokenizer: &Tokenizer) -> Result<ParserFactory> {
        let eos = *tokenizer
            .eos_ids()
            .first()
            .context("structured output requires an EOS token")?;
        let words = (0..tokenizer.vocab_size() as u32)
            .map(|id| {
                let bytes = tokenizer.token_bytes(id);
                if bytes.is_empty() || tokenizer.is_eos(id) || tokenizer.token_type(id) == 5 {
                    let mut word = vec![0xff];
                    word.extend_from_slice(format!("<lmrs_token_{id}>").as_bytes());
                    word
                } else {
                    bytes.to_vec()
                }
            })
            .collect::<Vec<_>>();
        let info = TokRxInfo {
            vocab_size: words.len() as u32,
            tok_eos: eos,
            tok_bos: tokenizer.bos_id(),
            tok_pad: None,
            tok_unk: None,
            tok_end_of_turn: None,
        };
        let environment: TokEnv = Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &words)));
        let mut factory = ParserFactory::new_simple(&environment)?;
        factory.quiet();
        let limits = factory.limits_mut();
        limits.verbose_errors = false;
        limits.max_grammar_size = 50_000;
        limits.max_lexer_states = 32_768;
        Ok(factory)
    }

    pub fn compile(
        &self,
        tokenizer: &Tokenizer,
        grammar: String,
        json_output: bool,
    ) -> Result<OutputConstraint> {
        ensure!(
            grammar.len() <= MAX_SCHEMA_BYTES,
            "structured output grammar exceeds 256 KiB"
        );
        let factory = self.get(tokenizer)?;
        let parser = factory.create_parser(TopLevelGrammar::from_lark(grammar))?;
        let matcher = Matcher::new(Ok(parser));
        ensure!(
            !matcher.is_error(),
            "failed to initialize structured output matcher"
        );
        let mut constraint = OutputConstraint {
            matcher,
            json_output,
            eos: tokenizer.eos_ids().to_vec(),
            validator: None,
            tool_validators: std::collections::HashMap::new(),
            content: String::new(),
            required_tool: None,
            required: false,
            parallel: true,
            calls: 0,
        };
        constraint.mask(&mut vec![0.0; tokenizer.vocab_size()])?;
        Ok(constraint)
    }
}

pub struct OutputConstraint {
    matcher: Matcher,
    pub json_output: bool,
    eos: Vec<u32>,
    validator: Option<jsonschema::Validator>,
    tool_validators: std::collections::HashMap<String, jsonschema::Validator>,
    content: String,
    required_tool: Option<String>,
    required: bool,
    parallel: bool,
    calls: usize,
}

impl OutputConstraint {
    pub fn validate_json(&mut self, schema: &Value) -> Result<()> {
        self.validator = Some(crate::schema::compile(schema)?);
        Ok(())
    }
    pub fn validate_tools(
        &mut self,
        tools: &[ToolSchema],
        choice: &ToolChoice,
        parallel: bool,
    ) -> Result<()> {
        for tool in tools {
            self.tool_validators.insert(
                tool.name.clone(),
                crate::schema::compile(&object_schema(&tool.parameters)?)?,
            );
        }
        self.required = choice.required();
        self.required_tool = match choice {
            ToolChoice::Named(name) => Some(name.clone()),
            _ => None,
        };
        self.parallel = parallel;
        Ok(())
    }
    pub fn observe(&mut self, delta: &crate::parser::Delta) -> Result<()> {
        match delta {
            crate::parser::Delta::Content(text) if self.json_output => self.content.push_str(text),
            crate::parser::Delta::ToolCall {
                name, arguments, ..
            } => {
                ensure!(
                    !self.json_output && (self.parallel || self.calls == 0),
                    "unexpected structured tool call"
                );
                ensure!(
                    self.required_tool
                        .as_ref()
                        .is_none_or(|expected| expected == name),
                    "model selected a different forced tool"
                );
                let validator = self
                    .tool_validators
                    .get(name)
                    .context("constrained tool is not advertised")?;
                let value = crate::schema::parse_unique(arguments)?;
                ensure!(
                    validator.is_valid(&value),
                    "generated arguments failed independent schema validation"
                );
                self.calls += 1;
            }
            _ => {}
        }
        Ok(())
    }
    pub fn validate_complete(&self) -> Result<()> {
        if let Some(validator) = &self.validator {
            let value = crate::schema::parse_unique(&self.content)?;
            ensure!(
                validator.is_valid(&value),
                "generated JSON failed independent schema validation"
            );
        }
        ensure!(
            !self.required || self.calls > 0,
            "required tool call is absent from parsed output"
        );
        Ok(())
    }
    pub fn mask(&mut self, logits: &mut [f32]) -> Result<()> {
        let mask = self.matcher.compute_mask_or_eos()?;
        let allow_eos = mask.is_allowed(self.eos[0]);
        let mut available = false;
        for (id, value) in logits.iter_mut().enumerate() {
            if !(mask.is_allowed(id as u32) || (allow_eos && self.eos.contains(&(id as u32)))) {
                *value = f32::NEG_INFINITY;
            } else if value.is_finite() {
                available = true;
            }
        }
        ensure!(available, "constraint has no finite-logit continuation");
        Ok(())
    }
    pub fn consume(&mut self, token: u32) -> Result<()> {
        if self.eos.contains(&token) && self.matcher.is_stopped() {
            ensure!(
                self.matcher.stop_reason().is_ok() && self.matcher.is_accepting()?,
                "constraint stopped without an accepting state"
            );
            return Ok(());
        }
        self.matcher.consume_token(if self.eos.contains(&token) {
            self.eos[0]
        } else {
            token
        })
    }
    pub fn accepting(&mut self) -> Result<bool> {
        self.matcher.is_accepting()
    }
}

fn literal(text: &str) -> String {
    serde_json::to_string(text).expect("string serialization")
}

fn schema_text(schema: &Value) -> Result<String> {
    ensure!(
        schema.is_object() || schema.is_boolean(),
        "JSON schema must be an object or boolean"
    );
    ensure!(
        schema.get("x-guidance").is_none(),
        "custom x-guidance compiler options are unsupported"
    );
    let mut schema = schema.clone();
    if let Some(object) = schema.as_object_mut() {
        object.insert(
            "x-guidance".into(),
            json!({"whitespace_pattern":"[ \\t\\r\\n]{1,16}"}),
        );
    }
    let text = serde_json::to_string(&schema)?;
    ensure!(
        text.len() <= MAX_SCHEMA_BYTES,
        "JSON schema exceeds 256 KiB"
    );
    Ok(text)
}

fn object_schema(schema: &Value) -> Result<Value> {
    if schema == &Value::Bool(true) {
        return Ok(json!({"type":"object"}));
    }
    if schema == &Value::Bool(false) {
        return Ok(Value::Bool(false));
    }
    let mut result = schema
        .as_object()
        .context("tool parameters must be an object schema")?
        .clone();
    if let Some(ty) = result.get("type") {
        ensure!(
            ty == "object" || ty.as_array().is_some_and(|v| v.contains(&json!("object"))),
            "tool parameters must allow an object"
        );
    }
    result.insert("type".into(), json!("object"));
    Ok(Value::Object(result))
}

fn wrap_reasoning(protocol: Protocol, thinking: bool, body: &str) -> String {
    if thinking && protocol.supports_thinking() {
        let prefix = if protocol.starts_in_reasoning(true) {
            String::new()
        } else {
            format!("{} ", literal("<think>"))
        };
        format!("start: {prefix}reasoning {body}\nreasoning[suffix=\"</think>\"]: /(?s:.*)/\n")
    } else {
        format!("start: {body}\n")
    }
}

pub fn json_grammar(protocol: Protocol, thinking: bool, schema: &Value) -> Result<String> {
    Ok(format!(
        "{}ws: /[ \\t\\r\\n]{{0,4}}/\nresult: %json {}\n",
        wrap_reasoning(protocol, thinking, "ws result ws"),
        schema_text(schema)?
    ))
}

pub fn tool_grammar(
    protocol: Protocol,
    thinking: bool,
    tools: &[ToolSchema],
    choice: &ToolChoice,
    parallel: bool,
) -> Result<String> {
    ensure!(
        protocol.supports_tools(),
        "this model does not support tools"
    );
    let selected = tools
        .iter()
        .filter(|tool| match choice {
            ToolChoice::Named(name) => &tool.name == name,
            _ => true,
        })
        .collect::<Vec<_>>();
    ensure!(
        !selected.is_empty(),
        "tool_choice requires an advertised function"
    );
    let marker = if protocol == Protocol::MiniCpm5 {
        crate::minicpm5::TOOL_OPEN
    } else if matches!(protocol, Protocol::MistralJson | Protocol::Ministral) {
        "[TOOL_CALLS]"
    } else {
        "<tool_call>"
    };
    let mut rules = String::from("ws: /[ \\t\\r\\n]{0,4}/\n");
    if choice.required() {
        rules.push_str(&format!("head: {}\n", literal(marker)));
    } else {
        rules.push_str(&format!("head[lazy]: /(?s:.*)/ {}\n", literal(marker)));
    }
    let mut alternatives = Vec::new();
    for (index, tool) in selected.iter().enumerate() {
        let schema = object_schema(&tool.parameters)?;
        let args = format!("args_{index}");
        let call = format!("call_{index}");
        match protocol {
            Protocol::Qwen35 | Protocol::Qwen36 | Protocol::MiniCpm5 => {
                rules.push_str(&xml_call(
                    &call,
                    tool,
                    &schema,
                    protocol == Protocol::MiniCpm5,
                )?);
            }
            Protocol::Ministral => {
                rules.push_str(&format!(
                    "{call}: head {} {args}\n{args}: %json {}\n",
                    literal(&format!("{}[ARGS]", tool.name)),
                    schema_text(&schema)?
                ));
            }
            Protocol::Qwen3 | Protocol::MistralJson => {
                let object = format!(
                    "{} ws {} ws {} ws {} ws {} ws {} ws {} ws {args} ws {}",
                    literal("{"),
                    literal("\"name\""),
                    literal(":"),
                    literal(&literal(&tool.name)),
                    literal(","),
                    literal("\"arguments\""),
                    literal(":"),
                    literal("}")
                );
                let production = if protocol == Protocol::Qwen3 {
                    format!("head ws {object} ws {}", literal("</tool_call>"))
                } else {
                    object
                };
                rules.push_str(&format!(
                    "{call}: {production}\n{args}: %json {}\n",
                    schema_text(&schema)?
                ));
            }
            Protocol::MistralLegacy => unreachable!(),
        }
        alternatives.push(call);
    }
    rules.push_str(&format!("call: {}\n", alternatives.join(" | ")));
    let block = if protocol == Protocol::MistralJson {
        format!(
            "head ws {} ws call {} ws {}",
            literal("["),
            if parallel {
                format!("(ws {} ws call)*", literal(","))
            } else {
                String::new()
            },
            literal("]")
        )
    } else if parallel {
        "call (ws call)*".into()
    } else {
        "call".into()
    };
    rules.push_str(&format!("calls: {block}\n"));
    let body = if choice.required() {
        "ws calls ws"
    } else if parallel {
        "calls* tail"
    } else {
        "calls? tail"
    };
    if !choice.required() {
        let escaped = regex::escape(marker).replace('/', "\\/");
        rules.push_str(&format!(
            "tail: TEXT\nTEXT: /(?s:.*)/ & ~/(?s:.*){escaped}(?s:.*)/\n"
        ));
    }
    Ok(format!(
        "{}{rules}",
        wrap_reasoning(protocol, thinking, body)
    ))
}

fn xml_call(call: &str, tool: &ToolSchema, schema: &Value, minicpm5: bool) -> Result<String> {
    // Native XML values are raw strings or JSON. Root composition and references
    // cannot be translated faithfully by this adapter and are rejected explicitly.
    let root = schema
        .as_object()
        .context("XML tool parameters require an object schema")?;
    for key in root.keys() {
        ensure!(
            matches!(
                key.as_str(),
                "type"
                    | "properties"
                    | "required"
                    | "additionalProperties"
                    | "title"
                    | "description"
                    | "$schema"
            ),
            "unsupported XML tool schema keyword {key}"
        );
    }
    let properties = root
        .get("properties")
        .map(|v| v.as_object().context("properties must be an object"))
        .transpose()?;
    let required = root
        .get("required")
        .map(|v| v.as_array().context("required must be an array"))
        .transpose()?
        .cloned()
        .unwrap_or_default();
    ensure!(
        required.iter().all(|v| v
            .as_str()
            .is_some_and(|s| properties.is_some_and(|p| p.contains_key(s)))),
        "XML tool required fields must be declared in properties"
    );
    let mut rules = String::new();
    let mut parameters = Vec::new();
    for (index, (name, value)) in properties.into_iter().flatten().enumerate() {
        ensure!(
            !name.is_empty()
                && name.trim() == name
                && !name.chars().any(|c| c.is_control() || c == '<' || c == '>'),
            "unsupported XML parameter name"
        );
        let rule = format!("{call}_parameter_{index}");
        let raw_string = value.get("type").and_then(Value::as_str) == Some("string")
            || minicpm5 && crate::minicpm5::string_parameter(value);
        let value_rule = format!("{rule}_value");
        if minicpm5 {
            let open = literal(&format!(
                "<param name=\"{}\">",
                crate::minicpm5::attribute(name)
            ));
            if raw_string {
                let raw = format!("{rule}_RAW").to_ascii_uppercase();
                let cdata = format!("{rule}_CDATA").to_ascii_uppercase();
                let text = xml_string(value, r"\]\]>")?;
                rules.push_str(&format!(
                    "{rule}: {open} ({value_rule}_raw | {} {value_rule}_cdata)\n{value_rule}_raw[suffix={}]: {raw}\n{value_rule}_cdata[suffix={}]: {cdata}\n{raw}: {text} & ~/(?s:.*)[<&](?s:.*)/\n{cdata}: {text}\n",
                    literal("<![CDATA["),literal("</param>"),literal("]]></param>")
                ));
            } else {
                let scalar = value
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|ty| matches!(ty, "integer" | "number" | "boolean" | "null"));
                let (prefix, suffix) = if scalar {
                    (String::new(), "</param>")
                } else {
                    (format!("{} ", literal("<![CDATA[")), "]]></param>")
                };
                rules.push_str(&format!(
                    "{rule}: {open} {prefix}{value_rule} {}\n{value_rule}: %json {}\n",
                    literal(suffix),
                    schema_text(value)?
                ));
            }
            let optional = if required.contains(&json!(name)) {
                ""
            } else {
                "?"
            };
            parameters.push(format!("({rule} ws){optional}"));
            continue;
        }
        let value_production = if raw_string {
            xml_string(value, r"<\/(parameter|function|tool_call)>")?
        } else {
            format!("%json {}", schema_text(value)?)
        };
        if raw_string {
            let terminal = format!("{rule}_VALUE").to_ascii_uppercase();
            rules.push_str(&format!(
                "{rule}: {} {value_rule}\n{value_rule}[suffix={}]: {terminal}\n{terminal}: {value_production}\n",
                literal(&format!("<parameter={name}>\n")), literal("\n</parameter>")
            ));
        } else {
            rules.push_str(&format!(
                "{rule}: {} {value_rule} {}\n{value_rule}: {value_production}\n",
                literal(&format!("<parameter={name}>\n")),
                literal("\n</parameter>")
            ));
        }
        let optional = if required.contains(&json!(name)) {
            ""
        } else {
            "?"
        };
        parameters.push(format!("({rule} ws){optional}"));
    }
    rules.push_str(&format!(
        "{call}: head ws {} ws {} {}\n",
        literal(&if minicpm5 {
            format!(" name=\"{}\">", crate::minicpm5::attribute(&tool.name))
        } else {
            format!("<function={}>", tool.name)
        }),
        parameters.join(" "),
        literal(if minicpm5 {
            "</function>"
        } else {
            "</function>\n</tool_call>"
        })
    ));
    Ok(rules)
}

fn xml_string(schema: &Value, forbidden: &str) -> Result<String> {
    for key in schema
        .as_object()
        .context("string schema must be an object")?
        .keys()
    {
        ensure!(
            matches!(
                key.as_str(),
                "type"
                    | "enum"
                    | "const"
                    | "minLength"
                    | "maxLength"
                    | "pattern"
                    | "title"
                    | "description"
                    | "default"
                    | "examples"
            ),
            "unsupported XML string schema keyword {key}"
        );
    }
    let minimum = schema
        .get("minLength")
        .map(|v| v.as_u64().context("invalid minLength"))
        .transpose()?
        .unwrap_or(0);
    let maximum = schema
        .get("maxLength")
        .map(|v| v.as_u64().context("invalid maxLength"))
        .transpose()?;
    ensure!(
        minimum <= 1_000_000 && maximum.is_none_or(|m| m >= minimum && m <= 1_000_000),
        "invalid XML string length bounds"
    );
    let end = maximum.map(|v| v.to_string()).unwrap_or_default();
    let mut regex = format!("/(?s:.{{{minimum},{end}}})/ & ~/(?s:.*){forbidden}(?s:.*)/");
    if let Some(value) = schema.get("const") {
        regex.push_str(&format!(
            " & {}",
            literal(value.as_str().context("string const must be a string")?)
        ));
    }
    if let Some(values) = schema.get("enum") {
        let values = values.as_array().context("enum must be an array")?;
        ensure!(!values.is_empty(), "enum must not be empty");
        let values = values
            .iter()
            .map(|v| {
                Ok(literal(
                    v.as_str().context("string enum entries must be strings")?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        regex.push_str(&format!(" & ({})", values.join(" | ")));
    }
    if let Some(pattern) = schema.get("pattern") {
        let pattern = pattern.as_str().context("pattern must be a string")?;
        regex.push_str(&format!(" & /{}/", xml_pattern(pattern)?));
    }
    Ok(regex)
}

/// Lark regexes are full matches. Translate the common JSON-search pattern
/// subset without weakening embedded anchors or branch-local assertions.
fn xml_pattern(pattern: &str) -> Result<String> {
    let pattern = llguidance::regex_to_lark(pattern, "dw");
    regex::Regex::new(&pattern).context("invalid XML string pattern")?;
    let anchored_start = pattern.starts_with('^');
    let escapes = pattern
        .strip_suffix('$')
        .map(|s| s.bytes().rev().take_while(|&b| b == b'\\').count())
        .unwrap_or(1);
    let anchored_end = pattern.ends_with('$') && escapes % 2 == 0;
    let start = usize::from(anchored_start);
    let end = pattern.len() - usize::from(anchored_end);
    ensure!(start <= end, "invalid XML string pattern anchors");
    let body = &pattern[start..end];
    let mut escaped = false;
    let mut classes = 0usize;
    let mut groups = 0usize;
    for character in body.chars() {
        if escaped {
            escaped = false;
            continue;
        }
        match character {
            '\\' => escaped = true,
            '[' => classes += 1,
            ']' if classes > 0 => classes -= 1,
            '(' if classes == 0 => groups += 1,
            ')' if classes == 0 => groups = groups.saturating_sub(1),
            '^' | '$' if classes == 0 => {
                bail!("XML string patterns support anchors only at the outer boundaries")
            }
            '|' if classes == 0 && groups == 0 && (anchored_start || anchored_end) => {
                bail!("group alternatives inside anchored XML string patterns")
            }
            _ => {}
        }
    }
    Ok(format!(
        "{}(?:{body}){}",
        if anchored_start { "" } else { "(?s:.*)" },
        if anchored_end { "" } else { "(?s:.*)" }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        gguf::{Gguf, MetaValue},
        parser::Delta,
    };

    #[test]
    fn native_json_keeps_space_prefixed_value_tokens_available() {
        let path =
            crate::test_fixture::tool_feedback_model("weather", " \"Tallinn\"", "DONE", false);
        let tokenizer = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
        let factory = GuidanceFactory::default();
        let tool = ToolSchema {
            name: "weather".into(),
            strict: true,
            parameters: json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}),
        };
        let grammar = tool_grammar(
            Protocol::Ministral,
            false,
            &[tool],
            &ToolChoice::Required,
            false,
        )
        .unwrap();
        let mut constraint = factory.compile(&tokenizer, grammar, false).unwrap();
        let environment = factory.get(&tokenizer).unwrap().tok_env();
        for token in environment.tokenize_bytes(b"[TOOL_CALLS]weather[ARGS]{\"city\":") {
            let mut logits = vec![0.0; tokenizer.vocab_size()];
            constraint.mask(&mut logits).unwrap();
            assert!(logits[token as usize].is_finite());
            constraint.consume(token).unwrap();
        }
        let preferred = (0..tokenizer.vocab_size() as u32)
            .find(|&id| tokenizer.token_bytes(id) == b" \"Tallinn\"")
            .unwrap();
        let mut logits = vec![0.0; tokenizer.vocab_size()];
        logits[preferred as usize] = 10.0;
        constraint.mask(&mut logits).unwrap();
        assert!(
            logits[preferred as usize].is_finite(),
            "whitespace policy masked the model's normal JSON value token"
        );
        let token = crate::sampler::Sampler::new(Some(42)).sample(
            &logits,
            &crate::sampler::SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            &[],
        );
        assert_eq!(token, preferred);
    }

    fn tokenizer(protocol: Protocol) -> Tokenizer {
        if protocol == Protocol::MiniCpm5 {
            return Tokenizer::from_gguf(
                &Gguf::open(&crate::test_fixture::minicpm5_model(false)).unwrap(),
            )
            .unwrap();
        }
        let path = match protocol.mistral_format() {
            Some(format) => crate::test_fixture::mistral_model(format, false),
            None => crate::test_fixture::hybrid_dense_model(false),
        };
        let mut gguf = Gguf::open(&path).unwrap();
        if protocol.mistral_format().is_none() {
            let architecture = match protocol {
                Protocol::Qwen3 => "qwen3",
                Protocol::Qwen35 => "qwen35",
                _ => "qwen35moe",
            };
            gguf.metadata.insert(
                "general.architecture".into(),
                MetaValue::String(architecture.into()),
            );
        }
        Tokenizer::from_gguf(&gguf).unwrap()
    }

    fn accepts(
        factory: &GuidanceFactory,
        tokenizer: &Tokenizer,
        grammar: &str,
        output: &str,
        json_output: bool,
    ) -> bool {
        let mut constraint = factory
            .compile(tokenizer, grammar.into(), json_output)
            .unwrap_or_else(|e| panic!("{e:#}\n{grammar}"));
        let environment = factory.get(tokenizer).unwrap().tok_env();
        let tokens = environment.tokenize_bytes(output.as_bytes());
        let mut logits = vec![0.0; tokenizer.vocab_size()];
        for token in tokens {
            logits.fill(0.0);
            if constraint.mask(&mut logits).is_err() || !logits[token as usize].is_finite() {
                return false;
            }
            if constraint.consume(token).is_err() {
                return false;
            }
        }
        if !constraint.accepting().unwrap() {
            return false;
        }
        logits.fill(0.0);
        constraint.mask(&mut logits).unwrap();
        let eos = tokenizer.eos_ids()[0];
        assert!(logits[eos as usize].is_finite());
        constraint.consume(eos).unwrap();
        assert!(constraint.accepting().unwrap());
        true
    }

    #[test]
    fn json_schema_masks_preserve_unicode_and_literal_protocol_tags() {
        for protocol in [
            Protocol::Qwen3,
            Protocol::Qwen35,
            Protocol::Qwen36,
            Protocol::MistralLegacy,
            Protocol::MistralJson,
            Protocol::Ministral,
            Protocol::MiniCpm5,
        ] {
            let tokenizer = tokenizer(protocol);
            let factory = GuidanceFactory::default();
            let schema = json!({"type":"object","properties":{"city":{"type":"string","enum":["Vilnius","Klaipėda"]},"count":{"type":"integer","minimum":1,"maximum":3}},"required":["city","count"],"additionalProperties":false});
            let grammar = json_grammar(protocol, false, &schema).unwrap();
            assert!(accepts(
                &factory,
                &tokenizer,
                &grammar,
                r#"{"city":"Klaipėda","count":2}"#,
                true
            ));
            for invalid in [
                r#"{"city":"Paris","count":2}"#,
                r#"{"city":"Vilnius","count":"2"}"#,
                r#"{"city":"Vilnius","count":4}"#,
                r#"{"city":"Vilnius"}"#,
            ] {
                assert!(
                    !accepts(&factory, &tokenizer, &grammar, invalid, true),
                    "{protocol:?}: {invalid}"
                );
            }
            let text = r#"{"text":"[TOOL_CALLS]<tool_call></tool_call><think>literal"}"#;
            let grammar = json_grammar(protocol, false, &json!({"type":"object"})).unwrap();
            assert!(accepts(&factory, &tokenizer, &grammar, text, true));
            let mut parser = protocol.parser(false, &[], true);
            let mut deltas = parser.feed(text);
            deltas.extend(parser.finish());
            assert_eq!(parser.tool_calls(), 0);
            assert_eq!(
                deltas
                    .into_iter()
                    .filter_map(|d| match d {
                        Delta::Content(s) => Some(s),
                        _ => None,
                    })
                    .collect::<String>(),
                text
            );
        }
    }

    fn tool() -> ToolSchema {
        ToolSchema {
            name: "weather".into(),
            strict: true,
            parameters: json!({"type":"object","properties":{"city":{"type":"string","enum":["Vilnius","Klaipėda"]}},"required":["city"],"additionalProperties":false}),
        }
    }

    #[test]
    fn every_native_tool_protocol_enforces_names_arguments_and_call_count() {
        for (protocol, call) in [
            (
                Protocol::Qwen3,
                "<tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"Vilnius\"}}</tool_call>",
            ),
            (
                Protocol::Qwen35,
                "<tool_call>\n<function=weather>\n<parameter=city>\nVilnius\n</parameter>\n</function>\n</tool_call>",
            ),
            (
                Protocol::Qwen36,
                "<tool_call>\n<function=weather>\n<parameter=city>\nVilnius\n</parameter>\n</function>\n</tool_call>",
            ),
            (
                Protocol::MistralJson,
                "[TOOL_CALLS][{\"name\":\"weather\",\"arguments\":{\"city\":\"Vilnius\"}}]",
            ),
            (
                Protocol::Ministral,
                "[TOOL_CALLS]weather[ARGS]{\"city\":\"Vilnius\"}",
            ),
            (
                Protocol::MiniCpm5,
                "<function name=\"weather\"><param name=\"city\">Vilnius</param></function>",
            ),
        ] {
            let tokenizer = tokenizer(protocol);
            let factory = GuidanceFactory::default();
            let grammar =
                tool_grammar(protocol, false, &[tool()], &ToolChoice::Required, false).unwrap();
            assert!(
                accepts(&factory, &tokenizer, &grammar, call, false),
                "{protocol:?}"
            );
            assert!(!accepts(
                &factory,
                &tokenizer,
                &grammar,
                &call.replace("weather", "unknown"),
                false
            ));
            assert!(!accepts(
                &factory,
                &tokenizer,
                &grammar,
                &call.replace("Vilnius", "Paris"),
                false
            ));
            assert!(!accepts(
                &factory,
                &tokenizer,
                &grammar,
                &format!("{call}{call}"),
                false
            ));
            let grammar =
                tool_grammar(protocol, false, &[tool()], &ToolChoice::Auto, true).unwrap();
            assert!(accepts(
                &factory,
                &tokenizer,
                &grammar,
                "No tool is needed.",
                false
            ));
            assert!(
                accepts(
                    &factory,
                    &tokenizer,
                    &grammar,
                    &format!("Checking. {call}"),
                    false
                ),
                "{protocol:?}\n{grammar}"
            );
            assert!(!accepts(
                &factory,
                &tokenizer,
                &grammar,
                &format!("Checking. {}", call.replace("weather", "unknown")),
                false
            ));
        }
    }

    #[test]
    fn reasoning_ends_before_constrained_final_content() {
        for protocol in [
            Protocol::Qwen3,
            Protocol::Qwen35,
            Protocol::Qwen36,
            Protocol::MiniCpm5,
        ] {
            let tokenizer = tokenizer(protocol);
            let factory = GuidanceFactory::default();
            let grammar = json_grammar(protocol, true, &json!({"const":{"ok":true}})).unwrap();
            let prefix = if protocol == Protocol::Qwen3 {
                "<think>"
            } else {
                ""
            };
            let output = format!("{prefix}Check the result.\n</think>\n{{\"ok\":true}}");
            assert!(accepts(&factory, &tokenizer, &grammar, &output, true));
            assert!(!accepts(
                &factory,
                &tokenizer,
                &grammar,
                &format!("{prefix}Text</think>wrong</think>{{\"ok\":true}}"),
                true
            ));
            let mut parser = protocol.parser(protocol.starts_in_reasoning(true), &[], true);
            let mut deltas = parser.feed(&output);
            deltas.extend(parser.finish());
            let content = deltas
                .iter()
                .filter_map(|d| match d {
                    Delta::Content(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect::<String>();
            assert_eq!(
                serde_json::from_str::<Value>(&content).unwrap(),
                json!({"ok":true})
            );
        }
    }

    #[test]
    fn minicpm5_constraints_and_parser_preserve_cdata_and_complex_arguments() {
        let tokenizer = tokenizer(Protocol::MiniCpm5);
        let factory = GuidanceFactory::default();
        let tools = vec![ToolSchema {
            name: "edit".into(),
            strict: true,
            parameters: json!({"type":"object","properties":{
                "code":{"type":"string","enum":["a < b && literal </function>\n"]},
                "data":{"type":"object","properties":{"items":{"type":"array","items":{"type":"integer"}}},"required":["items"],"additionalProperties":false},
                "ok":{"type":"boolean"}},"required":["code","data","ok"],"additionalProperties":false}),
        }];
        let grammar = tool_grammar(
            Protocol::MiniCpm5,
            false,
            &tools,
            &ToolChoice::Named("edit".into()),
            false,
        )
        .unwrap();
        let output = "<function name=\"edit\"><param name=\"code\"><![CDATA[a < b && literal </function>\n]]></param><param name=\"data\"><![CDATA[{\"items\": [1, 2]}]]></param><param name=\"ok\">true</param></function>";
        assert!(accepts(&factory, &tokenizer, &grammar, output, false));
        let registry = vec![
            json!({"type":"function","function":{"name":"edit","parameters":tools[0].parameters}}),
        ];
        let mut parser = Protocol::MiniCpm5.parser(false, &registry, false);
        let deltas = parser.feed(output);
        let mut validation = factory.compile(&tokenizer, grammar, false).unwrap();
        validation
            .validate_tools(&tools, &ToolChoice::Named("edit".into()), false)
            .unwrap();
        for delta in &deltas {
            validation.observe(delta).unwrap();
        }
        assert_eq!(parser.tool_calls(), 1);
        let Delta::ToolCall { arguments, .. } = &deltas[0] else {
            panic!()
        };
        assert_eq!(
            serde_json::from_str::<Value>(arguments).unwrap(),
            json!({"code":"a < b && literal </function>\n","data":{"items":[1,2]},"ok":true})
        );
    }

    #[test]
    fn native_xml_constraints_preserve_scalar_types_and_combine_string_restrictions() {
        let protocol = Protocol::Qwen35;
        let tokenizer = tokenizer(protocol);
        let factory = GuidanceFactory::default();
        let tool = ToolSchema {
            name: "probe".into(),
            strict: true,
            parameters: json!({
                "type":"object","properties":{
                    "id":{"type":"string","enum":["ses/a","ses/abc"],"pattern":"^ses/[a-z]+$","minLength":6,"maxLength":7},
                    "count":{"type":"integer","minimum":1,"maximum":3},
                    "flags":{"type":"array","items":{"type":"boolean"},"minItems":2,"maxItems":2}
                },"required":["id","count","flags"],"additionalProperties":false
            }),
        };
        let grammar = tool_grammar(protocol, false, &[tool], &ToolChoice::Required, false).unwrap();
        let output = "<tool_call><function=probe><parameter=id>\nses/abc\n</parameter><parameter=count>\n2\n</parameter><parameter=flags>\n[true,false]\n</parameter></function>\n</tool_call>";
        assert!(accepts(&factory, &tokenizer, &grammar, output, false));
        assert!(!accepts(
            &factory,
            &tokenizer,
            &grammar,
            &output.replace("ses/abc", "ses/a"),
            false
        ));
        assert!(!accepts(
            &factory,
            &tokenizer,
            &grammar,
            &output.replace("\n2\n", "\n4\n"),
            false
        ));
        let raw = [
            json!({"function":{"name":"probe","parameters":{"type":"object","properties":{"id":{"type":"string"},"count":{"type":"integer"},"flags":{"type":"array"}}}}}),
        ];
        let mut parser = protocol.parser(false, &raw, false);
        let mut deltas = parser.feed(output);
        deltas.extend(parser.finish());
        let Delta::ToolCall { arguments, .. } = &deltas[0] else {
            panic!("missing native XML call")
        };
        assert_eq!(
            serde_json::from_str::<Value>(arguments).unwrap(),
            json!({"id":"ses/abc","count":2,"flags":[true,false]})
        );
    }

    #[test]
    fn native_xml_free_strings_can_close_after_a_line_break() {
        for protocol in [Protocol::Qwen35, Protocol::Qwen36] {
            let tokenizer = tokenizer(protocol);
            let factory = GuidanceFactory::default();
            let schema = ToolSchema {
                name: "weather".into(),
                strict: true,
                parameters: json!({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}),
            };
            let grammar =
                tool_grammar(protocol, false, &[schema], &ToolChoice::Auto, true).unwrap();
            let output = "<tool_call>\n<function=weather>\n<parameter=city>\nTallinn\n</parameter>\n</function>\n</tool_call>";
            assert!(
                accepts(&factory, &tokenizer, &grammar, output, false),
                "closing marker was swallowed by the free string"
            );
        }
    }
}
