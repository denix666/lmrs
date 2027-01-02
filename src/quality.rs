//! Versioned, deterministic task suites. Tool results are simulated, never executed.
use crate::chat::Message;
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::HashSet, io::Read, path::Path};

pub const SUITE_VERSION: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

pub fn fingerprint(path: &Path) -> Result<Artifact> {
    let path = path.canonicalize()?;
    let mut file = std::fs::File::open(&path)?;
    let before = file.metadata()?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    let after = file.metadata()?;
    ensure!(
        before.len() == after.len() && before.modified()? == after.modified()?,
        "model changed while computing its fingerprint"
    );
    Ok(Artifact {
        path: path.to_str().context("model path is not UTF-8")?.into(),
        bytes: after.len(),
        sha256: digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
    })
}

pub fn load_suite(path: &Path) -> Result<Vec<Case>> {
    ensure!(
        path.metadata()?.len() <= 64 * 1024,
        "custom quality suite exceeds 64 KiB"
    );
    let cases = serde_json::from_slice::<Vec<Case>>(&std::fs::read(path)?)?;
    validate(&cases)?;
    Ok(cases)
}

pub fn suite_fingerprint(cases: &[Case]) -> Result<String> {
    Ok(Sha256::digest(serde_json::to_vec(cases)?)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

pub fn dependency_fingerprint() -> String {
    Sha256::digest(include_bytes!("../Cargo.lock"))
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// JSON numeric values may have different lexical representations. Keep large
/// integer comparisons exact instead of rounding both operands through f64.
pub fn json_equivalent(actual: &Value, expected: &Value) -> bool {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            if a == b {
                return true;
            }
            let integral_float = |integer: &serde_json::Number, float: f64| {
                if !float.is_finite() || float.fract() != 0.0 {
                    return false;
                }
                if let Some(value) = integer.as_i64() {
                    float >= -9_223_372_036_854_775_808.0
                        && float < 9_223_372_036_854_775_808.0
                        && float as i64 == value
                } else if let Some(value) = integer.as_u64() {
                    float >= 0.0 && float < 18_446_744_073_709_551_616.0 && float as u64 == value
                } else {
                    false
                }
            };
            if a.is_f64() && !b.is_f64() {
                integral_float(b, a.as_f64().unwrap())
            } else if b.is_f64() && !a.is_f64() {
                integral_float(a, b.as_f64().unwrap())
            } else {
                false
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| json_equivalent(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .all(|(key, a)| b.get(key).is_some_and(|b| json_equivalent(a, b)))
        }
        _ => actual == expected,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Profile {
    #[default]
    Balanced,
    Text,
    Coding,
    Agent,
    Extraction,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Partition {
    #[default]
    Tuning,
    Validation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Expected {
    Text(String),
    Json(Value),
    Tool { name: String, arguments: Value },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FollowUp {
    /// Result returned to the previous matching tool call.
    pub tool_result: Value,
    #[serde(default)]
    pub user_update: Option<String>,
    #[serde(default)]
    pub tools: Vec<Value>,
    #[serde(default)]
    pub schema: Option<Value>,
    pub expected: Expected,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub name: String,
    pub prompt: String,
    #[serde(default)]
    pub history: Vec<Message>,
    #[serde(default)]
    pub tools: Vec<Value>,
    #[serde(default)]
    pub schema: Option<Value>,
    pub expected: Expected,
    #[serde(default)]
    pub follow_ups: Vec<FollowUp>,
}

impl Case {
    pub fn simple(name: &str, prompt: &str, expected: Expected) -> Self {
        Self {
            name: name.into(),
            prompt: prompt.into(),
            history: Vec::new(),
            tools: Vec::new(),
            schema: None,
            expected,
            follow_ups: Vec::new(),
        }
    }
    pub fn messages(&self) -> Vec<Message> {
        let mut messages = self.history.clone();
        messages.push(
            serde_json::from_value(json!({"role":"user","content":self.prompt}))
                .expect("built-in message"),
        );
        messages
    }
    pub fn follow_up_case(&self, index: usize, messages: Vec<Message>) -> Self {
        let step = &self.follow_ups[index];
        Self {
            name: format!("{}:step{}", self.name, index + 2),
            prompt: String::new(),
            history: messages,
            tools: step.tools.clone(),
            schema: step.schema.clone(),
            expected: step.expected.clone(),
            follow_ups: Vec::new(),
        }
    }
}

pub fn validate(cases: &[Case]) -> Result<()> {
    ensure!(
        !cases.is_empty() && cases.len() <= 16,
        "quality suite must contain 1..16 cases"
    );
    let mut names = HashSet::new();
    for case in cases {
        ensure!(
            !case.name.is_empty() && case.name.len() <= 128 && names.insert(&case.name),
            "invalid or duplicate quality case name"
        );
        ensure!(
            case.follow_ups.len() <= 3,
            "quality case supports at most three follow-up rounds"
        );
        crate::constraints::validate_tools(&case.tools)?;
        validate_expected(&case.expected, &case.tools)?;
        ensure!(
            case.schema.is_none() || case.tools.is_empty(),
            "a structured final answer must not advertise tools"
        );
        let mut expected = &case.expected;
        for follow in &case.follow_ups {
            ensure!(
                matches!(expected, Expected::Tool { .. }),
                "a follow-up must supply a result for an expected tool call"
            );
            crate::constraints::validate_tools(&follow.tools)?;
            validate_expected(&follow.expected, &follow.tools)?;
            ensure!(
                follow.schema.is_none() || follow.tools.is_empty(),
                "a structured follow-up answer must not advertise tools"
            );
            expected = &follow.expected;
        }
    }
    Ok(())
}

fn validate_expected(expected: &Expected, tools: &[Value]) -> Result<()> {
    if let Expected::Tool { name, arguments } = expected {
        ensure!(
            arguments.is_object(),
            "expected tool arguments must be an object"
        );
        ensure!(
            tools.iter().any(|tool| tool
                .get("function")
                .unwrap_or(tool)
                .get("name")
                .and_then(Value::as_str)
                == Some(name)),
            "expected tool is not advertised by this case"
        );
    }
    Ok(())
}

fn text(name: &str, prompt: &str, expected: &str) -> Case {
    Case::simple(name, prompt, Expected::Text(expected.into()))
}

fn json_case(name: &str, prompt: &str, expected: Value) -> Case {
    Case::simple(name, prompt, Expected::Json(expected))
}

fn tools() -> Vec<Value> {
    vec![
        json!({"type":"function","function":{"name":"get_weather","description":"Get current weather in a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}),
        json!({"type":"function","function":{"name":"get_disk_space","description":"Check free disk space at a path.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}),
        json!({"type":"function","function":{"name":"plan_tasks","description":"Record ordered coding steps.","parameters":{"type":"object","properties":{"steps":{"type":"array","items":{"type":"string","enum":["create_project","implement_game","build_game"]}}},"required":["steps"],"additionalProperties":false}}}),
        json!({"type":"function","function":{"name":"write_file","description":"Write a text file.","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"],"additionalProperties":false}}}),
    ]
}

fn selection(city: &str, name: &str) -> Case {
    let mut case = Case::simple(
        name,
        &format!("What's the current weather in {city}?"),
        Expected::Tool {
            name: "get_weather".into(),
            arguments: json!({"city":city}),
        },
    );
    case.tools = tools();
    case
}

fn discovery(validation: bool) -> Case {
    let service = if validation { "pipeline" } else { "builds" };
    let names = if validation {
        ["deploy-beta", "test-api"]
    } else {
        ["compile-app", "lint-ui"]
    };
    let discover = json!({"type":"function","function":{"name":"discover_tools","description":"Discover the callable methods for a service.","parameters":{"type":"object","properties":{"service":{"type":"string"}},"required":["service"],"additionalProperties":false}}});
    let list = json!({"type":"function","function":{"name":"list_failures","description":"List the most recent failed jobs.","parameters":{"type":"object","properties":{"limit":{"type":"integer","minimum":1,"maximum":10}},"required":["limit"],"additionalProperties":false}}});
    let mut case = Case::simple(
        if validation {
            "discovery_holdout"
        } else {
            "tool_discovery"
        },
        &format!(
            "Find the two most recent failed jobs in the {service} service. Discover its tools first. After fetching the jobs, reply only with a JSON array of their names, in the returned order."
        ),
        Expected::Tool {
            name: "discover_tools".into(),
            arguments: json!({"service":service}),
        },
    );
    case.tools = vec![discover];
    case.follow_ups = vec![
        FollowUp { tool_result:json!({"methods":[list.clone()]}), user_update:Some("The tool registry has been updated: list_failures is now available. Use it to fetch two jobs.".into()), tools:vec![list], schema:None,
            expected:Expected::Tool { name:"list_failures".into(), arguments:json!({"limit":2}) } },
        FollowUp { tool_result:json!({"jobs":[{"name":names[0],"result":"FAILURE"},{"name":names[1],"result":"FAILURE"}]}), user_update:None, tools:Vec::new(),
            schema:Some(json!({"type":"array","items":{"type":"string"},"minItems":2,"maxItems":2})), expected:Expected::Json(json!(names)) },
    ];
    case
}

fn recovery(validation: bool) -> Case {
    let city = if validation { "Tallinn" } else { "Riga" };
    let mut case = selection(
        city,
        if validation {
            "tool_recovery_holdout"
        } else {
            "tool_recovery"
        },
    );
    case.history = serde_json::from_value(json!([
        {"role":"user","content":format!("Get the current weather in {city}.")},
        {"role":"assistant","tool_calls":[{"id":"prior0001","type":"function","function":{"name":"weather_server","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"prior0001","content":"No tool named weather_server is available. Use a function from the current tool registry."}
    ])).unwrap();
    case.prompt =
        format!("Correct the failed call. Call the available weather function for {city}.");
    case
}

pub fn suite(profile: Profile, partition: Partition, supports_tools: bool) -> Vec<Case> {
    let validation = partition == Partition::Validation;
    if validation {
        return match profile {
            Profile::Agent if supports_tools => vec![recovery(true), discovery(true)],
            Profile::Coding => vec![
                text(
                    "code_sum_holdout",
                    "In Rust, what integer does (1..=4).sum::<i32>() evaluate to? Reply with the number only.",
                    "10",
                ),
                text(
                    "code_index_holdout",
                    "A Rust Vec contains [5, 8, 13, 21]. What does v[2] evaluate to? Reply with the number only.",
                    "13",
                ),
            ],
            Profile::Extraction => extraction_cases(true),
            _ => {
                let mut cases = vec![
                    text(
                        "arithmetic_holdout",
                        "What is 23 + 18? Reply with the number only.",
                        "41",
                    ),
                    json_case(
                        "json_holdout",
                        "Return only a JSON object: enabled is false and retries is 2. No Markdown.",
                        json!({"enabled":false,"retries":2}),
                    ),
                ];
                if profile == Profile::Balanced && supports_tools {
                    cases.push(recovery(true));
                }
                cases
            }
        };
    }
    match profile {
        Profile::Text => vec![
            text(
                "arithmetic",
                "What is 17 + 25? Reply with the number only.",
                "42",
            ),
            text(
                "reading",
                "Record A: owner Mira. Record B: owner Leon. Who owns record B? Reply with the name only.",
                "Leon",
            ),
            text(
                "instruction",
                "Reply with exactly this word in uppercase: amber",
                "AMBER",
            ),
            text(
                "classification",
                "A job has status FAILURE. Classify it as PASS or FAIL. Reply with one label only.",
                "FAIL",
            ),
        ],
        Profile::Coding => vec![
            text(
                "code_range",
                "In Rust, what integer does (0..4).sum::<i32>() evaluate to? Reply with the number only.",
                "6",
            ),
            text(
                "code_branch",
                "In Rust: let x = 3; let y = if x > 2 { 7 } else { 9 }; What is y? Reply with the number only.",
                "7",
            ),
            text(
                "code_boundary",
                "A Rust Vec has length 4. What is the largest valid index? Reply with the number only.",
                "3",
            ),
            json_case(
                "code_filter",
                "What values does Rust [1,2,3,4].into_iter().filter(|x| x % 2 == 0).collect::<Vec<_>>() contain? Reply only with a JSON array.",
                json!([2, 4]),
            ),
        ],
        Profile::Extraction => extraction_cases(false),
        Profile::Agent if supports_tools => vec![
            selection("Vilnius", "tool_selection"),
            recovery(false),
            discovery(false),
        ],
        Profile::Agent => suite(Profile::Text, partition, false),
        Profile::Balanced => {
            let mut cases = vec![
                text(
                    "arithmetic",
                    "What is 17 + 25? Reply with the number only.",
                    "42",
                ),
                json_case(
                    "json",
                    "Return exactly one JSON object with keys ok and count. Set ok to true and count to 3. Do not add Markdown or explanations.",
                    json!({"ok":true,"count":3}),
                ),
            ];
            if supports_tools {
                cases.push(selection("Vilnius", "tool_selection"));
                let mut case = Case::simple(
                    "agent_plan",
                    "Create a Rust Snake game using macroquad. First call plan_tasks with these steps in this order: create_project, implement_game, build_game. Only make that tool call on this turn; do not write files yet.",
                    Expected::Tool {
                        name: "plan_tasks".into(),
                        arguments: json!({"steps":["create_project","implement_game","build_game"]}),
                    },
                );
                case.tools = tools();
                cases.push(case);
            }
            cases
        }
    }
}

fn extraction_cases(validation: bool) -> Vec<Case> {
    let (name, count) = if validation { ("Lina", 5) } else { ("Mira", 3) };
    let mut record = json_case(
        if validation {
            "record_holdout"
        } else {
            "record"
        },
        &format!(
            "Extract only name and count as JSON from this record: name={name}; count={count}; ignored=blue."
        ),
        json!({"name":name,"count":count}),
    );
    record.schema = Some(
        json!({"type":"object","properties":{"name":{"type":"string"},"count":{"type":"integer"}},"required":["name","count"],"additionalProperties":false}),
    );
    let mut flags = json_case(
        if validation {
            "boolean_holdout"
        } else {
            "boolean"
        },
        "Record: enabled=no; retries=2. Return JSON with enabled as a boolean and retries as an integer.",
        json!({"enabled":false,"retries":2}),
    );
    if validation {
        flags.prompt = "Record: enabled=yes; retries=4. Return JSON with enabled as a boolean and retries as an integer.".into();
        flags.expected = Expected::Json(json!({"enabled":true,"retries":4}));
    }
    flags.schema = Some(
        json!({"type":"object","properties":{"enabled":{"type":"boolean"},"retries":{"type":"integer"}},"required":["enabled","retries"],"additionalProperties":false}),
    );
    vec![record, flags]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_scores_ignore_number_spelling_without_losing_integer_precision() {
        assert!(json_equivalent(&json!({"count":3.0}), &json!({"count":3})));
        assert!(json_equivalent(&json!(-0.0), &json!(0)));
        assert!(!json_equivalent(
            &json!(9_007_199_254_740_992.0),
            &json!(9_007_199_254_740_993u64)
        ));
        assert!(!json_equivalent(
            &json!(18_446_744_073_709_551_616.0),
            &json!(u64::MAX)
        ));
        assert!(!json_equivalent(&json!(true), &json!(1)));
        assert!(!json_equivalent(&json!([1, 2]), &json!([2, 1])));
    }
    #[test]
    fn profiles_have_disjoint_validation_cases_and_bounded_simulated_steps() {
        for profile in [
            Profile::Balanced,
            Profile::Text,
            Profile::Coding,
            Profile::Agent,
            Profile::Extraction,
        ] {
            for supports_tools in [false, true] {
                let tuning = suite(profile, Partition::Tuning, supports_tools);
                let validation = suite(profile, Partition::Validation, supports_tools);
                validate(&tuning).unwrap();
                validate(&validation).unwrap();
                assert!(tuning.iter().all(|a| {
                    validation
                        .iter()
                        .all(|b| a.name != b.name && a.prompt != b.prompt)
                }));
                if !supports_tools {
                    assert!(tuning.iter().all(|case| case.tools.is_empty()));
                }
            }
        }
    }
}
