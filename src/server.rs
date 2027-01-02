//! OpenAI-compatible HTTP server (axum) backed by the local inference engine.

use crate::chat::{self, FunctionCall, Message};
use crate::engine::{EngineHandle, GenerationRequest, StreamEvent};
use crate::parser::Delta;
use crate::sampler::SamplingParams;
use anyhow::{Context, Result};
use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::stream;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

#[derive(Clone)]
struct AppState {
    engine: Arc<EngineHandle>,
    enable_thinking: bool,
    temperature: f64,
    created: u64,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    messages: Vec<Message>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    seed: Option<i64>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    #[serde(default)]
    n: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct ChatTemplateKwargs {
    #[serde(default)]
    preserve_thinking: Option<bool>,
    #[serde(default)]
    enable_thinking: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum StopField {
    One(String),
    Many(Vec<String>),
}

impl StopField {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopField::One(s) => vec![s],
            StopField::Many(v) => v,
        }
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn completion_id() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("chatcmpl-{:x}{:04x}", nanos, n & 0xFFFF)
}

fn error_response(
    status: StatusCode,
    message: impl Into<String>,
    kind: &str,
    code: Option<&str>,
) -> Response {
    (status, Json(chat::error_body(&message.into(), kind, code))).into_response()
}

pub async fn run_server(
    engine: EngineHandle,
    listener: tokio::net::TcpListener,
    enable_thinking: bool,
    temperature: f64,
) -> Result<()> {
    let address = listener
        .local_addr()
        .context("failed to query listener address")?;
    let actual_port = address.port();
    let info = engine.info.clone();
    let state = AppState {
        engine: Arc::new(engine),
        enable_thinking,
        temperature,
        created: unix_now(),
    };
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .layer(axum::extract::DefaultBodyLimit::max(
            info.max_ctx
                .saturating_mul(128)
                .clamp(2 * 1024 * 1024, 256 * 1024 * 1024),
        ))
        .with_state(state);

    let display_host = if address.is_ipv6() {
        format!("[{}]", address.ip())
    } else {
        address.ip().to_string()
    };
    eprintln!("lmrs server listening on http://{display_host}:{actual_port}/v1");
    eprintln!(
        "  model: {} (context {}, {} parallel slot(s))",
        info.model_id, info.max_ctx, info.slots
    );
    eprintln!(
        "  OpenAI-compatible endpoint: POST http://{display_host}:{actual_port}/v1/chat/completions"
    );
    eprintln!("  models endpoint: GET http://{display_host}:{actual_port}/v1/models");
    eprintln!("  default temperature: {temperature}");

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server error")?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    eprintln!("\nlmrs shutting down");
}

async fn health(State(state): State<AppState>) -> Json<Value> {
    let info = &state.engine.info;
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "backend": info.backend,
        "device": info.device,
        "model": info.model_id,
        "n_ctx": info.max_ctx,
        "slots": info.slots,
        "rope": info.rope,
        "memory": info.memory,
        "architecture":info.architecture,
        "default_temperature":state.temperature,
    }))
}

async fn list_models(State(state): State<AppState>) -> Json<Value> {
    let info = &state.engine.info;
    Json(json!({
        "object": "list",
        "data": [{
            "id": info.model_id,
            "object": "model",
            "created": state.created,
            "owned_by": "lmrs",
            "context_length": info.max_ctx,
            "model_context_length": info.rope.model_context,
        }],
    }))
}

async fn chat_completions(
    State(state): State<AppState>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let Json(req) = match payload {
        Ok(p) => p,
        Err(err) => {
            let status = if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
                StatusCode::PAYLOAD_TOO_LARGE
            } else {
                StatusCode::BAD_REQUEST
            };
            return error_response(
                status,
                format!("invalid request body: {err}"),
                "invalid_request_error",
                Some("invalid_json"),
            );
        }
    };
    let info = state.engine.info.clone();
    let temperature = req.temperature.unwrap_or(state.temperature);
    if !crate::sampler::valid_temperature(temperature) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "temperature must be finite and between 0 and 2",
            "invalid_request_error",
            Some("invalid_temperature"),
        );
    }

    if req.messages.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "messages must contain at least one message",
            "invalid_request_error",
            Some("invalid_messages"),
        );
    }
    if let Some(n) = req.n {
        if n != 1 {
            return error_response(
                StatusCode::BAD_REQUEST,
                format!("only n=1 is supported (got n={n})"),
                "invalid_request_error",
                Some("unsupported_parameter"),
            );
        }
    }
    if req.max_tokens == Some(0) || req.max_completion_tokens == Some(0) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "max_tokens must be at least 1",
            "invalid_request_error",
            Some("invalid_max_tokens"),
        );
    }

    let enable_thinking = req
        .enable_thinking
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.enable_thinking)
        })
        .unwrap_or(state.enable_thinking);

    let tool_choice_is_none = req
        .tool_choice
        .as_ref()
        .and_then(|v| v.as_str())
        .map(|s| s == "none")
        .unwrap_or(false);
    let tools = if tool_choice_is_none {
        None
    } else {
        req.tools.as_deref().filter(|t| !t.is_empty())
    };

    if req.messages.iter().any(|m|matches!(&m.content,Some(chat::MessageContent::Parts(parts)) if parts.iter().any(|p|p.kind!="text" && !p.kind.is_empty()))) {
        return error_response(StatusCode::BAD_REQUEST,"this engine currently accepts text content only","invalid_request_error",Some("unsupported_content_type"));
    }
    let hybrid = matches!(info.architecture.as_str(), "qwen35" | "qwen35moe");
    let (prompt, turn_prefix_bytes) = if let Some(format) = state.engine.tokenizer.mistral_format()
    {
        match crate::mistral::render(format, &req.messages, tools) {
            Ok(text) => (text, None),
            Err(error) => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    error.to_string(),
                    "invalid_request_error",
                    Some("invalid_messages"),
                );
            }
        }
    } else if hybrid {
        let preserve = req
            .chat_template_kwargs
            .as_ref()
            .and_then(|k| k.preserve_thinking)
            .unwrap_or(false)
            && info.architecture == "qwen35moe";
        match chat::render_qwen35(&req.messages, tools, enable_thinking, preserve) {
            Ok(prompt) => (prompt.text, Some(prompt.turn_prefix_bytes)),
            Err(error) => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    error.to_string(),
                    "invalid_request_error",
                    Some("invalid_messages"),
                );
            }
        }
    } else {
        (
            chat::render_prompt(&req.messages, tools, enable_thinking),
            None,
        )
    };
    let prompt_tokens = state.engine.tokenizer.encode(&prompt);
    let turn_checkpoint = turn_prefix_bytes
        .map(|end| {
            // BPE can merge across a text boundary: retain only verified common tokens.
            state
                .engine
                .tokenizer
                .encode(&prompt[..end])
                .iter()
                .zip(&prompt_tokens)
                .take_while(|(a, b)| a == b)
                .count()
        })
        .filter(|&position| position > 0 && position < prompt_tokens.len());
    if prompt_tokens.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "rendered prompt produced no tokens",
            "invalid_request_error",
            Some("empty_prompt"),
        );
    }
    if prompt_tokens.len() >= info.max_ctx {
        return error_response(
            StatusCode::BAD_REQUEST,
            format!(
                "This model's maximum context length is {} tokens. However, your request resulted in {} tokens (prompt). Please reduce the length of the messages.",
                info.max_ctx,
                prompt_tokens.len()
            ),
            "invalid_request_error",
            Some("context_length_exceeded"),
        );
    }

    let requested_max = req.max_completion_tokens.or(req.max_tokens);
    // Clamp without adding client-supplied lengths, which may overflow usize.
    let max_tokens = requested_max
        .unwrap_or(info.max_ctx)
        .min(info.max_ctx - prompt_tokens.len());

    let stop = req
        .stop
        .clone()
        .map(StopField::into_vec)
        .unwrap_or_default();
    let sampling = SamplingParams {
        temperature: temperature as f32,
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0).max(0.01),
        seed: req.seed.map(|s| s as u64),
    };

    let stream_flag = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);
    let response_model = req.model.clone().unwrap_or_else(|| info.model_id.clone());
    let id = completion_id();
    let created = unix_now();
    let prompt_len = prompt_tokens.len();

    eprintln!(
        "[chat] id={} model={} messages={} prompt_tokens={} max_tokens={} stream={} thinking={} temp={:.2} top_p={:.2} top_k={} tools={} turn_checkpoint={:?}",
        id,
        response_model,
        req.messages.len(),
        prompt_len,
        max_tokens,
        stream_flag,
        enable_thinking,
        sampling.temperature,
        sampling.top_p,
        sampling.top_k,
        tools.map(|t| t.len()).unwrap_or(0),
        turn_checkpoint,
    );

    let (events_tx, events_rx) = unbounded_channel::<StreamEvent>();
    let gen_req = GenerationRequest {
        initial_reasoning: hybrid && enable_thinking,
        tool_schemas: tools.unwrap_or_default().to_vec(),
        prior_tool_call_ids: req
            .messages
            .iter()
            .flat_map(|message| {
                message
                    .tool_calls
                    .iter()
                    .flatten()
                    .filter_map(|call| call.id.clone())
                    .chain(message.tool_call_id.clone())
            })
            .collect(),
        id: id.clone(),
        prompt_tokens,
        turn_checkpoint,
        max_tokens,
        sampling,
        stop,
        events: events_tx,
    };
    if let Err(err) = state.engine.submit(gen_req).await {
        let _ = err;
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "inference engine is not accepting requests",
            "server_error",
            Some("engine_unavailable"),
        );
    }

    if stream_flag {
        let sse = SseState::new(events_rx, id, response_model, created, include_usage);
        let body_stream = stream::unfold(sse, |mut st| async move {
            st.next_bytes(Duration::from_secs(10))
                .await
                .map(|bytes| (Ok::<Bytes, Infallible>(bytes), st))
        });
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(header::CACHE_CONTROL, "no-cache")
            .header(header::CONNECTION, "keep-alive")
            .header("x-accel-buffering", "no")
            .body(Body::from_stream(body_stream))
            .unwrap_or_else(|_| {
                error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "failed to build streaming response",
                    "server_error",
                    None,
                )
            })
    } else {
        collect_and_respond(events_rx, id, response_model, created).await
    }
}

async fn collect_and_respond(
    mut rx: UnboundedReceiver<StreamEvent>,
    id: String,
    model: String,
    created: u64,
) -> Response {
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<ToolCallOut> = Vec::new();
    let mut finish_reason: Option<String> = None;
    let mut usage: Option<(usize, usize, usize)> = None;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta(Delta::Content(text)) => content.push_str(&text),
            StreamEvent::Delta(Delta::Reasoning(text)) => reasoning.push_str(&text),
            StreamEvent::Delta(Delta::ToolCall {
                index,
                id,
                name,
                arguments,
            }) => {
                if tool_calls.len() <= index {
                    tool_calls.resize_with(index + 1, || ToolCallOut {
                        id: String::new(),
                        kind: "function".to_string(),
                        function: FunctionCall {
                            name: String::new(),
                            arguments: Value::String(String::new()),
                        },
                    });
                }
                let slot = &mut tool_calls[index];
                slot.id = id;
                slot.function.name = name;
                let args = match &mut slot.function.arguments {
                    Value::String(existing) => {
                        existing.push_str(&arguments);
                        Value::String(existing.clone())
                    }
                    other => Value::String(other.to_string()),
                };
                slot.function.arguments = args;
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
            } => {
                finish_reason = Some(fr);
                usage = Some((prompt_tokens, completion_tokens, cached_tokens));
                break;
            }
            StreamEvent::Error(msg) => {
                return error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    msg,
                    "server_error",
                    Some("inference_error"),
                );
            }
        }
    }

    let Some(finish_reason) = finish_reason else {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference engine stopped before completion",
            "server_error",
            Some("inference_error"),
        );
    };
    let (prompt_tokens, completion_tokens, cached_tokens) = usage.unwrap_or((0, 0, 0));
    let finish_reason = if !tool_calls.is_empty() && finish_reason == "stop" {
        "tool_calls".to_string()
    } else {
        finish_reason
    };

    let mut message = serde_json::Map::new();
    message.insert("role".to_string(), Value::String("assistant".to_string()));
    if tool_calls.is_empty() {
        message.insert("content".to_string(), Value::String(content));
    } else if content.is_empty() {
        message.insert("content".to_string(), Value::Null);
    } else {
        message.insert("content".to_string(), Value::String(content));
    }
    if !reasoning.is_empty() {
        message.insert("reasoning_content".to_string(), Value::String(reasoning));
    }
    if !tool_calls.is_empty() {
        message.insert(
            "tool_calls".to_string(),
            serde_json::to_value(&tool_calls).unwrap_or(Value::Null),
        );
    }

    let body = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "logprobs": null,
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    });
    Json(body).into_response()
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct ToolCallOut {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: FunctionCall,
}

fn sse_data(value: &Value) -> Bytes {
    let mut out = String::from("data: ");
    match serde_json::to_string(value) {
        Ok(s) => out.push_str(&s),
        Err(_) => out.push_str("{\"error\":{\"message\":\"serialization failure\"}}"),
    }
    out.push_str("\n\n");
    Bytes::from(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_frame(frame: &Bytes) -> Value {
        let text = std::str::from_utf8(frame).unwrap();
        serde_json::from_str(text.strip_prefix("data: ").unwrap().trim()).unwrap()
    }

    #[tokio::test]
    async fn sse_keep_alive_preserves_completion_usage_and_done() {
        let (tx, rx) = unbounded_channel();
        let mut sse = SseState::new(rx, "test".into(), "model".into(), 0, true);
        let wait = Duration::from_millis(1);
        let role = parse_frame(&sse.next_bytes(wait).await.unwrap());
        assert_eq!(role["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(sse.next_bytes(wait).await.unwrap(), ": keep-alive\n\n");
        tx.send(StreamEvent::Delta(Delta::Content("Hello".into())))
            .unwrap();
        tx.send(StreamEvent::Done {
            finish_reason: "stop".into(),
            prompt_tokens: 6670,
            completion_tokens: 1,
            cached_tokens: 6669,
        })
        .unwrap();
        let text = parse_frame(&sse.next_bytes(wait).await.unwrap());
        assert_eq!(text["choices"][0]["delta"]["content"], "Hello");
        let done = parse_frame(&sse.next_bytes(wait).await.unwrap());
        assert_eq!(done["choices"][0]["finish_reason"], "stop");
        let usage = parse_frame(&sse.next_bytes(wait).await.unwrap());
        assert_eq!(usage["usage"]["total_tokens"], 6671);
        assert_eq!(
            usage["usage"]["prompt_tokens_details"]["cached_tokens"],
            6669
        );
        assert_eq!(sse.next_bytes(wait).await.unwrap(), "data: [DONE]\n\n");
        assert!(sse.next_bytes(wait).await.is_none());
    }

    #[tokio::test]
    async fn sse_disconnect_cancels_and_engine_failure_terminates() {
        let (tx, rx) = unbounded_channel();
        let sse = SseState::new(rx, "test".into(), "model".into(), 0, false);
        drop(sse);
        assert!(tx.is_closed());

        let (tx, rx) = unbounded_channel();
        let mut sse = SseState::new(rx, "test".into(), "model".into(), 0, false);
        drop(tx);
        let wait = Duration::from_millis(1);
        sse.next_bytes(wait).await.unwrap();
        let error = parse_frame(&sse.next_bytes(wait).await.unwrap());
        assert_eq!(error["error"]["code"], "inference_error");
        assert_eq!(sse.next_bytes(wait).await.unwrap(), "data: [DONE]\n\n");
        assert!(sse.next_bytes(wait).await.is_none());
    }
}

struct SseState {
    rx: UnboundedReceiver<StreamEvent>,
    id: String,
    model: String,
    created: u64,
    include_usage: bool,
    pending: VecDeque<Bytes>,
    finished: bool,
}

impl SseState {
    async fn next_bytes(&mut self, keep_alive: Duration) -> Option<Bytes> {
        loop {
            if let Some(bytes) = self.pending.pop_front() {
                return Some(bytes);
            }
            if self.finished {
                return None;
            }
            match tokio::time::timeout(keep_alive, self.rx.recv()).await {
                Ok(Some(ev)) => self.handle(ev),
                Ok(None) => self.handle(StreamEvent::Error(
                    "inference engine stopped before completion".to_string(),
                )),
                // SSE comments keep the connection alive during long prefill
                // and queue waits without emitting fake model content.
                Err(_) => return Some(Bytes::from_static(b": keep-alive\n\n")),
            }
        }
    }

    fn new(
        rx: UnboundedReceiver<StreamEvent>,
        id: String,
        model: String,
        created: u64,
        include_usage: bool,
    ) -> Self {
        let mut state = Self {
            rx,
            id,
            model,
            created,
            include_usage,
            pending: VecDeque::new(),
            finished: false,
        };
        let chunk = state.chunk(json!({"role": "assistant", "content": ""}), None);
        state.pending.push_back(sse_data(&chunk));
        state
    }

    fn chunk(&self, delta: Value, finish_reason: Option<&str>) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{
                "index": 0,
                "delta": delta,
                "logprobs": null,
                "finish_reason": finish_reason,
            }],
        })
    }

    fn push_chunk(&mut self, delta: Value) {
        let chunk = self.chunk(delta, None);
        self.pending.push_back(sse_data(&chunk));
    }

    fn handle(&mut self, ev: StreamEvent) {
        if self.finished {
            return;
        }
        match ev {
            StreamEvent::Delta(Delta::Reasoning(text)) => {
                if !text.is_empty() {
                    self.push_chunk(json!({
                        "reasoning_content": text,
                        "reasoning": text,
                    }));
                }
            }
            StreamEvent::Delta(Delta::Content(text)) => {
                if !text.is_empty() {
                    self.push_chunk(json!({"content": text}));
                }
            }
            StreamEvent::Delta(Delta::ToolCall {
                index,
                id,
                name,
                arguments,
            }) => {
                self.push_chunk(json!({
                    "tool_calls": [{
                        "index": index,
                        "id": id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": "",
                        },
                    }],
                }));
                self.push_chunk(json!({
                    "tool_calls": [{
                        "index": index,
                        "function": {
                            "arguments": arguments,
                        },
                    }],
                }));
            }
            StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
            } => {
                let chunk = self.chunk(json!({}), Some(&finish_reason));
                self.pending.push_back(sse_data(&chunk));
                if self.include_usage {
                    let usage_chunk = json!({
                        "id": self.id,
                        "object": "chat.completion.chunk",
                        "created": self.created,
                        "model": self.model,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "prompt_tokens_details": {"cached_tokens": cached_tokens},
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                        },
                    });
                    self.pending.push_back(sse_data(&usage_chunk));
                }
                self.pending
                    .push_back(Bytes::from_static(b"data: [DONE]\n\n"));
                self.finished = true;
            }
            StreamEvent::Error(msg) => {
                let err = json!({
                    "error": {
                        "message": msg,
                        "type": "server_error",
                        "param": null,
                        "code": "inference_error",
                    }
                });
                self.pending.push_back(sse_data(&err));
                self.pending
                    .push_back(Bytes::from_static(b"data: [DONE]\n\n"));
                self.finished = true;
            }
        }
    }
}
