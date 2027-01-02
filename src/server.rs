//! OpenAI-compatible HTTP server (axum) backed by the local inference engine.

use crate::chat::{self, FunctionCall, Message};
use crate::constraints::{self, ToolChoice};
use crate::engine::{EngineHandle, GenerationRequest, StreamEvent};
use crate::parser::Delta;
use crate::protocol::ChatOptions;
use crate::sampler::SamplingParams;
use crate::serving::{self, EventReceiver, Failure, RequestContext};
use anyhow::{Context, Result};
use axum::Extension;
use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use bytes::Bytes;
use futures_util::{StreamExt, stream};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Clone)]
struct AppState {
    engine: Arc<EngineHandle>,
    enable_thinking: bool,
    temperature: f64,
    created: u64,
    model_aliases: Vec<String>,
    constrain_tools: bool,
}

#[derive(Clone)]
struct ParsedRequest {
    request: Arc<ChatCompletionRequest>,
    context: Arc<RequestContext>,
}

fn failure_response(failure: Failure) -> Response {
    let status = match failure.code {
        "server_overloaded" => StatusCode::TOO_MANY_REQUESTS,
        "engine_unavailable" | "queue_timeout" => StatusCode::SERVICE_UNAVAILABLE,
        "request_timeout" | "body_timeout" => StatusCode::REQUEST_TIMEOUT,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    };
    let mut response = error_response(status, failure.message, "server_error", Some(failure.code));
    if status == StatusCode::TOO_MANY_REQUESTS || status == StatusCode::SERVICE_UNAVAILABLE {
        response.headers_mut().insert(
            header::RETRY_AFTER,
            axum::http::HeaderValue::from_static("1"),
        );
    }
    response
}

/// Admission precedes body buffering and CPU-heavy deserialization.
async fn admit_request(State(state): State<AppState>, request: Request, next: Next) -> Response {
    if !state.engine.is_ready() {
        return failure_response(Failure::new(
            "engine_unavailable",
            "inference worker is unavailable",
        ));
    }
    let context = match state.engine.runtime.admit(completion_id()) {
        Ok(context) => context,
        Err(error) => return failure_response(error),
    };
    let response = match tokio::time::timeout(
        Duration::from_millis(context.runtime.limits.options.request_timeout_ms),
        read_request(&state, request, context.clone(), next),
    )
    .await
    {
        Ok(response) => response,
        Err(_) => {
            context.cancel();
            context.finish("error");
            failure_response(Failure::new("request_timeout", "request deadline exceeded"))
        }
    };
    if response.status().is_client_error() {
        context.finish("rejected");
    } else if response.status().is_server_error() {
        context.finish("error");
    }
    hold_response(response, context)
}

/// Keep admission ownership until the response stream is drained or dropped.
/// Small frames prevent a whole large JSON response entering the transport at once.
fn hold_response(response: Response, context: Arc<RequestContext>) -> Response {
    let (parts, body) = response.into_parts();
    let source = body.into_data_stream();
    let body = stream::unfold(
        (source, Bytes::new(), context),
        |(mut source, mut pending, context)| async move {
            while pending.is_empty() {
                match source.next().await {
                    Some(Ok(bytes)) => pending = bytes,
                    Some(Err(error)) => return Some((Err(error), (source, pending, context))),
                    None => return None,
                }
            }
            let bytes = pending.split_to(pending.len().min(16 * 1024));
            Some((Ok(bytes), (source, pending, context)))
        },
    );
    Response::from_parts(parts, Body::from_stream(body))
}

async fn read_request(
    state: &AppState,
    request: Request,
    context: Arc<RequestContext>,
    next: Next,
) -> Response {
    let (mut parts, body) = request.into_parts();
    let json_content = parts
        .headers
        .get(header::CONTENT_TYPE)
        .and_then(|h| h.to_str().ok())
        .map(|v| {
            v.split(';')
                .next()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase()
        })
        .is_some_and(|v| {
            v == "application/json" || (v.starts_with("application/") && v.ends_with("+json"))
        });
    if !json_content {
        return error_response(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "Content-Type must be application/json",
            "invalid_request_error",
            Some("invalid_content_type"),
        );
    }
    let limit = context.runtime.limits.request_byte_limit;
    let read = async {
        let mut bytes = Vec::new();
        let mut chunks = body.into_data_stream();
        while let Some(chunk) = chunks.next().await {
            let chunk = chunk.map_err(|error| {
                error_response(
                    StatusCode::BAD_REQUEST,
                    format!("cannot read request body: {error}"),
                    "invalid_request_error",
                    Some("invalid_body"),
                )
            })?;
            if chunk.len() > limit.saturating_sub(bytes.len()) {
                return Err(error_response(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request body byte limit exceeded",
                    "invalid_request_error",
                    Some("request_too_large"),
                ));
            }
            if !context.reserve_input(chunk.len()) {
                return Err(failure_response(Failure::new(
                    "server_overloaded",
                    "aggregate input byte limit reached",
                )));
            }
            bytes.extend_from_slice(&chunk);
        }
        Ok(bytes)
    };
    let bytes = match tokio::time::timeout(
        Duration::from_millis(context.runtime.limits.options.body_timeout_ms),
        read,
    )
    .await
    {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(response)) => return response,
        Err(_) => {
            return failure_response(Failure::new(
                "body_timeout",
                "request body deadline exceeded",
            ));
        }
    };
    let permit = match tokio::time::timeout(
        Duration::from_millis(context.runtime.limits.options.queue_timeout_ms),
        state.engine.runtime.preprocessing.clone().acquire_owned(),
    )
    .await
    {
        Ok(Ok(permit)) => permit,
        _ => {
            return failure_response(Failure::new(
                "queue_timeout",
                "preprocessing queue deadline exceeded",
            ));
        }
    };
    let worker_context = context.clone();
    let parsed = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let started = Instant::now();
        let parsed = serde_json::from_slice::<ChatCompletionRequest>(&bytes);
        worker_context
            .runtime
            .observe("json_parse", started.elapsed());
        parsed
    })
    .await;
    let request = match parsed {
        Ok(Ok(request)) => Arc::new(request),
        Ok(Err(error)) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                format!("invalid request body: {error}"),
                "invalid_request_error",
                Some("invalid_json"),
            );
        }
        Err(_) => {
            return failure_response(Failure::new(
                "preprocessing_error",
                "JSON preprocessing worker failed",
            ));
        }
    };
    parts.extensions.insert(ParsedRequest { request, context });
    next.run(Request::from_parts(parts, Body::empty())).await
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
    response_format: Option<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    constrain_tools: Option<bool>,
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
    model_aliases: Vec<String>,
    constrain_tools: bool,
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
        model_aliases,
        constrain_tools,
    };
    let runtime = state.engine.runtime.clone();
    let app = router(state);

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

    let (shutdown, signal) = tokio::sync::oneshot::channel::<()>();
    use std::future::IntoFuture;
    let mut server = Box::pin(
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = signal.await;
            })
            .into_future(),
    );
    tokio::select! {
        result = &mut server => { result.context("HTTP server error")?; }
        _ = shutdown_signal() => {
            runtime.stopping.store(true, Ordering::Release);
            let _ = shutdown.send(());
            match tokio::time::timeout(Duration::from_secs(10), &mut server).await {
                Ok(result) => result.context("HTTP shutdown error")?,
                Err(_) => eprintln!("HTTP drain deadline reached; leaving server runtime"),
            }
        }
    }
    Ok(())
}

fn router(state: AppState) -> Router {
    Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route_layer(middleware::from_fn_with_state(state.clone(), admit_request))
        .route("/health", get(health))
        .route("/ready", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .with_state(state)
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

async fn health(State(state): State<AppState>) -> Response {
    let info = &state.engine.info;
    let ready = state.engine.is_ready();
    (
        if ready {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(json!({
            "status": if ready { "ok" } else { "unavailable" },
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
        "serving":state.engine.runtime.limits,
        "capabilities":state.engine.tokenizer.protocol().capabilities(),
        "model_aliases":state.model_aliases,
        "constrain_tools":state.constrain_tools,
        })),
    )
        .into_response()
}

async fn metrics(State(state): State<AppState>) -> Json<Value> {
    let mut snapshot = state.engine.runtime.snapshot();
    snapshot["ready"] = json!(state.engine.is_ready());
    snapshot["version"] = json!(env!("CARGO_PKG_VERSION"));
    snapshot["tokenizer_cache"] = json!(state.engine.tokenizer.cache_stats());
    Json(snapshot)
}

async fn list_models(State(state): State<AppState>) -> Json<Value> {
    let info = &state.engine.info;
    let models = std::iter::once(info.model_id.as_str()).chain(state.model_aliases.iter().map(String::as_str).filter(|alias| *alias != info.model_id))
        .map(|id| json!({"id":id,"object":"model","created":state.created,"owned_by":"lmrs",
            "context_length":info.max_ctx,"model_context_length":info.rope.model_context,
            "loaded_model":info.model_id,"capabilities":state.engine.tokenizer.protocol().capabilities()})).collect::<Vec<_>>();
    Json(json!({
        "object": "list",
        "data": models,
    }))
}

async fn chat_completions(
    State(state): State<AppState>,
    Extension(parsed): Extension<ParsedRequest>,
) -> Response {
    let req = parsed.request;
    let context = parsed.context;
    let info = state.engine.info.clone();
    if req
        .model
        .as_ref()
        .is_some_and(|name| name != &info.model_id && !state.model_aliases.contains(name))
    {
        return error_response(
            StatusCode::NOT_FOUND,
            "requested model is not loaded or configured as an alias",
            "invalid_request_error",
            Some("model_not_found"),
        );
    }
    if req
        .top_p
        .is_some_and(|v| !v.is_finite() || v <= 0.0 || v > 1.0)
        || req
            .top_k
            .is_some_and(|v| v > state.engine.tokenizer.vocab_size())
        || req
            .repetition_penalty
            .is_some_and(|v| !v.is_finite() || !(0.01..=100.0).contains(&v))
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            "top_p must be in (0,1], top_k in [0,vocabulary size], repetition_penalty in [0.01,100]",
            "invalid_request_error",
            Some("invalid_sampling_parameters"),
        );
    }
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

    let protocol = state.engine.tokenizer.protocol();
    let enable_thinking = req
        .enable_thinking
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.enable_thinking)
        })
        .unwrap_or(state.enable_thinking)
        && protocol.supports_thinking();

    let tool_choice = match ToolChoice::parse(req.tool_choice.as_ref()) {
        Ok(choice) => choice,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                error.to_string(),
                "invalid_request_error",
                Some("invalid_tool_choice"),
            );
        }
    };
    let tool_choice_is_none = tool_choice == ToolChoice::None;
    let tools = if tool_choice_is_none {
        None
    } else {
        req.tools.as_deref().filter(|t| !t.is_empty())
    };

    let tool_schemas = match constraints::validate_tools(req.tools.as_deref().unwrap_or_default()) {
        Ok(tools) => tools,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                error.to_string(),
                "invalid_request_error",
                Some("invalid_tools"),
            );
        }
    };
    if tool_choice.required() && (tools.is_none() || !protocol.supports_tools()) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "tool_choice requires advertised tools supported by this model",
            "invalid_request_error",
            Some("invalid_tool_choice"),
        );
    }
    if let ToolChoice::Named(name) = &tool_choice {
        if !tool_schemas.iter().any(|tool| &tool.name == name) {
            return error_response(
                StatusCode::BAD_REQUEST,
                "forced tool is not in the advertised tool registry",
                "invalid_request_error",
                Some("invalid_tool_choice"),
            );
        }
    }
    let response_schema = match constraints::response_schema(req.response_format.as_ref()) {
        Ok(schema) => schema,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                error.to_string(),
                "invalid_request_error",
                Some("invalid_response_format"),
            );
        }
    };
    if response_schema.is_some() && tools.is_some() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "response_format with tools requires tool_choice=none; request tool calls and structured final output on separate turns",
            "invalid_request_error",
            Some("incompatible_output_constraints"),
        );
    }
    let constrained_tools = tools.is_some()
        && (req.constrain_tools.unwrap_or(state.constrain_tools)
            || tool_schemas.iter().any(|tool| tool.strict)
            || tool_choice.required()
            || req.parallel_tool_calls == Some(false));
    let grammar = if let Some(schema) = &response_schema {
        constraints::json_grammar(protocol, enable_thinking, schema)
            .map(|grammar| Some((grammar, true)))
    } else if constrained_tools {
        constraints::tool_grammar(
            protocol,
            enable_thinking,
            &tool_schemas,
            &tool_choice,
            req.parallel_tool_calls.unwrap_or(true),
        )
        .map(|grammar| Some((grammar, false)))
    } else {
        Ok(None)
    };
    let grammar = match grammar {
        Ok(grammar) => grammar,
        Err(error) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                error.to_string(),
                "invalid_request_error",
                Some("invalid_constraint"),
            );
        }
    };
    if grammar.is_some()
        && req
            .stop
            .clone()
            .map(StopField::into_vec)
            .is_some_and(|stops| stops.iter().any(|stop| !stop.is_empty()))
    {
        return error_response(
            StatusCode::BAD_REQUEST,
            "stop strings are incompatible with constrained output; use max_tokens for a generation limit",
            "invalid_request_error",
            Some("incompatible_output_constraints"),
        );
    }

    if req.messages.iter().any(|m|matches!(&m.content,Some(chat::MessageContent::Parts(parts)) if parts.iter().any(|p|p.kind!="text" && !p.kind.is_empty()))) {
        return error_response(StatusCode::BAD_REQUEST,"this engine currently accepts text content only","invalid_request_error",Some("unsupported_content_type"));
    }
    let permit = match tokio::time::timeout(
        Duration::from_millis(context.runtime.limits.options.queue_timeout_ms),
        context.runtime.preprocessing.clone().acquire_owned(),
    )
    .await
    {
        Ok(Ok(permit)) => permit,
        _ => {
            return failure_response(Failure::new(
                "queue_timeout",
                "tokenization queue deadline exceeded",
            ));
        }
    };
    let worker_request = req.clone();
    let worker_context = context.clone();
    let tokenizer = state.engine.tokenizer.clone();
    let guidance = state.engine.constraints.clone();
    let encoded =
        tokio::task::spawn_blocking(move || -> std::result::Result<_, (&'static str, String)> {
            let _permit = permit;
            let started = Instant::now();
            let req = worker_request;
            let tools = if tool_choice_is_none {
                None
            } else {
                req.tools.as_deref().filter(|t| !t.is_empty())
            };
            let options = ChatOptions {
                thinking: enable_thinking,
                preserve_thinking: req
                    .chat_template_kwargs
                    .as_ref()
                    .and_then(|k| k.preserve_thinking)
                    .unwrap_or(false),
                response_schema: response_schema.as_ref(),
            };
            let prompt = protocol
                .render(&req.messages, tools, options)
                .map_err(|e| ("invalid_messages", e.to_string()))?;
            if prompt.text.len()
                > worker_context
                    .runtime
                    .limits
                    .request_byte_limit
                    .saturating_mul(4)
            {
                return Err((
                    "invalid_messages",
                    "rendered prompt byte limit exceeded".into(),
                ));
            }
            let tokens = tokenizer.encode(&prompt.text);
            let checkpoint = prompt
                .turn_prefix_bytes
                .map(|end| {
                    tokenizer
                        .encode(&prompt.text[..end])
                        .iter()
                        .zip(&tokens)
                        .take_while(|(a, b)| a == b)
                        .count()
                })
                .filter(|&position| position > 0 && position < tokens.len());
            worker_context
                .runtime
                .observe("prompt_preprocessing", started.elapsed());
            let constraint = if let Some((grammar, json_output)) = grammar {
                let started = Instant::now();
                let mut constraint = guidance
                    .compile(&tokenizer, grammar, json_output)
                    .map_err(|e| ("invalid_constraint", e.to_string()))?;
                if let Some(schema) = &response_schema {
                    constraint
                        .validate_json(schema)
                        .map_err(|e| ("invalid_constraint", e.to_string()))?;
                } else {
                    constraint
                        .validate_tools(
                            &tool_schemas,
                            &tool_choice,
                            req.parallel_tool_calls.unwrap_or(true),
                        )
                        .map_err(|e| ("invalid_constraint", e.to_string()))?;
                }
                worker_context
                    .runtime
                    .observe("constraint_compile", started.elapsed());
                Some(constraint)
            } else {
                None
            };
            Ok((tokens, checkpoint, constraint))
        })
        .await;
    let (prompt_tokens, turn_checkpoint, constraint) = match encoded {
        Ok(Ok(result)) => result,
        Ok(Err((code, error))) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                error,
                "invalid_request_error",
                Some(code),
            );
        }
        Err(_) => {
            return failure_response(Failure::new(
                "preprocessing_error",
                "tokenization worker failed",
            ));
        }
    };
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
        repetition_penalty: req.repetition_penalty.unwrap_or(1.0),
        seed: req.seed.map(|s| s as u64),
    };

    let stream_flag = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);
    let response_model = req.model.clone().unwrap_or_else(|| info.model_id.clone());
    let id = context.id.clone();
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

    if context.expired() {
        return failure_response(Failure::new(
            "request_timeout",
            "request deadline exceeded during preprocessing",
        ));
    }
    let (events_tx, events_rx) = serving::event_channel(context);
    let gen_req = GenerationRequest {
        initial_reasoning: protocol.starts_in_reasoning(enable_thinking),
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
        constraint,
    };
    if let Err(err) = state.engine.submit(gen_req).await {
        return failure_response(err);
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
    mut rx: EventReceiver,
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
                return failure_response(msg);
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

    #[tokio::test]
    async fn buffered_json_response_keeps_admission_until_drain_or_disconnect() {
        let runtime = serving::Runtime::new(
            serving::ServingOptions {
                max_requests: Some(1),
                ..Default::default()
            },
            128,
            1,
        )
        .unwrap();
        let context = runtime.admit("buffered".into()).unwrap();
        assert!(context.reserve_input(64));
        context.finish("completed");
        let response = Response::new(Body::from(vec![b'x'; 128 * 1024]));
        let mut output = hold_response(response, context)
            .into_body()
            .into_data_stream();
        assert!(runtime.admit("too-early".into()).is_err());
        assert_eq!(output.next().await.unwrap().unwrap().len(), 16 * 1024);
        assert!(runtime.admit("still-buffered".into()).is_err());
        drop(output);
        assert_eq!(runtime.snapshot()["inflight_requests"], 0);
        assert_eq!(runtime.snapshot()["reserved_input_bytes"], 0);
        assert!(runtime.admit("next".into()).is_ok());
    }

    struct TestServer {
        base: String,
        engine: Arc<EngineHandle>,
        stop: tokio::sync::oneshot::Sender<()>,
        task: tokio::task::JoinHandle<()>,
    }

    impl TestServer {
        async fn start(options: serving::ServingOptions) -> Self {
            let path = crate::test_fixture::tool_feedback_model(
                "probe",
                "{\"query\":\"example\"}",
                "RECOVERED",
                false,
            );
            Self::start_model(&path, options).await
        }

        async fn start_model(path: &std::path::Path, options: serving::ServingOptions) -> Self {
            let model = crate::model::Model::open(&path, 2048).unwrap();
            let engine = Arc::new(
                crate::engine::spawn_engine_with_options(model, "fixture".into(), 1, 4, options)
                    .unwrap(),
            );
            let state = AppState {
                engine: engine.clone(),
                model_aliases: vec!["fixture-alias".into()],
                constrain_tools: false,
                enable_thinking: false,
                temperature: 0.0,
                created: 0,
            };
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let (stop, done) = tokio::sync::oneshot::channel();
            let task = tokio::spawn(async move {
                axum::serve(listener, router(state))
                    .with_graceful_shutdown(async {
                        let _ = done.await;
                    })
                    .await
                    .unwrap();
            });
            Self {
                base,
                engine,
                stop,
                task,
            }
        }
        async fn stop(self) {
            self.engine.runtime.stopping.store(true, Ordering::Release);
            let _ = self.stop.send(());
            tokio::time::timeout(Duration::from_secs(5), self.task)
                .await
                .unwrap()
                .unwrap();
        }
    }

    fn basic_request() -> Value {
        json!({"messages":[{"role":"user","content":"Hi"}],"max_tokens":32})
    }

    async fn test_post(server: &TestServer, body: &Value) -> reqwest::Response {
        reqwest::Client::new()
            .post(format!("{}/v1/chat/completions", server.base))
            .header("content-type", "application/json")
            .body(body.to_string())
            .send()
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn api_validates_model_aliases_sampling_and_tool_policies() {
        let server = TestServer::start(serving::ServingOptions::default()).await;
        for (field, value, status, code) in [
            (
                "model",
                json!("wrong-model"),
                StatusCode::NOT_FOUND,
                "model_not_found",
            ),
            (
                "top_p",
                json!(0),
                StatusCode::BAD_REQUEST,
                "invalid_sampling_parameters",
            ),
            (
                "top_p",
                json!(1.1),
                StatusCode::BAD_REQUEST,
                "invalid_sampling_parameters",
            ),
            (
                "top_k",
                json!(usize::MAX),
                StatusCode::BAD_REQUEST,
                "invalid_sampling_parameters",
            ),
            (
                "repetition_penalty",
                json!(-1),
                StatusCode::BAD_REQUEST,
                "invalid_sampling_parameters",
            ),
            (
                "tool_choice",
                json!("invalid"),
                StatusCode::BAD_REQUEST,
                "invalid_tool_choice",
            ),
            (
                "tool_choice",
                json!("required"),
                StatusCode::BAD_REQUEST,
                "invalid_tool_choice",
            ),
            (
                "response_format",
                json!({"type":"unknown"}),
                StatusCode::BAD_REQUEST,
                "invalid_response_format",
            ),
        ] {
            let mut body = basic_request();
            body[field] = value;
            let response = test_post(&server, &body).await;
            assert_eq!(response.status(), status);
            let error: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
            assert_eq!(error["error"]["code"], code);
        }
        let mut body = basic_request();
        body["model"] = json!("fixture-alias");
        let response = test_post(&server, &body).await;
        assert_eq!(response.status(), StatusCode::OK);
        let answer: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(answer["model"], "fixture-alias");
        let status = server.engine.runtime.snapshot();
        assert_eq!(status["completed_requests"], 1);
        server.stop().await;
    }

    #[tokio::test]
    async fn constrained_json_is_generated_by_the_engine_and_streams_as_content() {
        let server = TestServer::start(serving::ServingOptions::default()).await;
        for streaming in [false, true] {
            let mut body = basic_request();
            body["max_tokens"] = json!(128);
            body["stream"] = json!(streaming);
            let expected = json!({"ok":true,"text":"</tool_call>[TOOL_CALLS]"});
            body["response_format"] = json!({"type":"json_schema","json_schema":{"name":"answer","strict":true,"schema":{"const":expected}}});
            let response = test_post(&server, &body).await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{}",
                response.text().await.unwrap()
            );
            let response = response.text().await.unwrap();
            let content = if streaming {
                let chunks = response
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|line| *line != "[DONE]")
                    .map(|line| serde_json::from_str::<Value>(line).unwrap())
                    .collect::<Vec<_>>();
                assert!(!chunks.iter().any(|c| c.get("error").is_some()
                    || c["choices"][0]["delta"].get("tool_calls").is_some()));
                assert!(
                    chunks
                        .iter()
                        .any(|c| c["choices"][0]["finish_reason"] == "stop")
                );
                chunks
                    .iter()
                    .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
                    .collect::<String>()
            } else {
                let answer: Value = serde_json::from_str(&response).unwrap();
                assert_eq!(answer["choices"][0]["finish_reason"], "stop");
                answer["choices"][0]["message"]["content"]
                    .as_str()
                    .unwrap()
                    .to_string()
            };
            assert_eq!(serde_json::from_str::<Value>(&content).unwrap(), expected);
        }
        server.stop().await;
    }

    #[tokio::test]
    async fn required_and_forced_tools_use_native_calls_and_reject_unknown_names() {
        let server = TestServer::start(serving::ServingOptions::default()).await;
        let mut body = basic_request();
        body["tools"] = json!([{"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"query":{"const":"example"}},"required":["query"],"additionalProperties":false}}}]);
        for choice in [
            json!("required"),
            json!({"type":"function","function":{"name":"probe"}}),
        ] {
            body["tool_choice"] = choice;
            let response = test_post(&server, &body).await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{}",
                response.text().await.unwrap()
            );
            let answer: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
            assert_eq!(answer["choices"][0]["finish_reason"], "tool_calls");
            assert_eq!(
                answer["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
                "probe"
            );
        }
        body["tool_choice"] = json!({"type":"function","function":{"name":"missing"}});
        assert_eq!(
            test_post(&server, &body).await.status(),
            StatusCode::BAD_REQUEST
        );
        body["tool_choice"] = json!("required");
        body["stop"] = json!("}");
        assert_eq!(
            test_post(&server, &body).await.status(),
            StatusCode::BAD_REQUEST
        );
        server.stop().await;
    }

    #[tokio::test]
    async fn minicpm5_native_tools_work_through_http_and_sse() {
        let path = crate::test_fixture::minicpm5_model(false);
        let server = TestServer::start_model(&path, serving::ServingOptions::default()).await;
        let mut body = basic_request();
        body["max_tokens"] = json!(256);
        body["tools"] = json!([{"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"query":{"type":"string","const":"<tag>\n"}},"required":["query"],"additionalProperties":false}}}]);
        body["tool_choice"] = json!({"type":"function","function":{"name":"probe"}});
        body["parallel_tool_calls"] = json!(false);
        for stream in [false, true] {
            body["stream"] = json!(stream);
            let response = test_post(&server, &body).await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "{}",
                response.text().await.unwrap()
            );
            let raw = response.text().await.unwrap();
            if stream {
                assert!(raw.ends_with("data: [DONE]\n\n"));
                let chunks = raw
                    .lines()
                    .filter_map(|s| s.strip_prefix("data: {").map(|s| format!("{{{s}")))
                    .map(|s| serde_json::from_str::<Value>(&s).unwrap())
                    .collect::<Vec<_>>();
                assert!(
                    chunks
                        .iter()
                        .any(|c| c["choices"][0]["finish_reason"] == "tool_calls")
                );
                let arguments = chunks
                    .iter()
                    .filter_map(|c| {
                        c["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"].as_str()
                    })
                    .collect::<String>();
                assert_eq!(
                    serde_json::from_str::<Value>(&arguments).unwrap(),
                    json!({"query":"<tag>\n"})
                );
            } else {
                let answer: Value = serde_json::from_str(&raw).unwrap();
                assert_eq!(answer["choices"][0]["finish_reason"], "tool_calls");
                let function = &answer["choices"][0]["message"]["tool_calls"][0]["function"];
                assert_eq!(function["name"], "probe");
                assert_eq!(
                    serde_json::from_str::<Value>(function["arguments"].as_str().unwrap()).unwrap(),
                    json!({"query":"<tag>\n"})
                );
            }
        }
        server.stop().await;
    }

    #[tokio::test]
    async fn http_admission_precedes_parsing_and_recovers_after_overload() {
        let server = TestServer::start(serving::ServingOptions {
            max_requests: Some(1),
            max_request_bytes: Some(1024),
            ..Default::default()
        })
        .await;
        let client = reqwest::Client::new();
        let url = format!("{}/v1/chat/completions", server.base);
        let held = server.engine.runtime.admit("held".into()).unwrap();
        let response = client
            .post(&url)
            .header("content-type", "application/json")
            .body("not JSON")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers()[header::RETRY_AFTER], "1");
        drop(held);
        let response = client
            .post(&url)
            .header("content-type", "application/json")
            .body("not JSON")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let response = client
            .post(&url)
            .header("content-type", "application/json")
            .body("x".repeat(1025))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let response = client
            .post(&url)
            .header("content-type", "Application/JSON; charset=utf-8")
            .body(basic_request().to_string())
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(body["choices"][0]["finish_reason"], "stop");
        let metrics: Value = serde_json::from_str(
            &client
                .get(format!("{}/metrics", server.base))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(metrics["ready"], true);
        assert_eq!(metrics["completed_requests"], 1);
        assert!(
            metrics["timings"]["prompt_preprocessing"]["count"]
                .as_u64()
                .unwrap()
                >= 1
        );
        server
            .engine
            .runtime
            .stopping
            .store(true, Ordering::Release);
        assert_eq!(
            client
                .get(format!("{}/ready", server.base))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        server.stop().await;
    }

    #[tokio::test]
    async fn http_input_and_token_budgets_reject_without_stalling_health() {
        for tokens in [false, true] {
            let options = if tokens {
                serving::ServingOptions {
                    max_prompt_tokens: Some(1),
                    ..Default::default()
                }
            } else {
                serving::ServingOptions {
                    max_input_bytes: 1,
                    ..Default::default()
                }
            };
            let server = TestServer::start(options).await;
            let client = reqwest::Client::new();
            let response = client
                .post(format!("{}/v1/chat/completions", server.base))
                .header("content-type", "application/json")
                .body(basic_request().to_string())
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
            let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
            assert_eq!(body["error"]["code"], "server_overloaded");
            assert_eq!(
                client
                    .get(format!("{}/health", server.base))
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::OK
            );
            assert_eq!(
                server.engine.runtime.snapshot()["reserved_prompt_tokens"],
                0
            );
            server.stop().await;
        }
    }

    #[tokio::test]
    async fn http_body_deadline_covers_clients_that_never_finish_uploading() {
        let server = TestServer::start(serving::ServingOptions {
            body_timeout_ms: 20,
            ..Default::default()
        })
        .await;
        let pending = stream::pending::<std::result::Result<Bytes, std::io::Error>>();
        let response = reqwest::Client::new()
            .post(format!("{}/v1/chat/completions", server.base))
            .header("content-type", "application/json")
            .body(reqwest::Body::wrap_stream(pending))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
        let body: Value = serde_json::from_str(&response.text().await.unwrap()).unwrap();
        assert_eq!(body["error"]["code"], "body_timeout");
        assert_eq!(server.engine.runtime.snapshot()["inflight_requests"], 0);
        server.stop().await;
    }

    #[tokio::test]
    async fn http_and_sse_report_output_limits_without_success_finish() {
        let server = TestServer::start(serving::ServingOptions {
            max_output_bytes: 1,
            ..Default::default()
        })
        .await;
        let client = reqwest::Client::new();
        for streaming in [false, true] {
            let mut request = basic_request();
            request["stream"] = json!(streaming);
            let response = client
                .post(format!("{}/v1/chat/completions", server.base))
                .header("content-type", "application/json")
                .body(request.to_string())
                .send()
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                if streaming {
                    StatusCode::OK
                } else {
                    StatusCode::INTERNAL_SERVER_ERROR
                }
            );
            let text = response.text().await.unwrap();
            assert!(text.contains("output_limit"));
            assert!(!text.contains("\"finish_reason\":\"stop\""));
            if streaming {
                assert!(text.ends_with("data: [DONE]\n\n"));
            }
        }
        server.stop().await;
    }

    fn parse_frame(frame: &Bytes) -> Value {
        let text = std::str::from_utf8(frame).unwrap();
        serde_json::from_str(text.strip_prefix("data: ").unwrap().trim()).unwrap()
    }

    #[tokio::test]
    async fn sse_keep_alive_preserves_completion_usage_and_done() {
        let (tx, rx) = serving::test_channel();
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
        let (tx, rx) = serving::test_channel();
        let sse = SseState::new(rx, "test".into(), "model".into(), 0, false);
        drop(sse);
        assert!(tx.is_closed());

        let (tx, rx) = serving::test_channel();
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
    rx: EventReceiver,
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
                    "inference engine stopped before completion"
                        .to_string()
                        .into(),
                )),
                // SSE comments keep the connection alive during long prefill
                // and queue waits without emitting fake model content.
                Err(_) => return Some(Bytes::from_static(b": keep-alive\n\n")),
            }
        }
    }

    fn new(
        rx: EventReceiver,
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
                        "message": msg.message,
                        "type": "server_error",
                        "param": null,
                        "code": msg.code,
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
