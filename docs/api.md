# HTTP API

[Documentation](README.md)

## Request examples

The examples use the default address and port. Start a model using
[Getting started](getting-started.md), then send a chat request:

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-0.6b-q8_0",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 64
  }'

# Streaming with usage
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-0.6b-q8_0",
    "messages": [{"role": "user", "content": "Write a haiku about Rust."}],
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

## `GET /health`

```json
{"status":"ok","version":"0.2.10","model":"qwen3-0.6b-q8_0","n_ctx":16384,"slots":2,"backend":"cpu","device":null,"default_temperature":1.0}
```

The response also includes `rope` (effective policy, factor, original/model
context, attention factor) and `memory` (resolved formats, budgets, required
RAM/VRAM, per-device placement, recurrent state and attention block size), plus
the GGUF `architecture`.

`serving` reports resolved admission, buffering and deadline limits. `/health`
and its `/ready` alias return HTTP 503 when the inference worker has exited or
shutdown has begun. `GET /metrics` returns payload-free JSON counters, timing
histograms and process RSS. See [serving limits and diagnostics](serving.md).

Mixed CPU/GPU execution reports `backend: "hybrid"`. Memory metadata includes
`cpu_layers`, `gpu_layers` and `weights_cpu_bytes` alongside the existing GPU
weight/cache accounting; see [Mixed CPU/GPU](cpu-gpu.md).

## `GET /v1/models`

OpenAI-style model list containing the loaded model and its configured
`context_length` and GGUF `model_context_length` as extension fields.

## `POST /v1/chat/completions`

Supported request fields:

- `model` (loaded model ID or an explicitly configured alias; unknown IDs return 404)
- `messages` with roles `system`, `developer` (mapped to system), `user`,
  `assistant`, `tool` (with `tool_call_id`), plus assistant `tool_calls` and
  `reasoning_content` on history messages
- `tools`, `tool_choice` (`none`, `auto`, `required` or a named function)
- `response_format` (`text`, `json_object` or `json_schema`)
- `parallel_tool_calls`, `constrain_tools` and `tools[].function.strict`
- `temperature`, `top_p`, `top_k`, `repetition_penalty`, `seed`
- `max_tokens` / `max_completion_tokens`
- `stop` (string or array)
- `stream`, `stream_options.include_usage`
- `enable_thinking` or `chat_template_kwargs.enable_thinking` (overrides the
  server default for this request)
- `chat_template_kwargs.preserve_thinking` for Qwen3.6 reasoning history
- `n` (only `1` is supported)

Responses follow the OpenAI chat completion schema. When thinking is enabled,
reasoning is returned in `message.reasoning_content` (non-streaming) and in SSE
deltas as `delta.reasoning_content` and `delta.reasoning`.

Sampling ranges are validated: `top_p` is in (0,1], `top_k` is between 0 and the
vocabulary size, and `repetition_penalty` is in [0.01,100]. Invalid values are
rejected rather than silently clamped. See [structured output](structured-output.md)
for schema coverage, native tool constraints, completion rules and alias setup.

`temperature` must be a finite number in `[0, 2]`. Omission or `null` uses the
server's saved `temperature`; an explicit value, including `0`, overrides it for
this request. Invalid numeric values return HTTP 400 with `invalid_temperature`.
The effective value appears as `temp=...` in the request log. The saved default
is visible in `/health`; API overrides do not change it. The default is 1.0 for
old configurations, or the value selected by [temperature calibration](temperature.md).

The JSON body limit scales with context: `128 * ctx_size` bytes, bounded to
2–256 MiB. Oversized bodies return HTTP 413; token capacity is checked separately.

For Mistral templates, consecutive `user` messages are joined into one native
user turn, preserving their text and order. This supports clients that send a
tool-catalog notification as a wrapped user message before the next question.
A wrapped update or a new user turn is also accepted immediately after a complete
group of tool results; a text-only assistant reply is not required in between.
Unmatched tool results, missing results for pending calls and `tool_calls` on a
user message still return HTTP 400.

Mistral API tool-call IDs remain nine alphanumeric characters. New IDs avoid
values already in the request history. Histories from older server versions may
reuse an ID after its earlier tool group has completed; the renderer resolves
each result against its current pending group and assigns distinct native prompt
IDs. Duplicate IDs inside one group are rejected as ambiguous.

## Streaming and progress

Streaming starts with an assistant-role chunk, then sends SSE keep-alive
comments every 10 seconds while waiting for model events. Logs include a
request id, prefill progress, decode progress, elapsed time and completion or
cancellation status. A long CPU prefill can take minutes before the first
content token; keep-alive comments are transport activity, not generated tokens.

## Prefix caching

Both response modes report reused input in
`usage.prompt_tokens_details.cached_tokens`. The full input length remains in
`usage.prompt_tokens`. Caching is automatic: each idle slot retains its token
prefix and K/V data, and the scheduler chooses the best matching free slot.
Tiny matches of only a generic opening (under 64 tokens) do not take priority
over an empty/shorter slot, protecting long agent prefixes from title requests.
Short requests that can reuse every token except the last still get a cache hit.
The last input token is recomputed to obtain logits. Successful partial prefill
survives cancellation; failed forward passes invalidate that slot's prefix.
No additional full KV cache is allocated. Reuse requires an exact token prefix;
changing early instructions or evicting the slot reduces the cache hit.

Hybrid models on both backends retain two recurrent-state checkpoints: one immediately before
the final prompt token for exact repeats, and one before the current turn's first
assistant reasoning block. The latter survives the removal of thinking blocks
when the next user message is rendered, including after multiple tool rounds.
Shortened/divergent prefixes with
no matching checkpoint are recomputed; recurrent state is never reused at an
incompatible position merely because attention KV is present.

## Tool calls

When Qwen3 emits tool calls, the parser converts `<tool_call>...</tool_call>`
JSON objects into OpenAI `tool_calls` with generated `call_<hex>` ids. Streaming
emits the call id/name first and then argument deltas. Non-streaming responses
return parsed `arguments` as a JSON string and set `finish_reason` to
`"tool_calls"` when calls are present. Malformed tool JSON falls back to plain
content instead of failing the request when recovery is not possible.

A syntactically complete call with an unknown name remains a structured
`tool_calls` entry so the client's tool registry can reject it and return the
error to the model. lmrs preserves the generated name and arguments; it does not
execute tools or guess a replacement name. For tool-capable Mistral formats this requires
a nonempty active tool set; `tool_choice: "none"` still disables structured calls.

For Ministral 3's `[TOOL_CALLS]name[ARGS]...` protocol, natural EOS also forwards
invalid JSON arguments as the unchanged `function.arguments` string when the
name is nonempty and tools are enabled. The response uses
`finish_reason: "tool_calls"`, including in SSE mode. The client must parse JSON and validate its
schema before execution, returning a tool error for invalid arguments. lmrs does
not repair the command. Non-object JSON values are also left to client schema
validation. JSON-invalid native arguments count as `malformed_tool_calls`.

Buffered native arguments interrupted by a token/context limit or a request stop
string remain text. An unrecognizable header or malformed Mistral v0.3 JSON
envelope also remains text. Rejected arguments can be replayed with their matching
tool result; they do not cause a history-rendering HTTP 400. Tekken histories
preserve invalid argument text, while the v0.3 JSON envelope represents it as a
string. Result-ID matching remains mandatory.

For an explicitly completed `</tool_call>` JSON envelope, the parser can insert
at most two missing closing `]`/`}` delimiters. Recovery requires a known tool
name, object arguments and a successful strict JSON parse afterward. Keys and
values are preserved; schema mistakes such as `.label` instead of `label` remain
for the client validator. Unterminated strings, missing data, extra delimiters,
and calls without the closing tag are not repaired. Recovery is bounded to
1 MiB and 128 nesting levels. Request logs report `repaired_tool_calls` and
`malformed_tool_calls` without printing argument contents. When tools are
advertised, calls whose names are outside that registry are counted separately
as `unknown_tool_calls`.

Qwen3.5/3.6 use `<function=...>` and `<parameter=...>` blocks inside the same tool
envelope. These are converted to the same OpenAI response schema; declared tool
parameter types distinguish strings such as `"001"` from numeric arguments.
Malformed calls remain visible text. Image/video content parts return HTTP 400
in this text-only implementation.

## Errors

Errors use the standard shape:

```json
{"error":{"message":"...","type":"invalid_request_error","param":null,"code":"..."}}
```

See [client integration](clients.md) for provider settings and context-limit
troubleshooting, and [implementation limits](architecture.md#limitations-and-roadmap).
