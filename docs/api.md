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
{"status":"ok","version":"0.2.0","model":"qwen3-0.6b-q8_0","n_ctx":16384,"slots":2,"backend":"cpu","device":null}
```

The response also includes `rope` (effective policy, factor, original/model
context, attention factor) and `memory` (resolved formats, budgets, required
RAM/VRAM, per-device placement, recurrent state and attention block size), plus
the GGUF `architecture`.

Mixed CPU/GPU execution reports `backend: "hybrid"`. Memory metadata includes
`cpu_layers`, `gpu_layers` and `weights_cpu_bytes` alongside the existing GPU
weight/cache accounting; see [Mixed CPU/GPU](cpu-gpu.md).

## `GET /v1/models`

OpenAI-style model list containing the loaded model and its configured
`context_length` and GGUF `model_context_length` as extension fields.

## `POST /v1/chat/completions`

Supported request fields:

- `model` (echoed in the response)
- `messages` with roles `system`, `developer` (mapped to system), `user`,
  `assistant`, `tool` (with `tool_call_id`), plus assistant `tool_calls` and
  `reasoning_content` on history messages
- `tools`, `tool_choice` (`"none"` strips tools from the prompt)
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

The JSON body limit scales with context: `128 * ctx_size` bytes, bounded to
2–256 MiB. Oversized bodies return HTTP 413; token capacity is checked separately.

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

For an explicitly completed `</tool_call>` JSON envelope, the parser can insert
at most two missing closing `]`/`}` delimiters. Recovery requires a known tool
name, object arguments and a successful strict JSON parse afterward. Keys and
values are preserved; schema mistakes such as `.label` instead of `label` remain
for the client validator. Unterminated strings, missing data, extra delimiters,
and calls without the closing tag are not repaired. Recovery is bounded to
1 MiB and 128 nesting levels. Request logs report `repaired_tool_calls` and
`malformed_tool_calls` without printing argument contents.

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
