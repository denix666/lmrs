# Serving limits and diagnostics

[Documentation](README.md)

## Admission and resource budgets

The server admits a chat request before buffering its body or parsing JSON.
Accepted requests retain an accounting lease through preprocessing, queueing,
generation and buffered-output delivery. A disconnected consumer cancels its
generation; the scheduler checks cancellation between prefill chunks and decode
steps. An in-progress CPU/GPU operation is allowed to finish before releasing its
resources.

The `[serving]` configuration table controls these limits:

| Setting | Default | Meaning |
| --- | --- | --- |
| `max_requests` | slots + 8 | Concurrent admitted requests, including queued requests and buffered responses. |
| `max_input_bytes` | 134217728 | Aggregate admitted request-body bytes. |
| `max_prompt_tokens` | context × (slots + 2) | Aggregate retained prompt-token reservations. |
| `max_request_bytes` | context × 128, bounded to 2–64 MiB | Maximum size of one JSON request body. |
| `max_output_bytes` | 16777216 | Maximum generated raw text bytes per request, including text buffered by a tool parser. |
| `output_buffer_bytes` | 2097152 | Per-request queued output payload capacities plus envelope overhead. |
| `output_buffer_events` | 512 | Per-request queued event count. |
| `body_timeout_ms` | 30000 | Request-body upload deadline. |
| `queue_timeout_ms` | 120000 | Maximum wait for a preprocessing worker or inference slot. |
| `request_timeout_ms` | 3600000 | Overall request deadline, starting at admission. |
| `preprocess_workers` | 2 | Concurrent CPU-heavy JSON/prompt/tokenization jobs. |

Omit the three automatically derived settings to follow the model's context and
slot configuration. All explicit limits must be positive. The resolved values
are exposed by `/health` and `/metrics`. Existing configuration files load with
these defaults. `--optimize` starts with fresh serving defaults too.

Example:

```toml
[serving]
max_requests = 12
max_input_bytes = 67108864
max_request_bytes = 8388608
max_prompt_tokens = 262144
queue_timeout_ms = 30000
request_timeout_ms = 900000
preprocess_workers = 2
```

Input-byte and token budgets account for source bodies and token IDs, not exact
process RSS. Parsed JSON, strings, tokenizer caches and serialized SSE frames
have additional overhead. Model weights, KV caches and compute workspace remain
covered by the inference memory plan. Set budgets with appropriate headroom for
the deployment; `/metrics` reports current Linux process RSS.

Preprocessing runs on a bounded blocking-worker pool, keeping HTTP health and
cancellation handling responsive. A job already running in that pool retains
its accounting lease even if its HTTP caller disconnects.

## Overload, deadlines and cancellation

- Admission/input/token-budget exhaustion returns HTTP **429** with
  `server_overloaded` and `Retry-After: 1`.
- An oversized body returns HTTP **413**; malformed JSON returns **400**.
- An expired body or request deadline returns **408**. An expired queue wait
  returns **503** with `queue_timeout`.
- A stopped/unavailable inference worker returns **503**. `/health` and `/ready`
  return 503 when the worker has exited or shutdown has begun.
- Output buffering is nonblocking. If a client cannot keep up with either output
  budget, its generation stops with `slow_consumer`, without blocking other
  inference slots. The terminal error is retained outside the full queue.
- Exceeding the total generated-byte limit stops generation with `output_limit`.
  Buffered malformed tool output is subject to the same limit.

After SSE headers have been sent, errors appear as an OpenAI-shaped `error` event
followed by `[DONE]`; the HTTP status remains 200. No successful finish event is
fabricated. Completed tool calls emitted before an error remain part of the
stream. Clients must treat a failed/truncated stream as incomplete.

Queue/request deadlines are also enforced by the response receiver, so expiration
does not have to wait for a long compute operation to return. Cancelled/expired
queue entries are removed before slot selection. Shutdown stops admission,
cancels generation and allows up to ten seconds for HTTP draining before leaving
the server runtime. Compute-resource cleanup still waits for any in-flight
operation to finish.

## Metrics

`GET /metrics` returns JSON with:

- readiness, version and resolved serving limits;
- admitted, queued and active request gauges;
- input-byte and prompt-token reservations;
- accepted, rejected, completed, cancelled and failed request counters;
- generated/cached tokens and repaired/malformed/unknown tool-call counts;
- Linux process RSS, or `null` when unavailable;
- `tokenizer_cache`: entry count, estimated retained bytes, byte budget, hits and misses;
- bounded timing histograms in milliseconds.

Timing keys include `json_parse`, `prompt_preprocessing`, `queue`, `cache_restore`, `prefill`,
`decode`, `time_to_first_token`, `time_to_first_output` and `request`.
The first-token measurement ends at the first model sample, including EOS for
an empty completion. First-output time ends when a content/reasoning/tool delta
is first enqueued. Neither measures arrival at a remote client. Request timings
end when generation completes/fails or the final accounting owner is cancelled;
they do not include downstream network delivery time after generation completes.

Each histogram contains `count`, `sum_ms`, `max_ms`, upper bucket bounds and
non-cumulative bucket counts. Its last bucket is overflow. Percentiles can be
estimated from these buckets; they are not exact per-request percentiles.
`p50_upper_bound_ms` and `p95_upper_bound_ms` expose those bucket bounds; `null`
means an empty histogram or a percentile in the overflow bucket.
Counters reset on process restart. No prompt text, tool arguments or unbounded
per-request labels are retained in diagnostics.

The exact-piece BPE cache has 16 independently locked shards with a combined
16 MiB estimated budget. Each shard evicts its oldest inserted entries when full;
pieces larger than 4096 bytes bypass it. Hits share an immutable token array.
The byte estimate includes both owned keys, token storage and conservative
entry overhead; it is not an allocator/RSS measurement. Hit/miss counters cover
cache-eligible lookups only. SentencePiece encoding does not use this cache.
Eviction changes performance, never token IDs.

`accepted_requests` counts successful admission reservations. `rejected_requests`
includes both admission refusals and invalid requests rejected after admission,
so these counters are not disjoint. Queue/prefill timing samples cover requests
that reached those milestones; requests that expire earlier still contribute to
terminal counters and the overall request histogram.

## GGUF validation

Loading validates checked integer conversions, dimension products, row/block
alignment, byte ranges, non-overlapping tensor regions, unique tensor/metadata
names and UTF-8 strings. Unsupported quantization is reported explicitly rather
than treated as a zero-byte tensor. Invalid files fail before tensor slicing or
GPU upload. Metadata values and string sizes have bounded parsing budgets.

## Verification

Ordinary CPU-only tests exercise byte/token/admission limits, HTTP and SSE errors,
unfinished uploads, unavailable readiness, independent consumers, receiver-side
deadlines and malformed/truncated GGUF fixtures. Existing cache, tokenizer,
protocol and numerical regressions remain part of the test suite.

```bash
cargo test --no-default-features
cargo test --features cuda
```

CUDA-feature unit tests do not replace physical GPU acceptance.

The initial T4 acceptance compared the installed 0.2.6 binary with 0.2.7 using
Qwen3 0.6B Q8_0, Qwen3.5 2B Q4_K_M and Ministral 3 8B Q8_0. Deterministic text
and tool responses matched, and repeated requests retained prefix reuse.
Overload returned 429, a queued request expired with 503, cancellation released
its reservations and a subsequent request succeeded. A scripted slow-reader
test stopped only the affected generation and still served another request;
observed RSS growth in that run was about 2.9 MiB. These are bounded acceptance
cases, not a general throughput or language-quality benchmark.
