# Mistral models

[Documentation](README.md)

## Supported models

| Family | GGUF architecture | Tokenizer | Native context | Tools |
| --- | --- | --- | --- | --- |
| Mistral 7B Instruct v0.2 | `llama` | SentencePiece BPE | 32768 | No |
| Mistral 7B Instruct v0.3 | `llama` | SentencePiece BPE | 32768 | JSON tool calls |
| Ministral 3 3B/8B Instruct 2512 | `mistral3` | Tekken BPE | 262144 | `[TOOL_CALLS]name[ARGS]json` |

Support covers text chat, CPU, CUDA, mixed CPU/GPU execution, streaming responses,
prefix reuse, memory planning and automatic hardware-profile optimization.
Ministral 3 is used as a text model; an image projector is not required.

This does not add Mixtral, Mistral Large, older sliding-window Mistral variants,
or image/audio inference. Unsupported sliding-window, MoE, bias, adaptive-norm
and RoPE-factor variants are rejected rather than executed as ordinary dense models.
The `llama` architecture name alone does not establish compatibility with other
Llama-derived families or their chat templates.

## Catalog and startup

Available IDs:

- `mistral-7b-v0.2-q4_k_m`
- `mistral-7b-v0.3-q4_k_m`, `mistral-7b-v0.3-q8_0`
- `ministral-3-3b-q4_k_m`, `ministral-3-3b-q8_0`
- `ministral-3-8b-q4_k_m`, `ministral-3-8b-q8_0`

For measured configuration with at least 32k context:

```bash
lmrs --optimize --model ministral-3-3b-q4_k_m
lmrs --optimize --model mistral-7b-v0.3-q4_k_m
```

The wizard needs a terminal and a free API endpoint. Download approval, final
confirmation and configuration backups follow the [usual workflow](optimize.md).
It fixes the selected artifact, including its existing quantization. It never
rewrites model weights or silently substitutes a lower-precision GGUF.

Ordinary selection and local files work too:

```bash
lmrs run ministral-3-3b-q4_k_m
lmrs --model /path/to/Mistral-7B-Instruct-v0.3.gguf --memory-plan
```

Context capacity depends on available RAM/VRAM. Dense Mistral models have
full-attention KV in every layer, so their long-context cache can be larger than
that of a similarly sized Qwen3.5 hybrid. Use exact memory planning rather than
assuming a smaller parameter count guarantees a complete GPU fit.

## Chat and tools

The API chooses the matching Mistral protocol automatically. Send normal
OpenAI-style `messages`, `tools`, `tool_calls` and `tool_call_id` fields.

- Leading `system` and `developer` messages are combined into the model's system
  prompt. Qwen thinking tags are not injected into Mistral Instruct prompts.
- Adjacent user messages are combined, in order, into one native user turn.
  This includes a wrapped OpenCode tool-catalog update followed by a user request.
  Their text is joined with a blank line; no assistant reply is fabricated.
- A completed group of tool results may be followed by an assistant continuation
  or a new user turn, including a wrapped instruction update. Every outstanding
  call must have its matching result before that transition. Combining user
  messages does not bypass pending-call or result-ID validation.
- Mistral v0.3 uses nine-character IDs in its native prompt. Longer client IDs
  are mapped consistently inside the prompt, preserving result associations.
- Generated API IDs are nine alphanumeric characters from a process-seeded
  sequence. IDs already present in the request history or current response are
  reserved and skipped, including when a conversation continues after restart.
  Legacy IDs reused in separate completed tool groups are remapped independently.
  Duplicates within the same group, unmatched results and repeated results remain
  errors.
- Ministral 3 uses its native tool-name/arguments markers. Complete JSON objects
  can be emitted while streaming. At natural EOS, a recognized nonempty name
  with invalid argument JSON is also emitted as a structured call when tools are
  enabled. Its argument string is preserved verbatim for client validation;
  lmrs does not rewrite commands or execute tools.
- Complete calls with an unknown function name remain structured `tool_calls`
  when tools are enabled. The client can reject the name and return a tool error
  to the model. Logs count these as `unknown_tool_calls`; names are not replaced
  with guessed tools. An empty active tool set prevents structured Mistral calls.
- Clients must reject invalid JSON or schema-incompatible values before tool
  execution and return the error to the model. Rejected calls and matching error
  results can be replayed; native invalid argument text is preserved in history.
- Buffered arguments cut off by a token/context limit or a request stop string
  remain text. Missing names and malformed v0.3 JSON envelopes also remain text.
  Invalid JSON is counted as `malformed_tool_calls`, including when forwarded
  for client feedback. Scalar/array arguments wait for EOS in the native format
  and are left to the client's schema validator.
- Mistral v0.2 rejects tool requests with HTTP 400; use v0.3 or Ministral 3.
- Multimodal input is rejected by the text API.

The renderer implements these supported text protocols directly. It does not
execute arbitrary embedded Jinja templates or inject a vendor default system
message when the request has none.

## Numerical implementation

Both families use dense GQA/SwiGLU blocks without Qwen3 Q/K normalization.
GGUF Q/K matrices use adjacent-pair rotary layout, handled consistently on CPU
and CUDA. Ministral 3 additionally uses native YaRN, the GGUF YaRN log multiplier,
and position-dependent query temperature scaling. Its 3B model has tied output
embeddings and a query width different from its hidden width.

SentencePiece reads vocabulary scores and byte-fallback tokens directly from
GGUF. Tekken uses its own Unicode pre-tokenizer and whole-piece lookup before BPE
merging. Mistral text is not subjected to Qwen's NFC normalization. BOS/EOS and
tool-control token handling are model-specific.

## Validation

The initial Mistral acceptance passed 81 ordinary tests in each CPU-only/CUDA
build. Additional checks covered:

- 81 tokenization cases against llama.cpp's GGUF SentencePiece tokenizer and
  Mistral's official Tekken `tokenizer.json`: multilingual text, combining marks,
  whitespace, byte fallback, chat/tool markers and long pieces.
- Independent llama.cpp probability checks for three synthetic dense models and
  the real Ministral 3 3B / Mistral 7B v0.3 artifacts. Synthetic differences were
  below `1e-7`; the largest measured trained-model probability difference was
  `0.000476`. The reference expanded source weights to F16 to avoid its extra
  INT8 activation quantization; lmrs used the original Q4_K_M files. This test
  did not modify the source GGUF artifacts.
- Physical P620 tests of full CUDA and mixed execution with F32/Q8 synthetic
  weights, GQA, tied/untied output, chunked prefill and decode. The fixture's
  temperature-scaling boundary is deliberately short so both sides are exercised.
- Trained 32k-capacity CPU/GPU comparisons: Ministral 3 3B with all 26 layers on
  GPU and some KV in RAM; Mistral 7B v0.3 with 22 CPU / 10 GPU layers. The largest
  measured probability differences were `0.000610` and `0.000025`, respectively.
- HTTP arithmetic, Unicode prompts, exact-prefix reuse, function calls, tool
  results and streaming tool calls passed for both downloaded models at 32k.
- A full fixed-model optimizer run with a synthetic Ministral GGUF completed
  22 probes, preserved the 32k floor, backed up the isolated configuration and
   started a working API. Benchmark prompts used the Mistral text protocol.
- Deterministic YaRN/temperature checks at positions through 262143, plus
  fragmented tool JSON, tool-result association and malformed-call handling.

The updated compatibility suites pass in CPU-only and CUDA-enabled builds. HTTP
regressions replay captured instruction updates and histories containing IDs
reused by older servers, while rejecting ambiguous duplicates within one group.
A trained-model CPU HTTP test continued across a real process restart with
distinct nine-character IDs and accepted a legacy completed-ID reuse history.
An isolated OpenCode test used a scripted GGUF fixture: its unknown tool call
became a model-visible `tool.execution` error, and the next model request included
that error. The loop completed on the fixture's acknowledgement. The same test
verified that `tool_choice: "none"` prevents structured calls.

A second scripted fixture emits a `shell` call with unescaped quotes in its
arguments. HTTP and SSE preserve those bytes. OpenCode returns `tool.input-json`,
records `executed: false` and supplies the original input excerpt in its error;
the fixture acknowledges that error on the next request. OpenCode replays the
rejected call with `{}` arguments and retains the raw input in error metadata.
Separate token-limit, stop-string, disabled-tool and absent-tool cases emit no
structured calls and never execute the shell canary. OpenCode retries the
token-limit case twice, then reports `output-limit`, with no tool execution.

Optional regression commands:

```bash
cargo test --no-default-features
cargo test --features cuda
cargo test --features cuda mistral_cuda_and_mixed_match_cpu -- --ignored
LMRS_MISTRAL_MODEL=/path/to/model.gguf \
  cargo test --release --features cuda mistral_trained_cuda_matches_cpu -- --ignored
LMRS_MISTRAL_TOKEN_VECTORS=/path/to/token-vectors.json \
  cargo test mistral_tokenizers_match_external_references -- --ignored
LMRS_MISTRAL_LOGITS=/path/to/inference-vectors.json \
  cargo test --release mistral_matches_reference_probabilities -- --ignored
```

The 8B model's GGUF metadata and tensor layout were inspected; trained-weight
physical acceptance uses 3B and 7B. These checks do not establish filled-262k
throughput or broad language/agent quality.

Mistral 7B v0.3 produced prose instead of a tool call on one instruction-heavy
weather request in both lmrs and the`independent reference. A direct weather
question and the official model-card tool example generated native tool calls.
Protocol support does not guarantee that every prompt will trigger a tool.

### Inspected artifacts

| Repository | Revision | Q4_K_M bytes |
| --- | --- | ---: |
| `TheBloke/Mistral-7B-Instruct-v0.2-GGUF` | `3a6fbf4a41a1d52e415a4958cde6856d34b2db93` | 4368439584 |
| `bartowski/Mistral-7B-Instruct-v0.3-GGUF` | `61fd4167fff3ab01ee1cfe0da183fa27a944db48` | 4372812000 |
| `unsloth/Ministral-3-3B-Instruct-2512-GGUF` | `7564922f37fa5bbb62b87f09a55c12f1f91d7a6a` | 2146497824 |
| `unsloth/Ministral-3-8B-Instruct-2512-GGUF` | `3731507ec3e867db16d620f73e14d689125758f4` | 5198386720 |

The two downloaded acceptance artifacts matched their published SHA-256 hashes.
The regular catalog downloader follows each repository's current `main` revision.
