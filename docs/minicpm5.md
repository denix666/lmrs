# MiniCPM5 text inference

[Documentation](README.md)

## Supported model

MiniCPM5-2B uses the existing dense Llama/GQA CPU, CUDA and mixed execution
paths. Its official GGUF identifies the architecture as `llama` and the
pre-tokenizer as `minicpm5`; this combination selects a separate chat protocol,
rather than treating the model as Mistral.

Catalog IDs:

- `minicpm5-2b-q4_k_m` — 1,561,318,368 bytes.
- `minicpm5-2b-q8_0` — 2,679,710,688 bytes.

The model has 2,516,756,480 parameters including embeddings, 42 layers, hidden
width 2048, 16 query heads, 2 KV heads of width 128 and 131072-token native
capacity. Text, reasoning and native function calls are supported.

## Launch and optimization

Stop an existing server on the same endpoint before starting the wizard:

```bash
lmrs --optimize --model minicpm5-2b-q4_k_m \
  --quality-profile agent --ctx-size 32k
```

The explicit model ID preserves the selected artifact. The wizard measures its
hardware settings and temperature, requests confirmation, backs up the previous
configuration and starts the server. Subsequent ordinary service launches reuse
the saved profile.

For an explicit single-GPU profile:

```bash
lmrs serve --model minicpm5-2b-q4_k_m --backend cuda \
  --ctx-size 32k --slots 1 --gpu-weight-type native --kv-cache-type f16
```

Use `--thinking` to enable reasoning by default, or send `enable_thinking: true`
in an individual API request. With thinking disabled, the prompt ends with an
empty closed thinking block. With thinking enabled, it ends with an open
`<think>` block and generated reasoning is returned as `reasoning_content`.
Provided assistant reasoning in history is preserved by the native template.

At 32768 tokens, F16 KV alone needs **1.3125 GiB per slot**, in addition to model
weights and workspace. A 4 GiB GPU therefore needs careful context/slot planning;
the 128k native limit is not a promise that full-capacity KV fits in VRAM. Use
the optimizer or explicit RAM offload when necessary. Capacity remains fixed
for a running server.

## Tokenization and tools

- Byte BPE without NFC normalization. Unicode numbers are isolated in groups
  of at most three before word/punctuation splitting.
- The chat template supplies `<s>` exactly once; automatic BOS insertion is off.
  Both `</s>` and `<|im_end|>` terminate generation.
- Native calls use `<function name="..."><param name="...">...</param></function>`.
  XML structural tokens remain visible to the streaming parser.
- CDATA protects multiline values and literal XML delimiters. XML entities,
  JSON values and the Python literal subset used by the official history
  template are decoded without executing expressions.
  History rendering additionally escapes attribute values, protects nested
  XML-sensitive literals and splits CDATA terminators to keep those cases
  well-formed.
- Argument strings remain strings when their schema declares a string type,
  string constant or string-only enum. Unknown complete calls are forwarded to
  the client; malformed/truncated XML is surfaced as content. Duplicate
  parameters are rejected rather than overwritten.
- A completed call of an advertised function may recover exactly one missing
  space in `<functionname=...>`. The name/arguments are preserved and the repair
  counter is incremented. Unknown functions and unfinished calls are not repaired.
- Parallel tool results are associated by API call ID and then rendered in the
  original call order. Tools remain client-executed.

`tool_choice`, `parallel_tool_calls`, `constrain_tools`, JSON Schema output and
HTTP/SSE use the shared server contracts. Constrained MiniCPM5 tools use the
[native XML schema subset](structured-output.md#native-xml-subset). String values
may use plain text or CDATA; complex JSON arguments use CDATA. Literal `]]>` is
excluded from the constrained raw-string payload. The independent validator
still checks every parsed call before successful delivery.

## Reference artifacts

| Artifact | Pinned revision |
| --- | --- |
| [Official tokenizer/template/configuration](https://huggingface.co/openbmb/MiniCPM5-2B) | `d51d4c66ed6602a87bb6db31e61f0517e04cac22` |
| [Official GGUF repository](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF) | `8ad02b786ab81e33d465e1c80562640c55ab2877` |

Q4_K_M SHA-256:
`ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd`.

The pinned GGUF embeds an older tool-history template with different call
insertion logic. `lmrs` follows the corrected official Hugging Face template
at the revision above. Raw-token inference references avoid this template
difference when comparing probabilities.

## Verification

Independent tokenization/template fixtures are generated with Hugging Face
Tokenizers and the unmodified pinned Jinja template: 175 text cases and 28 chats,
including Unicode, decomposed accents, number grouping, reasoning, typed tool
arguments and tool results.

The optional trained-model tests consume those fixtures and an independent
llama.cpp probability reference. GPU acceptance checks prefill, teacher-forced
decode and cache replay in full CUDA and mixed modes at 32k capacity.

CPU acceptance passed six prompts and 22 teacher-forced positions against
llama.cpp with an independently expanded F16 copy of the same Q4_K_M artifact.
The largest observed top-20 probability difference was 0.001809 and the largest
top-20 L1 difference was 0.004018, within the existing 0.003/0.01 reference
tolerances. The F16 reference avoids llama.cpp's quantized-activation path;
`lmrs` continues to read the original Q4_K_M file. Official Qwen3.5 and
Mistral/Ministral tokenizer regressions also pass.

```bash
LMRS_MINICPM5_REFERENCE=/path/to/reference-directory \
  cargo test --locked --release --no-default-features minicpm5 -- --ignored --nocapture
LMRS_MINICPM5_MODEL=/path/to/MiniCPM5-2B-Q4_K_M.gguf \
  cargo test --locked --release --features cuda \
  minicpm5_trained_cuda_and_mixed_match_cpu -- --ignored --nocapture
```

Ordinary tests cover XML/CDATA stream boundaries, typed literals, duplicate
parameters, unknown-tool feedback, truncated calls, disabled tools, constrained
generation and HTTP/SSE delivery without downloading model weights.

### Physical acceptance and observations

The complete release gate passed **146 ordinary tests** in each CPU-only and
CUDA-feature build, with warnings denied. Trained Q4_K_M acceptance on a Tesla
T4 passed CPU/CUDA and 21-CPU/21-GPU mixed numerical comparisons, chunked prefill,
teacher-forced decode and replay at 32k capacity. HTTP and SSE checks passed
native/forced tools, tool-result continuation, unknown-tool error history,
structured JSON, reasoning and repeated-request equivalence.

Held-out `agent` validation at temperature zero, seeds 42/2027:

| Mode | Completed correct cases | Syntax repairs |
| --- | ---: | ---: |
| Free native generation | 4/4 | 2 missing function/attribute separators |
| Constrained tools | 4/4 | 0 |

Before the bounded separator repair, the free-mode discovery cases failed on
`<functionname=...>`. The successful scores include recovery of those malformed
frames; they are not evidence of perfect raw-format compliance. This small suite
does not establish general coding-agent quality.

Single-process T4 observations used 8 CPU threads, native Q4_K_M weights, F16 KV,
one slot and 32768-token capacity. The GPU memory plan was **3.13 GiB** with all
42 compute/KV layers resident.

| Encoded prompt | Decode steps | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 160 | 10 | 527.9 | 39.27 |
| 4570 | 10 | 917.9 | 27.11 |

These are single-run, EOS-limited observations, not a statistical comparison or
P620 measurements. Catalog speed estimates are likewise not measured throughput.
