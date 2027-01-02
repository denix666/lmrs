# Architecture and implementation status

[Documentation](README.md)

## Engine overview

`lmrs` implements its own GGUF loader, Qwen/Mistral/MiniCPM5 inference engine, BPE
tokenizer, sampler, scheduler and OpenAI-compatible HTTP API. It does not link
or shell out to llama.cpp or any C/C++ inference library. Application dependencies
are Rust crates. The optional CUDA backend dynamically loads NVIDIA's driver and
cuBLAS libraries and runs project-owned PTX kernels.

## Supported features

- **Own inference engine**: Qwen3 dense, Qwen3.5 dense hybrid, Qwen3.6 hybrid MoE,
  Mistral 7B v0.2/v0.3, Ministral 3 3B/8B and MiniCPM5-2B text models from GGUF files, CPU inference
  with AVX2/FMA/F16C fused quantized kernels and runtime CPU feature dispatch.
- **CUDA backend**: FP16 or native Q4_K/Q5_K/Q6_K/Q8_0 weights, FP16 activations,
  FP32 GEMM accumulation/reductions/logits, with layer, matrix-row
  or expert placement across one or multiple selected GPUs.
- **Configurable long context**: native/linear/YaRN RoPE, bounded-memory
  attention, F32/F16/Q8 KV storage and optional CUDA KV offload to RAM.
  A capacity planner checks RAM/VRAM without silently reducing context.
- **Quantization support**: `Q4_K_M`, including mixed `Q4_K`, `Q5_K`, `Q6_K`
  and `Q8_0` tensors. Q5_K uses scalar dequantization with panel GEMM for prefill;
  Q4_K/Q6_K/Q8_0 have AVX2 kernels, with scalar fallback on other CPUs.
- **OpenAI-compatible API**: chat completions (SSE and non-streaming), model
  listing and health metadata; see the [API reference](api.md).
- **Model-specific chat features**: Qwen3, Qwen3.5 and Qwen3.6 text templates,
  thinking/reasoning mode (`reasoning_content`), reasoning-history preservation,
  streaming reasoning deltas, tool calling (`<tool_call>` JSON/XML-like parsing,
  `finish_reason: "tool_calls"`), and tool result messages.
  Mistral adds SentencePiece/Tekken text protocols and native tool markers for
  v0.3/Ministral 3; see [Mistral support](mistral.md).
  MiniCPM5 adds its native ChatML/reasoning template and XML/CDATA function calls.
- **Concurrent generation**: multiple KV-cache slots, chunked prefill so long
  prompts do not block other slots, batched decode across active slots.
- **Prefix reuse**: idle slots retain valid K/V data and reuse the longest
  exact token prefix on the next request, including across sessions.
- **Model management**: built-in catalog of supported GGUF models on Hugging Face
  with streaming download (progress, resume-friendly temporary file, disk space
  checks), persistent selection, and hardware/RAM-fit detection.
- **Practical CLI**: `detect`, `models`, `pull`, `run`, `serve`, `bench`,
  `inspect`, `tokenize`; see the [CLI reference](cli.md).

## CPU execution

Prefill dequantizes small weight panels into thread-local scratch space and
multiplies them using the pure-Rust `matrixmultiply` microkernels. Batched
attention uses GEMM for QK and probability/value products with a causal mask.
K/V storage is head-major, making each head's position history contiguous.
Parallelism is managed by the existing Rayon pool, without nested BLAS threads.
Decode and very small batches use the fused quantized/SIMD paths. Prefill chunks
contain up to 128 tokens, reduced to 32 while another slot is decoding.
On x86_64, compute threads flush subnormal f32 values to zero to avoid slow
floating-point assists on negligible attention probabilities.

## GPU execution

The GPU forward pass keeps intermediate tensors on the device and returns only
requested logits to the CPU sampler. Attention batches KV heads using strided
cuBLAS operations and a causal softmax; project-owned PTX handles norms, RoPE,
KV writes, head layout and elementwise operations. The engine joins its worker
on shutdown so CUDA cleanup completes before process teardown.

See [CUDA](cuda.md), [multi-GPU execution](multi-gpu.md), and
[mixed CPU/GPU execution](cpu-gpu.md).

## Source map

| Module | Responsibility |
| --- | --- |
| `gguf.rs` | Memory-mapped GGUF v3 parser (metadata, tensor directory, typed arrays). |
| `quant.rs` | Block formats and scalar dequantizers for Q4_K, Q5_K, Q6_K, Q8_0. |
| `kernels.rs` | Fused quantized decode kernels, panel-dequantized Rust GEMM, checked strided GEMM, runtime CPU dispatch. |
| `tokenizer.rs` | GGUF BPE, Qwen pre-tokenization/NFC, Tekken Unicode segmentation and special tokens. |
| `token_cache.rs` | Byte-bounded sharded exact-piece cache and cache metrics. |
| `sentencepiece.rs` | Mistral SentencePiece BPE from GGUF vocabulary scores, metaspace and byte fallback. |
| `mistral.rs` | Mistral text templates, tool-result association and streaming native tool-call parsing. |
| `minicpm5.rs` | MiniCPM5 template, XML/CDATA calls and bounded typed-literal decoding. |
| `model.rs` | Model loading, dense CPU inference, backend dispatch, cache lifecycle and tiled attention. |
| `hybrid.rs` | Qwen3.5 dense FFN / Qwen3.6 MoE, Gated DeltaNet, gated attention and CPU recurrent state. |
| `options.rs` / `rope.rs` | Persistent context policy, native/linear/YaRN scaling and batch-local rotary tables. |
| `cache.rs` / `memory.rs` | Compact host KV storage, checked capacity estimates and placement planning. |
| `placement.rs` | Per-device layer/row/expert placement with checked memory budgets. |
| `chat.rs` | ChatML template rendering (matching Qwen3 Jinja JSON escaping), message/tool conversion. |
| `parser.rs` | Incremental output parser: think/tool tags split across tokens, stop gate, UTF-8 byte decoder. |
| `protocol.rs` | Shared family-specific prompt, history, reasoning and parser contracts. |
| `constraints.rs` / `schema.rs` | Vocabulary-aware grammar masks and independent offline JSON Schema validation. |
| `sampler.rs` | Temperature, top-k, top-p, repetition penalty, seeded RNG. |
| `engine.rs` | Scheduler thread: request queue, per-slot prefix reuse, chunked prefill, batched decode, cancellation. |
| `startup.rs` | Hardware-aware first-run selection, CLI/config merging, model download and persistent server startup. |
| `optimize.rs` | Fresh hardware-profile search, isolated benchmark workers, verified recommendations and the `--optimize` wizard. |
| `calibration.rs` | Bounded temperature trials, deterministic control checks, native tool validation and reliability-based selection. |
| `quality.rs` | Versioned task profiles, held-out/custom multi-turn scenarios and artifact/suite fingerprints. |
| `config.rs` | Persistent settings, raw snapshots, writer locking, atomic replacement and timestamped optimization backups. |
| `backend.rs` | Persistent compute-device selection and CUDA discovery interface. |
| `cuda.rs` / `cuda_kernels.ptx` / `cuda_hybrid.ptx` / `cuda_quant*.ptx` | FP16/native-quant GPU inference, hybrid kernels, multi-device execution, transfers and cuBLAS integration. |
| `server.rs` | Axum HTTP/SSE layer, OpenAI request/response mapping, streaming. |
| `serving.rs` | Admission leases, bounded output channels, deadlines, cancellation and fixed-size timing diagnostics. |
| `catalog.rs` / `download.rs` | Embedded model catalog, fit estimates, Hugging Face streaming download. |
| `bench.rs` | Direct engine and optimizer benchmarks for prefill/decode, with configured slot allocation. |
| `hardware.rs` | CPU topology, RAM/GPU detection, cgroup v2 memory limits and measured memory bandwidth. |

All modules above are under [`src/`](../src/).

## Limitations and roadmap

- Supported GGUF architectures are `qwen3`, text-only `qwen35`/`qwen35moe`,
  `llama` for Mistral 7B v0.2/v0.3 and MiniCPM5-2B, and text-only `mistral3` for Ministral 3.
  Vision/video, MTP speculative decoding and other model families are future work.
- CUDA supports layer, matrix-row and expert distribution. Attention/KV head
  sharding is not implemented in tensor/expert modes; use layer mode for
  distributed cache capacity. Physical multi-GPU and full trained 35B validation
  are pending; see [multi-GPU acceptance](multi-gpu.md#hardware-acceptance-still-required).
- [Mixed CPU/GPU execution](cpu-gpu.md) places a CPU prefix in RAM and a suffix
  on one NVIDIA GPU. Streaming RAM-resident weights through GPU compute, mixed
  CPU/multiple-GPU execution and other GPU vendors remain future work.
- GPU-native quantized weights support Q4_K/Q5_K/Q6_K/Q8_0. Other GGUF matrix
  formats expand to FP16. KV offload supports F16/Q8.
- Large-context capacity does not guarantee long-context model quality or
  interactive speed. Validate both on representative prompts.
- One active model per server; switching models requires a restart.
- `n > 1`, logprobs and some optional OpenAI parameters are not implemented.
- Tokenization uses each supported family's rules, validated against independent
  Hugging Face or llama.cpp tokenization on multilingual test sets.

See [mixed-backend validation](cpu-gpu.md#validation-commands), [performance](performance.md), and the
[project review](project-review.md) for evidence and prioritized follow-up work.
