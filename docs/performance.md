# Performance and benchmarking

[Documentation](README.md)

## Running benchmarks

`lmrs bench` measures prompt processing and decode separately; see the
[CLI reference](cli.md) for its options. Run isolated benchmarks with the same
model artifact, thread count, context, weight format and KV format when comparing
backends. Record the actual encoded prompt length, which can differ from the
requested synthetic prompt size.

Set `LMRS_PROFILE=1` when benchmarking to print per-quantization-type matmul
and attention time breakdowns.
For generation diagnostics, `LMRS_TRACE_TOKENS=1` logs emitted token ids,
GGUF token types and raw decoded bytes before output parsing, including EOS.

The benchmark sizes its KV cache from the encoded prompt length. Its decode
rate counts decode forward passes, excluding the first token sampled from
prefill logits.

## Version 0.2.9 execution changes

- Greedy sampling without repetition adjustment reads logits directly. Other
  sampling paths reuse per-request buffers. Top-k uses partial selection with
  token-ID tie breaking; full-vocabulary top-p uses stable probability radix
  sorting at 4096 entries or more. The probability calculations, summation order,
  tie order and PRNG draws match the 0.2.8 reference implementation.
- Long byte-BPE pieces (64 bytes or more) use a linked-symbol priority queue.
  All occurrences of the selected pair merge left to right before newly formed
  pairs become eligible, including non-topological merge tables. Short pieces
  retain the original algorithm. Special-token scanning skips ordinary bytes.
- The tokenizer uses a byte-bounded shared cache; see [metrics](serving.md#metrics).
  Grammar masks and sampler storage are retained only for the active generation.
  Host memory planning reserves per-slot generation buffers and the tokenizer
  cache budget explicitly.
- Each CUDA worker caches loaded kernel functions and reuses attention scratch
  at its observed high-water mark. The memory-plan check precedes growth. A PTX
  kernel resets active softmax state on every group; score/probability/output
  buffers are overwritten before reading. Fully written GEMM and selected kernel
  outputs no longer receive a redundant zero fill. CUDA event tracking and
  cross-stream ordering remain enabled.

These changes preserve stored weight/KV formats and numerical precision.
Retained GPU scratch is included in the existing score/activation workspace
budget. It can keep more VRAM resident after a long request, while avoiding
repeated allocations on subsequent requests.

### Reproducing CPU microbenchmarks

The ignored tests contain frozen full-sort/full-scan reference paths and check
output equivalence before reporting timings:

```bash
cargo test --locked --release --no-default-features benchmark_sampling_paths -- --ignored --nocapture --test-threads=1
LMRS_TOKENIZER_MODEL=/path/to/model.gguf \
  cargo test --locked --release --no-default-features benchmark_bpe_paths -- --ignored --nocapture --test-threads=1
```

Run multiple times on an otherwise idle host and compare medians. These measure
sampling or individual cold BPE pieces, not whole-model generation or warm-cache
tokenization. Integration measurements must additionally compare actual token
counts, generated output, model artifacts and identical placement settings.

### CPU microbenchmark observations

Measured on an Intel Core i7-10850H with Rust 1.101.0 release builds. Values are
medians of five separate runs after concurrent builds completed. Sampling uses
128000 logits and 128 draws per case; BPE uses the Qwen3.5 tokenizer metadata.

| Operation | 0.2.8 reference µs | 0.2.9 µs | Speedup |
| --- | ---: | ---: | ---: |
| Greedy, no repetition penalty | 172.95 | 155.89 | 1.11× |
| Plain categorical, temperature 0.4 | 1387.00 | 1350.66 | 1.03× |
| Top-k 40, top-p 0.95, temperature 0.7 | 4688.59 | 1339.41 | 3.50× |
| Top-k 128, top-p 0.3, penalty 0.8 | 4767.28 | 1327.13 | 3.59× |
| Full-vocabulary top-p 0.95, penalty 1.2 | 4946.76 | 2590.93 | 1.91× |
| Short BPE piece, 16 bytes | 2.35 | 2.31 | 1.02× |
| Repeated Chinese BPE piece, 12600 bytes | 5141.13 | 1719.60 | 2.99× |
| Synthetic Latin BPE piece, 16384 bytes | 4084.30 | 2543.16 | 1.61× |

Small differences on greedy/categorical/short-piece paths are sensitive to clock
and timing noise. The larger sorting/long-piece improvements are isolated CPU
cost reductions, not end-to-end generation speedups.

### Correctness gates

The regular release suites include 140 tests in each CPU-only/CUDA-feature build.
Sampler regressions compare exact token IDs and PRNG state against the frozen
0.2.8 algorithm, including probability ties, masks, vocabulary sizes through
128000, changing sizes/parameters and the 256-token repetition window. BPE
regressions compare with a full-scan reference on overlapping pairs and shuffled
merge ranks. Official Qwen3.5 and Mistral/Ministral tokenizer vectors also pass.

Physical-GPU checks include native weight kernels, CPU/CUDA/mixed logits,
teacher-forced decode, prefix/turn replay, slot isolation and a tiled 512k-token
attention fixture. The new scratch test poisons retained buffers with NaNs,
then changes query sizes, positions and slots for resident/RAM-backed F16 and
Q8 KV. Outputs must remain finite and exactly match the unpoisoned invocation.
The 512k fixture is a small synthetic attention test, not a full-model capacity
or throughput claim. Multi-device coverage on a single T4 uses logical partitions;
tests requiring two physical GPUs need separate hardware.

All 22 available single-GPU CUDA integration tests passed. The logical-stage
fixture was updated to declare its existing workspace allowance rather than
zero, as the new pre-allocation check correctly rejects a zero allowance.
The three tests requiring two physical GPUs were not run on the T4 host.

HTTP/SSE comparisons on Qwen3 0.6B, Qwen3.5 2B and Ministral 3 8B matched the
baseline for greedy text, seeded top-k/top-p sampling, native/forced tool calls
and JSON Schema output. Tool-result continuation and tokenizer-cache metrics
also passed. The held-out `agent` suite retained identical per-case pass/fail
results in free and constrained modes: Qwen3.5 2B **4/4**, Ministral 3 8B **2/4**
in each mode. The existing Ministral task failures remain; these small suites
check regression, not general model quality.

### Paired inference measurements on Tesla T4

The 0.2.8 baseline and 0.2.9 candidate used the same model files, 8 CPU threads,
32768-token capacity, native GPU weights, F16 KV, a 12000 MiB GPU budget and
explicit RAM offload. Measurements below are medians of three independent
process runs, alternating baseline/candidate order. Loading is excluded from
prefill/decode rates. Each pair produced identical text, encoded prompt length
and decode-step count. Generation requested up to 32 tokens and could stop at EOS.

| Model / backend | Encoded prompt | Decode steps | Prefill tok/s, old → new | Decode tok/s, old → new |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 0.6B Q8_0 / CUDA | 589 | 10 | 2813.2 → 3185.7 | 90.05 → 96.87 |
| Qwen3 0.6B Q8_0 / CUDA | 4569 | 10 | 2682.2 → 3128.5 | 61.24 → 64.24 |
| Qwen3.5 2B Q4_K_M / CUDA | 588 | 27 | 779.0 → 893.8 | 53.06 → 54.46 |
| Qwen3.5 2B Q4_K_M / CUDA | 4568 | 21 | 895.0 → 1002.4 | 47.72 → 47.25 |
| Ministral 3 8B Q8_0 / CUDA | 580 | 31 | 267.8 → 305.0 | 9.94 → 9.90 |
| Ministral 3 8B Q8_0 / CUDA | 4560 | 31 | 259.4 → 294.1 | 5.85 → 5.91 |
| Qwen3 0.6B Q8_0 / CPU | 589 | 10 | 178.4 → 176.6 | 16.35 → 16.72 |
| Qwen3.5 2B Q4_K_M / CPU | 158 | 31 | 55.3 → 55.4 | 7.20 → 7.31 |

CUDA prefill improved by 12–17% on these cases. Decode improved by 5–8% on the
small Qwen3 model; differences for the other models and CPU runs were small
(roughly −1% to +3%). These short EOS-limited decode samples do not establish
a general decode-speed improvement. Ministral used GPU compute with 13 of 34
KV layers backed by RAM; transfer/weight traffic remains significant.

Whole-process RSS and process VRAM were sampled approximately every 200 ms
(plus `nvidia-smi` overhead), including model loading. The maximum over three
longer-prompt runs was:

| Model | RSS MiB, old → new | VRAM MiB, old → new |
| --- | ---: | ---: |
| Qwen3 0.6B | 972.4 → 977.7 | 4338 → 4402 |
| Qwen3.5 2B | 1620.3 → 1619.1 | 1842 → 1874 |
| Ministral 3 8B | 10670.3 → 10677.3 | 11602 → 11666 |

Short-prompt sampled VRAM was unchanged. Retaining scratch increased observed
longer-prompt VRAM by 32–64 MiB; this is an allocation-overhead optimization,
not a lower-peak-VRAM claim. Sampling can miss brief peaks, and CUDA allocator
pools affect resident memory. The bounded tokenizer cache is tested separately
under concurrent eviction/churn.

An additional single paired run per model crossed the full 16384-token
attention tile with the same 32768-token capacity. Encoded lengths were 18219,
18218 and 18210 tokens respectively; generated text and decode-step counts
matched exactly. Sampled peak VRAM stayed below the 12000 MiB budget:

| Model | VRAM MiB, old → new | Candidate RSS MiB |
| --- | ---: | ---: |
| Qwen3 0.6B | 4434 → 4530 | 987.1 |
| Qwen3.5 2B | 1842 → 1874 | 1632.6 |
| Ministral 3 8B | 11634 → 11794 | 10715.7 |

These runs exercise scratch growth and multiple attention blocks, including
RAM-backed KV. They are memory/correctness acceptance, not repeated performance
statistics. In particular, Ministral decode at this length remained around
1 token/s with both versions; the prefill optimization does not remove the
long-context offload bottleneck.

Nsight Systems 2022.4.2 captured baseline `.qdstrm` traces, but its missing
importer prevented CUDA API/kernel summaries. The table uses unprofiled paired
runs; it does not attribute the gain to any single kernel or host-side change.

## Qwen3.5-9B on a Quadro P620

The pinned [Qwen3.5-9B Q4_K_M artifact](models.md#qwen35-9b-q4_k_m) was tested on
an i7-10850H with a 4 GiB Quadro P620 and about 31 GiB system RAM. The existing
inference service was temporarily stopped for these sequential runs and restored
afterward. Both backends used F16 KV, six CPU threads, one slot, 16384-token
capacity and 4096-token attention blocks. GPU weights used native storage.
Automatic placement selected 14 CPU / 18 GPU layers.

| Encoded prompt tokens | CPU prefill tok/s | Mixed prefill tok/s | CPU decode tok/s | Mixed decode tok/s | Decode steps |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 159 | 8.4 | 14.1 | 1.61 | 2.30 | 50 |
| 589 | 10.3 | 17.1 | 1.59 | 2.11 | 31 |

The short run requested up to 64 generated tokens and stopped at EOS. The
longer run requested 32 tokens. Decode counts exclude the first token sampled
from prefill. These are single-run observations; they do not establish latency
for a full OpenCode agent prompt or throughput across the full context window.

The 16k mixed plan reserved 4.23 GiB RAM and 3.87 GiB VRAM. A separate HTTP run
successfully loaded 45000-token capacity and two slots, selecting 21 CPU / 11 GPU
layers with plans of 6.83 GiB RAM and 3.88 GiB VRAM. These are planning estimates,
not measured peak RSS/VRAM. Fully GPU-resident placement was rejected on the P620.

### Correctness and tool-use observations

- Seven trained-model CPU/mixed comparisons, including teacher-forced decode
  and next-user checkpoint replay, passed. Maximum observed logit error was
  `0.025124`, RMSE `0.003115`, and probability total variation `0.000626`.
- HTTP arithmetic, SSE, exact-prefix reuse and ordinary dialogue continuation
  passed. Exact repeats reused 134/135 prompt tokens, the next user turn reused
  131/163, and a turn after a weather-tool round trip reused 281/383.
- Three short Russian capital questions returned Vilnius, Riga and Tallinn
  correctly. These are smoke observations, not a factual-accuracy benchmark.
- Direct function calling passed the controlled weather-tool call/result test.
- **Code Mode failed both short controlled checks.** The model used
  `require("tools.gridcraft")` during discovery and `require('gridcraft')` after
  an explicit import error, despite instructions that imports are unavailable.
  Those generated programs were inspected, not executed; no GridCraft workbook
  was changed. A larger model did not resolve this specific tool-use problem.

At 45000-token capacity and two slots, the cold 135-token arithmetic request
took 14.01 seconds, its exact SSE repeat 1.76 seconds, and the next user turn
9.85 seconds. The larger model is usable locally but materially slower than the
existing 2B GPU deployment. Its capacity and numerical checks do not establish
reliable autonomous behavior in a full agent workflow.

## CUDA on NVIDIA Tesla T4 (FP16 baseline)

Measured before the long-context/Q8/offload changes on a Tesla T4 (16 GB class), driver 535.274.02, CUDA 12.0, with a
16-vCPU Xeon Gold 6246 host. Short benchmarks used a 159-token encoded prompt
and requested 32 output tokens (generation can stop earlier at EOS):

| Model | CPU prefill | CUDA prefill | CPU decode | CUDA decode |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B Q8_0 | 165 tok/s | 1345 tok/s | 17.7 tok/s | 77.2 tok/s |
| Qwen3-4B Q4_K_M | 41.8 tok/s | 749 tok/s | 6.3 tok/s | 24.9 tok/s |

HTTP/SSE tests used context 16384, two slots and a 6631-token synthetic prompt
ending in `hello`, producing a nine-token greeting:

| Model | Cold full reply | Warm full reply | VRAM after loading |
| --- | --- | --- | --- |
| Qwen3-0.6B Q8_0 | 2.15 s | 0.17 s | 4848 MiB |
| Qwen3-4B Q4_K_M | 6.83 s | 0.62 s | 12432 MiB |

These latency measurements start after model loading and do not include model
download/upload or a remote client network round-trip. Warm requests reused
6630 of 6631 input tokens. Scratch allocations can increase VRAM while running.
Results depend on hardware, clock/power state, prompt length and concurrency.

## CPU measurements

Measured on an Intel Core i7-10850H (6 cores / 12 threads, 31 GiB RAM, Manjaro)
using `lmrs bench --tokens 32 --prompt-tokens 128` (historical short-prompt
measurements; throughput depends on CPU power/thermal state):

| Model | Size | Quant | Prefill | Decode |
| --- | --- | --- | --- | --- |
| Qwen3 0.6B | 0.6 GiB | Q8_0 | ~107 tok/s | ~19 tok/s |
| Qwen3 4B | 2.3 GiB | Q4_K_M | ~27 tok/s | ~5.2 tok/s |

Decode throughput is memory-bandwidth bound: each token streams every active
weight once. The 4B `Q4_K_M` model reads about 2.49 GB per token (including the
tied Q6_K output matrix); even at the measured ~18 GB/s streaming bandwidth the
bandwidth-only ceiling is about 7 tok/s under those measured conditions.
Smaller models can exceed 15 tok/s with short contexts; longer contexts add KV
traffic and attention work, so this is not a long-context throughput guarantee.

## CPU long-prompt measurements (before long-context changes)

Qwen3-0.6B Q8_0 on the same CPU, 12 compute threads:

| Check | Before | Optimized |
| --- | --- | --- |
| Direct benchmark, 6689-token prefill | 152.74 s | 82.63 s |
| Long-context decode in that benchmark | 5.15 tok/s | 7.26 tok/s |
| OpenCode `hello`, 6670-token input, effectively cold | ~150 s | 84.21 s |
| Same `hello` in another new OpenCode session, warm prefix | Recomputed | 1.62 s |

The warm OpenCode request reused 6669 of 6670 input tokens; engine prefill took
0.14 s and total engine time was 1.24 s. The effectively cold request reused
only 5 generic opening tokens. End-to-end timings include CLI/client overhead;
session titles were supplied explicitly to isolate chat from title-provider
latency. Both requests used 13 tool definitions through Magpie. Six compute
threads were also tested (90.29 s prefill); the default remains 12 on this CPU.

The cache remains in server memory between sessions. A restart, eviction, or
an early prompt change can make a request cold again. The optimized engine
still spends substantial time on the first full 6.7k-token prompt on this CPU.
Reducing that cold latency further requires less prompt work or faster compute.

HTTP regressions also verified deterministic warm/cold output equivalence,
preserving the long prefix across title requests, divergent/shortened prompts,
parallel slot isolation, and reuse after cancellation during prefill.

Before prefix reuse and the new prefill kernels, an end-to-end
OpenCode → Magpie → lmrs regression run with Qwen3-0.6B Q8_0
accepted the original 6670-token `hello` prompt with 13 tool definitions and
returned a 23-token greeting with `finish_reason=stop`, without compaction.
Prefill took 149.47 seconds and total engine time was 153.56 seconds; concurrent
API/cancellation checks and a benchmark shared the CPU during part of the run.
This is a long-prompt latency measurement, not an isolated throughput benchmark.

See [architecture](architecture.md) for execution details and
[API prefix caching](api.md#prefix-caching) for reuse semantics.
