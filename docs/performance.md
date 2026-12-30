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

Model/hardware-specific measurements:

- [lmrs 0.2.0 on Pascal/P620](pascal-cuda.md#lmrs-benchmark), with an independent
  reference benchmark reported separately.
- [Qwen3.5-2B CPU throughput and memory](qwen35-2b.md#local-throughput-and-memory).
- [Long-context validation](testing.md#long-context-validation), including
  capacity, transport and cache checks that do not establish model quality.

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
