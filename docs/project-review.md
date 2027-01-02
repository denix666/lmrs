# Project cleanup and improvement report

[Documentation](README.md)

## Summary

The compiler-warning cleanup addresses unused state, obsolete helpers and
incorrect feature boundaries. The most valuable next steps are bounded request
admission, complete GGUF size validation, and reproducible model/hardware
acceptance. GPU performance work should follow profiling and numerical checks.

The findings below are based on source inspection. Suggested performance gains
are hypotheses to measure, not benchmark results. The own-engine Rust design
remains the basis of the recommendations.

## Cleanup delivered

Baseline `cargo check` reported **15 warnings** with the default CUDA feature
and **23 warnings** with `--no-default-features`; all were `dead_code` warnings.

| Area | Change |
| --- | --- |
| `src/tokenizer.rs` | Stop retaining the construction-only token lookup map and byte-to-Unicode table; remove the unused unknown-token field and placeholder function/import. Construction still uses the local lookup data. |
| `src/gguf.rs` | Remove unused stored relative offsets, alignment/data-section fields and unused accessors. Keep the local calculations and absolute tensor offsets used for loading. |
| `src/engine.rs`, `src/startup.rs` | Remove unused `EngineInfo` vocabulary/load-time fields and the corresponding scheduler argument. Startup still logs load time. |
| `src/model.rs` | Remove the unused cache layer-count copy; move the existing `Model: Send + Sync` assertion into the test module. |
| `src/cuda.rs` | Remove the redundant worker-name copy. Device names remain in memory plans and startup diagnostics. |
| `src/catalog.rs`, `src/main.rs` | Remove the obsolete FP16-only VRAM estimator; show existing catalog context, license and description in the model listing. Catalog context is informational, not a runtime capacity cap. |
| `src/kernels.rs` | Remove unused dispatch wrappers and the unused FP16 helper. The AXPY regression now exercises `axpy_fn()`, as inference does. |
| `src/cache.rs`, `src/hybrid.rs` | Compile CUDA-only upload/planning helpers only with the CUDA feature. |
| `src/main.rs` | Compile GPU placement code for CUDA builds and for tests, preserving pure planner tests in CPU-only builds. |
| `src/parser.rs` | Remove an unused stop-gate accessor and a dummy JSON-macro function; scope the remaining test-only accessor and JSON macro import to tests. |
| `src/download.rs` | Remove the unused human-readable size parser. |
| `scripts/check.sh` | Add a repeatable formatting/check/test/release-build gate for both feature configurations, with compiler warnings treated as errors and a locked dependency graph. |

Unused-code suppression attributes associated with these helpers were removed.
No blanket compiler-warning suppression was introduced. The earlier completed
tool-call recovery and its regressions remain part of the working tree.

## Verification

Local environment: Linux x86_64, Rust 1.101.0.

```bash
bash scripts/check.sh
```

The script checks formatting and all compilation targets, runs ordinary release
tests, and builds release binaries in CPU-only and CPU/CUDA configurations.
It appends `-D warnings` to `RUSTFLAGS` and uses `--locked`. The final artifact is
the CPU/CUDA binary at `target/release/lmrs`.

The complete script finished successfully with **zero compiler warnings**:

| Check | Result |
| --- | --- |
| Formatting | Passed |
| All-targets check, CPU-only | Passed |
| All-targets check, CPU/CUDA | Passed |
| Release tests, CPU-only | 43 passed, 0 failed, 2 ignored |
| Release tests, CPU/CUDA | 43 passed, 0 failed, 17 ignored |
| Release build, CPU-only | Passed |
| Release build, CPU/CUDA | Passed |
| CLI model listing with isolated XDG directories | Passed; context/license/description displayed |
| Patch whitespace and local Markdown links | Passed |

The extra ordinary test compared with the previous 42-test suite is the
existing `Model: Send + Sync` assertion moved into a named test.

CUDA-enabled compilation does not establish GPU runtime correctness. Ignored
GPU/model/reference tests need the fixtures and resources documented in
[multi-gpu.md](multi-gpu.md). Physical multi-GPU and full trained 35B acceptance
remain outstanding. This cleanup's verification is local; historical Ubuntu
and T4 results belong to the earlier validation described in that document.

## Prioritized improvements

Serving admission/output limits, runtime diagnostics, preprocessing isolation and
GGUF structural validation have since been implemented in 0.2.7. The original
findings below are retained as historical context; see [serving reliability](serving.md)
for the current behavior and acceptance scope.

Priorities: **P1** correctness/reliability or acceptance gap, **P2** performance
and maintainability. Effort is relative: small, medium, or large; it is not a
delivery-time estimate.

### 1. Bound admission, queued tokens and streamed output — P1, medium

**Evidence:** [`engine.rs`](../src/engine.rs), `spawn_engine` and
`scheduler_loop`: a 128-entry channel is drained into an uncapped `VecDeque`.
[`server.rs`](../src/server.rs), `chat_completions`: output events use an
unbounded channel. There is no aggregate queued-token budget or queue deadline.

**Impact:** channel capacity does not bound the total request backlog. Large
prompts and slow readers can consume memory outside the inference memory plan.

**Improve:** enforce request-count and token/byte budgets before tokenization
and admission; expire queued requests; define an explicit overload response.
Bound per-request output buffers and cancel persistently slow consumers without
blocking every other slot on the shared inference scheduler.

**Acceptance:** overload and slow-reader tests demonstrate bounded RSS, timely
cancellation and continued progress for healthy requests.

### 2. Complete GGUF checked arithmetic and structural validation — P1, medium

**Evidence:** [`gguf.rs`](../src/gguf.rs), `Gguf::from_mmap` and `align_up`:
dimension products, alignment rounding and `file_offset + byte_len` still use
unchecked arithmetic. [`quant.rs`](../src/quant.rs), `tensor_nbytes`: the final
block-count multiplication is unchecked. Metadata/tensor names overwrite
earlier map entries on duplicates. The reader already has useful count/depth
limits and checked offset advancement, but these do not cover all paths.

**Impact:** malformed dimensions can panic in debug builds or wrap in release
builds before tensor slicing/allocation. Duplicate names can make loading
ambiguous.

**Improve:** use checked conversions/products/sums throughout the loader;
validate zero/unsupported dimensions and block divisibility; reject duplicate
names; distinguish unsupported quantization from invalid tensor sizes.

**Acceptance:** small generated malformed GGUF cases return structured errors
in both debug and release; property/fuzz tests cover boundaries without large
allocations or GPU access.

### 3. Make HTTP parameter semantics explicit — P1, medium

**Evidence:** [`server.rs`](../src/server.rs), `chat_completions`: `tool_choice`
only special-cases `"none"`; a supplied `model` is echoed as the response model
without checking it against the loaded model. Sampling settings are passed
through or clamped rather than uniformly validated. Current server tests
exercise the SSE state machine, not the complete HTTP request contract.

**Improve:** implement supported forced/required tool choices or return a clear
unsupported-parameter error; validate model identity or document intentional
aliases; validate sampling ranges. Add router-level streaming/non-streaming
contract tests, including repaired tool calls, usage and error responses.
Keep argument-schema errors visible to clients rather than renaming keys.

**Acceptance:** requests with unsupported tool policies and unknown model names
have a documented deterministic result; HTTP regressions verify tool events and
finish reasons end to end using a small fixture or controlled engine events.

### 4. Close numerical and hardware acceptance gaps — P1, large

**Evidence:** [multi-gpu.md](multi-gpu.md#validation-so-far) records successful
synthetic/logical-device tests but pending physical multi-GPU and full trained
Qwen3.6-35B-A3B runs. Ordinary tests intentionally skip hardware/reference cases.
Large-context allocation tests do not measure language quality at that length.

**Improve:** maintain an explicit acceptance matrix by architecture, weight/KV
format, split mode and transfer route. Compare deterministic CPU/GPU logits,
prefix replay, multiple slots and shutdown. Add trained-model prompt/tool
evaluations, long-context retrieval checks and prefill/decode measurements with
fixed artifacts and settings.

**Acceptance:** retain fixture revisions, commands, numeric tolerances, hardware
details and results for real two-GPU peer/host routes and the full 35B model.
Run this on separately authorized resources with explicit memory budgets.

### 5. Account for process memory limits and runtime overhead — P1, medium

**Evidence:** [`hardware.rs`](../src/hardware.rs) derives available RAM from
`/proc/meminfo`; [`memory.rs`](../src/memory.rs) uses that value plus configured
ceilings. Container/service memory limits are not discovered. Workspace sizing
uses fixed reserves, and prefill capacity appears separately as
`memory::PREFILL` and `engine::PREFILL_CHUNK`. Tokenizer/output/queue memory is
not modeled in detail.

**Improve:** cap available RAM by effective process/cgroup limits; report the
budget source; share planner/execution shape constants. Measure upload,
prefill and decode peaks, including concurrent requests and tokenizer state,
then calibrate the reserves.

**Acceptance:** a memory-limited process rejects an oversized plan even when
host RAM is plentiful; measured peak RSS/VRAM stays within documented margins
for supported fixture configurations.

### 6. Harden resumable model downloads — P1, medium

**Evidence:** [`download.rs`](../src/download.rs), `download_model` and
`is_downloaded`: catalog URLs resolve `main`; completed files are accepted by
size, with a GGUF magic check on new downloads. A resumed `206` response is
appended without validating `Content-Range` or revision continuity. Flush
errors are ignored, and concurrent pulls share one `.part` path.

**Improve:** pin artifact revisions; verify published whole-file digests with
an established implementation; check range offsets and validators before
resuming. Serialize writes per destination, propagate persistence errors, and
publish only a fully verified file.

**Acceptance:** a local HTTP fixture exercises interrupted transfers, ignored
ranges, incorrect ranges, changed artifacts, concurrent pulls and disk errors;
an invalid artifact never replaces the completed model.

### 7. Extend compact GPU weights and consider expert offload — P2, large

**Impact:** small GGUF file size does not imply low GPU residency. This directly
limits which hardware can load the full 35B model.

**Remaining work:** treat optional RAM-backed expert weights as a separate
design: explicit enablement, bounded cache/prefetch, measured transfer costs
and predictable eviction. Preserve the existing explicit offload controls.

**Acceptance:** memory estimates match measured peaks; logits stay within
documented tolerances; benchmarks report VRAM reduction and latency tradeoffs.

### 8. Reduce GPU allocation and host-routing overhead — P2, large

**Evidence:** [`cuda.rs`](../src/cuda.rs), `moe`: router scores are copied to
the host for selection, then indices/weights are uploaded. Linear, attention,
DeltaNet and MoE paths allocate temporary device buffers repeatedly. Host-KV
blocks are packed and transferred on demand.

**Improve:** profile first, then reuse bounded per-worker/per-slot scratch
buffers; move expert selection/grouping to device execution where worthwhile;
overlap host-KV staging with compute using explicit ownership and completion
dependencies. Update the memory plan alongside every retained buffer.

**Acceptance:** compare allocation counts, transfer bytes, latency distributions
and throughput before/after; exercise cancellation, interleaved slots and
checkpoint replay to catch scratch-buffer lifetime mistakes.

### 9. Isolate and optimize prompt preprocessing — P2, medium

**Evidence:** [`server.rs`](../src/server.rs) renders and tokenizes synchronously
inside the async handler. [`tokenizer.rs`](../src/tokenizer.rs), `bpe`, repeatedly
scans merge candidates and rebuilds vectors; `encode_normal` uses one shared
mutex and clears the cache after an entry-count threshold rather than a byte
budget.

**Improve:** execute CPU-heavy preprocessing on a bounded worker pool governed
by admission limits. Benchmark long code/Unicode pieces before changing BPE;
consider incremental merge candidate updates and a byte-budgeted cache with
predictable eviction.

**Acceptance:** preserve official tokenizer vectors; measure concurrent
tokenization latency, cache RSS and HTTP responsiveness with long prompts.

### 10. Make measurements and readiness actionable — P2, medium

**Evidence:** [`bench.rs`](../src/bench.rs) performs one timed prompt/decode run;
[`engine.rs`](../src/engine.rs) emits text logs with totals;
[`server.rs`](../src/server.rs), `health`, always reports `"status": "ok"` from
static engine metadata. Queue latency and time to first token are not exposed.

**Improve:** report queue time, tokenization time, prefill/decode durations,
time to first token, active slots and parser failure/repair counts. Expose
worker liveness in readiness. Add warm-up/repeated benchmark runs and
machine-readable results with model/hardware/settings identifiers.

**Acceptance:** a stopped worker makes readiness fail; controlled queueing and
slow-consumer tests yield distinguishable metrics; benchmark repetitions report
distributions rather than a single speed estimate. Keep argument contents out
of diagnostics.

### 11. Reduce maintenance and release drift — P2, medium

**Evidence:** `src/cuda.rs` is about 3,400 lines and `src/model.rs` about 1,600;
there is no checked-in CI workflow or minimum supported Rust version.
[`main.rs`](../src/main.rs) still has the pre-existing crate-wide
`allow(unsafe_op_in_unsafe_fn)`. The new check script is a local gate, not CI.

**Improve:** wire `scripts/check.sh` into CI; select and test a supported Rust
baseline and target Linux runtime. Split CUDA code by ownership domains
(allocation/transfer, execution, attention/MoE, tests) in behavior-preserving
steps. Replace broad unsafe-operation suppression with explicit unsafe blocks
and local invariants. Add a separately reviewed Clippy baseline; this cleanup
establishes a rustc-warning-free build, not a Clippy-clean claim.

**Acceptance:** CI rejects compiler warnings in both feature configurations;
release artifacts start on the target distribution; refactoring preserves the
existing numerical/reference regressions and makes unsafe boundaries auditable.

## Suggested implementation order

1. Queue/output limits and GGUF validation: directly bounded, fixture-testable
   reliability improvements.
2. HTTP contract, process-memory budgets and download correctness; integrate the
   existing build gate into CI.
3. Run the physical-GPU/full-model acceptance matrix as resources become
   available; establish repeatable benchmark baselines.
4. Optimize compact weights, scratch reuse, routing and tokenization against
   those baselines. Refactor ownership boundaries incrementally alongside work.

Each follow-up should define its own acceptance criteria before implementation;
the table above identifies work, not changes already delivered by this cleanup.
