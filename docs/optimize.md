# Automatic hardware setup

[Documentation](README.md)

## Start the wizard

```bash
lmrs --optimize
```

The interactive wizard builds a fresh compute profile for the current machine,
compares actual inference measurements, calibrates a default temperature,
recommends a model and launch settings,
and starts the server after confirmation. No knowledge of GPU layer counts,
KV formats or thread counts is required.

Every candidate has **at least 32768 tokens (32k) of context capacity**. To
require a larger minimum:

```bash
lmrs --optimize --ctx-size 64k
```

A smaller value is rejected. Existing context, model, backend, memory limits,
GPU selections, slots, threads, cache formats, temperature and RoPE overrides are ignored.
Only a valid saved API address and port are retained. `--host` and `--port`
override those listener settings explicitly. Malformed configuration does not
prevent optimization; its original bytes are still preserved in the backup.

The wizard needs a terminal and an unused API address. If an inference server
already owns that address, stop that instance first; see [service controls](systemd.md).
This is checked before downloads and benchmarks. Other workloads continue to
consume RAM/VRAM and affect which profiles fit.

## Optimize a specific model

Fix a catalog model, including its quantization, while letting the wizard choose
its hardware settings:

```bash
lmrs --optimize --model qwen3.5-9b-q4_k_m
```

For a supported local GGUF outside the catalog:

```bash
lmrs --optimize --model ./models/custom.gguf
```

Relative paths are resolved once and saved as absolute paths. The local file's
architecture, tensors and native context capacity are validated before measurements.
The engine must support the model; a `.gguf` extension alone is not sufficient.

`lmrs serve --optimize --model <id-or-path>` and
`lmrs run <id-or-path> --optimize` are equivalent entrypoints. Add
`--ctx-size 64k` to require at least 65536 tokens; the default floor remains 32768.

Only the specified model is benchmarked. CPU/GPU placement, threads, cache and
weight formats, slots and context are tuned using the same measured-profile
search. Catalog family deduplication and approximate capacity screening do not
replace the selected artifact; exact memory plans still enforce resource budgets.
Missing catalog weights require download approval; declining cancels optimization.
Local files are used directly without downloads.

If the model cannot meet the minimum context, fit the memory budget or pass
verification, optimization fails with the existing configuration preserved. A
slow but verified model can still be recommended, with its measured rates shown.
The wizard never substitutes another model. Applying the recommendation still
requires confirmation and creates the usual configuration backup after successful
engine initialization. Saved compute settings, including the saved model, remain
ignored; only the explicit model argument fixes the selection.

## What happens

1. Detect the available CPU threads, physical cores, RAM and supported CUDA
   devices. CPU topology includes multiple sockets. On Linux, cgroup v2
   `memory.max` / `memory.high` limits and ancestor limits constrain available
   memory; inactive file cache is treated as reclaimable. CPU thread candidates
   are bounded by the parallelism available to the process.
2. Form an optimistic shortlist from the supported catalog at the requested
   context minimum. Prefer compact quantizations within a model class, and
   include a compact baseline before larger classes. Actual tensor-based memory
    plans determine which configurations can run. With an explicit model argument,
    use only that catalog artifact or local file instead.
3. Show missing candidates and their download sizes. Downloads require approval
   and happen only as candidates are needed. Declining uses existing model files.
    Files with unexpected sizes are preserved rather than replaced by the wizard.
    For a fixed missing model, declining the download cancels the wizard.
4. Benchmark viable CPU, single-GPU and multi-GPU profiles. Each probe is a
   separate process, with its own thread pool and CUDA allocations, and a
   120-second limit. Failed profiles are skipped.
5. Verify promising model classes with longer prompts before excluding smaller
   models. Refine the best verified profile's threads, attention block size,
   weight/KV formats, supported split modes, slots and context in two rounds,
   combining improvements. Keep a verified fallback while testing new variants.
6. Calibrate the selected model/profile's default temperature using its task
   suite at 0, 0.2, 0.4 and 0.7. Prefer more successful checks, then a lower
   temperature. Run an independent validation partition after selection without
   using its score to reselect the temperature. See [quality profiles](quality.md).
7. Show the recommendation, measured rates, CPU/GPU placement, memory plan,
   temperature and control-test score, and
   API address. Confirmation applies the profile and starts the server.

`--quality-profile balanced|text|coding|agent|extraction` selects the task suite.
The default is `balanced`. The agent profile requires native tool support.
`--constrain-tools` selects constrained tool generation for the resulting server
and quality checks. Explicit `--model-alias` values are retained; saved aliases,
quality profiles and tool-constraint defaults are reset along with the fresh
configuration.

`lmrs serve --optimize` uses the same workflow. Manual compute/temperature overrides and
interactive model/backend selection flags conflict with `--optimize`; use normal
startup for expert-controlled configurations.

## Hardware and placement

The search has no hostname, GPU-model-name or fixed device-ordinal presets.
Memory budgets are derived from current free resources: 80% of available RAM,
and free VRAM minus the larger of 10% or 128 MiB per GPU. The regular planner
also accounts for workspace, caches, checkpoints and device overhead.

Candidates include:

- CPU execution, including scalar fallback where the optimized CPU instructions
  are unavailable.
- Each usable NVIDIA GPU individually, with full or mixed CPU/GPU layer
  placement and resident or RAM-staged attention KV.
- Capacity-ordered GPU groups and non-prefix pairs among up to eight cards;
  layer, tensor and applicable expert execution use the existing per-device
  planner. Each GPU's own budget is enforced independently.

The first measured model calibrates individual GPU performance. Those measured
rates guide the representative layouts tested for larger models. Multi-GPU
CPU-prefix execution is not an implemented engine mode; mixed CPU/GPU uses one
GPU, while multi-GPU candidates keep all model layers on GPUs.

CUDA discovery/library failure leaves CPU candidates available. GPUs outside
the existing CUDA backend's support do not become accelerators through this
wizard. Changing hardware or competing workloads warrants a new optimization.

## Meaning of “optimal”

The default policy targets an interactive balance:

- At least **5 decode tok/s** and **20 prefill tok/s** on control prompts.
- Among verified profiles meeting both targets, prefer the larger catalog model
  class. Parameter count is a capability heuristic, not a measured intelligence
  score or a guarantee of reliable tool use.
- Within a class, minimize an estimated 512-input / 64-output response cost.
  Q8 KV has a small policy penalty so F16 is preferred unless compact KV provides
  a meaningful performance benefit. Nearly tied profiles may favor more context
  or an extra slot.
- If no verified profile reaches the speed targets, recommend the fastest viable verified
  option and explicitly report that the targets were not met.

The search is bounded, with a baseline allowance of 64 probes and additional
allowance for larger model/GPU inventories. It considers representative layouts rather than all
possible device subsets and settings. Initial probes request roughly 128 prompt
tokens, and final verification requests roughly 512; actual encoded lengths and
decode counts are recorded. All configured KV slots are allocated, while one
interactive request is timed. The full maximum context is not filled by these
benchmarks, so long-history latency and concurrent throughput may differ.

This chooses the best verified profile within the search and its policy. It
does not establish a universal optimum or evaluate broad language/agent quality.
See [performance](performance.md) for the distinction between capacity,
throughput and useful task completion.

## Configuration backup and application

After final confirmation, normal startup reserves the endpoint, loads the model
and prepares the inference engine. Only then is the configuration committed.
If the old file exists, its exact contents, including comments or malformed data,
are saved next to it as:

```text
config.bak_2026-12-31_12-30-00.000+0200
```

The timestamp uses the machine's local timezone and includes its UTC offset
(Europe/Vilnius in the local validation environment). Collisions receive a
numeric suffix; existing backups are never overwritten. A common exclusive writer lock,
exclusive temporary files, data synchronization and atomic replacement protect
the update. Configuration symlinks retain their target relationship.

If the configuration changes during optimization, the commit is refused rather
than overwriting the concurrent edit. Cancellation, failed measurements, an
occupied endpoint or a model initialization error leaves the old configuration
in place. Failure to create a durable backup prevents replacement. An I/O error
after the atomic commit is reported with the installed state; the backup remains
available for recovery.

A timestamped `optimization_*.json` report (schema version 2) records hardware, candidates,
measurements, failed trials and the selected settings. `requested_model` records
the explicit model argument, or `null` for automatic catalog selection. Local
candidate and configuration paths are absolute. A report may remain if
later startup fails; it is a measurement record, not evidence that a configuration
was committed. Subsequent ordinary launches use the saved profile directly.

`temperature_calibration` records all completed temperature trials, fixed seeds,
individual answers/tool calls, pass/fail reasons and worker failures. The selected
server default is also stored in `selected.config.temperature`. The `trials`
counter at the report root counts performance probes; temperature control samples
are listed separately.

To restore an earlier profile, stop the server and copy the chosen `config.bak_*`
over `config.toml`, then start the server normally.

## Validation

The CPU-only and CPU/CUDA builds each passed 86 ordinary tests. Optimizer-specific
checks cover CPU-only/low-memory cases, nonzero GPU ordinals, asymmetric GPU
capacities, multi-GPU mode generation, measured GPU calibration, the 32k floor,
longer-prompt fallback selection, cancellation, raw backups, timestamp collisions,
concurrent configuration edits, writer locks and configuration symlinks. Linux
resource tests cover multiple CPU sockets and hierarchical cgroup v2 memory limits.
Fixed-model regressions cover all CLI entrypoints, catalog aliases and exact
quantization selection, low-memory selection without substitution, local GGUF
validation, native context limits, path retention through exact planning and
refinement, and rejection of profiles outside the selected candidate set.
Temperature regressions cover reliability ranking, lower-temperature tie breaking,
worker failures, incomplete/duplicate samples, the 32k floor, models without native
tools, and strict response/tool validation. An isolated full wizard run verified
four temperature workers, persistence, health metadata and byte-exact backups.
HTTP acceptance covered omitted/null defaults, explicit overrides and invalid values.

A terminal-driven fixed-model acceptance run used a small supported local GGUF
with CUDA hidden and isolated configuration. It completed 22 probes, retained the
same model throughout, resolved a relative symlink path, preserved the exact old
configuration in a backup, and served an HTTP completion after applying the
profile. Negative checks covered catalog IDs/aliases, all three entrypoints,
download cancellation, invalid files and context limits. This checks the wizard's
workflow, not trained-model quality or physical GPU performance.

A full terminal-driven run on an i7-10850H and Quadro P620 used existing local
models and declined additional downloads. The starting test config deliberately
contained an invalid backend, a missing model, 128-token context, 99 threads,
99 slots and a 1 MiB GPU limit. Those compute settings did not constrain the search.
Below-32k requests and cancellation preserved the file without creating a backup.

The successful run completed 28 short/long benchmark trials. It selected
Qwen3.5-2B Q4_K_M with 131072-token capacity, one slot, six CPU threads, native
weights, F16 KV and 4096-token attention blocks. All 24 layers stayed on GPU.
Conservative control-prompt rates were 129.6 prefill tok/s and 11.79 decode tok/s;
planned memory was 925.85 MiB RAM and 3.08 GiB VRAM.

The old test configuration was backed up byte-for-byte under `config.bak_*`, its
listener settings were retained, and the resulting server passed an HTTP arithmetic
check. All recorded benchmark capacities were at least 32768 tokens. A regression
ensures multiple slower variants of a larger model cannot hide a verified faster
fallback when longer-prompt measurements miss the speed targets.

This is one-machine physical acceptance, not a universal preset or a filled-128k
quality/throughput test. Physical optimizer acceptance on multiple GPUs remains
pending; multi-device profile generation and budgeting have deterministic tests.
