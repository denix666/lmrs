# Mixed CPU/GPU inference

[Documentation](README.md)

## Execution model

Mixed inference places a contiguous prefix of transformer layers on the CPU
and the remaining suffix on one NVIDIA GPU. CPU weights are read from the
memory-mapped GGUF in their original formats. GPU weights remain resident in
VRAM under the selected GPU weight policy.

The CPU performs embedding lookup and prefix-layer computation. It sends the
resulting hidden activations to the GPU as FP16; the GPU runs the suffix and
output projection and returns requested FP32 logits. Weights are not streamed
over PCIe for every token. CPU and GPU execute successive parts of each forward
pass, so this increases model capacity but does not guarantee a speedup.

The implementation uses the existing Qwen3, Qwen3.5 dense-hybrid and Qwen3.6 MoE
layer implementations. It does not add other model architectures.

## Placement controls

Use `--backend cuda` with one of these settings:

| Option | Behavior |
| --- | --- |
| `--gpu-layers all` | Require all layers on GPU; the default and the existing multi-GPU behavior. |
| `--gpu-layers auto` | Choose the largest GPU suffix that fits the GPU and host memory budgets. |
| `--gpu-layers N` | Put exactly the last `N` transformer layers on the GPU. `N` must be within `1..=model layer count`. |

`auto` and numeric settings require exactly one selected GPU, `gpu_split` set
to `auto` or `layer`, and no explicit `gpu_layer_split`. Use `--backend cpu` for
CPU-only execution. Omitting the option preserves the saved server policy;
`--gpu-layers all` explicitly restores fully GPU-resident layers.

The corresponding TOML field is `gpu_layers = "all"`, `gpu_layers = "auto"`,
or an integer such as `gpu_layers = 12`. A resolved mixed backend is reported
as `"hybrid"` in `/health`; a plan with no CPU layers reports `"cuda"`.

## Plan before loading

For example, plan a Qwen3-4B configuration with one 8192-token slot:

```bash
lmrs serve --model qwen3-4b-q4_k_m --backend cuda --gpu-device 0 \
  --gpu-layers auto --gpu-weight-type native --kv-cache-type q8 \
  --ctx-size 8192 --slots 1 --memory-plan
```

Review the printed CPU/GPU layer counts, RAM and VRAM estimates. Remove
`--memory-plan` to start the server with those settings. A missing catalog model
may be downloaded even during a dry run. Use a free port if another instance is
running.

To reserve GPU capacity for another application, add a planning ceiling such as
`--gpu-memory-mib 1200`. The limit is also bounded by currently available VRAM.
`--ram-memory-mib` controls the host planning ceiling. These are estimates rather
than OS-enforced quotas; other processes can change free memory after planning.

Automatic placement preserves the requested context and slot count. With
`gpu_weight_type = "auto"`, it compares FP16 and native weights, preferring more
GPU layers and then fewer RAM-backed KV layers. It fails before weight upload
when no placement fits, including when the GPU cannot hold the output matrix,
workspace and at least one transformer layer.

## Caches and memory

CPU-prefix layers own their attention KV and recurrent state in RAM. GPU-suffix
layers own their caches on the GPU, with optional RAM KV staging through
`--ram-offload`. Mixed inference uses F16 or Q8 KV on both sides; automatic KV
selection resolves to F16. Disabling `ram_offload` requires the GPU suffix's KV
to fit VRAM; it does not prohibit CPU-prefix caches in RAM.

Each slot retains both exact-repeat and turn-boundary recurrent checkpoints
across the CPU/GPU boundary. Restore/reset operations apply to both halves, so
ordinary dialogue and tool round trips can reuse a valid prefix.

The memory plan accounts for CPU weights, CPU KV/state, GPU weights, GPU
KV/state, upload/staging and workspace. `/health.memory` includes `cpu_layers`,
`gpu_layers` and `weights_cpu_bytes`; existing `ram_kv_layers` includes both
CPU-layer KV and any offloaded GPU-layer KV. GPU device ranges use global model
layer indices. All model weights still require storage in the GGUF file.

The model menu uses approximate layer shares and conservative host-memory
estimates. Select an explicit model ID/path and use `--memory-plan` for the
actual tensor-based placement when a catalog estimate is too conservative.

## Validation commands

Run ordinary checks in both feature configurations:

```bash
cargo fmt --all -- --check
cargo check --locked --all-targets --no-default-features
cargo check --locked --all-targets --all-features
cargo test --locked --release --no-default-features
cargo test --locked --release --all-features
```

Run the optional mixed-backend regressions sequentially on a CUDA host with
the indicated local model files:

```bash
LMRS_TEST_MODEL=/path/to/qwen3-0.6b-q8_0.gguf \
LMRS_QWEN35_MODEL=/path/to/qwen3.5-2b-q4_k_m.gguf \
  cargo test --locked --release --all-features cuda_mixed \
  -- --ignored --nocapture --test-threads=1
```

These cover dense/MoE hybrid fixtures, trained Qwen3 and Qwen3.5 models, F16/Q8
KV, split boundaries, multiple slots, prefill/decode and checkpoint replay.
The trained 35B model and physical multi-GPU mixed execution are outside this
validation scope. See [performance](performance.md) for benchmark methodology.

## P620 correctness results

Local acceptance used a Quadro P620 alongside the existing inference service.
Formatting, warning-free all-target checks and release builds passed for both
CPU-only and CPU/CUDA configurations. Ordinary tests passed in both builds:
52 tests each (3 CPU-only / 25 CUDA-enabled optional tests excluded).
All four mixed-backend hardware regressions passed, along with the existing
CUDA hybrid-checkpoint and logical tensor/expert regressions.

- Trained Qwen3.5-2B, 16 CPU layers / 8 GPU layers, F16 KV: maximum observed
  logit error `0.019638`, RMSE `0.004279`, probability total variation `0.001679`
  against the CPU reference. The comparison includes teacher-forced decode and
  a subsequent user turn.
- Qwen3-0.6B checks cover 1, 14 and 27 GPU layers with F16/Q8 KV, using fully
  resident CUDA as an additional control. On the Q8 stress fixture, maximum
  CPU/resident-CUDA probability TV was `0.028508`; mixed execution reached
  `0.028875`. Its Q8 tolerance is bounded by the measured resident baseline plus
  one percentage point, with an absolute five-percent cap. F16 uses the existing
  tighter tolerance. These are numerical checks, not language-quality scores.
- An isolated Qwen3.5-2B HTTP instance used 8192-token capacity, two slots and
  16 CPU / 8 GPU layers. Health metadata, arithmetic, SSE, tool call/result
  handling and next-turn cache reuse passed. An exact repeat reused 134 of 135
  prompt tokens; the following user turn reused 131 of 163; a user turn after
  a tool round trip reused 281 of 383.

The HTTP instance's plan reserved about 2.36 GiB RAM and 1.12 GiB VRAM. These
are planned capacities, not measured peak process memory. The existing service
remained active during these checks.

Capacity dry runs with a 1200 MiB GPU ceiling also verified:

- Qwen3-4B Q4_K_M, Q8 KV, 8192 tokens and one slot: fully GPU-resident placement
  was rejected; automatic mixed placement selected 30 CPU / 6 GPU layers,
  planning 3.70 GiB RAM and 1.17 GiB VRAM.
- Qwen3.5-2B Q4_K_M, F16 KV, 45000 tokens and two slots: automatic placement
  selected 20 CPU / 4 GPU layers, planning 3.27 GiB RAM and 1.12 GiB VRAM.

The 45000-token result verifies planning at that capacity, not full-length
throughput or model quality.

## Constrained-VRAM benchmark

Sequential runs used an i7-10850H, Quadro P620, six CPU threads, one slot,
8192-token capacity and 4096-token attention blocks. The encoded prompt had
159 tokens. Both backends used the same KV format for each model: F16 for 2B,
Q8 for 4B. GPU weights used native GGUF storage with a 1200 MiB planning ceiling.
The existing inference service remained active and held its own GPU allocations.

| Model | CPU / GPU layers | CPU prefill tok/s | Mixed prefill tok/s | CPU decode tok/s | Mixed decode tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-2B Q4_K_M | 16 / 8 (explicit) | 36.6 | 49.3 | 5.51 | 6.70 |
| Qwen3-4B Q4_K_M | 30 / 6 (automatic) | 15.2 | 17.4 | 4.15 | 4.17 |

The 2B runs used 32 decode steps; 4B used 63. These are single-run observations,
not statistically controlled speed guarantees. With only six 4B layers on GPU,
decode throughput was effectively unchanged. The result establishes that the
4B model can execute under a VRAM limit that rejects fully resident placement.
More available VRAM may allow more GPU layers; benchmark the actual workload.

## Installed service check

The validated binary was installed with `gpu_layers = "auto"`. The existing
Qwen3.5-2B configuration retained 45000-token capacity, two slots, four CPU
threads, native GPU weights and F16 KV. With the GPU memory available after
restart, all 24 layers fit on the P620, so `/health` correctly reported `cuda`,
`cpu_layers: 0`, and `gpu_layers: 24`. Automatic mixed placement is used when
the selected model and memory budget require a CPU prefix.

The installed service passed arithmetic, exact-repeat and next-user cache
checks. Its endpoint remains `http://127.0.0.1:12345/v1`.
