# Multi-GPU execution

[Documentation](README.md)

## Scope

Own Rust inference engine, CPU and NVIDIA CUDA, text generation, thinking and
tool calls. The architecture must support different model sizes, GPU counts,
memory capacities and connectivity. Qwen3.6-35B-A3B is a target model. Image and
video processing are outside the agreed first implementation.

See [CUDA memory and slots](cuda.md) for the general GPU backend and
[Qwen3.6-35B-A3B](qwen36-35b.md) for the model contract and launch settings.

## Device selection and execution modes

- `--gpu-devices auto` selects all supported CUDA devices; `--gpu-devices 0,1`
  selects an ordered set. Automatic selection orders devices by available VRAM,
  largest first. Legacy `--gpu-device N` selects one device.
- The first-run menu accepts `all` or multiple menu numbers.
- `--gpu-memory-mib` is a common per-device planning ceiling.
  `--gpu-memory-mib-per-device 8192,16384` supplies individual ceilings in
  selected-device order. Use explicit device ids with asymmetric ceilings for
  a stable association. `--gpu-memory-mib-per-device auto` clears saved overrides.
  `--gpu-memory-mib auto` and `--ram-memory-mib auto` restore hardware-derived
  common budgets.
- A pure planner assigns contiguous layer ranges to individual devices. It
  accounts for endpoint weights, tied embedding duplication, workspace, KV and
  device-local persistent state. Automatic placement minimizes RAM KV traffic,
  then balances layer counts. `--gpu-layer-split 12,16` fixes the layer counts;
  `--gpu-layer-split auto` restores automatic placement.
- Every GPU has its own CUDA context, stream, cuBLAS handle and allocations.
  Activations move between ranges; the final device computes logits.
- `--gpu-transfer auto` probes peer access. Without peer access, or with
  `--gpu-transfer host`, activations use reusable pinned host buffers.
- RAM KV offload remains an explicit switch. `/health` reports the per-device
  memory plan. Exact allocation checks run before any weight upload.

`--gpu-split` selects the execution strategy:

| Mode | Placement and execution |
| --- | --- |
| `layer` | Contiguous transformer ranges, weights and state on their assigned devices. Activations cross range boundaries. |
| `tensor` | Linear matrices are split by output rows; expert stacks are split by complete experts. Independent GPU streams compute shards, then gather results on the primary device. |
| `expert` | Routed MoE experts are distributed; each expert's gate/up/down weights stay together. Routed experts execute on independent GPU streams, while the primary device owns shared/non-expert work. |
| `auto` | One GPU uses layer mode. For MoE, try expert, layer, then tensor placement; for dense models, try layer, then tensor placement. A manual layer split selects layer mode. |

**Current parallel-mode boundary:** embedding/output matrices, norms, attention,
KV and recurrent state stay on the primary GPU in `tensor` and `expert` modes.
Tensor mode implements row-sharded matrix products, not distributed attention
heads or a distributed KV cache. Use `layer` to spread attention and cache
capacity across cards. The planner checks these different layouts explicitly.

Expert dispatch groups tokens by selected expert. Separate copy and compute
streams allow concurrent work; inputs remain alive until queued computations
and transfers complete. Peer access is checked per direction, with pinned host
staging as fallback. No NCCL or external inference engine is required.

Automatic placement is a capacity policy, not a measured throughput optimizer.
Layer splitting does not promise faster single-request decode. Performance of
row/expert parallelism depends on the model, batch size and interconnect.

### Validation so far

Pure tests cover asymmetric budgets, explicit device order, impossible endpoint
placements, row-shard coverage, primary-cache constraints and RAM offload. T4 regressions pass for normal inference, Q8,
offload, slots, prefix reuse and shutdown. A three-stage logical partition test
on one physical GPU exercises endpoint placement, host transfer, RAM KV and
prefill-to-decode buffer reuse; logits match single-stage execution within
`1e-5`. Logical tensor/expert tests use separate copy/compute streams with both
direct device copies and forced host staging, comparing prefill, decode and
checkpoint replay with single-device execution. These are not physical
two-GPU validations.

The ignored `cuda_two_physical_devices_match_cpu` test requires at least two
devices and a Qwen3-0.6B GGUF. It exercises layer/tensor modes with forced host
staging and automatic peer transport. The generated-fixture test
`cuda_two_physical_devices_hybrid_modes_match_cpu` additionally covers expert
mode. Configure `LMRS_TEST_GPUS` and `LMRS_TEST_GPU_MIB` explicitly.
Hardware access for these checks is pending.

```bash
LMRS_TEST_MODEL=/path/to/qwen3-0.6b-q8_0.gguf \
LMRS_TEST_GPUS=0,1 LMRS_TEST_GPU_MIB=1024 \
LMRS_TEST_TMPDIR="$PWD/target/test-fixtures" \
  cargo test --release cuda_two_physical_devices \
  -- --ignored --nocapture --test-threads=1
```

The environment limit is a per-device planning ceiling. Run hardware tests with
the host's agreed resource limits and enough free memory for the test model.

The multi-GPU implementation was checked with 38 ordinary tests in both default
and CPU-only builds. Subsequent parser regressions cover completed tool-call
JSON recovery and preservation of the `tool_calls` finish reason.
The official tokenizer/template regression passes all 32 vectors. T4 checks
also exercise the real DeltaNet head geometry (16 Q/K heads, 32 V heads,
128-dimensional heads, convolution length 4), recurrent prefix restoration,
and logical layer/tensor/expert execution.

The final HTTP/SSE smoke run passed on CPU for Qwen3-0.6B and a generated hybrid
model, including thinking/tools input, usage reporting, prefix reuse and clean
shutdown. A repeat of the larger GPU regression was stopped by capacity
validation after the main T4 service switched to a 14.12 GiB VRAM plan; no model
weights were uploaded by that failed test. Earlier model-backed T4 regressions
had passed. Fresh physical multi-GPU and full trained 35B acceptance remain open.

## Hardware acceptance still required

1. Cross-context P2P and host transfers on two physical GPUs, including Blackwell
   driver/cuBLAS compatibility, slot isolation, partial-load cleanup and shutdown.
2. A full Qwen3.6-35B-A3B run with sufficient authorized memory and model assets.
3. Layer/tensor/expert throughput measurements on representative prompts.
