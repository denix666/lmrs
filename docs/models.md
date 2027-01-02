# Model catalog and selection

[Documentation](README.md)

## What the catalog contains

For automatic model and hardware-profile selection with measured performance
and context of at least 32k, use [the optimization wizard](optimize.md).
To tune a specific model, use `lmrs --optimize --model <id-or-path>`; the wizard
keeps that model and benchmarks its hardware settings.

`lmrs models` lists the built-in catalog. It is a curated list of specific GGUF
artifacts, not a live search across Hugging Face. A supported local GGUF outside
the catalog can be selected by its path with `--model /path/to/model.gguf`.
Architecture and tensor formats must be supported by the engine; the GGUF
extension alone does not establish compatibility.

The catalog also includes Mistral 7B Instruct v0.2/v0.3 and Ministral 3 3B/8B
Instruct 2512. See [Mistral models](mistral.md) for IDs, tool protocols and validation.
MiniCPM5-2B is available in Q4_K_M and Q8_0; see [MiniCPM5](minicpm5.md).

`lmrs --select-model` shows every catalog entry with a status for the selected
backend, context, slots and current free memory:

| Status | Meaning |
| --- | --- |
| `fits: exact plan` | A downloaded GGUF was inspected and its tensor-based memory plan fits. |
| `fits: estimate` | The approximate catalog estimate fits; exact checks still run after download. |
| `needs planning` | A catalog estimate exceeds a budget or cannot find a placement. The model stays visible for explicit selection and inspection. |
| `unavailable with current settings` | A local GGUF could not be opened or its exact plan failed. The reason is displayed. |

Exact fits come first, followed by estimated fits. Enter selects the first
recommended entry. If none fits, there is no default: select an ID/number
explicitly or cancel with `q`. Selecting a review/unavailable entry does not
bypass the runtime's capacity and format checks.

Downloaded files use an exact plan, including mixed CPU/GPU layer placement.
Other entries use conservative catalog estimates. The menu does not silently
reduce context or slots, change the backend, or select a lower-precision KV
format. A capacity fit is not a throughput or model-quality guarantee.

## Why the list used to contain only a few models

The old menu hid every entry whose approximate memory estimate exceeded the
current budgets. With mixed inference, that estimate could count all source
weights and all KV in RAM even when a portion would reside on the GPU.
Long contexts and multiple slots made this conservative filtering especially
restrictive. The menu now displays these entries and explains their status.

Memory checks use **free**, not total, RAM/VRAM. An already running inference
service can hold most of the GPU's memory. `--select-model` starts a separate
process; it does not reconfigure or stop a running service. Use the
[service controls](systemd.md) when replacing that instance, or use a free port
and enough remaining memory for a second instance.

To inspect the menu and then print the selected model's exact plan:

```bash
lmrs --select-model --memory-plan
```

A selected missing model may be downloaded. This mode does not start an API
server or save configuration. `q` cancels before downloading a model.

See [configuration](configuration.md) and [mixed CPU/GPU inference](cpu-gpu.md)
for context, slots, KV formats and layer-placement controls.

## Qwen3.5-9B Q4_K_M

- Catalog ID: `qwen3.5-9b-q4_k_m`.
- Source: [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF).
- Filename: `Qwen3.5-9B-Q4_K_M.gguf`.
- Size: 5,680,522,464 bytes (about 5.68 GB / 5.29 GiB).
- Validation revision: `3885219b6810b007914f3a7950a8d1b469d598a5`.
- SHA-256: `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`.
- Text architecture: 32 blocks, including 24 recurrent and 8 full-attention
  blocks; 4 KV heads of width 256; native capacity 262144 tokens.
- Reference configuration: [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json).

Download and plan a mixed configuration:

```bash
lmrs pull qwen3.5-9b-q4_k_m
lmrs serve --model qwen3.5-9b-q4_k_m --backend cuda --gpu-device 0 \
  --gpu-layers auto --gpu-weight-type native --kv-cache-type f16 \
  --ctx-size 16384 --slots 1 --memory-plan
```

Remove `--memory-plan` to start and persist the selected configuration. The
catalog downloader follows the source repository's `main`; the acceptance run
uses the pinned artifact above. Text inference does not require the separate
vision projector. See [performance](performance.md) for measured results.

Local acceptance verified the artifact hash, GGUF metadata, CPU/mixed numerical
agreement, HTTP dialogue/cache behavior and direct function calls. The model
loaded with 45000-token capacity and two slots on the P620 using 21 CPU / 11 GPU
layers. Short Code Mode discovery/error-recovery checks still produced invalid
imports; see the [validation results](performance.md#correctness-and-tool-use-observations).
