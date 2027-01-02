# Configuration

[Documentation](README.md)

## Saved settings

`lmrs --optimize` ignores saved compute settings, retains the API address/port,
and creates a timestamped backup before applying a measured replacement profile.
Its minimum context is 32768 tokens. See [automatic setup](optimize.md).

Configuration is stored at `~/.config/lmrs/config.toml` (respects
`XDG_CONFIG_HOME`). Models are stored in `~/.local/share/lmrs/models`
(respects `XDG_DATA_HOME`).

Precedence is **explicit CLI options → saved TOML settings → built-in defaults**.
The effective settings are saved atomically after the endpoint is bound and
the model and engine are ready. A failed download, invalid configuration,
model-load error, or occupied port leaves the previous configuration intact.
Catalog selections are stored by model id. Explicit custom GGUF files are
loaded in place and stored as absolute paths, so changing the working directory
does not break the next launch.

```toml
model = "qwen3-0.6b-q8_0"
backend = "auto"      # first-run selection; successful startup saves cpu/cuda
gpu_device = 0
# gpu_devices = "0,1" # optional ordered multi-GPU selection; "auto" discovers devices
gpu_split = "auto"
gpu_layers = "all"    # "auto" or a positive count enables CPU/GPU layer placement
host = "127.0.0.1"
port = 8080
ctx_size = 16384
slots = 2
threads = 0          # 0 = auto (all logical CPUs)
enable_thinking = false
temperature = 1.0    # API default; --optimize calibrates this value
quality_profile = "balanced"
constrain_tools = false
model_aliases = []
rope_scaling = "auto"
kv_cache_type = "auto" # CPU: f32, CUDA: f16
gpu_weight_type = "auto"
ram_offload = false
attention_block_size = 16384
```

## Default temperature

Set a persistent server default with:

```bash
lmrs serve --temperature 0
```

The value must be finite and between 0 and 2. An omitted or `null` API
`temperature` uses this saved value; an explicit API value overrides it for that
request. `/health` reports `default_temperature`, and request logs show the
effective temperature.

Existing configurations without this field keep the previous default of 1.0.
`--optimize` ignores the old temperature and measures candidates for the selected
model/profile. See [temperature calibration](temperature.md). `--temperature`
is a server option and conflicts with `--optimize`; performance benchmarks keep
their deterministic greedy decoding.

## Serving limits

The optional `[serving]` table controls request admission, aggregate input/token
budgets, preprocessing concurrency, response buffering and deadlines. Defaults
apply to existing configurations. Runtime limits are reported by `/health` and
`/metrics`; see [serving reliability](serving.md) for all settings and error codes.

## Context capacity

`ctx_size` defaults to 16384. CLI context counts accept binary suffixes:
`128k` = 131072, `512k` = 524288, `1m` = 1048576. TOML uses integer counts.
The server accepts capacities from 64 through 4294967295 tokens, subject to
memory, supported model dimensions and scaling policy. It does not clamp to the
GGUF context. KV capacity is allocated up front for each slot; insufficient
resources cause startup to fail before cache allocation and config persistence.

## Long context and RoPE

These options also work with `bench`. Saved server settings are preserved when
an option is omitted; `bench` uses its own defaults and does not save settings.

| Option | Meaning |
| --- | --- |
| `--ctx-size N` | Total prompt + generation capacity per slot. |
| `--rope-scaling auto\|none\|linear\|yarn` | `auto` honors supported GGUF scaling, or selects YaRN beyond the GGUF default context. `none` rejects expansion beyond unscaled support. |
| `--rope-original-ctx N\|auto` | Override the original training context, or clear a saved override. |
| `--rope-factor F\|auto` | Explicit expansion factor, or derive it from capacity and metadata. Must cover the requested context. |
| `--yarn-beta-fast F`, `--yarn-beta-slow F` | YaRN frequency correction bounds, defaults 32 and 1. |
| `--yarn-attention-factor F\|auto` | Override/restore automatic YaRN amplitude scaling; default `1 + 0.1 ln(factor)` or matching GGUF metadata. |
| `--kv-cache-type auto\|f32\|f16\|q8` | CPU supports all three concrete formats; CUDA supports F16/Q8. `auto` resolves to CPU F32 / CUDA F16. |
| `--gpu-weight-type auto\|f16\|q8\|native` | `native` preserves Q4_K/Q5_K/Q6_K/Q8_0 tensors. `q8` preserves Q8_0 only; `f16` expands weights. `auto` prefers FP16 when it fits, otherwise native storage. |
| `--gpu-layers all\|auto\|N` | All layers on GPU (default), automatic CPU/GPU placement, or an exact GPU suffix length. Mixed placement supports one GPU; see [Mixed CPU/GPU](cpu-gpu.md). |
| `--ram-offload` / `--no-ram-offload` | Enable/disable CUDA KV-layer offload. Disabled by default; omission preserves the saved setting. |
| `--gpu-memory-mib N\|auto`, `--ram-memory-mib N\|auto` | Common per-GPU and host planning ceilings, bounded by available memory. `auto` clears a saved ceiling. Defaults: free VRAM per device and 90% of available RAM. |
| `--attention-block-size N` | Key-block size, 256–65536; default 16384, capped at 4096 on CPU. |
| `--memory-plan` | Server-only dry run: load metadata/tokenizer and print RoPE/memory estimates without cache/weight upload, listening or saving configuration. A missing catalog model may still be downloaded. |

Example: plan a 128k Qwen3 context, then use the same flags without
`--memory-plan` to start and persist it:

```bash
lmrs serve --model qwen3-4b-q8_0 --backend cuda --slots 1 \
  --ctx-size 128k --rope-scaling yarn --rope-original-ctx 32k \
  --kv-cache-type q8 --gpu-weight-type q8 --ram-offload --memory-plan
```

The same interface accepts `--ctx-size 512k` or larger on sufficiently capable
hardware. Disabling KV offload requires the GPU-assigned layers' KV cache to fit VRAM:

```bash
lmrs serve --no-ram-offload
```

For classic Qwen3 GGUF files advertising 40960 unscaled tokens, YaRN uses
32768 as the original context unless explicitly overridden. The official
[Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B#processing-long-texts)
documents YaRN factor 4 for 131072 tokens. Support for a 512k allocation and
position range is not a claim of validated Qwen3 quality at that length.
Static YaRN also affects short prompts when a long capacity is configured.
Unknown GGUF scaling types are rejected instead of ignored.

## Memory planning

RoPE tables contain only the current batch's positions. Both attention backends
scan bounded key blocks with online softmax; running maxima, sums and output
accumulators use FP32. CUDA stages probabilities in FP16 and uses FP32 GEMM accumulation.
KV memory still grows linearly with context, and full prefill attention work
grows quadratically. Offload adds PCIe traffic: it increases capacity, not speed.

For Qwen3-4B (36 layers, 8 KV heads, head dimension 128), **KV only**, one slot:

| Context | F32 | F16 | Q8 |
| --- | --- | --- | --- |
| 128k | 36 GiB | 18 GiB | 9.5625 GiB |
| 512k | 144 GiB | 72 GiB | 38.25 GiB |

Weights, tokenizer, temporary buffers and driver overhead are additional.
MiB limits are conservative planning estimates, not OS-enforced quotas.
Other processes can change available memory after planning. Remove optional
factor/budget entries from TOML, or pass `auto` explicitly, to restore automatic values.
