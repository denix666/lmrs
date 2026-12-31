# Getting started

[Documentation](README.md)

## Requirements

- Linux x86_64 (AVX2/FMA CPU strongly recommended; other platforms work with
  scalar fallback).
- Rust 1.89 or newer with edition 2024 support.
- About 1 GB free disk for the smallest catalog model.
- For GPU inference: NVIDIA compute capability 6.1+ (including Pascal P620), a
  CUDA-12-compatible driver and `libcublas.so.12`/`libcublasLt.so.12`.
  CUDA is optional at runtime. Pascal requires the CUDA 12.x library series.

See the [CUDA guide](cuda.md) for GPU details.

## Build

```bash
cargo build --release
```

The default build includes dynamically loaded CUDA support and also runs on
CPU-only machines. Neither `nvcc` nor CUDA headers/libraries are needed to build.
For a smaller CPU-only build:

```bash
cargo build --release --no-default-features
```

The binary is `target/release/lmrs`. See [validation commands](cpu-gpu.md#validation-commands)
for build checks and CPU/GPU regression tests.

## First launch

For guided hardware tuning, model selection and a backed-up configuration with
at least 32k context, use [automatic setup](optimize.md):

```bash
./target/release/lmrs --optimize
```

The ordinary startup workflow below uses saved settings and the existing
first-run selection menu.

From the repository, build the release binary and start it without arguments:

```bash
cargo build --release
./target/release/lmrs
```

On the first launch, the server:

1. Detects the CPU, available RAM, disk space and CUDA GPUs.
2. If supported GPUs are available, offers CPU, a specific GPU or multiple
   devices. It lists the entire model catalog with memory-fit statuses for the
   configured context and slots. Downloaded models use exact tensor-based plans;
   missing models use catalog estimates. See [model selection](models.md).
3. Prompts for a model number or id (Enter selects the first recommended model
   when one fits; `q` cancels).
4. Downloads the selected model to `~/.local/share/lmrs/models`, resuming an
   incomplete download or reusing an existing complete file.
5. Loads the model, saves `~/.config/lmrs/config.toml`, and serves the API on
   `127.0.0.1:8080` by default.

On subsequent launches, the same command uses the saved model and parameters
without prompting. Explicit CLI options override saved settings and are saved
for future launches after successful startup. `lmrs serve` uses the same
workflow as running without a subcommand.

## Selecting a model and backend

When the binary is on your `PATH`, examples include:

```bash
# Override and persist the port and context
lmrs --port 9090 --ctx-size 16384

# Reopen model selection, keeping the other saved settings
lmrs --select-model

# Reopen CPU/GPU selection
lmrs --select-backend

# Explicit device selection (also suitable for headless startup)
lmrs --backend cuda --gpu-device 0 --model qwen3-0.6b-q8_0
lmrs --backend cuda --gpu-devices 0,1 --model qwen3-0.6b-q8_0
lmrs --backend cpu

# Noninteractive selection: download if needed, save and start
lmrs --model qwen3-0.6b-q8_0
# Equivalent explicit subcommand
lmrs run qwen3-0.6b-q8_0

# Or load a custom GGUF file and persist its absolute path
lmrs serve --model /path/to/model.gguf --port 8080 --ctx-size 16384 --slots 2
```

With a subcommand, put its options after the subcommand (`lmrs serve
--port 9090`). Headless startup requires either a saved model or `--model`;
without either it returns a clear error instead of waiting for terminal input.
In headless mode, `backend="auto"` selects the configured CUDA device when
available, otherwise CPU. `--gpu-layers auto` enables explicit mixed CPU/GPU
placement. A model that cannot fit the selected policy fails with a memory
estimate rather than silently reducing context or slots.

Continue with the [HTTP request examples](api.md#request-examples),
[client integration](clients.md), [configuration](configuration.md), or
[systemd service](systemd.md).
