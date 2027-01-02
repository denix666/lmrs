# CLI reference

[Documentation](README.md)

## Commands

| Command | Description |
| --- | --- |
| `lmrs [server options]` | Start with saved settings, or run first-time hardware/model selection. |
| `lmrs --optimize [--model <id-or-path>] [--ctx-size N] [--host HOST] [--port PORT]` | Benchmark fresh hardware profiles with context ≥32k, calibrate default temperature, back up the old file and start after confirmation. |
| `lmrs detect [--ctx-size N] [--slots N]` | Detect CPU/RAM/GPU, measure memory bandwidth, show recommended models. |
| `lmrs models [--ctx-size N] [--slots N]` | List catalog models with parameter count, quantization, disk/RAM requirements, estimated decode speed, download status, catalog context, license and description. |
| `lmrs pull <model-id>` | Download a catalog model into the models directory. |
| `lmrs run <model-id>` | Select a model, download if missing, save settings and start the server. |
| `lmrs serve [server options]` | Same first-run/saved-settings workflow as the default command. |
| `lmrs bench [--model <id-or-path>] [--tokens N] [--prompt-tokens N] [--threads N] [--backend cpu\|cuda\|auto] [--gpu-device N]` | Measure prefill and decode throughput and print generated text. |
| `lmrs evaluate [--model <id-or-path>] [--quality-profile NAME] [--suite FILE] [--report FILE]` | Evaluate a task suite in an isolated worker, without saving configuration; optionally enforce `--min-pass-rate`. |
| `lmrs inspect <id-or-path>` | Dump GGUF metadata, tensor count and tokenizer info. |
| `lmrs tokenize <id-or-path> --text "..."` | Show token ids/pieces for a prompt and verify round-trip decoding. |

`threads=0` (the default) uses the logical CPUs available to the process. The best
thread count depends on the hardware and workload; `--optimize` compares measured
candidates.

## Server options

Server options: `--model <id-or-path>`, `--host`, `--port`, `--ctx-size`,
`--slots`, `--threads`, `--backend auto|cpu|cuda`, `--gpu-device`, `--gpu-devices`,
`--gpu-split auto|layer|tensor|expert`, `--gpu-layers all|auto|N`, `--temperature <0..2>`,
`--thinking`, `--no-thinking`, `--model-alias NAME` (repeatable), `--constrain-tools`
and `--quality-profile balanced|text|coding|agent|extraction`.
Use `--select-model` with the default command or `serve` to choose another model
interactively. `--thinking` and `--no-thinking` are mutually exclusive; omitting
both preserves the saved thinking setting.

`--temperature` saves the API default after successful startup. Explicit API
temperatures override it per request. It conflicts with `--optimize`, which
performs [measured temperature calibration](temperature.md).

Put subcommand options after the subcommand, for example `lmrs serve --port 9090`.

- [First launch and model/backend selection](getting-started.md)
- [Automatic hardware setup](optimize.md)
- [Catalog and memory-fit statuses](models.md)
- [Configuration and long-context options](configuration.md)
- [CUDA memory and slots](cuda.md)
- [Mixed CPU/GPU placement](cpu-gpu.md)
- [Multi-GPU options](multi-gpu.md)
- [Benchmarking and diagnostic variables](performance.md)
- [Quality profiles and custom evaluation suites](quality.md)
- [Structured generation and model aliases](structured-output.md)
