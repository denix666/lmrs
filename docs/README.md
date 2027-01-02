# Documentation

[Project overview](../README.md)

## User guides

| Topic | Contents |
| --- | --- |
| [Getting started](getting-started.md) | Requirements, builds, first launch, model selection and upgrading from 0.1.x. |
| [Automatic setup](optimize.md) | Measured hardware tuning, context ≥32k and timestamped configuration backups. |
| [Temperature](temperature.md) | Server-side sampling defaults and measured agent-temperature calibration. |
| [Quality profiles](quality.md) | Task profiles, independent validation, multi-turn cases and reproducible evaluation reports. |
| [Structured output](structured-output.md) | Shared native protocols, JSON Schema, constrained tools and explicit model aliases. |
| [CLI reference](cli.md) | Commands and server options. |
| [Model catalog](models.md) | All model choices, memory-fit statuses and Qwen3.5-9B artifact details. |
| [Mistral models](mistral.md) | Mistral 7B / Ministral 3 support, tokenization, chat/tools and validation. |
| [MiniCPM5](minicpm5.md) | MiniCPM5-2B, byte BPE, reasoning, native XML tools and validation. |
| [Configuration](configuration.md) | Saved settings, context capacity, RoPE, KV formats and memory planning. |
| [systemd service](systemd.md) | Installation, service management, logs and startup at boot. |
| [CUDA](cuda.md) | GPU selection, weight storage, KV offload and concurrent slots. |
| [Mixed CPU/GPU](cpu-gpu.md) | Partial GPU layer placement, RAM/VRAM planning and cache behavior. |
| [Multi-GPU](multi-gpu.md) | Layer/tensor/expert placement, transport and hardware acceptance. |
| [HTTP API](api.md) | Endpoints, request examples, streaming, thinking, tools and prefix caching. |
| [Serving reliability](serving.md) | Admission/output budgets, deadlines, cancellation, readiness and runtime metrics. |
| [Client integration](clients.md) | OpenAI-compatible clients, OpenCode, Magpie and context-limit troubleshooting. |

## Development and measurements

| Topic | Contents |
| --- | --- |
| [Performance](performance.md) | Benchmarking, profiling and historical CPU/T4 measurements. |
| [Architecture](architecture.md) | Engine design, source map, supported features and implementation limits. |
| [Project review](project-review.md) | Historical cleanup report and prioritized follow-up work. |

Build, test and script commands assume the repository root as the working
directory. Examples using `lmrs` assume the executable is on `PATH`; otherwise
use `./target/release/lmrs`. Generic API examples use the default port `8080`;
use the address and port from your running server's configuration.
