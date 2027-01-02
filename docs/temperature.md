# Default temperature and calibration

[Documentation](README.md)

## Server default

The active profile stores a `temperature` value in `config.toml`:

```toml
temperature = 0.0
```

Use `lmrs serve --temperature 0` to set it explicitly, or let `lmrs --optimize`
choose a measured value. The accepted range is 0 through 2; NaN and infinity
are rejected. Old configurations without this field retain the previous 1.0
default until changed or optimized.

For each HTTP request:

1. An explicit `temperature` wins, including zero.
2. An omitted or `null` value uses the saved server default.

`GET /health` exposes `default_temperature`; the startup and request logs show
the configured and effective values. Request overrides do not persist. At zero,
sampling selects the highest-scoring token. This makes the selection deterministic
for a given set of logits; different numerical backends may still differ.

## Automatic calibration

```bash
lmrs --optimize --model ministral-3-3b-q4_k_m
```

After hardware-profile selection and verification, the wizard evaluates
**0, 0.2, 0.4 and 0.7** for that model and profile. The previous saved temperature
is not used as an input. `--temperature` cannot be combined with `--optimize`.

Each temperature runs in an isolated worker, with:

- The selected context capacity (**at least 32768 tokens**), placement, cache
  formats, threads and slot count. All configured slots are allocated.
- Seeds **42 and 2027** for each control case, with independent cache state.
- `top_p=1`, `top_k=0` and repetition penalty 1, changing only temperature.
- At most **96 generated tokens per round** and a **300-second worker deadline**.
- The model's native text/tool template and the same output parser used by the API.

The control suite checks:

| Check | Required result |
| --- | --- |
| Arithmetic | Exactly `42` for `17 + 25`, allowing surrounding whitespace. |
| Structured JSON | The requested object with a boolean and integer, without Markdown. |
| Tool selection | One `get_weather` call for Vilnius, with the required arguments. |
| Agent planning | One `plan_tasks` call with the requested ordered coding steps. |

Tool cases include multiple tool descriptions to test selection. These are
simulated tools: the calibration never runs their commands or writes their files.
Models such as Mistral 7B v0.2, which lack a supported native tool protocol, run
only the text and JSON cases. Their reduced coverage is shown in the recommendation.

A sample must finish naturally and satisfy its check; reaching the output cap,
malformed tool output, unknown tool names, incorrect arguments and prose instead
of an expected call count as failures. Text and tool parser results are retained
in the report. Forwarded invalid argument JSON is retained as `raw_arguments` and
counts as a failed sample, rather than aborting the calibration worker. Tool
arguments that are valid JSON but fail the expected schema/value check also fail.

The highest fraction of passing checks wins. **Ties prefer the lower temperature.**
All four candidates are evaluated; the result is not derived from GPU size,
parameter count or tokens per second.

Workers that crash, time out or return incomplete results are excluded. If none
completes, optimization fails and preserves the original configuration. If workers
complete but some checks fail, the wizard explicitly shows the selected candidate's
score before asking for confirmation. Even a zero score is reported as such rather
than described as a fully passing profile.

## Saving and interpreting the result

The chosen value is applied through the optimizer's existing confirmation,
successful-startup and timestamped-backup path. A schema-version-2
`optimization_*.json` report includes `temperature_calibration` and
`selected.config.temperature`.

Calibration measures a small, fixed agent-control suite for the already selected
model/profile. It does not rank model intelligence, compile generated programs or
guarantee success on every future task. Long prompts, different tools, reasoning
settings and client overrides can change behavior. Hardware benchmarking continues
to use greedy decoding independently of the saved API temperature.

For coding agents, a lower temperature can substantially improve format stability.
In a reproduced 6655-token game request, temperature 0 yielded the same correct
first tool call in cold-cache, exact-repeat, shared-prefix and independent-reference
runs; the earlier unrestricted temperature-1 response contained malformed tool JSON.
That diagnosis covered the first agent step, not a complete game implementation.

## Acceptance result

Suite version 2 adds task profiles and a separate validation partition after
temperature selection. The historical results below use the original balanced
suite. See [quality evaluation](quality.md) for current profiles and reports.

The first physical calibration used Ministral 3 3B Q4_K_M on a Quadro P620,
with the working 65536-context CUDA/native-weight/F16-KV profile. Each candidate
completed all eight samples in about 39 seconds:

| Temperature | Passed |
| --- | ---: |
| 0.0 | 6/8 |
| 0.2 | 6/8 |
| 0.4 | 6/8 |
| 0.7 | 6/8 |

Arithmetic and both tool checks passed at both seeds. The strict JSON check
failed at every temperature because the model added Markdown fences despite
the instruction. These failures were retained in the report. The equal scores
selected **0.0** according to the lower-temperature tie policy.

CPU-only and CUDA builds each passed 86 ordinary tests. Isolated API checks
verified persistence, health metadata, omitted/null defaults, explicit zero
overrides and range/type errors. A synthetic full-wizard run verified all four
workers, ranking, final application and exact configuration backups. Additional
worker checks exercised Qwen3.5 recurrent-state reset and Mistral v0.2's reduced
text/JSON suite.
