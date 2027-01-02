# Quality profiles and reproducible evaluation

[Documentation](README.md)

## Task profiles

Quality suite version 2 distinguishes task profiles:

| Profile | Coverage |
| --- | --- |
| `balanced` | Arithmetic, strict natural JSON, tool selection and planning. |
| `text` | Reading, instructions, classification and arithmetic. |
| `coding` | Small, objectively checked Rust code-understanding tasks. |
| `agent` | Tool selection, correction after an error, discovery and multi-turn results. |
| `extraction` | Typed extraction with schema-constrained output and independent expected values. |

Choose a profile during optimization:

```bash
lmrs --optimize --quality-profile agent
```

`quality_profile` is saved in configuration. Fresh optimization defaults to
`balanced` unless explicitly overridden. Agent optimization excludes models
without native tools; evaluation also rejects that incompatible combination.
The balanced profile retains text/JSON-only coverage for text-only models.

## Selection and independent validation

Temperature selection still compares **0, 0.2, 0.4 and 0.7**, using seeds **42**
and **2027**. The selected temperature maximizes the fraction of passing cases;
ties prefer the lower temperature. Each worker is isolated and limited to
**300 seconds**, with **96 generated tokens per round** during optimization.

After selection, one additional worker runs the chosen temperature against the
separate `validation` partition. Its prompts and data differ from the tuning
partition. This result is reported independently and never used to reselect the
temperature. A validation timeout/failure is visible in the recommendation and
report, rather than becoming a fabricated score.

The agent discovery case spans three actual model generations: discover a
method, call the newly advertised method, then consume its result and return the
requested answer. Tool results and registry updates are supplied by the test
harness. No real tools, shell commands, network services or generated programs
are executed.

A case passes only when every required round completes and matches its expected
result. Invalid/unknown calls, wrong arguments and incomplete continuations fail.
The final response is checked too; a correct first call alone is insufficient.
Extraction grammars constrain types and structure, while the expected field
values are checked separately and are not forced into the grammar.

The optimizer report retains its existing `temperature_calibration` section and
adds the profile, suite version, model fingerprint, validation trial or validation
failure, per-round outputs and timing data.

## Evaluate without changing server settings

```bash
lmrs evaluate --model /models/model.gguf --backend cpu \
  --ctx-size 32k --slots 1 --threads 8 --temperature 0 \
  --quality-profile agent --report agent-validation.json
```

The default partition is `validation`; `--partition tuning` runs the selection
tasks instead. `--constrain-tools` enables the same native grammar path as the
HTTP server. `--thinking` / `--no-thinking` and the supported backend/context
options work here too.

For longer reasoning or custom tasks, `--max-tokens-per-round N` accepts 1–4096
(default 96). A round also has a 16 KiB generated-text limit; the worker deadline
remains 300 seconds. The context floor is 32k.

The command resolves an already available model, runs an isolated worker and
prints JSON or creates a **new** report file. It does not download models, write
the saved configuration or replace existing reports. A completed evaluation
returns success even if some tasks fail. To use it as a quality gate:

```bash
lmrs evaluate --model /models/model.gguf --quality-profile extraction \
  --temperature 0 --min-pass-rate 1 --report extraction-validation.json
```

`--min-pass-rate` is a fraction in [0,1]. A lower score returns a nonzero exit
status after preserving the report.

## Custom task suites

`--suite tasks.json` accepts a JSON array of at most 16 cases, with a maximum
file size of 64 KiB. Each case can have up to three follow-up rounds.

```json
[
  {
    "name": "read_status",
    "prompt": "Call get_status, then return only its status as JSON.",
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_status",
          "parameters": {"type": "object", "additionalProperties": false}
        }
      }
    ],
    "expected": {"tool": {"name": "get_status", "arguments": {}}},
    "follow_ups": [
      {
        "tool_result": {"status": "ready"},
        "schema": {
          "type": "object",
          "properties": {"status": {"type": "string"}},
          "required": ["status"],
          "additionalProperties": false
        },
        "expected": {"json": {"status": "ready"}}
      }
    ]
  }
]
```

Expected outputs are `{"text":"..."}`, `{"json":...}` or
`{"tool":{"name":"...","arguments":{...}}}`. Text comparisons allow outer
whitespace; JSON comparisons reject duplicate keys, preserve array order and
treat equivalent numeric spellings such as `3` and `3.0` alike without rounding
integer IDs through floating point. Tool cases
expect exactly one call with matching arguments. `history` supplies optional
initial messages. Follow-ups may include `user_update`, a replacement `tools`
registry and a `schema` for the final response.

## Reproducibility and scope

Reports identify the model by canonical path, byte size and SHA-256. They also
record the task-suite and dependency-lockfile fingerprints, engine version,
protocol, CPU/backend/device, memory plan, configuration, seeds and budgets.
Model hashing is performed once by the parent, outside the timed worker.

Rounds start from a cold KV state to avoid contamination between candidate
temperatures and seeds. Reported elapsed times include worker/model loading or
case execution as indicated; they are not HTTP latency or concurrent-throughput
measurements. Tool continuations and model reasoning are retained in local
reports for inspection.

These bounded suites measure their specified tasks, not universal intelligence.
The coding profile checks understanding, not compilation of generated projects.
Use representative custom cases and separate held-out data for deployment
decisions. Numerical CPU/GPU/reference checks remain independent of task scores.

## Paired T4 acceptance

The agent validation partition was run at temperature 0 with the same model,
memory settings and seeds, toggling only native tool constraints:

| Model | Tool constraints off | Tool constraints on |
| --- | ---: | ---: |
| Ministral 3 8B Q8_0 | 2/4 | 2/4 |
| Qwen3.5 2B Q4_K_M | 4/4 | 4/4 |

The case-defined final JSON schema is active in both variants. Ministral's two
failed samples returned the right names in reversed order; these semantic errors
remain failures. The counts cover only these two cases and two seeds.

This comparison caught two implementation regressions that syntax-only tests
missed: forcing compact JSON masked normal space-prefixed value tokens, and a
greedy XML string consumed the beginning of its closing delimiter. Flexible
bounded whitespace and lazy delimiter matching restored baseline task scores.
Both cases now have token-level regression tests. Structural validity alone is
not sufficient evidence of preserved answer quality.
