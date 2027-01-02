# Model protocols and structured generation

[Documentation](README.md)

## Shared protocol adapter

Serving, benchmarks and quality evaluation use the same adapter for prompt
rendering, reasoning boundaries, tool history and output parsing. The supported
protocols are Qwen3 JSON tools, Qwen3.5/3.6 XML tools, Mistral v0.2 text, Mistral
v0.3 JSON tool arrays, Ministral 3 native name/argument markers and MiniCPM5 XML/CDATA calls.

`/health` and `/v1/models` expose protocol capabilities. Tool results must match
their pending assistant calls. Duplicate IDs inside one group and missing
results are rejected; reuse in separate completed groups remains supported.
Rejected argument text remains replayable for client error feedback.
Parallel tool results are ordered by their matching call IDs before native
encoding, preserving associations even when clients report results out of order.

## JSON output

The `response_format` request field supports `text`, `json_object` and
`json_schema`. JSON output constrains generation itself using the model's decoded
token vocabulary and llguidance. It does not rewrite a completed answer.

```json
{
  "messages": [{"role": "user", "content": "Extract name and count: name=Mira; count=3."}],
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "record",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {
          "name": {"type": "string"},
          "count": {"type": "integer"}
        },
        "required": ["name", "count"],
        "additionalProperties": false
      }
    }
  },
  "max_tokens": 128
}
```

The supplied schema is included in the model's system instructions so its field
names and descriptions inform generation. Supported reasoning protocols can precede the final
JSON and is returned separately. Protocol-like strings inside JSON values remain
literal content. `json_object` requires an object; `json_schema` can describe
other JSON roots too. A supplied schema is enforced even if its `strict` flag is
false or omitted.

The implementation targets the supported subset of JSON Schema Draft 2020-12.
Unsupported constructs return HTTP 400 rather than silently weakening the
schema. Internal references are supported where the grammar compiler supports
them; external HTTP/file references are disabled. Client `x-guidance` compiler
overrides are rejected. Properties follow schema order. Whitespace remains
flexible (bounded per position), preserving the space-prefixed tokens commonly
used by trained models. Unnecessary compact-format forcing can reduce semantic
quality even when every generated response is valid JSON.

An independent, offline `jsonschema` validator checks the final parsed result.
Duplicate JSON object keys are rejected. This catches converter limitations
such as duplicate additional-property names before a successful finish is
reported. A streamed response can contain partial content before an error;
clients must wait for its successful finish before accepting the result.

## Constrained tools

`tool_choice` implements:

- `"none"`: no structured tool calls, including for Qwen.
- `"auto"`: either text or advertised tool calls.
- `"required"`: at least one advertised call.
- `{"type":"function","function":{"name":"get_weather"}}`: calls to that
  advertised function only.

`parallel_tool_calls: false` limits the response to one call. Required/forced
selection, a strict function definition, or a single-call policy enables the
native tool grammar. Otherwise, unconstrained `auto` remains the compatibility
default, including its existing model-visible error-feedback behavior.

To constrain automatic tool selection explicitly, set `constrain_tools: true`
in the request, or configure the server default:

```bash
lmrs serve --constrain-tools
```

The saved TOML field is `constrain_tools = true`. An explicit request value
overrides that default; it does not override a required/forced choice or a
function's own `strict: true` contract. When constraints are active, all callable
definitions in that response use their declared schemas. Each parsed call is
independently validated before it is emitted to the client. lmrs never executes
the tools.

### Native XML subset

Qwen3.5/3.6 and MiniCPM5 string parameters are native text, unlike JSON arguments. Their
constrained XML adapter currently supports:

- Object roots with `properties`, `required`, `additionalProperties` and common
  schema annotations. It generates declared properties in schema order.
- Raw string properties with `const`, `enum`, `minLength`, `maxLength` and a
  regular-expression `pattern`. Outer `^`/`$` anchors are supported; embedded or
  branch-local assertions are rejected. Patterns with outer anchors must group
  their alternatives, for example `^(a|b)$`.
- Non-string property values through the JSON-schema compiler, including
  nested objects and arrays.

Root composition/references and raw-string `format` are not supported by this
XML adapter. Native closing delimiters cannot occur inside raw string values.
Unsupported schemas produce an explicit error. JSON-output schemas and the
JSON/native-JSON tool families use the broader llguidance schema subset.

MiniCPM5 permits XML closing tags inside CDATA string values. Its constrained
raw-string payload excludes the CDATA terminator `]]>`; complex JSON arguments
are wrapped in CDATA and independently validated after parsing. See
[MiniCPM5](minicpm5.md) for native framing and history behavior.

## Bounds and completion semantics

- Schema/grammar text is limited to 256 KiB; parser work/state budgets are also
  bounded. Grammar construction runs in the preprocessing pool.
- Fast-forward token insertion and backtracking are disabled. Every generated
  token follows the normal model forward/sampling path with a grammar mask.
- `stop` strings are rejected with constrained generation. They could otherwise
  cut a valid token into an invalid JSON/tool payload.
- Combining a JSON `response_format` with active tools is rejected. Request tool
  calls and the structured final answer on separate turns; use
  `tool_choice: "none"` for the final answer if retaining tool definitions.
- Token/context limits still produce `finish_reason: "length"`; a partial JSON
  response is not a completed structured result.
- Constraint failures produce an error, never a fabricated successful finish.

`/metrics` adds `constraint_compile` and `constraint` timing histograms. Schema
compliance improves output reliability; semantic correctness remains evaluated
separately by the [quality suites](quality.md).

## Model identifiers

Requests may omit `model`, use the loaded model ID, or use an explicitly declared
alias. Unknown names return HTTP 404 with `model_not_found`.

```bash
lmrs serve --model /models/custom.gguf --model-alias local --model-alias probe
```

Aliases are saved as `model_aliases = ["local", "probe"]` and listed by
`/v1/models`. Previously, arbitrary names were echoed without validation;
configure an alias when upgrading a client that used that behavior.
