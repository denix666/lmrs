# Client integration

[Documentation](README.md)

## Connection settings

Point any OpenAI-compatible client at `http://127.0.0.1:8080/v1` and use the
loaded model id (or any non-empty string; the server echoes `model`). Use your
configured port if it differs from the default. See the [HTTP API](api.md) for
requests, streaming, reasoning and tool-call semantics.

## OpenCode V2

For OpenCode V2, add a custom provider in `opencode.json(c)`. Set model limits
to match the server's actual context rather than the client's fallback limits:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "lmrs": {
      "package": "@opencode/ai/providers/openai-compatible",
      "name": "lmrs (local)",
      "settings": {
        "baseURL": "http://127.0.0.1:8080/v1"
      },
      "models": {
        "qwen3-0.6b-q8_0": {
          "name": "Qwen3 0.6B Q8_0",
          "capabilities": {
            "tools": true,
            "input": ["text"],
            "output": ["text"]
          },
          "limit": { "context": 16384, "output": 2048 }
        }
      }
    }
  }
}
```

## Magpie

For `magpie`, configure an OpenAI-compatible provider with base URL
`http://127.0.0.1:8080/v1` and model id `qwen3-0.6b-q8_0` (or whichever model
the server is running). Keep tools enabled if you want agent tool calling; the
hardcoded Qwen3 template supports `tools`, `tool_call` and `tool` messages.
For Magpie's compact limit fields, use **16k context** and **2k output** for
this server configuration. If the UI treats `k` as decimal rather than binary,
these values remain within the server's 16384-token context.

When accessing this model through Magpie, merge the model limits into the
existing OpenCode provider entry (using its configured provider/model ids):

```json
{
  "providers": {
    "magpie": {
      "models": {
        "lmrs/qwen3-0.6b-q8_0": {
          "limit": { "context": 16384, "output": 2048 }
        }
      }
    }
  }
}
```

## Qwen3.5-2B sampling

For an OpenCode V2 model served through Magpie, model-specific overrides can set
the actual request sampling and a bounded output budget:

```jsonc
{
  "providers": {
    "magpie": {
      "models": {
        "lmrs/qwen3.5-2b-q4_k_m": {
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 16384, "output": 1024 },
          "body": {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "max_tokens": 1024,
            "enable_thinking": false
          }
        }
      }
    }
  }
}
```

Merge this into the existing provider; the context limit must match the running
server. Sampling belongs to API requests, not the server's TOML configuration.
These values do not guarantee factual accuracy or reliable autonomous tool use.
See [Qwen3.5-2B](qwen35-2b.md) for launch settings and validation results.

## Compaction immediately after the first message

Agent clients send system instructions, tool schemas and memory along with
even a one-word user message. An observed OpenCode `hello` request contained
6670 prompt tokens, so a 4096-token server returned `context_length_exceeded`
and triggered automatic compaction. Compressing an empty conversation cannot
remove the fixed system/tool overhead.

Check `/health` for `n_ctx`, start with `--ctx-size 16384`, and match the client
model limits to it. After an already failed request, retry in a fresh session.
Use the `[engine] prefill=...` log entries to distinguish prompt processing
from an idle request. Long prompts cost more CPU time than the
[short-prompt benchmarks](performance.md), and simultaneous requests share compute resources.
