//! Small deterministic GGUF fixtures for complete hybrid-model regressions.
use crate::{cache::encode_q8, gguf::MetaValue as V, quant};
use std::{
    path::PathBuf,
    sync::atomic::{AtomicUsize, Ordering},
};

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
fn kind(v: &V) -> u32 {
    match v {
        V::U32(_) => 4,
        V::I32(_) => 5,
        V::F32(_) => 6,
        V::Bool(_) => 7,
        V::String(_) => 8,
        V::Array(_) => 9,
        _ => panic!("fixture metadata type"),
    }
}
fn value(out: &mut Vec<u8>, v: &V) {
    match v {
        V::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        V::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        V::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
        V::Bool(v) => out.push(u8::from(*v)),
        V::String(v) => string(out, v),
        V::Array(values) => {
            out.extend_from_slice(&kind(&values[0]).to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for v in values {
                value(out, v);
            }
        }
        _ => unreachable!(),
    }
}

pub fn hybrid_model(quantized: bool) -> PathBuf {
    hybrid_model_variant(quantized, false)
}

pub fn hybrid_model_variant(quantized: bool, wide_delta: bool) -> PathBuf {
    hybrid_fixture(quantized, wide_delta, false, 256)
}

pub fn hybrid_dense_model(quantized: bool) -> PathBuf {
    hybrid_dense_model_with_context(quantized, 256)
}

pub fn hybrid_dense_model_with_context(quantized: bool, context: u32) -> PathBuf {
    hybrid_fixture(quantized, false, true, context)
}

pub fn mistral_tokenizer(format: crate::mistral::Format) -> Vec<(String, V)> {
    use crate::mistral::Format;
    let tekken = format == Format::Tekken;
    let mut tokens = if tekken {
        crate::tokenizer::fixture_byte_tokens()
    } else {
        (0..256).map(|b| format!("<0x{b:02X}>")).collect()
    };
    let mut types = vec![if tekken { 1 } else { 6 }; tokens.len()];
    if !tekken {
        for token in ["▁", "a", "b", "c", "ab", "bc"] {
            tokens.push(token.into());
            types.push(1);
        }
    }
    let specials = if format == Format::Legacy {
        vec!["<unk>", "<s>", "</s>"]
    } else {
        vec![
            "<unk>",
            "<s>",
            "</s>",
            "[INST]",
            "[/INST]",
            "[TOOL_CALLS]",
            "[AVAILABLE_TOOLS]",
            "[/AVAILABLE_TOOLS]",
            "[TOOL_RESULTS]",
            "[/TOOL_RESULTS]",
            "[ARGS]",
            "[SYSTEM_PROMPT]",
            "[/SYSTEM_PROMPT]",
        ]
    };
    let bos = tokens.len() + 1;
    let eos = tokens.len() + 2;
    for token in specials {
        tokens.push(token.into());
        types.push(3);
    }
    let scores = (0..tokens.len()).map(|i| V::F32(-(i as f32))).collect();
    let mut meta = vec![
        (
            "general.architecture".into(),
            V::String(if tekken { "mistral3" } else { "llama" }.into()),
        ),
        (
            "tokenizer.ggml.model".into(),
            V::String(if tekken { "gpt2" } else { "llama" }.into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            V::String(if tekken { "tekken" } else { "default" }.into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            V::Array(tokens.into_iter().map(V::String).collect()),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            V::Array(types.into_iter().map(V::I32).collect()),
        ),
        ("tokenizer.ggml.bos_token_id".into(), V::U32(bos as u32)),
        ("tokenizer.ggml.eos_token_id".into(), V::U32(eos as u32)),
        ("tokenizer.ggml.add_bos_token".into(), V::Bool(true)),
    ];
    if tekken {
        meta.push((
            "tokenizer.ggml.merges".into(),
            V::Array(vec![V::String("missing missing".into())]),
        ));
    } else {
        meta.push(("tokenizer.ggml.scores".into(), V::Array(scores)));
    }
    meta
}

pub fn mistral_model(format: crate::mistral::Format, quantized: bool) -> PathBuf {
    let mut meta = mistral_tokenizer(format);
    let vocab = meta
        .iter()
        .find(|(k, _)| k == "tokenizer.ggml.tokens")
        .unwrap()
        .1
        .as_array()
        .unwrap()
        .len();
    let arch = if format == crate::mistral::Format::Tekken {
        "mistral3"
    } else {
        "llama"
    };
    for (key, value) in [
        ("block_count", 2),
        ("context_length", 65536),
        ("embedding_length", 32),
        ("feed_forward_length", 64),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 16),
        ("attention.value_length", 16),
        ("rope.dimension_count", 16),
    ] {
        meta.push((format!("{arch}.{key}"), V::U32(value)));
    }
    meta.push((
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        V::F32(1e-5),
    ));
    meta.push((format!("{arch}.rope.freq_base"), V::F32(10000.0)));
    if arch == "mistral3" {
        meta.extend([
            (
                "mistral3.rope.scaling.type".into(),
                V::String("yarn".into()),
            ),
            ("mistral3.rope.scaling.factor".into(), V::F32(4096.0)),
            (
                "mistral3.rope.scaling.original_context_length".into(),
                V::U32(16),
            ),
            (
                "mistral3.rope.scaling.yarn_log_multiplier".into(),
                V::F32(1.0),
            ),
            ("mistral3.attention.temperature_scale".into(), V::F32(0.1)),
        ]);
    }
    let mut tensors = Vec::new();
    let mut seed = 29u32;
    let mut add = |name: String, dims: Vec<usize>, norm: bool| {
        let elements = dims.iter().product::<usize>();
        let values: Vec<f32> = (0..elements)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if norm {
                    1.0
                } else {
                    ((seed >> 8) as f32 / 16777216.0 - 0.5) * 0.5
                }
            })
            .collect();
        let (ty, bytes) = if quantized && !norm {
            let mut bytes = vec![0; elements / 32 * 34];
            for (src, dest) in values.chunks_exact(32).zip(bytes.chunks_exact_mut(34)) {
                encode_q8(src, dest).unwrap();
            }
            (quant::GGML_TYPE_Q8_0, bytes)
        } else {
            (
                quant::GGML_TYPE_F32,
                values.into_iter().flat_map(f32::to_le_bytes).collect(),
            )
        };
        tensors.push((name, dims, ty, bytes));
    };
    add("token_embd.weight".into(), vec![32, vocab], false);
    if arch == "llama" {
        add("output.weight".into(), vec![32, vocab], false);
    }
    add("output_norm.weight".into(), vec![32], true);
    for layer in 0..2 {
        for name in ["attn_norm.weight", "ffn_norm.weight"] {
            add(format!("blk.{layer}.{name}"), vec![32], true);
        }
        for (name, dims) in [
            ("attn_q.weight", vec![32, 64]),
            ("attn_k.weight", vec![32, 32]),
            ("attn_v.weight", vec![32, 32]),
            ("attn_output.weight", vec![64, 32]),
            ("ffn_gate.weight", vec![32, 64]),
            ("ffn_up.weight", vec![32, 64]),
            ("ffn_down.weight", vec![64, 32]),
        ] {
            add(format!("blk.{layer}.{name}"), dims, false);
        }
    }
    write_gguf(meta, tensors)
}

pub fn minicpm5_model(quantized: bool) -> PathBuf {
    let source = mistral_model(crate::mistral::Format::Tekken, quantized);
    let g = crate::gguf::Gguf::open(&source).unwrap();
    let mut meta = g
        .metadata
        .iter()
        .filter(|(key, _)| {
            !key.contains("rope.scaling.") && !key.ends_with("attention.temperature_scale")
        })
        .map(|(key, value)| (key.replace("mistral3.", "llama."), value.clone()))
        .collect::<Vec<_>>();
    let set = |meta: &mut Vec<(String, V)>, key: &str, value: V| {
        if let Some(entry) = meta.iter_mut().find(|(name, _)| name == key) {
            entry.1 = value;
        } else {
            meta.push((key.into(), value));
        }
    };
    set(&mut meta, "general.architecture", V::String("llama".into()));
    set(
        &mut meta,
        "tokenizer.ggml.pre",
        V::String("minicpm5".into()),
    );
    set(&mut meta, "tokenizer.ggml.add_bos_token", V::Bool(false));
    set(&mut meta, "tokenizer.ggml.bos_token_id", V::U32(256));
    set(&mut meta, "tokenizer.ggml.eos_token_id", V::U32(257));
    let V::Array(tokens) = &mut meta
        .iter_mut()
        .find(|(key, _)| key == "tokenizer.ggml.tokens")
        .unwrap()
        .1
    else {
        unreachable!()
    };
    for (index, token) in [
        "<s>",
        "</s>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<function",
        "</function>",
        "<param",
        "</param>",
        "<tools>",
        "</tools>",
        "<unk>",
        "<extra>",
    ]
    .into_iter()
    .enumerate()
    {
        if let Some(dest) = tokens.get_mut(256 + index) {
            *dest = V::String(token.into());
        }
    }
    let mut tensors = g
        .tensors
        .iter()
        .map(|t| {
            (
                t.name.clone(),
                t.dims.iter().map(|&n| n as usize).collect(),
                t.ty,
                g.data(t).to_vec(),
            )
        })
        .collect::<Vec<_>>();
    let embedding = g.tensor("token_embd.weight").unwrap();
    tensors.push((
        "output.weight".into(),
        embedding.dims.iter().map(|&n| n as usize).collect(),
        embedding.ty,
        g.data(embedding).to_vec(),
    ));
    write_gguf(meta, tensors)
}

/// A deterministic protocol fixture: emit a scripted tool call after a user
/// prompt, then acknowledge the client's tool-error result on the next step.
pub fn tool_feedback_model(
    name: &str,
    arguments: &str,
    acknowledgement: &str,
    repeat: bool,
) -> PathBuf {
    let mut meta = mistral_tokenizer(crate::mistral::Format::Tekken);
    let (vocab, ids) = {
        let V::Array(tokens) = &mut meta
            .iter_mut()
            .find(|(key, _)| key == "tokenizer.ggml.tokens")
            .unwrap()
            .1
        else {
            unreachable!()
        };
        for token in [name, arguments, acknowledgement] {
            tokens.push(V::String(token.into()));
        }
        let names = [
            "[/INST]",
            "[TOOL_CALLS]",
            name,
            "[ARGS]",
            arguments,
            "[/TOOL_RESULTS]",
            acknowledgement,
            "</s>",
        ];
        let ids: Vec<usize> = names
            .iter()
            .map(|name| {
                tokens
                    .iter()
                    .position(|v| v.as_str() == Some(*name))
                    .unwrap()
            })
            .collect();
        (tokens.len(), ids)
    };
    let V::Array(types) = &mut meta
        .iter_mut()
        .find(|(key, _)| key == "tokenizer.ggml.token_type")
        .unwrap()
        .1
    else {
        unreachable!()
    };
    types.extend([V::I32(1), V::I32(1), V::I32(1)]);
    for (key, value) in [
        ("block_count", 1),
        ("context_length", 65536),
        ("embedding_length", 32),
        ("feed_forward_length", 64),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("rope.dimension_count", 8),
    ] {
        meta.push((format!("mistral3.{key}"), V::U32(value)));
    }
    meta.push((
        "mistral3.attention.layer_norm_rms_epsilon".into(),
        V::F32(1e-5),
    ));
    let mut embedding = vec![0.0f32; vocab * 32];
    let mut output = vec![0.0f32; vocab * 32];
    // If constraints mask the scripted transition, prefer visible JSON bytes
    // over arbitrary padding. Strong scripted transitions still dominate.
    let V::Array(vocabulary) = &meta
        .iter()
        .find(|(key, _)| key == "tokenizer.ggml.tokens")
        .unwrap()
        .1
    else {
        unreachable!()
    };
    for (id, token) in vocabulary.iter().enumerate() {
        embedding[id * 32 + 31] = 1.0;
        if token
            .as_str()
            .is_some_and(|s| s.len() == 1 && s.as_bytes()[0].is_ascii_graphic())
        {
            output[id * 32 + 31] = 0.001;
        }
    }
    let transitions = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, if repeat { 4 } else { 7 }),
        (5, 6),
        (6, 7),
    ];
    for (column, (from, to)) in transitions.into_iter().enumerate() {
        embedding[ids[from] * 32 + column] = 1.0;
        output[ids[to] * 32 + column] = 100.0;
    }
    let mut tensors = Vec::new();
    let mut add = |name: &str, dims: Vec<usize>, values: Vec<f32>| {
        tensors.push((
            name.into(),
            dims,
            quant::GGML_TYPE_F32,
            values.into_iter().flat_map(f32::to_le_bytes).collect(),
        ));
    };
    add("token_embd.weight", vec![32, vocab], embedding);
    add("output.weight", vec![32, vocab], output);
    for name in [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
    ] {
        add(name, vec![32], vec![1.0; 32]);
    }
    for (name, cols, rows) in [
        ("attn_q", 32, 32),
        ("attn_k", 32, 8),
        ("attn_v", 32, 8),
        ("attn_output", 32, 32),
        ("ffn_gate", 32, 64),
        ("ffn_up", 32, 64),
        ("ffn_down", 64, 32),
    ] {
        add(
            &format!("blk.0.{name}.weight"),
            vec![cols, rows],
            vec![0.0; cols * rows],
        );
    }
    write_gguf(meta, tensors)
}

fn hybrid_fixture(quantized: bool, wide_delta: bool, dense: bool, context: u32) -> PathBuf {
    let key_heads = if wide_delta {
        16
    } else if dense {
        4
    } else {
        2
    };
    let value_heads = if wide_delta { 32 } else { 4 };
    let head_dim = if wide_delta { 128 } else { 8 };
    let kernel = if wide_delta { 4 } else { 3 };
    let value_width = value_heads * head_dim;
    let conv_width = 2 * key_heads * head_dim + value_width;
    let mut meta: Vec<(String, V)> = Vec::new();
    let mut add = |key: &str, v: V| meta.push((key.into(), v));
    let arch = if dense { "qwen35" } else { "qwen35moe" };
    add("general.architecture", V::String(arch.into()));
    for (key, n) in [
        ("block_count", 4),
        ("context_length", context),
        ("embedding_length", 32),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("rope.dimension_count", 4),
        ("ssm.conv_kernel", kernel as u32),
        ("ssm.state_size", head_dim as u32),
        ("ssm.group_count", key_heads as u32),
        ("ssm.time_step_rank", value_heads as u32),
        ("ssm.inner_size", value_width as u32),
    ] {
        add(&format!("{arch}.{key}"), V::U32(n));
    }
    if dense {
        add("qwen35.feed_forward_length", V::U32(64));
        add("qwen35.full_attention_interval", V::U32(4));
    } else {
        for (key, n) in [
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 32),
            ("expert_shared_feed_forward_length", 32),
        ] {
            add(&format!("{arch}.{key}"), V::U32(n));
        }
        add(
            "qwen35moe.attention.recurrent_layers",
            V::Array([true, true, true, false].into_iter().map(V::Bool).collect()),
        );
    }
    add(&format!("{arch}.rope.freq_base"), V::F32(10000.0));
    add(
        &format!("{arch}.attention.layer_norm_rms_epsilon"),
        V::F32(1e-6),
    );
    add("tokenizer.ggml.model", V::String("gpt2".into()));
    add("tokenizer.ggml.pre", V::String("qwen35".into()));
    let mut tokens = crate::tokenizer::fixture_byte_tokens();
    tokens.extend(["<|endoftext|>", "<|im_start|>", "<|im_end|>"].map(str::to_string));
    let vocab = tokens.len();
    add(
        "tokenizer.ggml.tokens",
        V::Array(tokens.into_iter().map(V::String).collect()),
    );
    add(
        "tokenizer.ggml.token_type",
        V::Array(
            (0..vocab)
                .map(|i| V::U32(if i < 256 { 1 } else { 3 }))
                .collect(),
        ),
    );
    // A harmless absent merge pair leaves the byte-only BPE vocabulary intact.
    add(
        "tokenizer.ggml.merges",
        V::Array(vec![V::String("missing missing".into())]),
    );
    add("tokenizer.ggml.eos_token_id", V::U32(258));
    let mut tensors = Vec::<(String, Vec<usize>, u32, Vec<u8>)>::new();
    let mut seed = 17u32;
    let mut tensor = |name: String, dims: Vec<usize>, fixed: Option<Vec<f32>>, matrix: bool| {
        let n = dims.iter().product();
        let values = fixed.unwrap_or_else(|| {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32 / 16777216.0 - 0.5) * 0.3
                })
                .collect()
        });
        assert_eq!(values.len(), n);
        let (ty, data) = if quantized && matrix {
            assert_eq!(dims[0] % 32, 0);
            let mut data = vec![0; n / 32 * 34];
            for (v, b) in values.chunks_exact(32).zip(data.chunks_exact_mut(34)) {
                encode_q8(v, b).unwrap();
            }
            (quant::GGML_TYPE_Q8_0, data)
        } else {
            (
                quant::GGML_TYPE_F32,
                values.into_iter().flat_map(f32::to_le_bytes).collect(),
            )
        };
        tensors.push((name, dims, ty, data));
    };
    tensor("token_embd.weight".into(), vec![32, vocab], None, true);
    if !dense {
        tensor("output.weight".into(), vec![32, vocab], None, true);
    }
    tensor(
        "output_norm.weight".into(),
        vec![32],
        Some(vec![1.0; 32]),
        false,
    );
    for layer in 0..4 {
        for name in ["attn_norm.weight", "post_attention_norm.weight"] {
            tensor(
                format!("blk.{layer}.{name}"),
                vec![32],
                Some(vec![1.0; 32]),
                false,
            );
        }
        if dense {
            for name in ["ffn_gate.weight", "ffn_up.weight"] {
                tensor(format!("blk.{layer}.{name}"), vec![32, 64], None, true);
            }
            tensor(
                format!("blk.{layer}.ffn_down.weight"),
                vec![64, 32],
                None,
                true,
            );
        } else {
            for name in [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                tensor(format!("blk.{layer}.{name}"), vec![32, 32, 4], None, true);
            }
            tensor(
                format!("blk.{layer}.ffn_gate_inp.weight"),
                vec![32, 4],
                None,
                false,
            );
            tensor(
                format!("blk.{layer}.ffn_gate_inp_shexp.weight"),
                vec![32],
                None,
                false,
            );
            for name in [
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                tensor(format!("blk.{layer}.{name}"), vec![32, 32], None, true);
            }
        }
        if layer == 3 {
            for (name, rows) in [
                ("attn_q.weight", 64),
                ("attn_k.weight", 8),
                ("attn_v.weight", 8),
                ("attn_output.weight", 32),
            ] {
                tensor(format!("blk.{layer}.{name}"), vec![32, rows], None, true);
            }
            for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                tensor(
                    format!("blk.{layer}.{name}"),
                    vec![8],
                    Some(vec![1.0; 8]),
                    false,
                );
            }
        } else {
            for (name, rows) in [
                ("attn_qkv.weight", conv_width),
                ("attn_gate.weight", value_width),
                ("ssm_alpha.weight", value_heads),
                ("ssm_beta.weight", value_heads),
            ] {
                tensor(format!("blk.{layer}.{name}"), vec![32, rows], None, true);
            }
            tensor(
                format!("blk.{layer}.ssm_out.weight"),
                vec![value_width, 32],
                None,
                true,
            );
            tensor(
                format!("blk.{layer}.ssm_conv1d.weight"),
                vec![kernel, conv_width],
                Some(
                    (0..conv_width)
                        .flat_map(|_| {
                            if wide_delta {
                                vec![0.05, 0.15, 0.3, 0.5]
                            } else {
                                vec![0.15, 0.35, 0.5]
                            }
                        })
                        .collect(),
                ),
                false,
            );
            tensor(
                format!("blk.{layer}.ssm_a"),
                vec![value_heads],
                Some(
                    (if wide_delta {
                        vec![-0.03, -1.2, -40.0, -72.0]
                    } else {
                        vec![-0.5, -0.8, -1.0, -1.2]
                    })
                    .into_iter()
                    .cycle()
                    .take(value_heads)
                    .collect(),
                ),
                false,
            );
            tensor(
                format!("blk.{layer}.ssm_dt.bias"),
                vec![value_heads],
                Some(
                    [-0.1, 0.1, -0.2, 0.2]
                        .into_iter()
                        .cycle()
                        .take(value_heads)
                        .collect(),
                ),
                false,
            );
            tensor(
                format!("blk.{layer}.ssm_norm.weight"),
                vec![head_dim],
                Some(vec![1.0; head_dim]),
                false,
            );
        }
    }
    write_gguf(meta, tensors)
}

pub fn write_gguf(
    meta: Vec<(String, V)>,
    tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)>,
) -> PathBuf {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (key, v) in meta {
        string(&mut out, &key);
        out.extend_from_slice(&kind(&v).to_le_bytes());
        value(&mut out, &v);
    }
    let mut payload = Vec::new();
    for (name, dims, ty, data) in tensors {
        payload.resize(payload.len().next_multiple_of(32), 0);
        string(&mut out, &name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in dims {
            out.extend_from_slice(&(d as u64).to_le_bytes());
        }
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        payload.extend_from_slice(&data);
    }
    out.resize(out.len().next_multiple_of(32), 0);
    out.extend_from_slice(&payload);
    static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
    let root = std::env::var_os("LMRS_TEST_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp/opencode/lmrs-fixtures"));
    std::fs::create_dir_all(&root).unwrap();
    let path = root.join(format!(
        "hybrid-{}-{}.gguf",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, out).unwrap();
    path
}
