//! Qwen3.5/3.6 text blocks: gated attention, Gated DeltaNet and dense/sparse FFN.
//! GGUF stores effective RMSNorm weights and negative exp(A_log) already.
use crate::{
    cache::zeros,
    gguf::{Gguf, TensorInfo},
    kernels,
    memory::product,
    model::{ForwardGroup, KvCache, Model, ModelConfig, rmsnorm, rmsnorm_inplace, rope_apply},
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct HybridConfig {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub kernel: usize,
    pub experts: usize,
    pub top_k: usize,
    pub expert_ffn: usize,
    pub shared_ffn: usize,
    pub recurrent: Vec<bool>,
}

impl HybridConfig {
    pub fn from_gguf(g: &Gguf, c: &ModelConfig) -> Result<Self> {
        let get = |key: &str| {
            g.arch_u32(key)
                .map(|v| v as usize)
                .with_context(|| format!("missing {key}"))
        };
        let key_heads = get("ssm.group_count")?;
        let value_heads = get("ssm.time_step_rank")?;
        let key_dim = get("ssm.state_size")?;
        let inner = get("ssm.inner_size")?;
        product(&[key_heads, key_dim, 2])?
            .checked_add(inner)
            .context("DeltaNet projection width overflow")?;
        ensure!(
            key_heads > 0
                && value_heads > 0
                && key_dim > 0
                && value_heads % key_heads == 0
                && inner % value_heads == 0,
            "invalid DeltaNet head dimensions"
        );
        let recurrent =
            if let Some(map) = g.get(&format!("{}.attention.recurrent_layers", g.arch())) {
                map.as_array()
                    .context("invalid recurrent layer map")?
                    .iter()
                    .map(|v| v.as_bool().context("invalid recurrent layer map"))
                    .collect::<Result<Vec<_>>>()?
            } else {
                let interval = g.arch_u32("full_attention_interval").unwrap_or(4) as usize;
                ensure!(interval > 0, "full_attention_interval must be positive");
                (0..c.n_layers).map(|i| (i + 1) % interval != 0).collect()
            };
        let moe = g.arch() == "qwen35moe";
        let cfg = Self {
            key_heads,
            value_heads,
            key_dim,
            value_dim: inner / value_heads,
            kernel: get("ssm.conv_kernel")?,
            experts: if moe { get("expert_count")? } else { 0 },
            top_k: if moe { get("expert_used_count")? } else { 0 },
            expert_ffn: if moe {
                get("expert_feed_forward_length")?
            } else {
                0
            },
            shared_ffn: if moe {
                get("expert_shared_feed_forward_length")?
            } else {
                0
            },
            recurrent,
        };
        ensure!(
            cfg.recurrent.len() == c.n_layers && cfg.kernel >= 2 && cfg.value_dim > 0,
            "invalid hybrid model dimensions"
        );
        ensure!(
            !moe || (cfg.expert_ffn > 0
                && cfg.shared_ffn > 0
                && cfg.top_k > 0
                && cfg.top_k <= cfg.experts),
            "invalid MoE dimensions"
        );
        cfg.state_bytes()?;
        Ok(cfg)
    }
    pub fn qk_width(&self) -> usize {
        self.key_heads * self.key_dim
    }
    pub fn value_width(&self) -> usize {
        self.value_heads * self.value_dim
    }
    pub fn conv_width(&self) -> usize {
        2 * self.qk_width() + self.value_width()
    }
    pub fn full_layers(&self) -> usize {
        self.recurrent.iter().filter(|&&v| !v).count()
    }
    pub fn state_bytes(&self) -> Result<usize> {
        let matrix = product(&[self.value_heads, self.key_dim, self.value_dim, 4])?;
        let conv = product(&[self.conv_width(), self.kernel - 1, 4])?;
        matrix
            .checked_add(conv)
            .context("recurrent state size overflow")
    }
    pub fn total_state_bytes(&self, slots: usize, snapshots: usize) -> Result<usize> {
        product(&[
            self.recurrent.iter().filter(|&&v| v).count(),
            slots,
            self.state_bytes()?,
            snapshots
                .checked_add(1)
                .context("checkpoint count overflow")?,
        ])
    }
}

pub struct FullAttention {
    pub q: TensorInfo,
    pub k: TensorInfo,
    pub v: TensorInfo,
    pub out: TensorInfo,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub cache_layer: usize,
}
pub struct DeltaNet {
    pub qkv: TensorInfo,
    pub z: TensorInfo,
    pub alpha: TensorInfo,
    pub beta: TensorInfo,
    pub out: TensorInfo,
    pub conv: Vec<f32>,
    pub a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
}
pub enum Mixer {
    Full(FullAttention),
    Delta(DeltaNet),
}
pub struct Moe {
    pub router: TensorInfo,
    pub gate: TensorInfo,
    pub up: TensorInfo,
    pub down: TensorInfo,
    pub shared_gate: TensorInfo,
    pub shared_up: TensorInfo,
    pub shared_down: TensorInfo,
    pub shared_router: Vec<f32>,
}
pub struct DenseFfn {
    pub gate: TensorInfo,
    pub up: TensorInfo,
    pub down: TensorInfo,
}
pub enum FeedForward {
    Dense(DenseFfn),
    Moe(Moe),
}
pub struct HybridLayer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub mixer: Mixer,
    pub ffn: FeedForward,
}
pub struct HybridWeights {
    pub cfg: HybridConfig,
    pub layers: Vec<HybridLayer>,
}

#[cfg(feature = "cuda")]
impl HybridLayer {
    pub fn matrices(&self) -> Vec<&TensorInfo> {
        let mut tensors = match &self.mixer {
            Mixer::Full(a) => vec![&a.q, &a.k, &a.v, &a.out],
            Mixer::Delta(d) => vec![&d.qkv, &d.z, &d.alpha, &d.beta, &d.out],
        };
        match &self.ffn {
            FeedForward::Dense(d) => tensors.extend([&d.gate, &d.up, &d.down]),
            FeedForward::Moe(m) => tensors.extend([
                &m.router,
                &m.gate,
                &m.up,
                &m.down,
                &m.shared_gate,
                &m.shared_up,
                &m.shared_down,
            ]),
        }
        tensors
    }
    pub fn vector_elements(&self) -> usize {
        self.attn_norm.len()
            + self.ffn_norm.len()
            + match &self.ffn {
                FeedForward::Dense(_) => 0,
                FeedForward::Moe(m) => m.shared_router.len(),
            }
            + match &self.mixer {
                Mixer::Full(a) => a.q_norm.len() + a.k_norm.len(),
                Mixer::Delta(d) => d.conv.len() + d.a.len() + d.dt_bias.len() + d.norm.len(),
            }
    }
}

impl HybridWeights {
    pub fn load(g: &Gguf, c: &ModelConfig) -> Result<Self> {
        let cfg = HybridConfig::from_gguf(g, c)?;
        let mut layers = Vec::with_capacity(c.n_layers);
        let mut cache_layer = 0;
        for layer in 0..c.n_layers {
            let tensor = |suffix: &str, shape: &[usize]| -> Result<TensorInfo> {
                let t = Model::require_tensor(g, &format!("blk.{layer}.{suffix}"))?;
                ensure!(
                    t.dims.iter().map(|&v| v as usize).eq(shape.iter().copied()),
                    "invalid {} dimensions: {:?}, expected {:?}",
                    t.name,
                    t.dims,
                    shape
                );
                Ok(t)
            };
            let vector = |suffix: &str, n: usize| -> Result<Vec<f32>> {
                Model::read_tensor_f32(g, &tensor(suffix, &[n])?)
            };
            let mixer = if cfg.recurrent[layer] {
                let a = vector("ssm_a", cfg.value_heads)?;
                ensure!(
                    a.iter().all(|&a| a <= 0.0),
                    "GGUF ssm_a must contain negative exp(A_log)"
                );
                Mixer::Delta(DeltaNet {
                    qkv: tensor("attn_qkv.weight", &[c.hidden_size, cfg.conv_width()])?,
                    z: tensor("attn_gate.weight", &[c.hidden_size, cfg.value_width()])?,
                    alpha: tensor("ssm_alpha.weight", &[c.hidden_size, cfg.value_heads])?,
                    beta: tensor("ssm_beta.weight", &[c.hidden_size, cfg.value_heads])?,
                    out: tensor("ssm_out.weight", &[cfg.value_width(), c.hidden_size])?,
                    conv: Model::read_tensor_f32(
                        g,
                        &tensor("ssm_conv1d.weight", &[cfg.kernel, cfg.conv_width()])?,
                    )?,
                    a,
                    dt_bias: vector("ssm_dt.bias", cfg.value_heads)?,
                    norm: vector("ssm_norm.weight", cfg.value_dim)?,
                })
            } else {
                let full = FullAttention {
                    q: tensor("attn_q.weight", &[c.hidden_size, 2 * c.q_dim])?,
                    k: tensor("attn_k.weight", &[c.hidden_size, c.kv_dim])?,
                    v: tensor("attn_v.weight", &[c.hidden_size, c.kv_dim])?,
                    out: tensor("attn_output.weight", &[c.q_dim, c.hidden_size])?,
                    q_norm: vector("attn_q_norm.weight", c.head_dim)?,
                    k_norm: vector("attn_k_norm.weight", c.head_dim)?,
                    cache_layer,
                };
                cache_layer += 1;
                Mixer::Full(full)
            };
            let ffn = if cfg.experts == 0 {
                FeedForward::Dense(DenseFfn {
                    gate: tensor("ffn_gate.weight", &[c.hidden_size, c.n_ff])?,
                    up: tensor("ffn_up.weight", &[c.hidden_size, c.n_ff])?,
                    down: tensor("ffn_down.weight", &[c.n_ff, c.hidden_size])?,
                })
            } else {
                FeedForward::Moe(Moe {
                    router: tensor("ffn_gate_inp.weight", &[c.hidden_size, cfg.experts])?,
                    gate: tensor(
                        "ffn_gate_exps.weight",
                        &[c.hidden_size, cfg.expert_ffn, cfg.experts],
                    )?,
                    up: tensor(
                        "ffn_up_exps.weight",
                        &[c.hidden_size, cfg.expert_ffn, cfg.experts],
                    )?,
                    down: tensor(
                        "ffn_down_exps.weight",
                        &[cfg.expert_ffn, c.hidden_size, cfg.experts],
                    )?,
                    shared_gate: tensor("ffn_gate_shexp.weight", &[c.hidden_size, cfg.shared_ffn])?,
                    shared_up: tensor("ffn_up_shexp.weight", &[c.hidden_size, cfg.shared_ffn])?,
                    shared_down: tensor("ffn_down_shexp.weight", &[cfg.shared_ffn, c.hidden_size])?,
                    shared_router: vector("ffn_gate_inp_shexp.weight", c.hidden_size)?,
                })
            };
            layers.push(HybridLayer {
                attn_norm: vector("attn_norm.weight", c.hidden_size)?,
                ffn_norm: vector("post_attention_norm.weight", c.hidden_size)?,
                mixer,
                ffn,
            });
        }
        Ok(Self { cfg, layers })
    }
}

pub struct DeltaState {
    pub conv: Vec<f32>,
    pub matrix: Vec<f32>,
}
impl Clone for DeltaState {
    fn clone(&self) -> Self {
        Self {
            conv: self.conv.clone(),
            matrix: self.matrix.clone(),
        }
    }
    fn clone_from(&mut self, source: &Self) {
        self.conv.clone_from(&source.conv);
        self.matrix.clone_from(&source.matrix);
    }
}
impl DeltaState {
    pub fn new(c: &HybridConfig) -> Result<Self> {
        Ok(Self {
            conv: zeros(product(&[c.conv_width(), c.kernel - 1])?)?,
            matrix: zeros(product(&[c.value_heads, c.key_dim, c.value_dim])?)?,
        })
    }
    pub fn reset(&mut self) {
        self.conv.fill(0.0);
        self.matrix.fill(0.0);
    }
}
pub struct HybridCache {
    pub states: Vec<Option<DeltaState>>,
    pub snapshot: Option<Vec<Option<DeltaState>>>,
    turn_snapshot: Option<(usize, Vec<Option<DeltaState>>)>,
    pub position: usize,
}
impl HybridCache {
    pub fn new(c: &HybridConfig) -> Result<Self> {
        Ok(Self {
            states: c
                .recurrent
                .iter()
                .map(|&r| {
                    if r {
                        DeltaState::new(c).map(Some)
                    } else {
                        Ok(None)
                    }
                })
                .collect::<Result<_>>()?,
            snapshot: None,
            turn_snapshot: None,
            position: 0,
        })
    }
    pub fn checkpoint(&mut self) {
        if let Some(snapshot) = &mut self.snapshot {
            snapshot.clone_from(&self.states);
        } else {
            self.snapshot = Some(self.states.clone());
        }
    }
    pub fn turn_checkpoint_position(&self) -> Option<usize> {
        self.turn_snapshot.as_ref().map(|(position, _)| *position)
    }
    pub fn checkpoint_turn(&mut self) {
        if let Some((position, snapshot)) = &mut self.turn_snapshot {
            *position = self.position;
            snapshot.clone_from(&self.states);
        } else {
            self.turn_snapshot = Some((self.position, self.states.clone()));
        }
    }
    pub fn restore(&mut self, position: usize) -> Result<()> {
        if position == 0 {
            for state in self.states.iter_mut().flatten() {
                state.reset();
            }
        } else if let Some((saved, snapshot)) = &self.turn_snapshot
            && *saved == position
        {
            self.states.clone_from(snapshot);
        } else {
            self.states.clone_from(
                self.snapshot
                    .as_ref()
                    .context("missing recurrent checkpoint")?,
            );
        }
        // Later checkpoints refer to data that will be overwritten after rewind.
        if position == 0
            || self
                .turn_checkpoint_position()
                .is_some_and(|p| p > position)
        {
            self.turn_snapshot = None;
        }
        self.position = position;
        Ok(())
    }
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Top-k softmax, renormalized over selected experts as in Qwen3.6.
pub fn route(logits: &[f32], top_k: usize) -> Result<Vec<(usize, f32)>> {
    ensure!(
        top_k > 0 && top_k <= logits.len() && logits.iter().all(|v| v.is_finite()),
        "invalid MoE router output"
    );
    let mut indices: Vec<_> = (0..logits.len()).collect();
    indices.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    indices.truncate(top_k);
    let maximum = logits[indices[0]];
    let sum: f32 = indices.iter().map(|&i| (logits[i] - maximum).exp()).sum();
    Ok(indices
        .into_iter()
        .map(|i| (i, (logits[i] - maximum).exp() / sum))
        .collect())
}

pub fn expert_slice(t: &TensorInfo, expert: usize) -> Result<TensorInfo> {
    ensure!(
        t.dims.len() == 3 && expert < t.ne(2) && t.byte_len % t.ne(2) == 0,
        "invalid expert tensor slice"
    );
    let mut view = t.clone();
    view.byte_len = t.byte_len / t.ne(2);
    view.file_offset = t
        .file_offset
        .checked_add(product(&[expert, view.byte_len])?)
        .context("expert offset overflow")?;
    view.dims.truncate(2);
    Ok(view)
}

/// Sequential FP32 reference with parallel independent value heads.
pub fn delta_step(
    c: &HybridConfig,
    w: &DeltaNet,
    state: &mut DeltaState,
    input: &[f32],
    z: &[f32],
    alpha: &[f32],
    beta: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut convolved = vec![0.0; c.conv_width()];
    for channel in 0..c.conv_width() {
        let history = &mut state.conv[channel * (c.kernel - 1)..(channel + 1) * (c.kernel - 1)];
        let weights = &w.conv[channel * c.kernel..(channel + 1) * c.kernel];
        convolved[channel] = silu(
            history.iter().zip(weights).map(|(x, w)| x * w).sum::<f32>()
                + input[channel] * weights[c.kernel - 1],
        );
        history.copy_within(1.., 0);
        history[c.kernel - 2] = input[channel];
    }
    let key_width = c.qk_width();
    let head_size = c.key_dim * c.value_dim;
    let outputs: Vec<Vec<f32>> = state
        .matrix
        .par_chunks_mut(head_size)
        .enumerate()
        .map(|(head, matrix)| {
            // Standard Qwen3.5 GGUF reorders V/Z/decay heads and output
            // columns into tiled order, unlike HF's grouped V-head layout.
            let key_head = head % c.key_heads;
            let q = &convolved[key_head * c.key_dim..(key_head + 1) * c.key_dim];
            let k = &convolved
                [key_width + key_head * c.key_dim..key_width + (key_head + 1) * c.key_dim];
            let v = &convolved
                [2 * key_width + head * c.value_dim..2 * key_width + (head + 1) * c.value_dim];
            let q_scale = 1.0
                / ((q.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt()
                    * (c.key_dim as f32).sqrt());
            let k_scale = 1.0 / (k.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            let decay = (w.a[head] * softplus(alpha[head] + w.dt_bias[head])).exp();
            let beta = sigmoid(beta[head]);
            let mut memory = vec![0.0; c.value_dim];
            let axpy = kernels::axpy_fn();
            for (dim, row) in matrix.chunks_mut(c.value_dim).enumerate() {
                for x in row.iter_mut() {
                    *x *= decay;
                }
                axpy(&mut memory, row, k[dim] * k_scale);
            }
            let delta: Vec<_> = v.iter().zip(memory).map(|(v, m)| (v - m) * beta).collect();
            let mut out = vec![0.0; c.value_dim];
            for (dim, row) in matrix.chunks_mut(c.value_dim).enumerate() {
                axpy(row, &delta, k[dim] * k_scale);
                axpy(&mut out, row, q[dim] * q_scale);
            }
            rmsnorm_inplace(&mut out, &w.norm, eps);
            for (value, &gate) in out
                .iter_mut()
                .zip(&z[head * c.value_dim..(head + 1) * c.value_dim])
            {
                *value *= silu(gate);
            }
            out
        })
        .collect();
    outputs.into_iter().flatten().collect()
}

impl HybridWeights {
    fn dense_forward(model: &Model, ffn: &DenseFfn, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let xs: Vec<_> = input.iter().map(Vec::as_slice).collect();
        let gate = model.matmul(&ffn.gate, &xs);
        let up = model.matmul(&ffn.up, &xs);
        let activation: Vec<Vec<f32>> = gate
            .into_iter()
            .zip(up)
            .map(|(g, u)| g.into_iter().zip(u).map(|(g, u)| silu(g) * u).collect())
            .collect();
        model.matmul(
            &ffn.down,
            &activation.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )
    }

    fn moe_forward(&self, model: &Model, m: &Moe, input: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let xs: Vec<_> = input.iter().map(Vec::as_slice).collect();
        let logits = model.matmul(&m.router, &xs);
        let mut assignments = vec![Vec::new(); self.cfg.experts];
        for (token, row) in logits.iter().enumerate() {
            for (expert, weight) in route(row, self.cfg.top_k)? {
                assignments[expert].push((token, weight));
            }
        }
        let mut out = vec![vec![0.0; model.cfg.hidden_size]; input.len()];
        for (expert, tokens) in assignments.into_iter().enumerate() {
            if tokens.is_empty() {
                continue;
            }
            let rows: Vec<_> = tokens.iter().map(|&(i, _)| input[i].as_slice()).collect();
            let gate = model.matmul(&expert_slice(&m.gate, expert)?, &rows);
            let up = model.matmul(&expert_slice(&m.up, expert)?, &rows);
            let activation: Vec<Vec<f32>> = gate
                .into_iter()
                .zip(up)
                .map(|(g, u)| g.into_iter().zip(u).map(|(g, u)| silu(g) * u).collect())
                .collect();
            let down = model.matmul(
                &expert_slice(&m.down, expert)?,
                &activation.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            );
            for ((token, weight), values) in tokens.into_iter().zip(down) {
                kernels::axpy_fn()(&mut out[token], &values, weight);
            }
        }
        let gate = model.matmul(&m.shared_gate, &xs);
        let up = model.matmul(&m.shared_up, &xs);
        let activation: Vec<Vec<f32>> = gate
            .into_iter()
            .zip(up)
            .map(|(g, u)| g.into_iter().zip(u).map(|(g, u)| silu(g) * u).collect())
            .collect();
        let down = model.matmul(
            &m.shared_down,
            &activation.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        );
        for (token, values) in down.iter().enumerate() {
            let scale = sigmoid(kernels::dot_fn()(&input[token], &m.shared_router));
            kernels::axpy_fn()(&mut out[token], values, scale);
        }
        Ok(out)
    }

    pub fn forward(
        &self,
        model: &Model,
        caches: &mut [KvCache],
        groups: &[ForwardGroup],
        want: &[bool],
    ) -> Result<Vec<Option<Vec<f32>>>> {
        let hidden = self.forward_layers(model, caches, groups, self.layers.len())?;
        let mut out = Vec::with_capacity(groups.len());
        let mut end = 0;
        for (group, &wanted) in groups.iter().zip(want) {
            end += group.tokens.len();
            out.push(if wanted {
                let norm = rmsnorm(&hidden[end - 1], &model.output_norm, model.cfg.rms_eps);
                Some(model.matvec(model.output.as_ref().unwrap_or(&model.token_embd), &norm))
            } else {
                None
            });
        }
        ensure!(
            out.iter().flatten().flatten().all(|v| v.is_finite()),
            "hybrid CPU inference produced non-finite logits"
        );
        Ok(out)
    }

    pub(crate) fn forward_layers(
        &self,
        model: &Model,
        caches: &mut [KvCache],
        groups: &[ForwardGroup],
        layer_count: usize,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            layer_count <= self.layers.len(),
            "CPU hybrid layer range out of bounds"
        );
        let c = &model.cfg;
        let mut hidden = Vec::new();
        let mut positions = Vec::new();
        let mut spans = Vec::new();
        for group in groups {
            let cache = caches[group.slot]
                .hybrid
                .as_mut()
                .context("missing hybrid CPU cache")?;
            ensure!(
                cache.position == group.start_pos,
                "recurrent cache position {} does not match {}",
                cache.position,
                group.start_pos
            );
            let begin = hidden.len();
            for (j, &token) in group.tokens.iter().enumerate() {
                hidden.push(model.embedding(token));
                positions.push(group.start_pos + j);
            }
            spans.push(begin..hidden.len());
        }
        let (cos, sin) = model.rope.batch(&positions);
        for (li, layer) in self.layers.iter().take(layer_count).enumerate() {
            let norm: Vec<_> = hidden
                .iter()
                .map(|h| rmsnorm(h, &layer.attn_norm, c.rms_eps))
                .collect();
            let xs: Vec<_> = norm.iter().map(Vec::as_slice).collect();
            let mixed = match &layer.mixer {
                Mixer::Delta(d) => {
                    let qkv = model.matmul(&d.qkv, &xs);
                    let z = model.matmul(&d.z, &xs);
                    let alpha = model.matmul(&d.alpha, &xs);
                    let beta = model.matmul(&d.beta, &xs);
                    let mut out = vec![Vec::new(); hidden.len()];
                    for (group, span) in groups.iter().zip(&spans) {
                        let state = caches[group.slot].hybrid.as_mut().unwrap().states[li]
                            .as_mut()
                            .context("missing DeltaNet state")?;
                        for b in span.clone() {
                            out[b] = delta_step(
                                &self.cfg, d, state, &qkv[b], &z[b], &alpha[b], &beta[b], c.rms_eps,
                            );
                        }
                    }
                    model.matmul(&d.out, &out.iter().map(Vec::as_slice).collect::<Vec<_>>())
                }
                Mixer::Full(a) => {
                    let q_gate = model.matmul(&a.q, &xs);
                    let mut keys = model.matmul(&a.k, &xs);
                    let values = model.matmul(&a.v, &xs);
                    let mut queries = vec![vec![0.0; c.q_dim]; hidden.len()];
                    let mut gates = queries.clone();
                    for b in 0..hidden.len() {
                        for head in 0..c.n_heads {
                            let query = &mut queries[b][head * c.head_dim..(head + 1) * c.head_dim];
                            let start = head * 2 * c.head_dim;
                            query.copy_from_slice(&q_gate[b][start..start + c.head_dim]);
                            gates[b][head * c.head_dim..(head + 1) * c.head_dim].copy_from_slice(
                                &q_gate[b][start + c.head_dim..start + 2 * c.head_dim],
                            );
                            rmsnorm_inplace(query, &a.q_norm, c.rms_eps);
                            rope_apply(query, &cos, &sin, c.rope_dim, b);
                        }
                        for head in 0..c.n_kv_heads {
                            let key = &mut keys[b][head * c.head_dim..(head + 1) * c.head_dim];
                            rmsnorm_inplace(key, &a.k_norm, c.rms_eps);
                            rope_apply(key, &cos, &sin, c.rope_dim, b);
                        }
                    }
                    let mut out = vec![Vec::new(); hidden.len()];
                    for (group, span) in groups.iter().zip(&spans) {
                        let cache = &mut caches[group.slot];
                        for (j, b) in span.clone().enumerate() {
                            for head in 0..c.n_kv_heads {
                                let row = cache.base(a.cache_layer, head, group.start_pos + j)
                                    / c.head_dim;
                                let range = head * c.head_dim..(head + 1) * c.head_dim;
                                let storage = cache
                                    .storage
                                    .as_mut()
                                    .context("missing full-attention cache")?;
                                storage.k.write(row, &keys[b][range.clone()])?;
                                storage.v.write(row, &values[b][range])?;
                            }
                        }
                        let attention = Model::attention_batch(
                            c,
                            &queries[span.clone()],
                            cache,
                            a.cache_layer,
                            group.start_pos,
                        );
                        for (b, mut value) in span.clone().zip(attention) {
                            for (v, g) in value.iter_mut().zip(&gates[b]) {
                                *v *= sigmoid(*g);
                            }
                            out[b] = value;
                        }
                    }
                    model.matmul(&a.out, &out.iter().map(Vec::as_slice).collect::<Vec<_>>())
                }
            };
            for (h, m) in hidden.iter_mut().zip(mixed) {
                for (h, m) in h.iter_mut().zip(m) {
                    *h += m;
                }
            }
            let norm: Vec<_> = hidden
                .iter()
                .map(|h| rmsnorm(h, &layer.ffn_norm, c.rms_eps))
                .collect();
            let ff = match &layer.ffn {
                FeedForward::Dense(ffn) => Self::dense_forward(model, ffn, &norm),
                FeedForward::Moe(moe) => self.moe_forward(model, moe, &norm)?,
            };
            for (h, m) in hidden.iter_mut().zip(ff) {
                for (h, m) in h.iter_mut().zip(m) {
                    *h += m;
                }
            }
        }
        for group in groups {
            caches[group.slot].hybrid.as_mut().unwrap().position =
                group.start_pos + group.tokens.len();
        }
        Ok(hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires LMRS_QWEN35_MODEL and LMRS_QWEN35_LOGITS from the independent reference script"]
    fn qwen35_dense_matches_reference_probabilities_and_checkpoint() {
        crate::bench::init_threads(6);
        let path = std::env::var("LMRS_QWEN35_MODEL").unwrap();
        let reference = std::env::var("LMRS_QWEN35_LOGITS").unwrap();
        let vectors: serde_json::Value =
            serde_json::from_slice(&std::fs::read(reference).unwrap()).unwrap();
        let model = Model::open(std::path::Path::new(&path), 2048).unwrap();
        assert_eq!(model.gguf.arch(), "qwen35");
        for (case_index, case) in vectors["cases"].as_array().unwrap().iter().enumerate() {
            let tokens = model.tok.encode(case["prompt"].as_str().unwrap());
            assert_eq!(
                tokens.len(),
                case["response"]["tokens_evaluated"].as_u64().unwrap() as usize
            );
            assert!(tokens.len() > 1 && tokens.len() + 16 <= model.max_ctx);
            let steps = case["response"]["completion_probabilities"]
                .as_array()
                .unwrap();
            assert!(!steps.is_empty());
            let mut caches = vec![model.new_cache(2048).unwrap()];
            let forward = |caches: &mut [KvCache], input: &[u32], position, want| {
                model
                    .forward(
                        caches,
                        &[ForwardGroup {
                            slot: 0,
                            tokens: input,
                            start_pos: position,
                        }],
                        &[want],
                    )
                    .unwrap()
                    .pop()
                    .unwrap()
            };
            let prefix = tokens.len() - 1;
            for start in (0..prefix).step_by(crate::engine::PREFILL_CHUNK) {
                let end = (start + crate::engine::PREFILL_CHUNK).min(prefix);
                forward(&mut caches, &tokens[start..end], start, false);
            }
            model.checkpoint_cache(&mut caches, 0, prefix).unwrap();
            let initial = forward(&mut caches, &tokens[prefix..], prefix, true).unwrap();
            let mut logits = initial.clone();
            for (step_index, step) in steps.iter().enumerate() {
                let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f64 = logits.iter().map(|&v| ((v - maximum) as f64).exp()).sum();
                let top = step["top_logprobs"].as_array().unwrap();
                assert!(top.len() >= 10);
                let mut max_error = 0.0f64;
                let mut total_error = 0.0f64;
                for token in top {
                    let id = token["id"].as_u64().unwrap() as usize;
                    let expected = token["logprob"].as_f64().unwrap().exp();
                    let actual = ((logits[id] - maximum) as f64).exp() / sum;
                    let error = (actual - expected).abs();
                    max_error = max_error.max(error);
                    total_error += error;
                }
                eprintln!(
                    "reference case={case_index} step={step_index}: max_probability_error={max_error:.6}, top20_l1={total_error:.6}"
                );
                // The oracle expands the same weights to F32 to avoid additional
                // activation quantization; allow floating-point reduction differences.
                assert!(
                    max_error < 0.002 && total_error < 0.005,
                    "probability mismatch in case {case_index}, step {step_index}"
                );
                if step_index + 1 < steps.len() {
                    let token = step["id"].as_u64().unwrap() as u32;
                    logits =
                        forward(&mut caches, &[token], tokens.len() + step_index, true).unwrap();
                }
            }
            model.restore_cache(&mut caches, 0, prefix).unwrap();
            let replay = forward(&mut caches, &tokens[prefix..], prefix, true).unwrap();
            let error = replay
                .iter()
                .zip(&initial)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                error < 1e-5,
                "trained-model checkpoint changed logits by {error}"
            );
        }
    }

    #[test]
    fn hybrid_prefill_decode_and_recurrent_checkpoint_match_cold_forward() {
        crate::bench::init_threads(4);
        for (quantized, dense) in [(false, false), (true, false), (false, true), (true, true)] {
            let path = if dense {
                crate::test_fixture::hybrid_dense_model(quantized)
            } else {
                crate::test_fixture::hybrid_model(quantized)
            };
            let model = Model::open(&path, 64).unwrap();
            let mut kv = vec![model.new_cache(64).unwrap(), model.new_cache(64).unwrap()];
            let tokens: Vec<_> = (40..59).collect();
            let forward = |caches: &mut [KvCache], slot, start, end| {
                model
                    .forward(
                        caches,
                        &[ForwardGroup {
                            slot,
                            tokens: &tokens[start..end],
                            start_pos: start,
                        }],
                        &[true],
                    )
                    .unwrap()
                    .pop()
                    .unwrap()
                    .unwrap()
            };
            let expected = forward(&mut kv, 0, 0, 19);
            forward(&mut kv, 1, 0, 7);
            forward(&mut kv, 1, 7, 18);
            model.checkpoint_cache(&mut kv, 1, 18).unwrap();
            let split = forward(&mut kv, 1, 18, 19);
            let compare = |a: &[f32], b: &[f32]| {
                let error = a
                    .iter()
                    .zip(b)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(error < 5e-5, "hybrid logits differ by {error}");
            };
            compare(&expected, &split);
            model
                .forward(
                    &mut kv,
                    &[ForwardGroup {
                        slot: 1,
                        tokens: &[21, 22],
                        start_pos: 19,
                    }],
                    &[true],
                )
                .unwrap();
            assert_eq!(model.reusable_prefix(&kv[1], 19), 18);
            model.restore_cache(&mut kv, 1, 18).unwrap();
            compare(&expected, &forward(&mut kv, 1, 18, 19));
            assert_eq!(model.reusable_prefix(&kv[1], 5), 0);
            model.restore_cache(&mut kv, 1, 0).unwrap();
            assert_eq!(model.reusable_prefix(&kv[1], 19), 0);
            let shortened = forward(&mut kv, 1, 0, 5);
            compare(&shortened, &forward(&mut kv, 0, 0, 5));
            assert!(
                model
                    .forward(
                        &mut kv,
                        &[ForwardGroup {
                            slot: 0,
                            tokens: &[1],
                            start_pos: 9
                        }],
                        &[true]
                    )
                    .is_err()
            );
        }
    }

    #[test]
    fn dense_hybrid_metadata_and_memory_use_only_full_attention_layers() {
        let mut model = Model::open(&crate::test_fixture::hybrid_dense_model(true), 64).unwrap();
        let hybrid = model.hybrid.as_ref().unwrap();
        assert_eq!(hybrid.cfg.recurrent, [true, true, true, false]);
        assert_eq!(hybrid.cfg.experts, 0);
        assert!(model.output.is_none());
        assert!(model.cfg.tie_word_embeddings);
        assert!(
            hybrid
                .layers
                .iter()
                .all(|l| matches!(l.ffn, FeedForward::Dense(_)))
        );
        let plan = model
            .estimate_memory(crate::backend::Backend::Cpu, 0, 2)
            .unwrap();
        assert_eq!(
            plan.recurrent_bytes,
            hybrid.cfg.total_state_bytes(2, 2).unwrap()
        );
        let cache = model.new_cache(64).unwrap();
        assert_eq!(
            cache.storage.as_ref().unwrap().k.rows,
            64 * model.cfg.n_kv_heads
        );
        model.gguf.metadata.insert(
            "qwen35.full_attention_interval".into(),
            crate::gguf::MetaValue::U32(0),
        );
        assert!(HybridConfig::from_gguf(&model.gguf, &model.cfg).is_err());
        model.gguf.metadata.insert(
            "qwen35.attention.recurrent_layers".into(),
            crate::gguf::MetaValue::Array(vec![crate::gguf::MetaValue::Bool(false)]),
        );
        assert!(HybridConfig::from_gguf(&model.gguf, &model.cfg).is_err());
    }

    #[test]
    fn turn_checkpoint_rewind_matches_fresh_logits_and_invalidates_later_state() {
        crate::bench::init_threads(4);
        let model = Model::open(&crate::test_fixture::hybrid_dense_model(true), 64).unwrap();
        let mut caches = vec![model.new_cache(64).unwrap(), model.new_cache(64).unwrap()];
        let forward = |caches: &mut [KvCache], slot, tokens: &[u32], start_pos| {
            model
                .forward(
                    caches,
                    &[ForwardGroup {
                        slot,
                        tokens,
                        start_pos,
                    }],
                    &[true],
                )
                .unwrap()
                .pop()
                .unwrap()
                .unwrap()
        };
        let mut tokens: Vec<u32> = (40..59).collect();
        forward(&mut caches, 0, &tokens[..8], 0);
        model.checkpoint_turn(&mut caches, 0, 8).unwrap();
        forward(&mut caches, 0, &tokens[8..18], 8);
        model.checkpoint_cache(&mut caches, 0, 18).unwrap();
        forward(&mut caches, 0, &tokens[18..], 18);
        assert_eq!(model.reusable_prefix(&caches[0], 12), 8);
        model.restore_cache(&mut caches, 0, 8).unwrap();
        assert_eq!(model.reusable_prefix(&caches[0], 19), 8);
        tokens[12] = 100;
        let warm = forward(&mut caches, 0, &tokens[8..], 8);
        let cold = forward(&mut caches, 1, &tokens, 0);
        let error = warm
            .iter()
            .zip(cold)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(error < 5e-5, "turn checkpoint logits differ by {error}");
        assert_eq!(model.reusable_prefix(&caches[0], 7), 0);
        model.restore_cache(&mut caches, 0, 0).unwrap();
        assert_eq!(model.reusable_prefix(&caches[0], 19), 0);
        assert!(
            caches[0]
                .hybrid
                .as_ref()
                .unwrap()
                .turn_checkpoint_position()
                .is_none()
        );
    }

    #[test]
    fn topk_routing_renormalizes_and_rejects_nonfinite_scores() {
        let selected = route(&[0.0, 4f32.ln(), 2f32.ln(), -10.0], 2).unwrap();
        assert_eq!(selected.iter().map(|x| x.0).collect::<Vec<_>>(), [1, 2]);
        assert!((selected[0].1 - 2.0 / 3.0).abs() < 1e-6);
        assert!((selected[1].1 - 1.0 / 3.0).abs() < 1e-6);
        assert!(route(&[f32::NAN, 0.0], 1).is_err());
    }

    #[test]
    fn deltanet_matches_dense_f64_recurrence_and_causal_convolution() {
        let model = Model::open(&crate::test_fixture::hybrid_model(false), 64).unwrap();
        let hybrid = model.hybrid.as_ref().unwrap();
        let c = &hybrid.cfg;
        let Mixer::Delta(w) = &hybrid.layers[0].mixer else {
            unreachable!()
        };
        let mut state = DeltaState::new(c).unwrap();
        let mut oracle = vec![0.0f64; state.matrix.len()];
        let inputs: Vec<Vec<f32>> = (0..9)
            .map(|t| {
                (0..c.conv_width())
                    .map(|d| ((t * 71 + d * 13) as f32 * 0.031).sin() * 0.6)
                    .collect()
            })
            .collect();
        for t in 0..inputs.len() {
            let z: Vec<_> = (0..c.value_width())
                .map(|d| ((t * 11 + d) as f32 * 0.017).cos() * 0.3)
                .collect();
            let alpha: Vec<_> = (0..c.value_heads)
                .map(|h| (h as f32 - t as f32) * 0.1)
                .collect();
            let beta: Vec<_> = alpha.iter().map(|v| -v * 0.7).collect();
            let actual = delta_step(
                c,
                w,
                &mut state,
                &inputs[t],
                &z,
                &alpha,
                &beta,
                model.cfg.rms_eps,
            );
            let conv: Vec<f64> = (0..c.conv_width())
                .map(|channel| {
                    let x = (0..c.kernel)
                        .map(|tap| {
                            (t + tap + 1)
                                .checked_sub(c.kernel)
                                .map(|p| {
                                    inputs[p][channel] as f64
                                        * w.conv[channel * c.kernel + tap] as f64
                                })
                                .unwrap_or(0.0)
                        })
                        .sum::<f64>();
                    x / (1.0 + (-x).exp())
                })
                .collect();
            let mut expected = Vec::new();
            for head in 0..c.value_heads {
                let kh = head % c.key_heads;
                let q = &conv[kh * c.key_dim..(kh + 1) * c.key_dim];
                let k = &conv[c.qk_width() + kh * c.key_dim..c.qk_width() + (kh + 1) * c.key_dim];
                let qn = (q.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt()
                    * (c.key_dim as f64).sqrt();
                let kn = (k.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
                let a = alpha[head] as f64 + w.dt_bias[head] as f64;
                let decay = (w.a[head] as f64 * (1.0 + a.exp()).ln()).exp();
                let b = 1.0 / (1.0 + (-(beta[head] as f64)).exp());
                let offset = head * c.key_dim * c.value_dim;
                let old = oracle[offset..offset + c.key_dim * c.value_dim].to_vec();
                let mut output = vec![0.0; c.value_dim];
                for col in 0..c.value_dim {
                    let memory = (0..c.key_dim)
                        .map(|key| old[key * c.value_dim + col] * k[key] / kn)
                        .sum::<f64>();
                    let delta =
                        (conv[2 * c.qk_width() + head * c.value_dim + col] - decay * memory) * b;
                    for key in 0..c.key_dim {
                        let new = decay * old[key * c.value_dim + col] + k[key] / kn * delta;
                        oracle[offset + key * c.value_dim + col] = new;
                        output[col] += q[key] / qn * new;
                    }
                }
                let scale = 1.0
                    / (output.iter().map(|v| v * v).sum::<f64>() / c.value_dim as f64
                        + model.cfg.rms_eps as f64)
                        .sqrt();
                for col in 0..c.value_dim {
                    let gate = z[head * c.value_dim + col] as f64;
                    expected.push(
                        output[col] * scale * w.norm[col] as f64 * gate / (1.0 + (-gate).exp()),
                    );
                }
            }
            for (&actual, &expected) in actual.iter().zip(&expected) {
                assert!((actual as f64 - expected).abs() < 4e-5);
            }
            for (&actual, &expected) in state.matrix.iter().zip(&oracle) {
                assert!((actual as f64 - expected).abs() < 4e-5);
            }
        }
    }
}
