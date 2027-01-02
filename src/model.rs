use crate::cache::HostKv;
use crate::gguf::{Gguf, TensorInfo};
use crate::kernels;
use crate::memory::MemoryPlan;
use crate::options::{ContextOptions, KvType};
use crate::quant;
use crate::rope::{Rope, RopeMetadata};
use crate::tokenizer::Tokenizer;
use anyhow::{Context, Result, anyhow, ensure};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

pub static PROFILE: AtomicBool = AtomicBool::new(false);
/// Nanoseconds spent in matmul by category: F32, Q4_K, Q6_K, other quant.
pub static PROF_NS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
pub static PROF_CALLS: [AtomicU64; 4] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
static PROF_ATTN_NS: AtomicU64 = AtomicU64::new(0);
pub fn prof_bucket(ty: u32) -> usize {
    match ty {
        quant::GGML_TYPE_F32 => 0,
        quant::GGML_TYPE_Q4_K => 1,
        quant::GGML_TYPE_Q6_K => 2,
        _ => 3,
    }
}
pub fn prof_reset() {
    PROF_ATTN_NS.store(0, Ordering::Relaxed);
    for i in 0..4 {
        PROF_NS[i].store(0, Ordering::Relaxed);
        PROF_CALLS[i].store(0, Ordering::Relaxed);
    }
}
pub fn prof_report() {
    eprintln!(
        "  attention: {:.1} ms",
        PROF_ATTN_NS.load(Ordering::Relaxed) as f64 / 1e6
    );
    let names = ["f32", "q4_K", "q6_K", "other"];
    for i in 0..4 {
        let ns = PROF_NS[i].load(Ordering::Relaxed);
        if ns > 0 {
            eprintln!(
                "  matmul {:<5}: {:>8.1} ms ({} calls)",
                names[i],
                ns as f64 / 1e6,
                PROF_CALLS[i].load(Ordering::Relaxed)
            );
        }
    }
}

/// Transformer hyper-parameters derived from GGUF metadata.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub n_ff: usize,
    pub vocab_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub context_len: usize,
    pub tie_word_embeddings: bool,
}

pub struct Layer {
    pub attn_norm: Vec<f32>,
    pub attn_q: TensorInfo,
    pub attn_k: TensorInfo,
    pub attn_v: TensorInfo,
    pub attn_output: TensorInfo,
    pub attn_q_norm: Vec<f32>,
    pub attn_k_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: TensorInfo,
    pub ffn_up: TensorInfo,
    pub ffn_down: TensorInfo,
}

pub struct Model {
    pub hybrid: Option<crate::hybrid::HybridWeights>,
    pub gguf: Gguf,
    pub cfg: ModelConfig,
    pub tok: Arc<Tokenizer>,
    pub token_embd: TensorInfo,
    pub output_norm: Vec<f32>,
    pub output: Option<TensorInfo>,
    pub layers: Vec<Layer>,
    pub max_ctx: usize,
    pub(crate) rope: Rope,
    rope_metadata: RopeMetadata,
    pub context_options: ContextOptions,
    pub memory_plan: Option<MemoryPlan>,
    #[cfg(feature = "cuda")]
    cuda: Option<std::sync::Mutex<crate::cuda::CudaModel>>,
}

/// Per-slot K/V in [layer, KV head, position, head dimension] order.
/// Consecutive positions of one head are contiguous for attention packing and
/// decode scans, rather than separated by all other heads at every position.
pub struct KvCache {
    pub hybrid: Option<crate::hybrid::HybridCache>,
    pub checkpoint_pos: Option<usize>,
    pub turn_checkpoint_pos: Option<usize>,
    pub recurrent_position: usize,
    pub max_ctx: usize,
    pub kv_dim: usize,
    pub head_dim: usize,
    pub storage: Option<HostKv>,
    pub attention_block_size: usize,
}

impl KvCache {
    #[cfg(test)]
    pub fn new(cfg: &ModelConfig, max_ctx: usize) -> Self {
        Self::try_new(cfg, max_ctx, KvType::F32, 4096).unwrap()
    }
    pub fn try_new(cfg: &ModelConfig, max_ctx: usize, kind: KvType, block: usize) -> Result<Self> {
        let rows = crate::memory::product(&[cfg.n_layers, max_ctx, cfg.n_kv_heads])?;
        Ok(Self {
            hybrid: None,
            checkpoint_pos: None,
            turn_checkpoint_pos: None,
            recurrent_position: 0,
            max_ctx,
            kv_dim: cfg.kv_dim,
            head_dim: cfg.head_dim,
            storage: Some(HostKv::new(rows, cfg.head_dim, kind)?),
            attention_block_size: block.min(4096),
        })
    }
    #[inline]
    pub(crate) fn base(&self, layer: usize, head: usize, pos: usize) -> usize {
        layer * self.max_ctx * self.kv_dim + (head * self.max_ctx + pos) * self.head_dim
    }
}

/// One sequence chunk fed into the model: tokens at consecutive positions starting at start_pos.
pub struct ForwardGroup<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub start_pos: usize,
}

struct Item {
    slot: usize,
    pos: usize,
    token: u32,
}

pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    let scale = 1.0 / (sum / n as f32 + eps).sqrt();
    x.iter()
        .zip(w.iter())
        .map(|(&a, &b)| a * scale * b)
        .collect()
}

pub(crate) fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v * v;
    }
    let scale = 1.0 / (sum / n as f32 + eps).sqrt();
    for (a, &b) in x.iter_mut().zip(w.iter()) {
        *a = *a * scale * b;
    }
}

pub(crate) fn rope_apply(v: &mut [f32], cos: &[f32], sin: &[f32], rope_dim: usize, pos: usize) {
    rope_apply_layout(v, cos, sin, rope_dim, pos, false);
}

pub(crate) fn rope_apply_layout(
    v: &mut [f32],
    cos: &[f32],
    sin: &[f32],
    rope_dim: usize,
    pos: usize,
    interleaved: bool,
) {
    let half = rope_dim / 2;
    let base = pos * half;
    for i in 0..half {
        let c = cos[base + i];
        let s = sin[base + i];
        let (a, b) = if interleaved {
            (2 * i, 2 * i + 1)
        } else {
            (i, i + half)
        };
        let x0 = v[a];
        let x1 = v[b];
        v[a] = x0 * c - x1 * s;
        v[b] = x0 * s + x1 * c;
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl Model {
    pub fn set_backend(
        &mut self,
        backend: crate::backend::Backend,
        device: usize,
        slots: usize,
    ) -> Result<()> {
        use crate::backend::Backend;
        if backend == Backend::Cpu {
            #[cfg(feature = "cuda")]
            {
                self.cuda = None;
            }
            return self.plan_cpu(slots);
        }
        if backend == Backend::Auto
            && !crate::backend::devices()
                .unwrap_or_default()
                .iter()
                .any(|g| g.supported())
        {
            return self.plan_cpu(slots);
        }
        #[cfg(feature = "cuda")]
        {
            let cuda = crate::cuda::CudaModel::new(self, device, slots)?;
            self.memory_plan = Some(cuda.plan.clone());
            self.cuda = Some(std::sync::Mutex::new(cuda));
            Ok(())
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (device, slots);
            anyhow::bail!(
                "CUDA support was not built; build with --features cuda or select --backend cpu"
            )
        }
    }

    pub fn backend_name(&self) -> &'static str {
        #[cfg(feature = "cuda")]
        if self.cuda.is_some() {
            return if self.cpu_layers() > 0 {
                "hybrid"
            } else {
                "cuda"
            };
        }
        "cpu"
    }

    fn cpu_layers(&self) -> usize {
        self.memory_plan
            .as_ref()
            .map_or(self.cfg.n_layers, |plan| plan.cpu_layers)
    }

    pub fn new_cache(&self, max_ctx: usize) -> Result<KvCache> {
        ensure!(
            max_ctx > 0 && max_ctx <= self.max_ctx,
            "cache exceeds configured context"
        );
        let cpu_layers = self.cpu_layers();
        if cpu_layers > 0 {
            let mut config = self.cfg.clone();
            config.n_layers = cpu_layers;
            if let Some(hybrid) = &self.hybrid {
                config.n_layers = hybrid.cfg.recurrent[..cpu_layers]
                    .iter()
                    .filter(|&&r| !r)
                    .count();
            }
            let mut cache = KvCache::try_new(
                &config,
                max_ctx,
                self.memory_plan
                    .as_ref()
                    .map_or(self.context_options.kv_cache_type.resolved(false), |plan| {
                        plan.kv_type
                    }),
                self.context_options.attention_block_size,
            )?;
            if let Some(hybrid) = &self.hybrid {
                let mut config = hybrid.cfg.clone();
                config.recurrent.truncate(cpu_layers);
                cache.hybrid = Some(crate::hybrid::HybridCache::new(&config)?);
            }
            return Ok(cache);
        }
        // GPU owns resident K/V; the scheduler only needs slot metadata here.
        Ok(KvCache {
            hybrid: None,
            checkpoint_pos: None,
            turn_checkpoint_pos: None,
            recurrent_position: 0,
            max_ctx,
            kv_dim: self.cfg.kv_dim,
            head_dim: self.cfg.head_dim,
            storage: None,
            attention_block_size: self.context_options.attention_block_size,
        })
    }

    pub fn reusable_prefix(&self, cache: &KvCache, matched: usize) -> usize {
        if self.hybrid.is_none() {
            matched
        } else {
            [cache.checkpoint_pos, cache.turn_checkpoint_pos]
                .into_iter()
                .flatten()
                .filter(|&pos| pos <= matched)
                .max()
                .unwrap_or(0)
        }
    }

    pub fn checkpoint_cache(
        &self,
        caches: &mut [KvCache],
        slot: usize,
        position: usize,
    ) -> Result<()> {
        if self.hybrid.is_none() {
            return Ok(());
        }
        let cache = &mut caches[slot];
        ensure!(
            cache.recurrent_position == position,
            "checkpoint position mismatch"
        );
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            cuda.lock()
                .map_err(|_| anyhow!("CUDA backend lock poisoned"))?
                .checkpoint_recurrent(slot)?;
        }
        if self.cpu_layers() > 0 {
            cache
                .hybrid
                .as_mut()
                .context("missing hybrid CPU cache")?
                .checkpoint();
        }
        cache.checkpoint_pos = Some(position);
        Ok(())
    }

    pub fn checkpoint_turn(
        &self,
        caches: &mut [KvCache],
        slot: usize,
        position: usize,
    ) -> Result<()> {
        if self.hybrid.is_none() {
            return Ok(());
        }
        let cache = &mut caches[slot];
        ensure!(
            cache.recurrent_position == position,
            "turn checkpoint position mismatch"
        );
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            cuda.lock()
                .map_err(|_| anyhow!("CUDA backend lock poisoned"))?
                .checkpoint_turn_recurrent(slot)?;
        }
        if self.cpu_layers() > 0 {
            let hybrid = cache.hybrid.as_mut().context("missing hybrid CPU cache")?;
            ensure!(
                cache.recurrent_position == position && hybrid.position == position,
                "turn checkpoint position mismatch"
            );
            hybrid.checkpoint_turn();
        }
        cache.turn_checkpoint_pos = Some(position);
        Ok(())
    }

    pub fn restore_cache(
        &self,
        caches: &mut [KvCache],
        slot: usize,
        position: usize,
    ) -> Result<()> {
        if self.hybrid.is_none() {
            return Ok(());
        }
        let cache = &mut caches[slot];
        ensure!(
            position == 0
                || cache.checkpoint_pos == Some(position)
                || cache.turn_checkpoint_pos == Some(position),
            "requested prefix has no recurrent checkpoint"
        );
        #[cfg(feature = "cuda")]
        let turn = position > 0 && cache.turn_checkpoint_pos == Some(position);
        cache.checkpoint_pos = cache
            .checkpoint_pos
            .filter(|&p| position > 0 && p <= position);
        cache.turn_checkpoint_pos = cache
            .turn_checkpoint_pos
            .filter(|&p| position > 0 && p <= position);
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            let mut cuda = cuda
                .lock()
                .map_err(|_| anyhow!("CUDA backend lock poisoned"))?;
            if turn {
                cuda.restore_turn_recurrent(slot)?;
            } else {
                cuda.restore_recurrent(slot, position == 0)?;
            }
        }
        if self.cpu_layers() > 0 {
            cache
                .hybrid
                .as_mut()
                .context("missing hybrid CPU cache")?
                .restore(position)?;
        }
        cache.checkpoint_pos = cache
            .checkpoint_pos
            .filter(|&p| position > 0 && p <= position);
        cache.recurrent_position = position;
        Ok(())
    }

    fn plan_cpu(&mut self, slots: usize) -> Result<()> {
        let plan = self.cpu_memory_plan(slots)?;
        plan.report();
        self.memory_plan = Some(plan);
        Ok(())
    }

    fn cpu_memory_plan(&self, slots: usize) -> Result<MemoryPlan> {
        let mut config = self.planning_config()?;
        let recurrent = if let Some(hybrid) = &self.hybrid {
            config.n_layers = hybrid.cfg.full_layers();
            hybrid.cfg.total_state_bytes(slots, 2)?
        } else {
            0
        };
        let mut plan = MemoryPlan::build(
            &config,
            self.max_ctx,
            slots,
            &self.context_options,
            false,
            0,
            self.gguf.mmap.len(),
            recurrent,
            0,
            MemoryPlan::available_ram(),
            0,
        )?;
        plan.recurrent_bytes = recurrent;
        plan.cpu_layers = self.cfg.n_layers;
        Ok(plan)
    }

    pub(crate) fn planning_config(&self) -> Result<ModelConfig> {
        let mut config = self.cfg.clone();
        if let Some(hybrid) = &self.hybrid {
            config.n_ff = config
                .n_ff
                .max(hybrid.cfg.shared_ffn)
                .max(hybrid.cfg.conv_width())
                .max(crate::memory::product(&[
                    hybrid.cfg.top_k,
                    hybrid.cfg.expert_ffn,
                ])?);
        }
        Ok(config)
    }

    pub fn estimate_memory(
        &self,
        backend: crate::backend::Backend,
        device: usize,
        slots: usize,
    ) -> Result<MemoryPlan> {
        if backend == crate::backend::Backend::Cuda {
            #[cfg(feature = "cuda")]
            {
                return crate::cuda::estimate(self, device, slots);
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = device;
                anyhow::bail!("CUDA support is not built");
            }
        }
        self.cpu_memory_plan(slots)
    }

    pub fn set_context(&mut self, context: usize, options: ContextOptions) -> Result<()> {
        ensure!(
            self.backend_name() == "cpu" && self.memory_plan.is_none(),
            "context cannot change after backend initialization"
        );
        self.rope = Rope::new(
            self.cfg.rope_dim,
            self.cfg.rope_theta,
            context,
            &self.rope_metadata,
            &options,
        )?;
        self.max_ctx = context;
        self.context_options = options;
        Ok(())
    }

    pub fn device_name(&self) -> Option<String> {
        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            return cuda.lock().ok().map(|gpu| gpu.name.clone());
        }
        None
    }

    /// Open a GGUF model, validate that it is supported, and prepare rope tables.
    pub fn open(path: &Path, max_ctx: usize) -> Result<Self> {
        Self::open_with_options(path, max_ctx, ContextOptions::default())
    }

    pub fn open_with_options(path: &Path, max_ctx: usize, options: ContextOptions) -> Result<Self> {
        let gguf =
            Gguf::open(path).with_context(|| format!("failed to open model {}", path.display()))?;
        let arch = gguf.arch().to_string();
        ensure!(
            matches!(
                arch.as_str(),
                "qwen3" | "qwen35" | "qwen35moe" | "llama" | "mistral3"
            ),
            "unsupported model architecture {arch:?}; supported GGUF architectures are qwen3, qwen35, qwen35moe, llama (Mistral 7B/MiniCPM5) and mistral3 (Ministral 3)"
        );
        let llama_layout = matches!(arch.as_str(), "llama" | "mistral3");
        if llama_layout {
            ensure!(
                gguf.arch_u32("attention.sliding_window").unwrap_or(0) == 0,
                "sliding-window attention is not supported by the dense Llama/Mistral path"
            );
            ensure!(
                gguf.arch_u32("expert_count").unwrap_or(0) == 0,
                "MoE is not supported by the dense Llama/Mistral path"
            );
            ensure!(
                !gguf.tensors.iter().any(|t| t.name.ends_with(".bias")
                    || t.name.contains("rope_freqs")
                    || t.name.contains("ffn_norm_ada")),
                "this dense model uses unsupported bias, adaptive normalization or RoPE factor tensors"
            );
        }
        let cfg = Self::parse_config(&gguf)?;
        let tok = Arc::new(Tokenizer::from_gguf(&gguf)?);
        ensure!(
            tok.vocab_size() == cfg.vocab_size,
            "tokenizer vocab ({}) does not match token_embd vocab ({})",
            tok.vocab_size(),
            cfg.vocab_size
        );

        let token_embd = Self::require_tensor(&gguf, "token_embd.weight")?;
        Self::expect_shape(&token_embd, 2, cfg.hidden_size, cfg.vocab_size)?;
        let output_norm =
            Self::read_vector_f32(&gguf, &Self::require_tensor(&gguf, "output_norm.weight")?)?;
        ensure!(
            output_norm.len() == cfg.hidden_size,
            "output_norm has wrong size {}",
            output_norm.len()
        );
        let output = match gguf.tensor("output.weight") {
            Some(t) => {
                Self::expect_shape(t, 2, cfg.hidden_size, cfg.vocab_size)?;
                Some(t.clone())
            }
            None => {
                // Tied embeddings are encoded by omitting output.weight.
                ensure!(
                    cfg.tie_word_embeddings || gguf.tensor("output.weight").is_none(),
                    "output.weight is missing"
                );
                None
            }
        };

        let hybrid = if matches!(arch.as_str(), "qwen35" | "qwen35moe") {
            Some(crate::hybrid::HybridWeights::load(&gguf, &cfg)?)
        } else {
            None
        };
        let dense_layers = if hybrid.is_some() { 0 } else { cfg.n_layers };
        let mut layers = Vec::with_capacity(dense_layers);
        for i in 0..dense_layers {
            let get = |suffix: &str| -> Result<TensorInfo> {
                let name = format!("blk.{i}.{suffix}");
                Self::require_tensor(&gguf, &name)
            };
            let attn_norm = Self::read_vector_f32(&gguf, &get("attn_norm.weight")?)?;
            let attn_q = get("attn_q.weight")?;
            let attn_k = get("attn_k.weight")?;
            let attn_v = get("attn_v.weight")?;
            let attn_output = get("attn_output.weight")?;
            let (attn_q_norm, attn_k_norm) = if llama_layout {
                ensure!(
                    gguf.tensor(&format!("blk.{i}.attn_q_norm.weight"))
                        .is_none()
                        && gguf
                            .tensor(&format!("blk.{i}.attn_k_norm.weight"))
                            .is_none(),
                    "unexpected Q/K normalization in dense Llama/Mistral layer {i}"
                );
                (Vec::new(), Vec::new())
            } else {
                (
                    Self::read_vector_f32(&gguf, &get("attn_q_norm.weight")?)?,
                    Self::read_vector_f32(&gguf, &get("attn_k_norm.weight")?)?,
                )
            };
            let ffn_norm = Self::read_vector_f32(&gguf, &get("ffn_norm.weight")?)?;
            let ffn_gate = get("ffn_gate.weight")?;
            let ffn_up = get("ffn_up.weight")?;
            let ffn_down = get("ffn_down.weight")?;

            ensure!(
                attn_norm.len() == cfg.hidden_size && ffn_norm.len() == cfg.hidden_size,
                "layer {i}: norm size mismatch"
            );
            ensure!(
                llama_layout
                    || (attn_q_norm.len() == cfg.head_dim && attn_k_norm.len() == cfg.head_dim),
                "layer {i}: qk norm size mismatch"
            );
            Self::expect_shape(&attn_q, 2, cfg.hidden_size, cfg.q_dim)
                .with_context(|| format!("layer {i} attn_q"))?;
            Self::expect_shape(&attn_k, 2, cfg.hidden_size, cfg.kv_dim)
                .with_context(|| format!("layer {i} attn_k"))?;
            Self::expect_shape(&attn_v, 2, cfg.hidden_size, cfg.kv_dim)
                .with_context(|| format!("layer {i} attn_v"))?;
            Self::expect_shape(&attn_output, 2, cfg.q_dim, cfg.hidden_size)
                .with_context(|| format!("layer {i} attn_output"))?;
            Self::expect_shape(&ffn_gate, 2, cfg.hidden_size, cfg.n_ff)
                .with_context(|| format!("layer {i} ffn_gate"))?;
            Self::expect_shape(&ffn_up, 2, cfg.hidden_size, cfg.n_ff)
                .with_context(|| format!("layer {i} ffn_up"))?;
            Self::expect_shape(&ffn_down, 2, cfg.n_ff, cfg.hidden_size)
                .with_context(|| format!("layer {i} ffn_down"))?;

            layers.push(Layer {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_norm,
                attn_k_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        ensure!(
            cfg.rope_dim > 0 && cfg.rope_dim % 2 == 0 && cfg.rope_dim <= cfg.head_dim,
            "invalid rope dimension {}",
            cfg.rope_dim
        );
        let rope_metadata = RopeMetadata::from_gguf(&gguf, cfg.context_len)?;
        ensure!(
            !llama_layout || cfg.rope_dim == cfg.head_dim,
            "dense Llama/Mistral models require full-head rotary dimensions"
        );
        let rope = Rope::new(
            cfg.rope_dim,
            cfg.rope_theta,
            max_ctx,
            &rope_metadata,
            &options,
        )?;

        Ok(Self {
            hybrid,
            gguf,
            cfg,
            tok,
            token_embd,
            output_norm,
            output,
            layers,
            max_ctx,
            rope,
            rope_metadata,
            context_options: options,
            memory_plan: None,
            #[cfg(feature = "cuda")]
            cuda: None,
        })
    }

    fn parse_config(g: &Gguf) -> Result<ModelConfig> {
        let hidden_size = g
            .arch_u32("embedding_length")
            .context("missing embedding_length in GGUF")? as usize;
        let n_layers = g
            .arch_u32("block_count")
            .context("missing block_count in GGUF")? as usize;
        let n_heads = g
            .arch_u32("attention.head_count")
            .context("missing attention.head_count in GGUF")? as usize;
        let n_kv_heads = g
            .arch_u32("attention.head_count_kv")
            .map(|v| v as usize)
            .unwrap_or(n_heads);
        let head_dim = g
            .arch_u32("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(hidden_size / n_heads.max(1));
        let value_dim = g
            .arch_u32("attention.value_length")
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        ensure!(
            value_dim == head_dim,
            "value_length {value_dim} differs from key_length {head_dim}; unsupported"
        );
        let n_ff = g
            .arch_u32("feed_forward_length")
            .or_else(|| g.arch_u32("expert_feed_forward_length"))
            .context("missing feed_forward_length in GGUF")? as usize;
        let rms_eps = g
            .arch_f64("attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6) as f32;
        let rope_theta = g.arch_f64("rope.freq_base").unwrap_or(10_000.0) as f32;
        let rope_dim = g
            .arch_u32("rope.dimension_count")
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let context_len = g.arch_u32("context_length").unwrap_or(40_960) as usize;
        let vocab_size = g
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .context("missing token_embd.weight")? as usize;
        ensure!(
            hidden_size > 0
                && n_heads > 0
                && n_kv_heads > 0
                && head_dim > 0
                && n_layers > 0
                && n_ff > 0
                && vocab_size > 0,
            "invalid model config"
        );
        ensure!(
            n_heads % n_kv_heads == 0,
            "head_count {n_heads} is not divisible by head_count_kv {n_kv_heads}"
        );
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let tie_word_embeddings = g
            .get_bool(&format!("{}.tie_word_embeddings", g.arch()))
            .unwrap_or(false)
            || g.tensor("output.weight").is_none();
        Ok(ModelConfig {
            hidden_size,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            q_dim,
            kv_dim,
            n_ff,
            vocab_size,
            rms_eps,
            rope_theta,
            rope_dim,
            context_len,
            tie_word_embeddings,
        })
    }

    pub(crate) fn require_tensor(g: &Gguf, name: &str) -> Result<TensorInfo> {
        let t = g
            .tensor(name)
            .with_context(|| format!("missing tensor {name}"))?;
        ensure!(
            t.ty == quant::GGML_TYPE_F32 || quant::is_supported(t.ty),
            "tensor {name} uses unsupported ggml type {} (type id {})",
            quant::type_name(t.ty),
            t.ty
        );
        ensure!(
            quant::is_supported(t.ty),
            "tensor {name} uses unsupported ggml type {} (type id {})",
            quant::type_name(t.ty),
            t.ty
        );
        Ok(t.clone())
    }

    fn expect_shape(t: &TensorInfo, ndims: usize, cols: usize, rows: usize) -> Result<()> {
        ensure!(
            t.dims.len() == ndims,
            "tensor {} has {} dims, expected {}",
            t.name,
            t.dims.len(),
            ndims
        );
        ensure!(
            t.ne(0) == cols && t.ne(1) == rows,
            "tensor {} has shape [{}, {}], expected [{}, {}]",
            t.name,
            t.ne(0),
            t.ne(1),
            cols,
            rows
        );
        Ok(())
    }

    fn read_vector_f32(g: &Gguf, t: &TensorInfo) -> Result<Vec<f32>> {
        ensure!(t.dims.len() == 1, "tensor {} is not 1D", t.name);
        Self::read_tensor_f32(g, t)
    }

    pub(crate) fn read_tensor_f32(g: &Gguf, t: &TensorInfo) -> Result<Vec<f32>> {
        let n = crate::memory::product(
            &t.dims
                .iter()
                .map(|&d| usize::try_from(d).context("tensor dimension overflow"))
                .collect::<Result<Vec<_>>>()?,
        )?;
        let data = g.data(t);
        if t.ty == quant::GGML_TYPE_F32 {
            ensure!(data.len() >= n * 4, "tensor {} is truncated", t.name);
            let mut out = vec![0f32; n];
            for (i, chunk) in data[..n * 4].chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            ensure!(
                out.iter().all(|v| v.is_finite()),
                "non-finite tensor {}",
                t.name
            );
            return Ok(out);
        }
        let (be, bb) = quant::block_info(t.ty)
            .ok_or_else(|| anyhow!("unsupported quant type in {}", t.name))?;
        ensure!(
            n % be == 0,
            "tensor {} length {} not divisible by block size {}",
            t.name,
            n,
            be
        );
        let mut out = vec![0f32; n];
        let dequant = kernels::dequant_fn();
        for blk in 0..n / be {
            let off = blk * bb;
            dequant(
                t.ty,
                &data[off..off + bb],
                &mut out[blk * be..(blk + 1) * be],
            );
        }
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "non-finite tensor {}",
            t.name
        );
        Ok(out)
    }

    /// Dequantize one embedding row into a fresh f32 vector.
    pub(crate) fn embedding(&self, token: u32) -> Vec<f32> {
        let t = &self.token_embd;
        let cols = self.cfg.hidden_size;
        let row_index = token as usize;
        debug_assert!(row_index < self.cfg.vocab_size);
        let (be, bb) = quant::block_info(t.ty).expect("validated tensor type");
        let row_bytes = cols / be * bb;
        let row = &self.gguf.data(t)[row_index * row_bytes..(row_index + 1) * row_bytes];
        let mut out = vec![0f32; cols];
        if t.ty == quant::GGML_TYPE_F32 {
            for (i, chunk) in row.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes(chunk.try_into().unwrap());
            }
            return out;
        }
        let dequant = kernels::dequant_fn();
        for blk in 0..cols / be {
            dequant(
                t.ty,
                &row[blk * bb..(blk + 1) * bb],
                &mut out[blk * be..(blk + 1) * be],
            );
        }
        out
    }

    /// Matrix multiplication: y[b][row] = dot(W[row], xs[b]).
    /// W is stored as [cols, rows] with cols contiguous (GGUF ne0 = cols).
    pub fn matmul(&self, t: &TensorInfo, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        let profile = PROFILE.load(Ordering::Relaxed);
        let t_prof = if profile { Some(Instant::now()) } else { None };
        let res = self.matmul_inner(t, xs);
        if let Some(t0) = t_prof {
            let b = prof_bucket(t.ty);
            PROF_NS[b].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
            PROF_CALLS[b].fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    fn matmul_inner(&self, t: &TensorInfo, xs: &[&[f32]]) -> Vec<Vec<f32>> {
        let batch = xs.len();
        assert!(batch > 0, "matmul batch must not be empty");
        let rows = t.ne(1);
        let cols = t.ne(0);
        debug_assert!(xs.iter().all(|x| x.len() == cols));
        let weight = self.gguf.data(t);
        let dot = kernels::dot_fn();
        // Each parallel chunk covers a fixed number of weight rows.
        const ROW_CHUNK: usize = 8;

        if t.ty == quant::GGML_TYPE_F32 {
            assert_eq!(weight.len(), rows * cols * 4);
            let w =
                unsafe { std::slice::from_raw_parts(weight.as_ptr() as *const f32, rows * cols) };
            let mut out = vec![0f32; rows * batch];
            out.par_chunks_mut(ROW_CHUNK * batch)
                .enumerate()
                .for_each(|(ci, chunk)| {
                    let r0 = ci * ROW_CHUNK;
                    for (ri, slot) in chunk.chunks_mut(batch).enumerate() {
                        let row = &w[(r0 + ri) * cols..(r0 + ri + 1) * cols];
                        for b in 0..batch {
                            slot[b] = dot(row, xs[b]);
                        }
                    }
                });
            return transpose_out(out, rows, batch);
        }

        let (be, bb) = quant::block_info(t.ty)
            .unwrap_or_else(|| panic!("unsupported quant type {}", quant::type_name(t.ty)));
        assert!(
            cols % be == 0,
            "tensor {} cols {} not divisible by block size {}",
            t.name,
            cols,
            be
        );
        let row_bytes = cols / be * bb;
        assert_eq!(
            weight.len(),
            rows * row_bytes,
            "tensor {} size mismatch",
            t.name
        );
        if let Some(res) = kernels::quant_matmul(t.ty, weight, rows, cols, xs) {
            return res;
        }
        let dequant = kernels::dequant_fn();
        let mut out = vec![0f32; rows * batch];
        let blocks_per_row = cols / be;
        out.par_chunks_mut(ROW_CHUNK * batch)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let r0 = ci * ROW_CHUNK;
                let mut buf = vec![0f32; be];
                let mut acc = vec![0f32; batch];
                for (ri, slot) in chunk.chunks_mut(batch).enumerate() {
                    let row = &weight[(r0 + ri) * row_bytes..(r0 + ri + 1) * row_bytes];
                    acc.fill(0.0);
                    for blk in 0..blocks_per_row {
                        dequant(t.ty, &row[blk * bb..(blk + 1) * bb], &mut buf);
                        let col = blk * be;
                        for b in 0..batch {
                            acc[b] += dot(&buf, &xs[b][col..col + be]);
                        }
                    }
                    slot.copy_from_slice(&acc);
                }
            });
        transpose_out(out, rows, batch)
    }

    pub fn matvec(&self, t: &TensorInfo, x: &[f32]) -> Vec<f32> {
        let mut v = self.matmul(t, &[x]);
        v.pop().unwrap()
    }

    /// Run forward pass for several groups. Logits are computed only for groups
    /// whose `want_logits[g]` is true (for the last token of that group).
    pub fn forward(
        &self,
        kv: &mut [KvCache],
        groups: &[ForwardGroup],
        want_logits: &[bool],
    ) -> Result<Vec<Option<Vec<f32>>>> {
        ensure!(
            groups.len() == want_logits.len(),
            "groups/logits length mismatch"
        );
        let cfg = &self.cfg;
        let mut items: Vec<Item> = Vec::new();
        let mut last_item = vec![usize::MAX; groups.len()];
        let mut group_ranges = vec![(0usize, 0usize); groups.len()];
        let mut used_slots = vec![false; kv.len()];
        for (gi, g) in groups.iter().enumerate() {
            let group_start = items.len();
            ensure!(!g.tokens.is_empty(), "empty token group");
            ensure!(g.slot < kv.len(), "slot {} out of range", g.slot);
            ensure!(
                !used_slots[g.slot],
                "slot {} used by two groups in one batch",
                g.slot
            );
            used_slots[g.slot] = true;
            ensure!(
                g.start_pos + g.tokens.len() <= kv[g.slot].max_ctx,
                "sequence exceeds context size {} (pos {} + {} tokens)",
                kv[g.slot].max_ctx,
                g.start_pos,
                g.tokens.len()
            );
            for (i, &token) in g.tokens.iter().enumerate() {
                ensure!(
                    (token as usize) < cfg.vocab_size,
                    "token id {token} out of vocabulary"
                );
                items.push(Item {
                    slot: g.slot,
                    pos: g.start_pos + i,
                    token,
                });
            }
            last_item[gi] = items.len() - 1;
            group_ranges[gi] = (group_start, items.len());
        }
        let batch = items.len();
        if batch == 0 {
            return Ok(vec![None; groups.len()]);
        }

        if self.hybrid.is_some() {
            for group in groups {
                if group.start_pos == 0 {
                    self.restore_cache(kv, group.slot, 0)?;
                }
                ensure!(
                    kv[group.slot].recurrent_position == group.start_pos,
                    "hybrid cache position mismatch"
                );
            }
        }

        #[cfg(feature = "cuda")]
        if let Some(cuda) = &self.cuda {
            let mut gpu = cuda
                .lock()
                .map_err(|_| anyhow!("CUDA backend lock poisoned"))?;
            let result = if self.cpu_layers() == 0 {
                gpu.forward(groups, want_logits)?
            } else {
                let hidden = if let Some(hybrid) = &self.hybrid {
                    hybrid.forward_layers(self, kv, groups, self.cpu_layers())?
                } else {
                    self.forward_dense_layers(kv, groups, &items, &group_ranges, self.cpu_layers())?
                };
                gpu.forward_with_input(groups, want_logits, Some(&hidden))?
            };
            if self.hybrid.is_some() {
                for group in groups {
                    kv[group.slot].recurrent_position = group.start_pos + group.tokens.len();
                }
            }
            return Ok(result);
        }

        if let Some(hybrid) = &self.hybrid {
            let result = hybrid.forward(self, kv, groups, want_logits)?;
            for group in groups {
                kv[group.slot].recurrent_position = group.start_pos + group.tokens.len();
            }
            return Ok(result);
        }
        let h = self.forward_dense_layers(kv, groups, &items, &group_ranges, cfg.n_layers)?;
        let mut selected_indices = Vec::new();
        let mut selected_normed = Vec::new();
        for (gi, want) in want_logits.iter().enumerate() {
            if *want {
                let idx = last_item[gi];
                selected_indices.push(gi);
                selected_normed.push(rmsnorm(&h[idx], &self.output_norm, cfg.rms_eps));
            }
        }
        let mut results = vec![None; groups.len()];
        if !selected_indices.is_empty() {
            let xs: Vec<&[f32]> = selected_normed.iter().map(|v| v.as_slice()).collect();
            let out_tensor = self.output.as_ref().unwrap_or(&self.token_embd);
            let logits = self.matmul(out_tensor, &xs);
            for (gi, logits) in selected_indices.into_iter().zip(logits.into_iter()) {
                results[gi] = Some(logits);
            }
        }
        Ok(results)
    }

    fn forward_dense_layers(
        &self,
        kv: &mut [KvCache],
        groups: &[ForwardGroup],
        items: &[Item],
        group_ranges: &[(usize, usize)],
        layer_count: usize,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            layer_count <= self.layers.len(),
            "CPU layer range out of bounds"
        );
        let cfg = &self.cfg;
        let batch = items.len();
        let mut h: Vec<Vec<f32>> = items.iter().map(|it| self.embedding(it.token)).collect();
        let positions: Vec<_> = items.iter().map(|it| it.pos).collect();
        let (rope_cos, rope_sin) = self.rope.batch(&positions);

        for (li, layer) in self.layers.iter().take(layer_count).enumerate() {
            // --- Attention block ---
            let normed: Vec<Vec<f32>> = h
                .iter()
                .map(|x| rmsnorm(x, &layer.attn_norm, cfg.rms_eps))
                .collect();
            let xs: Vec<&[f32]> = normed.iter().map(|v| v.as_slice()).collect();
            let q_all = self.matmul(&layer.attn_q, &xs);
            let k_all = self.matmul(&layer.attn_k, &xs);
            let v_all = self.matmul(&layer.attn_v, &xs);
            drop(normed);

            let mut qs: Vec<Vec<f32>> = Vec::with_capacity(batch);
            for (batch_row, (((mut q, mut k), v), item)) in q_all
                .into_iter()
                .zip(k_all.into_iter())
                .zip(v_all.into_iter())
                .zip(items.iter())
                .enumerate()
            {
                for hh in 0..cfg.n_heads {
                    let qh = &mut q[hh * cfg.head_dim..(hh + 1) * cfg.head_dim];
                    if !layer.attn_q_norm.is_empty() {
                        rmsnorm_inplace(qh, &layer.attn_q_norm, cfg.rms_eps);
                    }
                    rope_apply_layout(
                        qh,
                        &rope_cos,
                        &rope_sin,
                        cfg.rope_dim,
                        batch_row,
                        self.rope.interleaved,
                    );
                    let scale = self.rope.query_scale(item.pos);
                    if scale != 1.0 {
                        for v in qh {
                            *v *= scale;
                        }
                    }
                }
                for kh in 0..cfg.n_kv_heads {
                    let ks = &mut k[kh * cfg.head_dim..(kh + 1) * cfg.head_dim];
                    if !layer.attn_k_norm.is_empty() {
                        rmsnorm_inplace(ks, &layer.attn_k_norm, cfg.rms_eps);
                    }
                    rope_apply_layout(
                        ks,
                        &rope_cos,
                        &rope_sin,
                        cfg.rope_dim,
                        batch_row,
                        self.rope.interleaved,
                    );
                }
                let cache = &mut kv[item.slot];
                for kh in 0..cfg.n_kv_heads {
                    let base = cache.base(li, kh, item.pos);
                    let range = kh * cfg.head_dim..(kh + 1) * cfg.head_dim;
                    let storage = cache
                        .storage
                        .as_mut()
                        .context("missing CPU cache storage")?;
                    storage.k.write(base / cfg.head_dim, &k[range.clone()])?;
                    storage.v.write(base / cfg.head_dim, &v[range])?;
                }
                qs.push(q);
            }

            let mut attn_outs: Vec<Vec<f32>> = vec![Vec::new(); batch];
            let attn_start = PROFILE.load(Ordering::Relaxed).then(Instant::now);
            for (gi, g) in groups.iter().enumerate() {
                let (start, end) = group_ranges[gi];
                let outs =
                    Self::attention_batch(cfg, &qs[start..end], &kv[g.slot], li, g.start_pos);
                for (dst, src) in attn_outs[start..end].iter_mut().zip(outs) {
                    *dst = src;
                }
            }
            if let Some(start) = attn_start {
                PROF_ATTN_NS.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let xs: Vec<&[f32]> = attn_outs.iter().map(|v| v.as_slice()).collect();
            let proj = self.matmul(&layer.attn_output, &xs);
            drop(attn_outs);
            for (hb, p) in h.iter_mut().zip(proj.into_iter()) {
                for i in 0..cfg.hidden_size {
                    hb[i] += p[i];
                }
            }

            // --- Feed-forward block ---
            let normed: Vec<Vec<f32>> = h
                .iter()
                .map(|x| rmsnorm(x, &layer.ffn_norm, cfg.rms_eps))
                .collect();
            let xs: Vec<&[f32]> = normed.iter().map(|v| v.as_slice()).collect();
            let gate = self.matmul(&layer.ffn_gate, &xs);
            let up = self.matmul(&layer.ffn_up, &xs);
            drop(normed);
            let act: Vec<Vec<f32>> = gate
                .into_iter()
                .zip(up.into_iter())
                .map(|(mut g, u)| {
                    for i in 0..g.len() {
                        g[i] = silu(g[i]) * u[i];
                    }
                    g
                })
                .collect();
            let xs: Vec<&[f32]> = act.iter().map(|v| v.as_slice()).collect();
            let down = self.matmul(&layer.ffn_down, &xs);
            drop(act);
            for (hb, d) in h.iter_mut().zip(down.into_iter()) {
                for i in 0..cfg.hidden_size {
                    hb[i] += d[i];
                }
            }
        }

        Ok(h)
    }

    /// Causal attention tiled over queries, sharing K/V loads between query
    /// tokens and GQA heads. Each KV head can be processed independently.
    pub(crate) fn attention_batch(
        cfg: &ModelConfig,
        qs: &[Vec<f32>],
        cache: &KvCache,
        layer: usize,
        start_pos: usize,
    ) -> Vec<Vec<f32>> {
        const Q_TILE: usize = 128;
        let count = qs.len();
        let mut out = vec![vec![0f32; cfg.q_dim]; count];
        let mut off = 0usize;
        while off < count {
            let n = (count - off).min(Q_TILE);
            Self::attention_tile(
                cfg,
                &qs[off..off + n],
                cache,
                layer,
                start_pos + off,
                &mut out[off..off + n],
            );
            off += n;
        }
        out
    }

    fn attention_tile(
        cfg: &ModelConfig,
        qs: &[Vec<f32>],
        cache: &KvCache,
        layer: usize,
        start_pos: usize,
        out: &mut [Vec<f32>],
    ) {
        let hd = cfg.head_dim;
        let group = cfg.n_heads / cfg.n_kv_heads;
        let n_kv = cfg.n_kv_heads;
        let count = qs.len();
        let max_pos = start_pos + count - 1;
        let stride = max_pos + 1;
        let scale = 1.0 / (hd as f32).sqrt();
        let dot = kernels::dot_fn();
        let axpy = kernels::axpy_fn();

        let compute_kv_head = |kvh: usize| -> Vec<f32> {
            let head_row = cache.base(layer, kvh, 0) / hd;
            let storage = cache.storage.as_ref().expect("CPU cache storage");
            let queries: Vec<f32> = (0..group)
                .flat_map(|gh| {
                    let h = kvh * group + gh;
                    qs.iter()
                        .flat_map(move |q| q[h * hd..(h + 1) * hd].iter().copied())
                })
                .collect();
            let rows = group * count;
            let mut maxima = vec![f32::NEG_INFINITY; rows];
            let mut sums = vec![0.0; rows];
            let mut outg = vec![0f32; group * count * hd];
            for block_start in (0..stride).step_by(cache.attention_block_size) {
                let len = cache.attention_block_size.min(stride - block_start);
                let keys = storage.k.read_f32(head_row + block_start, len);
                let values = storage.v.read_f32(head_row + block_start, len);
                let mut scores = vec![0.0; rows * len];
                if count >= 8 {
                    kernels::gemm(
                        [rows, hd, len],
                        scale,
                        &queries,
                        [hd, 1],
                        &keys,
                        [1, hd],
                        &mut scores,
                    );
                } else {
                    for r in 0..rows {
                        for p in 0..len {
                            scores[r * len + p] =
                                dot(&queries[r * hd..(r + 1) * hd], &keys[p * hd..(p + 1) * hd])
                                    * scale;
                        }
                    }
                }
                for r in 0..rows {
                    let valid = (start_pos + r % count + 1)
                        .saturating_sub(block_start)
                        .min(len);
                    let row = &mut scores[r * len..(r + 1) * len];
                    if valid == 0 {
                        row.fill(0.0);
                        continue;
                    }
                    let m = row[..valid].iter().copied().fold(maxima[r], f32::max);
                    let alpha = (maxima[r] - m).exp();
                    for v in &mut outg[r * hd..(r + 1) * hd] {
                        *v *= alpha;
                    }
                    let mut sum = 0.0;
                    for v in &mut row[..valid] {
                        *v = (*v - m).exp();
                        sum += *v;
                    }
                    row[valid..].fill(0.0);
                    sums[r] = sums[r] * alpha + sum;
                    maxima[r] = m;
                }
                if count >= 8 {
                    let mut pv = vec![0.0; rows * hd];
                    kernels::gemm(
                        [rows, len, hd],
                        1.0,
                        &scores,
                        [len, 1],
                        &values,
                        [hd, 1],
                        &mut pv,
                    );
                    for (a, b) in outg.iter_mut().zip(pv) {
                        *a += b;
                    }
                } else {
                    for r in 0..rows {
                        for p in 0..len {
                            let w = scores[r * len + p];
                            if w != 0.0 {
                                axpy(
                                    &mut outg[r * hd..(r + 1) * hd],
                                    &values[p * hd..(p + 1) * hd],
                                    w,
                                );
                            }
                        }
                    }
                }
            }
            for r in 0..rows {
                for v in &mut outg[r * hd..(r + 1) * hd] {
                    *v /= sums[r];
                }
            }
            outg
        };

        // Parallelize over KV heads once there is enough work to amortize the
        // rayon dispatch; short-context decode stays sequentially low-latency.
        let parallel = n_kv > 1 && count.saturating_mul(stride).saturating_mul(cfg.n_heads) >= 8192;
        let results: Vec<Vec<f32>> = if parallel {
            (0..n_kv).into_par_iter().map(compute_kv_head).collect()
        } else {
            (0..n_kv).map(compute_kv_head).collect()
        };

        for kvh in 0..n_kv {
            for gh in 0..group {
                let hh = kvh * group + gh;
                for t in 0..count {
                    let src = &results[kvh][(gh * count + t) * hd..(gh * count + t + 1) * hd];
                    out[t][hh * hd..(hh + 1) * hd].copy_from_slice(src);
                }
            }
        }
    }
}

fn transpose_out(out: Vec<f32>, rows: usize, batch: usize) -> Vec<Vec<f32>> {
    if batch == 1 {
        return vec![out];
    }
    let mut res = vec![vec![0f32; rows]; batch];
    for r in 0..rows {
        let base = r * batch;
        for b in 0..batch {
            res[b][r] = out[base + b];
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_can_be_shared_between_threads() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Model>();
    }

    #[test]
    fn cpu_attention_at_512k_preserves_causal_boundaries() {
        let context = 524288;
        let cfg = ModelConfig {
            hidden_size: 16,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 8,
            q_dim: 16,
            kv_dim: 8,
            n_ff: 32,
            vocab_size: 4,
            rms_eps: 1e-6,
            rope_theta: 10000.0,
            rope_dim: 8,
            context_len: context,
            tie_word_embeddings: true,
        };
        let mut kv = KvCache::new(&cfg, context);
        if let crate::cache::HostData::F32(v) = &mut kv.storage.as_mut().unwrap().v.data {
            for row in v.chunks_exact_mut(8) {
                for (d, value) in row.iter_mut().enumerate() {
                    *value = d as f32 * 0.5;
                }
            }
            for value in &mut v[(context - 1) * 8..] {
                *value += 1000.0;
            }
        }
        let q = vec![vec![1.0; 16]; 3];
        let out = Model::attention_batch(&cfg, &q, &kv, 0, context - 3);
        for (t, row) in out.iter().enumerate() {
            for (d, &value) in row.iter().enumerate() {
                let expected =
                    (d % 8) as f32 * 0.5 + if t == 2 { 1000.0 / context as f32 } else { 0.0 };
                assert!(
                    (value - expected).abs() < 2e-5,
                    "query={t} dim={d}: {value} != {expected}"
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires CUDA and LMRS_TEST_MODEL; long CPU reference run"]
    fn cuda_long_context_matches_cpu() {
        crate::bench::init_threads(8);
        let path = std::env::var("LMRS_TEST_MODEL").unwrap();
        let cpu = Model::open(Path::new(&path), 8192).unwrap();
        let mut gpu = Model::open(Path::new(&path), 8192).unwrap();
        gpu.set_backend(crate::backend::Backend::Cuda, 0, 1)
            .unwrap();
        let mut cpu_kv = vec![cpu.new_cache(8192).unwrap()];
        let mut gpu_kv = vec![gpu.new_cache(8192).unwrap()];
        let messages: Vec<crate::chat::Message> = serde_json::from_value(serde_json::json!([
            {"role":"system", "content":format!("Answer the last user greeting in one short sentence. Background notes:\n{}", " reference".repeat(6600))},
            {"role":"user", "content":"hello"}
        ])).unwrap();
        let tokens = cpu
            .tok
            .encode(&crate::chat::render_prompt(&messages, None, false));
        let mut last_cpu = Vec::new();
        let mut last_gpu = Vec::new();
        let check = |a: &[f32], b: &[f32]| {
            let max = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let rmse = (a
                .iter()
                .zip(b)
                .map(|(a, b)| ((a - b) as f64).powi(2))
                .sum::<f64>()
                / a.len() as f64)
                .sqrt();
            eprintln!("Long-context CPU/CUDA: max_abs={max:.6}, rmse={rmse:.6}");
            assert!(max < 0.5 && rmse < 0.08);
        };
        for start in (0..tokens.len()).step_by(128) {
            let end = (start + 128).min(tokens.len());
            let last = end == tokens.len();
            let group = [ForwardGroup {
                slot: 0,
                tokens: &tokens[start..end],
                start_pos: start,
            }];
            let a = cpu.forward(&mut cpu_kv, &group, &[last]).unwrap();
            let b = gpu.forward(&mut gpu_kv, &group, &[last]).unwrap();
            if last {
                last_cpu = a.into_iter().next().flatten().unwrap();
                last_gpu = b.into_iter().next().flatten().unwrap();
            }
        }
        check(&last_cpu, &last_gpu);
        let mut generated = Vec::new();
        for i in 0..12 {
            let token = last_cpu
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .unwrap()
                .0 as u32;
            if cpu.tok.is_eos(token) {
                break;
            }
            generated.push(token);
            let group = [ForwardGroup {
                slot: 0,
                tokens: &[token],
                start_pos: tokens.len() + i,
            }];
            last_cpu = cpu
                .forward(&mut cpu_kv, &group, &[true])
                .unwrap()
                .into_iter()
                .next()
                .flatten()
                .unwrap();
            last_gpu = gpu
                .forward(&mut gpu_kv, &group, &[true])
                .unwrap()
                .into_iter()
                .next()
                .flatten()
                .unwrap();
            check(&last_cpu, &last_gpu);
        }
        eprintln!("CPU reference continuation: {}", cpu.tok.decode(&generated));
    }

    #[test]
    #[ignore = "requires LMRS_TEST_MODEL pointing to a Qwen3 GGUF"]
    fn reused_kv_prefix_matches_cold_forward() {
        let path = std::env::var("LMRS_TEST_MODEL").expect("set LMRS_TEST_MODEL");
        crate::bench::init_threads(4);
        let model = Model::open(Path::new(&path), 256).unwrap();
        let mut kv = vec![KvCache::new(&model.cfg, 256), KvCache::new(&model.cfg, 256)];
        let text = "The river flows through the town. ".repeat(12);
        let tokens = model.tok.encode(&text);
        assert!(tokens.len() > 32 && tokens.len() < 256);
        // Reused prefix, all-cold prompt and a different shorter suffix must
        // produce equivalent logits despite different matmul batch sizes.
        for (mut prompt, prefix) in [
            (tokens.clone(), 31),
            (tokens[..40].to_vec(), 39),
            (tokens[..40].to_vec(), 31),
        ] {
            model
                .forward(
                    &mut kv,
                    &[ForwardGroup {
                        slot: 0,
                        tokens: &prompt[..prefix],
                        start_pos: 0,
                    }],
                    &[false],
                )
                .unwrap();
            prompt[prefix] = model.tok.encode(" sky")[0];
            let warm_logits = model
                .forward(
                    &mut kv,
                    &[ForwardGroup {
                        slot: 0,
                        tokens: &prompt[prefix..],
                        start_pos: prefix,
                    }],
                    &[true],
                )
                .unwrap();
            let cold_logits = model
                .forward(
                    &mut kv,
                    &[ForwardGroup {
                        slot: 1,
                        tokens: &prompt,
                        start_pos: 0,
                    }],
                    &[true],
                )
                .unwrap();
            let warm = warm_logits[0].as_ref().unwrap();
            let cold = cold_logits[0].as_ref().unwrap();
            let worst = warm
                .iter()
                .zip(cold)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 0.003, "cached/cold logits differ by {worst}");
        }
    }

    // Independent f64 reference: one query/head at a time, with explicit
    // causal bounds and no SIMD, tiling, or shared softmax implementation.
    fn reference_attention(
        cfg: &ModelConfig,
        q: &[f32],
        kv: &KvCache,
        layer: usize,
        pos: usize,
    ) -> Vec<f64> {
        let mut out = vec![0.0; cfg.q_dim];
        for h in 0..cfg.n_heads {
            let kh = h / (cfg.n_heads / cfg.n_kv_heads);
            let scores: Vec<f64> = (0..=pos)
                .map(|p| {
                    let base = ((layer * cfg.n_kv_heads + kh) * kv.max_ctx + p) * cfg.head_dim;
                    let keys = kv
                        .storage
                        .as_ref()
                        .unwrap()
                        .k
                        .read_f32(base / cfg.head_dim, 1);
                    (0..cfg.head_dim)
                        .map(|d| q[h * cfg.head_dim + d] as f64 * keys[d] as f64)
                        .sum::<f64>()
                        / (cfg.head_dim as f64).sqrt()
                })
                .collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f64 = weights.iter().sum();
            for (p, w) in weights.iter().enumerate() {
                let base = ((layer * cfg.n_kv_heads + kh) * kv.max_ctx + p) * cfg.head_dim;
                let values = kv
                    .storage
                    .as_ref()
                    .unwrap()
                    .v
                    .read_f32(base / cfg.head_dim, 1);
                for d in 0..cfg.head_dim {
                    out[h * cfg.head_dim + d] += w / sum * values[d] as f64;
                }
            }
        }
        out
    }

    #[test]
    fn tiled_gqa_matches_causal_reference_and_decode() {
        // Cover scalar/SIMD tails, ordinary MHA and GQA, both dispatch paths,
        // nonzero layer/prefix offsets, and crossing a 128-query tile boundary.
        for (hd, group, start, count) in [(7, 1, 0, 3), (32, 2, 5, 33), (128, 4, 129, 131)] {
            let cfg = ModelConfig {
                hidden_size: 4 * group * hd,
                n_layers: 2,
                n_heads: 4 * group,
                n_kv_heads: 4,
                head_dim: hd,
                q_dim: 4 * group * hd,
                kv_dim: 4 * hd,
                n_ff: 0,
                vocab_size: 0,
                rms_eps: 1e-6,
                rope_theta: 10000.0,
                rope_dim: 0,
                context_len: start + count + 8,
                tie_word_embeddings: true,
            };
            for kind in [KvType::F32, KvType::F16, KvType::Q8] {
                let mut kv = KvCache::try_new(&cfg, cfg.context_len, kind, 17).unwrap();
                if let crate::cache::HostData::F32(k) = &mut kv.storage.as_mut().unwrap().k.data {
                    k.fill(f32::NAN);
                }
                if let crate::cache::HostData::F32(v) = &mut kv.storage.as_mut().unwrap().v.data {
                    v.fill(f32::NAN);
                }
                let layer = 1;
                for p in 0..start + count {
                    for head in 0..cfg.n_kv_heads {
                        let row = kv.base(layer, head, p) / hd;
                        let keys: Vec<_> = (head * hd..(head + 1) * hd)
                            .map(|d| ((p * 17 + d * 31) as f32 * 0.071).sin() * 10.0)
                            .collect();
                        let values: Vec<_> = (head * hd..(head + 1) * hd)
                            .map(|d| ((p * 23 + d * 13) as f32 * 0.043).cos())
                            .collect();
                        let storage = kv.storage.as_mut().unwrap();
                        storage.k.write(row, &keys).unwrap();
                        storage.v.write(row, &values).unwrap();
                    }
                }
                let qs: Vec<Vec<f32>> = (0..count)
                    .map(|t| {
                        (0..cfg.q_dim)
                            .map(|d| ((t * 37 + d * 19) as f32 * 0.029).sin())
                            .collect()
                    })
                    .collect();
                let batched = Model::attention_batch(&cfg, &qs, &kv, layer, start);
                for t in 0..count {
                    let reference = reference_attention(&cfg, &qs[t], &kv, layer, start + t);
                    let decoded =
                        Model::attention_batch(&cfg, &qs[t..t + 1], &kv, layer, start + t);
                    for d in 0..cfg.q_dim {
                        assert!(
                            (batched[t][d] as f64 - reference[d]).abs() < 2e-5,
                            "attention mismatch hd={hd} group={group} query={t} dim={d}"
                        );
                        assert!(
                            (batched[t][d] - decoded[0][d]).abs() < 2e-5,
                            "prefill/decode mismatch query={t} dim={d}"
                        );
                    }
                }
            }
        }
    }
}
