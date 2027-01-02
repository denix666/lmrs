//! Checked capacity planning before CPU/GPU allocations. Budgets refer to
//! physical memory, not swap, and never silently reduce requested context.
use crate::{
    hardware::{Hardware, human_bytes},
    model::ModelConfig,
    options::{ContextOptions, GpuWeightType, KvType},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

pub const PREFILL: usize = 128;
pub const RESERVE: usize = 256 * 1024 * 1024;

/// Host-side logits, grammar mask and reusable sampler buffers for every slot,
/// plus repetition sets and the shared tokenizer cache's estimated byte budget.
pub(crate) fn generation_workspace(c: &ModelConfig, slots: usize) -> Result<usize> {
    product(&[slots, c.vocab_size, 28])?
        .checked_add(product(&[slots, 16 * 1024])?)
        .and_then(|bytes| bytes.checked_add(crate::token_cache::BUDGET))
        .context("generation workspace size overflow")
}

pub fn product(values: &[usize]) -> Result<usize> {
    values.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b).context("memory size overflow")
    })
}
pub fn kv_layer_bytes(
    c: &ModelConfig,
    context: usize,
    slots: usize,
    kind: KvType,
) -> Result<usize> {
    product(&[
        slots,
        c.n_kv_heads,
        context,
        kind.row_bytes(c.head_dim).context("unresolved KV format")?,
        2,
    ])
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryPlan {
    pub cpu_layers: usize,
    pub gpu_layers: usize,
    pub weights_cpu_bytes: usize,
    pub gpu_split: crate::options::GpuSplit,
    pub row_split: Vec<usize>,
    pub devices: Vec<DeviceMemoryPlan>,
    pub kv_type: KvType,
    pub gpu_weight_type: GpuWeightType,
    pub context: usize,
    pub slots: usize,
    pub gpu_kv_layers: usize,
    pub ram_kv_layers: usize,
    pub kv_bytes: usize,
    pub recurrent_bytes: usize,
    pub weights_gpu_bytes: usize,
    pub workspace_gpu_bytes: usize,
    pub required_gpu_bytes: usize,
    pub required_ram_bytes: usize,
    pub gpu_budget_bytes: usize,
    pub ram_budget_bytes: usize,
    pub attention_block_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceMemoryPlan {
    pub recurrent_layers: usize,
    pub index: usize,
    pub name: String,
    pub layer_start: usize,
    pub layer_end: usize,
    pub kv_on_gpu: Vec<bool>,
    pub weights_bytes: usize,
    pub workspace_bytes: usize,
    pub persistent_bytes: usize,
    pub required_bytes: usize,
    pub budget_bytes: usize,
}

pub(crate) fn budget(available: usize, limit_mib: Option<usize>, host: bool) -> Result<usize> {
    let default = if host {
        available - available / 10
    } else {
        available
    };
    Ok(if let Some(limit) = limit_mib {
        product(&[limit, 1024, 1024])?.min(available)
    } else {
        default
    })
}

pub(crate) fn workspace_bytes(
    c: &ModelConfig,
    slots: usize,
    block: usize,
    cuda: bool,
    gpu_scratch: usize,
) -> Result<(usize, usize)> {
    let scores = product(&[
        PREFILL,
        if cuda { c.n_kv_heads } else { c.n_heads },
        block,
        if cuda { 6 } else { 4 },
    ])?;
    let staging = product(&[c.n_kv_heads, block, c.head_dim, 8])?;
    let width = [c.hidden_size, c.n_ff, c.q_dim, c.kv_dim]
        .into_iter()
        .try_fold(0usize, |a, b| {
            a.checked_add(b).context("activation size overflow")
        })?;
    let activations = product(&[PREFILL.max(slots), width, 32])?;
    let logits = product(&[slots, c.vocab_size, 4])?;
    let workspace = [RESERVE, scores, staging, gpu_scratch, activations, logits]
        .into_iter()
        .try_fold(0usize, |a, b| {
            a.checked_add(b).context("workspace size overflow")
        })?;
    Ok((workspace, staging))
}

impl MemoryPlan {
    pub fn build(
        c: &ModelConfig,
        context: usize,
        slots: usize,
        o: &ContextOptions,
        cuda: bool,
        weights_gpu: usize,
        model_file: usize,
        upload_scratch: usize,
        gpu_scratch: usize,
        available_ram: usize,
        available_gpu: usize,
    ) -> Result<Self> {
        o.validate()?;
        ensure!(context > 0 && slots > 0, "invalid memory plan shape");
        let kind = o.kv_cache_type.resolved(cuda);
        ensure!(
            !cuda || kind != KvType::F32,
            "CUDA KV cache supports f16 or q8; f32 is CPU-only"
        );
        let block = o
            .attention_block_size
            .min(context)
            .min(if cuda { usize::MAX } else { 4096 });
        let per_layer = kv_layer_bytes(c, context, slots, kind)?;
        let kv = product(&[per_layer, c.n_layers])?;
        // Conservative bound: scores/probabilities, KV staging (including Q8),
        // layer activations, per-slot logits and cuBLAS/driver headroom.
        let (workspace, staging) = workspace_bytes(c, slots, block, cuda, gpu_scratch)?;
        let ram_budget = budget(available_ram, o.ram_memory_mib, true)?;
        let gpu_budget = budget(available_gpu, o.gpu_memory_mib, false)?;
        let (gpu_layers, ram_layers, gpu_bytes) = if cuda {
            let base = weights_gpu
                .checked_add(workspace)
                .context("VRAM size overflow")?;
            ensure!(
                base <= gpu_budget,
                "CUDA weights/workspace need {} VRAM, GPU budget is {}; choose native Q8 weights, a smaller attention block, another GPU, or CPU",
                human_bytes(base as u64),
                human_bytes(gpu_budget as u64)
            );
            let fit = ((gpu_budget - base) / per_layer).min(c.n_layers);
            ensure!(
                fit == c.n_layers || o.ram_offload,
                "context {context} with {slots} slot(s) needs {} VRAM, budget {}; enable --ram-offload, use --kv-cache-type q8, or reduce context/slots",
                human_bytes(base.saturating_add(kv) as u64),
                human_bytes(gpu_budget as u64)
            );
            (fit, c.n_layers - fit, base + fit * per_layer)
        } else {
            (0, c.n_layers, 0)
        };
        let ram_kv = product(&[per_layer, ram_layers])?;
        let generation = generation_workspace(c, slots)?;
        let ram_base = model_file
            .checked_add(RESERVE)
            .and_then(|v| v.checked_add(generation))
            .and_then(|v| v.checked_add(upload_scratch))
            .and_then(|v| v.checked_add(if cuda { staging } else { workspace }))
            .context("RAM size overflow")?;
        let ram_bytes = ram_base.checked_add(ram_kv).context("RAM size overflow")?;
        ensure!(
            ram_bytes <= ram_budget,
            "context {context} with {slots} slot(s) needs about {} RAM, budget {}; reduce context/slots, select a compact KV format, or provide more RAM",
            human_bytes(ram_bytes as u64),
            human_bytes(ram_budget as u64)
        );
        Ok(Self {
            cpu_layers: if cuda { 0 } else { c.n_layers },
            gpu_layers: if cuda { c.n_layers } else { 0 },
            weights_cpu_bytes: if cuda { 0 } else { model_file },
            gpu_split: if cuda {
                crate::options::GpuSplit::Layer
            } else {
                crate::options::GpuSplit::Auto
            },
            row_split: Vec::new(),
            devices: Vec::new(),
            kv_type: kind,
            gpu_weight_type: o.gpu_weight_type,
            context,
            slots,
            gpu_kv_layers: gpu_layers,
            ram_kv_layers: ram_layers,
            kv_bytes: kv,
            recurrent_bytes: 0,
            weights_gpu_bytes: weights_gpu,
            workspace_gpu_bytes: if cuda { workspace } else { 0 },
            required_gpu_bytes: gpu_bytes,
            required_ram_bytes: ram_bytes,
            gpu_budget_bytes: gpu_budget,
            ram_budget_bytes: ram_budget,
            attention_block_size: block,
        })
    }
    pub fn available_ram() -> usize {
        Hardware::detect().mem_available_bytes as usize
    }
    pub fn report(&self) {
        eprintln!(
            "Memory plan: ctx={} slots={} KV={:?}; GPU {}/{}; RAM {}/{}; KV layers GPU={} RAM={}; attention block={}; split={:?}",
            self.context,
            self.slots,
            self.kv_type,
            human_bytes(self.required_gpu_bytes as u64),
            human_bytes(self.gpu_budget_bytes as u64),
            human_bytes(self.required_ram_bytes as u64),
            human_bytes(self.ram_budget_bytes as u64),
            self.gpu_kv_layers,
            self.ram_kv_layers,
            self.attention_block_size,
            self.gpu_split
        );
        eprintln!(
            "  Compute layers: CPU={} GPU={}; CPU weights {}",
            self.cpu_layers,
            self.gpu_layers,
            human_bytes(self.weights_cpu_bytes as u64)
        );
        for d in &self.devices {
            eprintln!(
                "  CUDA {} ({}): layers {}..{}; KV GPU={} RAM={}; VRAM {}/{}",
                d.index,
                d.name,
                d.layer_start,
                d.layer_end,
                d.kv_on_gpu.iter().filter(|&&v| v).count() - d.recurrent_layers,
                d.kv_on_gpu.iter().filter(|&&v| !v).count(),
                human_bytes(d.required_bytes as u64),
                human_bytes(d.budget_bytes as u64)
            );
        }
        if self.recurrent_bytes > 0 {
            eprintln!(
                "  Recurrent state including prefix checkpoints: {}",
                human_bytes(self.recurrent_bytes as u64)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> ModelConfig {
        ModelConfig {
            hidden_size: 2560,
            n_layers: 36,
            n_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            q_dim: 4096,
            kv_dim: 1024,
            n_ff: 9728,
            vocab_size: 151936,
            rms_eps: 1e-6,
            rope_theta: 1e6,
            rope_dim: 128,
            context_len: 40960,
            tie_word_embeddings: false,
        }
    }
    #[test]
    fn plans_large_capacities_without_allocating_or_truncating() {
        let c = config();
        let gib = 1024 * 1024 * 1024;
        let o = ContextOptions::default();
        let p = MemoryPlan::build(
            &c,
            524288,
            1,
            &o,
            true,
            8 * gib,
            4 * gib,
            gib,
            0,
            64 * gib,
            128 * gib,
        )
        .unwrap();
        assert_eq!(p.context, 524288);
        assert_eq!(p.kv_bytes, 72 * gib);
        assert_eq!(p.ram_kv_layers, 0);
        let cpu =
            MemoryPlan::build(&c, 524288, 1, &o, false, 0, 4 * gib, 0, 0, 256 * gib, 0).unwrap();
        assert_eq!(cpu.kv_bytes, 144 * gib);
        assert!(
            MemoryPlan::build(
                &c,
                131072,
                1,
                &o,
                true,
                4 * gib,
                4 * gib,
                0,
                0,
                32 * gib,
                16 * gib
            )
            .is_err()
        );
        let offload = ContextOptions {
            ram_offload: true,
            ..o.clone()
        };
        let p = MemoryPlan::build(
            &c,
            131072,
            1,
            &offload,
            true,
            4 * gib,
            4 * gib,
            0,
            0,
            32 * gib,
            16 * gib,
        )
        .unwrap();
        assert!(p.ram_kv_layers > 0);
        assert_eq!(p.ram_kv_layers + p.gpu_kv_layers, 36);
        assert!(
            p.required_gpu_bytes <= p.gpu_budget_bytes
                && p.required_ram_bytes <= p.ram_budget_bytes
        );
        assert!(
            MemoryPlan::build(
                &c,
                524288,
                1,
                &offload,
                true,
                4 * gib,
                4 * gib,
                0,
                0,
                16 * gib,
                16 * gib
            )
            .is_err()
        );
        assert!(kv_layer_bytes(&c, usize::MAX, usize::MAX, KvType::F32).is_err());
        let compact = ContextOptions {
            kv_cache_type: KvType::Q8,
            gpu_memory_mib: Some(4096),
            ram_memory_mib: Some(16384),
            ram_offload: true,
            ..Default::default()
        };
        let p = MemoryPlan::build(
            &c,
            131072,
            1,
            &compact,
            true,
            2 * gib,
            2 * gib,
            0,
            0,
            128 * gib,
            128 * gib,
        )
        .unwrap();
        assert_eq!(p.gpu_budget_bytes, 4 * gib);
        assert_eq!(p.ram_budget_bytes, 16 * gib);
        assert!(p.required_gpu_bytes <= 4 * gib && p.required_ram_bytes <= 16 * gib);
        let large = MemoryPlan::build(
            &c,
            1048576,
            2,
            &o,
            true,
            8 * gib,
            4 * gib,
            gib,
            0,
            128 * gib,
            512 * gib,
        )
        .unwrap();
        assert_eq!(large.context, 1048576);
        assert_eq!(large.kv_bytes, 288 * gib);
    }
}
