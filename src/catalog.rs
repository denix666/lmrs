/// Curated catalog of models supported by the built-in inference engine.
///
/// Qwen3, Qwen3.5/3.6, Mistral/Ministral and MiniCPM5 text models. The catalog is
/// embedded in the binary; every entry was verified to exist on Hugging Face
/// with the listed size.
#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub repo: &'static str,
    pub filename: &'static str,
    pub quant: &'static str,
    pub size_bytes: u64,
    pub params_b: f32,
    /// Transformer blocks (for KV cache sizing).
    pub n_layers: usize,
    pub recurrent_layers: usize,
    /// One copy of per-slot recurrent state, excluding checkpoints and KV.
    pub recurrent_state_bytes: u64,
    pub cpu_only: bool,
    /// KV heads (GQA) and per-head dimension.
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub context: u32,
    pub license: &'static str,
    pub description: &'static str,
}

impl ModelSpec {
    pub fn recurrent_bytes(&self, _cuda: bool) -> u64 {
        // Both backends keep turn-boundary and exact-repeat snapshots.
        self.recurrent_state_bytes * 3
    }
}

pub const CATALOG: &[ModelSpec] = &[
    ModelSpec {
        id: "minicpm5-2b-q4_k_m",
        name: "MiniCPM5 2B (Q4_K_M)",
        repo: "openbmb/MiniCPM5-2B-GGUF",
        filename: "MiniCPM5-2B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 1_561_318_368,
        params_b: 2.517,
        n_layers: 42,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 2,
        head_dim: 128,
        context: 131072,
        license: "Apache-2.0",
        description: "Compact dense reasoning/text/tools model; native XML calls and 128k context",
    },
    ModelSpec {
        id: "minicpm5-2b-q8_0",
        name: "MiniCPM5 2B (Q8_0)",
        repo: "openbmb/MiniCPM5-2B-GGUF",
        filename: "MiniCPM5-2B-Q8_0.gguf",
        quant: "Q8_0",
        size_bytes: 2_679_710_688,
        params_b: 2.517,
        n_layers: 42,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 2,
        head_dim: 128,
        context: 131072,
        license: "Apache-2.0",
        description: "Higher-precision MiniCPM5 2B text/tools weights",
    },
    ModelSpec {
        id: "mistral-7b-v0.2-q4_k_m",
        name: "Mistral 7B Instruct v0.2 (Q4_K_M)",
        repo: "TheBloke/Mistral-7B-Instruct-v0.2-GGUF",
        filename: "mistral-7b-instruct-v0.2.Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 4_368_439_584,
        params_b: 7.242,
        n_layers: 32,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 32768,
        license: "Apache-2.0",
        description: "Classic dense text chat; SentencePiece BPE, no native tool protocol",
    },
    ModelSpec {
        id: "mistral-7b-v0.3-q4_k_m",
        name: "Mistral 7B Instruct v0.3 (Q4_K_M)",
        repo: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        filename: "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 4_372_812_000,
        params_b: 7.248,
        n_layers: 32,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 32768,
        license: "Apache-2.0",
        description: "Dense text/tools model; SentencePiece BPE and native JSON tool calls",
    },
    ModelSpec {
        id: "mistral-7b-v0.3-q8_0",
        name: "Mistral 7B Instruct v0.3 (Q8_0)",
        repo: "bartowski/Mistral-7B-Instruct-v0.3-GGUF",
        filename: "Mistral-7B-Instruct-v0.3-Q8_0.gguf",
        quant: "Q8_0",
        size_bytes: 7_702_565_088,
        params_b: 7.248,
        n_layers: 32,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 32768,
        license: "Apache-2.0",
        description: "Higher-precision Mistral 7B text/tools weights; CPU or mixed CPU/GPU",
    },
    ModelSpec {
        id: "ministral-3-3b-q4_k_m",
        name: "Ministral 3 3B Instruct 2512 (Q4_K_M)",
        repo: "unsloth/Ministral-3-3B-Instruct-2512-GGUF",
        filename: "Ministral-3-3B-Instruct-2512-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 2_146_497_824,
        params_b: 3.429,
        n_layers: 26,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 262144,
        license: "Apache-2.0",
        description: "Compact dense text/tools model; Tekken, native YaRN and query temperature scaling",
    },
    ModelSpec {
        id: "ministral-3-3b-q8_0",
        name: "Ministral 3 3B Instruct 2512 (Q8_0)",
        repo: "unsloth/Ministral-3-3B-Instruct-2512-GGUF",
        filename: "Ministral-3-3B-Instruct-2512-Q8_0.gguf",
        quant: "Q8_0",
        size_bytes: 3_651_679_520,
        params_b: 3.429,
        n_layers: 26,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 262144,
        license: "Apache-2.0",
        description: "Higher-precision Ministral 3 3B text/tools weights",
    },
    ModelSpec {
        id: "ministral-3-8b-q4_k_m",
        name: "Ministral 3 8B Instruct 2512 (Q4_K_M)",
        repo: "unsloth/Ministral-3-8B-Instruct-2512-GGUF",
        filename: "Ministral-3-8B-Instruct-2512-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 5_198_386_720,
        params_b: 8.490,
        n_layers: 34,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 262144,
        license: "Apache-2.0",
        description: "Larger Ministral 3 text/tools model; tensor-based memory planning recommended",
    },
    ModelSpec {
        id: "ministral-3-8b-q8_0",
        name: "Ministral 3 8B Instruct 2512 (Q8_0)",
        repo: "unsloth/Ministral-3-8B-Instruct-2512-GGUF",
        filename: "Ministral-3-8B-Instruct-2512-Q8_0.gguf",
        quant: "Q8_0",
        size_bytes: 9_028_867_616,
        params_b: 8.490,
        n_layers: 34,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 262144,
        license: "Apache-2.0",
        description: "Higher-precision Ministral 3 8B text/tools weights",
    },
    ModelSpec {
        id: "qwen3-0.6b-q8_0",
        name: "Qwen3 0.6B Instruct (Q8_0)",
        repo: "Qwen/Qwen3-0.6B-GGUF",
        filename: "Qwen3-0.6B-Q8_0.gguf",
        quant: "Q8_0",
        size_bytes: 639_446_688,
        params_b: 0.6,
        n_layers: 28,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 40960,
        license: "Apache-2.0",
        description: "Tiny, fastest option for drafting, simple chat and low-RAM machines",
    },
    ModelSpec {
        id: "qwen3-1.7b-q8_0",
        name: "Qwen3 1.7B Instruct (Q8_0)",
        repo: "Qwen/Qwen3-1.7B-GGUF",
        filename: "Qwen3-1.7B-Q8_0.gguf",
        quant: "Q8_0",
        size_bytes: 1_834_426_016,
        params_b: 1.7,
        n_layers: 28,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 40960,
        license: "Apache-2.0",
        description: "Lightweight assistant, good speed on CPU",
    },
    ModelSpec {
        id: "qwen3-4b-q4_k_m",
        name: "Qwen3 4B Instruct (Q4_K_M)",
        repo: "Qwen/Qwen3-4B-GGUF",
        filename: "Qwen3-4B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 2_497_280_256,
        params_b: 4.0,
        n_layers: 36,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 40960,
        license: "Apache-2.0",
        description: "Compact 4B dense text model with thinking and tool-call templates",
    },
    ModelSpec {
        id: "qwen3-4b-q8_0",
        name: "Qwen3 4B Instruct (Q8_0)",
        repo: "Qwen/Qwen3-4B-GGUF",
        filename: "Qwen3-4B-Q8_0.gguf",
        quant: "Q8_0",
        size_bytes: 4_280_404_704,
        params_b: 4.0,
        n_layers: 36,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 40960,
        license: "Apache-2.0",
        description: "Higher-precision 4B weights; benchmark against Q4_K_M on the target hardware",
    },
    ModelSpec {
        id: "qwen3-8b-q4_k_m",
        name: "Qwen3 8B Instruct (Q4_K_M)",
        repo: "Qwen/Qwen3-8B-GGUF",
        filename: "Qwen3-8B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 5_027_783_488,
        params_b: 8.0,
        n_layers: 36,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 40960,
        license: "Apache-2.0",
        description: "8B dense text model; memory and throughput depend on context and placement",
    },
    ModelSpec {
        id: "qwen3-8b-q8_0",
        name: "Qwen3 8B Instruct (Q8_0)",
        repo: "Qwen/Qwen3-8B-GGUF",
        filename: "Qwen3-8B-Q8_0.gguf",
        quant: "Q8_0",
        size_bytes: 8_709_518_112,
        params_b: 8.0,
        n_layers: 36,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 40960,
        license: "Apache-2.0",
        description: "8B at near-lossless precision; fast RAM and many CPU cores recommended",
    },
    ModelSpec {
        id: "qwen3-14b-q4_k_m",
        name: "Qwen3 14B Instruct (Q4_K_M)",
        repo: "Qwen/Qwen3-14B-GGUF",
        filename: "Qwen3-14B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 9_001_752_960,
        params_b: 14.0,
        n_layers: 40,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 40960,
        license: "Apache-2.0",
        description: "Larger 14B dense model; use exact memory planning and measured throughput",
    },
    ModelSpec {
        id: "qwen3-32b-q4_k_m",
        name: "Qwen3 32B Instruct (Q4_K_M)",
        repo: "Qwen/Qwen3-32B-GGUF",
        filename: "Qwen3-32B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 19_762_149_024,
        params_b: 32.0,
        n_layers: 64,
        recurrent_layers: 0,
        recurrent_state_bytes: 0,
        cpu_only: false,
        n_kv_heads: 8,
        head_dim: 128,
        context: 40960,
        license: "Apache-2.0",
        description: "32B dense model for high-capacity CPU/GPU configurations",
    },
    ModelSpec {
        id: "qwen3.5-2b-q4_k_m",
        name: "Qwen3.5 2B (Q4_K_M)",
        repo: "unsloth/Qwen3.5-2B-GGUF",
        filename: "Qwen3.5-2B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 1_280_835_840,
        params_b: 2.0,
        n_layers: 24,
        recurrent_layers: 18,
        recurrent_state_bytes: 18 * (16 * 128 * 128 + 6144 * 3) * 4,
        cpu_only: false,
        n_kv_heads: 2,
        head_dim: 256,
        context: 262144,
        license: "Apache-2.0",
        description: "CPU/CUDA text/tools; dense hybrid DeltaNet with compact attention KV",
    },
    ModelSpec {
        id: "qwen3.5-9b-q4_k_m",
        name: "Qwen3.5 9B (Q4_K_M)",
        repo: "unsloth/Qwen3.5-9B-GGUF",
        filename: "Qwen3.5-9B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 5_680_522_464,
        params_b: 9.0,
        n_layers: 32,
        recurrent_layers: 24,
        recurrent_state_bytes: 24 * (32 * 128 * 128 + 8192 * 3) * 4,
        cpu_only: false,
        n_kv_heads: 4,
        head_dim: 256,
        context: 262144,
        license: "Apache-2.0",
        description: "Dense hybrid text/tools model; native weights and mixed CPU/GPU placement",
    },
    ModelSpec {
        id: "qwen3.6-35b-a3b-q8_0",
        name: "Qwen3.6 35B-A3B (Q8_0)",
        repo: "ggml-org/Qwen3.6-35B-A3B-GGUF",
        filename: "Qwen3.6-35B-A3B-Q8_0.gguf",
        quant: "Q8_0",
        size_bytes: 36_903_139_616,
        params_b: 34.66,
        n_layers: 40,
        recurrent_layers: 30,
        recurrent_state_bytes: 30 * (32 * 128 * 128 + 8192 * 3) * 4,
        cpu_only: false,
        n_kv_heads: 2,
        head_dim: 256,
        context: 262144,
        license: "Apache-2.0",
        description: "Hybrid MoE, 8 routed experts + shared expert; experimental text/tools support",
    },
    ModelSpec {
        id: "qwen3.6-35b-a3b-q4_k_m",
        name: "Qwen3.6 35B-A3B (Q4_K_M)",
        repo: "ggml-org/Qwen3.6-35B-A3B-GGUF",
        filename: "Qwen3.6-35B-A3B-Q4_K_M.gguf",
        quant: "Q4_K_M",
        size_bytes: 20_542_732_576,
        params_b: 34.66,
        n_layers: 40,
        recurrent_layers: 30,
        recurrent_state_bytes: 30 * (32 * 128 * 128 + 8192 * 3) * 4,
        cpu_only: false,
        n_kv_heads: 2,
        head_dim: 256,
        context: 262144,
        license: "Apache-2.0",
        description: "Hybrid MoE with native K-quant weights; experimental trained-model support",
    },
];

pub fn find_model(query: &str) -> Option<&'static ModelSpec> {
    CATALOG
        .iter()
        .find(|m| m.id == query || m.filename == query || m.name == query)
}

/// KV cache bytes per slot with f32 K and V (current engine layout).
pub fn kv_bytes_per_slot(spec: &ModelSpec, ctx_size: usize) -> u64 {
    (spec.n_layers-spec.recurrent_layers) as u64
        * spec.n_kv_heads as u64
        * spec.head_dim as u64
        * ctx_size as u64
        * 2 // K and V
        * 4 // f32 elements
}

/// Estimated resident memory: weights + KV caches + runtime overhead.
pub fn required_ram_bytes(spec: &ModelSpec, ctx_size: usize, slots: usize) -> u64 {
    const OVERHEAD: u64 = 512 * 1024 * 1024;
    spec.size_bytes
        + (kv_bytes_per_slot(spec, ctx_size) + spec.recurrent_bytes(false)) * slots as u64
        + OVERHEAD
}

/// Conservative menu estimate; exact tensor-based planning runs after loading
/// metadata. Context capacity is never capped to the GGUF default here.
pub fn estimate_with_options(
    spec: &ModelSpec,
    ctx: usize,
    slots: usize,
    o: &crate::options::ContextOptions,
    gpu_free: Option<u64>,
) -> (u64, u64) {
    use crate::options::{GpuLayerPolicy, GpuLayers, GpuWeightType, KvType};
    let cuda = gpu_free.is_some();
    let kind = o.kv_cache_type.resolved(cuda);
    let row = kind.row_bytes(spec.head_dim).unwrap_or(usize::MAX) as u64;
    let layer = (slots as u64)
        .saturating_mul(spec.n_kv_heads as u64)
        .saturating_mul(ctx as u64)
        .saturating_mul(row)
        .saturating_mul(2);
    let kv_layers = (spec.n_layers - spec.recurrent_layers) as u64;
    let kv = layer.saturating_mul(kv_layers);
    let overhead = 1024 * 1024 * 1024u64;
    let recurrent = spec.recurrent_bytes(cuda).saturating_mul(slots as u64);
    if let Some(free) = gpu_free {
        if kind == KvType::F32 || spec.cpu_only {
            return (u64::MAX, u64::MAX);
        }
        let cap = o
            .gpu_memory_mib
            .map(|m| (m as u64).saturating_mul(1024 * 1024).min(free))
            .unwrap_or(free);
        let weights = if matches!(
            o.gpu_weight_type,
            GpuWeightType::Auto | GpuWeightType::Native
        ) || (spec.quant == "Q8_0" && o.gpu_weight_type != GpuWeightType::F16)
        {
            spec.size_bytes
        } else {
            (spec.params_b as f64 * 2e9) as u64
        };
        if o.gpu_layers != GpuLayers::default() {
            let mut resident = o.clone();
            resident.gpu_layers = GpuLayers::default();
            let full = estimate_with_options(spec, ctx, slots, &resident, gpu_free);
            let layers = match o.gpu_layers {
                GpuLayers::Count(n) if n > 0 && n <= spec.n_layers => n as u64,
                GpuLayers::Policy(GpuLayerPolicy::Auto) if full.0 <= cap => return full,
                GpuLayers::Policy(GpuLayerPolicy::Auto) => {
                    let per_layer = weights
                        .saturating_add(kv)
                        .saturating_add(recurrent)
                        .div_ceil(spec.n_layers as u64)
                        .max(1);
                    (cap.saturating_sub(overhead) / per_layer).min(spec.n_layers as u64)
                }
                _ => return (u64::MAX, u64::MAX),
            };
            if layers == spec.n_layers as u64 {
                return full;
            }
            if layers == 0 {
                return (u64::MAX, u64::MAX);
            }
            // Catalog entries do not have exact tensor/end-point sizes. Reserve
            // GPU overhead plus a layer share; conservatively budget all source
            // weights and caches in RAM. The GGUF planner determines the split.
            let gpu = weights
                .saturating_add(kv)
                .saturating_add(recurrent)
                .div_ceil(spec.n_layers as u64)
                .saturating_mul(layers)
                .saturating_add(overhead);
            let ram = spec
                .size_bytes
                .saturating_add(kv)
                .saturating_add(recurrent)
                .saturating_add(overhead.saturating_mul(2));
            return (gpu, ram);
        }
        let base = weights.saturating_add(overhead).saturating_add(recurrent);
        if base > cap {
            return (u64::MAX, u64::MAX);
        }
        let resident = if o.ram_offload {
            ((cap - base) / layer.max(1)).min(kv_layers)
        } else {
            kv_layers
        };
        (
            base.saturating_add(layer.saturating_mul(resident)),
            spec.size_bytes
                .min(512 * 1024 * 1024)
                .saturating_add(layer.saturating_mul(kv_layers - resident))
                .saturating_add(overhead),
        )
    } else {
        (
            0,
            spec.size_bytes
                .saturating_add(kv)
                .saturating_add(recurrent)
                .saturating_add(overhead),
        )
    }
}

/// Approximate menu estimate for a selected set of CUDA devices.
pub fn estimate_on_devices(
    spec: &ModelSpec,
    ctx: usize,
    slots: usize,
    o: &crate::options::ContextOptions,
    devices: &[crate::backend::GpuInfo],
) -> (u64, u64) {
    if devices.is_empty() {
        return estimate_with_options(spec, ctx, slots, o, None);
    }
    if devices.len() != 1 && o.gpu_layers != crate::options::GpuLayers::default() {
        return (u64::MAX, u64::MAX);
    }
    if devices.len() == 1 {
        let mut options = o.clone();
        options.gpu_memory_mib = o
            .gpu_memory_mib_per_device
            .first()
            .copied()
            .or(o.gpu_memory_mib);
        return estimate_with_options(
            spec,
            ctx,
            slots,
            &options,
            Some(devices[0].free_bytes as u64),
        );
    }
    let budget = devices
        .iter()
        .enumerate()
        .map(|(i, d)| {
            o.gpu_memory_mib_per_device
                .get(i)
                .copied()
                .or(o.gpu_memory_mib)
                .map(|m| {
                    (m as u64)
                        .saturating_mul(1024 * 1024)
                        .min(d.free_bytes as u64)
                })
                .unwrap_or(d.free_bytes as u64)
        })
        .fold(0u64, u64::saturating_add);
    // Menu-only aggregate estimate. The tensor-based planner checks each GPU
    // separately, including endpoints and contiguous layer placement, at load.
    let overhead = (devices.len() as u64 - 1).saturating_mul(1024 * 1024 * 1024);
    let mut options = o.clone();
    options.gpu_memory_mib = None;
    let (gpu, ram) = estimate_with_options(
        spec,
        ctx,
        slots,
        &options,
        Some(budget.saturating_sub(overhead)),
    );
    (gpu.saturating_add(overhead), ram.saturating_add(overhead))
}

/// Prefer fast CPU models that fit currently available RAM, including KV.
pub fn recommendations(
    hw: &crate::hardware::Hardware,
    ctx_size: usize,
    slots: usize,
) -> Vec<&'static ModelSpec> {
    let limit = (hw.mem_available_bytes as f64 * 0.90) as u64;
    let mut fits: Vec<&'static ModelSpec> = CATALOG
        .iter()
        .filter(|m| required_ram_bytes(m, ctx_size, slots) <= limit)
        .collect();
    fits.sort_by_key(|m| m.size_bytes);
    fits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_catalog_estimate_includes_models_larger_than_vram() {
        let model = find_model("qwen3-8b-q4_k_m").unwrap();
        let mut options = crate::options::ContextOptions {
            kv_cache_type: crate::options::KvType::Q8,
            gpu_weight_type: crate::options::GpuWeightType::Native,
            ..Default::default()
        };
        let free = 4 * 1024 * 1024 * 1024;
        assert_eq!(
            estimate_with_options(model, 8192, 1, &options, Some(free)).0,
            u64::MAX
        );
        options.gpu_layers =
            crate::options::GpuLayers::Policy(crate::options::GpuLayerPolicy::Auto);
        let (gpu, ram) = estimate_with_options(model, 8192, 1, &options, Some(free));
        assert!(gpu <= free && gpu > 0);
        assert!(ram > model.size_bytes && ram < 16 * 1024 * 1024 * 1024);
        options.gpu_layers = crate::options::GpuLayers::Count(model.n_layers + 1);
        assert_eq!(
            estimate_with_options(model, 8192, 1, &options, Some(free)).0,
            u64::MAX
        );
    }

    #[test]
    fn recommendations_use_available_memory_and_include_kv() {
        let mut hw = crate::hardware::Hardware::detect();
        hw.mem_total_bytes = 64 * 1024 * 1024 * 1024;
        hw.mem_available_bytes = 1536 * 1024 * 1024;
        let models = recommendations(&hw, 64, 1);
        assert_eq!(
            models.iter().map(|m| m.id).collect::<Vec<_>>(),
            vec!["qwen3-0.6b-q8_0"]
        );
        assert!(recommendations(&hw, 16384, 2).is_empty());
        let model = &CATALOG[0];
        assert!(
            kv_bytes_per_slot(model, 524288) > kv_bytes_per_slot(model, model.context as usize)
        );
    }

    #[test]
    fn dense_hybrid_catalog_accounts_for_recurrent_state_and_cpu_support() {
        let model = find_model("qwen3.5-2b-q4_k_m").unwrap();
        assert_eq!(kv_bytes_per_slot(model, 8192), 192 * 1024 * 1024);
        assert_eq!(model.recurrent_bytes(false), 60_604_416);
        assert_eq!(model.recurrent_bytes(true), 60_604_416);
        let options = crate::options::ContextOptions::default();
        let (_, ram) = estimate_with_options(model, 8192, 2, &options, None);
        assert_eq!(
            ram,
            model.size_bytes
                + 2 * (192 * 1024 * 1024 + model.recurrent_bytes(false))
                + 1024 * 1024 * 1024
        );
        assert!(estimate_with_options(model, 8192, 1, &options, Some(16 << 30)).0 < 16 << 30);
    }
}
