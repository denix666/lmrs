//! CUDA transformer inference with FP16/native quantized weights and resident or RAM-backed
//! KV storage. FP32 reductions/logits, cuBLAS GEMM and project-owned PTX kernels.

use crate::backend::GpuInfo;
use crate::cache::{HostData, HostKv};
use crate::gguf::TensorInfo;
use crate::hybrid::{FeedForward, HybridConfig, HybridLayer, Mixer, route};
use crate::memory::{
    DeviceMemoryPlan, MemoryPlan, RESERVE, kv_layer_bytes, product, workspace_bytes,
};
use crate::model::{ForwardGroup, Model, ModelConfig};
use crate::options::{GpuSplit, GpuTransfer, GpuWeightType, KvType};
use crate::placement::{LayerMemory, PlacementInput, ShardMemory, parallel_plan, unit_range};
use crate::rope::Rope;
use crate::{hardware::human_bytes, kernels, quant};
use anyhow::{Context, Result, ensure};
use cudarc::cublas::{CudaBlas, GemmConfig, StridedBatchedConfig, result, sys};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, CudaView, DevicePtr,
    DevicePtrMut, LaunchConfig, PinnedHostSlice, PushKernelArg,
};
use cudarc::nvrtc::Ptx;
use half::f16;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

const PTX: &str = concat!(
    include_str!("cuda_kernels.ptx"),
    "\n",
    include_str!("cuda_hybrid.ptx"),
    "\n",
    include_str!("cuda_quant.ptx"),
    "\n",
    include_str!("cuda_quant_decode.ptx")
);

pub fn devices() -> Result<Vec<GpuInfo>> {
    // Guard cudarc's lazy dynamic loader: a missing library must not panic in
    // a CPU-only environment (release builds use panic=abort).
    if !unsafe { cudarc::driver::sys::is_culib_present() } {
        return Ok(vec![]);
    }
    ensure!(
        unsafe { sys::is_culib_present() },
        "CUDA cuBLAS library is unavailable"
    );
    let mut devices = Vec::new();
    for index in
        0..CudaContext::device_count().context("CUDA driver initialization failed")? as usize
    {
        let ctx = match CudaContext::new(index) {
            Ok(ctx) => ctx,
            Err(error) => {
                eprintln!("CUDA {index} is unavailable: {error}");
                continue;
            }
        };
        let (free_bytes, total_bytes) = ctx.mem_get_info()?;
        use cudarc::driver::sys::CUdevice_attribute::*;
        devices.push(GpuInfo {
            index,
            name: ctx.name()?,
            free_bytes,
            total_bytes,
            compute_major: ctx.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            compute_minor: ctx.attribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        });
    }
    Ok(devices)
}

enum MatrixData {
    F16(CudaSlice<f16>),
    Q8(CudaSlice<u8>),
    KQuant { data: CudaSlice<u8>, ty: u32 },
    Sharded(Vec<MatrixShard>),
}
struct MatrixShard {
    first_row: usize,
    matrix: Matrix,
    executor: Arc<ParallelExecutor>,
}
struct ParallelExecutor {
    worker: CudaWorker,
    input_stream: Arc<CudaStream>,
    input: Mutex<TransferLink>,
    output: Mutex<TransferLink>,
}
struct Matrix {
    data: MatrixData,
    rows: usize,
    cols: usize,
}

enum LayerCache {
    Empty,
    Delta {
        conv: CudaSlice<f32>,
        matrix: CudaSlice<f32>,
        saved_conv: CudaSlice<f32>,
        saved_matrix: CudaSlice<f32>,
        turn_conv: CudaSlice<f32>,
        turn_matrix: CudaSlice<f32>,
    },
    F16 {
        k: CudaSlice<f16>,
        v: CudaSlice<f16>,
    },
    Q8 {
        k: CudaSlice<u8>,
        v: CudaSlice<u8>,
    },
    Ram(HostKv),
}

#[derive(Clone, Copy)]
enum RecurrentAction {
    Checkpoint,
    Restore,
    TurnCheckpoint,
    TurnRestore,
    Reset,
}
enum HalfBuffer<'a> {
    View(CudaView<'a, f16>),
    Owned(CudaSlice<f16>),
}
impl HalfBuffer<'_> {
    fn view(&self) -> CudaView<'_, f16> {
        match self {
            Self::View(v) => v.slice(..),
            Self::Owned(v) => v.slice(..),
        }
    }
}
struct KvBlock<'a> {
    k: HalfBuffer<'a>,
    v: HalfBuffer<'a>,
    head_stride: usize,
}

/// Bind the owning context even when a partially loaded model unwinds while
/// another GPU is current. cuBLAS destruction is context-sensitive.
struct BoundBlas {
    handle: CudaBlas,
    stream: Arc<CudaStream>,
}
impl BoundBlas {
    fn new(stream: Arc<CudaStream>) -> Result<Self> {
        stream.context().bind_to_thread()?;
        Ok(Self {
            handle: CudaBlas::new(stream.clone())?,
            stream,
        })
    }
}
impl std::ops::Deref for BoundBlas {
    type Target = CudaBlas;
    fn deref(&self) -> &CudaBlas {
        &self.handle
    }
}
impl Drop for BoundBlas {
    fn drop(&mut self) {
        let _ = self.stream.context().bind_to_thread();
        let _ = self.stream.synchronize();
    }
}
struct Layer {
    attn_norm: CudaSlice<f32>,
    ffn_norm: CudaSlice<f32>,
    mixer: GpuMixer,
    ffn: GpuFfn,
}
struct FullGpu {
    q_norm: Option<CudaSlice<f32>>,
    k_norm: Option<CudaSlice<f32>>,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    projection: Matrix,
    gated: bool,
}
struct DenseGpu {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}
struct DeltaGpu {
    qkv: Matrix,
    z: Matrix,
    alpha: Matrix,
    beta: Matrix,
    out: Matrix,
    conv: CudaSlice<f32>,
    a: CudaSlice<f32>,
    dt_bias: CudaSlice<f32>,
    norm: CudaSlice<f32>,
}
struct MoeGpu {
    router: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    shared: DenseGpu,
    shared_router: Matrix,
}
enum GpuMixer {
    Full(FullGpu),
    Delta(DeltaGpu),
}
enum GpuFfn {
    Dense(DenseGpu),
    Moe(MoeGpu),
}

struct CudaWorker {
    pub plan: MemoryPlan,
    pub index: usize,
    cfg: ModelConfig,
    hybrid: Option<HybridConfig>,
    max_ctx: usize,
    slots: usize,
    stream: Arc<CudaStream>,
    blas: BoundBlas,
    module: Arc<CudaModule>,
    embedding: Option<Matrix>,
    output: Option<Matrix>,
    output_norm: CudaSlice<f32>,
    layers: Vec<Layer>,
    rope: Rope,
    cache: Vec<LayerCache>,
    functions: Mutex<HashMap<String, CudaFunction>>,
    attention_scratch: Mutex<AttentionScratch>,
}

#[derive(Default)]
struct AttentionScratch {
    scores: Option<CudaSlice<f32>>,
    probs: Option<CudaSlice<f16>>,
    alpha: Option<CudaSlice<f32>>,
    heads: Option<CudaSlice<f32>>,
    maxima: Option<CudaSlice<f32>>,
    sums: Option<CudaSlice<f32>>,
    acc: Option<CudaSlice<f32>>,
}

impl AttentionScratch {
    fn planned_bytes(&self, rows: usize, tile: usize, group: usize, hd: usize) -> Result<usize> {
        let state_rows = product(&[rows, group])?;
        let state_elements = product(&[state_rows, hd])?;
        let scores = product(&[rows, tile])?;
        let mut bytes = product(&[scores.max(self.probs.as_ref().map_or(0, |b| b.len())), 2])?;
        for (buffer, needed) in [
            (&self.scores, scores),
            (&self.alpha, rows),
            (&self.heads, product(&[rows, hd])?),
            (&self.maxima, state_rows),
            (&self.sums, state_rows),
            (&self.acc, state_elements),
        ] {
            bytes = bytes
                .checked_add(product(&[
                    needed.max(buffer.as_ref().map_or(0, |b| b.len())),
                    4,
                ])?)
                .context("attention workspace size overflow")?;
        }
        Ok(bytes)
    }
    fn grow<T: cudarc::driver::DeviceRepr>(
        buffer: &mut Option<CudaSlice<T>>,
        stream: &Arc<CudaStream>,
        needed: usize,
    ) -> Result<()> {
        if buffer.as_ref().is_none_or(|buffer| buffer.len() < needed) {
            // Retire the old allocation before growing. All uses are enqueued on
            // this worker's stream and cudarc preserves stream/event lifetimes.
            drop(buffer.take());
            // SAFETY: attention overwrites each active element before reading it.
            *buffer = Some(unsafe { stream.alloc(needed)? });
        }
        Ok(())
    }
    fn bytes(&self) -> usize {
        [
            self.scores.as_ref(),
            self.alpha.as_ref(),
            self.heads.as_ref(),
            self.maxima.as_ref(),
            self.sums.as_ref(),
            self.acc.as_ref(),
        ]
        .into_iter()
        .flatten()
        .map(|buffer| buffer.len() * 4)
        .sum::<usize>()
            + self.probs.as_ref().map_or(0, |buffer| buffer.len() * 2)
    }
}

impl Drop for CudaWorker {
    fn drop(&mut self) {
        // The engine can exit without ever running inference on its thread.
        // Bind before cuBLAS and device buffers are destroyed on that thread.
        let _ = self.stream.context().bind_to_thread();
        let _ = self.stream.synchronize();
    }
}

fn dims(value: usize) -> Result<i32> {
    Ok(i32::try_from(value).context("CUDA matrix dimension exceeds i32")?)
}
fn count(value: usize) -> Result<u32> {
    Ok(u32::try_from(value).context("CUDA launch size exceeds u32")?)
}
fn grid(n: usize) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (count(n.div_ceil(256))?, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}
fn rows_grid(rows: usize) -> Result<LaunchConfig> {
    Ok(LaunchConfig {
        grid_dim: (count(rows)?, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    })
}

fn native_q8(t: &TensorInfo, mode: GpuWeightType) -> bool {
    mode != GpuWeightType::F16 && t.ty == quant::GGML_TYPE_Q8_0 && t.ne(0) % 32 == 0
}

fn native_weight(t: &TensorInfo, mode: GpuWeightType) -> bool {
    native_q8(t, mode)
        || (mode == GpuWeightType::Native
            && t.ne(0) % 256 == 0
            && matches!(
                t.ty,
                quant::GGML_TYPE_Q4_K | quant::GGML_TYPE_Q5_K | quant::GGML_TYPE_Q6_K
            ))
}

fn upload_matrix(
    model: &Model,
    stream: &Arc<CudaStream>,
    t: &TensorInfo,
    mode: GpuWeightType,
) -> Result<Matrix> {
    let rows = product(
        &t.dims
            .iter()
            .skip(1)
            .map(|&n| usize::try_from(n).context("tensor dimension overflow"))
            .collect::<Result<Vec<_>>>()?,
    )?;
    let cols = t.ne(0);
    let elements = rows.checked_mul(cols).context("tensor size overflow")?;
    let (be, bb) = quant::block_info(t.ty).context("unsupported CUDA input quantization")?;
    let src = model.gguf.data(t);
    ensure!(
        elements % be == 0 && src.len() == elements / be * bb,
        "invalid tensor {}",
        t.name
    );
    if native_q8(t, mode) {
        ensure!(
            src.chunks_exact(34)
                .all(|b| f16::from_bits(u16::from_le_bytes([b[0], b[1]])).is_finite()),
            "non-finite Q8 scale in {}",
            t.name
        );
        return Ok(Matrix {
            data: MatrixData::Q8(stream.clone_htod(src)?),
            rows,
            cols,
        });
    }
    if native_weight(t, mode) {
        let offsets: &[usize] = if t.ty == quant::GGML_TYPE_Q6_K {
            &[208]
        } else {
            &[0, 2]
        };
        ensure!(
            src.chunks_exact(bb)
                .all(|block| offsets
                    .iter()
                    .all(|&offset| f16::from_bits(u16::from_le_bytes([
                        block[offset],
                        block[offset + 1]
                    ]))
                    .is_finite())),
            "non-finite K-quant scale in {}",
            t.name
        );
        return Ok(Matrix {
            data: MatrixData::KQuant {
                data: stream.clone_htod(src)?,
                ty: t.ty,
            },
            rows,
            cols,
        });
    }
    let mut values = vec![f16::ZERO; elements];
    let mut block = vec![0.0; be];
    let dequant = kernels::dequant_fn();
    for (src, dst) in src.chunks_exact(bb).zip(values.chunks_exact_mut(be)) {
        dequant(t.ty, src, &mut block);
        for (out, &value) in dst.iter_mut().zip(&block) {
            *out = f16::from_f32(value);
        }
    }
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "{} contains values outside FP16 range",
        t.name
    );
    Ok(Matrix {
        data: MatrixData::F16(stream.clone_htod(&values)?),
        rows,
        cols,
    })
}

fn weight_memory(model: &Model, mode: GpuWeightType) -> Result<(usize, usize, usize)> {
    let mut names = HashSet::new();
    let mut bytes = 0usize;
    let mut host_scratch = 0;
    let mut gpu_scratch = 0;
    let mut add = |t: &TensorInfo| -> Result<()> {
        if names.insert(t.name.clone()) {
            let half = matrix_bytes(model, t, GpuWeightType::F16)?;
            let size = if native_weight(t, mode) {
                host_scratch = host_scratch.max(model.gguf.data(t).len());
                model.gguf.data(t).len()
            } else {
                host_scratch = host_scratch.max(
                    half.checked_add(model.gguf.data(t).len())
                        .context("upload working set overflow")?,
                );
                half
            };
            bytes = bytes.checked_add(size).context("weight size overflow")?;
        }
        Ok(())
    };
    add(&model.token_embd)?;
    if let Some(t) = &model.output {
        add(t)?;
    }
    for layer in 0..model.cfg.n_layers {
        for t in layer_matrices(model, layer) {
            add(t)?;
            if native_weight(t, mode) {
                gpu_scratch = gpu_scratch.max(product(&[t.ne(0), t.ne(1), 2])?);
            }
        }
    }
    Ok((bytes, host_scratch, gpu_scratch))
}

fn upload_block_matrix(
    model: &Model,
    stream: &Arc<CudaStream>,
    t: &TensorInfo,
    mode: GpuWeightType,
    plan: &MemoryPlan,
    executors: &[Arc<ParallelExecutor>],
) -> Result<Matrix> {
    if executors.is_empty() || (plan.gpu_split == GpuSplit::Expert && t.dims.len() != 3) {
        return upload_matrix(model, stream, t, mode);
    }
    let unit_rows = if t.dims.len() == 3 { t.ne(1) } else { 1 };
    let units = if t.dims.len() == 3 { t.ne(2) } else { t.ne(1) };
    let rows = product(&[units, unit_rows])?;
    ensure!(
        rows > 0 && t.byte_len % rows == 0,
        "invalid sharded matrix layout"
    );
    let row_bytes = t.byte_len / rows;
    let mut shards = Vec::new();
    for (i, executor) in executors.iter().enumerate() {
        let range = unit_range(&plan.row_split, units, i)?;
        if range.is_empty() {
            continue;
        }
        let first = product(&[range.start, unit_rows])?;
        let length = product(&[range.len(), unit_rows])?;
        let mut view = t.clone();
        view.dims = vec![t.ne(0) as u64, length as u64];
        view.file_offset = t
            .file_offset
            .checked_add(product(&[first, row_bytes])?)
            .context("shard offset overflow")?;
        view.byte_len = product(&[length, row_bytes])?;
        shards.push(MatrixShard {
            first_row: first,
            matrix: upload_matrix(model, &executor.worker.stream, &view, mode)?,
            executor: executor.clone(),
        });
    }
    Ok(Matrix {
        data: MatrixData::Sharded(shards),
        rows,
        cols: t.ne(0),
    })
}

fn upload_hybrid(
    model: &Model,
    stream: &Arc<CudaStream>,
    layer: &HybridLayer,
    mode: GpuWeightType,
    plan: &MemoryPlan,
    executors: &[Arc<ParallelExecutor>],
) -> Result<Layer> {
    let matrix = |t: &TensorInfo| upload_block_matrix(model, stream, t, mode, plan, executors);
    let mixer = match &layer.mixer {
        Mixer::Full(a) => GpuMixer::Full(FullGpu {
            q: matrix(&a.q)?,
            k: matrix(&a.k)?,
            v: matrix(&a.v)?,
            projection: matrix(&a.out)?,
            q_norm: Some(stream.clone_htod(&a.q_norm)?),
            k_norm: Some(stream.clone_htod(&a.k_norm)?),
            gated: true,
        }),
        Mixer::Delta(d) => GpuMixer::Delta(DeltaGpu {
            qkv: matrix(&d.qkv)?,
            z: matrix(&d.z)?,
            alpha: matrix(&d.alpha)?,
            beta: matrix(&d.beta)?,
            out: matrix(&d.out)?,
            conv: stream.clone_htod(&d.conv)?,
            a: stream.clone_htod(&d.a)?,
            dt_bias: stream.clone_htod(&d.dt_bias)?,
            norm: stream.clone_htod(&d.norm)?,
        }),
    };
    let ffn = match &layer.ffn {
        FeedForward::Dense(d) => GpuFfn::Dense(DenseGpu {
            gate: matrix(&d.gate)?,
            up: matrix(&d.up)?,
            down: matrix(&d.down)?,
        }),
        FeedForward::Moe(m) => {
            let shared_router = Matrix {
                data: MatrixData::F16(
                    stream.clone_htod(
                        &m.shared_router
                            .iter()
                            .map(|&v| f16::from_f32(v))
                            .collect::<Vec<_>>(),
                    )?,
                ),
                rows: 1,
                cols: m.shared_router.len(),
            };
            GpuFfn::Moe(MoeGpu {
                router: matrix(&m.router)?,
                gate: matrix(&m.gate)?,
                up: matrix(&m.up)?,
                down: matrix(&m.down)?,
                shared: DenseGpu {
                    gate: matrix(&m.shared_gate)?,
                    up: matrix(&m.shared_up)?,
                    down: matrix(&m.shared_down)?,
                },
                shared_router,
            })
        }
    };
    Ok(Layer {
        attn_norm: stream.clone_htod(&layer.attn_norm)?,
        ffn_norm: stream.clone_htod(&layer.ffn_norm)?,
        mixer,
        ffn,
    })
}

fn matrix_bytes(model: &Model, t: &TensorInfo, mode: GpuWeightType) -> Result<usize> {
    if native_weight(t, mode) {
        Ok(model.gguf.data(t).len())
    } else {
        let elements = product(
            &t.dims
                .iter()
                .map(|&n| usize::try_from(n).context("tensor dimension overflow"))
                .collect::<Result<Vec<_>>>()?,
        )?;
        product(&[elements, 2])
    }
}

fn layer_matrices(model: &Model, layer: usize) -> Vec<&TensorInfo> {
    if let Some(hybrid) = &model.hybrid {
        hybrid.layers[layer].matrices()
    } else {
        let l = &model.layers[layer];
        vec![
            &l.attn_q,
            &l.attn_k,
            &l.attn_v,
            &l.attn_output,
            &l.ffn_gate,
            &l.ffn_up,
            &l.ffn_down,
        ]
    }
}

fn prepare(
    model: &Model,
    index: usize,
    slots: usize,
) -> Result<(Vec<Arc<CudaContext>>, MemoryPlan)> {
    ensure!(slots > 0, "CUDA requires at least one slot");
    let moe = model.hybrid.as_ref().is_some_and(|h| h.cfg.experts > 0);
    ensure!(
        model.context_options.gpu_split != GpuSplit::Expert || moe,
        "expert splitting requires an MoE model"
    );
    if let Some(h) = &model.hybrid {
        ensure!(
            h.cfg.key_dim <= 256 && h.cfg.value_dim <= 256,
            "CUDA DeltaNet supports key/value head dimensions up to 256"
        );
    }
    ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        "CUDA driver library is unavailable"
    );
    ensure!(
        unsafe { sys::is_culib_present() },
        "cuBLAS is unavailable; install CUDA 12 cuBLAS or select --backend cpu"
    );
    let mut selected = crate::backend::select_devices(
        &devices()?,
        model.context_options.gpu_devices.as_deref(),
        index,
    )?;
    ensure!(
        model.context_options.gpu_layers == crate::options::GpuLayers::default()
            || selected.len() == 1,
        "--gpu-layers auto/N requires exactly one GPU"
    );
    let mut contexts = Vec::with_capacity(selected.len());
    for device in &mut selected {
        let ctx = CudaContext::new(device.index)
            .with_context(|| format!("cannot initialize CUDA device {}", device.index))?;
        ctx.synchronize()?;
        device.free_bytes = ctx.mem_get_info()?.0;
        contexts.push(ctx);
    }
    let available_ram = MemoryPlan::available_ram();
    let modes = if model.context_options.gpu_weight_type == GpuWeightType::Auto {
        vec![GpuWeightType::F16, GpuWeightType::Native]
    } else {
        vec![model.context_options.gpu_weight_type]
    };
    let mut best: Option<MemoryPlan> = None;
    let mut last_error = None;
    for mode in modes {
        let (_, host_scratch, gpu_scratch) = weight_memory(model, mode)?;
        let mut options = model.context_options.clone();
        options.gpu_weight_type = mode;
        let (workspace, staging) = workspace_bytes(
            &model.planning_config()?,
            slots,
            options.attention_block_size.min(model.max_ctx),
            true,
            gpu_scratch,
        )?;
        // Uploaded weights are no longer read on the CPU. Their mmap pages are
        // reclaimable; reserve a bounded file window plus upload scratch.
        let host_base = [
            model.gguf.mmap.len().min(RESERVE),
            host_scratch,
            RESERVE,
            staging,
            crate::memory::generation_workspace(&model.cfg, slots)?,
        ]
        .into_iter()
        .try_fold(0usize, |a, b| {
            a.checked_add(b).context("host memory size overflow")
        })?;
        let mut host_layer_weights = Vec::with_capacity(model.cfg.n_layers);
        let layers = (0..model.cfg.n_layers)
            .map(|li| {
                let weights = layer_matrices(model, li)
                    .into_iter()
                    .try_fold(0usize, |a, t| {
                        a.checked_add(matrix_bytes(model, t, mode)?)
                            .context("layer size overflow")
                    })?;
                let vectors = if let Some(h) = &model.hybrid {
                    h.layers[li].vector_elements()
                } else {
                    let l = &model.layers[li];
                    l.attn_norm.len() + l.attn_q_norm.len() + l.attn_k_norm.len() + l.ffn_norm.len()
                };
                let norms = product(&[vectors, 4])?;
                let host_weights =
                    layer_matrices(model, li)
                        .into_iter()
                        .try_fold(norms, |bytes, tensor| {
                            bytes
                                .checked_add(model.gguf.data(tensor).len())
                                .context("CPU layer size overflow")
                        })?;
                host_layer_weights.push(host_weights);
                let recurrent = model.hybrid.as_ref().is_some_and(|h| h.cfg.recurrent[li]);
                Ok(LayerMemory {
                    weights: weights.checked_add(norms).context("layer size overflow")?,
                    kv: if recurrent {
                        0
                    } else {
                        kv_layer_bytes(
                            &model.cfg,
                            model.max_ctx,
                            slots,
                            options.kv_cache_type.resolved(true),
                        )?
                    },
                    persistent: if recurrent {
                        product(&[model.hybrid.as_ref().unwrap().cfg.state_bytes()?, slots, 3])?
                    } else {
                        0
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let input = PlacementInput {
            layers: &layers,
            devices: &selected,
            options: &options,
            context: model.max_ctx,
            slots,
            embedding: matrix_bytes(model, &model.token_embd, mode)?,
            output: matrix_bytes(
                model,
                model.output.as_ref().unwrap_or(&model.token_embd),
                mode,
            )?,
            tied_output: model.output.is_none(),
            workspace,
            host_base,
            available_ram,
        };
        let split_modes = if selected.len() == 1 || !options.gpu_layer_split.is_empty() {
            vec![GpuSplit::Layer]
        } else {
            match options.gpu_split {
                GpuSplit::Auto if moe => {
                    vec![GpuSplit::Expert, GpuSplit::Layer, GpuSplit::Tensor]
                }
                GpuSplit::Auto => vec![GpuSplit::Layer, GpuSplit::Tensor],
                mode => vec![mode],
            }
        };
        let mut candidate = None;
        for split in split_modes {
            let attempt = if split == GpuSplit::Layer {
                if options.gpu_layers == crate::options::GpuLayers::default() {
                    input.build()
                } else {
                    let (host_workspace, _) = workspace_bytes(
                        &model.planning_config()?,
                        slots,
                        options.attention_block_size.min(model.max_ctx).min(4096),
                        false,
                        0,
                    )?;
                    input.build_mixed(
                        &host_layer_weights,
                        model.gguf.data(&model.token_embd).len(),
                        host_workspace,
                    )
                }
            } else {
                ensure!(
                    split != GpuSplit::Expert || moe,
                    "expert splitting requires an MoE model"
                );
                let matrices = (0..model.cfg.n_layers)
                    .flat_map(|l| layer_matrices(model, l))
                    .filter(|t| split == GpuSplit::Tensor || t.dims.len() == 3)
                    .map(|t| {
                        let units = if t.dims.len() == 3 { t.ne(2) } else { t.ne(1) };
                        Ok(ShardMemory {
                            units,
                            unit_bytes: matrix_bytes(model, t, mode)? / units,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                parallel_plan(&input, &matrices, split)
            };
            match attempt {
                Ok(plan) => {
                    candidate = Some(plan);
                    break;
                }
                Err(error) => last_error = Some(error),
            }
        }
        match candidate {
            Some(plan) => {
                if best.as_ref().is_none_or(|old| {
                    (plan.cpu_layers, plan.ram_kv_layers) < (old.cpu_layers, old.ram_kv_layers)
                }) {
                    best = Some(plan);
                }
                if best
                    .as_ref()
                    .is_some_and(|p| p.cpu_layers == 0 && p.ram_kv_layers == 0)
                {
                    break;
                }
            }
            None => {}
        }
    }
    let plan =
        best.ok_or_else(|| last_error.unwrap_or_else(|| anyhow::anyhow!("no CUDA memory plan")))?;
    Ok((contexts, plan))
}

pub fn estimate(model: &Model, index: usize, slots: usize) -> Result<MemoryPlan> {
    Ok(prepare(model, index, slots)?.1)
}

struct TransferLink {
    peer: bool,
    host: Option<PinnedHostSlice<f16>>,
}

fn parallel_executors(
    model: &Model,
    contexts: &[Arc<CudaContext>],
    plan: &MemoryPlan,
    slots: usize,
) -> Result<Vec<Arc<ParallelExecutor>>> {
    let mut workers = Vec::new();
    for (i, ctx) in contexts.iter().enumerate() {
        let stream = ctx.new_stream()?;
        let blas = BoundBlas::new(stream.clone())?;
        workers.push(CudaWorker {
            plan: plan.clone(),
            index: plan.devices[i].index,
            cfg: model.cfg.clone(),
            hybrid: model.hybrid.as_ref().map(|h| h.cfg.clone()),
            max_ctx: model.max_ctx,
            slots,
            blas,
            module: ctx.load_module(Ptx::from_src(PTX))?,
            functions: Mutex::new(HashMap::new()),
            attention_scratch: Mutex::new(AttentionScratch::default()),
            embedding: None,
            output: None,
            output_norm: stream.null()?,
            layers: Vec::new(),
            rope: model.rope.clone(),
            cache: Vec::new(),
            stream,
        });
    }
    let mut links = Vec::new();
    for worker in &workers {
        links.push((
            TransferLink::new(&workers[0], worker, model.context_options.gpu_transfer)?,
            TransferLink::new(worker, &workers[0], model.context_options.gpu_transfer)?,
        ));
    }
    workers
        .into_iter()
        .zip(links)
        .map(|(worker, (input, output))| {
            let input_stream = worker.stream.context().new_stream()?;
            Ok(Arc::new(ParallelExecutor {
                worker,
                input_stream,
                input: Mutex::new(input),
                output: Mutex::new(output),
            }))
        })
        .collect()
}

impl TransferLink {
    fn new(source: &CudaWorker, destination: &CudaWorker, mode: GpuTransfer) -> Result<Self> {
        use cudarc::driver::sys as driver;
        let src = source.stream.context();
        let dst = destination.stream.context();
        let mut peer = mode == GpuTransfer::Auto && src.cu_ctx() == dst.cu_ctx();
        if mode == GpuTransfer::Auto && !peer {
            let mut accessible = 0;
            // SAFETY: contexts are alive and ordinals were validated by CUDA.
            unsafe {
                driver::cuDeviceCanAccessPeer(&mut accessible, dst.cu_device(), src.cu_device())
                    .result()?;
            }
            if accessible != 0 {
                dst.bind_to_thread()?;
                let result = unsafe { driver::cuCtxEnablePeerAccess(src.cu_ctx(), 0) };
                peer = matches!(
                    result,
                    driver::CUresult::CUDA_SUCCESS
                        | driver::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED
                );
                if !peer {
                    eprintln!(
                        "CUDA peer access {} -> {} unavailable ({result:?}); using host staging",
                        source.index, destination.index
                    );
                }
            }
        }
        eprintln!(
            "CUDA transfer {} -> {}: {}",
            source.index,
            destination.index,
            if peer {
                "peer-to-peer"
            } else {
                "pinned host staging"
            }
        );
        Ok(Self { peer, host: None })
    }

    fn copy(
        &mut self,
        source: &CudaSlice<f16>,
        destination: &Arc<CudaStream>,
    ) -> Result<CudaSlice<f16>> {
        if self.peer {
            let copied = destination.clone_dtod(source)?;
            // Keep the source allocation alive until the destination copy has
            // completed. A cross-context wait also orders its deferred free.
            source.stream().wait(&destination.record_event(None)?)?;
            return Ok(copied);
        }
        if self.host.as_ref().is_none_or(|h| h.len() < source.len()) {
            product(&[source.len(), 2])?;
            // SAFETY: initialize the whole allocation before making host views.
            let mut host: PinnedHostSlice<f16> = unsafe {
                source
                    .stream()
                    .context()
                    .alloc_pinned_with_flags(
                        source.len(),
                        cudarc::driver::sys::CU_MEMHOSTALLOC_PORTABLE,
                    )
                    .context("allocate pinned cross-device staging")?
            };
            unsafe {
                host.as_mut_ptr()?.write_bytes(0, source.len());
            }
            self.host = Some(host);
        }
        let host = self
            .host
            .as_mut()
            .context("missing transfer staging buffer")?;
        // cudarc sizes DtoH from the destination view, so restrict a reused
        // prefill buffer to the current (possibly single-token) decode batch.
        source
            .stream()
            .memcpy_dtoh(source, &mut host.as_mut_slice()?[..source.len()])
            .context("copy device activation to pinned host")?;
        source
            .stream()
            .synchronize()
            .context("synchronize host staging source")?;
        // Use a plain host view for HtoD: the pinned buffer's tracking event
        // belongs to the source context and must not be recorded on the target.
        Ok(destination
            .clone_htod(&host.as_slice()?[..source.len()])
            .context("copy pinned activation to destination")?)
    }
}

/// One model distributed over ordered, contiguous layer ranges on N GPUs.
pub struct CudaModel {
    pub plan: MemoryPlan,
    pub name: String,
    workers: Vec<CudaWorker>,
    links: Vec<TransferLink>,
    executors: Vec<Arc<ParallelExecutor>>,
}

impl CudaModel {
    pub fn checkpoint_turn_recurrent(&mut self, slot: usize) -> Result<()> {
        for worker in &mut self.workers {
            worker.recurrent_state_op(slot, RecurrentAction::TurnCheckpoint)?;
        }
        Ok(())
    }
    pub fn restore_turn_recurrent(&mut self, slot: usize) -> Result<()> {
        for worker in &mut self.workers {
            worker.recurrent_state_op(slot, RecurrentAction::TurnRestore)?;
        }
        Ok(())
    }
    pub fn checkpoint_recurrent(&mut self, slot: usize) -> Result<()> {
        for worker in &mut self.workers {
            worker.recurrent_state_op(slot, RecurrentAction::Checkpoint)?;
        }
        Ok(())
    }
    pub fn restore_recurrent(&mut self, slot: usize, reset: bool) -> Result<()> {
        for worker in &mut self.workers {
            worker.recurrent_state_op(
                slot,
                if reset {
                    RecurrentAction::Reset
                } else {
                    RecurrentAction::Restore
                },
            )?;
        }
        Ok(())
    }
    pub fn new(model: &Model, index: usize, slots: usize) -> Result<Self> {
        let (contexts, plan) = prepare(model, index, slots)?;
        plan.report();
        let executors = if matches!(plan.gpu_split, GpuSplit::Tensor | GpuSplit::Expert) {
            parallel_executors(model, &contexts, &plan, slots)?
        } else {
            Vec::new()
        };
        let workers = if executors.is_empty() {
            contexts
                .into_iter()
                .zip(&plan.devices)
                .map(|(ctx, p)| CudaWorker::load(model, ctx, p, &plan, slots))
                .collect::<Result<Vec<_>>>()?
        } else {
            vec![CudaWorker::load_parallel(
                model,
                contexts[0].clone(),
                &plan.devices[0],
                &plan,
                slots,
                &executors,
            )?]
        };
        let links = workers
            .windows(2)
            .map(|pair| TransferLink::new(&pair[0], &pair[1], model.context_options.gpu_transfer))
            .collect::<Result<Vec<_>>>()?;
        let name = plan
            .devices
            .iter()
            .map(|w| format!("{}: {}", w.index, w.name))
            .collect::<Vec<_>>()
            .join(", ");
        for worker in &workers {
            worker.stream.context().check_err().with_context(|| {
                format!(
                    "deferred CUDA initialization error on device {}",
                    worker.index
                )
            })?;
        }
        for executor in &executors {
            executor
                .worker
                .stream
                .context()
                .check_err()
                .with_context(|| {
                    format!(
                        "deferred CUDA initialization error on device {}",
                        executor.worker.index
                    )
                })?;
        }
        Ok(Self {
            plan,
            name,
            workers,
            links,
            executors,
        })
    }

    pub fn forward(
        &mut self,
        groups: &[ForwardGroup],
        want: &[bool],
    ) -> Result<Vec<Option<Vec<f32>>>> {
        self.forward_with_input(groups, want, None)
    }

    pub(crate) fn forward_with_input(
        &mut self,
        groups: &[ForwardGroup],
        want: &[bool],
        input: Option<&[Vec<f32>]>,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        ensure!(
            groups.len() == want.len(),
            "CUDA groups/logits length mismatch"
        );
        if groups.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(
            groups.iter().all(|g| !g.tokens.is_empty()),
            "empty CUDA token group"
        );
        ensure!(
            input.is_some() == (self.plan.cpu_layers > 0),
            "CPU/GPU activation boundary mismatch"
        );
        let mut hidden: Option<CudaSlice<f16>> = None;
        if let Some(input) = input {
            let rows = groups.iter().try_fold(0usize, |n, g| {
                n.checked_add(g.tokens.len()).context("batch size overflow")
            })?;
            let width = self.workers[0].cfg.hidden_size;
            ensure!(
                input.len() == rows && input.iter().all(|row| row.len() == width),
                "invalid CPU activation shape"
            );
            product(&[rows, width, 2])?;
            let values: Vec<_> = input.iter().flatten().map(|&v| f16::from_f32(v)).collect();
            ensure!(
                values.iter().all(|v| v.is_finite()),
                "CPU activations exceed FP16 range"
            );
            hidden = Some(self.workers[0].stream.clone_htod(&values)?);
        }
        let mut output = Vec::new();
        let last = self.workers.len() - 1;
        for i in 0..self.workers.len() {
            let input = if let Some(previous) = hidden.take() {
                if i == 0 {
                    Some(previous)
                } else {
                    Some(
                        self.links[i - 1]
                            .copy(&previous, &self.workers[i].stream)
                            .with_context(|| format!("transfer into CUDA stage {i}"))?,
                    )
                }
            } else {
                None
            };
            let (next, result) = self.workers[i]
                .forward(groups, want, input, i == last)
                .with_context(|| format!("forward CUDA stage {i}"))?;
            hidden = Some(next);
            output = result;
        }
        for worker in &self.workers {
            worker
                .stream
                .context()
                .check_err()
                .with_context(|| format!("deferred CUDA error on device {}", worker.index))?;
        }
        for executor in &self.executors {
            executor
                .worker
                .stream
                .context()
                .check_err()
                .with_context(|| {
                    format!("deferred CUDA error on device {}", executor.worker.index)
                })?;
        }
        Ok(output)
    }
}

impl Drop for CudaModel {
    fn drop(&mut self) {
        for worker in &self.workers {
            let _ = worker.stream.synchronize();
        }
        for executor in &self.executors {
            let _ = executor.worker.stream.synchronize();
            let _ = executor.input_stream.synchronize();
        }
    }
}

impl CudaWorker {
    fn recurrent_state_op(&mut self, slot: usize, operation: RecurrentAction) -> Result<()> {
        ensure!(slot < self.slots, "recurrent slot out of range");
        for cache in &mut self.cache {
            if let LayerCache::Delta {
                conv,
                matrix,
                saved_conv,
                saved_matrix,
                turn_conv,
                turn_matrix,
            } = cache
            {
                for (current, saved, turn) in [
                    (conv, saved_conv, turn_conv),
                    (matrix, saved_matrix, turn_matrix),
                ] {
                    let width = current.len() / self.slots;
                    let range = slot * width..(slot + 1) * width;
                    match operation {
                        RecurrentAction::Checkpoint => self.stream.memcpy_dtod(
                            &current.slice(range.clone()),
                            &mut saved.slice_mut(range),
                        )?,
                        RecurrentAction::Restore => self.stream.memcpy_dtod(
                            &saved.slice(range.clone()),
                            &mut current.slice_mut(range),
                        )?,
                        RecurrentAction::TurnCheckpoint => self.stream.memcpy_dtod(
                            &current.slice(range.clone()),
                            &mut turn.slice_mut(range),
                        )?,
                        RecurrentAction::TurnRestore => self.stream.memcpy_dtod(
                            &turn.slice(range.clone()),
                            &mut current.slice_mut(range),
                        )?,
                        RecurrentAction::Reset => {
                            self.stream.memset_zeros(&mut current.slice_mut(range))?
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn load(
        model: &Model,
        ctx: Arc<CudaContext>,
        placement: &DeviceMemoryPlan,
        plan: &MemoryPlan,
        slots: usize,
    ) -> Result<Self> {
        Self::load_parallel(model, ctx, placement, plan, slots, &[])
    }

    fn load_parallel(
        model: &Model,
        ctx: Arc<CudaContext>,
        placement: &DeviceMemoryPlan,
        plan: &MemoryPlan,
        slots: usize,
        executors: &[Arc<ParallelExecutor>],
    ) -> Result<Self> {
        let index = placement.index;
        let mode = plan.gpu_weight_type;
        let name = ctx.name()?;
        eprintln!(
            "CUDA {index}: {name}; weights={:?}, KV={:?}; FP32 reductions; VRAM budget {}",
            mode,
            plan.kv_type,
            human_bytes(placement.required_bytes as u64)
        );
        let stream = ctx.default_stream();
        let blas = BoundBlas::new(stream.clone())?;
        // Default math works on Pascal and permits Tensor Cores on newer GPUs.
        let module = ctx.load_module(Ptx::from_src(PTX))?;
        let first = placement.layer_start == 0;
        let last = placement.layer_end == model.cfg.n_layers;
        let embedding = if first {
            Some(upload_matrix(model, &stream, &model.token_embd, mode)?)
        } else {
            None
        };
        let output = if last && (!first || model.output.is_some()) {
            Some(upload_matrix(
                model,
                &stream,
                model.output.as_ref().unwrap_or(&model.token_embd),
                mode,
            )?)
        } else {
            None
        };
        let range = placement.layer_start..placement.layer_end;
        let mut layers = Vec::with_capacity(range.len());
        for li in range.clone() {
            layers.push(if let Some(h) = &model.hybrid {
                upload_hybrid(model, &stream, &h.layers[li], mode, plan, executors)?
            } else {
                let l = &model.layers[li];
                let matrix =
                    |t: &TensorInfo| upload_block_matrix(model, &stream, t, mode, plan, executors);
                Layer {
                    attn_norm: stream.clone_htod(&l.attn_norm)?,
                    ffn_norm: stream.clone_htod(&l.ffn_norm)?,
                    mixer: GpuMixer::Full(FullGpu {
                        q_norm: (!l.attn_q_norm.is_empty())
                            .then(|| stream.clone_htod(&l.attn_q_norm))
                            .transpose()?,
                        k_norm: (!l.attn_k_norm.is_empty())
                            .then(|| stream.clone_htod(&l.attn_k_norm))
                            .transpose()?,
                        q: matrix(&l.attn_q)?,
                        k: matrix(&l.attn_k)?,
                        v: matrix(&l.attn_v)?,
                        projection: matrix(&l.attn_output)?,
                        gated: false,
                    }),
                    ffn: GpuFfn::Dense(DenseGpu {
                        gate: matrix(&l.ffn_gate)?,
                        up: matrix(&l.ffn_up)?,
                        down: matrix(&l.ffn_down)?,
                    }),
                }
            });
            if executors.is_empty() {
                eprintln!(
                    "  CUDA {index} weights: layer {}/{}",
                    li + 1,
                    model.cfg.n_layers
                );
            } else {
                eprintln!(
                    "  {:?} weights: layer {}/{} across {} GPUs",
                    plan.gpu_split,
                    li + 1,
                    model.cfg.n_layers,
                    executors.len()
                );
            }
        }
        let cache_rows = product(&[slots, model.cfg.n_kv_heads, model.max_ctx])?;
        let mut cache = Vec::with_capacity(range.len());
        for layer in 0..range.len() {
            cache.push(
                if model
                    .hybrid
                    .as_ref()
                    .is_some_and(|h| h.cfg.recurrent[placement.layer_start + layer])
                {
                    let h = &model.hybrid.as_ref().unwrap().cfg;
                    let conv = product(&[slots, h.conv_width(), h.kernel - 1])?;
                    let matrix = product(&[slots, h.value_heads, h.key_dim, h.value_dim])?;
                    LayerCache::Delta {
                        conv: stream.alloc_zeros(conv)?,
                        matrix: stream.alloc_zeros(matrix)?,
                        saved_conv: stream.alloc_zeros(conv)?,
                        saved_matrix: stream.alloc_zeros(matrix)?,
                        turn_conv: stream.alloc_zeros(conv)?,
                        turn_matrix: stream.alloc_zeros(matrix)?,
                    }
                } else if !placement.kv_on_gpu[layer] {
                    LayerCache::Ram(HostKv::new(cache_rows, model.cfg.head_dim, plan.kv_type)?)
                } else if plan.kv_type == KvType::Q8 {
                    let bytes = product(&[
                        cache_rows,
                        plan.kv_type.row_bytes(model.cfg.head_dim).unwrap(),
                    ])?;
                    LayerCache::Q8 {
                        k: stream.alloc_zeros(bytes)?,
                        v: stream.alloc_zeros(bytes)?,
                    }
                } else {
                    let elements = product(&[cache_rows, model.cfg.head_dim])?;
                    LayerCache::F16 {
                        k: stream.alloc_zeros(elements)?,
                        v: stream.alloc_zeros(elements)?,
                    }
                },
            );
        }
        let result = Self {
            index,
            cfg: model.cfg.clone(),
            hybrid: model.hybrid.as_ref().map(|h| h.cfg.clone()),
            max_ctx: model.max_ctx,
            slots,
            embedding,
            output,
            output_norm: stream.clone_htod(if last { &model.output_norm[..] } else { &[] })?,
            layers,
            rope: model.rope.clone(),
            cache,
            plan: plan.clone(),
            stream,
            blas,
            module,
            functions: Mutex::new(HashMap::new()),
            attention_scratch: Mutex::new(AttentionScratch::default()),
        };
        result.stream.synchronize()?;
        Ok(result)
    }

    fn dense_ffn(&self, w: &DenseGpu, x: &CudaSlice<f16>, batch: usize) -> Result<CudaSlice<f16>> {
        let mut gate = self.linear(&w.gate, x, batch)?;
        let up = self.linear(&w.up, x, batch)?;
        self.elementwise("silu_mul", &mut gate, &up)?;
        self.linear(&w.down, &gate, batch)
    }

    fn query_gate(
        &self,
        x: &CudaSlice<f16>,
        batch: usize,
    ) -> Result<(CudaSlice<f16>, CudaSlice<f16>)> {
        let n = count(product(&[batch, self.cfg.q_dim])?)?;
        ensure!(x.len() == n as usize * 2, "invalid gated query shape");
        // SAFETY: split_query_gate writes both complete n-element outputs.
        let mut q = unsafe { self.stream.alloc(n as usize)? };
        let mut gate = unsafe { self.stream.alloc(n as usize)? };
        let f = self.function("split_query_gate")?;
        let hd = count(self.cfg.head_dim)?;
        let width = count(self.cfg.q_dim)?;
        // SAFETY: the source interleaves one query and gate per full head.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(x)
                .arg(&mut q)
                .arg(&mut gate)
                .arg(&hd)
                .arg(&width)
                .arg(&n)
                .launch(grid(n as usize)?)?;
        }
        Ok((q, gate))
    }

    fn moe(&self, m: &MoeGpu, x: &CudaSlice<f16>, batch: usize) -> Result<CudaSlice<f16>> {
        let cfg = self.hybrid.as_ref().context("missing MoE configuration")?;
        let scores = self.linear(&m.router, x, batch)?;
        let scores = self.stream.clone_dtoh(&scores)?;
        let mut groups = vec![Vec::new(); cfg.experts];
        for (token, row) in scores.chunks_exact(cfg.experts).enumerate() {
            for (expert, weight) in route(
                &row.iter().map(|x| x.to_f32()).collect::<Vec<_>>(),
                cfg.top_k,
            )? {
                groups[expert].push((token, weight));
            }
        }
        if matches!(&m.gate.data, MatrixData::Sharded(_)) {
            return self.parallel_moe(m, x, groups, batch);
        }
        let mut acc = self
            .stream
            .alloc_zeros::<f32>(product(&[batch, self.cfg.hidden_size])?)?;
        let scatter = self.function("moe_scatter_add")?;
        let width = count(self.cfg.hidden_size)?;
        for (expert, selected) in groups.into_iter().enumerate() {
            if selected.is_empty() {
                continue;
            }
            let ids = selected
                .iter()
                .map(|&(token, _)| count(token))
                .collect::<Result<Vec<_>>>()?;
            let rows = ids.len();
            let input = self.gather(x, &ids, self.cfg.hidden_size)?;
            let mut gate = self.linear_rows(
                &m.gate,
                expert * cfg.expert_ffn,
                cfg.expert_ffn,
                &input,
                rows,
            )?;
            let up =
                self.linear_rows(&m.up, expert * cfg.expert_ffn, cfg.expert_ffn, &input, rows)?;
            self.elementwise("silu_mul", &mut gate, &up)?;
            let result = self.linear_rows(
                &m.down,
                expert * self.cfg.hidden_size,
                self.cfg.hidden_size,
                &gate,
                rows,
            )?;
            let ids = self.stream.clone_htod(&ids)?;
            let weights = self
                .stream
                .clone_htod(&selected.iter().map(|&(_, w)| w).collect::<Vec<_>>())?;
            let n = count(result.len())?;
            // SAFETY: ids are unique within an expert batch; launches serialize
            // experts on this stream, so every accumulation element has one writer.
            unsafe {
                self.stream
                    .launch_builder(&scatter)
                    .arg(&result)
                    .arg(&ids)
                    .arg(&weights)
                    .arg(&mut acc)
                    .arg(&width)
                    .arg(&n)
                    .launch(grid(n as usize)?)?;
            }
        }
        let shared = self.dense_ffn(&m.shared, x, batch)?;
        let gate = self.linear(&m.shared_router, x, batch)?;
        self.finish_moe(&acc, &shared, &gate)
    }

    fn finish_moe(
        &self,
        acc: &CudaSlice<f32>,
        shared: &CudaSlice<f16>,
        gate: &CudaSlice<f16>,
    ) -> Result<CudaSlice<f16>> {
        let width = count(self.cfg.hidden_size)?;
        let mut result = self.stream.alloc_zeros(shared.len())?;
        let n = count(shared.len())?;
        let f = self.function("moe_finish")?;
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(acc)
                .arg(shared)
                .arg(gate)
                .arg(&mut result)
                .arg(&width)
                .arg(&n)
                .launch(grid(n as usize)?)?;
        }
        Ok(result)
    }

    fn parallel_moe(
        &self,
        m: &MoeGpu,
        x: &CudaSlice<f16>,
        groups: Vec<Vec<(usize, f32)>>,
        batch: usize,
    ) -> Result<CudaSlice<f16>> {
        fn shard(matrix: &Matrix, start: usize, rows: usize) -> Result<&MatrixShard> {
            let MatrixData::Sharded(shards) = &matrix.data else {
                anyhow::bail!("expected distributed experts")
            };
            shards
                .iter()
                .find(|s| start >= s.first_row && start + rows <= s.first_row + s.matrix.rows)
                .context("expert spans multiple shards")
        }
        let cfg = self.hybrid.as_ref().context("missing MoE configuration")?;
        let mut jobs = Vec::new();
        for (expert, selected) in groups.into_iter().enumerate() {
            if selected.is_empty() {
                continue;
            }
            let first = expert * cfg.expert_ffn;
            let output_first = expert * self.cfg.hidden_size;
            let g = shard(&m.gate, first, cfg.expert_ffn)?;
            let u = shard(&m.up, first, cfg.expert_ffn)?;
            let d = shard(&m.down, output_first, self.cfg.hidden_size)?;
            ensure!(
                Arc::ptr_eq(&g.executor, &u.executor) && Arc::ptr_eq(&g.executor, &d.executor),
                "expert matrices must be colocated"
            );
            let executor = &g.executor;
            let ids = selected
                .iter()
                .map(|&(id, _)| count(id))
                .collect::<Result<Vec<_>>>()?;
            let rows = ids.len();
            let packed = self.gather(x, &ids, self.cfg.hidden_size)?;
            let input = executor
                .input
                .lock()
                .map_err(|_| anyhow::anyhow!("GPU transfer lock poisoned"))?
                .copy(&packed, &executor.input_stream)?;
            let mut gate = executor.worker.linear_rows(
                &g.matrix,
                first - g.first_row,
                cfg.expert_ffn,
                &input,
                rows,
            )?;
            let up = executor.worker.linear_rows(
                &u.matrix,
                first - u.first_row,
                cfg.expert_ffn,
                &input,
                rows,
            )?;
            executor.worker.elementwise("silu_mul", &mut gate, &up)?;
            let result = executor.worker.linear_rows(
                &d.matrix,
                output_first - d.first_row,
                self.cfg.hidden_size,
                &gate,
                rows,
            )?;
            jobs.push((
                executor.clone(),
                input,
                result,
                ids,
                selected.into_iter().map(|(_, w)| w).collect::<Vec<_>>(),
            ));
        }
        // In expert mode the shared path runs on the primary GPU while the
        // routed experts execute on independent device/compute streams.
        let shared = self.dense_ffn(&m.shared, x, batch)?;
        let gate = self.linear(&m.shared_router, x, batch)?;
        let mut acc = self
            .stream
            .alloc_zeros::<f32>(product(&[batch, self.cfg.hidden_size])?)?;
        let scatter = self.function("moe_scatter_add")?;
        let width = count(self.cfg.hidden_size)?;
        for (executor, _input, result, ids, weights) in jobs {
            let result = executor
                .output
                .lock()
                .map_err(|_| anyhow::anyhow!("GPU transfer lock poisoned"))?
                .copy(&result, &self.stream)?;
            let ids = self.stream.clone_htod(&ids)?;
            let weights = self.stream.clone_htod(&weights)?;
            let n = count(result.len())?;
            unsafe {
                self.stream
                    .launch_builder(&scatter)
                    .arg(&result)
                    .arg(&ids)
                    .arg(&weights)
                    .arg(&mut acc)
                    .arg(&width)
                    .arg(&n)
                    .launch(grid(n as usize)?)?;
            }
        }
        self.finish_moe(&acc, &shared, &gate)
    }

    fn delta(
        &self,
        w: &DeltaGpu,
        cache: &mut LayerCache,
        x: &CudaSlice<f16>,
        groups: &[ForwardGroup],
        batch: usize,
    ) -> Result<CudaSlice<f16>> {
        let c = self
            .hybrid
            .as_ref()
            .context("missing DeltaNet configuration")?;
        ensure!(
            c.key_dim <= 256 && c.value_dim <= 256,
            "CUDA DeltaNet supports key/value head dimensions up to 256"
        );
        let LayerCache::Delta { conv, matrix, .. } = cache else {
            anyhow::bail!("missing GPU recurrent state")
        };
        let qkv = self.linear(&w.qkv, x, batch)?;
        let z = self.linear(&w.z, x, batch)?;
        let a = self.linear(&w.alpha, x, batch)?;
        let b = self.linear(&w.beta, x, batch)?;
        let mut mixed = self.stream.alloc_zeros::<f16>(qkv.len())?;
        let mut core = self
            .stream
            .alloc_zeros::<f16>(product(&[batch, c.value_width()])?)?;
        let convolution = self.function("delta_conv")?;
        let recurrence = self.function("delta_recurrent")?;
        let width = count(c.conv_width())?;
        let kernel = count(c.kernel)?;
        let vh = count(c.value_heads)?;
        let kh = count(c.key_heads)?;
        let kd = count(c.key_dim)?;
        let vd = count(c.value_dim)?;
        let mut begin = 0;
        for group in groups {
            let start = count(begin)?;
            let length = count(group.tokens.len())?;
            let slot = count(group.slot)?;
            // SAFETY: each group owns one slot; convolution channels and
            // recurrent value heads are disjoint. Tokens are processed in order.
            unsafe {
                self.stream
                    .launch_builder(&convolution)
                    .arg(&qkv)
                    .arg(&mut *conv)
                    .arg(&w.conv)
                    .arg(&mut mixed)
                    .arg(&width)
                    .arg(&kernel)
                    .arg(&start)
                    .arg(&length)
                    .arg(&slot)
                    .launch(grid(c.conv_width())?)?;
                self.stream
                    .launch_builder(&recurrence)
                    .arg(&mixed)
                    .arg(&z)
                    .arg(&a)
                    .arg(&b)
                    .arg(&w.a)
                    .arg(&w.dt_bias)
                    .arg(&w.norm)
                    .arg(&mut *matrix)
                    .arg(&mut core)
                    .arg(&vh)
                    .arg(&kh)
                    .arg(&kd)
                    .arg(&vd)
                    .arg(&start)
                    .arg(&length)
                    .arg(&slot)
                    .arg(&self.cfg.rms_eps)
                    .launch(rows_grid(c.value_heads)?)?;
            }
            begin += group.tokens.len();
        }
        self.linear(&w.out, &core, batch)
    }

    fn function(&self, name: &str) -> Result<CudaFunction> {
        let mut functions = self
            .functions
            .lock()
            .map_err(|_| anyhow::anyhow!("CUDA function cache lock poisoned"))?;
        if let Some(function) = functions.get(name) {
            return Ok(function.clone());
        }
        let function = self.module.load_function(name)?;
        functions.insert(name.to_string(), function.clone());
        Ok(function)
    }

    fn gather(&self, data: &CudaSlice<f16>, ids: &[u32], width: usize) -> Result<CudaSlice<f16>> {
        ensure!(
            ids.iter()
                .all(|&id| (id as usize + 1) * width <= data.len()),
            "gather index out of range"
        );
        let n = count(ids.len() * width)?;
        let w = count(width)?;
        let ids = self.stream.clone_htod(ids)?;
        // SAFETY: gather_rows assigns every output element after ID validation.
        let mut out = unsafe { self.stream.alloc(n as usize)? };
        let f = self.function("gather_rows")?;
        // SAFETY: validated indices, exact output extent, one writer per element.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(data)
                .arg(&ids)
                .arg(&mut out)
                .arg(&w)
                .arg(&n)
                .launch(grid(n as usize)?)?;
        }
        Ok(out)
    }

    fn norm(&self, x: &CudaSlice<f16>, w: &CudaSlice<f32>, width: usize) -> Result<CudaSlice<f16>> {
        ensure!(
            width > 0 && x.len() % width == 0 && w.len() == width,
            "invalid RMSNorm shape"
        );
        // SAFETY: rms_norm writes every element of every validated row.
        let mut out = unsafe { self.stream.alloc(x.len())? };
        let dim = count(width)?;
        let f = self.function("rms_norm")?;
        // SAFETY: one block per row, fixed 256-thread shared reduction.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(x)
                .arg(w)
                .arg(&mut out)
                .arg(&dim)
                .arg(&self.cfg.rms_eps)
                .launch(rows_grid(x.len() / width)?)?;
        }
        Ok(out)
    }

    fn rope(
        &self,
        x: &mut CudaSlice<f16>,
        positions: &CudaSlice<u32>,
        heads: usize,
        cos: &CudaSlice<f32>,
        sin: &CudaSlice<f32>,
    ) -> Result<()> {
        let half = self.cfg.rope_dim / 2;
        if half == 0 {
            return Ok(());
        }
        ensure!(
            x.len() == positions.len() * heads * self.cfg.head_dim,
            "invalid RoPE shape"
        );
        let hd = count(self.cfg.head_dim)?;
        let nh = count(heads)?;
        let rh = count(half)?;
        let n = count(positions.len() * heads * half)?;
        let f = self.function("rope")?;
        // SAFETY: positions are validated by forward(), each pair has one writer.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(x)
                .arg(cos)
                .arg(sin)
                .arg(positions)
                .arg(&hd)
                .arg(&nh)
                .arg(&rh)
                .arg(&n)
                .arg(&u32::from(self.rope.interleaved))
                .launch(grid(n as usize)?)?;
        }
        Ok(())
    }

    fn linear(&self, w: &Matrix, x: &CudaSlice<f16>, batch: usize) -> Result<CudaSlice<f16>> {
        self.linear_rows(w, 0, w.rows, x, batch)
    }

    fn parallel_linear(
        &self,
        shards: &[MatrixShard],
        start: usize,
        rows: usize,
        x: &CudaSlice<f16>,
        batch: usize,
    ) -> Result<CudaSlice<f16>> {
        let mut jobs = Vec::new();
        let mut covered = 0;
        for shard in shards {
            let first = start.max(shard.first_row);
            let end = (start + rows).min(shard.first_row + shard.matrix.rows);
            if first >= end {
                continue;
            }
            let input = shard
                .executor
                .input
                .lock()
                .map_err(|_| anyhow::anyhow!("GPU transfer lock poisoned"))?
                .copy(x, &shard.executor.input_stream)?;
            let result = shard.executor.worker.linear_rows(
                &shard.matrix,
                first - shard.first_row,
                end - first,
                &input,
                batch,
            )?;
            // Hold each input until all jobs have been submitted: freeing it
            // early would serialize the copy stream behind its compute stream.
            jobs.push((
                shard.executor.clone(),
                input,
                result,
                first - start,
                end - first,
            ));
            covered += end - first;
        }
        ensure!(
            covered == rows,
            "matrix shards do not cover the requested rows"
        );
        let mut out = self.stream.alloc_zeros(product(&[batch, rows])?)?;
        let f = self.function("scatter_matrix_rows")?;
        let width = count(rows)?;
        for (executor, _input, result, offset, part_rows) in jobs {
            let result = executor
                .output
                .lock()
                .map_err(|_| anyhow::anyhow!("GPU transfer lock poisoned"))?
                .copy(&result, &self.stream)?;
            let part = count(part_rows)?;
            let offset = count(offset)?;
            let n = count(result.len())?;
            // SAFETY: shard row intervals are disjoint and cover the output.
            unsafe {
                self.stream
                    .launch_builder(&f)
                    .arg(&result)
                    .arg(&mut out)
                    .arg(&part)
                    .arg(&width)
                    .arg(&offset)
                    .arg(&n)
                    .launch(grid(n as usize)?)?;
            }
        }
        Ok(out)
    }

    fn linear_rows(
        &self,
        w: &Matrix,
        start: usize,
        rows: usize,
        x: &CudaSlice<f16>,
        batch: usize,
    ) -> Result<CudaSlice<f16>> {
        ensure!(x.len() == batch * w.cols, "invalid linear shape");
        ensure!(
            start <= w.rows && rows > 0 && rows <= w.rows - start,
            "invalid weight row range"
        );
        if let MatrixData::Sharded(shards) = &w.data {
            return self.parallel_linear(shards, start, rows, x, batch);
        }
        if let MatrixData::Q8(data) = &w.data {
            if batch <= 4 {
                let stride = w.cols / 32 * 34;
                return self.q8_gemv::<f16>(
                    &data.slice(start * stride..(start + rows) * stride),
                    x,
                    rows,
                    w.cols,
                    batch,
                );
            }
        }
        if let MatrixData::KQuant { data, ty } = &w.data {
            if batch <= 4 {
                let (be, bb) = quant::block_info(*ty).unwrap();
                let stride = w.cols / be * bb;
                return self.k_gemv::<f16>(
                    &data.slice(start * stride..(start + rows) * stride),
                    *ty,
                    x,
                    rows,
                    w.cols,
                    batch,
                );
            }
        }
        let panel = match &w.data {
            MatrixData::F16(data) => {
                HalfBuffer::View(data.slice(start * w.cols..(start + rows) * w.cols))
            }
            MatrixData::Q8(data) => HalfBuffer::Owned(self.dequant_rows(
                &data.slice(..),
                start,
                0,
                rows,
                w.cols,
                rows,
            )?),
            MatrixData::KQuant { data, ty } => {
                let (be, bb) = quant::block_info(*ty).unwrap();
                let stride = w.cols / be * bb;
                HalfBuffer::Owned(self.dequant_k(
                    &data.slice(start * stride..(start + rows) * stride),
                    *ty,
                    w.cols,
                    rows,
                )?)
            }
            MatrixData::Sharded(_) => unreachable!(),
        };
        // SAFETY: GEMM beta=0 does not read C and covers [batch, rows].
        let mut out = unsafe { self.stream.alloc(product(&[batch, rows])?)? };
        let cfg = GemmConfig {
            transa: sys::cublasOperation_t::CUBLAS_OP_T,
            transb: sys::cublasOperation_t::CUBLAS_OP_N,
            m: dims(rows)?,
            n: dims(batch)?,
            k: dims(w.cols)?,
            alpha: 1.0f32,
            beta: 0.0f32,
            lda: dims(w.cols)?,
            ldb: dims(w.cols)?,
            ldc: dims(rows)?,
        };
        // SAFETY: W is [rows,cols], X [batch,cols], output [batch,rows].
        self.gemm_f16(cfg, &panel.view(), x, &mut out)?;
        Ok(out)
    }

    fn dequant_rows(
        &self,
        data: &CudaView<'_, u8>,
        base_row: usize,
        head_stride: usize,
        rows_per_head: usize,
        width: usize,
        rows: usize,
    ) -> Result<CudaSlice<f16>> {
        let n = count(product(&[rows, width])?)?;
        let w = count(width)?;
        let nr = count(rows_per_head)?;
        let base = base_row as u64;
        let stride = head_stride as u64;
        // SAFETY: dequant_q8_rows writes the complete bounded panel.
        let mut out = unsafe { self.stream.alloc(n as usize)? };
        let f = self.function("dequant_q8_rows")?;
        // SAFETY: callers validate cache/matrix extents and construct row views.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(data)
                .arg(&mut out)
                .arg(&base)
                .arg(&stride)
                .arg(&nr)
                .arg(&w)
                .arg(&n)
                .launch(grid(n as usize)?)?;
        }
        Ok(out)
    }

    fn q8_gemv<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        w: &CudaView<'_, u8>,
        x: &CudaSlice<f16>,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<CudaSlice<T>> {
        ensure!(
            cols % 32 == 0 && w.len() == rows * (cols / 32 * 34) && x.len() == cols * batch,
            "invalid Q8 GEMV shape"
        );
        ensure!(
            std::mem::size_of::<T>() == 2 || std::mem::size_of::<T>() == 4,
            "invalid Q8 output type"
        );
        let n = count(rows * batch)?;
        let r = count(rows)?;
        let c = count(cols)?;
        let fp32 = if std::mem::size_of::<T>() == 4 {
            1u32
        } else {
            0
        };
        // SAFETY: gemv_q8 has one writer for each of the n row/batch outputs.
        let mut out = unsafe { self.stream.alloc(n as usize)? };
        let f = self.function("gemv_q8")?;
        let launch = LaunchConfig {
            grid_dim: (n.div_ceil(8), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: each warp owns one bounded output; T matches the output flag.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(w)
                .arg(x)
                .arg(&mut out)
                .arg(&r)
                .arg(&c)
                .arg(&n)
                .arg(&fp32)
                .launch(launch)?;
        }
        Ok(out)
    }

    fn dequant_k(
        &self,
        data: &CudaView<'_, u8>,
        ty: u32,
        cols: usize,
        rows: usize,
    ) -> Result<CudaSlice<f16>> {
        let (_, bytes) = quant::block_info(ty).context("unsupported K-quant")?;
        ensure!(
            cols % 256 == 0 && data.len() == product(&[rows, cols / 256, bytes])?,
            "invalid K-quant panel"
        );
        let n = count(product(&[rows, cols])?)?;
        let width = count(cols)?;
        let block_bytes = count(bytes)?;
        // SAFETY: dequant_k_rows writes every element of the checked panel.
        let mut out = unsafe { self.stream.alloc(n as usize)? };
        let f = self.function("dequant_k_rows")?;
        // SAFETY: the validated contiguous panel contains n elements.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(data)
                .arg(&mut out)
                .arg(&ty)
                .arg(&block_bytes)
                .arg(&width)
                .arg(&n)
                .launch(grid(n as usize)?)?;
        }
        Ok(out)
    }

    fn k_gemv<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &self,
        weights: &CudaView<'_, u8>,
        ty: u32,
        x: &CudaSlice<f16>,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<CudaSlice<T>> {
        let (_, bytes) = quant::block_info(ty).context("unsupported K-quant")?;
        ensure!(
            cols % 256 == 0
                && weights.len() == product(&[rows, cols / 256, bytes])?
                && x.len() == product(&[cols, batch])?,
            "invalid K-quant GEMV shape"
        );
        ensure!(
            std::mem::size_of::<T>() == 2 || std::mem::size_of::<T>() == 4,
            "invalid K-quant output type"
        );
        let jobs = count(product(&[rows, batch])?)?;
        let r = count(rows)?;
        let c = count(cols)?;
        let bb = count(bytes)?;
        let fp32 = u32::from(std::mem::size_of::<T>() == 4);
        // SAFETY: the selected GEMV kernel writes every checked row/batch job.
        let mut out = unsafe { self.stream.alloc(jobs as usize)? };
        let kernel = if batch == 1 {
            if ty == quant::GGML_TYPE_Q6_K {
                "gemv_k6_single"
            } else {
                "gemv_k45_single"
            }
        } else {
            "gemv_k"
        };
        let f = self.function(kernel)?;
        // SAFETY: one warp owns each output, and the output flag matches T.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(weights)
                .arg(x)
                .arg(&mut out)
                .arg(&r)
                .arg(&c)
                .arg(&jobs)
                .arg(&fp32)
                .arg(&ty)
                .arg(&bb)
                .launch(LaunchConfig {
                    grid_dim: (jobs.div_ceil(8), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(out)
    }

    fn embed(&self, ids: &[u32]) -> Result<CudaSlice<f16>> {
        let embedding = self
            .embedding
            .as_ref()
            .context("embedding is not on this GPU")?;
        ensure!(
            ids.iter().all(|&id| (id as usize) < embedding.rows),
            "embedding index out of bounds"
        );
        match &embedding.data {
            MatrixData::F16(data) => self.gather(data, ids, self.cfg.hidden_size),
            MatrixData::Q8(data) => {
                let ids = self.stream.clone_htod(ids)?;
                let width = count(self.cfg.hidden_size)?;
                let n = count(ids.len() * self.cfg.hidden_size)?;
                let mut out = self.stream.alloc_zeros(n as usize)?;
                let f = self.function("gather_q8")?;
                unsafe {
                    self.stream
                        .launch_builder(&f)
                        .arg(data)
                        .arg(&ids)
                        .arg(&mut out)
                        .arg(&width)
                        .arg(&n)
                        .launch(grid(n as usize)?)?;
                }
                Ok(out)
            }
            MatrixData::KQuant { data, ty } => {
                let ids = self.stream.clone_htod(ids)?;
                let width = count(self.cfg.hidden_size)?;
                let n = count(ids.len() * self.cfg.hidden_size)?;
                let bb = count(quant::block_info(*ty).unwrap().1)?;
                let mut out = self.stream.alloc_zeros(n as usize)?;
                let f = self.function("gather_k")?;
                // SAFETY: all token IDs were validated against embedding.rows.
                unsafe {
                    self.stream
                        .launch_builder(&f)
                        .arg(data)
                        .arg(&ids)
                        .arg(&mut out)
                        .arg(&width)
                        .arg(&n)
                        .arg(ty)
                        .arg(&bb)
                        .launch(grid(n as usize)?)?;
                }
                Ok(out)
            }
            MatrixData::Sharded(_) => {
                anyhow::bail!("embedding matrix must reside on the primary GPU")
            }
        }
    }

    fn write_cache(
        &mut self,
        layer: usize,
        k: &CudaSlice<f16>,
        v: &CudaSlice<f16>,
        offsets: &CudaSlice<u64>,
        positions: &[(usize, usize)],
    ) -> Result<()> {
        let f16_kernel = self.function("store_kv")?;
        let q8_kernel = self.function("store_kv_q8")?;
        let c = &self.cfg;
        let hd = count(c.head_dim)?;
        let n = count(positions.len() * c.kv_dim)?;
        match &mut self.cache[layer] {
            LayerCache::F16 { k: ck, v: cv } => unsafe {
                self.stream
                    .launch_builder(&f16_kernel)
                    .arg(k)
                    .arg(v)
                    .arg(ck)
                    .arg(cv)
                    .arg(offsets)
                    .arg(&0u64)
                    .arg(&hd)
                    .arg(&n)
                    .launch(grid(n as usize)?)?;
            },
            LayerCache::Q8 { k: ck, v: cv } => {
                let jobs = count(positions.len() * c.n_kv_heads * c.head_dim.div_ceil(32))?;
                let launch = LaunchConfig {
                    grid_dim: (jobs.div_ceil(8), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                unsafe {
                    self.stream
                        .launch_builder(&q8_kernel)
                        .arg(k)
                        .arg(v)
                        .arg(ck)
                        .arg(cv)
                        .arg(offsets)
                        .arg(&hd)
                        .arg(&jobs)
                        .launch(launch)?;
                }
            }
            LayerCache::Ram(cache) => {
                let keys = self.stream.clone_dtoh(k)?;
                let values = self.stream.clone_dtoh(v)?;
                for (b, &(slot, pos)) in positions.iter().enumerate() {
                    for head in 0..c.n_kv_heads {
                        let row = (slot * c.n_kv_heads + head) * self.max_ctx + pos;
                        let start = b * c.kv_dim + head * c.head_dim;
                        cache.k.write_half(row, &keys[start..start + c.head_dim])?;
                        cache
                            .v
                            .write_half(row, &values[start..start + c.head_dim])?;
                    }
                }
            }
            _ => anyhow::bail!("full-attention cache expected"),
        }
        Ok(())
    }

    fn host_block(
        &self,
        data: &crate::cache::HostTensor,
        slot: usize,
        start: usize,
        len: usize,
    ) -> Result<CudaSlice<f16>> {
        let c = &self.cfg;
        match &data.data {
            HostData::F16(values) => {
                let mut packed = Vec::with_capacity(c.n_kv_heads * len * c.head_dim);
                for head in 0..c.n_kv_heads {
                    let begin = ((slot * c.n_kv_heads + head) * self.max_ctx + start) * c.head_dim;
                    packed.extend_from_slice(&values[begin..begin + len * c.head_dim]);
                }
                Ok(self.stream.clone_htod(&packed)?)
            }
            HostData::Q8(values) => {
                let stride = c.head_dim.div_ceil(32) * 34;
                let mut packed = Vec::with_capacity(c.n_kv_heads * len * stride);
                for head in 0..c.n_kv_heads {
                    let begin = ((slot * c.n_kv_heads + head) * self.max_ctx + start) * stride;
                    packed.extend_from_slice(&values[begin..begin + len * stride]);
                }
                let packed = self.stream.clone_htod(&packed)?;
                self.dequant_rows(
                    &packed.slice(..),
                    0,
                    len,
                    len,
                    c.head_dim,
                    c.n_kv_heads * len,
                )
            }
            HostData::F32(_) => anyhow::bail!("unsupported CUDA host KV format"),
        }
    }

    fn cache_block(
        &self,
        layer: usize,
        slot: usize,
        start: usize,
        len: usize,
    ) -> Result<KvBlock<'_>> {
        let c = &self.cfg;
        let hd = c.head_dim;
        match &self.cache[layer] {
            LayerCache::F16 { k, v } => {
                let base = (slot * c.n_kv_heads * self.max_ctx + start) * hd;
                let span = (c.n_kv_heads - 1) * self.max_ctx * hd + len * hd;
                Ok(KvBlock {
                    k: HalfBuffer::View(k.slice(base..base + span)),
                    v: HalfBuffer::View(v.slice(base..base + span)),
                    head_stride: self.max_ctx * hd,
                })
            }
            LayerCache::Q8 { k, v } => {
                let base = slot * c.n_kv_heads * self.max_ctx + start;
                Ok(KvBlock {
                    k: HalfBuffer::Owned(self.dequant_rows(
                        &k.slice(..),
                        base,
                        self.max_ctx,
                        len,
                        hd,
                        c.n_kv_heads * len,
                    )?),
                    v: HalfBuffer::Owned(self.dequant_rows(
                        &v.slice(..),
                        base,
                        self.max_ctx,
                        len,
                        hd,
                        c.n_kv_heads * len,
                    )?),
                    head_stride: len * hd,
                })
            }
            LayerCache::Ram(cache) => Ok(KvBlock {
                k: HalfBuffer::Owned(self.host_block(&cache.k, slot, start, len)?),
                v: HalfBuffer::Owned(self.host_block(&cache.v, slot, start, len)?),
                head_stride: len * hd,
            }),
            _ => anyhow::bail!("full-attention cache expected"),
        }
    }

    fn gemm_f16<A: DevicePtr<f16>, B: DevicePtr<f16>>(
        &self,
        cfg: GemmConfig<f32>,
        a: &A,
        b: &B,
        c: &mut CudaSlice<f16>,
    ) -> Result<()> {
        let (a, _ga) = a.device_ptr(&self.stream);
        let (b, _gb) = b.device_ptr(&self.stream);
        let (c, _gc) = c.device_ptr_mut(&self.stream);
        // FP32 accumulation avoids Pascal's low-throughput native FP16 arithmetic.
        // SAFETY: callers validate dense extents; storage is FP16, scales are FP32.
        unsafe {
            result::gemm_ex(
                *self.blas.handle(),
                cfg.transa,
                cfg.transb,
                cfg.m,
                cfg.n,
                cfg.k,
                &cfg.alpha as *const f32 as _,
                a as _,
                sys::cudaDataType_t::CUDA_R_16F,
                cfg.lda,
                b as _,
                sys::cudaDataType_t::CUDA_R_16F,
                cfg.ldb,
                &cfg.beta as *const f32 as _,
                c as _,
                sys::cudaDataType_t::CUDA_R_16F,
                cfg.ldc,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        Ok(())
    }

    fn gemm_f32<A: DevicePtr<f16>, B: DevicePtr<f16>, C: DevicePtrMut<f32>>(
        &self,
        cfg: GemmConfig<f32>,
        a: &A,
        b: &B,
        c: &mut C,
    ) -> Result<()> {
        let (a, _ga) = a.device_ptr(&self.stream);
        let (b, _gb) = b.device_ptr(&self.stream);
        let (c, _gc) = c.device_ptr_mut(&self.stream);
        // SAFETY: all callers provide checked dense/strided matrix extents.
        // CUDA storage types match these typed device-pointer bounds.
        unsafe {
            result::gemm_ex(
                *self.blas.handle(),
                cfg.transa,
                cfg.transb,
                cfg.m,
                cfg.n,
                cfg.k,
                &cfg.alpha as *const f32 as _,
                a as _,
                sys::cudaDataType_t::CUDA_R_16F,
                cfg.lda,
                b as _,
                sys::cudaDataType_t::CUDA_R_16F,
                cfg.ldb,
                &cfg.beta as *const f32 as _,
                c as _,
                sys::cudaDataType_t::CUDA_R_32F,
                cfg.ldc,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        Ok(())
    }

    fn elementwise(&self, name: &str, x: &mut CudaSlice<f16>, y: &CudaSlice<f16>) -> Result<()> {
        ensure!(x.len() == y.len(), "elementwise shape mismatch");
        let n = count(x.len())?;
        let f = self.function(name)?;
        // SAFETY: equal contiguous arrays, one writer per output element.
        unsafe {
            self.stream
                .launch_builder(&f)
                .arg(x)
                .arg(y)
                .arg(&n)
                .launch(grid(n as usize)?)?;
        }
        Ok(())
    }

    fn batched_gemm_f32<A: DevicePtr<f16>, B: DevicePtr<f16>>(
        &self,
        cfg: StridedBatchedConfig<f32>,
        a: &A,
        b: &B,
        c: &mut CudaSlice<f32>,
    ) -> Result<()> {
        let (a, _ga) = a.device_ptr(&self.stream);
        let (b, _gb) = b.device_ptr(&self.stream);
        let (c, _gc) = c.device_ptr_mut(&self.stream);
        let g = cfg.gemm;
        // SAFETY: attention constructs bounded per-head views. Output matrices
        // are densely packed and disjoint; all storage/compute types are explicit.
        unsafe {
            result::gemm_strided_batched_ex(
                *self.blas.handle(),
                g.transa,
                g.transb,
                g.m,
                g.n,
                g.k,
                &g.alpha as *const f32 as _,
                a as _,
                sys::cudaDataType_t::CUDA_R_16F,
                g.lda,
                cfg.stride_a,
                b as _,
                sys::cudaDataType_t::CUDA_R_16F,
                g.ldb,
                cfg.stride_b,
                &g.beta as *const f32 as _,
                c as _,
                sys::cudaDataType_t::CUDA_R_32F,
                g.ldc,
                cfg.stride_c,
                cfg.batch_size,
                sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        Ok(())
    }

    fn attention(
        &self,
        q: &CudaSlice<f16>,
        groups: &[ForwardGroup],
        layer: usize,
        batch: usize,
    ) -> Result<CudaSlice<f16>> {
        let c = &self.cfg;
        let hd = c.head_dim;
        ensure!(
            batch > 0
                && groups.iter().all(|group| !group.tokens.is_empty())
                && groups.iter().map(|group| group.tokens.len()).sum::<usize>() == batch,
            "invalid attention batch"
        );
        // SAFETY: finish_attention covers all query/head/dimension combinations.
        let mut out = unsafe { self.stream.alloc(product(&[batch, c.q_dim])?)? };
        let mut scratch = self
            .attention_scratch
            .lock()
            .map_err(|_| anyhow::anyhow!("attention workspace lock poisoned"))?;
        let mut begin = 0;
        for g in groups {
            let count_q = g.tokens.len();
            let len = g.start_pos + count_q;
            let group = c.n_heads / c.n_kv_heads;
            let rows = c.n_kv_heads * count_q;
            let state_rows = count(product(&[rows, group])?)?;
            let state_elements = count(product(&[rows, group, hd])?)?;
            let tile = self.plan.attention_block_size.min(len);
            let budget = self
                .plan
                .devices
                .iter()
                .find(|device| device.index == self.index)
                .map_or(self.plan.workspace_gpu_bytes, |device| {
                    device.workspace_bytes
                });
            ensure!(
                scratch.planned_bytes(rows, tile, group, hd)? <= budget,
                "retained attention workspace exceeds its memory plan"
            );
            AttentionScratch::grow(&mut scratch.maxima, &self.stream, state_rows as usize)?;
            AttentionScratch::grow(&mut scratch.sums, &self.stream, state_rows as usize)?;
            AttentionScratch::grow(&mut scratch.acc, &self.stream, state_elements as usize)?;
            AttentionScratch::grow(&mut scratch.scores, &self.stream, product(&[rows, tile])?)?;
            AttentionScratch::grow(&mut scratch.probs, &self.stream, product(&[rows, tile])?)?;
            AttentionScratch::grow(&mut scratch.alpha, &self.stream, rows)?;
            AttentionScratch::grow(&mut scratch.heads, &self.stream, product(&[rows, hd])?)?;
            debug_assert!(scratch.bytes() <= budget);
            let AttentionScratch {
                maxima,
                sums,
                acc,
                scores,
                probs,
                alpha,
                heads,
            } = &mut *scratch;
            let (maxima, sums, acc) = (
                maxima.as_mut().unwrap(),
                sums.as_mut().unwrap(),
                acc.as_mut().unwrap(),
            );
            let (scores, probs, alpha, heads_out) = (
                scores.as_mut().unwrap(),
                probs.as_mut().unwrap(),
                alpha.as_mut().unwrap(),
                heads.as_mut().unwrap(),
            );
            let init = self.function("init_attention")?;
            // SAFETY: allocated state covers the active rows and accumulator.
            // Reset on every group, including when reusing a larger old buffer.
            unsafe {
                self.stream
                    .launch_builder(&init)
                    .arg(&mut *maxima)
                    .arg(&mut *sums)
                    .arg(&mut *acc)
                    .arg(&state_rows)
                    .arg(&state_elements)
                    .launch(grid(state_elements as usize)?)?;
            }
            let query_count = count(count_q)?;
            let start = count(g.start_pos)?;
            for key_start in (0..len).step_by(self.plan.attention_block_size) {
                let block_len = self.plan.attention_block_size.min(len - key_start);
                let block = self.cache_block(layer, g.slot, key_start, block_len)?;
                let keys = block.k.view();
                let values = block.v.view();
                for gh in 0..group {
                    let offset = begin * c.q_dim + gh * hd;
                    let span = (count_q - 1) * c.q_dim + (c.n_kv_heads - 1) * group * hd + hd;
                    let queries = q.slice(offset..offset + span);
                    self.batched_gemm_f32(
                        StridedBatchedConfig {
                            gemm: GemmConfig {
                                transa: sys::cublasOperation_t::CUBLAS_OP_T,
                                transb: sys::cublasOperation_t::CUBLAS_OP_N,
                                m: dims(block_len)?,
                                n: dims(count_q)?,
                                k: dims(hd)?,
                                alpha: 1.0 / (hd as f32).sqrt(),
                                beta: 0.0,
                                lda: dims(hd)?,
                                ldb: dims(c.q_dim)?,
                                ldc: dims(block_len)?,
                            },
                            batch_size: dims(c.n_kv_heads)?,
                            stride_a: block.head_stride as i64,
                            stride_b: (group * hd) as i64,
                            stride_c: (count_q * block_len) as i64,
                        },
                        &keys,
                        &queries,
                        &mut *scores,
                    )?;
                    let f = self.function("online_softmax")?;
                    let stride = count(block_len)?;
                    let key_start = count(key_start)?;
                    let mut max_view = maxima.slice_mut(gh * rows..(gh + 1) * rows);
                    let mut sum_view = sums.slice_mut(gh * rows..(gh + 1) * rows);
                    // SAFETY: block scores and persistent state have disjoint,
                    // checked row extents. Mask positions include the key offset.
                    unsafe {
                        self.stream
                            .launch_builder(&f)
                            .arg(&mut *scores)
                            .arg(&mut *probs)
                            .arg(&mut max_view)
                            .arg(&mut sum_view)
                            .arg(&mut *alpha)
                            .arg(&stride)
                            .arg(&start)
                            .arg(&query_count)
                            .arg(&key_start)
                            .launch(rows_grid(count_q * c.n_kv_heads)?)?;
                    }
                    self.batched_gemm_f32(
                        StridedBatchedConfig {
                            gemm: GemmConfig {
                                transa: sys::cublasOperation_t::CUBLAS_OP_N,
                                transb: sys::cublasOperation_t::CUBLAS_OP_N,
                                m: dims(hd)?,
                                n: dims(count_q)?,
                                k: dims(block_len)?,
                                alpha: 1.0,
                                beta: 0.0,
                                lda: dims(hd)?,
                                ldb: dims(block_len)?,
                                ldc: dims(hd)?,
                            },
                            batch_size: dims(c.n_kv_heads)?,
                            stride_a: block.head_stride as i64,
                            stride_b: (count_q * block_len) as i64,
                            stride_c: (count_q * hd) as i64,
                        },
                        &values,
                        &*probs,
                        &mut *heads_out,
                    )?;
                    let f = self.function("merge_attention")?;
                    let mut acc_view = acc.slice_mut(gh * rows * hd..(gh + 1) * rows * hd);
                    let dim = count(hd)?;
                    let n = count(rows * hd)?;
                    unsafe {
                        self.stream
                            .launch_builder(&f)
                            .arg(&mut acc_view)
                            .arg(&*heads_out)
                            .arg(&*alpha)
                            .arg(&dim)
                            .arg(&n)
                            .launch(grid(rows * hd)?)?;
                    }
                }
            }
            for gh in 0..group {
                let f = self.function("finish_attention")?;
                let mut dest = out.slice_mut(begin * c.q_dim..(begin + count_q) * c.q_dim);
                let dim = count(hd)?;
                let qdim = count(c.q_dim)?;
                let group_size = count(group)?;
                let group_head = count(gh)?;
                let n = count(rows * hd)?;
                let acc_view = acc.slice(gh * rows * hd..(gh + 1) * rows * hd);
                let sum_view = sums.slice(gh * rows..(gh + 1) * rows);
                // SAFETY: the bijective head/query/dimension mapping writes
                // only this group's heads within the bounded token-major view.
                unsafe {
                    self.stream
                        .launch_builder(&f)
                        .arg(&acc_view)
                        .arg(&sum_view)
                        .arg(&mut dest)
                        .arg(&dim)
                        .arg(&query_count)
                        .arg(&qdim)
                        .arg(&group_size)
                        .arg(&group_head)
                        .arg(&n)
                        .launch(grid(rows * hd)?)?;
                }
            }
            begin += count_q;
        }
        Ok(out)
    }

    fn forward(
        &mut self,
        groups: &[ForwardGroup],
        want: &[bool],
        hidden: Option<CudaSlice<f16>>,
        output: bool,
    ) -> Result<(CudaSlice<f16>, Vec<Option<Vec<f32>>>)> {
        self.stream.context().bind_to_thread()?;
        let c = self.cfg.clone();
        let mut ids = Vec::new();
        let mut positions = Vec::new();
        let mut cache_positions = Vec::new();
        let mut offsets = Vec::new();
        let mut selected = Vec::new();
        for (i, g) in groups.iter().enumerate() {
            ensure!(
                g.slot < self.slots && g.start_pos + g.tokens.len() <= self.max_ctx,
                "CUDA sequence out of bounds"
            );
            for (j, &id) in g.tokens.iter().enumerate() {
                ids.push(id);
                positions.push(g.start_pos + j);
                cache_positions.push((g.slot, g.start_pos + j));
                for head in 0..c.n_kv_heads {
                    offsets.push(
                        ((g.slot * c.n_kv_heads + head) * self.max_ctx * c.head_dim
                            + (g.start_pos + j) * c.head_dim) as u64,
                    );
                }
            }
            if want[i] {
                selected.push(count(ids.len() - 1)?);
            }
        }
        let batch = ids.len();
        let (cos, sin) = self.rope.batch(&positions);
        let query_tables = self
            .rope
            .query_batch(&positions)
            .map(|(c, s)| -> Result<_> {
                Ok((self.stream.clone_htod(&c)?, self.stream.clone_htod(&s)?))
            })
            .transpose()?;
        let cos = self.stream.clone_htod(&cos)?;
        let sin = self.stream.clone_htod(&sin)?;
        let positions = self
            .stream
            .clone_htod(&(0..batch).map(count).collect::<Result<Vec<_>>>()?)?;
        let offsets = self.stream.clone_htod(&offsets)?;
        let mut hidden = match hidden {
            Some(hidden) => hidden,
            None => self.embed(&ids)?,
        };
        for li in 0..self.layers.len() {
            let l = &self.layers[li];
            let norm = self.norm(&hidden, &l.attn_norm, c.hidden_size)?;
            let projected = if matches!(&l.mixer, GpuMixer::Delta(_)) {
                let mut cache = std::mem::replace(&mut self.cache[li], LayerCache::Empty);
                let GpuMixer::Delta(d) = &self.layers[li].mixer else {
                    unreachable!()
                };
                let result = self.delta(d, &mut cache, &norm, groups, batch);
                self.cache[li] = cache;
                result?
            } else {
                let GpuMixer::Full(a) = &l.mixer else {
                    unreachable!()
                };
                let q = self.linear(&a.q, &norm, batch)?;
                let (q, gate) = if a.gated {
                    let (q, g) = self.query_gate(&q, batch)?;
                    (q, Some(g))
                } else {
                    (q, None)
                };
                let k = self.linear(&a.k, &norm, batch)?;
                let v = self.linear(&a.v, &norm, batch)?;
                let mut q = match &a.q_norm {
                    Some(w) => self.norm(&q, w, c.head_dim)?,
                    None => q,
                };
                let mut k = match &a.k_norm {
                    Some(w) => self.norm(&k, w, c.head_dim)?,
                    None => k,
                };
                let (q_cos, q_sin) = query_tables.as_ref().map_or((&cos, &sin), |(c, s)| (c, s));
                self.rope(&mut q, &positions, c.n_heads, q_cos, q_sin)?;
                self.rope(&mut k, &positions, c.n_kv_heads, &cos, &sin)?;
                self.write_cache(li, &k, &v, &offsets, &cache_positions)?;
                let mut attn = self.attention(&q, groups, li, batch)?;
                if let Some(gate) = gate {
                    self.elementwise("sigmoid_mul", &mut attn, &gate)?;
                }
                let l = &self.layers[li];
                let GpuMixer::Full(a) = &l.mixer else {
                    unreachable!()
                };
                self.linear(&a.projection, &attn, batch)?
            };
            self.elementwise("residual", &mut hidden, &projected)?;
            let l = &self.layers[li];
            let norm = self.norm(&hidden, &l.ffn_norm, c.hidden_size)?;
            let down = match &l.ffn {
                GpuFfn::Dense(w) => self.dense_ffn(w, &norm, batch)?,
                GpuFfn::Moe(m) => self.moe(m, &norm, batch)?,
            };
            self.elementwise("residual", &mut hidden, &down)?;
        }
        let mut result = vec![None; groups.len()];
        if output && !selected.is_empty() {
            let chosen = self.gather(&hidden, &selected, c.hidden_size)?;
            let normalized = self.norm(&chosen, &self.output_norm, c.hidden_size)?;
            let w = self
                .output
                .as_ref()
                .or(self.embedding.as_ref())
                .context("output matrix is not on this GPU")?;
            let logits = match &w.data {
                MatrixData::KQuant { data, ty } => self.k_gemv::<f32>(
                    &data.slice(..),
                    *ty,
                    &normalized,
                    w.rows,
                    w.cols,
                    selected.len(),
                )?,
                MatrixData::Q8(data) => self.q8_gemv::<f32>(
                    &data.slice(..),
                    &normalized,
                    w.rows,
                    w.cols,
                    selected.len(),
                )?,
                MatrixData::F16(data) => {
                    // SAFETY: GEMM beta=0 writes every selected logit row.
                    let mut logits = unsafe {
                        self.stream
                            .alloc::<f32>(product(&[selected.len(), c.vocab_size])?)?
                    };
                    self.gemm_f32(
                        GemmConfig {
                            transa: sys::cublasOperation_t::CUBLAS_OP_T,
                            transb: sys::cublasOperation_t::CUBLAS_OP_N,
                            m: dims(w.rows)?,
                            n: dims(selected.len())?,
                            k: dims(w.cols)?,
                            alpha: 1.0,
                            beta: 0.0,
                            lda: dims(w.cols)?,
                            ldb: dims(w.cols)?,
                            ldc: dims(w.rows)?,
                        },
                        data,
                        &normalized,
                        &mut logits,
                    )?;
                    logits
                }
                MatrixData::Sharded(_) => {
                    anyhow::bail!("output matrix must reside on the primary GPU")
                }
            };
            let logits = self.stream.clone_dtoh(&logits)?;
            ensure!(
                logits.iter().all(|v| v.is_finite()),
                "CUDA produced non-finite logits"
            );
            let mut rows = logits.chunks_exact(c.vocab_size);
            for (i, &wanted) in want.iter().enumerate() {
                if wanted {
                    result[i] = Some(rows.next().unwrap().to_vec());
                }
            }
        }
        // Surface asynchronous errors before the scheduler marks KV as valid.
        self.stream.synchronize()?;
        Ok((hidden, result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA; validates distributed matrix/expert execution on logical devices"]
    fn cuda_tensor_and_expert_streams_match_single_device() {
        crate::bench::init_threads(4);
        for quantized in [false, true] {
            let path = crate::test_fixture::hybrid_model(quantized);
            for mode in [GpuSplit::Tensor, GpuSplit::Expert] {
                for transfer in [GpuTransfer::Auto, GpuTransfer::Host] {
                    let options = crate::options::ContextOptions {
                        gpu_weight_type: GpuWeightType::Q8,
                        gpu_transfer: transfer,
                        gpu_memory_mib: Some(512),
                        ram_memory_mib: Some(2048),
                        ..Default::default()
                    };
                    let model = Model::open_with_options(&path, 64, options).unwrap();
                    let tokens: Vec<_> = (40..59).collect();
                    let prefix = [
                        ForwardGroup {
                            slot: 0,
                            tokens: &tokens[..18],
                            start_pos: 0,
                        },
                        ForwardGroup {
                            slot: 1,
                            tokens: &tokens[1..9],
                            start_pos: 0,
                        },
                    ];
                    let last = [ForwardGroup {
                        slot: 0,
                        tokens: &tokens[18..19],
                        start_pos: 18,
                    }];
                    let mut single = CudaModel::new(&model, 0, 2).unwrap();
                    let expected = single.forward(&prefix, &[true, true]).unwrap();
                    let decoded = single.forward(&last, &[true]).unwrap();
                    let mut plan = single.plan.clone();
                    drop(single);
                    let ctx = CudaContext::new(0).unwrap();
                    ctx.synchronize().unwrap();
                    plan.gpu_split = mode;
                    plan.row_split = vec![1, 2];
                    let primary = plan.devices[0].clone();
                    let mut peer = primary.clone();
                    peer.kv_on_gpu.clear();
                    peer.recurrent_layers = 0;
                    plan.devices = vec![primary, peer];
                    let executors =
                        parallel_executors(&model, &[ctx.clone(), ctx.clone()], &plan, 2).unwrap();
                    let worker = CudaWorker::load_parallel(
                        &model,
                        ctx,
                        &plan.devices[0],
                        &plan,
                        2,
                        &executors,
                    )
                    .unwrap();
                    let mut parallel = CudaModel {
                        plan,
                        name: "logical parallel test".into(),
                        workers: vec![worker],
                        links: Vec::new(),
                        executors,
                    };
                    let actual = parallel.forward(&prefix, &[true, true]).unwrap();
                    for (a, b) in expected.iter().zip(&actual) {
                        compare_logits(a.as_ref().unwrap(), b.as_ref().unwrap());
                    }
                    parallel.checkpoint_recurrent(0).unwrap();
                    let actual = parallel.forward(&last, &[true]).unwrap();
                    compare_logits(decoded[0].as_ref().unwrap(), actual[0].as_ref().unwrap());
                    parallel.restore_recurrent(0, false).unwrap();
                    let repeated = parallel.forward(&last, &[true]).unwrap();
                    compare_logits(actual[0].as_ref().unwrap(), repeated[0].as_ref().unwrap());
                    let context = parallel.workers[0].stream.context().clone();
                    drop(parallel);
                    context.check_err().unwrap();
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA; uses a small generated Qwen3.6-style GGUF"]
    fn cuda_hybrid_moe_deltanet_and_checkpoints_match_cpu() {
        crate::bench::init_threads(4);
        for (quantized, wide, dense) in [
            (false, false, false),
            (true, false, false),
            (true, true, false),
            (false, false, true),
            (true, false, true),
        ] {
            for kind in [KvType::F16, KvType::Q8] {
                let path = if dense {
                    crate::test_fixture::hybrid_dense_model(quantized)
                } else {
                    crate::test_fixture::hybrid_model_variant(quantized, wide)
                };
                let options = crate::options::ContextOptions {
                    gpu_weight_type: GpuWeightType::Q8,
                    kv_cache_type: kind,
                    gpu_memory_mib: Some(512),
                    ram_memory_mib: Some(2048),
                    ..Default::default()
                };
                let cpu = Model::open_with_options(&path, 64, options.clone()).unwrap();
                let mut gpu = Model::open_with_options(&path, 64, options).unwrap();
                gpu.set_backend(crate::backend::Backend::Cuda, 0, 2)
                    .unwrap();
                let mut ck = vec![cpu.new_cache(64).unwrap(), cpu.new_cache(64).unwrap()];
                let mut gk = vec![gpu.new_cache(64).unwrap(), gpu.new_cache(64).unwrap()];
                let tokens: Vec<_> = (40..59).collect();
                let prefix = [
                    ForwardGroup {
                        slot: 0,
                        tokens: &tokens[..18],
                        start_pos: 0,
                    },
                    ForwardGroup {
                        slot: 1,
                        tokens: &tokens[1..9],
                        start_pos: 0,
                    },
                ];
                let expected = cpu.forward(&mut ck, &prefix, &[true, true]).unwrap();
                let actual = gpu.forward(&mut gk, &prefix, &[true, true]).unwrap();
                for (a, b) in expected.iter().zip(&actual) {
                    compare_logits(a.as_ref().unwrap(), b.as_ref().unwrap());
                }
                cpu.checkpoint_cache(&mut ck, 0, 18).unwrap();
                gpu.checkpoint_cache(&mut gk, 0, 18).unwrap();
                let last = [ForwardGroup {
                    slot: 0,
                    tokens: &tokens[18..19],
                    start_pos: 18,
                }];
                let expected = cpu.forward(&mut ck, &last, &[true]).unwrap();
                let actual = gpu.forward(&mut gk, &last, &[true]).unwrap();
                compare_logits(expected[0].as_ref().unwrap(), actual[0].as_ref().unwrap());
                let decode = [ForwardGroup {
                    slot: 0,
                    tokens: &[21, 22],
                    start_pos: 19,
                }];
                gpu.forward(&mut gk, &decode, &[true]).unwrap();
                gpu.restore_cache(&mut gk, 0, 18).unwrap();
                let repeated = gpu.forward(&mut gk, &last, &[true]).unwrap();
                let error = repeated[0]
                    .as_ref()
                    .unwrap()
                    .iter()
                    .zip(actual[0].as_ref().unwrap())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    error < 1e-5,
                    "recurrent checkpoint changed CUDA logits by {error}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA and LMRS_QWEN35_MODEL; trained dense hybrid/native weights"]
    fn cuda_trained_dense_hybrid_native_and_turn_replay_match_cpu() {
        trained_dense_hybrid_turn_replay(crate::options::GpuLayers::default());
    }

    #[test]
    #[ignore = "requires CUDA and LMRS_QWEN35_MODEL; mixed CPU/GPU trained-model replay"]
    fn cuda_mixed_trained_dense_hybrid_and_turn_replay_match_cpu() {
        trained_dense_hybrid_turn_replay(crate::options::GpuLayers::Count(8));
    }

    fn trained_dense_hybrid_turn_replay(gpu_layers: crate::options::GpuLayers) {
        crate::bench::init_threads(6);
        let path = std::env::var("LMRS_QWEN35_MODEL").unwrap();
        let options = crate::options::ContextOptions {
            gpu_layers,
            gpu_weight_type: GpuWeightType::Native,
            kv_cache_type: KvType::F16,
            ..Default::default()
        };
        let cpu =
            Model::open_with_options(std::path::Path::new(&path), 1024, options.clone()).unwrap();
        let mut gpu = Model::open_with_options(std::path::Path::new(&path), 1024, options).unwrap();
        gpu.set_backend(crate::backend::Backend::Cuda, 0, 2)
            .unwrap();
        let mut ck = vec![cpu.new_cache(1024).unwrap(), cpu.new_cache(1024).unwrap()];
        let mut gk = vec![gpu.new_cache(1024).unwrap(), gpu.new_cache(1024).unwrap()];
        let messages: Vec<crate::chat::Message> = serde_json::from_value(serde_json::json!([
            {"role":"system","content":"Answer briefly and accurately."},
            {"role":"user","content":"Назови столицу Литвы одним словом."}
        ]))
        .unwrap();
        let prompt = crate::chat::render_qwen35(&messages, None, false, false).unwrap();
        let tokens = cpu.tok.encode(&prompt.text);
        let boundary = cpu
            .tok
            .encode(&prompt.text[..prompt.turn_prefix_bytes])
            .len();
        let forward =
            |model: &Model, cache: &mut [crate::model::KvCache], slot, ids: &[u32], pos| {
                model
                    .forward(
                        cache,
                        &[ForwardGroup {
                            slot,
                            tokens: ids,
                            start_pos: pos,
                        }],
                        &[true],
                    )
                    .unwrap()
                    .pop()
                    .unwrap()
                    .unwrap()
            };
        forward(&cpu, &mut ck, 0, &tokens[..boundary], 0);
        forward(&gpu, &mut gk, 0, &tokens[..boundary], 0);
        cpu.checkpoint_turn(&mut ck, 0, boundary).unwrap();
        gpu.checkpoint_turn(&mut gk, 0, boundary).unwrap();
        let a = forward(&cpu, &mut ck, 0, &tokens[boundary..], boundary);
        let b = forward(&gpu, &mut gk, 0, &tokens[boundary..], boundary);
        compare_logits(&a, &b);
        let mut previous = a;
        for i in 0..4 {
            let token = previous
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            previous = forward(&cpu, &mut ck, 0, &[token], tokens.len() + i);
            let actual = forward(&gpu, &mut gk, 0, &[token], tokens.len() + i);
            compare_logits(&previous, &actual);
        }
        let mut next = messages;
        next.extend(
            serde_json::from_value::<Vec<crate::chat::Message>>(serde_json::json!([
                {"role":"assistant","content":"Вильнюс."},
                {"role":"user","content":"А столица Латвии?"}
            ]))
            .unwrap(),
        );
        let next = cpu.tok.encode(
            &crate::chat::render_qwen35(&next, None, false, false)
                .unwrap()
                .text,
        );
        let matched = tokens.iter().zip(&next).take_while(|(a, b)| a == b).count();
        assert_eq!(gpu.reusable_prefix(&gk[0], matched), boundary);
        gpu.restore_cache(&mut gk, 0, boundary).unwrap();
        let warm = forward(&gpu, &mut gk, 0, &next[boundary..], boundary);
        let cold = forward(&gpu, &mut gk, 1, &next, 0);
        compare_logits(&cold, &warm);
        let expected = forward(&cpu, &mut ck, 1, &next, 0);
        compare_logits(&expected, &warm);
    }

    fn mixed_sequence_matches_cpu(cpu: &Model, mixed: &Model, variation_limit: f64) -> f64 {
        let mut maximum_variation = 0.0f64;
        let mut compare = |expected: &[f32], actual: &[f32]| {
            maximum_variation =
                maximum_variation.max(compare_logits_with_limit(expected, actual, variation_limit));
        };
        let mut ck = vec![cpu.new_cache(64).unwrap(), cpu.new_cache(64).unwrap()];
        let mut mk = vec![mixed.new_cache(64).unwrap(), mixed.new_cache(64).unwrap()];
        let plan = mixed.memory_plan.as_ref().unwrap();
        assert_eq!(
            mixed.backend_name(),
            if plan.cpu_layers > 0 {
                "hybrid"
            } else {
                "cuda"
            }
        );
        assert_eq!(plan.weights_cpu_bytes > 0, plan.cpu_layers > 0);
        assert!(plan.weights_gpu_bytes > 0);
        assert_eq!(plan.cpu_layers + plan.gpu_layers, cpu.cfg.n_layers);
        if let Some(cache) = &mk[0].hybrid {
            assert_eq!(cache.states.len(), plan.cpu_layers);
        }
        let tokens: Vec<u32> = (1..=18).collect();
        let groups = [
            ForwardGroup {
                slot: 0,
                tokens: &tokens,
                start_pos: 0,
            },
            ForwardGroup {
                slot: 1,
                tokens: &tokens[2..10],
                start_pos: 0,
            },
        ];
        let expected = cpu.forward(&mut ck, &groups, &[true, false]).unwrap();
        let actual = mixed.forward(&mut mk, &groups, &[true, false]).unwrap();
        compare(expected[0].as_ref().unwrap(), actual[0].as_ref().unwrap());
        assert!(actual[1].is_none());
        for (model, cache) in [(cpu, &mut ck), (mixed, &mut mk)] {
            model.checkpoint_turn(cache, 0, 18).unwrap();
        }
        let single = [ForwardGroup {
            slot: 0,
            tokens: &[19],
            start_pos: 18,
        }];
        let expected = cpu.forward(&mut ck, &single, &[true]).unwrap();
        let actual = mixed.forward(&mut mk, &single, &[true]).unwrap();
        compare(expected[0].as_ref().unwrap(), actual[0].as_ref().unwrap());
        mixed.checkpoint_cache(&mut mk, 0, 19).unwrap();
        let decode = [ForwardGroup {
            slot: 0,
            tokens: &[20, 21],
            start_pos: 19,
        }];
        let first = mixed.forward(&mut mk, &decode, &[true]).unwrap();
        mixed.restore_cache(&mut mk, 0, 19).unwrap();
        let repeated = mixed.forward(&mut mk, &decode, &[true]).unwrap();
        let error = first[0]
            .as_ref()
            .unwrap()
            .iter()
            .zip(repeated[0].as_ref().unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(error < 1e-5, "mixed checkpoint replay error {error}");
        mixed.restore_cache(&mut mk, 0, 18).unwrap();
        let mut next = tokens;
        next.extend([22, 23, 24]);
        let warm = mixed
            .forward(
                &mut mk,
                &[ForwardGroup {
                    slot: 0,
                    tokens: &next[18..],
                    start_pos: 18,
                }],
                &[true],
            )
            .unwrap();
        let cold = mixed
            .forward(
                &mut mk,
                &[ForwardGroup {
                    slot: 1,
                    tokens: &next,
                    start_pos: 0,
                }],
                &[true],
            )
            .unwrap();
        compare(cold[0].as_ref().unwrap(), warm[0].as_ref().unwrap());
        let expected = cpu
            .forward(
                &mut ck,
                &[ForwardGroup {
                    slot: 1,
                    tokens: &next,
                    start_pos: 0,
                }],
                &[true],
            )
            .unwrap();
        compare(expected[0].as_ref().unwrap(), warm[0].as_ref().unwrap());
        maximum_variation
    }

    #[test]
    #[ignore = "requires CUDA; mixed dense/MoE synthetic checkpoints and slot isolation"]
    fn cuda_mixed_hybrid_layers_match_cpu() {
        for path in [
            crate::test_fixture::hybrid_model(true),
            crate::test_fixture::hybrid_dense_model(true),
        ] {
            for kind in [KvType::F16, KvType::Q8] {
                let options = crate::options::ContextOptions {
                    kv_cache_type: kind,
                    gpu_weight_type: GpuWeightType::Native,
                    ..Default::default()
                };
                let cpu = Model::open_with_options(&path, 64, options.clone()).unwrap();
                for gpu_layers in [1, 2, 3] {
                    let mut options = options.clone();
                    options.gpu_layers = crate::options::GpuLayers::Count(gpu_layers);
                    let mut mixed = Model::open_with_options(&path, 64, options).unwrap();
                    mixed
                        .set_backend(crate::backend::Backend::Cuda, 0, 2)
                        .unwrap();
                    mixed_sequence_matches_cpu(&cpu, &mixed, 0.025);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA and LMRS_TEST_MODEL (Qwen3); mixed attention caches"]
    fn cuda_mixed_dense_layers_match_cpu() {
        let path = std::env::var("LMRS_TEST_MODEL").unwrap();
        crate::bench::init_threads(6);
        for kind in [KvType::F16, KvType::Q8] {
            let options = crate::options::ContextOptions {
                kv_cache_type: kind,
                gpu_weight_type: GpuWeightType::Native,
                ..Default::default()
            };
            let cpu =
                Model::open_with_options(std::path::Path::new(&path), 64, options.clone()).unwrap();
            // Quantized KV can amplify CPU/FP16 reduction differences. Compare
            // the mixed path against the same fully resident CUDA workload,
            // allowing at most one extra percentage point of total variation.
            let baseline = {
                let mut resident =
                    Model::open_with_options(std::path::Path::new(&path), 64, options.clone())
                        .unwrap();
                resident
                    .set_backend(crate::backend::Backend::Cuda, 0, 2)
                    .unwrap();
                mixed_sequence_matches_cpu(
                    &cpu,
                    &resident,
                    if kind == KvType::Q8 { 0.05 } else { 0.025 },
                )
            };
            let limit = if kind == KvType::Q8 {
                (baseline + 0.01).min(0.05)
            } else {
                0.025
            };
            eprintln!(
                "Resident {kind:?} probability TV baseline={baseline:.6}; mixed limit={limit:.6}"
            );
            for count in [1, cpu.cfg.n_layers / 2, cpu.cfg.n_layers - 1] {
                let mut options = options.clone();
                options.gpu_layers = crate::options::GpuLayers::Count(count);
                let mut mixed =
                    Model::open_with_options(std::path::Path::new(&path), 64, options).unwrap();
                mixed
                    .set_backend(crate::backend::Backend::Cuda, 0, 2)
                    .unwrap();
                mixed_sequence_matches_cpu(&cpu, &mixed, limit);
            }
        }
    }

    fn partition_sequence(gpu: &mut CudaModel, tokens: &[u32]) -> Vec<Vec<f32>> {
        let mut result = Vec::new();
        for groups in [
            vec![
                ForwardGroup {
                    slot: 0,
                    tokens: &tokens[..32],
                    start_pos: 0,
                },
                ForwardGroup {
                    slot: 1,
                    tokens: &tokens[3..19],
                    start_pos: 0,
                },
            ],
            vec![ForwardGroup {
                slot: 1,
                tokens: &tokens[19..20],
                start_pos: 16,
            }],
            vec![ForwardGroup {
                slot: 0,
                tokens: &tokens[23..29],
                start_pos: 23,
            }],
        ] {
            result.extend(
                gpu.forward(&groups, &vec![true; groups.len()])
                    .unwrap()
                    .into_iter()
                    .flatten(),
            );
        }
        result
    }

    #[test]
    #[ignore = "requires CUDA and LMRS_TEST_MODEL (0.6B); logical partitions on one GPU"]
    fn cuda_layer_partitions_preserve_slots_and_logits() {
        let path = std::env::var("LMRS_TEST_MODEL").unwrap();
        for kind in [KvType::F16, KvType::Q8] {
            let options = crate::options::ContextOptions {
                gpu_weight_type: GpuWeightType::Q8,
                kv_cache_type: kind,
                gpu_memory_mib: Some(2048),
                ram_memory_mib: Some(16384),
                ..Default::default()
            };
            let model =
                Model::open_with_options(std::path::Path::new(&path), 256, options).unwrap();
            let tokens = model
                .tok
                .encode(&"A river flows through the town. ".repeat(10));
            let mut single = CudaModel::new(&model, 0, 2).unwrap();
            let expected = partition_sequence(&mut single, &tokens);
            let mut plan = single.plan.clone();
            drop(single);
            let ctx = CudaContext::new(0).unwrap();
            ctx.synchronize().unwrap();
            let n = model.cfg.n_layers;
            plan.devices = (0..3)
                .map(|i| DeviceMemoryPlan {
                    recurrent_layers: 0,
                    index: 0,
                    name: format!("logical stage {i}"),
                    layer_start: i * n / 3,
                    layer_end: (i + 1) * n / 3,
                    kv_on_gpu: vec![i != 1; (i + 1) * n / 3 - i * n / 3],
                    weights_bytes: 0,
                    workspace_bytes: plan.workspace_gpu_bytes,
                    persistent_bytes: 0,
                    required_bytes: 0,
                    budget_bytes: 2 << 30,
                })
                .collect();
            let workers = plan
                .devices
                .iter()
                .map(|p| CudaWorker::load(&model, ctx.clone(), p, &plan, 2).unwrap())
                .collect::<Vec<_>>();
            let links = workers
                .windows(2)
                .map(|p| TransferLink::new(&p[0], &p[1], GpuTransfer::Host).unwrap())
                .collect();
            let mut split = CudaModel {
                plan,
                name: "logical partition test".into(),
                workers,
                links,
                executors: Vec::new(),
            };
            let actual = partition_sequence(&mut split, &tokens);
            for (a, b) in actual.iter().zip(&expected) {
                let worst = a
                    .iter()
                    .zip(b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst < 1e-5,
                    "partitioned {kind:?} logits differ by {worst}"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires two GPUs and LMRS_TEST_MODEL (0.6B); set LMRS_TEST_GPUS and LMRS_TEST_GPU_MIB"]
    fn cuda_two_physical_devices_match_cpu() {
        crate::bench::init_threads(4);
        let path = std::env::var("LMRS_TEST_MODEL").unwrap();
        let selection = std::env::var("LMRS_TEST_GPUS").unwrap_or_else(|_| "0,1".into());
        let selected =
            crate::backend::select_devices(&devices().unwrap(), Some(&selection), 0).unwrap();
        assert!(
            selected.len() >= 2,
            "this test requires at least two physical CUDA devices"
        );
        let cap = std::env::var("LMRS_TEST_GPU_MIB")
            .map(|s| s.parse::<usize>().unwrap())
            .unwrap_or(1024);
        let cpu = Model::open(std::path::Path::new(&path), 256).unwrap();
        let tokens = cpu
            .tok
            .encode(&"A river flows through the town. ".repeat(10));
        let mut cache = vec![cpu.new_cache(256).unwrap(), cpu.new_cache(256).unwrap()];
        let groups = [
            ForwardGroup {
                slot: 0,
                tokens: &tokens[..32],
                start_pos: 0,
            },
            ForwardGroup {
                slot: 1,
                tokens: &tokens[3..19],
                start_pos: 0,
            },
        ];
        let expected = cpu.forward(&mut cache, &groups, &[true, true]).unwrap();
        for split in [GpuSplit::Layer, GpuSplit::Tensor] {
            for transfer in [GpuTransfer::Host, GpuTransfer::Auto] {
                let options = crate::options::ContextOptions {
                    gpu_split: split,
                    gpu_devices: Some(selection.clone()),
                    gpu_memory_mib: Some(cap),
                    ram_memory_mib: Some(16384),
                    gpu_transfer: transfer,
                    gpu_weight_type: GpuWeightType::Q8,
                    ..Default::default()
                };
                let model =
                    Model::open_with_options(std::path::Path::new(&path), 256, options).unwrap();
                let mut gpu = CudaModel::new(&model, selected[0].index, 2).unwrap();
                assert_eq!(gpu.plan.devices.len(), selected.len());
                let actual = gpu.forward(&groups, &[true, true]).unwrap();
                for (a, b) in expected.iter().zip(&actual) {
                    compare_logits(a.as_ref().unwrap(), b.as_ref().unwrap());
                }
            }
        }
    }

    #[test]
    #[ignore = "requires two physical GPUs; generated hybrid fixture; set LMRS_TEST_GPUS/LMRS_TEST_GPU_MIB"]
    fn cuda_two_physical_devices_hybrid_modes_match_cpu() {
        crate::bench::init_threads(4);
        let selection = std::env::var("LMRS_TEST_GPUS").unwrap_or_else(|_| "0,1".into());
        let selected =
            crate::backend::select_devices(&devices().unwrap(), Some(&selection), 0).unwrap();
        assert!((2..=4).contains(&selected.len()));
        let cap = std::env::var("LMRS_TEST_GPU_MIB")
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(1024);
        let path = crate::test_fixture::hybrid_model(true);
        let cpu = Model::open(&path, 64).unwrap();
        let tokens: Vec<_> = (40..59).collect();
        let groups = [
            ForwardGroup {
                slot: 0,
                tokens: &tokens[..18],
                start_pos: 0,
            },
            ForwardGroup {
                slot: 1,
                tokens: &tokens[1..9],
                start_pos: 0,
            },
        ];
        let mut ck = vec![cpu.new_cache(64).unwrap(), cpu.new_cache(64).unwrap()];
        let expected = cpu.forward(&mut ck, &groups, &[true, true]).unwrap();
        for split in [GpuSplit::Layer, GpuSplit::Tensor, GpuSplit::Expert] {
            for transfer in [GpuTransfer::Host, GpuTransfer::Auto] {
                let options = crate::options::ContextOptions {
                    gpu_devices: Some(selection.clone()),
                    gpu_split: split,
                    gpu_transfer: transfer,
                    gpu_weight_type: GpuWeightType::Q8,
                    gpu_memory_mib: Some(cap),
                    ram_memory_mib: Some(2048),
                    ..Default::default()
                };
                let mut gpu = Model::open_with_options(&path, 64, options).unwrap();
                gpu.set_backend(crate::backend::Backend::Cuda, selected[0].index, 2)
                    .unwrap();
                assert_eq!(gpu.memory_plan.as_ref().unwrap().gpu_split, split);
                let mut kv = vec![gpu.new_cache(64).unwrap(), gpu.new_cache(64).unwrap()];
                let actual = gpu.forward(&mut kv, &groups, &[true, true]).unwrap();
                for (a, b) in expected.iter().zip(&actual) {
                    compare_logits(a.as_ref().unwrap(), b.as_ref().unwrap());
                }
            }
        }
    }

    #[test]
    #[ignore = "requires two physical GPUs; set LMRS_TEST_GPUS"]
    fn cuda_two_physical_devices_blas_cleanup() {
        let selection = std::env::var("LMRS_TEST_GPUS").unwrap_or_else(|_| "0,1".into());
        let selected =
            crate::backend::select_devices(&devices().unwrap(), Some(&selection), 0).unwrap();
        assert!(selected.len() >= 2);
        let owner = CudaContext::new(selected[0].index).unwrap();
        let other = CudaContext::new(selected[1].index).unwrap();
        let blas = BoundBlas::new(owner.default_stream()).unwrap();
        other.bind_to_thread().unwrap();
        drop(blas);
        owner.check_err().unwrap();
        other.check_err().unwrap();
        owner.synchronize().unwrap();
    }

    fn tiny_gpu(context: usize, slots: usize, hd: usize, kind: KvType, host: bool) -> CudaWorker {
        let cfg = ModelConfig {
            hidden_size: hd * 4,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 1,
            head_dim: hd,
            q_dim: hd * 4,
            kv_dim: hd,
            n_ff: hd * 8,
            vocab_size: 4,
            rms_eps: 1e-6,
            rope_theta: 10000.0,
            rope_dim: hd,
            context_len: context,
            tie_word_embeddings: true,
        };
        let options = crate::options::ContextOptions {
            kv_cache_type: kind,
            ram_offload: host,
            attention_block_size: 4096,
            ..Default::default()
        };
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let mut plan = MemoryPlan::build(
            &cfg,
            context,
            slots,
            &options,
            true,
            128,
            0,
            0,
            0,
            16 << 30,
            2 << 30,
        )
        .unwrap();
        let rows = slots * context;
        let cache = if host {
            plan.gpu_kv_layers = 0;
            plan.ram_kv_layers = 1;
            LayerCache::Ram(HostKv::new(rows, hd, kind).unwrap())
        } else if kind == KvType::Q8 {
            LayerCache::Q8 {
                k: stream.alloc_zeros(rows * hd.div_ceil(32) * 34).unwrap(),
                v: stream.alloc_zeros(rows * hd.div_ceil(32) * 34).unwrap(),
            }
        } else {
            LayerCache::F16 {
                k: stream.alloc_zeros(rows * hd).unwrap(),
                v: stream.alloc_zeros(rows * hd).unwrap(),
            }
        };
        CudaWorker {
            index: 0,
            cfg: cfg.clone(),
            hybrid: None,
            max_ctx: context,
            slots,
            blas: BoundBlas::new(stream.clone()).unwrap(),
            module: ctx.load_module(Ptx::from_src(PTX)).unwrap(),
            functions: Mutex::new(HashMap::new()),
            attention_scratch: Mutex::new(AttentionScratch::default()),
            embedding: Some(Matrix {
                data: MatrixData::F16(stream.alloc_zeros(cfg.hidden_size * 4).unwrap()),
                rows: 4,
                cols: cfg.hidden_size,
            }),
            output: None,
            output_norm: stream.clone_htod(&vec![1.0; cfg.hidden_size]).unwrap(),
            layers: vec![],
            rope: Rope::new(
                hd,
                10000.0,
                context,
                &crate::rope::RopeMetadata {
                    context,
                    original_context: context,
                    scaling: crate::options::RopeScaling::None,
                    factor: 1.0,
                    attention_factor: None,
                    interleaved: false,
                    temperature_scale: 0.0,
                    yarn_log_multiplier: None,
                },
                &options,
            )
            .unwrap(),
            cache: vec![cache],
            plan,
            stream,
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn cuda_reused_attention_workspace_overwrites_poisoned_state() {
        const CONTEXT: usize = 8192;
        for (kind, host) in [
            (KvType::F16, false),
            (KvType::Q8, false),
            (KvType::F16, true),
            (KvType::Q8, true),
        ] {
            let mut gpu = tiny_gpu(CONTEXT, 2, 64, kind, host);
            let positions = (0..2)
                .flat_map(|slot| (0..CONTEXT).map(move |pos| (slot, pos)))
                .collect::<Vec<_>>();
            let keys = (0..positions.len() * 64)
                .map(|i| f16::from_f32((i as f32 * 0.013).sin() * 0.2))
                .collect::<Vec<_>>();
            let values = (0..keys.len())
                .map(|i| f16::from_f32((i as f32 * 0.017).cos()))
                .collect::<Vec<_>>();
            let offsets = positions
                .iter()
                .map(|&(slot, pos)| ((slot * CONTEXT + pos) * 64) as u64)
                .collect::<Vec<_>>();
            let keys = gpu.stream.clone_htod(&keys).unwrap();
            let values = gpu.stream.clone_htod(&values).unwrap();
            let offsets = gpu.stream.clone_htod(&offsets).unwrap();
            gpu.write_cache(0, &keys, &values, &offsets, &positions)
                .unwrap();
            for (queries, start, slot) in [
                (32, 0, 0),
                (1, 8000, 1),
                (8, 4090, 0),
                (64, 4000, 1),
                (1, 7, 0),
            ] {
                let tokens = vec![0; queries];
                let groups = [ForwardGroup {
                    slot,
                    tokens: &tokens,
                    start_pos: start,
                }];
                let q = (0..queries * gpu.cfg.q_dim)
                    .map(|i| f16::from_f32((i as f32 * 0.019).sin()))
                    .collect::<Vec<_>>();
                let q = gpu.stream.clone_htod(&q).unwrap();
                let expected = gpu.attention(&q, &groups, 0, queries).unwrap();
                let expected = gpu.stream.clone_dtoh(&expected).unwrap();
                let reserved = {
                    let mut scratch = gpu.attention_scratch.lock().unwrap();
                    let bytes = scratch.bytes();
                    let AttentionScratch {
                        scores,
                        alpha,
                        heads,
                        maxima,
                        sums,
                        acc,
                        probs,
                    } = &mut *scratch;
                    for buffer in [scores, alpha, heads, maxima, sums, acc]
                        .into_iter()
                        .filter_map(Option::as_mut)
                    {
                        gpu.stream
                            .memcpy_htod(&vec![f32::NAN; buffer.len()], buffer)
                            .unwrap();
                    }
                    let probs = probs.as_mut().unwrap();
                    gpu.stream
                        .memcpy_htod(&vec![f16::from_f32(f32::NAN); probs.len()], probs)
                        .unwrap();
                    bytes
                };
                let actual = gpu.attention(&q, &groups, 0, queries).unwrap();
                let actual = gpu.stream.clone_dtoh(&actual).unwrap();
                assert_eq!(
                    expected, actual,
                    "kind={kind:?}, host={host}, queries={queries}, start={start}"
                );
                assert!(actual.iter().all(|value| value.to_f32().is_finite()));
                assert_eq!(gpu.attention_scratch.lock().unwrap().bytes(), reserved);
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn cuda_native_k_weights_match_reference() {
        let mut gpu = tiny_gpu(64, 2, 128, KvType::F16, false);
        let rows = 17;
        let cols = 512;
        for ty in [
            quant::GGML_TYPE_Q4_K,
            quant::GGML_TYPE_Q5_K,
            quant::GGML_TYPE_Q6_K,
        ] {
            let (be, bb) = quant::block_info(ty).unwrap();
            let mut seed = 1234567u32;
            let mut bytes = vec![0u8; rows * cols / be * bb];
            for block in bytes.chunks_exact_mut(bb) {
                for byte in block.iter_mut() {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *byte = (seed >> 24) as u8;
                }
                if ty == quant::GGML_TYPE_Q6_K {
                    for value in &mut block[192..208] {
                        *value = ((*value % 11) as i8 - 5) as u8;
                    }
                    block[208..210].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                } else {
                    block[..2].copy_from_slice(&f16::from_f32(0.007).to_le_bytes());
                    block[2..4].copy_from_slice(&f16::from_f32(0.003).to_le_bytes());
                }
            }
            let mut expected = vec![0f32; rows * cols];
            for (src, dst) in bytes.chunks_exact(bb).zip(expected.chunks_exact_mut(be)) {
                quant::dequant_block_scalar(ty, src, dst);
                for value in dst {
                    *value = f16::from_f32(*value).to_f32();
                }
            }
            let matrix = Matrix {
                data: MatrixData::KQuant {
                    data: gpu.stream.clone_htod(&bytes).unwrap(),
                    ty,
                },
                rows,
                cols,
            };
            if let MatrixData::KQuant { data, .. } = &matrix.data {
                let panel = gpu.dequant_k(&data.slice(..), ty, cols, rows).unwrap();
                let actual = gpu.stream.clone_dtoh(&panel).unwrap();
                for (actual, expected) in actual.iter().zip(&expected) {
                    assert_eq!(
                        actual.to_f32(),
                        *expected,
                        "K-quant dequantization type {ty}"
                    );
                }
            }
            for batch in [1, 3, 17] {
                let x: Vec<f16> = (0..batch * cols)
                    .map(|i| f16::from_f32((i as f32 * 0.07).cos()))
                    .collect();
                let input = gpu.stream.clone_htod(&x).unwrap();
                let out = gpu.linear_rows(&matrix, 3, 7, &input, batch).unwrap();
                let got = gpu.stream.clone_dtoh(&out).unwrap();
                for b in 0..batch {
                    for row in 0..7 {
                        let value: f64 = (0..cols)
                            .map(|c| {
                                expected[(row + 3) * cols + c] as f64 * x[b * cols + c].to_f64()
                            })
                            .sum();
                        assert!(
                            (got[b * 7 + row].to_f64() - value).abs() < 0.002 * (1.0 + value.abs()),
                            "K-quant GEMV/GEMM type {ty}, batch {batch}"
                        );
                    }
                }
            }
            gpu.cfg.hidden_size = cols;
            gpu.embedding = Some(matrix);
            let out = gpu.embed(&[3, 0, 16]).unwrap();
            let got = gpu.stream.clone_dtoh(&out).unwrap();
            for (row, id) in [3, 0, 16].into_iter().enumerate() {
                for col in 0..cols {
                    assert_eq!(got[row * cols + col].to_f32(), expected[id * cols + col]);
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn cuda_native_q8_weights_and_kv_match_reference() {
        let mut gpu = tiny_gpu(64, 2, 128, KvType::Q8, false);
        let rows = 17;
        let cols = 256;
        let mut host = crate::cache::HostTensor::new(rows, cols, KvType::Q8).unwrap();
        for r in 0..rows {
            host.write(
                r,
                &(0..cols)
                    .map(|i| ((r * 11 + i) as f32 * 0.09).sin())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        }
        let bytes = match &host.data {
            HostData::Q8(b) => b,
            _ => unreachable!(),
        };
        let matrix = Matrix {
            data: MatrixData::Q8(gpu.stream.clone_htod(bytes).unwrap()),
            rows,
            cols,
        };
        let expected_weights: Vec<f32> = host
            .read_f32(0, rows)
            .iter()
            .map(|&v| f16::from_f32(v).to_f32())
            .collect();
        for batch in [1, 3, 17] {
            let x: Vec<f16> = (0..batch * cols)
                .map(|i| f16::from_f32((i as f32 * 0.07).cos()))
                .collect();
            let x_dev = gpu.stream.clone_htod(&x).unwrap();
            let out = gpu.linear(&matrix, &x_dev, batch).unwrap();
            let got = gpu.stream.clone_dtoh(&out).unwrap();
            for b in 0..batch {
                for r in 0..rows {
                    let expected = (0..cols)
                        .map(|k| expected_weights[r * cols + k] as f64 * x[b * cols + k].to_f64())
                        .sum::<f64>() as f32;
                    assert!(
                        (got[b * rows + r].to_f32() - expected).abs()
                            < 0.002 * (1.0 + expected.abs())
                    );
                }
            }
        }
        gpu.cfg.hidden_size = cols;
        gpu.embedding = Some(matrix);
        let gathered = gpu.embed(&[3, 0, 16]).unwrap();
        let gathered = gpu.stream.clone_dtoh(&gathered).unwrap();
        for (row, id) in [3, 0, 16].into_iter().enumerate() {
            for col in 0..cols {
                assert_eq!(
                    gathered[row * cols + col].to_f32(),
                    expected_weights[id * cols + col]
                );
            }
        }
        let keys: Vec<f16> = (0..256)
            .map(|i| f16::from_f32((i as f32 * 0.031).sin() * 4.0))
            .collect();
        let vals: Vec<f16> = keys.iter().map(|v| f16::from_f32(-v.to_f32())).collect();
        let kd = gpu.stream.clone_htod(&keys).unwrap();
        let vd = gpu.stream.clone_htod(&vals).unwrap();
        let offsets = gpu
            .stream
            .clone_htod(&[3u64 * 128, (64 + 7) * 128])
            .unwrap();
        gpu.write_cache(0, &kd, &vd, &offsets, &[(0, 3), (1, 7)])
            .unwrap();
        let mut reference = HostKv::new(128, 128, KvType::Q8).unwrap();
        for (i, row) in [3, 71].into_iter().enumerate() {
            reference
                .k
                .write_half(row, &keys[i * 128..(i + 1) * 128])
                .unwrap();
            reference
                .v
                .write_half(row, &vals[i * 128..(i + 1) * 128])
                .unwrap();
        }
        if let (LayerCache::Q8 { k, v }, HostData::Q8(rk), HostData::Q8(rv)) =
            (&gpu.cache[0], &reference.k.data, &reference.v.data)
        {
            assert_eq!(&gpu.stream.clone_dtoh(k).unwrap(), rk);
            assert_eq!(&gpu.stream.clone_dtoh(v).unwrap(), rv);
        } else {
            panic!("Q8 fixture")
        }
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn cuda_attention_512k_tiled_and_ram_cache() {
        let context = 524288;
        for (kind, host, rising_scores) in [
            (KvType::F16, false, false),
            (KvType::Q8, true, false),
            (KvType::F16, false, true),
            (KvType::Q8, true, true),
        ] {
            let mut gpu = tiny_gpu(context, 1, 8, kind, host);
            let mut values = crate::cache::HostTensor::new(context, 8, kind).unwrap();
            let mut keys = crate::cache::HostTensor::new(context, 8, kind).unwrap();
            let row: Vec<f32> = (0..8).map(|d| d as f32 * 0.5).collect();
            for p in 0..context {
                values.write(p, &row).unwrap();
                if rising_scores {
                    let mut key = [0.0f32; 8];
                    key[0] = f16::from_f32(p as f32 / 8192.0).to_f32();
                    keys.write(p, &key).unwrap();
                }
            }
            values
                .write(
                    context - 1,
                    &row.iter().map(|v| v + 1000.0).collect::<Vec<_>>(),
                )
                .unwrap();
            let normal = values.read_f32(0, 1).to_vec();
            let last = values.read_f32(context - 1, 1).to_vec();
            // Independent dense f64 softmax, with the same staged key values.
            // Rising scores force rescaling at successive key-block boundaries.
            let decoded_keys = keys.read_f32(0, context);
            let scores: Vec<f64> = decoded_keys
                .chunks_exact(8)
                .map(|k| f16::from_f32(k[0]).to_f64() / 8f64.sqrt())
                .collect();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = scores.iter().map(|s| (s - maximum).exp()).sum();
            let last_weight = ((scores[context - 1] - maximum).exp() / sum) as f32;
            drop(decoded_keys);
            match &mut gpu.cache[0] {
                LayerCache::F16 { k, v } => {
                    if let (HostData::F16(kd), HostData::F16(vd)) = (&keys.data, &values.data) {
                        gpu.stream.memcpy_htod(kd, k).unwrap();
                        gpu.stream.memcpy_htod(vd, v).unwrap();
                    }
                }
                LayerCache::Ram(cache) => {
                    cache.k = keys;
                    cache.v = values;
                }
                _ => unreachable!(),
            }
            let q = gpu
                .stream
                .clone_htod(&vec![f16::ONE; 3 * gpu.cfg.q_dim])
                .unwrap();
            let group = [ForwardGroup {
                slot: 0,
                tokens: &[0, 0, 0],
                start_pos: context - 3,
            }];
            let out = gpu.attention(&q, &group, 0, 3).unwrap();
            let out = gpu.stream.clone_dtoh(&out).unwrap();
            for t in 0..3 {
                for h in 0..4 {
                    for d in 0..8 {
                        let normal = f16::from_f32(normal[d]).to_f32();
                        let last = f16::from_f32(last[d]).to_f32();
                        let expected = normal
                            + if t == 2 {
                                (last - normal) * last_weight
                            } else {
                                0.0
                            };
                        let tolerance = if d == 0 { 1e-4 } else { 0.002 };
                        assert!(
                            (out[t * gpu.cfg.q_dim + h * 8 + d].to_f32() - expected).abs()
                                < tolerance,
                            "kind={kind:?} rising={rising_scores} t={t} h={h} d={d}: got {} expected {expected}",
                            out[t * gpu.cfg.q_dim + h * 8 + d].to_f32()
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA and LMRS_TEST_MODEL (0.6B for resource-bounded checks)"]
    fn cuda_compact_and_offloaded_models_match_cpu() {
        use crate::options::ContextOptions;
        crate::bench::init_threads(4);
        let path = std::env::var("LMRS_TEST_MODEL").unwrap();
        let yarn = ContextOptions {
            rope_scaling: crate::options::RopeScaling::Yarn,
            rope_factor: Some(4.0),
            rope_original_ctx: Some(32768),
            ..Default::default()
        };
        let cpu =
            Model::open_with_options(std::path::Path::new(&path), 2048, yarn.clone()).unwrap();
        let tokens = cpu
            .tok
            .encode(&"A river flows through the town. ".repeat(70));
        let mut references = Vec::new();
        for kind in [KvType::F32, KvType::Q8] {
            let mut cpu_kv =
                vec![crate::model::KvCache::try_new(&cpu.cfg, 2048, kind, 256).unwrap()];
            let mut expected = Vec::new();
            for start in (0..tokens.len()).step_by(128) {
                let end = (start + 128).min(tokens.len());
                let last = end == tokens.len();
                let out = cpu
                    .forward(
                        &mut cpu_kv,
                        &[ForwardGroup {
                            slot: 0,
                            tokens: &tokens[start..end],
                            start_pos: start,
                        }],
                        &[last],
                    )
                    .unwrap();
                if last {
                    expected = out.into_iter().next().flatten().unwrap();
                }
            }
            references.push(expected);
        }
        let mut resident_results: Vec<Vec<f32>> = Vec::new();
        for (kind, offload) in [
            (KvType::F16, false),
            (KvType::Q8, false),
            (KvType::F16, true),
            (KvType::Q8, true),
        ] {
            let mut options = ContextOptions {
                gpu_weight_type: GpuWeightType::Q8,
                kv_cache_type: kind,
                ram_offload: offload,
                gpu_memory_mib: Some(2048),
                ram_memory_mib: Some(16384),
                attention_block_size: 256,
                ..yarn.clone()
            };
            if offload {
                let (weights, upload, scratch) = weight_memory(&cpu, GpuWeightType::Q8).unwrap();
                let plan = MemoryPlan::build(
                    &cpu.cfg,
                    2048,
                    2,
                    &options,
                    true,
                    weights,
                    cpu.gguf.mmap.len(),
                    upload,
                    scratch,
                    16 << 30,
                    2 << 30,
                )
                .unwrap();
                let per_layer = crate::memory::kv_layer_bytes(&cpu.cfg, 2048, 2, kind).unwrap();
                options.gpu_memory_mib = Some(
                    (plan.weights_gpu_bytes + plan.workspace_gpu_bytes + 2 * per_layer)
                        / (1024 * 1024),
                );
            }
            let mut gpu =
                Model::open_with_options(std::path::Path::new(&path), 2048, options).unwrap();
            gpu.set_backend(crate::backend::Backend::Cuda, 0, 2)
                .unwrap();
            assert_eq!(gpu.memory_plan.as_ref().unwrap().ram_kv_layers > 0, offload);
            let mut kv = vec![gpu.new_cache(2048).unwrap(), gpu.new_cache(2048).unwrap()];
            let mut result = Vec::new();
            for start in (0..tokens.len()).step_by(128) {
                let end = (start + 128).min(tokens.len());
                let last = end == tokens.len();
                let out = gpu
                    .forward(
                        &mut kv,
                        &[ForwardGroup {
                            slot: 1,
                            tokens: &tokens[start..end],
                            start_pos: start,
                        }],
                        &[last],
                    )
                    .unwrap();
                if last {
                    result = out.into_iter().next().flatten().unwrap();
                }
            }
            eprintln!("Variant {kind:?}, offload={offload}");
            let reference_index = usize::from(kind == KvType::Q8);
            compare_logits(&references[reference_index], &result);
            if offload {
                let error = resident_results[reference_index]
                    .iter()
                    .zip(&result)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(error < 1e-5, "resident/offload logits differ by {error}");
            } else {
                resident_results.push(result);
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA and LMRS_TEST_MODEL"]
    fn cuda_refuses_oversized_kv_before_allocation() {
        let path = std::env::var("LMRS_TEST_MODEL").unwrap();
        let model = Model::open(std::path::Path::new(&path), 40960).unwrap();
        let error = CudaModel::new(&model, 0, 256)
            .err()
            .expect("VRAM check must reject oversized KV");
        assert!(error.to_string().contains("VRAM"), "{error:#}");
    }

    fn compare_logits(cpu: &[f32], gpu: &[f32]) {
        compare_logits_with_limit(cpu, gpu, 0.025);
    }

    fn compare_logits_with_limit(cpu: &[f32], gpu: &[f32], variation_limit: f64) -> f64 {
        assert_eq!(cpu.len(), gpu.len());
        assert!(gpu.iter().all(|x| x.is_finite()));
        let max_error = cpu
            .iter()
            .zip(gpu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let rmse = (cpu
            .iter()
            .zip(gpu)
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / cpu.len() as f64)
            .sqrt();
        let probabilities = |v: &[f32]| {
            let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut p: Vec<f64> = v.iter().map(|x| ((*x - max) as f64).exp()).collect();
            let sum: f64 = p.iter().sum();
            for x in &mut p {
                *x /= sum;
            }
            p
        };
        let total_variation = probabilities(cpu)
            .iter()
            .zip(probabilities(gpu))
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>()
            / 2.0;
        eprintln!(
            "CPU/CUDA logits: max_abs={max_error:.6} rmse={rmse:.6} probability_TV={total_variation:.6}"
        );
        assert!(max_error < 0.5 && rmse < 0.08 && total_variation < variation_limit);
        total_variation
    }

    #[test]
    #[ignore = "requires CUDA and LMRS_TEST_MODEL"]
    fn cuda_model_matches_cpu_prefill_decode_and_prefix_reuse() {
        crate::bench::init_threads(4);
        let path = std::env::var("LMRS_TEST_MODEL").expect("set LMRS_TEST_MODEL");
        let cpu = Model::open(std::path::Path::new(&path), 256).unwrap();
        let mut gpu = Model::open(std::path::Path::new(&path), 256).unwrap();
        gpu.set_backend(crate::backend::Backend::Cuda, 0, 2)
            .unwrap();
        let mut cpu_kv = vec![cpu.new_cache(256).unwrap(), cpu.new_cache(256).unwrap()];
        let mut gpu_kv = vec![gpu.new_cache(256).unwrap(), gpu.new_cache(256).unwrap()];
        assert!(gpu_kv.iter().all(|k| k.storage.is_none()));
        let text = "A river flows through the town. The sky is blue. ".repeat(6);
        let tokens = cpu.tok.encode(&text);
        assert!(tokens.len() > 64);
        let groups = [
            ForwardGroup {
                slot: 0,
                tokens: &tokens[..16],
                start_pos: 0,
            },
            ForwardGroup {
                slot: 1,
                tokens: &tokens[5..13],
                start_pos: 0,
            },
        ];
        cpu.forward(&mut cpu_kv, &groups, &[false, false]).unwrap();
        gpu.forward(&mut gpu_kv, &groups, &[false, false]).unwrap();
        let groups = [
            ForwardGroup {
                slot: 0,
                tokens: &tokens[16..48],
                start_pos: 16,
            },
            ForwardGroup {
                slot: 1,
                tokens: &tokens[13..33],
                start_pos: 8,
            },
        ];
        let a = cpu.forward(&mut cpu_kv, &groups, &[true, true]).unwrap();
        let b = gpu.forward(&mut gpu_kv, &groups, &[true, true]).unwrap();
        for (a, b) in a.iter().zip(&b) {
            compare_logits(a.as_ref().unwrap(), b.as_ref().unwrap());
        }
        let next: Vec<u32> = a
            .iter()
            .map(|a| {
                a.as_ref()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .unwrap()
                    .0 as u32
            })
            .collect();
        let groups = [
            ForwardGroup {
                slot: 0,
                tokens: &next[..1],
                start_pos: 48,
            },
            ForwardGroup {
                slot: 1,
                tokens: &next[1..],
                start_pos: 28,
            },
        ];
        let a = cpu.forward(&mut cpu_kv, &groups, &[true, true]).unwrap();
        let b = gpu.forward(&mut gpu_kv, &groups, &[true, true]).unwrap();
        for (a, b) in a.iter().zip(&b) {
            compare_logits(a.as_ref().unwrap(), b.as_ref().unwrap());
        }
        // Reuse a shorter prefix, overwriting previous suffix state. Future
        // positions of the old request must not leak through causal attention.
        let groups = [ForwardGroup {
            slot: 0,
            tokens: &tokens[40..49],
            start_pos: 8,
        }];
        let a = cpu.forward(&mut cpu_kv, &groups, &[true]).unwrap();
        let b = gpu.forward(&mut gpu_kv, &groups, &[true]).unwrap();
        compare_logits(a[0].as_ref().unwrap(), b[0].as_ref().unwrap());
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn cuda_ptx_reductions_rope_and_elementwise_match_reference() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let module = ctx.load_module(Ptx::from_src(PTX)).unwrap();
        let input: Vec<f16> = (0..3 * 513)
            .map(|i| f16::from_f32((i as f32 * 0.017).sin()))
            .collect();
        let weights: Vec<f32> = (0..513)
            .map(|i| 0.8 + (i as f32 * 0.01).sin() * 0.1)
            .collect();
        let x = stream.clone_htod(&input).unwrap();
        let w = stream.clone_htod(&weights).unwrap();
        let mut y = stream.alloc_zeros::<f16>(input.len()).unwrap();
        let f = module.load_function("rms_norm").unwrap();
        unsafe {
            stream
                .launch_builder(&f)
                .arg(&x)
                .arg(&w)
                .arg(&mut y)
                .arg(&513u32)
                .arg(&1e-6f32)
                .launch(rows_grid(3).unwrap())
                .unwrap();
        }
        let actual = stream.clone_dtoh(&y).unwrap();
        for row in 0..3 {
            let values: Vec<f32> = input[row * 513..(row + 1) * 513]
                .iter()
                .map(|v| v.to_f32())
                .collect();
            let expected = crate::model::rmsnorm(&values, &weights, 1e-6);
            for (got, expected) in actual[row * 513..(row + 1) * 513].iter().zip(expected) {
                assert!((got.to_f32() - expected).abs() < 0.002);
            }
        }
        for name in ["residual", "silu_mul"] {
            let f = module.load_function(name).unwrap();
            let mut a = stream.clone_htod(&input).unwrap();
            unsafe {
                stream
                    .launch_builder(&f)
                    .arg(&mut a)
                    .arg(&x)
                    .arg(&(input.len() as u32))
                    .launch(grid(input.len()).unwrap())
                    .unwrap();
            }
            for (got, value) in stream.clone_dtoh(&a).unwrap().iter().zip(&input) {
                let v = value.to_f32();
                let expected = if name == "residual" {
                    v + v
                } else {
                    v * v / (1.0 + (-v).exp())
                };
                assert!((got.to_f32() - expected).abs() < 0.002);
            }
        }
        let f = module.load_function("causal_softmax").unwrap();
        let scores: Vec<f32> = (0..6 * 519)
            .map(|i| (i as f32 * 0.09).sin() * 4.0)
            .collect();
        let mut s = stream.clone_htod(&scores).unwrap();
        let mut probs = stream.alloc_zeros::<f16>(scores.len()).unwrap();
        unsafe {
            stream
                .launch_builder(&f)
                .arg(&mut s)
                .arg(&mut probs)
                .arg(&519u32)
                .arg(&510u32)
                .arg(&3u32)
                .launch(rows_grid(6).unwrap())
                .unwrap();
        }
        let got = stream.clone_dtoh(&probs).unwrap();
        for row in 0..6 {
            let valid = 511 + row % 3;
            let values = &scores[row * 519..row * 519 + valid];
            let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f64 = values.iter().map(|x| ((*x - max) as f64).exp()).sum();
            for col in 0..519 {
                let expected = if col < valid {
                    ((scores[row * 519 + col] - max) as f64).exp() / sum
                } else {
                    0.0
                };
                assert!((got[row * 519 + col].to_f64() - expected).abs() < 1e-5);
            }
        }
        let f = module.load_function("rope").unwrap();
        let mut q = stream.clone_htod(&input[..32]).unwrap();
        let cos: Vec<f32> = (0..16).map(|i| (i as f32 * 0.2).cos()).collect();
        let sin: Vec<f32> = (0..16).map(|i| (i as f32 * 0.2).sin()).collect();
        let cos_dev = stream.clone_htod(&cos).unwrap();
        let sin_dev = stream.clone_htod(&sin).unwrap();
        let pos = stream.clone_htod(&[0u32, 3]).unwrap();
        unsafe {
            stream
                .launch_builder(&f)
                .arg(&mut q)
                .arg(&cos_dev)
                .arg(&sin_dev)
                .arg(&pos)
                .arg(&8u32)
                .arg(&2u32)
                .arg(&2u32)
                .arg(&8u32)
                .arg(&0u32)
                .launch(grid(8).unwrap())
                .unwrap();
        }
        let got = stream.clone_dtoh(&q).unwrap();
        let mut expected: Vec<f32> = input[..32].iter().map(|x| x.to_f32()).collect();
        for t in 0..2 {
            for head in 0..2 {
                for pair in 0..2 {
                    let idx = t * 16 + head * 8 + pair;
                    let angle = [0, 3][t] * 2 + pair;
                    let a = input[idx].to_f32();
                    let b = input[idx + 2].to_f32();
                    expected[idx] = a * cos[angle] - b * sin[angle];
                    expected[idx + 2] = a * sin[angle] + b * cos[angle];
                }
            }
        }
        for (a, b) in got.iter().zip(expected) {
            assert!((a.to_f32() - b).abs() < 0.002);
        }
    }
}
