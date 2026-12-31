//! Pure multi-device layer placement. Each device must fit its own allocations;
//! aggregate free VRAM is never treated as a single allocation arena.
use crate::{
    backend::GpuInfo,
    memory::{DeviceMemoryPlan, MemoryPlan, RESERVE, budget, product},
    options::{ContextOptions, GpuLayerPolicy, GpuLayers, KvType},
};
use anyhow::{Context, Result, ensure};

#[derive(Clone, Debug)]
pub struct LayerMemory {
    pub weights: usize,
    pub kv: usize,
    pub persistent: usize,
}

pub struct PlacementInput<'a> {
    pub layers: &'a [LayerMemory],
    pub devices: &'a [GpuInfo],
    pub options: &'a ContextOptions,
    pub context: usize,
    pub slots: usize,
    pub embedding: usize,
    pub output: usize,
    pub tied_output: bool,
    pub workspace: usize,
    pub host_base: usize,
    pub available_ram: usize,
}

fn sum(items: impl IntoIterator<Item = usize>) -> Result<usize> {
    items.into_iter().try_fold(0usize, |a, b| {
        a.checked_add(b).context("placement size overflow")
    })
}

impl PlacementInput<'_> {
    pub fn build(&self) -> Result<MemoryPlan> {
        let o = self.options;
        o.validate()?;
        let n = self.layers.len();
        let g = self.devices.len();
        ensure!(
            self.context > 0 && self.slots > 0 && g > 0 && n >= g,
            "layer splitting requires 1..={n} GPUs, got {g}"
        );
        ensure!(
            o.kv_cache_type.resolved(true) != KvType::F32,
            "CUDA KV cache supports f16 or q8; f32 is CPU-only"
        );
        ensure!(
            o.gpu_memory_mib_per_device.is_empty() || o.gpu_memory_mib_per_device.len() == g,
            "per-GPU budgets must match the selected device count ({g})"
        );
        ensure!(
            o.gpu_layer_split.is_empty()
                || (o.gpu_layer_split.len() == g && sum(o.gpu_layer_split.iter().copied())? == n),
            "--gpu-layer-split must contain {g} positive counts summing to {n}"
        );
        let caps = self
            .devices
            .iter()
            .enumerate()
            .map(|(i, d)| {
                budget(
                    d.free_bytes,
                    o.gpu_memory_mib_per_device
                        .get(i)
                        .copied()
                        .or(o.gpu_memory_mib),
                    false,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let segment = |device: usize,
                       start: usize,
                       end: usize|
         -> Result<Option<(DeviceMemoryPlan, usize)>> {
            let embedding = if device == 0 { self.embedding } else { 0 };
            let output = if device + 1 == g && !(g == 1 && self.tied_output) {
                self.output
            } else {
                0
            };
            let weights = sum(self.layers[start..end]
                .iter()
                .map(|l| l.weights)
                .chain([embedding, output]))?;
            let persistent = sum(self.layers[start..end].iter().map(|l| l.persistent))?;
            let mut used = sum([weights, persistent, self.workspace])?;
            if used > caps[device] {
                return Ok(None);
            }
            let mut offloaded = 0usize;
            let mut kv_on_gpu = Vec::with_capacity(end - start);
            for layer in &self.layers[start..end] {
                let fits = layer.kv <= caps[device] - used;
                if fits {
                    used += layer.kv;
                } else if o.ram_offload {
                    offloaded = sum([offloaded, layer.kv])?;
                } else {
                    return Ok(None);
                }
                kv_on_gpu.push(fits);
            }
            Ok(Some((
                DeviceMemoryPlan {
                    recurrent_layers: self.layers[start..end]
                        .iter()
                        .filter(|l| l.kv == 0 && l.persistent > 0)
                        .count(),
                    index: self.devices[device].index,
                    name: self.devices[device].name.clone(),
                    layer_start: start,
                    layer_end: end,
                    kv_on_gpu,
                    weights_bytes: weights,
                    workspace_bytes: self.workspace,
                    persistent_bytes: persistent,
                    required_bytes: used,
                    budget_bytes: caps[device],
                },
                offloaded,
            )))
        };
        // Minimize RAM traffic first, then balance contiguous layer counts.
        // Dynamic programming handles asymmetric cards and endpoint matrices.
        let mut costs = vec![vec![None::<(usize, usize)>; n + 1]; g + 1];
        let mut previous = vec![vec![None::<usize>; n + 1]; g + 1];
        costs[0][0] = Some((0, 0));
        let fixed = &o.gpu_layer_split;
        let mut fixed_start = 0usize;
        for device in 0..g {
            for start in 0..n {
                let Some((ram, imbalance)) = costs[device][start] else {
                    continue;
                };
                if !fixed.is_empty() && start != fixed_start {
                    continue;
                }
                for end in start + 1..=n - (g - device - 1) {
                    if !fixed.is_empty() && end != start + fixed[device] {
                        continue;
                    }
                    let Some((_, offloaded)) = segment(device, start, end)? else {
                        continue;
                    };
                    let score = (
                        sum([ram, offloaded])?,
                        sum([imbalance, product(&[end - start, end - start])?])?,
                    );
                    if costs[device + 1][end].is_none_or(|old| score < old) {
                        costs[device + 1][end] = Some(score);
                        previous[device + 1][end] = Some(start);
                    }
                }
            }
            if !fixed.is_empty() {
                fixed_start += fixed[device];
            }
        }
        let (ram_kv,_)=costs[g][n].with_context(||format!("no layer placement fits the per-device VRAM budgets for {g} GPU(s); enable RAM KV offload, use compact weights/KV, select other GPUs or lower context/slots"))?;
        let mut devices = Vec::with_capacity(g);
        let mut end = n;
        for device in (0..g).rev() {
            let start = previous[device + 1][end].context("invalid placement predecessor")?;
            devices.push(
                segment(device, start, end)?
                    .context("invalid selected segment")?
                    .0,
            );
            end = start;
        }
        devices.reverse();
        let ram_budget = budget(self.available_ram, o.ram_memory_mib, true)?;
        let required_ram = sum([self.host_base, ram_kv, product(&[g - 1, RESERVE])?])?;
        ensure!(
            required_ram <= ram_budget,
            "placement needs about {} RAM, budget {}",
            crate::hardware::human_bytes(required_ram as u64),
            crate::hardware::human_bytes(ram_budget as u64)
        );
        Ok(MemoryPlan {
            cpu_layers: 0,
            gpu_layers: n,
            weights_cpu_bytes: 0,
            gpu_split: crate::options::GpuSplit::Layer,
            row_split: Vec::new(),
            kv_type: o.kv_cache_type.resolved(true),
            gpu_weight_type: o.gpu_weight_type,
            context: self.context,
            slots: self.slots,
            gpu_kv_layers: devices
                .iter()
                .flat_map(|d| &d.kv_on_gpu)
                .zip(self.layers)
                .filter(|(v, l)| **v && l.kv > 0)
                .count(),
            ram_kv_layers: devices
                .iter()
                .flat_map(|d| &d.kv_on_gpu)
                .filter(|&&v| !v)
                .count(),
            kv_bytes: sum(self.layers.iter().map(|l| l.kv))?,
            recurrent_bytes: sum(self.layers.iter().map(|l| l.persistent))?,
            weights_gpu_bytes: sum(devices.iter().map(|d| d.weights_bytes))?,
            workspace_gpu_bytes: sum(devices.iter().map(|d| d.workspace_bytes))?,
            required_gpu_bytes: sum(devices.iter().map(|d| d.required_bytes))?,
            gpu_budget_bytes: sum(caps)?,
            required_ram_bytes: required_ram,
            ram_budget_bytes: ram_budget,
            attention_block_size: o.attention_block_size.min(self.context),
            devices,
        })
    }

    /// Keep a CPU prefix in RAM and a contiguous suffix on one GPU. Automatic
    /// placement maximizes GPU layer count without shrinking context or slots.
    pub fn build_mixed(
        &self,
        host_layer_weights: &[usize],
        host_embedding: usize,
        host_workspace: usize,
    ) -> Result<MemoryPlan> {
        self.options.validate()?;
        let n = self.layers.len();
        ensure!(
            self.devices.len() == 1,
            "--gpu-layers auto/N requires exactly one GPU"
        );
        ensure!(
            host_layer_weights.len() == n && n > 0,
            "invalid CPU/GPU layer costs"
        );
        let prefixes = match self.options.gpu_layers {
            GpuLayers::Count(count) => {
                ensure!(
                    count > 0 && count <= n,
                    "GPU layer count must be within 1..={n}"
                );
                n - count..n - count + 1
            }
            GpuLayers::Policy(GpuLayerPolicy::Auto) => 0..n,
            GpuLayers::Policy(GpuLayerPolicy::All) => 0..1,
        };
        let mut last_error = None;
        for cpu_layers in prefixes {
            let prefix = &self.layers[..cpu_layers];
            let cpu_kv = sum(prefix.iter().map(|l| l.kv))?;
            let cpu_state = sum(prefix.iter().map(|l| l.persistent))?;
            let cpu_weights = if cpu_layers == 0 {
                0
            } else {
                sum(host_layer_weights[..cpu_layers]
                    .iter()
                    .copied()
                    .chain([host_embedding]))?
            };
            let host_base = sum([
                self.host_base,
                cpu_weights,
                cpu_kv,
                cpu_state,
                if cpu_layers > 0 { host_workspace } else { 0 },
            ])?;
            let input = PlacementInput {
                layers: &self.layers[cpu_layers..],
                devices: self.devices,
                options: self.options,
                context: self.context,
                slots: self.slots,
                embedding: if cpu_layers == 0 { self.embedding } else { 0 },
                output: self.output,
                tied_output: cpu_layers == 0 && self.tied_output,
                workspace: self.workspace,
                host_base,
                available_ram: self.available_ram,
            };
            match input.build() {
                Ok(mut plan) => {
                    plan.cpu_layers = cpu_layers;
                    plan.gpu_layers = n - cpu_layers;
                    plan.weights_cpu_bytes = cpu_weights;
                    plan.ram_kv_layers += prefix.iter().filter(|l| l.kv > 0).count();
                    plan.kv_bytes = sum([plan.kv_bytes, cpu_kv])?;
                    plan.recurrent_bytes = sum([plan.recurrent_bytes, cpu_state])?;
                    for device in &mut plan.devices {
                        device.layer_start += cpu_layers;
                        device.layer_end += cpu_layers;
                    }
                    return Ok(plan);
                }
                Err(error) => last_error = Some(error),
            }
        }
        Err(last_error.unwrap_or_else(|| anyhow::anyhow!("no mixed placement candidates")))
            .context("no CPU/GPU placement fits RAM/VRAM; adjust GPU layers, memory budgets, KV format or context/slots, or select --backend cpu")
    }
}

/// One matrix split by rows, or an expert stack split by complete experts.
pub struct ShardMemory {
    pub units: usize,
    pub unit_bytes: usize,
}

pub fn unit_range(weights: &[usize], units: usize, index: usize) -> Result<std::ops::Range<usize>> {
    ensure!(index < weights.len(), "shard index out of range");
    let total = sum(weights.iter().copied())?;
    ensure!(total > 0, "empty tensor split");
    let before = sum(weights[..index].iter().copied())?;
    Ok(((units as u128 * before as u128) / total as u128) as usize
        ..((units as u128 * (before + weights[index]) as u128) / total as u128) as usize)
}

/// Row/expert-parallel execution keeps activations, endpoint matrices, norms
/// and attention/recurrent caches on the primary GPU. Matrix shards use the
/// remaining per-device capacity, with whole-expert granularity for MoE.
pub fn parallel_plan(
    input: &PlacementInput<'_>,
    matrices: &[ShardMemory],
    mode: crate::options::GpuSplit,
) -> Result<MemoryPlan> {
    use crate::options::GpuSplit;
    let o = input.options;
    o.validate()?;
    ensure!(
        matches!(mode, GpuSplit::Tensor | GpuSplit::Expert),
        "invalid parallel split mode"
    );
    ensure!(
        !input.devices.is_empty() && !matrices.is_empty(),
        "parallel execution needs devices and sharded matrices"
    );
    ensure!(
        o.gpu_layer_split.is_empty(),
        "--gpu-layer-split applies only to layer mode"
    );
    let count = input.devices.len();
    let layers = input.layers.len();
    ensure!(
        input.context > 0
            && input.slots > 0
            && layers > 0
            && matrices.iter().all(|m| m.units > 0 && m.unit_bytes > 0),
        "invalid parallel placement dimensions"
    );
    ensure!(
        o.gpu_memory_mib_per_device.is_empty() || o.gpu_memory_mib_per_device.len() == count,
        "per-GPU budgets must match selected devices"
    );
    ensure!(
        o.kv_cache_type.resolved(true) != KvType::F32,
        "CUDA KV cache supports f16 or q8; f32 is CPU-only"
    );
    let caps = input
        .devices
        .iter()
        .enumerate()
        .map(|(i, d)| {
            budget(
                d.free_bytes,
                o.gpu_memory_mib_per_device
                    .get(i)
                    .copied()
                    .or(o.gpu_memory_mib),
                false,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let sharded = sum(matrices
        .iter()
        .map(|m| product(&[m.units, m.unit_bytes]))
        .collect::<Result<Vec<_>>>()?)?;
    let fixed = sum(input.layers.iter().map(|l| l.weights))?
        .checked_sub(sharded)
        .context("sharded weights exceed model weights")?;
    let fixed = sum([
        fixed,
        input.embedding,
        if input.tied_output { 0 } else { input.output },
    ])?;
    let persistent = sum(input.layers.iter().map(|l| l.persistent))?;
    let ram_budget = budget(input.available_ram, o.ram_memory_mib, true)?;
    for keep in (0..=layers).rev() {
        if keep != layers && !o.ram_offload {
            break;
        }
        let kv_on_gpu: Vec<_> = input
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| l.kv == 0 || i < keep)
            .collect();
        let resident = sum(input
            .layers
            .iter()
            .zip(&kv_on_gpu)
            .filter(|(_, on)| **on)
            .map(|(l, _)| l.kv))?;
        let ram_kv = sum(input
            .layers
            .iter()
            .zip(&kv_on_gpu)
            .filter(|(_, on)| !**on)
            .map(|(l, _)| l.kv))?;
        let mut bases = vec![input.workspace; count];
        bases[0] = sum([bases[0], fixed, persistent, resident])?;
        let Some(spare) = caps
            .iter()
            .zip(&bases)
            .map(|(cap, base)| cap.checked_sub(*base))
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        if sum(spare.iter().copied())? < sharded {
            continue;
        }
        let mut assigned = vec![0usize; count];
        for matrix in matrices {
            for i in 0..count {
                assigned[i] = sum([
                    assigned[i],
                    product(&[
                        unit_range(&spare, matrix.units, i)?.len(),
                        matrix.unit_bytes,
                    ])?,
                ])?;
            }
        }
        let used = bases
            .iter()
            .zip(&assigned)
            .map(|(base, weights)| sum([*base, *weights]))
            .collect::<Result<Vec<_>>>()?;
        if used.iter().zip(&caps).any(|(used, cap)| used > cap) {
            continue;
        }
        let required_ram = sum([input.host_base, ram_kv, product(&[count - 1, RESERVE])?])?;
        if required_ram > ram_budget {
            continue;
        }
        let devices = input
            .devices
            .iter()
            .enumerate()
            .map(|(i, d)| DeviceMemoryPlan {
                index: d.index,
                name: d.name.clone(),
                layer_start: 0,
                layer_end: layers,
                kv_on_gpu: if i == 0 {
                    kv_on_gpu.clone()
                } else {
                    Vec::new()
                },
                recurrent_layers: if i == 0 {
                    input
                        .layers
                        .iter()
                        .filter(|l| l.kv == 0 && l.persistent > 0)
                        .count()
                } else {
                    0
                },
                weights_bytes: assigned[i] + if i == 0 { fixed } else { 0 },
                workspace_bytes: input.workspace,
                persistent_bytes: if i == 0 { persistent } else { 0 },
                required_bytes: used[i],
                budget_bytes: caps[i],
            })
            .collect::<Vec<_>>();
        return Ok(MemoryPlan {
            cpu_layers: 0,
            gpu_layers: layers,
            weights_cpu_bytes: 0,
            gpu_split: mode,
            row_split: spare,
            kv_type: o.kv_cache_type.resolved(true),
            gpu_weight_type: o.gpu_weight_type,
            context: input.context,
            slots: input.slots,
            gpu_kv_layers: input
                .layers
                .iter()
                .zip(&kv_on_gpu)
                .filter(|(l, on)| l.kv > 0 && **on)
                .count(),
            ram_kv_layers: kv_on_gpu.iter().filter(|&&on| !on).count(),
            kv_bytes: sum(input.layers.iter().map(|l| l.kv))?,
            recurrent_bytes: persistent,
            weights_gpu_bytes: sum(devices.iter().map(|d| d.weights_bytes))?,
            workspace_gpu_bytes: product(&[count, input.workspace])?,
            required_gpu_bytes: sum(used)?,
            required_ram_bytes: required_ram,
            gpu_budget_bytes: sum(caps.iter().copied())?,
            ram_budget_bytes: ram_budget,
            attention_block_size: o.attention_block_size.min(input.context),
            devices,
        });
    }
    anyhow::bail!(
        "no {mode:?} placement fits the per-device VRAM/RAM budgets; choose layer splitting, enable RAM KV offload, or reduce context/slots"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_placement_preserves_context_and_accounts_for_both_memories() {
        let devices = [GpuInfo {
            index: 0,
            name: "small GPU".into(),
            free_bytes: 300,
            total_bytes: 300,
            compute_major: 6,
            compute_minor: 1,
        }];
        let mut layers = vec![
            LayerMemory {
                weights: 100,
                kv: 20,
                persistent: 0
            };
            4
        ];
        layers[0].kv = 0;
        layers[0].persistent = 30;
        let mut options = ContextOptions {
            gpu_layers: GpuLayers::Policy(GpuLayerPolicy::Auto),
            ..Default::default()
        };
        let plan = |options: &ContextOptions, available_ram| {
            PlacementInput {
                layers: &layers,
                devices: &devices,
                options,
                context: 45000,
                slots: 2,
                embedding: 20,
                output: 20,
                tied_output: true,
                workspace: 20,
                host_base: 100,
                available_ram,
            }
            .build_mixed(&[80; 4], 20, 50)
        };
        let p = plan(&options, 10000).unwrap();
        assert_eq!((p.cpu_layers, p.gpu_layers), (2, 2));
        assert_eq!((p.context, p.slots), (45000, 2));
        assert_eq!((p.devices[0].layer_start, p.devices[0].layer_end), (2, 4));
        assert_eq!(p.weights_cpu_bytes, 180);
        assert_eq!(p.weights_gpu_bytes, 220);
        assert_eq!((p.required_ram_bytes, p.required_gpu_bytes), (380, 280));
        assert_eq!((p.ram_kv_layers, p.gpu_kv_layers), (1, 2));
        assert_eq!((p.kv_bytes, p.recurrent_bytes), (60, 30));
        assert!(plan(&options, 400).is_err());
        options.gpu_layers = GpuLayers::Count(3);
        assert!(plan(&options, 10000).is_err());
        options.gpu_layers = GpuLayers::Count(1);
        assert_eq!(plan(&options, 10000).unwrap().cpu_layers, 3);
        options.gpu_layers = GpuLayers::Count(5);
        assert!(plan(&options, 10000).is_err());
        options.gpu_layers = GpuLayers::default();
        assert!(plan(&options, 10000).is_err());
    }

    #[test]
    fn tensor_shards_cover_units_and_respect_primary_cache_budget() {
        for units in [1, 3, 33, 256] {
            let ranges = (0..3)
                .map(|i| unit_range(&[1, 2, 3], units, i).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(ranges[0].start, 0);
            assert_eq!(ranges[2].end, units);
            assert_eq!(ranges[0].end, ranges[1].start);
            assert_eq!(ranges[1].end, ranges[2].start);
        }
        let devices = [
            GpuInfo {
                index: 0,
                free_bytes: 500,
                total_bytes: 500,
                name: "primary".into(),
                compute_major: 7,
                compute_minor: 0,
            },
            GpuInfo {
                index: 1,
                free_bytes: 400,
                total_bytes: 400,
                name: "peer".into(),
                compute_major: 7,
                compute_minor: 0,
            },
        ];
        let layers = vec![
            LayerMemory {
                weights: 100,
                kv: 30,
                persistent: 0
            };
            4
        ];
        let options = ContextOptions::default();
        let input = PlacementInput {
            layers: &layers,
            devices: &devices,
            options: &options,
            context: 256,
            slots: 1,
            embedding: 20,
            output: 20,
            tied_output: false,
            workspace: 20,
            host_base: RESERVE,
            available_ram: 4 << 30,
        };
        let p = parallel_plan(
            &input,
            &[ShardMemory {
                units: 40,
                unit_bytes: 10,
            }],
            crate::options::GpuSplit::Tensor,
        )
        .unwrap();
        assert_eq!(p.gpu_kv_layers, 4);
        assert_eq!(p.weights_gpu_bytes, 440);
        assert_eq!(p.devices[1].kv_on_gpu.len(), 0);
        assert!(p.devices.iter().all(|d| d.required_bytes <= d.budget_bytes));
    }
    #[test]
    fn asymmetric_placement_enforces_each_budget_and_endpoints() {
        let gpu = |index, free_bytes| GpuInfo {
            index,
            free_bytes,
            total_bytes: 1000,
            name: "test".into(),
            compute_major: 7,
            compute_minor: 0,
        };
        let devices = [gpu(2, 280), gpu(0, 620)];
        let layers = vec![
            LayerMemory {
                weights: 90,
                kv: 20,
                persistent: 0
            };
            6
        ];
        let options = ContextOptions::default();
        let mut input = PlacementInput {
            layers: &layers,
            devices: &devices,
            options: &options,
            context: 256,
            slots: 1,
            embedding: 30,
            output: 70,
            tied_output: false,
            workspace: 10,
            host_base: 100,
            available_ram: 4 << 30,
        };
        let p = input.build().unwrap();
        assert_eq!(
            p.devices
                .iter()
                .map(|d| d.layer_end - d.layer_start)
                .collect::<Vec<_>>(),
            [2, 4]
        );
        assert_eq!(p.devices[0].index, 2);
        assert!(p.devices.iter().all(|d| d.required_bytes <= d.budget_bytes));
        // Aggregate capacity cannot rescue an endpoint that exceeds its GPU.
        input.embedding = 300;
        assert!(input.build().is_err());
        input.embedding = 30;
        let fixed = ContextOptions {
            gpu_layer_split: vec![3, 3],
            ..options.clone()
        };
        input.options = &fixed;
        assert!(input.build().is_err());
    }

    #[test]
    fn offload_is_explicit_and_ram_is_not_double_counted() {
        let devices = vec![
            GpuInfo {
                index: 0,
                free_bytes: 220,
                total_bytes: 1000,
                name: "a".into(),
                compute_major: 7,
                compute_minor: 0,
            },
            GpuInfo {
                index: 1,
                free_bytes: 220,
                total_bytes: 1000,
                name: "b".into(),
                compute_major: 7,
                compute_minor: 0,
            },
        ];
        let layers = vec![
            LayerMemory {
                weights: 50,
                kv: 100,
                persistent: 0
            };
            4
        ];
        let options = ContextOptions::default();
        let input = |o: &ContextOptions| {
            PlacementInput {
                layers: &layers,
                devices: &devices,
                options: o,
                context: 256,
                slots: 1,
                embedding: 10,
                output: 10,
                tied_output: true,
                workspace: 10,
                host_base: RESERVE,
                available_ram: 4 << 30,
            }
            .build()
        };
        assert!(input(&options).is_err());
        let offload = ContextOptions {
            ram_offload: true,
            ..options.clone()
        };
        let p = input(&offload).unwrap();
        assert_eq!(p.ram_kv_layers, 2);
        assert_eq!(p.required_ram_bytes, 2 * RESERVE + 200);
        let limited = ContextOptions {
            ram_memory_mib: Some(1),
            ..offload
        };
        assert!(input(&limited).is_err());
    }
}
