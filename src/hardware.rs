use crate::config;
use anyhow::Result;
use std::fs;
use std::path::Path;

/// Detected hardware properties used to recommend models and tune compute.
#[derive(Debug, Clone)]
pub struct Hardware {
    pub cpu_model: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub avx512vnni: bool,
    pub avx_vnni: bool,
    pub mem_total_bytes: u64,
    pub mem_available_bytes: u64,
    pub disk_free_bytes: u64,
}

impl Hardware {
    pub fn detect() -> Self {
        let cpuinfo = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let mut cpu_model = String::new();
        let mut physical_cores = 0usize;
        let mut flags = String::new();
        for line in cpuinfo.lines() {
            if let Some((key, value)) = line.split_once(':') {
                let key = key.trim();
                let value = value.trim();
                if key == "model name" && cpu_model.is_empty() {
                    cpu_model = value.to_string();
                } else if key == "cpu cores" {
                    // Each physical package reports its core count once per logical CPU.
                    physical_cores = physical_cores.max(value.parse().unwrap_or(0));
                } else if key == "flags" && flags.is_empty() {
                    flags = value.to_string();
                }
            }
        }
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        physical_cores = physical_core_count(&cpuinfo)
            .max(physical_cores)
            .min(logical_cores);
        if physical_cores == 0 {
            physical_cores = logical_cores;
        }
        let has = |f: &str| flags.split_whitespace().any(|x| x == f);
        let (mem_total_bytes, host_available) = read_meminfo();
        let mem_available_bytes = cgroup_available_memory(
            &fs::read_to_string("/proc/self/cgroup").unwrap_or_default(),
            &fs::read_to_string("/proc/self/mountinfo").unwrap_or_default(),
            host_available,
            |path| fs::read_to_string(path).ok(),
        );
        let disk_free_bytes = disk_free(config::models_dir().ok().as_deref());
        Self {
            cpu_model,
            physical_cores,
            logical_cores,
            avx2: has("avx2"),
            fma: has("fma"),
            avx512f: has("avx512f"),
            avx512vnni: has("avx512_vnni"),
            avx_vnni: has("avx_vnni"),
            mem_total_bytes,
            mem_available_bytes,
            disk_free_bytes,
        }
    }

    /// Measured effective memory read bandwidth in GB/s, used to estimate
    /// token generation throughput for models whose weights are streamed once
    /// per token.
    pub fn est_bandwidth_gbps(&self) -> f64 {
        static BW: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
        *BW.get_or_init(|| {
            let threads = self.logical_cores.max(1);
            probe_read_bandwidth_gbps(threads)
        })
    }

    /// Estimated decode throughput (tokens/s) for a model of `size_bytes`.
    pub fn est_tokens_per_sec(&self, size_bytes: u64) -> f64 {
        let effective_gbps = self.est_bandwidth_gbps() * 0.9;
        effective_gbps / (size_bytes as f64 / 1e9)
    }

    pub fn default_threads(&self) -> usize {
        // SMT siblings help hide memory latency on bandwidth-bound GEMV.
        self.logical_cores.max(1)
    }

    pub fn summary_lines(&self) -> Vec<String> {
        self.summary_lines_with_gpus(true)
    }

    pub fn summary_lines_with_gpus(&self, include_gpus: bool) -> Vec<String> {
        let mut lines = Vec::new();
        lines.push(format!(
            "CPU: {} ({} cores / {} threads)",
            if self.cpu_model.is_empty() {
                "unknown"
            } else {
                &self.cpu_model
            },
            self.physical_cores,
            self.logical_cores
        ));
        let mut simd = Vec::new();
        if self.avx2 {
            simd.push("AVX2");
        }
        if self.fma {
            simd.push("FMA");
        }
        if self.avx512f {
            simd.push("AVX-512F");
        }
        if self.avx512vnni {
            simd.push("AVX-512 VNNI");
        }
        if self.avx_vnni {
            simd.push("AVX-VNNI");
        }
        lines.push(format!(
            "SIMD: {}",
            if simd.is_empty() {
                "scalar only".to_string()
            } else {
                simd.join(", ")
            }
        ));
        lines.push(format!(
            "RAM: {:.1} GiB total, {:.1} GiB available to this process",
            self.mem_total_bytes as f64 / 1024.0 / 1024.0 / 1024.0,
            self.mem_available_bytes as f64 / 1024.0 / 1024.0 / 1024.0
        ));
        lines.push(format!(
            "Disk free (data dir): {:.1} GiB",
            self.disk_free_bytes as f64 / 1024.0 / 1024.0 / 1024.0
        ));
        if include_gpus {
            match crate::backend::devices() {
                Ok(gpus) if !gpus.is_empty() => {
                    for gpu in gpus {
                        lines.push(format!(
                            "CUDA {}: {} (SM {}.{}, {} free / {} VRAM)",
                            gpu.index,
                            gpu.name,
                            gpu.compute_major,
                            gpu.compute_minor,
                            human_bytes(gpu.free_bytes as u64),
                            human_bytes(gpu.total_bytes as u64)
                        ));
                    }
                }
                Ok(_) => lines.push("CUDA: no available GPU (or CPU-only build)".to_string()),
                Err(err) => lines.push(format!("CUDA unavailable: {err:#}")),
            }
        }
        lines.push(format!(
            "Estimated memory bandwidth: ~{:.0} GB/s -> ~{:.1} tok/s for models whose weights are read once per token",
            self.est_bandwidth_gbps(),
            self.est_bandwidth_gbps() * 0.9
        ));
        lines
    }
}

fn physical_core_count(cpuinfo: &str) -> usize {
    let mut cores = std::collections::HashSet::new();
    for cpu in cpuinfo.split("\n\n") {
        let mut socket = "0";
        let mut core = None;
        for line in cpu.lines() {
            if let Some((key, value)) = line.split_once(':') {
                match key.trim() {
                    "physical id" => socket = value.trim(),
                    "core id" => core = Some(value.trim()),
                    _ => {}
                }
            }
        }
        if let Some(core) = core {
            cores.insert((socket, core));
        }
    }
    cores.len()
}

fn cgroup_available_memory(
    membership: &str,
    mounts: &str,
    host_available: u64,
    read: impl Fn(&Path) -> Option<String>,
) -> u64 {
    let Some(group) = membership.lines().find_map(|line| line.strip_prefix("0::")) else {
        return host_available;
    };
    let group = Path::new(group);
    if group
        .components()
        .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return host_available;
    }
    let unescape = |value: &str| {
        value
            .replace("\\040", " ")
            .replace("\\011", "\t")
            .replace("\\012", "\n")
            .replace("\\134", "\\")
    };
    let mut available = host_available;
    for mount in mounts.lines() {
        let Some((fields, filesystem)) = mount.split_once(" - ") else {
            continue;
        };
        if filesystem.split_whitespace().next() != Some("cgroup2") {
            continue;
        }
        let fields = fields.split_whitespace().collect::<Vec<_>>();
        if fields.len() < 5 {
            continue;
        }
        let root = unescape(fields[3]);
        let mountpoint = std::path::PathBuf::from(unescape(fields[4]));
        let Ok(relative) = group.strip_prefix(&root) else {
            continue;
        };
        let mut directory = mountpoint.join(relative);
        while directory.starts_with(&mountpoint) {
            let usage =
                read(&directory.join("memory.current")).and_then(|s| s.trim().parse::<u64>().ok());
            if let Some(usage) = usage {
                let inactive = read(&directory.join("memory.stat"))
                    .and_then(|stat| {
                        stat.lines().find_map(|line| {
                            let (key, value) = line.split_once(' ')?;
                            (key == "inactive_file")
                                .then(|| value.trim().parse::<u64>().ok())
                                .flatten()
                        })
                    })
                    .unwrap_or(0)
                    .min(usage);
                for name in ["memory.max", "memory.high"] {
                    if let Some(limit) =
                        read(&directory.join(name)).and_then(|s| s.trim().parse::<u64>().ok())
                    {
                        available =
                            available.min(limit.saturating_sub(usage.saturating_sub(inactive)));
                    }
                }
            }
            if directory == mountpoint || !directory.pop() {
                break;
            }
        }
    }
    available
}

#[cfg(test)]
mod resource_tests {
    use super::*;

    #[test]
    fn counts_physical_cores_across_sockets_without_counting_smt_twice() {
        let mut info = String::new();
        for socket in 0..2 {
            for core in 0..3 {
                for _ in 0..2 {
                    info.push_str(&format!("physical id : {socket}\ncore id : {core}\n\n"));
                }
            }
        }
        assert_eq!(physical_core_count(&info), 6);
        assert_eq!(physical_core_count("model name: unavailable\n"), 0);
    }

    #[test]
    fn memory_budget_respects_cgroup_ancestors_and_reclaimable_file_cache() {
        let mut files = std::collections::HashMap::from([
            ("/fake/cgroup/job/memory.max", "5000"),
            ("/fake/cgroup/job/memory.current", "2500"),
            ("/fake/cgroup/job/memory.stat", "inactive_file 200\n"),
            ("/fake/cgroup/memory.max", "6000"),
            ("/fake/cgroup/memory.current", "4000"),
            ("/fake/cgroup/memory.stat", "inactive_file 1000\n"),
        ]);
        let mount = "1 0 0:1 /scope /fake/cgroup rw - cgroup2 cgroup rw";
        let available = |files: &std::collections::HashMap<&str, &str>| {
            cgroup_available_memory("0::/scope/job\n", mount, 8000, |path| {
                files
                    .get(path.to_str().unwrap())
                    .map(|value| value.to_string())
            })
        };
        assert_eq!(available(&files), 2700);
        files.insert("/fake/cgroup/memory.high", "3500");
        assert_eq!(available(&files), 500);
        files.insert("/fake/cgroup/memory.high", "max");
        files.insert("/fake/cgroup/job/memory.max", "0");
        assert_eq!(available(&files), 0);
        assert_eq!(cgroup_available_memory("", mount, 8000, |_| None), 8000);
        assert_eq!(
            cgroup_available_memory("0::/../../escape\n", mount, 8000, |_| panic!(
                "must not traverse outside mount"
            )),
            8000
        );
    }
}

/// Measure multithreaded streaming read bandwidth from main memory.
/// Returns decimal GB/s; the buffer is much larger than typical L3 caches.
fn probe_read_bandwidth_gbps(threads: usize) -> f64 {
    const FLOATS: usize = 16 * 1024 * 1024; // 64 MiB
    const REPS: usize = 4;
    let buf = vec![1.0f32; FLOATS];
    let start = std::time::Instant::now();
    let total = std::thread::scope(|scope| {
        let chunk_len = FLOATS.div_ceil(threads).max(1);
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let begin = (t * chunk_len).min(FLOATS);
            let end = ((t + 1) * chunk_len).min(FLOATS);
            let slice = &buf[begin..end];
            handles.push(scope.spawn(move || {
                let mut acc = 0.0f32;
                for _ in 0..REPS {
                    let mut sum = [0.0f32; 4];
                    let mut i = 0usize;
                    while i + 4 <= slice.len() {
                        sum[0] += slice[i];
                        sum[1] += slice[i + 1];
                        sum[2] += slice[i + 2];
                        sum[3] += slice[i + 3];
                        i += 4;
                    }
                    while i < slice.len() {
                        sum[0] += slice[i];
                        i += 1;
                    }
                    acc += sum[0] + sum[1] + sum[2] + sum[3];
                }
                acc
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or(0.0))
            .sum::<f32>()
    });
    let elapsed = start.elapsed().as_secs_f64().max(1e-9);
    let bytes = (FLOATS * 4 * REPS) as f64;
    std::hint::black_box(total);
    (bytes / elapsed / 1e9).clamp(1.0, 200.0)
}

fn read_meminfo() -> (u64, u64) {
    let text = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let mut total = 0u64;
    let mut available = 0u64;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let key = parts.next().unwrap_or("");
        let value = parts
            .next()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(0);
        // Values are in kB.
        match key {
            "MemTotal:" => total = value * 1024,
            "MemAvailable:" => available = value * 1024,
            _ => {}
        }
    }
    (total, available)
}

fn disk_free(path: Option<&Path>) -> u64 {
    let Some(path) = path else { return 0 };
    let mut probe = path;
    while !probe.exists() {
        match probe.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => probe = parent,
            _ => return 0,
        }
    }
    let Ok(c_path) = std::ffi::CString::new(probe.to_string_lossy().as_bytes()) else {
        return 0;
    };
    // SAFETY: statvfs writes into a zeroed struct and only reads the NUL-terminated path.
    unsafe {
        let mut stat: libc::statvfs = std::mem::zeroed();
        if libc::statvfs(c_path.as_ptr(), &mut stat) == 0 {
            stat.f_frsize.saturating_mul(stat.f_bavail)
        } else {
            0
        }
    }
}

/// Format bytes in human-readable units.
pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{} {}", bytes, UNITS[0])
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

/// Best-effort disk free query for an arbitrary existing path (used by the downloader).
pub fn free_space_for(path: &Path) -> Result<u64> {
    Ok(disk_free(Some(path)))
}
