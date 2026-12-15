use aero_core::{
    compute_distribution, BenchmarkMetrics, CpuSpec, GpuSpec, GpuVendor, HardwareProfile,
    MemorySpec, RequestTelemetry, SlaTargets, StageSharesPct, StageTimingsMs, StorageSpec,
};
use std::io::{Read, Write};
use std::path::Path;
use std::process::Command;
use std::time::Instant;
use sysinfo::{Disks, System};

/// Probes the host system (CPU, RAM, GPU/XPU/CUDA) and collects runtime telemetry.
pub struct HardwareProfiler;

impl HardwareProfiler {
    /// Detect host hardware specifications using `sysinfo` and GPU device probes.
    pub fn probe(run_microbench: bool) -> HardwareProfile {
        let mut sys = System::new_all();
        sys.refresh_all();

        let cpus = sys.cpus();
        let brand = cpus
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Generic x86_64 CPU".to_string());
        let base_freq_mhz = cpus.first().map(|c| c.frequency()).unwrap_or(2400).max(800);
        let logical_threads = cpus.len().max(1);
        let physical_cores = sys.physical_core_count().unwrap_or(logical_threads.max(1));

        let total_ram_mb = (sys.total_memory() as f64) / (1024.0 * 1024.0);
        let available_ram_mb = (sys.available_memory() as f64) / (1024.0 * 1024.0);

        let (measured_gflops, measured_bw_gbps) = if run_microbench {
            Self::microbench_cpu(physical_cores)
        } else {
            // Heuristic baseline from core count & clock
            let gflops = (physical_cores as f64) * (base_freq_mhz as f64 / 1000.0) * 16.0;
            (gflops.max(80.0), 64.0)
        };

        let gpu = Self::probe_gpu(total_ram_mb);
        let storage = Self::probe_storage(None, run_microbench);

        HardwareProfile {
            host_os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu: CpuSpec {
                brand,
                physical_cores,
                logical_threads,
                base_freq_mhz,
                estimated_gflops: measured_gflops,
                estimated_mem_bw_gbps: measured_bw_gbps,
            },
            gpu,
            memory: MemorySpec {
                total_ram_mb,
                available_ram_mb,
            },
            storage,
        }
    }

    /// Probes storage capacity and optionally runs a non-destructive 4MB sequential I/O check.
    pub fn probe_storage(cache_dir: Option<&Path>, run_microbench: bool) -> StorageSpec {
        let dir = cache_dir
            .map(|p| p.to_path_buf())
            .unwrap_or_else(std::env::temp_dir);
        let canonical = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        let target_raw = canonical.to_string_lossy().to_ascii_lowercase();
        let target_str = target_raw
            .strip_prefix(r"\\?\")
            .unwrap_or(&target_raw)
            .to_string();

        let disks = Disks::new_with_refreshed_list();
        let mut best_mount_len = 0usize;
        let mut total_disk_mb = 0.0_f64;
        let mut available_disk_mb = 0.0_f64;

        for disk in &disks {
            let mount_str = disk.mount_point().to_string_lossy().to_ascii_lowercase();
            if target_str.starts_with(&mount_str) && mount_str.len() >= best_mount_len {
                best_mount_len = mount_str.len();
                total_disk_mb = (disk.total_space() as f64) / (1024.0 * 1024.0);
                available_disk_mb = (disk.available_space() as f64) / (1024.0 * 1024.0);
            }
        }

        let mut read_mbps = 1200.0_f64;
        let mut write_mbps = 600.0_f64;
        let mut measured = false;

        if run_microbench && available_disk_mb > 32.0 {
            let probe_file = dir.join(format!(".aero_storage_probe_{}.tmp", std::process::id()));
            let payload = vec![0x5A_u8; 4 * 1024 * 1024];
            let t_w = Instant::now();
            if let Ok(mut f) = std::fs::File::create(&probe_file) {
                if f.write_all(&payload).is_ok() && f.sync_all().is_ok() {
                    let ws = t_w.elapsed().as_secs_f64().max(1e-4);
                    write_mbps = (4.0 / ws).clamp(50.0, 12000.0);
                    drop(f);
                    let mut read_buf = Vec::with_capacity(4 * 1024 * 1024);
                    let t_r = Instant::now();
                    if let Ok(mut rf) = std::fs::File::open(&probe_file) {
                        if rf.read_to_end(&mut read_buf).is_ok() {
                            let rs = t_r.elapsed().as_secs_f64().max(1e-4);
                            read_mbps = (4.0 / rs).clamp(50.0, 14000.0);
                            measured = true;
                        }
                    }
                }
            }
            let _ = std::fs::remove_file(&probe_file);
        }

        StorageSpec {
            cache_dir: dir.display().to_string(),
            total_disk_mb,
            available_disk_mb,
            read_throughput_mbps: read_mbps,
            write_throughput_mbps: write_mbps,
            measured,
        }
    }

    /// Runs a tiny deterministic CPU FMA + streaming bandwidth probe (~20ms).
    fn microbench_cpu(physical_cores: usize) -> (f64, f64) {
        // Streaming memory read/write test (4 MB buffer)
        let n = 512 * 1024;
        let a = vec![1.0001_f64; n];
        let mut b = vec![0.9999_f64; n];
        let t0 = Instant::now();
        for i in 0..n {
            b[i] = a[i] * 1.00001 + b[i];
        }
        std::hint::black_box(&b);
        let mem_secs = t0.elapsed().as_secs_f64().max(1e-6);
        // 2 reads + 1 write = 24 bytes per element, scaled mildly for single-thread->multi-channel saturation
        let single_bw = ((n as f64) * 24.0) / mem_secs / 1e9;
        let debug_mult = if cfg!(debug_assertions) { 4.5 } else { 1.8 };
        let floor_bw = (physical_cores as f64 * 4.8).clamp(48.0, 128.0);
        let est_bw = (single_bw * debug_mult).max(floor_bw).clamp(32.0, 220.0);

        // Compute FMA loop
        let iters = 2_000_000usize;
        let mut acc0 = 1.0_f64;
        let mut acc1 = 2.0_f64;
        let mut acc2 = 3.0_f64;
        let mut acc3 = 4.0_f64;
        let t1 = Instant::now();
        for _ in 0..iters {
            acc0 = acc0.mul_add(1.0000001, 0.0000001);
            acc1 = acc1.mul_add(1.0000001, 0.0000001);
            acc2 = acc2.mul_add(1.0000001, 0.0000001);
            acc3 = acc3.mul_add(1.0000001, 0.0000001);
        }
        std::hint::black_box((acc0, acc1, acc2, acc3));
        let flops_secs = t1.elapsed().as_secs_f64().max(1e-6);
        let single_gflops = ((iters as f64) * 8.0) / flops_secs / 1e9;
        // Scale by physical cores * vector width factor (AVX2/AVX-512)
        let floor_gflops = (physical_cores as f64 * 38.0).clamp(160.0, 1400.0);
        let vec_scale = if cfg!(debug_assertions) { 12.0 } else { 3.5 };
        let est_gflops = (single_gflops * (physical_cores as f64) * vec_scale)
            .max(floor_gflops)
            .clamp(120.0, 4000.0);

        (est_gflops, est_bw)
    }

    fn probe_gpu(total_ram_mb: f64) -> GpuSpec {
        // 1. Check NVIDIA CUDA via nvidia-smi (including CUDA SM compute capability when available)
        let nvidia_out = Command::new("nvidia-smi")
            .args([
                "--query-gpu=name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .or_else(|| {
                Command::new("nvidia-smi")
                    .args([
                        "--query-gpu=name,memory.total,memory.free",
                        "--format=csv,noheader,nounits",
                    ])
                    .output()
                    .ok()
                    .filter(|o| o.status.success())
            });
        if let Some(out) = nvidia_out {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = text.lines().next() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 3 {
                    let raw_name = parts[0];
                    let total_vram = parts[1].parse::<f64>().unwrap_or(8192.0);
                    let free_vram = parts[2].parse::<f64>().unwrap_or(total_vram * 0.85);
                    let compute_cap = parts.get(3).copied().unwrap_or("");
                    let lower = raw_name.to_ascii_lowercase();
                    let (est_gflops, est_bw, h2d_bw) = if lower.contains("h200") {
                        (989_000.0, 4800.0, 50.0)
                    } else if lower.contains("h100") {
                        (989_000.0, 3350.0, 50.0)
                    } else if lower.contains("b200") || lower.contains("b300") {
                        (2_250_000.0, 8000.0, 56.0)
                    } else if lower.contains("a100") {
                        (312_000.0, 2039.0, 26.0)
                    } else if lower.contains("l40s") || lower.contains("rtx 6000") {
                        (362_000.0, 864.0, 26.0)
                    } else {
                        (45_000.0, 600.0, 16.0)
                    };
                    let name = if compute_cap.is_empty() {
                        raw_name.to_string()
                    } else {
                        format!("{raw_name} (sm_{})", compute_cap.replace('.', ""))
                    };
                    return GpuSpec {
                        name,
                        vendor: GpuVendor::NvidiaCuda,
                        available: true,
                        total_vram_mb: total_vram,
                        free_vram_mb: free_vram,
                        estimated_gflops: est_gflops,
                        estimated_vram_bw_gbps: est_bw,
                        h2d_bw_gbps: h2d_bw,
                        unified_memory: false,
                    };
                }
            }
        }

        // 2. Check Intel Arc / XPU or discrete/integrated GPU on Windows via PowerShell CIM or PyTorch XPU
        #[cfg(target_os = "windows")]
        {
            if let Ok(out) = Command::new("powershell")
                .args([
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '|'",
                ])
                .output()
            {
                if out.status.success() {
                    let names = String::from_utf8_lossy(&out.stdout).trim().to_string();
                    if let Some(arc) = names
                        .split('|')
                        .find(|n| n.to_ascii_lowercase().contains("intel") && n.to_ascii_lowercase().contains("arc"))
                    {
                        let shared_vram = (total_ram_mb * 0.5).min(8192.0);
                        return GpuSpec {
                            name: arc.trim().to_string(),
                            vendor: GpuVendor::IntelXpu,
                            available: true,
                            total_vram_mb: shared_vram,
                            free_vram_mb: shared_vram * 0.80,
                            estimated_gflops: 3600.0,
                            estimated_vram_bw_gbps: 110.0,
                            h2d_bw_gbps: 38.0, // Integrated Arc shares system fabric
                            unified_memory: true,
                        };
                    }
                    if let Some(amd) = names.split('|').find(|n| {
                        let l = n.to_ascii_lowercase();
                        l.contains("radeon") || l.contains("amd")
                    }) {
                        return GpuSpec {
                            name: amd.trim().to_string(),
                            vendor: GpuVendor::DirectMl,
                            available: true,
                            total_vram_mb: 4096.0,
                            free_vram_mb: 3500.0,
                            estimated_gflops: 5000.0,
                            estimated_vram_bw_gbps: 200.0,
                            h2d_bw_gbps: 14.0,
                            unified_memory: false,
                        };
                    }
                }
            }
        }

        GpuSpec {
            name: "No Hardware GPU Detected (CPU Fallback)".to_string(),
            vendor: GpuVendor::None,
            available: false,
            total_vram_mb: 0.0,
            free_vram_mb: 0.0,
            estimated_gflops: 0.0,
            estimated_vram_bw_gbps: 0.0,
            h2d_bw_gbps: 0.0,
            unified_memory: false,
        }
    }
}

/// Aggregates individual request telemetry into full serving metrics.
pub fn aggregate_metrics(
    records: &[RequestTelemetry],
    total_wall_ms: f64,
    sla: &SlaTargets,
) -> BenchmarkMetrics {
    if records.is_empty() {
        return BenchmarkMetrics {
            throughput_tokens_per_sec: 0.0,
            requests_per_sec: 0.0,
            ttft: compute_distribution(&[]),
            inter_token_latency: compute_distribution(&[]),
            e2e_latency: compute_distribution(&[]),
            peak_ram_mb: 0.0,
            peak_vram_mb: 0.0,
            mean_cpu_utilization_pct: 0.0,
            mean_gpu_utilization_pct: 0.0,
            kv_cache_hit_rate_pct: 0.0,
            total_energy_joules: 0.0,
            tokens_per_joule: 0.0,
            stage_shares_pct: StageSharesPct::default(),
            sla_p95_compliant: true,
            sla_p99_compliant: true,
            sla_ttft_compliant: true,
        };
    }

    let n = records.len() as f64;
    let wall_secs = (total_wall_ms / 1000.0).max(1e-6);

    let total_generated: usize = records.iter().map(|r| r.generated_tokens).sum();
    let total_prompt: usize = records.iter().map(|r| r.prompt_tokens).sum();
    let total_cache_hits: usize = records.iter().map(|r| r.cache_hit_tokens).sum();

    let ttfts: Vec<f64> = records.iter().map(|r| r.ttft_ms).collect();
    let itls: Vec<f64> = records.iter().map(|r| r.inter_token_latency_ms).collect();
    let e2es: Vec<f64> = records.iter().map(|r| r.e2e_latency_ms).collect();

    let ttft_dist = compute_distribution(&ttfts);
    let itl_dist = compute_distribution(&itls);
    let e2e_dist = compute_distribution(&e2es);

    let peak_ram_mb = records
        .iter()
        .map(|r| r.peak_ram_mb)
        .fold(0.0_f64, f64::max);
    let peak_vram_mb = records
        .iter()
        .map(|r| r.peak_vram_mb)
        .fold(0.0_f64, f64::max);

    let mean_cpu_util = records.iter().map(|r| r.cpu_utilization_pct).sum::<f64>() / n;
    let mean_gpu_util = records.iter().map(|r| r.gpu_utilization_pct).sum::<f64>() / n;
    let total_energy = records.iter().map(|r| r.energy_joules).sum::<f64>();

    let mut stage_sum = StageTimingsMs::default();
    for r in records {
        stage_sum.queue_wait_ms += r.timings.queue_wait_ms;
        stage_sum.h2d_transfer_ms += r.timings.h2d_transfer_ms;
        stage_sum.prefill_compute_ms += r.timings.prefill_compute_ms;
        stage_sum.decode_compute_ms += r.timings.decode_compute_ms;
        stage_sum.d2h_transfer_ms += r.timings.d2h_transfer_ms;
        stage_sum.sync_overhead_ms += r.timings.sync_overhead_ms;
    }
    let denom = stage_sum.total_ms().max(1e-6);
    let stage_shares_pct = StageSharesPct {
        queue_wait: (stage_sum.queue_wait_ms / denom) * 100.0,
        h2d_transfer: (stage_sum.h2d_transfer_ms / denom) * 100.0,
        prefill_compute: (stage_sum.prefill_compute_ms / denom) * 100.0,
        decode_compute: (stage_sum.decode_compute_ms / denom) * 100.0,
        d2h_transfer: (stage_sum.d2h_transfer_ms / denom) * 100.0,
        sync_overhead: (stage_sum.sync_overhead_ms / denom) * 100.0,
    };

    BenchmarkMetrics {
        throughput_tokens_per_sec: (total_generated as f64) / wall_secs,
        requests_per_sec: n / wall_secs,
        sla_p95_compliant: e2e_dist.p95_ms <= sla.max_p95_latency_ms
            && peak_ram_mb <= sla.max_ram_mb
            && peak_vram_mb <= sla.max_vram_mb,
        sla_p99_compliant: e2e_dist.p99_ms <= sla.max_p99_latency_ms
            && peak_ram_mb <= sla.max_ram_mb
            && peak_vram_mb <= sla.max_vram_mb,
        sla_ttft_compliant: ttft_dist.p95_ms <= sla.max_ttft_ms,
        ttft: ttft_dist,
        inter_token_latency: itl_dist,
        e2e_latency: e2e_dist,
        peak_ram_mb,
        peak_vram_mb,
        mean_cpu_utilization_pct: mean_cpu_util,
        mean_gpu_utilization_pct: mean_gpu_util,
        kv_cache_hit_rate_pct: if total_prompt > 0 {
            (total_cache_hits as f64 / total_prompt as f64) * 100.0
        } else {
            0.0
        },
        total_energy_joules: total_energy,
        tokens_per_joule: if total_energy > 0.0 {
            (total_generated as f64) / total_energy
        } else {
            0.0
        },
        stage_shares_pct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hardware_probe() {
        let hw = HardwareProfiler::probe(false);
        assert!(hw.cpu.physical_cores >= 1);
        assert!(hw.memory.total_ram_mb > 128.0);
    }
}
