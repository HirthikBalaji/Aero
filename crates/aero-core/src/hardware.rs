use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    NvidiaCuda,
    IntelXpu,
    AmdRocm,
    AppleMetal,
    DirectMl,
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpuSpec {
    pub brand: String,
    pub physical_cores: usize,
    pub logical_threads: usize,
    pub base_freq_mhz: u64,
    /// Estimated sustained FP32 GFLOP/s across all cores.
    pub estimated_gflops: f64,
    /// Estimated DRAM memory bandwidth in GB/s.
    pub estimated_mem_bw_gbps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuSpec {
    pub name: String,
    pub vendor: GpuVendor,
    pub available: bool,
    pub total_vram_mb: f64,
    pub free_vram_mb: f64,
    /// Estimated FP16/BF16 GFLOP/s.
    pub estimated_gflops: f64,
    /// Estimated VRAM bandwidth in GB/s.
    pub estimated_vram_bw_gbps: f64,
    /// Host <-> Device interconnect bandwidth in GB/s (e.g., PCIe or unified memory bus).
    pub h2d_bw_gbps: f64,
    pub unified_memory: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemorySpec {
    pub total_ram_mb: f64,
    pub available_ram_mb: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StorageSpec {
    pub cache_dir: String,
    pub total_disk_mb: f64,
    pub available_disk_mb: f64,
    /// Sequential read throughput in MB/s (measured or estimated).
    pub read_throughput_mbps: f64,
    /// Sequential write throughput in MB/s (measured or estimated).
    pub write_throughput_mbps: f64,
    pub measured: bool,
}

impl Default for StorageSpec {
    fn default() -> Self {
        Self {
            cache_dir: std::env::temp_dir().display().to_string(),
            total_disk_mb: 0.0,
            available_disk_mb: 0.0,
            read_throughput_mbps: 1200.0,
            write_throughput_mbps: 600.0,
            measured: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub host_os: String,
    pub arch: String,
    pub cpu: CpuSpec,
    pub gpu: GpuSpec,
    pub memory: MemorySpec,
    #[serde(default)]
    pub storage: StorageSpec,
}

impl HardwareProfile {
    /// Roofline ridge point (FLOPs / Byte) for CPU execution.
    pub fn cpu_ridge_point(&self) -> f64 {
        (self.cpu.estimated_gflops * 1e9) / (self.cpu.estimated_mem_bw_gbps.max(1.0) * 1e9)
    }

    /// Roofline ridge point (FLOPs / Byte) for GPU execution.
    pub fn gpu_ridge_point(&self) -> f64 {
        if !self.gpu.available {
            return f64::INFINITY;
        }
        (self.gpu.estimated_gflops * 1e9) / (self.gpu.estimated_vram_bw_gbps.max(1.0) * 1e9)
    }
}
