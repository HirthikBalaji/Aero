use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchedulerMode {
    Fifo,
    StaticBatch,
    ThroughputGreedy,
    AeroAdaptive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlacementPolicy {
    CpuOnly,
    GpuOnly,
    HybridOffload,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BatchingStrategy {
    Unbatched,
    StaticMicroBatch,
    ContinuousLatencyBounded,
    LengthBucketedAdaptive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryPolicy {
    Standard,
    PrefixKvReuse,
    PagedEviction,
    PinnedZeroCopy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlaTargets {
    pub max_p95_latency_ms: f64,
    pub max_p99_latency_ms: f64,
    pub max_ttft_ms: f64,
    pub max_ram_mb: f64,
    pub max_vram_mb: f64,
}

impl Default for SlaTargets {
    fn default() -> Self {
        Self {
            max_p95_latency_ms: 450.0,
            max_p99_latency_ms: 750.0,
            max_ttft_ms: 180.0,
            max_ram_mb: 12288.0,
            max_vram_mb: 8192.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPolicy {
    pub name: String,
    pub mode: SchedulerMode,
    pub placement: PlacementPolicy,
    pub batching: BatchingStrategy,
    pub memory: MemoryPolicy,
    pub max_batch_size: usize,
    pub batch_wait_ms: f64,
    pub concurrency_limit: usize,
    pub kv_cache_budget_mb: f64,
    /// Fraction of model layers placed on GPU (0.0 ..= 1.0) in HybridOffload.
    pub gpu_layer_ratio: f64,
    /// Chunk size for chunked prefill when protecting decode ITL.
    pub prefill_chunk_tokens: usize,
}

impl ExecutionPolicy {
    pub fn baseline_fifo() -> Self {
        Self {
            name: "baseline_fifo".to_string(),
            mode: SchedulerMode::Fifo,
            placement: PlacementPolicy::CpuOnly,
            batching: BatchingStrategy::Unbatched,
            memory: MemoryPolicy::Standard,
            max_batch_size: 1,
            batch_wait_ms: 0.0,
            concurrency_limit: 1,
            kv_cache_budget_mb: 1024.0,
            gpu_layer_ratio: 0.0,
            prefill_chunk_tokens: 0,
        }
    }

    pub fn static_batch(batch_size: usize) -> Self {
        Self {
            name: format!("static_batch_{batch_size}"),
            mode: SchedulerMode::StaticBatch,
            placement: PlacementPolicy::GpuOnly,
            batching: BatchingStrategy::StaticMicroBatch,
            memory: MemoryPolicy::Standard,
            max_batch_size: batch_size.max(1),
            batch_wait_ms: 25.0,
            concurrency_limit: 4,
            kv_cache_budget_mb: 2048.0,
            gpu_layer_ratio: 1.0,
            prefill_chunk_tokens: 0,
        }
    }

    pub fn throughput_greedy(batch_size: usize) -> Self {
        Self {
            name: "throughput_greedy".to_string(),
            mode: SchedulerMode::ThroughputGreedy,
            placement: PlacementPolicy::GpuOnly,
            batching: BatchingStrategy::StaticMicroBatch,
            memory: MemoryPolicy::Standard,
            max_batch_size: batch_size.max(8),
            batch_wait_ms: 90.0,
            concurrency_limit: 8,
            kv_cache_budget_mb: 2048.0,
            gpu_layer_ratio: 1.0,
            prefill_chunk_tokens: 0,
        }
    }

    pub fn aero_initial(gpu_available: bool) -> Self {
        Self {
            name: "aero_adaptive".to_string(),
            mode: SchedulerMode::AeroAdaptive,
            placement: if gpu_available {
                PlacementPolicy::HybridOffload
            } else {
                PlacementPolicy::CpuOnly
            },
            batching: BatchingStrategy::ContinuousLatencyBounded,
            memory: MemoryPolicy::PrefixKvReuse,
            max_batch_size: 8,
            batch_wait_ms: 10.0,
            concurrency_limit: 4,
            kv_cache_budget_mb: 2048.0,
            gpu_layer_ratio: if gpu_available { 0.85 } else { 0.0 },
            prefill_chunk_tokens: 256,
        }
    }
}
