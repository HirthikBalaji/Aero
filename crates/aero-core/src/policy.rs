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
    LayerWiseStreaming,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AirLlmExecutionMode {
    Auto,
    ForceAirllm,
    Disabled,
}

impl Default for AirLlmExecutionMode {
    fn default() -> Self {
        Self::Auto
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrefetchStrategy {
    Adaptive,
    Sequential,
    BoundedQueue,
}

impl Default for PrefetchStrategy {
    fn default() -> Self {
        Self::Adaptive
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcoExecutionMode {
    Offline,
    AsyncBackground,
    Disabled,
}

impl Default for AcoExecutionMode {
    fn default() -> Self {
        Self::Offline
    }
}

/// Centralized configuration for the Latency-Aware Ant Colony Optimization (ACO)
/// PromptProcessing subsystem.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AcoConfig {
    pub enabled: bool,
    pub execution_mode: AcoExecutionMode,
    pub online_strategy_lookup: bool,
    pub background_learning: bool,
    pub default_fallback: bool,

    pub ants_per_iteration: usize,
    pub iterations: usize,

    pub alpha: f64,
    pub beta: f64,
    pub evaporation_rate: f64,

    pub online_overhead_budget_ms: f64,

    pub pheromone_min: f64,
    pub pheromone_max: f64,

    pub max_background_workers: usize,
    pub feedback_queue_size: usize,

    pub persist_snapshots: bool,
    pub automatic_rollback: bool,
    pub snapshot_path: Option<String>,
    pub max_history_records: usize,
    pub redact_prompts: bool,
    pub seed: u64,
}

impl Default for AcoConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            execution_mode: AcoExecutionMode::Offline,
            online_strategy_lookup: true,
            background_learning: true,
            default_fallback: true,
            ants_per_iteration: 8,
            iterations: 5,
            alpha: 1.0,
            beta: 2.0,
            evaporation_rate: 0.25,
            online_overhead_budget_ms: 5.0,
            pheromone_min: 0.01,
            pheromone_max: 10.0,
            max_background_workers: 1,
            feedback_queue_size: 1000,
            persist_snapshots: true,
            automatic_rollback: true,
            snapshot_path: None,
            max_history_records: 5000,
            redact_prompts: true,
            seed: 42,
        }
    }
}

impl AcoConfig {
    /// Validates all ACO configuration invariants, returning `AeroError::InvalidConfig` on violation.
    pub fn validate(&self) -> crate::Result<()> {
        if self.ants_per_iteration == 0 {
            return Err(crate::AeroError::InvalidConfig(
                "aco.ants_per_iteration must be >= 1".to_string(),
            ));
        }
        if self.iterations == 0 {
            return Err(crate::AeroError::InvalidConfig(
                "aco.iterations must be >= 1".to_string(),
            ));
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(crate::AeroError::InvalidConfig(
                "aco.alpha must be finite and >= 0.0".to_string(),
            ));
        }
        if !self.beta.is_finite() || self.beta < 0.0 {
            return Err(crate::AeroError::InvalidConfig(
                "aco.beta must be finite and >= 0.0".to_string(),
            ));
        }
        if !self.evaporation_rate.is_finite()
            || self.evaporation_rate <= 0.0
            || self.evaporation_rate >= 1.0
        {
            return Err(crate::AeroError::InvalidConfig(
                "aco.evaporation_rate must be in (0.0, 1.0)".to_string(),
            ));
        }
        if !self.online_overhead_budget_ms.is_finite() || self.online_overhead_budget_ms <= 0.0 {
            return Err(crate::AeroError::InvalidConfig(
                "aco.online_overhead_budget_ms must be > 0.0".to_string(),
            ));
        }
        if !self.pheromone_min.is_finite()
            || !self.pheromone_max.is_finite()
            || self.pheromone_min <= 0.0
            || self.pheromone_min >= self.pheromone_max
        {
            return Err(crate::AeroError::InvalidConfig(
                "aco.pheromone_min must be > 0.0 and < aco.pheromone_max".to_string(),
            ));
        }
        if self.max_background_workers == 0 {
            return Err(crate::AeroError::InvalidConfig(
                "aco.max_background_workers must be >= 1".to_string(),
            ));
        }
        if self.feedback_queue_size == 0 {
            return Err(crate::AeroError::InvalidConfig(
                "aco.feedback_queue_size must be >= 1".to_string(),
            ));
        }
        Ok(())
    }
}

/// Optional configuration block for the AERO AirLLM Intelligence Engine (AAIE).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AirLlmConfig {
    pub enabled: bool,
    pub execution_mode: AirLlmExecutionMode,
    /// "auto" or an explicit memory budget string (e.g. "4096mb", "0.75").
    pub memory_budget: String,
    pub prefetching: bool,
    pub prefetch_strategy: PrefetchStrategy,
    pub prefetch_queue_size: usize,
    pub cache_enabled: bool,
    pub profiling: bool,
    pub max_concurrent_models: usize,
    pub storage_cache_directory: Option<String>,
    pub fallback_enabled: bool,
    pub compression: Option<String>,
    pub delete_original: bool,
    pub clean_memory_per_layer: bool,
    pub max_seq_len: usize,
}

impl Default for AirLlmConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            execution_mode: AirLlmExecutionMode::Auto,
            memory_budget: "auto".to_string(),
            prefetching: true,
            prefetch_strategy: PrefetchStrategy::Adaptive,
            prefetch_queue_size: 1,
            cache_enabled: true,
            profiling: true,
            max_concurrent_models: 1,
            storage_cache_directory: None,
            fallback_enabled: true,
            compression: None,
            delete_original: false,
            clean_memory_per_layer: true,
            max_seq_len: 512,
        }
    }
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
