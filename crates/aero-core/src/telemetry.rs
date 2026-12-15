use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageTimingsMs {
    pub queue_wait_ms: f64,
    pub h2d_transfer_ms: f64,
    pub prefill_compute_ms: f64,
    pub decode_compute_ms: f64,
    pub d2h_transfer_ms: f64,
    pub sync_overhead_ms: f64,
}

impl StageTimingsMs {
    pub fn total_ms(&self) -> f64 {
        self.queue_wait_ms
            + self.h2d_transfer_ms
            + self.prefill_compute_ms
            + self.decode_compute_ms
            + self.d2h_transfer_ms
            + self.sync_overhead_ms
    }

    pub fn transfer_ms(&self) -> f64 {
        self.h2d_transfer_ms + self.d2h_transfer_ms
    }

    pub fn compute_ms(&self) -> f64 {
        self.prefill_compute_ms + self.decode_compute_ms
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LayerExecTrace {
    pub layer_name: String,
    pub shard_load_ms: f64,
    pub h2d_ms: f64,
    pub compute_ms: f64,
    pub release_ms: f64,
    pub prefetch_wait_ms: f64,
    pub peak_vram_mb: f64,
    pub cache_hit: bool,
}

/// Granular per-request telemetry collected when executing via AAIE / AirLLM layer-wise streaming.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LayerStreamingTelemetry {
    pub model_init_ms: f64,
    pub initial_decomposition_ms: f64,
    pub layer_shard_loading_ms: f64,
    pub disk_to_cpu_transfer_ms: f64,
    pub cpu_to_gpu_transfer_ms: f64,
    pub per_layer_compute_ms: f64,
    pub layer_release_ms: f64,
    pub prefetch_wait_ms: f64,
    /// Background I/O time overlapped with compute (tracked separately to prevent double counting).
    pub overlapped_io_ms: f64,
    pub cache_hit_rate_pct: f64,
    pub storage_io_throughput_mbps: f64,
    pub peak_gpu_memory_mb: f64,
    pub peak_ram_memory_mb: f64,
    pub tokens_per_sec: f64,
    pub ttft_ms: f64,
    pub total_inference_latency_ms: f64,
    pub layers_streamed: usize,
    pub prefetch_strategy_used: String,
    pub execution_backend_actual: String,
    pub fallback_triggered: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_traces: Vec<LayerExecTrace>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestTelemetry {
    pub request_id: String,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub batch_size: usize,
    pub placement_used: String,
    pub cache_hit_tokens: usize,
    pub timings: StageTimingsMs,
    pub ttft_ms: f64,
    pub inter_token_latency_ms: f64,
    pub e2e_latency_ms: f64,
    pub peak_ram_mb: f64,
    pub peak_vram_mb: f64,
    pub cpu_utilization_pct: f64,
    pub gpu_utilization_pct: f64,
    pub arithmetic_intensity: f64,
    pub flops_executed: f64,
    pub bytes_moved: f64,
    pub energy_joules: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_streaming: Option<LayerStreamingTelemetry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BottleneckKind {
    ComputeBoundCpu,
    ComputeBoundGpu,
    MemoryBandwidthBound,
    IoTransferBound,
    StorageIoBound,
    SynchronizationBound,
    UnderBatchedLatencyUnderutilized,
    CacheMissRedundantPrefill,
    SlaTailLatencyViolation,
    Balanced,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BottleneckFactor {
    pub kind: BottleneckKind,
    pub severity: f64, // 0.0 ..= 1.0
    pub share_pct: f64,
    pub evidence: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BottleneckDiagnosis {
    pub primary_bottleneck: BottleneckKind,
    pub confidence: f64,
    pub summary: String,
    pub factors: Vec<BottleneckFactor>,
    pub stage_shares_pct: StageSharesPct,
    pub arithmetic_intensity: f64,
    pub ridge_point: f64,
    pub cache_reuse_potential_pct: f64,
    pub sla_p95_violation: bool,
    pub sla_p99_violation: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageSharesPct {
    pub queue_wait: f64,
    pub h2d_transfer: f64,
    pub prefill_compute: f64,
    pub decode_compute: f64,
    pub d2h_transfer: f64,
    pub sync_overhead: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerDecisionEvent {
    pub epoch: usize,
    pub window_requests: usize,
    pub observed_bottleneck: BottleneckKind,
    pub selected_policy_name: String,
    pub batch_size: usize,
    pub batch_wait_ms: f64,
    pub placement: String,
    pub memory_policy: String,
    pub reason: String,
}
