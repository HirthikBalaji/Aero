export interface ConfidenceInterval {
  mean: number;
  std_dev: number;
  ci95_low: number;
  ci95_high: number;
  trials: number;
}

export interface StageSharesPct {
  queue_wait: number;
  h2d_transfer: number;
  prefill_compute: number;
  decode_compute: number;
  d2h_transfer: number;
  sync_overhead: number;
}

export interface BottleneckFactor {
  kind: string;
  severity: number;
  share_pct: number;
  evidence: string;
}

export interface BottleneckDiagnosis {
  primary_bottleneck: string;
  confidence: number;
  summary: string;
  factors: BottleneckFactor[];
  stage_shares_pct: StageSharesPct;
  arithmetic_intensity: number;
  ridge_point: number;
  cache_reuse_potential_pct: number;
  sla_p95_violation: boolean;
  sla_p99_violation: boolean;
}

export interface SchedulerDecisionEvent {
  epoch: number;
  window_requests: number;
  observed_bottleneck: string;
  selected_policy_name: string;
  batch_size: number;
  batch_wait_ms: number;
  placement: string;
  memory_policy: string;
  reason: string;
}

export interface ExecutionPolicy {
  name: string;
  mode: string;
  placement: string;
  batching: string;
  memory: string;
  max_batch_size: number;
  batch_wait_ms: number;
  concurrency_limit: number;
  kv_cache_budget_mb: number;
  gpu_layer_ratio: number;
  prefill_chunk_tokens: number;
}

export interface PolicyTrialAggregate {
  policy: ExecutionPolicy;
  backend_mode: string;
  throughput_tps: ConfidenceInterval;
  e2e_p50_ms: ConfidenceInterval;
  e2e_p95_ms: ConfidenceInterval;
  e2e_p99_ms: ConfidenceInterval;
  ttft_p95_ms: ConfidenceInterval;
  itl_mean_ms: ConfidenceInterval;
  peak_ram_mb: number;
  peak_vram_mb: number;
  mean_gpu_util_pct: number;
  mean_cpu_util_pct: number;
  kv_cache_hit_rate_pct: number;
  energy_joules: number;
  sla_compliant: boolean;
  diagnosis: BottleneckDiagnosis;
  decisions: SchedulerDecisionEvent[];
}

export interface OptimizationProposal {
  id: string;
  title: string;
  rationale: string;
  baseline_policy: string;
  recommended_policy: ExecutionPolicy;
  throughput_delta_pct: number;
  p95_latency_delta_pct: number;
  p99_latency_delta_pct: number;
  ttft_delta_pct: number;
  vram_delta_pct: number;
  sla_compliant: boolean;
  status: "pending_review" | "accepted" | "rejected";
}

export interface ExperimentReport {
  experiment_name: string;
  generated_at: string;
  hardware: {
    host_os: string;
    arch: string;
    cpu: {
      brand: string;
      physical_cores: number;
      logical_threads: number;
      base_freq_mhz: number;
      estimated_gflops: number;
      estimated_mem_bw_gbps: number;
    };
    gpu: {
      name: string;
      vendor: string;
      available: boolean;
      total_vram_mb: number;
      free_vram_mb: number;
      unified_memory: boolean;
    };
    memory: {
      total_ram_mb: number;
      available_ram_mb: number;
    };
  };
  model: {
    name: string;
    format: string;
    architecture: string;
    parameter_count_millions: number;
    quantization: string;
    weight_size_mb: number;
  };
  workload_summary: {
    total_requests: number;
    mean_prompt_tokens: number;
    mean_output_tokens: number;
    prefix_reuse_ratio: number;
    arrival_rate_rps: number;
  };
  sla_targets: {
    max_p95_latency_ms: number;
    max_p99_latency_ms: number;
    max_ttft_ms: number;
    max_ram_mb: number;
    max_vram_mb: number;
  };
  results: PolicyTrialAggregate[];
  proposals: OptimizationProposal[];
}
