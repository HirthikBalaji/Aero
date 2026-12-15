use aero_analyzer::BottleneckAnalyzer;
use aero_core::{
    BatchingStrategy, BottleneckKind, ExecutionPolicy, HardwareProfile, InferenceRequest,
    MemoryPolicy, PlacementPolicy, RequestTelemetry, SchedulerDecisionEvent, SlaTargets,
    WorkloadSummary,
};
use aero_profiler::aggregate_metrics;

/// Closed-loop joint multi-objective adaptive policy controller.
/// Jointly optimizes throughput, p95/p99 latency slack, memory pressure, H2D/D2H cost, and prefix reuse.
pub struct AeroAdaptiveController {
    epoch: usize,
    last_adjustment_epoch: usize,
}

impl AeroAdaptiveController {
    pub fn new() -> Self {
        Self {
            epoch: 0,
            last_adjustment_epoch: 0,
        }
    }

    /// Initial workload-aware policy seeding before first epoch completes.
    pub fn seed_policy(
        &mut self,
        requests: &[InferenceRequest],
        hw: &HardwareProfile,
        sla: &SlaTargets,
    ) -> (ExecutionPolicy, Vec<SchedulerDecisionEvent>) {
        let n = requests.len().max(1) as f64;
        let mean_prompt = requests.iter().map(|r| r.prompt_tokens as f64).sum::<f64>() / n;
        let mean_gen = requests.iter().map(|r| r.max_new_tokens as f64).sum::<f64>() / n;
        let prompt_std = (requests
            .iter()
            .map(|r| (r.prompt_tokens as f64 - mean_prompt).powi(2))
            .sum::<f64>()
            / n)
            .sqrt();
        let length_cv = prompt_std / mean_prompt.max(1.0);

        let prefix_ratio = requests
            .iter()
            .filter(|r| r.prefix_key.is_some() && r.shared_prefix_tokens > 0)
            .count() as f64
            / n;

        let placement = if !hw.gpu.available {
            PlacementPolicy::CpuOnly
        } else if mean_prompt < 48.0 && mean_gen < 16.0 && !hw.gpu.unified_memory {
            // Tiny requests suffer from PCIe H2D/D2H transfer overhead on discrete GPUs
            PlacementPolicy::CpuOnly
        } else if hw.gpu.free_vram_mb < 2048.0 {
            PlacementPolicy::HybridOffload
        } else {
            PlacementPolicy::GpuOnly
        };

        let batching = if length_cv > 0.55 {
            BatchingStrategy::LengthBucketedAdaptive
        } else {
            BatchingStrategy::ContinuousLatencyBounded
        };

        let memory = if prefix_ratio >= 0.15 {
            MemoryPolicy::PrefixKvReuse
        } else if hw.gpu.available {
            MemoryPolicy::PinnedZeroCopy
        } else {
            MemoryPolicy::PagedEviction
        };

        let max_batch_size = if sla.max_p99_latency_ms < 250.0 {
            4
        } else if sla.max_p95_latency_ms <= 600.0 && requests.len() <= 24 {
            4
        } else if length_cv > 0.6 {
            6
        } else {
            8
        };

        let batch_wait_ms = if sla.max_ttft_ms < 80.0 {
            3.0
        } else if sla.max_p95_latency_ms <= 600.0 {
            5.0
        } else {
            10.0
        };

        // Bound concurrency to prevent parallel KV-slot allocation thrashing under bursty traffic
        let concurrency_limit = if sla.max_p95_latency_ms <= 600.0 || requests.len() <= 24 {
            hw.cpu.physical_cores.clamp(2, 4)
        } else {
            hw.cpu.physical_cores.clamp(2, 6)
        };

        let policy = ExecutionPolicy {
            name: "aero_adaptive".to_string(),
            mode: aero_core::SchedulerMode::AeroAdaptive,
            placement,
            batching,
            memory,
            max_batch_size,
            batch_wait_ms,
            concurrency_limit,
            kv_cache_budget_mb: (sla.max_ram_mb * 0.25).clamp(512.0, 4096.0),
            gpu_layer_ratio: match placement {
                PlacementPolicy::CpuOnly => 0.0,
                PlacementPolicy::GpuOnly => 1.0,
                PlacementPolicy::HybridOffload => 0.80,
            },
            prefill_chunk_tokens: if length_cv > 0.5 { 256 } else { 512 },
        };

        let event = SchedulerDecisionEvent {
            epoch: 0,
            window_requests: requests.len(),
            observed_bottleneck: BottleneckKind::Balanced,
            selected_policy_name: policy.name.clone(),
            batch_size: policy.max_batch_size,
            batch_wait_ms: policy.batch_wait_ms,
            placement: format!("{:?}", policy.placement),
            memory_policy: format!("{:?}", policy.memory),
            reason: format!(
                "Initial characterization: mean_prompt={:.0}, length_cv={:.2}, prefix_share={:.0}%, gpu_avail={}",
                mean_prompt,
                length_cv,
                prefix_ratio * 100.0,
                hw.gpu.available
            ),
        };

        (policy, vec![event])
    }

    /// Closed-loop online update after observing a window of completed requests.
    pub fn adapt(
        &mut self,
        current: &mut ExecutionPolicy,
        window_records: &[RequestTelemetry],
        window_wall_ms: f64,
        hw: &HardwareProfile,
        workload_summary: &WorkloadSummary,
        sla: &SlaTargets,
        kv_pressure: f64,
    ) -> Option<SchedulerDecisionEvent> {
        if window_records.is_empty() {
            return None;
        }
        self.epoch += 1;

        // Hysteresis: avoid thrashing every single mini-batch unless SLA is breached
        let metrics = aggregate_metrics(window_records, window_wall_ms, sla);
        let sla_breach = !metrics.sla_p99_compliant || !metrics.sla_p95_compliant;
        if !sla_breach && self.epoch - self.last_adjustment_epoch < 1 {
            return None;
        }

        let diag = BottleneckAnalyzer::diagnose(
            window_records,
            window_wall_ms,
            hw,
            Some(workload_summary),
            sla,
        );

        let p99_slack = (sla.max_p99_latency_ms - metrics.e2e_latency.p99_ms)
            / sla.max_p99_latency_ms.max(1.0);
        let p95_slack = (sla.max_p95_latency_ms - metrics.e2e_latency.p95_ms)
            / sla.max_p95_latency_ms.max(1.0);
        let tail_skew = metrics.e2e_latency.p95_ms / metrics.e2e_latency.p50_ms.max(1.0);
        let mut reasons: Vec<String> = Vec::new();
        let mut changed = false;

        // 1. Tail-latency / Queueing & KV-slot contention safeguard
        if sla_breach
            || p99_slack < 0.12
            || p95_slack < 0.12
            || tail_skew >= 3.2
            || diag.stage_shares_pct.queue_wait > 25.0
        {
            if tail_skew >= 3.2 && current.concurrency_limit > 2 {
                current.concurrency_limit = (current.concurrency_limit / 2).max(2);
                current.batch_wait_ms = current.batch_wait_ms.min(2.5);
                if current.max_batch_size > 4 {
                    current.max_batch_size = 4;
                }
                current.batching = BatchingStrategy::LengthBucketedAdaptive;
                changed = true;
                reasons.push(format!(
                    "Tail-skew guard (p95/p50={:.2}x): paced concurrency={} & batch_size={} to stop slot contention",
                    tail_skew,
                    current.concurrency_limit,
                    current.max_batch_size
                ));
            } else if diag.stage_shares_pct.queue_wait > 25.0 {
                // Queue-saturated: drain backlog faster by increasing batch amortization & keeping wait minimal
                if current.max_batch_size < 12 {
                    current.max_batch_size = (current.max_batch_size + 4).min(12);
                    changed = true;
                }
                if current.batch_wait_ms > 4.0 {
                    current.batch_wait_ms = 4.0;
                    changed = true;
                }
                if current.concurrency_limit < 8 {
                    current.concurrency_limit = 8;
                    changed = true;
                }
                reasons.push(format!(
                    "Queue-saturated ({:.1}% wait): scaled batch_size={} & concurrency={} with tight wait=4.0ms to drain backlog",
                    diag.stage_shares_pct.queue_wait,
                    current.max_batch_size,
                    current.concurrency_limit
                ));
            } else {
                if current.max_batch_size > 2 {
                    current.max_batch_size = (current.max_batch_size / 2).max(2);
                    changed = true;
                }
                if current.batch_wait_ms > 3.0 {
                    current.batch_wait_ms = (current.batch_wait_ms * 0.5).max(2.0);
                    changed = true;
                }
                if current.batching != BatchingStrategy::LengthBucketedAdaptive {
                    current.batching = BatchingStrategy::LengthBucketedAdaptive;
                    current.prefill_chunk_tokens = 192;
                    changed = true;
                }
                reasons.push(format!(
                    "Tightened batch_size={} & wait={:.1}ms + length-bucketing (p99_slack={:.1}%)",
                    current.max_batch_size,
                    current.batch_wait_ms,
                    p99_slack * 100.0
                ));
            }
        }

        // 2. Bottleneck-specific adaptation
        match diag.primary_bottleneck {
            BottleneckKind::UnderBatchedLatencyUnderutilized
            | BottleneckKind::MemoryBandwidthBound => {
                if p99_slack > 0.22 && current.max_batch_size < 16 {
                    current.max_batch_size = (current.max_batch_size + 2).min(16);
                    current.batch_wait_ms = (current.batch_wait_ms + 3.0).min(18.0);
                    changed = true;
                    reasons.push(format!(
                        "Expanded batch_size={} to amortize memory-bw weight reads (p99_slack={:.1}%)",
                        current.max_batch_size,
                        p99_slack * 100.0
                    ));
                }
            }
            BottleneckKind::IoTransferBound => {
                if current.memory != MemoryPolicy::PinnedZeroCopy {
                    current.memory = MemoryPolicy::PinnedZeroCopy;
                    changed = true;
                    reasons.push("Enabled PinnedZeroCopy to reduce H2D/D2H transfer overhead".to_string());
                }
                if hw.gpu.available && !hw.gpu.unified_memory && current.placement == PlacementPolicy::GpuOnly {
                    current.placement = PlacementPolicy::HybridOffload;
                    current.gpu_layer_ratio = 0.70;
                    changed = true;
                    reasons.push("Switched to HybridOffload(70% GPU) to overlap/cut transfer stall".to_string());
                }
            }
            BottleneckKind::CacheMissRedundantPrefill => {
                if current.memory != MemoryPolicy::PrefixKvReuse {
                    current.memory = MemoryPolicy::PrefixKvReuse;
                    changed = true;
                    reasons.push("Activated PrefixKvReuse to eliminate redundant prompt prefill".to_string());
                }
            }
            BottleneckKind::ComputeBoundCpu if hw.gpu.available => {
                if current.placement == PlacementPolicy::CpuOnly {
                    current.placement = PlacementPolicy::HybridOffload;
                    current.gpu_layer_ratio = 0.85;
                    changed = true;
                    reasons.push("Offloaded 85% layers to GPU to relieve CPU compute saturation".to_string());
                }
            }
            BottleneckKind::StorageIoBound => {
                if current.memory != MemoryPolicy::LayerWiseStreaming {
                    current.memory = MemoryPolicy::LayerWiseStreaming;
                    changed = true;
                    reasons.push("Retained LayerWiseStreaming with aggressive shard prefetching due to storage I/O dominance".to_string());
                }
            }
            _ => {}
        }

        // 3. Memory pressure guard (RAM/VRAM)
        if kv_pressure > 0.85 || metrics.peak_vram_mb > sla.max_vram_mb * 0.90 {
            if current.memory != MemoryPolicy::PagedEviction {
                current.memory = MemoryPolicy::PagedEviction;
                changed = true;
            }
            if current.placement == PlacementPolicy::GpuOnly && hw.gpu.available {
                current.placement = PlacementPolicy::HybridOffload;
                current.gpu_layer_ratio = 0.75;
                changed = true;
            }
            reasons.push(format!(
                "Triggered PagedEviction & 75% HybridOffload due to memory pressure ({:.0}%)",
                kv_pressure * 100.0
            ));
        }

        if changed {
            self.last_adjustment_epoch = self.epoch;
            Some(SchedulerDecisionEvent {
                epoch: self.epoch,
                window_requests: window_records.len(),
                observed_bottleneck: diag.primary_bottleneck,
                selected_policy_name: current.name.clone(),
                batch_size: current.max_batch_size,
                batch_wait_ms: current.batch_wait_ms,
                placement: format!("{:?}", current.placement),
                memory_policy: format!("{:?}", current.memory),
                reason: reasons.join("; "),
            })
        } else {
            None
        }
    }
}

impl Default for AeroAdaptiveController {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aero_core::{StageTimingsMs, WorkloadSummary};
    use aero_profiler::HardwareProfiler;

    #[test]
    fn test_tail_skew_guard_reduces_slot_contention() {
        let hw = HardwareProfiler::probe(false);
        let sla = SlaTargets::default();
        let mut ctrl = AeroAdaptiveController::new();
        let mut policy = ExecutionPolicy::aero_initial(hw.gpu.available);
        policy.concurrency_limit = 4;
        policy.max_batch_size = 8;

        let recs: Vec<RequestTelemetry> = (0..8)
            .map(|i| {
                let e2e = if i == 7 { 5000.0 } else { 150.0 };
                RequestTelemetry {
                    request_id: format!("r-{i}"),
                    prompt_tokens: 64,
                    generated_tokens: 32,
                    batch_size: 4,
                    placement_used: "ollama(qwen2.5:7b)".to_string(),
                    cache_hit_tokens: 0,
                    timings: StageTimingsMs {
                        queue_wait_ms: 10.0,
                        h2d_transfer_ms: 5.0,
                        prefill_compute_ms: 40.0,
                        decode_compute_ms: e2e - 55.0,
                        d2h_transfer_ms: 0.0,
                        sync_overhead_ms: 0.0,
                    },
                    ttft_ms: 60.0,
                    inter_token_latency_ms: 4.0,
                    e2e_latency_ms: e2e,
                    peak_ram_mb: 512.0,
                    peak_vram_mb: 4096.0,
                    cpu_utilization_pct: 30.0,
                    gpu_utilization_pct: 60.0,
                    arithmetic_intensity: 12.0,
                    flops_executed: 1e9,
                    bytes_moved: 1e8,
                    energy_joules: 10.0,
                    layer_streaming: None,
                }
            })
            .collect();

        let summary = WorkloadSummary {
            total_requests: 8,
            total_prompt_tokens: 512,
            total_output_tokens: 256,
            min_prompt_tokens: 48,
            max_prompt_tokens: 96,
            mean_prompt_tokens: 64.0,
            mean_output_tokens: 32.0,
            prefix_reuse_ratio: 0.0,
            arrival_rate_rps: 80.0,
        };
        let ev = ctrl.adapt(&mut policy, &recs, 5500.0, &hw, &summary, &sla, 0.2);
        assert!(ev.is_some());
        assert_eq!(policy.concurrency_limit, 2);
        assert!(policy.max_batch_size <= 4);
    }
}
