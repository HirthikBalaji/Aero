use crate::controller::AeroAdaptiveController;
use crate::kv_cache::PrefixKvCache;
use aero_aco::{ACOOptimizer, AcoMetricsSnapshot, FeedbackRecord, PromptProcessingResult};
use aero_adapters::InferenceBackend;
use aero_analyzer::BottleneckAnalyzer;
use aero_core::{
    BatchingStrategy, BenchmarkMetrics, BottleneckDiagnosis, ExecutionPolicy, HardwareProfile,
    InferenceRequest, MemoryPolicy, ModelDescriptor, RequestTelemetry, Result,
    SchedulerDecisionEvent, SchedulerMode, SlaTargets, WorkloadTrace,
};
use aero_profiler::aggregate_metrics;

#[derive(Debug, Clone)]
pub struct RunOutcome {
    pub policy: ExecutionPolicy,
    pub backend_mode: String,
    pub metrics: BenchmarkMetrics,
    pub records: Vec<RequestTelemetry>,
    pub diagnosis: BottleneckDiagnosis,
    pub decisions: Vec<SchedulerDecisionEvent>,
    pub total_wall_ms: f64,
    pub aco_metrics: Option<AcoMetricsSnapshot>,
}

/// Executes a workload trace under a chosen policy and backend, collecting full telemetry
/// and running online adaptive control when `SchedulerMode::AeroAdaptive` is selected.
pub fn run_workload(
    trace: &WorkloadTrace,
    initial_policy: &ExecutionPolicy,
    model: &ModelDescriptor,
    hw: &HardwareProfile,
    sla: &SlaTargets,
    backend: &dyn InferenceBackend,
) -> Result<RunOutcome> {
    run_workload_with_aco(trace, initial_policy, model, hw, sla, backend, None)
}

/// Executes a workload trace with optional Latency-Aware ACO PromptProcessing on the Online Execution Plane.
pub fn run_workload_with_aco(
    trace: &WorkloadTrace,
    initial_policy: &ExecutionPolicy,
    model: &ModelDescriptor,
    hw: &HardwareProfile,
    sla: &SlaTargets,
    backend: &dyn InferenceBackend,
    aco: Option<&ACOOptimizer>,
) -> Result<RunOutcome> {
    let summary = trace.summarize();
    let mut requests = trace.requests.clone();
    requests.sort_by(|a, b| {
        a.arrival_time_ms
            .partial_cmp(&b.arrival_time_ms)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Online PromptProcessing stage: lightweight feature extraction + atomic snapshot lookup + bounded transforms.
    let pp_results: Vec<Option<PromptProcessingResult>> = if let Some(optimizer) = aco {
        requests
            .iter_mut()
            .map(|req| {
                let res = optimizer.process_prompt(
                    req.prompt.as_deref(),
                    req.prompt_tokens,
                    req.shared_prefix_tokens,
                    req.kind,
                );
                req.prompt = res.processed_prompt.clone();
                req.prompt_tokens = res.adjusted_prompt_tokens;
                req.shared_prefix_tokens = res.adjusted_shared_prefix_tokens;
                Some(res)
            })
            .collect()
    } else {
        vec![None; requests.len()]
    };

    let mut controller = AeroAdaptiveController::new();
    let (mut policy, mut decisions) = if initial_policy.mode == SchedulerMode::AeroAdaptive {
        controller.seed_policy(&requests, hw, sla)
    } else {
        (initial_policy.clone(), Vec::new())
    };

    let mut kv_cache = PrefixKvCache::new(policy.kv_cache_budget_mb);
    let mut all_records: Vec<RequestTelemetry> = Vec::with_capacity(requests.len());

    let mut idx = 0usize;
    let mut sim_clock_ms = requests.first().map(|r| r.arrival_time_ms).unwrap_or(0.0);
    let first_arrival = sim_clock_ms;
    let window_size = (requests.len() / 4).clamp(6, 20);
    let mut window_start = 0usize;
    let mut window_start_clock = sim_clock_ms;

    while idx < requests.len() {
        if sim_clock_ms < requests[idx].arrival_time_ms {
            sim_clock_ms = requests[idx].arrival_time_ms;
        }

        // Form a batch respecting batch_wait_ms and max_batch_size
        let wait_until = sim_clock_ms + policy.batch_wait_ms;
        let mut ready_indices: Vec<usize> = Vec::new();
        let mut scan = idx;
        while scan < requests.len()
            && ready_indices.len() < policy.max_batch_size * 2
            && (requests[scan].arrival_time_ms <= wait_until || ready_indices.is_empty())
        {
            ready_indices.push(scan);
            scan += 1;
            if policy.max_batch_size == 1 {
                break;
            }
        }

        // Select up to max_batch_size from ready_indices; if LengthBucketedAdaptive, group
        // compatible-length + shared-prefix ready requests together to eliminate head-of-line
        // prefill blocking and maximize KV cache locality.
        let batch_end = if policy.batching == BatchingStrategy::LengthBucketedAdaptive
            && ready_indices.len() > 1
        {
            let ready_end = idx + ready_indices.len();
            let anchor_len = requests[idx].prompt_tokens.max(1) as f64;
            let anchor_gen = requests[idx].max_new_tokens.max(1) as f64;
            let anchor_prefix = requests[idx].prefix_key.clone();
            let mut candidates: Vec<(usize, InferenceRequest)> =
                requests[idx..ready_end].iter().cloned().enumerate().collect();
            // Sort non-anchor candidates to prioritize shared prefix + close prompt/decode lengths
            if candidates.len() > 2 {
                candidates[1..].sort_by(|a, b| {
                    let a_pfx = a.1.prefix_key.is_some() && a.1.prefix_key == anchor_prefix;
                    let b_pfx = b.1.prefix_key.is_some() && b.1.prefix_key == anchor_prefix;
                    b_pfx
                        .cmp(&a_pfx)
                        .then_with(|| {
                            let a_diff = (a.1.prompt_tokens as f64 - anchor_len).abs()
                                + (a.1.max_new_tokens as f64 - anchor_gen).abs() * 2.0;
                            let b_diff = (b.1.prompt_tokens as f64 - anchor_len).abs()
                                + (b.1.max_new_tokens as f64 - anchor_gen).abs() * 2.0;
                            a_diff
                                .partial_cmp(&b_diff)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .then_with(|| a.0.cmp(&b.0))
                });
            }
            let mut in_bucket: Vec<InferenceRequest> = Vec::with_capacity(policy.max_batch_size);
            let mut deferred: Vec<InferenceRequest> = Vec::new();
            for (_, req) in candidates {
                let prompt_ratio = (req.prompt_tokens.max(1) as f64) / anchor_len;
                let gen_ratio = (req.max_new_tokens.max(1) as f64) / anchor_gen;
                if in_bucket.len() < policy.max_batch_size
                    && (0.40..=2.4).contains(&prompt_ratio)
                    && (0.45..=2.1).contains(&gen_ratio)
                {
                    in_bucket.push(req);
                } else {
                    deferred.push(req);
                }
            }
            let count = in_bucket.len().max(1);
            let mut reordered = in_bucket;
            reordered.extend(deferred);
            requests[idx..ready_end].clone_from_slice(&reordered);
            idx + count
        } else {
            (idx + policy.max_batch_size).min(idx + ready_indices.len())
        };

        let batch_slice = &requests[idx..batch_end];
        let batch_refs: Vec<&InferenceRequest> = batch_slice.iter().collect();
        let latest_arrival = batch_slice
            .iter()
            .map(|r| r.arrival_time_ms)
            .fold(sim_clock_ms, f64::max);
        let dispatch_clock = sim_clock_ms.max(latest_arrival);

        let queue_waits: Vec<f64> = batch_slice
            .iter()
            .map(|r| (dispatch_clock - r.arrival_time_ms).max(0.0))
            .collect();

        let kv_enabled = matches!(
            policy.memory,
            MemoryPolicy::PrefixKvReuse | MemoryPolicy::PagedEviction
        );
        let cache_hits: Vec<usize> = batch_slice
            .iter()
            .map(|r| {
                kv_cache.access_or_insert(
                    r.prefix_key.as_deref(),
                    r.shared_prefix_tokens,
                    model.kv_bytes_per_token(),
                    kv_enabled,
                )
            })
            .collect();

        let batch_records = backend.execute_batch(
            &batch_refs,
            &queue_waits,
            &cache_hits,
            &policy,
            model,
            hw,
            kv_cache.used_mb(),
        )?;

        // Advance simulation clock: continuous/length-bucketed batches retire early slots smoothly,
        // whereas static micro-batches synchronize on the slowest sequence in the batch.
        let batch_exec_ms = if matches!(
            policy.batching,
            BatchingStrategy::ContinuousLatencyBounded | BatchingStrategy::LengthBucketedAdaptive
        ) && !batch_records.is_empty()
        {
            let sum_exec: f64 = batch_records
                .iter()
                .map(|r| (r.e2e_latency_ms - r.timings.queue_wait_ms).max(0.0))
                .sum();
            sum_exec / (batch_records.len() as f64)
        } else {
            batch_records
                .iter()
                .map(|r| r.e2e_latency_ms - r.timings.queue_wait_ms)
                .fold(0.0_f64, f64::max)
        };
        let concurrency_divisor = (policy.concurrency_limit.max(1) as f64).sqrt().min(2.2);
        sim_clock_ms = dispatch_clock + (batch_exec_ms / concurrency_divisor);

        if let Some(optimizer) = aco {
            for (local_i, rec) in batch_records.iter().enumerate() {
                optimizer.metrics_registry().record_inference_timings(
                    rec.ttft_ms,
                    rec.timings.queue_wait_ms,
                    rec.timings.prefill_compute_ms,
                    rec.timings.decode_compute_ms,
                    0.0,
                );
                if let Some(Some(pp)) = pp_results.get(idx + local_i) {
                    optimizer.submit_feedback(FeedbackRecord {
                        strategy_id: pp.strategy_id.clone(),
                        category: pp.features.category,
                        complexity: pp.features.complexity,
                        processing_duration_ms: pp.overhead_ms,
                        input_tokens: rec.prompt_tokens,
                        output_tokens: rec.generated_tokens,
                        benchmark_correctness: None,
                        quality_score: if rec.ttft_ms <= sla.max_ttft_ms {
                            0.9
                        } else {
                            0.65
                        },
                        failed: false,
                        failure_reason: None,
                        operations: pp.operations_executed.clone(),
                    });
                }
            }
        }

        all_records.extend(batch_records);
        idx = batch_end;

        // Online closed-loop adaptation
        if policy.mode == SchedulerMode::AeroAdaptive
            && (all_records.len() - window_start >= window_size || idx == requests.len())
            && idx < requests.len()
        {
            let window_slice = &all_records[window_start..];
            let w_wall = (sim_clock_ms - window_start_clock).max(1.0);
            if let Some(ev) = controller.adapt(
                &mut policy,
                window_slice,
                w_wall,
                hw,
                &summary,
                sla,
                kv_cache.pressure_ratio(),
            ) {
                decisions.push(ev);
            }
            window_start = all_records.len();
            window_start_clock = sim_clock_ms;
        }
    }

    let total_wall_ms = (sim_clock_ms - first_arrival).max(1.0);
    let metrics = aggregate_metrics(&all_records, total_wall_ms, sla);
    let diagnosis =
        BottleneckAnalyzer::diagnose(&all_records, total_wall_ms, hw, Some(&summary), sla);

    Ok(RunOutcome {
        policy,
        backend_mode: backend.mode().as_str().to_string(),
        metrics,
        records: all_records,
        diagnosis,
        decisions,
        total_wall_ms,
        aco_metrics: aco.map(|o| o.get_metrics()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aero_adapters::CalibratedBackend;
    use aero_core::RequestKind;
    use aero_profiler::HardwareProfiler;

    #[test]
    fn test_aero_adaptive_improves_over_fifo() {
        let hw = HardwareProfiler::probe(false);
        let model = ModelDescriptor::synthetic_llm("test-1.5b", 1500.0);
        let sla = SlaTargets {
            max_p95_latency_ms: 900.0,
            max_p99_latency_ms: 1400.0,
            max_ttft_ms: 400.0,
            max_ram_mb: 12288.0,
            max_vram_mb: 8192.0,
        };

        let requests: Vec<InferenceRequest> = (0..32)
            .map(|i| InferenceRequest {
                id: format!("r-{i}"),
                arrival_time_ms: (i as f64) * 8.0,
                prompt: None,
                prompt_tokens: if i % 5 == 0 { 512 } else { 128 },
                max_new_tokens: 32,
                prefix_key: Some("sys_prompt_v1".to_string()),
                shared_prefix_tokens: 96,
                kind: RequestKind::RagQuery,
                sla_deadline_ms: None,
                payload_transfer_bytes: None,
            })
            .collect();

        let trace = WorkloadTrace {
            name: "mixed_rag".to_string(),
            description: "Mixed length with shared prefix".to_string(),
            requests,
        };

        let fifo = ExecutionPolicy::baseline_fifo();
        let aero = ExecutionPolicy::aero_initial(hw.gpu.available);

        let res_fifo = run_workload(&trace, &fifo, &model, &hw, &sla, &CalibratedBackend).unwrap();
        let res_aero = run_workload(&trace, &aero, &model, &hw, &sla, &CalibratedBackend).unwrap();

        assert!(
            res_aero.metrics.throughput_tokens_per_sec > res_fifo.metrics.throughput_tokens_per_sec
        );
        assert!(res_aero.metrics.kv_cache_hit_rate_pct > 20.0);
    }

    #[test]
    fn test_run_workload_with_aco_enabled_and_disabled() {
        let hw = HardwareProfiler::probe(false);
        let model = ModelDescriptor::synthetic_llm("test-1.5b", 1500.0);
        let sla = SlaTargets::default();
        let requests = vec![
            InferenceRequest {
                id: "aco-1".into(),
                arrival_time_ms: 0.0,
                prompt: Some("What is 2+2?".into()),
                prompt_tokens: 16,
                max_new_tokens: 16,
                prefix_key: None,
                shared_prefix_tokens: 0,
                kind: RequestKind::Chat,
                sla_deadline_ms: None,
                payload_transfer_bytes: None,
            },
            InferenceRequest {
                id: "aco-2".into(),
                arrival_time_ms: 10.0,
                prompt: Some("Analyze this long context...\n\n\nDetails...\n\n\nMore...".into()),
                prompt_tokens: 1024,
                max_new_tokens: 32,
                prefix_key: Some("doc".into()),
                shared_prefix_tokens: 64,
                kind: RequestKind::RagQuery,
                sla_deadline_ms: None,
                payload_transfer_bytes: None,
            },
        ];
        let trace = WorkloadTrace {
            name: "aco_sched_test".into(),
            description: "ACO scheduler integration".into(),
            requests,
        };
        let policy = ExecutionPolicy::aero_initial(hw.gpu.available);

        let aco_on = ACOOptimizer::initialize(aero_core::AcoConfig::default()).unwrap();
        let out_on = run_workload_with_aco(
            &trace,
            &policy,
            &model,
            &hw,
            &sla,
            &CalibratedBackend,
            Some(&aco_on),
        )
        .unwrap();
        assert_eq!(out_on.records.len(), 2);
        let m_on = out_on.aco_metrics.unwrap();
        assert_eq!(m_on.aco_strategy_selected_total, 2);
        aco_on.shutdown();

        let mut cfg_off = aero_core::AcoConfig::default();
        cfg_off.enabled = false;
        let aco_off = ACOOptimizer::initialize(cfg_off).unwrap();
        let out_off = run_workload_with_aco(
            &trace,
            &policy,
            &model,
            &hw,
            &sla,
            &CalibratedBackend,
            Some(&aco_off),
        )
        .unwrap();
        assert_eq!(out_off.records.len(), 2);
        let m_off = out_off.aco_metrics.unwrap();
        assert_eq!(m_off.aco_strategy_fallback_total, 2);
        aco_off.shutdown();
    }
}
