use aero_core::{
    BottleneckDiagnosis, BottleneckFactor, BottleneckKind, HardwareProfile, RequestTelemetry,
    SlaTargets, StageSharesPct, WorkloadSummary,
};
use aero_profiler::aggregate_metrics;

/// Online & post-run bottleneck classifier and diagnostic explainer.
pub struct BottleneckAnalyzer;

impl BottleneckAnalyzer {
    /// Diagnose bottlenecks from observed telemetry, hardware profile, workload summary, and SLA targets.
    pub fn diagnose(
        records: &[RequestTelemetry],
        total_wall_ms: f64,
        hw: &HardwareProfile,
        workload: Option<&WorkloadSummary>,
        sla: &SlaTargets,
    ) -> BottleneckDiagnosis {
        if records.is_empty() {
            return BottleneckDiagnosis {
                primary_bottleneck: BottleneckKind::Balanced,
                confidence: 0.0,
                summary: "No telemetry records collected yet.".to_string(),
                factors: vec![],
                stage_shares_pct: StageSharesPct::default(),
                arithmetic_intensity: 0.0,
                ridge_point: hw.cpu_ridge_point(),
                cache_reuse_potential_pct: 0.0,
                sla_p95_violation: false,
                sla_p99_violation: false,
            };
        }

        let metrics = aggregate_metrics(records, total_wall_ms, sla);
        let shares = &metrics.stage_shares_pct;

        let mean_ai = records.iter().map(|r| r.arithmetic_intensity).sum::<f64>()
            / records.len() as f64;
        let gpu_dominant = records
            .iter()
            .filter(|r| {
                r.placement_used.contains("gpu")
                    || r.placement_used.contains("xpu")
                    || r.placement_used.contains("cuda")
                    || r.placement_used.contains("hybrid")
            })
            .count()
            > records.len() / 2;

        let ridge_point = if gpu_dominant && hw.gpu.available {
            hw.gpu_ridge_point()
        } else {
            hw.cpu_ridge_point()
        };

        let transfer_share = shares.h2d_transfer + shares.d2h_transfer;
        let compute_share = shares.prefill_compute + shares.decode_compute;
        let sync_queue_share = shares.sync_overhead + shares.queue_wait;

        let mean_batch =
            records.iter().map(|r| r.batch_size as f64).sum::<f64>() / records.len() as f64;
        let prefix_potential_pct = workload
            .map(|w| w.prefix_reuse_ratio * 100.0)
            .unwrap_or(0.0);
        let unrealized_cache_pct = (prefix_potential_pct - metrics.kv_cache_hit_rate_pct).max(0.0);

        let mut factors: Vec<BottleneckFactor> = Vec::new();

        // 1. SLA tail latency violation
        if !metrics.sla_p99_compliant || !metrics.sla_p95_compliant {
            let over_ratio = ((metrics.e2e_latency.p99_ms / sla.max_p99_latency_ms.max(1.0))
                .max(metrics.e2e_latency.p95_ms / sla.max_p95_latency_ms.max(1.0))
                - 1.0)
                .max(0.05);
            let sev = (0.55 + over_ratio).clamp(0.0, 1.0);
            factors.push(BottleneckFactor {
                kind: BottleneckKind::SlaTailLatencyViolation,
                severity: sev,
                share_pct: shares.queue_wait,
                evidence: format!(
                    "Tail latency violates SLA (p95={:.1}ms vs {:.1}ms target, p99={:.1}ms vs {:.1}ms target; queue wait {:.1}%)",
                    metrics.e2e_latency.p95_ms,
                    sla.max_p95_latency_ms,
                    metrics.e2e_latency.p99_ms,
                    sla.max_p99_latency_ms,
                    shares.queue_wait
                ),
            });
        }

        // 2. Host <-> Device I/O / transfer bottleneck
        if transfer_share >= 18.0 {
            let sev = (transfer_share / 55.0).clamp(0.25, 1.0);
            factors.push(BottleneckFactor {
                kind: BottleneckKind::IoTransferBound,
                severity: sev,
                share_pct: transfer_share,
                evidence: format!(
                    "CPU<->GPU data transfers consume {:.1}% of total execution time (H2D={:.1}%, D2H={:.1}%)",
                    transfer_share, shares.h2d_transfer, shares.d2h_transfer
                ),
            });
        }

        // 3. Synchronization & queueing overhead
        if sync_queue_share >= 24.0 {
            let sev = (sync_queue_share / 65.0).clamp(0.25, 1.0);
            factors.push(BottleneckFactor {
                kind: BottleneckKind::SynchronizationBound,
                severity: sev,
                share_pct: sync_queue_share,
                evidence: format!(
                    "Queueing and synchronization barriers account for {:.1}% of stage time (queue={:.1}%, sync={:.1}%)",
                    sync_queue_share, shares.queue_wait, shares.sync_overhead
                ),
            });
        }

        // 4. Redundant prefill / missed KV prefix cache reuse
        if unrealized_cache_pct >= 15.0 && shares.prefill_compute >= 15.0 {
            let sev = ((unrealized_cache_pct / 75.0) * 0.8 + (shares.prefill_compute / 100.0) * 0.2)
                .clamp(0.2, 0.95);
            factors.push(BottleneckFactor {
                kind: BottleneckKind::CacheMissRedundantPrefill,
                severity: sev,
                share_pct: shares.prefill_compute,
                evidence: format!(
                    "{:.1}% of prompt tokens share reusable prefixes but KV cache hit rate is only {:.1}% while prefill takes {:.1}% of time",
                    prefix_potential_pct, metrics.kv_cache_hit_rate_pct, shares.prefill_compute
                ),
            });
        }

        // 5. Under-batched / GPU underutilized
        if mean_batch < 1.8 && metrics.mean_gpu_utilization_pct < 45.0 && hw.gpu.available {
            let sev = ((1.0 - metrics.mean_gpu_utilization_pct / 100.0) * 0.85).clamp(0.2, 0.92);
            factors.push(BottleneckFactor {
                kind: BottleneckKind::UnderBatchedLatencyUnderutilized,
                severity: sev,
                share_pct: shares.decode_compute,
                evidence: format!(
                    "Mean batch size {:.2} leaves GPU underutilized ({:.1}% util); micro-batching can amortize weight reads",
                    mean_batch, metrics.mean_gpu_utilization_pct
                ),
            });
        }

        // 6. Storage I/O bottleneck for layer-wise streaming (AAIE / AirLLM)
        let ls_records: Vec<_> = records
            .iter()
            .filter_map(|r| r.layer_streaming.as_ref())
            .collect();
        if !ls_records.is_empty() {
            let ls_n = ls_records.len() as f64;
            let mean_io_wait_ms: f64 = ls_records
                .iter()
                .map(|ls| ls.disk_to_cpu_transfer_ms + ls.layer_shard_loading_ms + ls.prefetch_wait_ms)
                .sum::<f64>()
                / ls_n;
            let mean_tot_ms: f64 = ls_records
                .iter()
                .map(|ls| ls.total_inference_latency_ms.max(1.0))
                .sum::<f64>()
                / ls_n;
            let mean_bw_mbps: f64 = ls_records
                .iter()
                .map(|ls| ls.storage_io_throughput_mbps)
                .sum::<f64>()
                / ls_n;
            let io_share = ((mean_io_wait_ms / mean_tot_ms) * 100.0).clamp(0.0, 100.0);
            if io_share >= 30.0 {
                let sev = (io_share / 75.0).clamp(0.35, 0.99);
                factors.push(BottleneckFactor {
                    kind: BottleneckKind::StorageIoBound,
                    severity: sev,
                    share_pct: io_share,
                    evidence: format!(
                        "Layer-wise disk shard streaming consumes {:.1}% of inference latency ({:.1}ms I/O @ {:.1} MB/s vs compute)",
                        io_share, mean_io_wait_ms, mean_bw_mbps
                    ),
                });
            }
        }

        // 7. Memory bandwidth vs Compute bound (Roofline)
        if compute_share >= 35.0 {
            if mean_ai < ridge_point * 0.55 {
                let sev = ((1.0 - (mean_ai / ridge_point).min(1.0)) * (compute_share / 100.0) * 1.15)
                    .clamp(0.3, 0.98);
                factors.push(BottleneckFactor {
                    kind: BottleneckKind::MemoryBandwidthBound,
                    severity: sev,
                    share_pct: shares.decode_compute,
                    evidence: format!(
                        "Roofline arithmetic intensity {:.2} FLOP/B is below hardware ridge {:.2} FLOP/B; decode weight streaming saturates memory bandwidth",
                        mean_ai, ridge_point
                    ),
                });
            } else if gpu_dominant {
                let sev = ((compute_share / 100.0) * 0.95).clamp(0.3, 0.98);
                factors.push(BottleneckFactor {
                    kind: BottleneckKind::ComputeBoundGpu,
                    severity: sev,
                    share_pct: compute_share,
                    evidence: format!(
                        "GPU kernels dominate execution ({:.1}% of time; AI={:.2} >= {:.2} ridge, GPU util={:.1}%)",
                        compute_share, mean_ai, ridge_point, metrics.mean_gpu_utilization_pct
                    ),
                });
            } else {
                let sev = ((compute_share / 100.0) * 0.98).clamp(0.35, 0.99);
                factors.push(BottleneckFactor {
                    kind: BottleneckKind::ComputeBoundCpu,
                    severity: sev,
                    share_pct: compute_share,
                    evidence: format!(
                        "CPU compute saturates execution ({:.1}% compute share, CPU util={:.1}%)",
                        compute_share, metrics.mean_cpu_utilization_pct
                    ),
                });
            }
        }

        factors.sort_by(|a, b| {
            b.severity
                .partial_cmp(&a.severity)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let (primary_bottleneck, confidence, summary) = if let Some(top) = factors.first() {
            (top.kind, (0.62 + top.severity * 0.35).min(0.98), top.evidence.clone())
        } else {
            (
                BottleneckKind::Balanced,
                0.85,
                "Execution stages and resource utilization are well balanced within SLA targets."
                    .to_string(),
            )
        };

        BottleneckDiagnosis {
            primary_bottleneck,
            confidence,
            summary,
            factors,
            stage_shares_pct: metrics.stage_shares_pct,
            arithmetic_intensity: mean_ai,
            ridge_point,
            cache_reuse_potential_pct: prefix_potential_pct,
            sla_p95_violation: !metrics.sla_p95_compliant,
            sla_p99_violation: !metrics.sla_p99_compliant,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aero_core::StageTimingsMs;
    use aero_profiler::HardwareProfiler;

    #[test]
    fn test_diagnoses_transfer_bound() {
        let hw = HardwareProfiler::probe(false);
        let sla = SlaTargets::default();
        let records: Vec<RequestTelemetry> = (0..10)
            .map(|i| RequestTelemetry {
                request_id: format!("req-{i}"),
                prompt_tokens: 128,
                generated_tokens: 16,
                batch_size: 1,
                placement_used: "gpu_only".to_string(),
                cache_hit_tokens: 0,
                timings: StageTimingsMs {
                    queue_wait_ms: 1.0,
                    h2d_transfer_ms: 42.0,
                    prefill_compute_ms: 12.0,
                    decode_compute_ms: 14.0,
                    d2h_transfer_ms: 18.0,
                    sync_overhead_ms: 3.0,
                },
                ttft_ms: 58.0,
                inter_token_latency_ms: 2.0,
                e2e_latency_ms: 90.0,
                peak_ram_mb: 512.0,
                peak_vram_mb: 512.0,
                cpu_utilization_pct: 18.0,
                gpu_utilization_pct: 25.0,
                arithmetic_intensity: 20.0,
                flops_executed: 1e9,
                bytes_moved: 5e7,
                energy_joules: 1.2,
                layer_streaming: None,
            })
            .collect();

        let diag = BottleneckAnalyzer::diagnose(&records, 900.0, &hw, None, &sla);
        assert_eq!(diag.primary_bottleneck, BottleneckKind::IoTransferBound);
    }

    #[test]
    fn test_diagnoses_storage_io_bound() {
        let hw = HardwareProfiler::probe(false);
        let sla = SlaTargets {
            max_p95_latency_ms: 5000.0,
            max_p99_latency_ms: 8000.0,
            ..SlaTargets::default()
        };
        let records: Vec<RequestTelemetry> = (0..4)
            .map(|i| RequestTelemetry {
                request_id: format!("ls-{i}"),
                prompt_tokens: 64,
                generated_tokens: 16,
                batch_size: 1,
                placement_used: "upstream_airllm(cuda:0)".to_string(),
                cache_hit_tokens: 0,
                timings: StageTimingsMs {
                    queue_wait_ms: 0.0,
                    h2d_transfer_ms: 180.0,
                    prefill_compute_ms: 25.0,
                    decode_compute_ms: 25.0,
                    d2h_transfer_ms: 2.0,
                    sync_overhead_ms: 8.0,
                },
                ttft_ms: 160.0,
                inter_token_latency_ms: 15.0,
                e2e_latency_ms: 240.0,
                peak_ram_mb: 1800.0,
                peak_vram_mb: 1600.0,
                cpu_utilization_pct: 30.0,
                gpu_utilization_pct: 40.0,
                arithmetic_intensity: 20.0,
                flops_executed: 1e9,
                bytes_moved: 5e7,
                energy_joules: 3.0,
                layer_streaming: Some(aero_core::LayerStreamingTelemetry {
                    disk_to_cpu_transfer_ms: 140.0,
                    layer_shard_loading_ms: 140.0,
                    prefetch_wait_ms: 40.0,
                    storage_io_throughput_mbps: 420.0,
                    total_inference_latency_ms: 240.0,
                    layers_streamed: 32,
                    ..Default::default()
                }),
            })
            .collect();

        let diag = BottleneckAnalyzer::diagnose(&records, 960.0, &hw, None, &sla);
        assert!(
            diag.factors
                .iter()
                .any(|f| f.kind == BottleneckKind::StorageIoBound),
            "expected StorageIoBound factor in diagnosis: {:?}",
            diag.factors
        );
    }
}
