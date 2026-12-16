use aero_aco::{ACOOptimizer, AcoMetricsSnapshot};
use aero_adapters::{
    load_model_descriptor, BackendMode, CalibratedBackend, InferenceBackend, NativeRustBackend,
    PythonBridgeBackend,
};
use aero_core::{
    compute_ci95, AcoConfig, AeroError, AirLlmConfig, ExecutionPolicy, HardwareProfile,
    InferenceRequest, ModelDescriptor, OptimizationProposal, PolicyTrialAggregate, ProposalStatus,
    RequestKind, Result, SlaTargets, WorkloadSummary, WorkloadTrace,
};
use aero_profiler::HardwareProfiler;
use aero_scheduler::run_workload_with_aco;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentConfig {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub model: String,
    pub workload: String,
    #[serde(default = "default_trials")]
    pub trials: usize,
    #[serde(default = "default_backend")]
    pub backend: BackendMode,
    #[serde(default)]
    pub sla: SlaTargets,
    #[serde(default)]
    pub policies: Vec<String>,
    #[serde(default = "default_output_dir")]
    pub output_dir: String,
    #[serde(default)]
    pub airllm: AirLlmConfig,
    #[serde(default)]
    pub aco: AcoConfig,
}

fn default_trials() -> usize {
    5
}
fn default_backend() -> BackendMode {
    BackendMode::Calibrated
}
fn default_output_dir() -> String {
    "aero_reports".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExperimentReport {
    pub experiment_name: String,
    pub generated_at: DateTime<Utc>,
    pub hardware: HardwareProfile,
    pub model: ModelDescriptor,
    pub workload_summary: WorkloadSummary,
    pub sla_targets: SlaTargets,
    pub results: Vec<PolicyTrialAggregate>,
    pub proposals: Vec<OptimizationProposal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aco_metrics: Option<AcoMetricsSnapshot>,
}

pub fn load_experiment_config(path: &Path) -> Result<ExperimentConfig> {
    let raw = std::fs::read_to_string(path)?;
    serde_yaml::from_str(&raw).map_err(|e| AeroError::InvalidConfig(e.to_string()))
}

pub fn load_workload_trace(spec: &str, base_dir: Option<&Path>) -> Result<WorkloadTrace> {
    match spec {
        "preset:mixed_rag" => return Ok(preset_mixed_rag()),
        "preset:transfer_heavy" => return Ok(preset_transfer_heavy()),
        "preset:bursty_chat" => return Ok(preset_bursty_chat()),
        _ => {}
    }

    let p = Path::new(spec);
    let resolved = if p.is_absolute() || p.exists() {
        p.to_path_buf()
    } else if let Some(dir) = base_dir {
        dir.join(p)
    } else {
        p.to_path_buf()
    };

    let raw = std::fs::read_to_string(&resolved)?;
    serde_json::from_str(&raw).map_err(AeroError::from)
}

pub fn preset_mixed_rag() -> WorkloadTrace {
    let requests = (0..48)
        .map(|i| {
            let is_long = i % 6 == 0;
            let is_medium = i % 3 == 0 && !is_long;
            let prompt_tokens = if is_long {
                1024
            } else if is_medium {
                384
            } else {
                160
            };
            let max_new_tokens = if is_long { 48 } else { 28 };
            let prefix_bucket = i % 3;
            InferenceRequest {
                id: format!("rag-{i:03}"),
                arrival_time_ms: (i as f64) * 14.0,
                prompt: None,
                prompt_tokens,
                max_new_tokens,
                prefix_key: Some(format!("rag_system_prompt_{prefix_bucket}")),
                shared_prefix_tokens: 120,
                kind: RequestKind::RagQuery,
                sla_deadline_ms: None,
                payload_transfer_bytes: None,
            }
        })
        .collect();

    WorkloadTrace {
        name: "mixed_rag_preset".to_string(),
        description: "Mixed prompt lengths with 3 shared RAG system prefixes".to_string(),
        requests,
    }
}

pub fn preset_transfer_heavy() -> WorkloadTrace {
    let requests = (0..40)
        .map(|i| InferenceRequest {
            id: format!("xfer-{i:03}"),
            arrival_time_ms: (i as f64) * 10.0,
            prompt: None,
            prompt_tokens: 64,
            max_new_tokens: 12,
            prefix_key: None,
            shared_prefix_tokens: 0,
            kind: RequestKind::Embedding,
            sla_deadline_ms: None,
            payload_transfer_bytes: Some(2 * 1024 * 1024), // 2MB multimodal/embedding tensor transfer
        })
        .collect();
    WorkloadTrace {
        name: "transfer_heavy_preset".to_string(),
        description: "Short compute with heavy H2D/D2H payload transfers".to_string(),
        requests,
    }
}

pub fn preset_bursty_chat() -> WorkloadTrace {
    let requests = (0..50)
        .map(|i| {
            let burst = (i / 10) as f64;
            InferenceRequest {
                id: format!("chat-{i:03}"),
                arrival_time_ms: burst * 220.0 + ((i % 10) as f64) * 3.0,
                prompt: None,
                prompt_tokens: 96 + (i % 4) * 64,
                max_new_tokens: 32 + (i % 3) * 16,
                prefix_key: if i % 2 == 0 {
                    Some("chat_sys_default".to_string())
                } else {
                    None
                },
                shared_prefix_tokens: if i % 2 == 0 { 64 } else { 0 },
                kind: RequestKind::Chat,
                sla_deadline_ms: None,
                payload_transfer_bytes: None,
            }
        })
        .collect();
    WorkloadTrace {
        name: "bursty_chat_preset".to_string(),
        description: "Bursty chat arrivals testing queue buildup vs tail latency".to_string(),
        requests,
    }
}

pub fn resolve_policy(name: &str, gpu_available: bool) -> ExecutionPolicy {
    match name.to_ascii_lowercase().as_str() {
        "baseline_fifo" | "fifo" | "original" => ExecutionPolicy::baseline_fifo(),
        "static_batch" | "static_batch_4" => ExecutionPolicy::static_batch(4),
        "static_batch_8" => ExecutionPolicy::static_batch(8),
        "throughput_greedy" | "greedy" => ExecutionPolicy::throughput_greedy(16),
        "aero" | "aero_adaptive" | "adaptive" => ExecutionPolicy::aero_initial(gpu_available),
        other => {
            let mut p = ExecutionPolicy::static_batch(4);
            p.name = other.to_string();
            p
        }
    }
}

pub fn make_backend(mode: BackendMode) -> Box<dyn InferenceBackend> {
    make_backend_with_config(mode, None)
}

pub fn make_backend_with_config(
    mode: BackendMode,
    airllm: Option<AirLlmConfig>,
) -> Box<dyn InferenceBackend> {
    match mode {
        BackendMode::Calibrated => Box::new(CalibratedBackend),
        BackendMode::NativeRust => Box::new(NativeRustBackend),
        BackendMode::PyTorchXpu
        | BackendMode::PyTorchCuda
        | BackendMode::PyTorchCpu
        | BackendMode::OnnxRuntime
        | BackendMode::Ollama
        | BackendMode::AirLlm
        | BackendMode::Auto => {
            Box::new(PythonBridgeBackend::with_airllm(mode, airllm.unwrap_or_default()))
        }
    }
}

/// Runs a controlled multi-policy experiment with repeated trials and 95% confidence intervals.
pub fn run_experiment(config: &ExperimentConfig, base_dir: Option<&Path>) -> Result<ExperimentReport> {
    config.aco.validate()?;
    let aco_opt = if config.aco.enabled {
        Some(ACOOptimizer::initialize(config.aco.clone())?)
    } else {
        None
    };

    let mut airllm_cfg = config.airllm.clone();
    let hw = HardwareProfiler::probe(true);
    let model = load_model_descriptor(&config.model)?;
    let trace = load_workload_trace(&config.workload, base_dir)?;
    let workload_summary = trace.summarize();
    if config.backend == BackendMode::AirLlm && !airllm_cfg.enabled {
        airllm_cfg.enabled = true;
    }
    let backend = make_backend_with_config(config.backend, Some(airllm_cfg));

    let policy_names: Vec<String> = if config.policies.is_empty() {
        vec![
            "baseline_fifo".to_string(),
            "static_batch_4".to_string(),
            "throughput_greedy".to_string(),
            "aero_adaptive".to_string(),
        ]
    } else {
        config.policies.clone()
    };

    let trials = config.trials.max(1);
    let mut results: Vec<PolicyTrialAggregate> = Vec::with_capacity(policy_names.len());

    for pname in &policy_names {
        let initial_policy = resolve_policy(pname, hw.gpu.available);
        let mut tps_vals = Vec::with_capacity(trials);
        let mut p50_vals = Vec::with_capacity(trials);
        let mut p95_vals = Vec::with_capacity(trials);
        let mut p99_vals = Vec::with_capacity(trials);
        let mut ttft95_vals = Vec::with_capacity(trials);
        let mut itl_vals = Vec::with_capacity(trials);

        let mut last_outcome = None;
        for t in 0..trials {
            // Apply tiny reproducible arrival jitter (0.0 .. 1.5ms) on trials > 0 to measure sensitivity
            let mut trial_trace = trace.clone();
            if t > 0 {
                for (i, req) in trial_trace.requests.iter_mut().enumerate() {
                    let jitter = (((i * 31 + t * 17) % 10) as f64) * 0.15;
                    req.arrival_time_ms += jitter;
                }
            }
            let outcome = run_workload_with_aco(
                &trial_trace,
                &initial_policy,
                &model,
                &hw,
                &config.sla,
                backend.as_ref(),
                aco_opt.as_ref(),
            )?;
            tps_vals.push(outcome.metrics.throughput_tokens_per_sec);
            p50_vals.push(outcome.metrics.e2e_latency.p50_ms);
            p95_vals.push(outcome.metrics.e2e_latency.p95_ms);
            p99_vals.push(outcome.metrics.e2e_latency.p99_ms);
            ttft95_vals.push(outcome.metrics.ttft.p95_ms);
            itl_vals.push(outcome.metrics.inter_token_latency.mean_ms);
            last_outcome = Some(outcome);
        }

        let last = last_outcome.expect("trials >= 1");
        results.push(PolicyTrialAggregate {
            policy: last.policy,
            backend_mode: last.backend_mode,
            throughput_tps: compute_ci95(&tps_vals),
            e2e_p50_ms: compute_ci95(&p50_vals),
            e2e_p95_ms: compute_ci95(&p95_vals),
            e2e_p99_ms: compute_ci95(&p99_vals),
            ttft_p95_ms: compute_ci95(&ttft95_vals),
            itl_mean_ms: compute_ci95(&itl_vals),
            peak_ram_mb: last.metrics.peak_ram_mb,
            peak_vram_mb: last.metrics.peak_vram_mb,
            mean_gpu_util_pct: last.metrics.mean_gpu_utilization_pct,
            mean_cpu_util_pct: last.metrics.mean_cpu_utilization_pct,
            kv_cache_hit_rate_pct: last.metrics.kv_cache_hit_rate_pct,
            energy_joules: last.metrics.total_energy_joules,
            sla_compliant: last.metrics.sla_p95_compliant && last.metrics.sla_p99_compliant,
            diagnosis: last.diagnosis,
            decisions: last.decisions,
        });
    }

    let proposals = build_proposals(&results);
    let aco_metrics = aco_opt.as_ref().map(|o| {
        let m = o.get_metrics();
        o.shutdown();
        m
    });

    Ok(ExperimentReport {
        experiment_name: config.name.clone(),
        generated_at: Utc::now(),
        hardware: hw,
        model,
        workload_summary,
        sla_targets: config.sla.clone(),
        results,
        proposals,
        aco_metrics,
    })
}

fn pct_delta(new_val: f64, base_val: f64) -> f64 {
    if base_val.abs() < 1e-9 {
        0.0
    } else {
        ((new_val - base_val) / base_val) * 100.0
    }
}

fn build_proposals(results: &[PolicyTrialAggregate]) -> Vec<OptimizationProposal> {
    let Some(baseline) = results.first() else {
        return vec![];
    };

    let mut proposals = Vec::new();
    for candidate in results.iter().skip(1) {
        if !candidate.sla_compliant {
            continue;
        }
        let tp_delta = pct_delta(candidate.throughput_tps.mean, baseline.throughput_tps.mean);
        let p95_delta = pct_delta(candidate.e2e_p95_ms.mean, baseline.e2e_p95_ms.mean);
        let p99_delta = pct_delta(candidate.e2e_p99_ms.mean, baseline.e2e_p99_ms.mean);
        let ttft_delta = pct_delta(candidate.ttft_p95_ms.mean, baseline.ttft_p95_ms.mean);
        let vram_delta = pct_delta(candidate.peak_vram_mb, baseline.peak_vram_mb.max(1.0));

        proposals.push(OptimizationProposal {
            id: format!("opt-{}", candidate.policy.name),
            title: format!("Adopt `{}` Execution Policy", candidate.policy.name),
            rationale: format!(
                "Addresses baseline bottleneck ({:?}): throughput {:+.1}%, p95 {:+.1}%, p99 {:+.1}%, KV hit rate {:.1}% while meeting SLA targets.",
                baseline.diagnosis.primary_bottleneck,
                tp_delta,
                p95_delta,
                p99_delta,
                candidate.kv_cache_hit_rate_pct
            ),
            baseline_policy: baseline.policy.name.clone(),
            recommended_policy: candidate.policy.clone(),
            throughput_delta_pct: tp_delta,
            p95_latency_delta_pct: p95_delta,
            p99_latency_delta_pct: p99_delta,
            ttft_delta_pct: ttft_delta,
            vram_delta_pct: vram_delta,
            sla_compliant: candidate.sla_compliant,
            status: ProposalStatus::PendingReview,
        });
    }

    proposals.sort_by(|a, b| {
        b.throughput_delta_pct
            .partial_cmp(&a.throughput_delta_pct)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    proposals
}

pub fn render_markdown_report(report: &ExperimentReport) -> String {
    let mut md = String::new();
    md.push_str(&format!("# AERO Optimization Report: {}\n\n", report.experiment_name));
    md.push_str(&format!(
        "- **Generated:** {}\n- **Host CPU:** {} ({} cores / {} threads, ~{:.0} GFLOP/s, {:.1} GB/s BW)\n- **GPU:** {} (available={}, VRAM={:.0} MB, unified={})\n- **Model:** {} ({:?}, arch={}, {:.1}M params, quant={})\n- **Workload:** {} requests, mean prompt={:.1} tok, mean gen={:.1} tok, prefix reuse potential={:.1}%\n- **SLA Targets:** p95 <= {:.0} ms, p99 <= {:.0} ms, TTFT p95 <= {:.0} ms\n\n",
        report.generated_at.to_rfc3339(),
        report.hardware.cpu.brand,
        report.hardware.cpu.physical_cores,
        report.hardware.cpu.logical_threads,
        report.hardware.cpu.estimated_gflops,
        report.hardware.cpu.estimated_mem_bw_gbps,
        report.hardware.gpu.name,
        report.hardware.gpu.available,
        report.hardware.gpu.total_vram_mb,
        report.hardware.gpu.unified_memory,
        report.model.name,
        report.model.format,
        report.model.architecture,
        report.model.parameter_count_millions,
        report.model.quantization,
        report.workload_summary.total_requests,
        report.workload_summary.mean_prompt_tokens,
        report.workload_summary.mean_output_tokens,
        report.workload_summary.prefix_reuse_ratio * 100.0,
        report.sla_targets.max_p95_latency_ms,
        report.sla_targets.max_p99_latency_ms,
        report.sla_targets.max_ttft_ms,
    ));

    md.push_str("## Policy Benchmark Comparison (Mean ± 95% CI)\n\n");
    md.push_str("| Policy | Throughput (tok/s) | E2E p50 (ms) | E2E p95 (ms) | E2E p99 (ms) | TTFT p95 (ms) | KV Hit % | GPU Util % | SLA Pass |\n");
    md.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");

    for r in &report.results {
        md.push_str(&format!(
            "| `{}` | {:.1} [{:.1}, {:.1}] | {:.1} | {:.1} | {:.1} | {:.1} | {:.1}% | {:.1}% | {} |\n",
            r.policy.name,
            r.throughput_tps.mean,
            r.throughput_tps.ci95_low,
            r.throughput_tps.ci95_high,
            r.e2e_p50_ms.mean,
            r.e2e_p95_ms.mean,
            r.e2e_p99_ms.mean,
            r.ttft_p95_ms.mean,
            r.kv_cache_hit_rate_pct,
            r.mean_gpu_util_pct,
            if r.sla_compliant { "PASS" } else { "FAIL" }
        ));
    }

    md.push_str("\n## Bottleneck Diagnosis\n\n");
    for r in &report.results {
        md.push_str(&format!(
            "### `{}` — Primary: `{:?}` ({:.0}% confidence)\n{}\n\n",
            r.policy.name,
            r.diagnosis.primary_bottleneck,
            r.diagnosis.confidence * 100.0,
            r.diagnosis.summary
        ));
    }

    md.push_str("## Actionable Optimization Proposals (Accept / Reject)\n\n");
    if report.proposals.is_empty() {
        md.push_str("No SLA-compliant candidate outperformed the baseline configuration.\n");
    } else {
        for p in &report.proposals {
            md.push_str(&format!(
                "- **{}** (`{}`)\n  - {}\n  - Throughput: `{:+.1}%` | p95 Latency: `{:+.1}%` | p99 Latency: `{:+.1}%` | TTFT: `{:+.1}%`\n  - Status: `{:?}` (Apply via `aero apply --proposal {}`)\n",
                p.title,
                p.id,
                p.rationale,
                p.throughput_delta_pct,
                p.p95_latency_delta_pct,
                p.p99_latency_delta_pct,
                p.ttft_delta_pct,
                p.status,
                p.id
            ));
        }
    }

    md
}

pub fn write_report_artifacts(report: &ExperimentReport, out_dir: &Path) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let json_path = out_dir.join("report.json");
    let md_path = out_dir.join("report.md");
    let proposals_path = out_dir.join("proposals.json");
    let csv_path = out_dir.join("summary.csv");

    std::fs::write(&json_path, serde_json::to_string_pretty(report)?)?;
    std::fs::write(&md_path, render_markdown_report(report))?;
    std::fs::write(&proposals_path, serde_json::to_string_pretty(&report.proposals)?)?;

    let mut csv = String::from(
        "policy,backend,throughput_tps,throughput_ci_low,throughput_ci_high,p50_ms,p95_ms,p99_ms,ttft_p95_ms,itl_ms,peak_ram_mb,peak_vram_mb,gpu_util_pct,kv_hit_pct,energy_j,sla_compliant\n",
    );
    for r in &report.results {
        csv.push_str(&format!(
            "{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{:.2},{:.2},{:.2},{:.3},{}\n",
            r.policy.name,
            r.backend_mode,
            r.throughput_tps.mean,
            r.throughput_tps.ci95_low,
            r.throughput_tps.ci95_high,
            r.e2e_p50_ms.mean,
            r.e2e_p95_ms.mean,
            r.e2e_p99_ms.mean,
            r.ttft_p95_ms.mean,
            r.itl_mean_ms.mean,
            r.peak_ram_mb,
            r.peak_vram_mb,
            r.mean_gpu_util_pct,
            r.kv_cache_hit_rate_pct,
            r.energy_joules,
            r.sla_compliant
        ));
    }
    std::fs::write(&csv_path, csv)?;
    Ok(())
}
