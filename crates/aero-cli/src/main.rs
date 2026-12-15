use aero_adapters::{load_model_descriptor, BackendMode};
use aero_benchmark::{
    load_experiment_config, load_workload_trace, make_backend_with_config, render_markdown_report,
    resolve_policy, run_experiment, write_report_artifacts, ExperimentReport,
};
use aero_core::{AirLlmConfig, OptimizationProposal, ProposalStatus, SlaTargets};
use aero_profiler::HardwareProfiler;
use aero_scheduler::run_workload;
use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use std::path::{Path, PathBuf};
use std::process::Command;
use tiny_http::{Header, Method, Response, Server};

#[derive(Parser)]
#[command(
    name = "aero",
    version,
    about = "AERO: Adaptive Execution Runtime for AI — Hardware-aware profiling, bottleneck diagnosis, and joint adaptive scheduling."
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliBackend {
    Calibrated,
    NativeRust,
    PytorchXpu,
    PytorchCuda,
    PytorchCpu,
    Onnxruntime,
    Ollama,
    Airllm,
    Auto,
}

impl From<CliBackend> for BackendMode {
    fn from(value: CliBackend) -> Self {
        match value {
            CliBackend::Calibrated => BackendMode::Calibrated,
            CliBackend::NativeRust => BackendMode::NativeRust,
            CliBackend::PytorchXpu => BackendMode::PyTorchXpu,
            CliBackend::PytorchCuda => BackendMode::PyTorchCuda,
            CliBackend::PytorchCpu => BackendMode::PyTorchCpu,
            CliBackend::Onnxruntime => BackendMode::OnnxRuntime,
            CliBackend::Ollama => BackendMode::Ollama,
            CliBackend::Airllm => BackendMode::AirLlm,
            CliBackend::Auto => BackendMode::Auto,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Run a model against a workload trace with bottleneck profiling and adaptive scheduling.
    Run {
        /// Path to .gguf / .onnx model, or `synthetic:1500`
        model: String,
        /// Path to workload JSON or preset (`preset:mixed_rag`, `preset:transfer_heavy`, `preset:bursty_chat`)
        #[arg(long)]
        workload: String,
        /// Scheduling policy (`aero_adaptive`, `baseline_fifo`, `static_batch_4`, `throughput_greedy`)
        #[arg(long, default_value = "aero_adaptive")]
        policy: String,
        /// Execution backend
        #[arg(long, value_enum, default_value_t = CliBackend::NativeRust)]
        backend: CliBackend,
        /// Target p95 end-to-end latency in ms
        #[arg(long, default_value_t = 450.0)]
        p95_ms: f64,
        /// Target p99 end-to-end latency in ms
        #[arg(long, default_value_t = 750.0)]
        p99_ms: f64,
        /// Target TTFT p95 in ms
        #[arg(long, default_value_t = 180.0)]
        ttft_ms: f64,
        /// Output full JSON telemetry
        #[arg(long)]
        json: bool,
    },

    /// Profile an experiment YAML config across policies and generate an optimization report.
    Profile {
        /// Path to experiment.yaml
        #[arg(long)]
        config: PathBuf,
        /// Override output directory
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },

    /// Explicitly accept or reject a generated optimization proposal without mutating app code.
    Apply {
        /// Path to proposals.json
        #[arg(long, default_value = "aero_reports/proposals.json")]
        proposals: PathBuf,
        /// Proposal ID (e.g., opt-aero_adaptive)
        #[arg(long)]
        proposal: String,
        /// Reject the proposal instead of accepting it
        #[arg(long)]
        reject: bool,
    },

    /// Inspect a GGUF or ONNX model header and estimate memory footprint.
    Inspect {
        model: String,
    },

    /// Run AAIE execution planning (memory/storage analysis + explainable backend choice).
    Plan {
        /// Model path, HuggingFace repo id, `ollama:<tag>`, or `synthetic:<M>`
        model: String,
        /// Optional workload JSON or preset
        #[arg(long, default_value = "preset:mixed_rag")]
        workload: String,
        /// Enable AirLLM layer-wise intelligence evaluation
        #[arg(long)]
        airllm: bool,
        /// Execution mode (`auto`, `force_airllm`, `disabled`)
        #[arg(long, default_value = "auto")]
        execution_mode: String,
        /// Custom shard storage cache directory
        #[arg(long)]
        cache_dir: Option<PathBuf>,
    },

    /// Probe host CPU, RAM, GPU/XPU/CUDA, Storage, and Python ML / AirLLM backends.
    Doctor,

    /// Serve the AERO HTTP API and React dashboard.
    Serve {
        #[arg(long, default_value_t = 8420)]
        port: u16,
        #[arg(long, default_value = "aero_reports/report.json")]
        report: PathBuf,
        #[arg(long, default_value = "dashboard/dist")]
        dashboard: PathBuf,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Run {
            model,
            workload,
            policy,
            backend,
            p95_ms,
            p99_ms,
            ttft_ms,
            json,
        } => {
            let hw = HardwareProfiler::probe(true);
            let model_desc = load_model_descriptor(&model)?;
            let trace = load_workload_trace(&workload, None)?;
            let sla = SlaTargets {
                max_p95_latency_ms: p95_ms,
                max_p99_latency_ms: p99_ms,
                max_ttft_ms: ttft_ms,
                ..SlaTargets::default()
            };
            let exec_policy = resolve_policy(&policy, hw.gpu.available);
            let mut airllm_cfg = AirLlmConfig::default();
            let backend_mode: BackendMode = backend.into();
            if backend_mode == BackendMode::AirLlm {
                airllm_cfg.enabled = true;
            }
            let backend_impl = make_backend_with_config(backend_mode, Some(airllm_cfg));

            // Also run baseline FIFO for direct comparison when running adaptive
            let outcome = run_workload(
                &trace,
                &exec_policy,
                &model_desc,
                &hw,
                &sla,
                backend_impl.as_ref(),
            )?;

            if json {
                let out = serde_json::json!({
                    "hardware": hw,
                    "model": model_desc,
                    "policy": outcome.policy,
                    "backend": outcome.backend_mode,
                    "metrics": outcome.metrics,
                    "diagnosis": outcome.diagnosis,
                    "decisions": outcome.decisions,
                });
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!("=== AERO Runtime Execution ===");
                println!(
                    "Host: {} ({} cores) | GPU: {} (avail={})",
                    hw.cpu.brand, hw.cpu.physical_cores, hw.gpu.name, hw.gpu.available
                );
                println!(
                    "Model: {} ({:?}, {}, {:.1}M params, {:.1} MB)",
                    model_desc.name,
                    model_desc.format,
                    model_desc.quantization,
                    model_desc.parameter_count_millions,
                    model_desc.weight_size_mb
                );
                println!(
                    "Policy: {} | Backend: {} | Requests: {}",
                    outcome.policy.name, outcome.backend_mode, outcome.records.len()
                );
                println!("\n--- Performance Metrics ---");
                println!(
                    "Throughput:   {:.1} tok/s ({:.2} req/s)",
                    outcome.metrics.throughput_tokens_per_sec, outcome.metrics.requests_per_sec
                );
                println!(
                    "E2E Latency:  p50={:.1}ms | p95={:.1}ms | p99={:.1}ms (SLA p95={}, p99={})",
                    outcome.metrics.e2e_latency.p50_ms,
                    outcome.metrics.e2e_latency.p95_ms,
                    outcome.metrics.e2e_latency.p99_ms,
                    if outcome.metrics.sla_p95_compliant { "PASS" } else { "FAIL" },
                    if outcome.metrics.sla_p99_compliant { "PASS" } else { "FAIL" },
                );
                println!(
                    "TTFT / ITL:   TTFT p95={:.1}ms | Mean ITL={:.2}ms",
                    outcome.metrics.ttft.p95_ms, outcome.metrics.inter_token_latency.mean_ms
                );
                println!(
                    "Memory/Util:  Peak RAM={:.1}MB | Peak VRAM={:.1}MB | CPU={:.1}% | GPU={:.1}%",
                    outcome.metrics.peak_ram_mb,
                    outcome.metrics.peak_vram_mb,
                    outcome.metrics.mean_cpu_utilization_pct,
                    outcome.metrics.mean_gpu_utilization_pct
                );
                println!(
                    "KV Cache/E:   Hit Rate={:.1}% | Energy={:.2}J ({:.1} tok/J)",
                    outcome.metrics.kv_cache_hit_rate_pct,
                    outcome.metrics.total_energy_joules,
                    outcome.metrics.tokens_per_joule
                );
                println!("\n--- Bottleneck Diagnosis ---");
                println!(
                    "Primary: {:?} ({:.0}% confidence)",
                    outcome.diagnosis.primary_bottleneck,
                    outcome.diagnosis.confidence * 100.0
                );
                println!("Why:     {}", outcome.diagnosis.summary);
                println!(
                    "Stages:  queue={:.1}% | h2d={:.1}% | prefill={:.1}% | decode={:.1}% | d2h={:.1}% | sync={:.1}%",
                    outcome.diagnosis.stage_shares_pct.queue_wait,
                    outcome.diagnosis.stage_shares_pct.h2d_transfer,
                    outcome.diagnosis.stage_shares_pct.prefill_compute,
                    outcome.diagnosis.stage_shares_pct.decode_compute,
                    outcome.diagnosis.stage_shares_pct.d2h_transfer,
                    outcome.diagnosis.stage_shares_pct.sync_overhead,
                );
                if !outcome.decisions.is_empty() {
                    println!("\n--- Adaptive Scheduler Decisions ---");
                    for d in &outcome.decisions {
                        println!(
                            "  [epoch {}] {:?} -> batch={}, wait={:.1}ms, place={}, mem={} | {}",
                            d.epoch,
                            d.observed_bottleneck,
                            d.batch_size,
                            d.batch_wait_ms,
                            d.placement,
                            d.memory_policy,
                            d.reason
                        );
                    }
                }
            }
        }

        Commands::Profile { config, out_dir } => {
            let mut exp_cfg = load_experiment_config(&config)?;
            if let Some(dir) = out_dir {
                exp_cfg.output_dir = dir.display().to_string();
            }
            let base_dir = config.parent();
            let report = run_experiment(&exp_cfg, base_dir)?;
            let out_path = PathBuf::from(&exp_cfg.output_dir);
            write_report_artifacts(&report, &out_path)?;

            println!("{}", render_markdown_report(&report));
            println!(
                "\nArtifacts written to: {}/ (report.json, report.md, proposals.json, summary.csv)",
                out_path.display()
            );
        }

        Commands::Apply {
            proposals,
            proposal,
            reject,
        } => {
            let raw = std::fs::read_to_string(&proposals)
                .with_context(|| format!("Failed to read {}", proposals.display()))?;
            let mut items: Vec<OptimizationProposal> = serde_json::from_str(&raw)?;
            let mut found = None;
            for item in &mut items {
                if item.id == proposal {
                    item.status = if reject {
                        ProposalStatus::Rejected
                    } else {
                        ProposalStatus::Accepted
                    };
                    found = Some(item.clone());
                }
            }
            let Some(chosen) = found else {
                anyhow::bail!("Proposal `{proposal}` not found in {}", proposals.display());
            };
            std::fs::write(&proposals, serde_json::to_string_pretty(&items)?)?;

            if !reject {
                let aero_dir = PathBuf::from(".aero");
                std::fs::create_dir_all(&aero_dir)?;
                let active_path = aero_dir.join("active_policy.json");
                std::fs::write(
                    &active_path,
                    serde_json::to_string_pretty(&chosen.recommended_policy)?,
                )?;
                println!(
                    "Accepted `{}` -> wrote active policy to {}",
                    chosen.id,
                    active_path.display()
                );
            } else {
                println!("Rejected `{}` (application configuration unchanged).", chosen.id);
            }
        }

        Commands::Inspect { model } => {
            let desc = load_model_descriptor(&model)?;
            println!("{}", serde_json::to_string_pretty(&desc)?);
        }

        Commands::Plan {
            model,
            workload,
            airllm,
            execution_mode,
            cache_dir,
        } => {
            let hw = HardwareProfiler::probe(true);
            let model_desc = load_model_descriptor(&model)?;
            let trace = load_workload_trace(&workload, None)?;
            let plan_req = serde_json::json!({
                "command": "plan",
                "model_spec": model,
                "model": model_desc,
                "workload": trace.summarize(),
                "hardware": hw,
                "airllm": {
                    "enabled": airllm || execution_mode == "force_airllm",
                    "execution_mode": execution_mode,
                    "storage_cache_directory": cache_dir.map(|p| p.display().to_string()),
                }
            });
            let out = run_aaie_python_command(&plan_req)?;
            println!("{out}");
        }

        Commands::Doctor => {
            let hw = HardwareProfiler::probe(true);
            println!("=== AERO Hardware & Backend Doctor ===");
            println!(
                "OS/Arch:    {} / {}",
                hw.host_os, hw.arch
            );
            println!(
                "CPU:        {} ({}C / {}T @ {} MHz)",
                hw.cpu.brand, hw.cpu.physical_cores, hw.cpu.logical_threads, hw.cpu.base_freq_mhz
            );
            println!(
                "CPU Perf:   ~{:.1} GFLOP/s | ~{:.1} GB/s DRAM BW | Ridge={:.2} FLOP/B",
                hw.cpu.estimated_gflops,
                hw.cpu.estimated_mem_bw_gbps,
                hw.cpu_ridge_point()
            );
            println!(
                "RAM:        {:.0} MB total / {:.0} MB available",
                hw.memory.total_ram_mb, hw.memory.available_ram_mb
            );
            println!(
                "GPU/Accel:  {} (vendor={:?}, avail={}, VRAM={:.0}MB, unified={})",
                hw.gpu.name,
                hw.gpu.vendor,
                hw.gpu.available,
                hw.gpu.total_vram_mb,
                hw.gpu.unified_memory
            );
            println!(
                "Storage:    {:.0} MB total / {:.0} MB free | R={:.1} MB/s | W={:.1} MB/s (measured={})",
                hw.storage.total_disk_mb,
                hw.storage.available_disk_mb,
                hw.storage.read_throughput_mbps,
                hw.storage.write_throughput_mbps,
                hw.storage.measured
            );

            // Check Python ML & AAIE (AirLLM) backends
            if let Ok(text) = run_aaie_python_command(&serde_json::json!({"command": "doctor", "hardware": hw})) {
                println!("AAIE/ML:    {}", text);
            } else {
                println!("Python ML:  Not fully configured");
            }
        }

        Commands::Serve {
            port,
            report,
            dashboard,
        } => {
            serve_dashboard(port, &report, &dashboard)?;
        }
    }

    Ok(())
}

fn run_aaie_python_command(payload: &serde_json::Value) -> Result<String> {
    let encoded = payload.to_string();
    let mut last_err = None;
    let candidates: Vec<String> = std::env::var("AERO_PYTHON")
        .or_else(|_| std::env::var("PYTHON"))
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .into_iter()
        .chain(if cfg!(windows) {
            ["python".to_string(), "python3".to_string()]
        } else {
            ["python3".to_string(), "python".to_string()]
        })
        .collect();
    for py in candidates {
        let mut cmd = Command::new(&py);
        cmd.args(["-m", "aero_bench.aaie", "--stdin"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if let Ok(cwd) = std::env::current_dir() {
            let py_dir = cwd.join("python");
            if py_dir.exists() {
                let existing = std::env::var("PYTHONPATH").unwrap_or_default();
                let sep = if cfg!(windows) { ";" } else { ":" };
                let new_pp = if existing.is_empty() {
                    py_dir.display().to_string()
                } else {
                    format!("{}{}{}", py_dir.display(), sep, existing)
                };
                cmd.env("PYTHONPATH", new_pp);
            }
        }
        match cmd.spawn() {
            Ok(mut child) => {
                if let Some(mut stdin) = child.stdin.take() {
                    use std::io::Write;
                    let _ = stdin.write_all(encoded.as_bytes());
                }
                let out = child.wait_with_output()?;
                if out.status.success() {
                    return Ok(String::from_utf8_lossy(&out.stdout).trim().to_string());
                }
                last_err = Some(anyhow::anyhow!(
                    "AAIE helper failed ({}): {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            Err(e) => last_err = Some(e.into()),
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("Python runtime not found")))
}

fn content_type_for(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        _ => "application/octet-stream",
    }
}

fn json_response(status: u16, body: String) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_string(body)
        .with_status_code(status)
        .with_header(Header::from_bytes("Content-Type", "application/json").unwrap())
        .with_header(Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap())
}

fn serve_dashboard(port: u16, report_path: &Path, dashboard_dir: &Path) -> Result<()> {
    let addr = format!("127.0.0.1:{port}");
    let server = Server::http(&addr).map_err(|e| anyhow::anyhow!("Bind failed: {e}"))?;
    println!("AERO Dashboard & API listening on http://{addr}");
    println!("Serving report: {}", report_path.display());

    for mut req in server.incoming_requests() {
        let url_path = req.url().split('?').next().unwrap_or("/");
        let method = req.method().clone();

        if method == Method::Options {
            let resp = Response::empty(204)
                .with_header(Header::from_bytes("Access-Control-Allow-Origin", "*").unwrap())
                .with_header(
                    Header::from_bytes("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                        .unwrap(),
                )
                .with_header(
                    Header::from_bytes("Access-Control-Allow-Headers", "Content-Type").unwrap(),
                );
            let _ = req.respond(resp);
            continue;
        }

        match (method, url_path) {
            (Method::Get, "/api/health") => {
                let _ = req.respond(json_response(200, r#"{"status":"ok"}"#.to_string()));
            }
            (Method::Get, "/api/hardware") => {
                let hw = HardwareProfiler::probe(false);
                let _ = req.respond(json_response(200, serde_json::to_string(&hw)?));
            }
            (Method::Get, "/api/report") => {
                if report_path.exists() {
                    let body = std::fs::read_to_string(report_path)?;
                    let _ = req.respond(json_response(200, body));
                } else {
                    let _ = req.respond(json_response(
                        404,
                        r#"{"error":"Report not found. Run `aero profile --config configs/experiment.yaml` first."}"#.to_string(),
                    ));
                }
            }
            (Method::Post, "/api/proposals/review") => {
                let mut body = String::new();
                let _ = req.as_reader().read_to_string(&mut body);
                #[derive(serde::Deserialize)]
                struct ReviewReq {
                    id: String,
                    action: String,
                }
                if let Ok(parsed) = serde_json::from_str::<ReviewReq>(&body) {
                    if report_path.exists() {
                        if let Ok(raw) = std::fs::read_to_string(report_path) {
                            if let Ok(mut rep) = serde_json::from_str::<ExperimentReport>(&raw) {
                                for p in &mut rep.proposals {
                                    if p.id == parsed.id {
                                        p.status = if parsed.action == "accept" {
                                            ProposalStatus::Accepted
                                        } else {
                                            ProposalStatus::Rejected
                                        };
                                    }
                                }
                                let _ = std::fs::write(
                                    report_path,
                                    serde_json::to_string_pretty(&rep)?,
                                );
                                let _ = req.respond(json_response(
                                    200,
                                    serde_json::to_string(&rep.proposals)?,
                                ));
                                continue;
                            }
                        }
                    }
                }
                let _ = req.respond(json_response(400, r#"{"error":"Invalid review payload"}"#.to_string()));
            }
            (Method::Get, path_str) => {
                let rel = path_str.trim_start_matches('/');
                let candidate = if rel.is_empty() {
                    dashboard_dir.join("index.html")
                } else {
                    dashboard_dir.join(rel)
                };
                let target = if candidate.exists() && candidate.is_file() {
                    candidate
                } else {
                    dashboard_dir.join("index.html")
                };
                if target.exists() && target.is_file() {
                    let bytes = std::fs::read(&target)?;
                    let ct = content_type_for(&target);
                    let resp = Response::from_data(bytes)
                        .with_header(Header::from_bytes("Content-Type", ct).unwrap());
                    let _ = req.respond(resp);
                } else {
                    let _ = req.respond(
                        Response::from_string("AERO API Server running. Build dashboard with `npm run build` in dashboard/.")
                            .with_status_code(200),
                    );
                }
            }
            _ => {
                let _ = req.respond(json_response(404, r#"{"error":"Not found"}"#.to_string()));
            }
        }
    }
    Ok(())
}
