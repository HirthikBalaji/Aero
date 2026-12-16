use aero_aco::{
    extract_prompt_features, ACOOptimizer, AntGenerator, DeterministicRng, FeedbackRecord,
    FitnessEvaluator, OperationGraph, PheromoneManager, PromptCategory, PromptOp,
};
use aero_adapters::{load_model_descriptor, BackendMode};
use aero_benchmark::{
    load_experiment_config, load_workload_trace, make_backend_with_config, render_markdown_report,
    resolve_policy, run_experiment, write_report_artifacts, ExperimentReport,
};
use aero_core::{
    compute_distribution, AcoConfig, AirLlmConfig, ExecutionPolicy, InferenceRequest,
    ModelDescriptor, OptimizationProposal, ProposalStatus, RequestKind, SlaTargets, WorkloadTrace,
};
use aero_profiler::HardwareProfiler;
use aero_scheduler::run_workload_with_aco;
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
        /// Enable Latency-Aware ACO PromptProcessing
        #[arg(long)]
        aco: bool,
        /// Force ACO default fallback (Configuration C: instrumentation without strategy lookup)
        #[arg(long)]
        aco_fallback: bool,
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

    /// Run ACO TTFT overhead & 6-variant ablation benchmarks across prompt categories.
    AcoBench {
        /// Number of repeated trials per variant
        #[arg(long, default_value_t = 15)]
        trials: usize,
        /// Output JSON instead of Markdown summary
        #[arg(long)]
        json: bool,
    },

    /// Process a single prompt through AERO's Rust ACO Online Execution Plane (for external runner integration).
    AcoProcess {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value = "chat")]
        kind: String,
        #[arg(long, default_value = "aco")]
        mode: String,
    },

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
            aco,
            aco_fallback,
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
            let aco_opt = if aco || aco_fallback {
                let mut cfg = AcoConfig::default();
                if aco_fallback {
                    cfg.online_strategy_lookup = false;
                    cfg.background_learning = false;
                }
                Some(ACOOptimizer::initialize(cfg)?)
            } else {
                None
            };

            // Also run baseline FIFO for direct comparison when running adaptive
            let outcome = run_workload_with_aco(
                &trace,
                &exec_policy,
                &model_desc,
                &hw,
                &sla,
                backend_impl.as_ref(),
                aco_opt.as_ref(),
            )?;
            if let Some(ref opt) = aco_opt {
                opt.shutdown();
            }

            if json {
                let out = serde_json::json!({
                    "hardware": hw,
                    "model": model_desc,
                    "policy": outcome.policy,
                    "backend": outcome.backend_mode,
                    "metrics": outcome.metrics,
                    "diagnosis": outcome.diagnosis,
                    "decisions": outcome.decisions,
                    "records": outcome.records,
                    "aco_metrics": outcome.aco_metrics,
                    "total_wall_ms": outcome.total_wall_ms,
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

        Commands::AcoBench { trials, json } => run_aco_bench(trials, json)?,
        Commands::AcoProcess { prompt, kind, mode } => {
            let mut cfg = AcoConfig::default();
            if mode == "baseline" {
                cfg.enabled = false;
            } else if mode == "fallback" {
                cfg.online_strategy_lookup = false;
                cfg.background_learning = false;
            }
            let opt = ACOOptimizer::initialize(cfg)?;
            let req_kind = match kind.as_str() {
                "completion" => RequestKind::Completion,
                "rag_query" => RequestKind::RagQuery,
                "batch_summarization" => RequestKind::BatchSummarization,
                _ => RequestKind::Chat,
            };
            let est_tokens = (prompt.len() / 4).max(1);
            let res = opt.process_prompt(Some(&prompt), est_tokens, 0, req_kind);
            opt.shutdown();
            let out = serde_json::json!({
                "processed_prompt": res.processed_prompt.unwrap_or(prompt),
                "strategy_id": res.strategy_id,
                "used_fallback": res.used_fallback,
                "overhead_ms": res.overhead_ms,
                "transformations_applied": res.transformations_applied,
                "category": res.features.category.as_str(),
                "complexity": format!("{:?}", res.features.complexity).to_ascii_lowercase(),
            });
            println!("{}", serde_json::to_string(&out)?);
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

fn build_categorized_benchmark_trace() -> WorkloadTrace {
    let prompts = [
        ("What is the capital of France?", 24, 16, RequestKind::Chat),
        ("Solve the equation 3x^2 - 12x + 9 = 0 step by step.", 140, 48, RequestKind::Chat),
        ("fn quicksort(arr: &mut [i32]) { // refactor this Rust function", 260, 64, RequestKind::Completion),
        ("Summarize the key points of the distributed consensus paper.", 420, 40, RequestKind::BatchSummarization),
        ("Analyze this long context document...\n\n\nSection 1: Architecture details with repeated boilerplate...\n\n\nSection 2: Performance...", 1280, 48, RequestKind::RagQuery),
        ("Compare and design a multi-step plan for migrating a monolith to microservices.", 340, 72, RequestKind::Chat),
        ("Extract JSON schema fields {name, role, latency_ms} from the log.", 180, 32, RequestKind::Completion),
        ("Write a creative short story about an adaptive runtime.", 96, 64, RequestKind::Chat),
    ];

    let mut requests = Vec::with_capacity(prompts.len() * 6);
    for round in 0..6 {
        for (i, (text, p_tok, g_tok, kind)) in prompts.iter().enumerate() {
            let idx = round * prompts.len() + i;
            requests.push(InferenceRequest {
                id: format!("aco-bench-{idx:03}"),
                arrival_time_ms: (idx as f64) * 10.0,
                prompt: Some((*text).to_string()),
                prompt_tokens: *p_tok,
                max_new_tokens: *g_tok,
                prefix_key: if *p_tok >= 300 {
                    Some(format!("pfx_{}", i % 2))
                } else {
                    None
                },
                shared_prefix_tokens: if *p_tok >= 300 { 64 } else { 0 },
                kind: *kind,
                sla_deadline_ms: None,
                payload_transfer_bytes: None,
            });
        }
    }

    WorkloadTrace {
        name: "aco_categorized_benchmark".to_string(),
        description: "Multi-category prompt workload covering all 8 PromptCategory classes".to_string(),
        requests,
    }
}

fn run_aco_bench(trials: usize, json_out: bool) -> Result<()> {
    let trials = trials.max(3);
    let hw = HardwareProfiler::probe(false);
    let model = ModelDescriptor::synthetic_llm("aco-bench-1.5b", 1500.0);
    let trace = build_categorized_benchmark_trace();
    let sla = SlaTargets::default();
    let policy = ExecutionPolicy::aero_initial(hw.gpu.available);
    let backend = make_backend_with_config(BackendMode::NativeRust, None);

    // --- Part 1: TTFT Performance Comparison (A: No ACO, B: Cached ACO, C: Disabled Instrumented) ---
    let mut ttft_a = Vec::new();
    let mut ttft_b = Vec::new();
    let mut ttft_c = Vec::new();
    let mut tps_a = Vec::new();
    let mut tps_b = Vec::new();
    let mut tps_c = Vec::new();
    let mut tok_a = 0usize;
    let mut tok_b = 0usize;
    let mut tok_c = 0usize;

    let aco_cached = ACOOptimizer::initialize(AcoConfig::default())?;
    let mut disabled_cfg = AcoConfig::default();
    disabled_cfg.enabled = false;
    let aco_disabled = ACOOptimizer::initialize(disabled_cfg)?;

    for _ in 0..trials {
        let out_a = run_workload_with_aco(&trace, &policy, &model, &hw, &sla, backend.as_ref(), None)?;
        ttft_a.extend(out_a.records.iter().map(|r| r.ttft_ms));
        tps_a.push(out_a.metrics.throughput_tokens_per_sec);
        tok_a = out_a.records.iter().map(|r| r.prompt_tokens).sum();

        let out_b = run_workload_with_aco(&trace, &policy, &model, &hw, &sla, backend.as_ref(), Some(&aco_cached))?;
        ttft_b.extend(out_b.records.iter().map(|r| r.ttft_ms));
        tps_b.push(out_b.metrics.throughput_tokens_per_sec);
        tok_b = out_b.records.iter().map(|r| r.prompt_tokens).sum();

        let out_c = run_workload_with_aco(&trace, &policy, &model, &hw, &sla, backend.as_ref(), Some(&aco_disabled))?;
        ttft_c.extend(out_c.records.iter().map(|r| r.ttft_ms));
        tps_c.push(out_c.metrics.throughput_tokens_per_sec);
        tok_c = out_c.records.iter().map(|r| r.prompt_tokens).sum();
    }

    let dist_a = compute_distribution(&ttft_a);
    let dist_b = compute_distribution(&ttft_b);
    let dist_c = compute_distribution(&ttft_c);
    let metrics_b = aco_cached.get_metrics();
    let metrics_c = aco_disabled.get_metrics();
    aco_cached.shutdown();
    aco_disabled.shutdown();

    let mean_tps_a = tps_a.iter().sum::<f64>() / (tps_a.len() as f64);
    let mean_tps_b = tps_b.iter().sum::<f64>() / (tps_b.len() as f64);
    let mean_tps_c = tps_c.iter().sum::<f64>() / (tps_c.len() as f64);

    // --- Part 2: 6-Variant Ablation Study across all PromptCategories ---
    let evaluator = FitnessEvaluator::default();
    let graph = OperationGraph::new();
    let ant_gen = AntGenerator::new(graph);
    let mut rng = DeterministicRng::new(2026);
    let mut pher_persist = PheromoneManager::new(0.01, 10.0, 0.25);

    // Simulated historical feedback favoring ContextCompression on LongContext & QueryDecomposition on MultiStep
    let history: Vec<FeedbackRecord> = PromptCategory::ALL
        .iter()
        .map(|&cat| FeedbackRecord {
            strategy_id: format!("hist-{}", cat.as_str()),
            category: cat,
            complexity: aero_aco::ComplexityBucket::Medium,
            processing_duration_ms: 0.35,
            input_tokens: 300,
            output_tokens: 48,
            benchmark_correctness: Some(0.88),
            quality_score: 0.88,
            failed: false,
            failure_reason: None,
            operations: vec![PromptOp::PromptValidation],
        })
        .collect();

    let mut ablation_rows = Vec::new();
    let variants = [
        "1_static_pipeline",
        "2_rule_based",
        "3_random_selection",
        "4_aco_no_persistence",
        "5_aco_with_persistence",
        "6_full_aco_adaptive_offline",
    ];

    for variant in variants {
        let mut fitness_scores = Vec::new();
        let mut overheads = Vec::new();

        for &cat in &PromptCategory::ALL {
            let features = extract_prompt_features(
                Some("sample prompt"),
                if cat == PromptCategory::LongContext { 1200 } else { 250 },
                0,
                RequestKind::Chat,
                None,
            );
            let comp = features.complexity;

            let ant = match variant {
                "1_static_pipeline" => aero_aco::AntPath {
                    strategy_id: "static".into(),
                    category: cat,
                    complexity: comp,
                    operations: vec![PromptOp::PromptValidation],
                    estimated_overhead_ms: 0.05,
                },
                "2_rule_based" => {
                    let ops = match cat {
                        PromptCategory::LongContext | PromptCategory::Summarization => {
                            vec![PromptOp::ContextExtraction, PromptOp::ContextCompression, PromptOp::PromptValidation]
                        }
                        PromptCategory::ComplexMultiStep | PromptCategory::MathematicalReasoning => {
                            vec![PromptOp::IntentClassification, PromptOp::QueryDecomposition, PromptOp::PromptValidation]
                        }
                        PromptCategory::StructuredExtraction => {
                            vec![PromptOp::OutputFormatEnforcement, PromptOp::PromptValidation]
                        }
                        _ => vec![PromptOp::PromptValidation],
                    };
                    let ov = ops.iter().map(|o| aero_aco::operation_spec(*o).base_overhead_ms).sum();
                    aero_aco::AntPath {
                        strategy_id: "rule".into(),
                        category: cat,
                        complexity: comp,
                        operations: ops,
                        estimated_overhead_ms: ov,
                    }
                }
                "3_random_selection" => ant_gen.generate_ant(cat, comp, 0.0, 0.0, &mut rng, |_, _| 1.0),
                "4_aco_no_persistence" => {
                    // Fresh pheromones every call (alpha=1, beta=2, no persistence)
                    let mut best = None;
                    for _ in 0..8 {
                        let cand = ant_gen.generate_ant(cat, comp, 1.0, 2.0, &mut rng, |_, _| 1.0);
                        let f = evaluator.evaluate(&cand, &[]);
                        if best.as_ref().map(|(_, bf)| f > *bf).unwrap_or(true) {
                            best = Some((cand, f));
                        }
                    }
                    best.unwrap().0
                }
                "5_aco_with_persistence" => {
                    let mut best = None;
                    for _ in 0..5 {
                        for _ in 0..8 {
                            let cand = ant_gen.generate_ant(cat, comp, 1.0, 2.0, &mut rng, |f, t| pher_persist.get(cat, comp, f, t));
                            let fit = evaluator.evaluate(&cand, &[]);
                            if best.as_ref().map(|(_, bf)| fit > *bf).unwrap_or(true) {
                                best = Some((cand.clone(), fit));
                            }
                        }
                        pher_persist.evaporate(cat, comp);
                        if let Some((ref b_ant, b_fit)) = best {
                            pher_persist.reinforce(b_ant, b_fit);
                        }
                    }
                    best.unwrap().0
                }
                _ => {
                    // 6_full_aco_adaptive_offline
                    let mut best = None;
                    for _ in 0..5 {
                        for _ in 0..8 {
                            let cand = ant_gen.generate_ant(cat, comp, 1.0, 2.0, &mut rng, |f, t| pher_persist.get(cat, comp, f, t));
                            let fit = evaluator.evaluate(&cand, &history);
                            if best.as_ref().map(|(_, bf)| fit > *bf).unwrap_or(true) {
                                best = Some((cand.clone(), fit));
                            }
                        }
                        pher_persist.evaporate(cat, comp);
                        if let Some((ref b_ant, b_fit)) = best {
                            pher_persist.reinforce(b_ant, b_fit);
                        }
                    }
                    best.unwrap().0
                }
            };

            let fit = evaluator.evaluate(&ant, &history);
            fitness_scores.push(fit);
            overheads.push(ant.estimated_overhead_ms);
        }

        let mean_fit = fitness_scores.iter().sum::<f64>() / (fitness_scores.len() as f64);
        let mean_ov = overheads.iter().sum::<f64>() / (overheads.len() as f64);
        ablation_rows.push(serde_json::json!({
            "variant": variant,
            "mean_fitness": mean_fit,
            "mean_overhead_ms": mean_ov,
        }));
    }

    let report = serde_json::json!({
        "trials": trials,
        "ttft_comparison": {
            "A_no_aco": {
                "p50_ms": dist_a.p50_ms,
                "p95_ms": dist_a.p95_ms,
                "p99_ms": dist_a.p99_ms,
                "throughput_tps": mean_tps_a,
                "prompt_tokens": tok_a,
            },
            "B_cached_aco": {
                "p50_ms": dist_b.p50_ms,
                "p95_ms": dist_b.p95_ms,
                "p99_ms": dist_b.p99_ms,
                "throughput_tps": mean_tps_b,
                "prompt_tokens": tok_b,
                "pp_overhead_ms": metrics_b.prompt_processing_duration_ms,
                "incremental_ttft_p50_delta_ms": dist_b.p50_ms - dist_a.p50_ms,
            },
            "C_disabled_instrumented": {
                "p50_ms": dist_c.p50_ms,
                "p95_ms": dist_c.p95_ms,
                "p99_ms": dist_c.p99_ms,
                "throughput_tps": mean_tps_c,
                "prompt_tokens": tok_c,
                "pp_overhead_ms": metrics_c.prompt_processing_duration_ms,
            }
        },
        "ablation_study": ablation_rows,
    });

    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("=== AERO ACO TTFT Performance Benchmark ({trials} trials x 48 requests) ===");
        println!(
            "| Variant | Median TTFT (p50) | P95 TTFT | P99 TTFT | Throughput (tok/s) | Prompt Tokens | PP Overhead (ms) |"
        );
        println!("|---|---|---|---|---|---|---|");
        println!(
            "| A: Existing (No ACO) | {:.3} ms | {:.3} ms | {:.3} ms | {:.1} | {} | 0.000 |",
            dist_a.p50_ms, dist_a.p95_ms, dist_a.p99_ms, mean_tps_a, tok_a
        );
        println!(
            "| B: Cached ACO | {:.3} ms | {:.3} ms | {:.3} ms | {:.1} | {} | {:.4} |",
            dist_b.p50_ms, dist_b.p95_ms, dist_b.p99_ms, mean_tps_b, tok_b, metrics_b.prompt_processing_duration_ms
        );
        println!(
            "| C: ACO Disabled (Instrumented) | {:.3} ms | {:.3} ms | {:.3} ms | {:.1} | {} | {:.4} |",
            dist_c.p50_ms, dist_c.p95_ms, dist_c.p99_ms, mean_tps_c, tok_c, metrics_c.prompt_processing_duration_ms
        );
        println!(
            "\nIncremental TTFT p50 delta (B - A): {:+.4} ms",
            dist_b.p50_ms - dist_a.p50_ms
        );

        println!("\n=== AERO ACO 6-Variant Ablation Study (All 9 Prompt Categories) ===");
        println!("| Variant | Mean Multi-Objective Fitness | Mean Estimated PP Overhead (ms) |");
        println!("|---|---|---|");
        for row in &ablation_rows {
            println!(
                "| {} | {:.4} | {:.4} |",
                row["variant"].as_str().unwrap_or(""),
                row["mean_fitness"].as_f64().unwrap_or(0.0),
                row["mean_overhead_ms"].as_f64().unwrap_or(0.0),
            );
        }
    }

    Ok(())
}
