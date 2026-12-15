use aero_adapters::{load_model_descriptor, BackendMode};
use aero_analyzer::BottleneckAnalyzer;
use aero_benchmark::{make_backend, resolve_policy};
use aero_core::{InferenceRequest, RequestKind, RequestTelemetry, SlaTargets, WorkloadTrace};
use aero_profiler::HardwareProfiler;
use aero_scheduler::{run_workload, AeroAdaptiveController};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

#[pyfunction]
#[pyo3(signature = (run_microbench = false))]
fn probe_hardware(run_microbench: bool) -> PyResult<String> {
    let hw = HardwareProfiler::probe(run_microbench);
    serde_json::to_string(&hw).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn inspect_model(path_or_spec: &str) -> PyResult<String> {
    let desc = load_model_descriptor(path_or_spec)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    serde_json::to_string(&desc).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (telemetry_json, total_wall_ms, sla_json = None))]
fn diagnose_bottleneck(
    telemetry_json: &str,
    total_wall_ms: f64,
    sla_json: Option<&str>,
) -> PyResult<String> {
    let records: Vec<RequestTelemetry> = serde_json::from_str(telemetry_json)
        .map_err(|e| PyRuntimeError::new_err(format!("Invalid telemetry JSON: {e}")))?;
    let sla: SlaTargets = match sla_json {
        Some(s) => serde_json::from_str(s)
            .map_err(|e| PyRuntimeError::new_err(format!("Invalid SLA JSON: {e}")))?,
        None => SlaTargets::default(),
    };
    let hw = HardwareProfiler::probe(false);
    let diag = BottleneckAnalyzer::diagnose(&records, total_wall_ms, &hw, None, &sla);
    serde_json::to_string(&diag).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (model_spec, trace_json, policy_name = "aero_adaptive", backend = "calibrated", sla_json = None))]
fn run_schedule(
    model_spec: &str,
    trace_json: &str,
    policy_name: &str,
    backend: &str,
    sla_json: Option<&str>,
) -> PyResult<String> {
    let hw = HardwareProfiler::probe(false);
    let model = load_model_descriptor(model_spec)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let trace: WorkloadTrace = serde_json::from_str(trace_json)
        .map_err(|e| PyRuntimeError::new_err(format!("Invalid trace JSON: {e}")))?;
    let sla: SlaTargets = match sla_json {
        Some(s) => serde_json::from_str(s)
            .map_err(|e| PyRuntimeError::new_err(format!("Invalid SLA JSON: {e}")))?,
        None => SlaTargets::default(),
    };

    let backend_mode = match backend {
        "native_rust" => BackendMode::NativeRust,
        "pytorch_xpu" => BackendMode::PyTorchXpu,
        "pytorch_cuda" => BackendMode::PyTorchCuda,
        "pytorch_cpu" => BackendMode::PyTorchCpu,
        "onnxruntime" => BackendMode::OnnxRuntime,
        "ollama" => BackendMode::Ollama,
        "airllm" => BackendMode::AirLlm,
        "auto" => BackendMode::Auto,
        _ => BackendMode::Calibrated,
    };

    let policy = resolve_policy(policy_name, hw.gpu.available);
    let backend_impl = make_backend(backend_mode);
    let outcome = run_workload(&trace, &policy, &model, &hw, &sla, backend_impl.as_ref())
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;

    let result = serde_json::json!({
        "policy": outcome.policy,
        "backend": outcome.backend_mode,
        "metrics": outcome.metrics,
        "diagnosis": outcome.diagnosis,
        "decisions": outcome.decisions,
    });
    serde_json::to_string(&result).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
fn recommend_policy(
    prompt_tokens: Vec<usize>,
    gen_tokens: Vec<usize>,
    shared_prefix_count: usize,
    p99_target_ms: f64,
) -> PyResult<String> {
    let hw = HardwareProfiler::probe(false);
    let sla = SlaTargets {
        max_p99_latency_ms: p99_target_ms,
        ..SlaTargets::default()
    };
    let reqs: Vec<InferenceRequest> = prompt_tokens
        .iter()
        .zip(gen_tokens.iter())
        .enumerate()
        .map(|(i, (&pt, &gt))| InferenceRequest {
            id: format!("py-{i}"),
            arrival_time_ms: (i as f64) * 10.0,
            prompt: None,
            prompt_tokens: pt,
            max_new_tokens: gt,
            prefix_key: if i < shared_prefix_count {
                Some("shared".to_string())
            } else {
                None
            },
            shared_prefix_tokens: if i < shared_prefix_count { pt / 2 } else { 0 },
            kind: RequestKind::Chat,
            sla_deadline_ms: None,
            payload_transfer_bytes: None,
        })
        .collect();
    let mut ctrl = AeroAdaptiveController::new();
    let (policy, decisions) = ctrl.seed_policy(&reqs, &hw, &sla);
    serde_json::to_string(&serde_json::json!({
        "policy": policy,
        "decisions": decisions,
        "hardware": hw,
    }))
    .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pymodule]
fn aero_runtime(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(probe_hardware, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_model, m)?)?;
    m.add_function(wrap_pyfunction!(diagnose_bottleneck, m)?)?;
    m.add_function(wrap_pyfunction!(run_schedule, m)?)?;
    m.add_function(wrap_pyfunction!(recommend_policy, m)?)?;
    Ok(())
}
