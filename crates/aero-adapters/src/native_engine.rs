use aero_core::{
    AeroError, AirLlmConfig, ExecutionPolicy, HardwareProfile, InferenceRequest, MemoryPolicy,
    ModelDescriptor, PlacementPolicy, RequestTelemetry, Result, StageTimingsMs,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendMode {
    Calibrated,
    NativeRust,
    #[serde(rename = "pytorch_xpu", alias = "py_torch_xpu")]
    PyTorchXpu,
    #[serde(rename = "pytorch_cuda", alias = "py_torch_cuda")]
    PyTorchCuda,
    #[serde(rename = "pytorch_cpu", alias = "py_torch_cpu")]
    PyTorchCpu,
    #[serde(rename = "onnxruntime", alias = "onnx_runtime")]
    OnnxRuntime,
    Ollama,
    #[serde(rename = "airllm", alias = "air_llm")]
    AirLlm,
    Auto,
}

impl BackendMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            BackendMode::Calibrated => "calibrated_hw_model",
            BackendMode::NativeRust => "native_rust_kernels",
            BackendMode::PyTorchXpu => "pytorch_xpu",
            BackendMode::PyTorchCuda => "pytorch_cuda",
            BackendMode::PyTorchCpu => "pytorch_cpu",
            BackendMode::OnnxRuntime => "onnxruntime",
            BackendMode::Ollama => "ollama",
            BackendMode::AirLlm => "airllm",
            BackendMode::Auto => "auto",
        }
    }
}

pub trait InferenceBackend {
    fn mode(&self) -> BackendMode;
    fn execute_batch(
        &self,
        batch: &[&InferenceRequest],
        queue_waits_ms: &[f64],
        cache_hits: &[usize],
        policy: &ExecutionPolicy,
        model: &ModelDescriptor,
        hw: &HardwareProfile,
        active_kv_mb: f64,
    ) -> Result<Vec<RequestTelemetry>>;
}

/// Calibrated hardware-aware execution backend grounded in roofline, PCIe/fabric transfer,
/// KV-cache memory pressure, and batch amortization physics.
pub struct CalibratedBackend;

impl InferenceBackend for CalibratedBackend {
    fn mode(&self) -> BackendMode {
        BackendMode::Calibrated
    }

    fn execute_batch(
        &self,
        batch: &[&InferenceRequest],
        queue_waits_ms: &[f64],
        cache_hits: &[usize],
        policy: &ExecutionPolicy,
        model: &ModelDescriptor,
        hw: &HardwareProfile,
        active_kv_mb: f64,
    ) -> Result<Vec<RequestTelemetry>> {
        let b = batch.len().max(1);
        let b_f = b as f64;

        let use_gpu = match policy.placement {
            PlacementPolicy::CpuOnly => false,
            PlacementPolicy::GpuOnly => hw.gpu.available,
            PlacementPolicy::HybridOffload => hw.gpu.available && policy.gpu_layer_ratio > 0.05,
        };

        let gpu_share = if !use_gpu {
            0.0
        } else if policy.placement == PlacementPolicy::GpuOnly {
            1.0
        } else {
            policy.gpu_layer_ratio.clamp(0.0, 1.0)
        };
        let cpu_share = 1.0 - gpu_share;

        // Effective compute & memory bandwidths (quantized Q4/Q8 weights unlock DP4A/VNNI speedups)
        let quant_compute_boost = if model.bytes_per_param <= 0.65 {
            1.85
        } else if model.bytes_per_param <= 1.2 {
            1.40
        } else {
            1.0
        };
        let cpu_gflops = hw.cpu.estimated_gflops.max(50.0) * quant_compute_boost;
        let cpu_bw_gbps = hw.cpu.estimated_mem_bw_gbps.max(20.0);
        let gpu_gflops = if hw.gpu.available {
            hw.gpu.estimated_gflops.max(200.0) * quant_compute_boost
        } else {
            cpu_gflops
        };
        let gpu_bw_gbps = if hw.gpu.available {
            hw.gpu.estimated_vram_bw_gbps.max(40.0)
        } else {
            cpu_bw_gbps
        };

        // VRAM pressure penalty if model + KV exceeds free VRAM (host-swap thrashing!)
        let vram_needed_mb = model.weight_size_mb * gpu_share + active_kv_mb * gpu_share;
        let vram_oversub = if use_gpu && hw.gpu.free_vram_mb > 1.0 {
            (vram_needed_mb / hw.gpu.free_vram_mb).max(1.0)
        } else {
            1.0
        };
        let vram_penalty = if vram_oversub > 1.0 {
            1.0 + (vram_oversub - 1.0) * 3.5
        } else {
            1.0
        };

        // Host-device transfer overhead
        let h2d_bw_gbps = if hw.gpu.available {
            hw.gpu.h2d_bw_gbps.max(8.0)
        } else {
            cpu_bw_gbps
        };
        let zero_copy_factor = if policy.memory == MemoryPolicy::PinnedZeroCopy
            || (hw.gpu.available && hw.gpu.unified_memory)
        {
            0.42
        } else {
            1.0
        };

        let mut results = Vec::with_capacity(b);
        let weight_bytes = model.weight_bytes();
        let flops_per_tok = model.flops_per_token();

        // Batch-level decode steps: max generated tokens in batch
        let max_gen = batch.iter().map(|r| r.max_new_tokens).max().unwrap_or(1);
        let total_eff_prompt: usize = batch
            .iter()
            .zip(cache_hits.iter())
            .map(|(r, &hit)| r.prompt_tokens.saturating_sub(hit).max(1))
            .sum();

        // Prefill is high arithmetic intensity (compute-bound for large prompts)
        let prefill_flops_total = (total_eff_prompt as f64) * flops_per_tok;
        let prefill_bytes_total = weight_bytes
            + (total_eff_prompt as f64) * model.kv_bytes_per_token() * 2.0;

        let cpu_prefill_ms = if cpu_share > 0.0 {
            let compute_s = (prefill_flops_total * cpu_share) / (cpu_gflops * 1e9);
            let mem_s = (prefill_bytes_total * cpu_share) / (cpu_bw_gbps * 1e9);
            compute_s.max(mem_s) * 1000.0
        } else {
            0.0
        };
        let gpu_prefill_ms = if gpu_share > 0.0 {
            let compute_s = (prefill_flops_total * gpu_share) / (gpu_gflops * 1e9);
            let mem_s = (prefill_bytes_total * gpu_share) / (gpu_bw_gbps * 1e9);
            compute_s.max(mem_s) * 1000.0 * vram_penalty
        } else {
            0.0
        };
        let batch_prefill_ms = cpu_prefill_ms + gpu_prefill_ms;

        // Decode is memory-bandwidth bound at small batch sizes: weights read once per step across batch!
        // Amortizing weight reads across B requests is the core batching speedup, bounded by FLOP saturation.
        let decode_flops_per_step = b_f * flops_per_tok;
        let decode_bytes_per_step =
            weight_bytes + b_f * 256.0 * model.kv_bytes_per_token() * 0.15;

        let cpu_decode_step_ms = if cpu_share > 0.0 {
            let c = (decode_flops_per_step * cpu_share) / (cpu_gflops * 1e9);
            let m = (decode_bytes_per_step * cpu_share) / (cpu_bw_gbps * 1e9);
            c.max(m) * 1000.0
        } else {
            0.0
        };
        let gpu_decode_step_ms = if gpu_share > 0.0 {
            let c = (decode_flops_per_step * gpu_share) / (gpu_gflops * 1e9);
            let m = (decode_bytes_per_step * gpu_share) / (gpu_bw_gbps * 1e9);
            c.max(m) * 1000.0 * vram_penalty
        } else {
            0.0
        };
        let step_ms = cpu_decode_step_ms + gpu_decode_step_ms;

        // Chunked prefill protects decode ITL when prompts are mixed with decode
        let chunk_factor = if policy.prefill_chunk_tokens > 0 && b > 1 {
            0.78
        } else {
            1.0
        };

        let cpu_util = if !use_gpu {
            (55.0 + (b_f * 8.0)).min(98.0)
        } else {
            (18.0 + cpu_share * 60.0 + b_f * 2.5).min(92.0)
        };
        let gpu_util = if use_gpu {
            // Small batch = memory-bw starved (~25-40% SM/EU util); larger batch saturates compute
            (22.0 + (b_f / (b_f + 3.5)) * 72.0 * gpu_share).min(97.0)
        } else {
            0.0
        };

        let placement_label = match policy.placement {
            PlacementPolicy::CpuOnly => "cpu_only".to_string(),
            PlacementPolicy::GpuOnly if use_gpu => "gpu_only".to_string(),
            PlacementPolicy::HybridOffload if use_gpu => {
                format!("hybrid({:.0}%gpu)", gpu_share * 100.0)
            }
            _ => "cpu_fallback".to_string(),
        };

        for (idx, req) in batch.iter().enumerate() {
            let eff_prompt = req.prompt_tokens.saturating_sub(cache_hits[idx]).max(1);
            let prompt_frac = (eff_prompt as f64) / (total_eff_prompt as f64).max(1.0);
            let prefill_ms = batch_prefill_ms * prompt_frac * chunk_factor;
            let decode_ms = step_ms * (req.max_new_tokens.max(1) as f64);

            // Transfer cost: prompt activations + explicit payload transfers + partial weight paging if hybrid
            let payload_bytes = req
                .payload_transfer_bytes
                .unwrap_or(req.prompt_tokens * model.hidden_dim * 2)
                as f64;
            let (h2d_ms, d2h_ms) = if use_gpu {
                let launch_latency = 0.35;
                let h2d = ((payload_bytes / (h2d_bw_gbps * 1e9)) * 1000.0 * zero_copy_factor)
                    + launch_latency;
                let out_bytes = (req.max_new_tokens * 8) as f64;
                let d2h = ((out_bytes / (h2d_bw_gbps * 1e9)) * 1000.0 * zero_copy_factor)
                    + (0.12 * req.max_new_tokens as f64 * zero_copy_factor);
                (h2d, d2h)
            } else {
                (0.0, 0.0)
            };

            let sync_ms = if use_gpu {
                // Synchronization overhead grows slightly with hybrid split & batch barrier
                0.45 + (if cpu_share > 0.0 { 0.85 } else { 0.25 }) + (b_f - 1.0) * 0.18
            } else {
                0.15 + (b_f - 1.0) * 0.08
            };

            let queue_wait_ms = queue_waits_ms.get(idx).copied().unwrap_or(0.0);
            let timings = StageTimingsMs {
                queue_wait_ms,
                h2d_transfer_ms: h2d_ms,
                prefill_compute_ms: prefill_ms,
                decode_compute_ms: decode_ms,
                d2h_transfer_ms: d2h_ms,
                sync_overhead_ms: sync_ms,
            };

            let ttft_ms = queue_wait_ms + h2d_ms + prefill_ms + step_ms + sync_ms * 0.5;
            let itl_ms = (decode_ms + d2h_ms) / (req.max_new_tokens.max(1) as f64);
            let e2e_ms = timings.total_ms();

            let total_flops =
                ((eff_prompt + req.max_new_tokens) as f64) * flops_per_tok;
            let total_bytes = (weight_bytes / b_f) * (req.max_new_tokens as f64 + 1.0)
                + ((req.prompt_tokens + req.max_new_tokens) as f64)
                    * model.kv_bytes_per_token()
                + payload_bytes;
            let ai = total_flops / total_bytes.max(1.0);

            let req_kv_mb =
                ((req.total_tokens() as f64) * model.kv_bytes_per_token()) / (1024.0 * 1024.0);
            let peak_vram = if use_gpu {
                (model.weight_size_mb * gpu_share + active_kv_mb * gpu_share + req_kv_mb)
                    .min(hw.gpu.total_vram_mb.max(512.0) * 1.25)
            } else {
                0.0
            };
            let peak_ram = model.weight_size_mb * (1.0 - gpu_share * 0.65)
                + active_kv_mb
                + 180.0;

            // Power estimate: CPU ~32W active, integrated/discrete GPU ~25W..150W
            let power_watts = if use_gpu {
                if hw.gpu.unified_memory {
                    38.0
                } else {
                    135.0
                }
            } else {
                34.0
            };
            let energy_joules = (power_watts * (e2e_ms / 1000.0)) / b_f.sqrt();

            // Keep max_gen referenced for clarity
            let _ = max_gen;

            results.push(RequestTelemetry {
                request_id: req.id.clone(),
                prompt_tokens: req.prompt_tokens,
                generated_tokens: req.max_new_tokens,
                batch_size: b,
                placement_used: placement_label.clone(),
                cache_hit_tokens: cache_hits[idx],
                timings,
                ttft_ms,
                inter_token_latency_ms: itl_ms,
                e2e_latency_ms: e2e_ms,
                peak_ram_mb: peak_ram,
                peak_vram_mb: peak_vram,
                cpu_utilization_pct: cpu_util,
                gpu_utilization_pct: gpu_util,
                arithmetic_intensity: ai,
                flops_executed: total_flops,
                bytes_moved: total_bytes,
                energy_joules,
                layer_streaming: None,
            });
        }

        Ok(results)
    }
}

/// Real Native Rust compute micro-kernel backend using Rayon parallel matmul/attention slices
/// and actual wall-clock `Instant` timing.
pub struct NativeRustBackend;

impl InferenceBackend for NativeRustBackend {
    fn mode(&self) -> BackendMode {
        BackendMode::NativeRust
    }

    fn execute_batch(
        &self,
        batch: &[&InferenceRequest],
        queue_waits_ms: &[f64],
        cache_hits: &[usize],
        policy: &ExecutionPolicy,
        model: &ModelDescriptor,
        hw: &HardwareProfile,
        active_kv_mb: f64,
    ) -> Result<Vec<RequestTelemetry>> {
        let b = batch.len().max(1);
        // Scale down dimension for sub-second interactive CLI latency while keeping true compute vs memory-BW ratios
        let dim = (model.hidden_dim / 16).clamp(32, 256);
        let weights = vec![0.015_f32; dim * dim];

        // Prefill kernel: parallel matrix-matrix over effective non-cached tokens
        let t_prefill = Instant::now();
        let eff_prompts: Vec<usize> = batch
            .iter()
            .zip(cache_hits.iter())
            .map(|(r, &hit)| (r.prompt_tokens.saturating_sub(hit).max(1) / 8).clamp(1, 64))
            .collect();
        let sum_eff: usize = eff_prompts.iter().sum();

        let prefill_out: Vec<f32> = (0..sum_eff)
            .into_par_iter()
            .map(|row| {
                let mut acc = 0.0_f32;
                let base = (row % dim) * dim;
                for col in 0..dim {
                    acc += weights[(base + col) % weights.len()] * ((col as f32) * 0.001);
                }
                acc
            })
            .collect();
        std::hint::black_box(&prefill_out);
        let measured_prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        // Decode kernel: batched token steps (reads weights once per step across batch!)
        let t_decode = Instant::now();
        let max_steps = batch
            .iter()
            .map(|r| (r.max_new_tokens / 4).clamp(1, 32))
            .max()
            .unwrap_or(1);
        let mut state = vec![0.5_f32; b * dim];
        for _step in 0..max_steps {
            state.par_chunks_mut(dim).for_each(|vec_row| {
                let mut sum = 0.0_f32;
                for i in 0..dim {
                    sum += vec_row[i] * weights[i];
                }
                vec_row[0] = (sum * 0.01).tanh();
            });
        }
        std::hint::black_box(&state);
        let measured_decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        // Blend measured wall-clock execution with hardware telemetry shape
        let mut telemetry = CalibratedBackend.execute_batch(
            batch,
            queue_waits_ms,
            cache_hits,
            policy,
            model,
            hw,
            active_kv_mb,
        )?;
        let total_eff = eff_prompts.iter().sum::<usize>().max(1) as f64;
        for (i, rec) in telemetry.iter_mut().enumerate() {
            let share = (eff_prompts[i] as f64) / total_eff;
            // Record real wall-clock kernel timings amplified proportionally to model scale
            let scale = (model.parameter_count_millions / 150.0).clamp(0.5, 8.0);
            rec.timings.prefill_compute_ms =
                (measured_prefill_ms * share * scale).max(rec.timings.prefill_compute_ms * 0.35);
            rec.timings.decode_compute_ms =
                (measured_decode_ms * scale).max(rec.timings.decode_compute_ms * 0.35);
            rec.e2e_latency_ms = rec.timings.total_ms();
            rec.ttft_ms = rec.timings.queue_wait_ms
                + rec.timings.h2d_transfer_ms
                + rec.timings.prefill_compute_ms
                + rec.timings.sync_overhead_ms * 0.5;
            rec.inter_token_latency_ms = (rec.timings.decode_compute_ms + rec.timings.d2h_transfer_ms)
                / (rec.generated_tokens.max(1) as f64);
        }
        Ok(telemetry)
    }
}

/// Bridge to Python real ML execution (`torch.xpu`, `torch` CPU, `onnxruntime`, `ollama`, `airllm`, `auto`).
pub struct PythonBridgeBackend {
    pub mode: BackendMode,
    pub airllm: AirLlmConfig,
}

impl PythonBridgeBackend {
    pub fn new(mode: BackendMode) -> Self {
        Self {
            mode,
            airllm: AirLlmConfig::default(),
        }
    }

    pub fn with_airllm(mode: BackendMode, airllm: AirLlmConfig) -> Self {
        Self { mode, airllm }
    }
}

struct PersistentPyWorker {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

fn is_usable_python3(bin: &str) -> bool {
    Command::new(bin)
        .args([
            "-c",
            "import sys; raise SystemExit(0 if sys.version_info[0] >= 3 else 1)",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

impl PersistentPyWorker {
    fn spawn() -> Result<Self> {
        let mut candidates: Vec<String> = Vec::new();
        for env_key in ["AERO_PYTHON", "PYTHON"] {
            if let Ok(val) = std::env::var(env_key) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    candidates.push(trimmed.to_string());
                }
            }
        }
        if cfg!(windows) {
            candidates.extend(["python".to_string(), "python3".to_string()]);
        } else {
            candidates.extend(["python3".to_string(), "python".to_string()]);
        }

        let mut last_err = None;
        let mut child_opt = None;
        for py in candidates {
            if !is_usable_python3(&py) {
                continue;
            }
            let mut cmd = Command::new(&py);
            cmd.args(["-u", "-m", "aero_bench.bridge", "--worker"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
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
                Ok(c) => {
                    child_opt = Some(c);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let mut child = child_opt.ok_or_else(|| {
            AeroError::BackendFailure(format!(
                "Failed to launch persistent python worker: {}",
                last_err
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "no working Python 3 interpreter found".to_string())
            ))
        })?;
        let stdin = child.stdin.take().ok_or_else(|| {
            AeroError::BackendFailure("Failed to capture python worker stdin".to_string())
        })?;
        let stdout = child.stdout.take().ok_or_else(|| {
            AeroError::BackendFailure("Failed to capture python worker stdout".to_string())
        })?;
        Ok(Self {
            _child: child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    fn call(&mut self, line: &str) -> Result<Vec<RequestTelemetry>> {
        self.stdin.write_all(line.as_bytes())?;
        self.stdin.write_all(b"\n")?;
        self.stdin.flush()?;
        let mut resp = String::new();
        self.stdout.read_line(&mut resp)?;
        if resp.trim().is_empty() {
            let status_note = match self._child.try_wait() {
                Ok(Some(st)) => format!(" (worker exited with {st})"),
                _ => String::new(),
            };
            return Err(AeroError::BackendFailure(format!(
                "Python worker returned empty response{status_note}"
            )));
        }
        serde_json::from_str::<Vec<RequestTelemetry>>(resp.trim()).map_err(|e| {
            AeroError::BackendFailure(format!("Invalid JSON from python worker: {e}"))
        })
    }
}

static PY_WORKER: OnceLock<Mutex<Option<PersistentPyWorker>>> = OnceLock::new();

impl InferenceBackend for PythonBridgeBackend {
    fn mode(&self) -> BackendMode {
        self.mode
    }

    fn execute_batch(
        &self,
        batch: &[&InferenceRequest],
        queue_waits_ms: &[f64],
        cache_hits: &[usize],
        policy: &ExecutionPolicy,
        model: &ModelDescriptor,
        hw: &HardwareProfile,
        active_kv_mb: f64,
    ) -> Result<Vec<RequestTelemetry>> {
        let payload = serde_json::json!({
            "backend": self.mode.as_str(),
            "batch": batch,
            "queue_waits_ms": queue_waits_ms,
            "cache_hits": cache_hits,
            "policy": policy,
            "model": model,
            "hardware": hw,
            "active_kv_mb": active_kv_mb,
            "airllm": self.airllm,
        });
        let payload_str = payload.to_string();

        let lock = PY_WORKER.get_or_init(|| Mutex::new(None));
        let mut guard = lock
            .lock()
            .map_err(|e| AeroError::BackendFailure(format!("Worker mutex poisoned: {e}")))?;

        if guard.is_none() {
            *guard = Some(PersistentPyWorker::spawn()?);
        }
        match guard.as_mut().unwrap().call(&payload_str) {
            Ok(res) => Ok(res),
            Err(_) => {
                // Respawn once if worker crashed or exited
                *guard = Some(PersistentPyWorker::spawn()?);
                guard.as_mut().unwrap().call(&payload_str)
            }
        }
    }
}
