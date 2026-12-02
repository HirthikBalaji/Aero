"""Controlled 6-experiment MLSys evaluation suite for AERO Runtime."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from .backends import OnnxRuntimeRunner, PyTorchTransformerBlockRunner, detect_capabilities
from .stats import summarize_ci95
from .workloads import (
    generate_concurrency_sweep_trace,
    generate_mixed_length_rag,
    generate_transfer_heavy,
)


def _find_aero_binary(repo_root: Path) -> str | None:
    for rel in [
        "target/release/aero.exe",
        "target/debug/aero.exe",
        "target/release/aero",
        "target/debug/aero",
    ]:
        cand = repo_root / rel
        if cand.exists():
            return str(cand)
    return None


def run_aero_cli_trace(
    aero_bin: str,
    model_spec: str,
    trace: dict[str, Any],
    policy: str,
    p95_ms: float = 450.0,
    p99_ms: float = 750.0,
    backend: str = "calibrated",
) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(trace, f)
        trace_path = f.name
    try:
        cmd = [
            aero_bin,
            "run",
            model_spec,
            "--workload",
            trace_path,
            "--policy",
            policy,
            "--backend",
            backend,
            "--p95-ms",
            str(p95_ms),
            "--p99-ms",
            str(p99_ms),
            "--json",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(proc.stdout)
    finally:
        if os.path.exists(trace_path):
            os.remove(trace_path)


def run_real_hardware_placement_probe(trials: int = 3) -> list[dict[str, Any]]:
    """Measures real PyTorch CPU, PyTorch XPU/CUDA (if present), and ONNX Runtime CPU batches."""
    caps = detect_capabilities()
    rows: list[dict[str, Any]] = []

    devices: list[tuple[str, str]] = [("pytorch_cpu", "cpu")]
    if caps.xpu_available:
        devices.append(("pytorch_xpu", "xpu"))
    if caps.cuda_available:
        devices.append(("pytorch_cuda", "cuda"))

    for label, dev in devices:
        try:
            runner = PyTorchTransformerBlockRunner(device=dev, hidden_dim=384, num_layers=3)
            if runner.device != dev:
                continue
        except Exception:
            continue
        for bs in [1, 4, 8]:
            tps_list, lat_list, h2d_list = [], [], []
            for _ in range(trials):
                res = runner.run_batch([128] * bs, [16] * bs)
                total_toks = bs * 16
                tps_list.append(total_toks / max(res["total_ms"] / 1000.0, 1e-6))
                lat_list.append(res["total_ms"])
                h2d_list.append(res["h2d_ms"])
            tps_ci = summarize_ci95(tps_list)
            lat_ci = summarize_ci95(lat_list)
            rows.append(
                {
                    "backend": label,
                    "batch_size": bs,
                    "throughput_tps_mean": round(tps_ci["mean"], 2),
                    "throughput_tps_std": round(tps_ci["std"], 2),
                    "latency_ms_mean": round(lat_ci["mean"], 2),
                    "h2d_ms_mean": round(sum(h2d_list) / len(h2d_list), 2),
                }
            )

    ort_runner = OnnxRuntimeRunner(hidden_dim=384)
    for bs in [1, 4]:
        tps_list, lat_list = [], []
        for _ in range(trials):
            res = ort_runner.run_batch([128] * bs, [16] * bs)
            tps_list.append((bs * 16) / max(res["total_ms"] / 1000.0, 1e-6))
            lat_list.append(res["total_ms"])
        rows.append(
            {
                "backend": "onnxruntime_cpu",
                "batch_size": bs,
                "throughput_tps_mean": round(summarize_ci95(tps_list)["mean"], 2),
                "throughput_tps_std": round(summarize_ci95(tps_list)["std"], 2),
                "latency_ms_mean": round(summarize_ci95(lat_list)["mean"], 2),
                "h2d_ms_mean": 0.0,
            }
        )

    return rows


def run_all_experiments(
    repo_root: Path,
    out_dir: Path,
    trials: int = 3,
    include_hardware_probe: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    aero_bin = _find_aero_binary(repo_root)
    if not aero_bin:
        raise RuntimeError(
            "AERO Rust binary not found in target/debug or target/release. Run `cargo build` first."
        )

    model_spec = "synthetic:1500"
    summary_rows: list[dict[str, Any]] = []

    # Exp 1 & 2 & 4: Mixed-length RAG workload across Baseline, Static Batch, Throughput-Greedy, AERO
    mixed_trace = generate_mixed_length_rag(num_requests=48, seed=42)
    for policy in ["baseline_fifo", "static_batch_4", "throughput_greedy", "aero_adaptive"]:
        tps_v, p50_v, p95_v, p99_v, ttft_v, hit_v = [], [], [], [], [], []
        for t in range(trials):
            trace_t = generate_mixed_length_rag(num_requests=48, seed=42 + t)
            res = run_aero_cli_trace(aero_bin, model_spec, trace_t, policy)
            m = res["metrics"]
            tps_v.append(m["throughput_tokens_per_sec"])
            p50_v.append(m["e2e_latency"]["p50_ms"])
            p95_v.append(m["e2e_latency"]["p95_ms"])
            p99_v.append(m["e2e_latency"]["p99_ms"])
            ttft_v.append(m["ttft"]["p95_ms"])
            hit_v.append(m["kv_cache_hit_rate_pct"])

        summary_rows.append(
            {
                "experiment": "mixed_rag_policy_comparison",
                "policy": policy,
                "concurrency_rps": 60.0,
                "throughput_tps": round(summarize_ci95(tps_v)["mean"], 2),
                "throughput_ci95_low": round(summarize_ci95(tps_v)["ci95_low"], 2),
                "throughput_ci95_high": round(summarize_ci95(tps_v)["ci95_high"], 2),
                "p50_ms": round(summarize_ci95(p50_v)["mean"], 2),
                "p95_ms": round(summarize_ci95(p95_v)["mean"], 2),
                "p99_ms": round(summarize_ci95(p99_v)["mean"], 2),
                "ttft_p95_ms": round(summarize_ci95(ttft_v)["mean"], 2),
                "kv_hit_pct": round(summarize_ci95(hit_v)["mean"], 2),
            }
        )

    # Exp 3: Transfer-heavy workload (pinned/hybrid vs unbatched vs static GPU)
    xfer_trace = generate_transfer_heavy(num_requests=36, seed=7)
    for policy in ["baseline_fifo", "static_batch_4", "aero_adaptive"]:
        res = run_aero_cli_trace(aero_bin, model_spec, xfer_trace, policy)
        m = res["metrics"]
        summary_rows.append(
            {
                "experiment": "transfer_and_memory_policy",
                "policy": policy,
                "concurrency_rps": 80.0,
                "throughput_tps": round(m["throughput_tokens_per_sec"], 2),
                "throughput_ci95_low": round(m["throughput_tokens_per_sec"], 2),
                "throughput_ci95_high": round(m["throughput_tokens_per_sec"], 2),
                "p50_ms": round(m["e2e_latency"]["p50_ms"], 2),
                "p95_ms": round(m["e2e_latency"]["p95_ms"], 2),
                "p99_ms": round(m["e2e_latency"]["p99_ms"], 2),
                "ttft_p95_ms": round(m["ttft"]["p95_ms"], 2),
                "kv_hit_pct": round(m["kv_cache_hit_rate_pct"], 2),
            }
        )

    # Exp 6: Concurrency sweep (20, 40, 80, 120 RPS)
    for rps in [20.0, 40.0, 80.0, 120.0]:
        sweep_trace = generate_concurrency_sweep_trace(num_requests=48, arrival_rate_rps=rps, seed=99)
        for policy in ["static_batch_4", "throughput_greedy", "aero_adaptive"]:
            res = run_aero_cli_trace(aero_bin, model_spec, sweep_trace, policy)
            m = res["metrics"]
            summary_rows.append(
                {
                    "experiment": "concurrency_sweep",
                    "policy": policy,
                    "concurrency_rps": rps,
                    "throughput_tps": round(m["throughput_tokens_per_sec"], 2),
                    "throughput_ci95_low": round(m["throughput_tokens_per_sec"], 2),
                    "throughput_ci95_high": round(m["throughput_tokens_per_sec"], 2),
                    "p50_ms": round(m["e2e_latency"]["p50_ms"], 2),
                    "p95_ms": round(m["e2e_latency"]["p95_ms"], 2),
                    "p99_ms": round(m["e2e_latency"]["p99_ms"], 2),
                    "ttft_p95_ms": round(m["ttft"]["p95_ms"], 2),
                    "kv_hit_pct": round(m["kv_cache_hit_rate_pct"], 2),
                }
            )

    hw_rows = run_real_hardware_placement_probe(trials=2) if include_hardware_probe else []

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_dir / "mlsys_experiments.csv", index=False)
    if hw_rows:
        pd.DataFrame(hw_rows).to_csv(out_dir / "hardware_placement_probe.csv", index=False)

    bundle = {
        "capabilities": detect_capabilities().__dict__,
        "experiments": summary_rows,
        "hardware_placement_probe": hw_rows,
    }
    (out_dir / "mlsys_experiments.json").write_text(
        json.dumps(bundle, indent=2), encoding="utf-8"
    )
    return bundle
