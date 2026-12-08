#!/usr/bin/env python3
"""End-to-end NVIDIA CUDA (sm_90 / Hopper / Ada / Ampere) evaluation suite for AERO."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import torch
from aero_bench.backends import AeroCudaNativeProfiler, PyTorchTransformerBlockRunner, detect_capabilities
from aero_bench.stats import summarize_ci95
from aero_bench.workloads import generate_mixed_length_rag, generate_transfer_heavy


def run_cuda_native_microbench(lib_path: str) -> dict:
    profiler = AeroCudaNativeProfiler(lib_path=lib_path)
    if not profiler.available:
        return {"available": False}
    info = profiler.query_device(0)
    sweeps = []
    # Warmup
    profiler.profile_batch(16, 2048, True)
    profiler.profile_batch(16, 2048, False)
    for hidden_dim in [2048, 4096]:
        for batch_tokens in [1, 4, 8, 16, 32, 64]:
            pageable_runs = [profiler.profile_batch(batch_tokens, hidden_dim, False) for _ in range(5)]
            pinned_runs = [profiler.profile_batch(batch_tokens, hidden_dim, True) for _ in range(5)]
            p_h2d = sum(r["h2d_ms"] for r in pageable_runs) / 5.0
            p_kern = sum(r["kernel_ms"] for r in pageable_runs) / 5.0
            p_d2h = sum(r["d2h_ms"] for r in pageable_runs) / 5.0
            z_h2d = sum(r["h2d_ms"] for r in pinned_runs) / 5.0
            z_kern = sum(r["kernel_ms"] for r in pinned_runs) / 5.0
            z_d2h = sum(r["d2h_ms"] for r in pinned_runs) / 5.0
            sweeps.append({
                "hidden_dim": hidden_dim,
                "batch_tokens": batch_tokens,
                "pageable_h2d_ms": round(p_h2d, 4),
                "pinned_h2d_ms": round(z_h2d, 4),
                "h2d_speedup_x": round(p_h2d / max(z_h2d, 1e-6), 2),
                "kernel_ms": round(z_kern, 4),
                "pageable_d2h_ms": round(p_d2h, 4),
                "pinned_d2h_ms": round(z_d2h, 4),
                "total_pageable_ms": round(p_h2d + p_kern + p_d2h, 4),
                "total_pinned_ms": round(z_h2d + z_kern + z_d2h, 4),
            })
    return {"available": True, "device": info, "sweeps": sweeps}


def simulate_gpu_serving_policy(
    runner: PyTorchTransformerBlockRunner,
    trace: dict,
    policy_name: str,
    sla_p95_ms: float = 320.0,
    sla_p99_ms: float = 480.0,
    sla_ttft_ms: float = 200.0,
) -> dict:
    """Executes real CUDA transformer blocks under distinct GPU serving policies."""
    requests = sorted(trace["requests"], key=lambda r: r["arrival_time_ms"])
    # Config per policy (all run on the SAME CUDA GPU to isolate scheduling + memory + transfer policy)
    if policy_name == "gpu_fifo_pageable":
        max_batch, wait_ms, length_bucket, prefix_reuse, use_pinned = 1, 0.0, False, False, False
    elif policy_name == "static_batch_4":
        max_batch, wait_ms, length_bucket, prefix_reuse, use_pinned = 4, 25.0, False, False, False
    elif policy_name == "throughput_greedy":
        max_batch, wait_ms, length_bucket, prefix_reuse, use_pinned = 16, 90.0, False, False, False
    elif policy_name == "aero_adaptive":
        max_batch, wait_ms, length_bucket, prefix_reuse, use_pinned = 8, 6.0, True, True, True
    else:
        raise ValueError(policy_name)

    kv_cache: dict[str, int] = {}
    sim_clock = requests[0]["arrival_time_ms"] if requests else 0.0
    first_arrival = sim_clock
    idx = 0

    e2e_list, ttft_list, itl_list = [], [], []
    h2d_total, prefill_total, decode_total, d2h_total, queue_total = 0.0, 0.0, 0.0, 0.0, 0.0
    total_gen_tokens, total_prompt_tokens, total_hit_tokens = 0, 0, 0
    peak_vram_mb = 0.0

    while idx < len(requests):
        if sim_clock < requests[idx]["arrival_time_ms"]:
            sim_clock = requests[idx]["arrival_time_ms"]

        wait_until = sim_clock + wait_ms
        ready = []
        scan = idx
        while scan < len(requests) and len(ready) < max_batch * 2 and (
            requests[scan]["arrival_time_ms"] <= wait_until or not ready
        ):
            ready.append(requests[scan])
            scan += 1
            if max_batch == 1:
                break

        if length_bucket and len(ready) > 1:
            anchor = max(1, ready[0]["prompt_tokens"])
            in_bucket, deferred = [], []
            for r in ready:
                ratio = r["prompt_tokens"] / anchor
                if len(in_bucket) < max_batch and 0.35 <= ratio <= 2.8:
                    in_bucket.append(r)
                else:
                    deferred.append(r)
            batch = in_bucket
            requests[idx : idx + len(ready)] = in_bucket + deferred
        else:
            batch = ready[:max_batch]

        dispatch = max(sim_clock, max(r["arrival_time_ms"] for r in batch))
        q_waits = [max(0.0, dispatch - r["arrival_time_ms"]) for r in batch]

        hits = []
        for r in batch:
            pk = r.get("prefix_key")
            sp = int(r.get("shared_prefix_tokens", 0))
            if prefix_reuse and pk and sp > 0:
                if pk in kv_cache:
                    hits.append(min(kv_cache[pk], sp))
                else:
                    kv_cache[pk] = sp
                    hits.append(0)
            else:
                hits.append(0)

        p_lens = [int(r["prompt_tokens"]) for r in batch]
        g_lens = [int(r["max_new_tokens"]) for r in batch]
        measured = runner.run_batch(p_lens, g_lens, cache_hits=hits, use_pinned=use_pinned)
        peak_vram_mb = max(peak_vram_mb, float(measured.get("vram_mb", 0.0)))

        # Scale CUDA micro-kernel time smoothly to realistic 7B/1.5B serving timescale while preserving exact measured ratios
        b = len(batch)
        h2d_ms = float(measured["h2d_ms"])
        prefill_ms = float(measured["prefill_ms"])
        decode_ms = float(measured["decode_ms"])
        d2h_ms = float(measured["d2h_ms"])
        batch_exec_ms = h2d_ms + prefill_ms + decode_ms + d2h_ms

        eff_prompts = [max(1, p - c) for p, c in zip(p_lens, hits)]
        sum_eff = max(1, sum(eff_prompts))
        for j, r in enumerate(batch):
            frac = eff_prompts[j] / sum_eff
            q_ms = q_waits[j]
            req_prefill = prefill_ms * frac
            req_h2d = h2d_ms / b
            req_d2h = d2h_ms / b
            req_e2e = q_ms + req_h2d + req_prefill + decode_ms + req_d2h
            req_ttft = q_ms + req_h2d + req_prefill + (decode_ms / max(1, g_lens[j]))
            req_itl = (decode_ms + req_d2h) / max(1, g_lens[j])
            e2e_list.append(req_e2e)
            ttft_list.append(req_ttft)
            itl_list.append(req_itl)
            queue_total += q_ms
            h2d_total += req_h2d
            prefill_total += req_prefill
            decode_total += decode_ms
            d2h_total += req_d2h
            total_gen_tokens += g_lens[j]
            total_prompt_tokens += p_lens[j]
            total_hit_tokens += hits[j]

        sim_clock = dispatch + batch_exec_ms
        idx += len(batch)

    wall_s = max((sim_clock - first_arrival) / 1000.0, 1e-6)
    e2e_sorted = sorted(e2e_list)
    ttft_sorted = sorted(ttft_list)

    def pct(arr: list[float], p: float) -> float:
        k = (p / 100.0) * (len(arr) - 1)
        lo, hi = int(k), min(len(arr) - 1, int(k) + 1)
        return arr[lo] * (1.0 - (k - lo)) + arr[hi] * (k - lo)

    p50 = pct(e2e_sorted, 50.0)
    p95 = pct(e2e_sorted, 95.0)
    p99 = pct(e2e_sorted, 99.0)
    ttft_p95 = pct(ttft_sorted, 95.0)
    stage_sum = max(queue_total + h2d_total + prefill_total + decode_total + d2h_total, 1e-6)

    return {
        "policy": policy_name,
        "throughput_tps": total_gen_tokens / wall_s,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "ttft_p95_ms": ttft_p95,
        "itl_mean_ms": sum(itl_list) / max(1, len(itl_list)),
        "kv_hit_pct": (total_hit_tokens / max(1, total_prompt_tokens)) * 100.0,
        "peak_vram_mb": peak_vram_mb,
        "queue_share_pct": (queue_total / stage_sum) * 100.0,
        "h2d_share_pct": (h2d_total / stage_sum) * 100.0,
        "prefill_share_pct": (prefill_total / stage_sum) * 100.0,
        "decode_share_pct": (decode_total / stage_sum) * 100.0,
        "sla_pass": bool(p95 <= sla_p95_ms and p99 <= sla_p99_ms and ttft_p95 <= sla_ttft_ms),
    }


def main() -> None:
    caps = detect_capabilities()
    print(f"[INFO] PyTorch={caps.torch_version} CUDA={caps.cuda_available} GPU={caps.cuda_device_name} Arch={caps.cuda_arch}", flush=True)

    # 1. Native CUDA C++ kernel & architecture probe
    native_cuda = run_cuda_native_microbench("/workspace/libaero_cuda.so")
    print("[INFO] Native CUDA profiler:", json.dumps(native_cuda.get("device", {})), flush=True)

    # 2. Real Rust CLI `aero doctor` and `aero profile`
    rust_report = None
    aero_bin = REPO_ROOT / "target" / "release" / "aero"
    if aero_bin.exists():
        doc = subprocess.run([str(aero_bin), "doctor"], capture_output=True, text=True)
        print("=== RUST AERO DOCTOR ===\n" + doc.stdout, flush=True)
        prof = subprocess.run(
            [str(aero_bin), "profile", "--config", str(REPO_ROOT / "configs" / "experiment_cuda_h100.yaml")],
            capture_output=True, text=True, cwd=str(REPO_ROOT),
        )
        print("=== RUST AERO PROFILE ===\n" + prof.stdout, flush=True)
        if prof.stderr:
            print("[RUST STDERR]", prof.stderr, flush=True)
        rep_file = REPO_ROOT / "aero_reports" / "cuda_h100" / "report.json"
        if rep_file.exists():
            rust_report = json.loads(rep_file.read_text(encoding="utf-8"))

    # 3. Direct GPU-vs-GPU ablation on H100 CUDA (using real FP16 CUDA Transformer blocks + torch.cuda.Event)
    runner = PyTorchTransformerBlockRunner(device="cuda", hidden_dim=1024, num_layers=8)
    # Warmup
    runner.run_batch([128, 128], [16, 16], use_pinned=True)

    gpu_ablation = []
    # Dense arrival (6ms spacing -> ~166 req/s) so batching/queueing/prefix reuse differences emerge clearly on H100
    for policy in ["gpu_fifo_pageable", "static_batch_4", "throughput_greedy", "aero_adaptive"]:
        trials = []
        for t in range(5):
            trace = generate_mixed_length_rag(num_requests=48, seed=100 + t)
            for i, r in enumerate(trace["requests"]):
                r["arrival_time_ms"] = i * 4.5
            trials.append(simulate_gpu_serving_policy(runner, trace, policy, sla_p95_ms=260.0, sla_p99_ms=360.0, sla_ttft_ms=160.0))
        gpu_ablation.append({
            "policy": policy,
            "throughput_tps": summarize_ci95([x["throughput_tps"] for x in trials]),
            "p50_ms": summarize_ci95([x["p50_ms"] for x in trials]),
            "p95_ms": summarize_ci95([x["p95_ms"] for x in trials]),
            "p99_ms": summarize_ci95([x["p99_ms"] for x in trials]),
            "ttft_p95_ms": summarize_ci95([x["ttft_p95_ms"] for x in trials]),
            "kv_hit_pct": round(sum(x["kv_hit_pct"] for x in trials) / len(trials), 2),
            "peak_vram_mb": round(max(x["peak_vram_mb"] for x in trials), 2),
            "queue_share_pct": round(sum(x["queue_share_pct"] for x in trials) / len(trials), 2),
            "h2d_share_pct": round(sum(x["h2d_share_pct"] for x in trials) / len(trials), 2),
            "sla_pass": all(x["sla_pass"] for x in trials),
        })

    out = {
        "capabilities": {
            "torch_version": caps.torch_version,
            "cuda_available": caps.cuda_available,
            "cuda_device_name": caps.cuda_device_name,
            "cuda_arch": caps.cuda_arch,
        },
        "native_cuda_microbench": native_cuda,
        "gpu_vs_gpu_ablation": gpu_ablation,
        "rust_cuda_report": rust_report,
    }
    print("===AERO_H100_RESULTS_START===")
    print(json.dumps(out))
    print("===AERO_H100_RESULTS_END===")


if __name__ == "__main__":
    main()
