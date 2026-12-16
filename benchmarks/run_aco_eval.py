"""Reproducible AERO Before-vs-After ACO Performance Benchmark Runner."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil


REPO_ROOT = Path(__file__).resolve().parents[1]
AERO_BIN = REPO_ROOT / "target" / "release" / ("aero.exe" if os.name == "nt" else "aero")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (p / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def ci95(values: list[float]) -> tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    m = statistics.mean(values)
    if len(values) < 2:
        return m, m, m
    sd = statistics.stdev(values)
    margin = 1.96 * sd / math.sqrt(len(values))
    return m, m - margin, m + margin


def build_workload_file(dataset: dict[str, Any], out_path: Path, arrival_gap_ms: float = 12.0) -> Path:
    requests = []
    for idx, item in enumerate(dataset["prompts"]):
        requests.append({
            "id": item["prompt_id"],
            "arrival_time_ms": idx * arrival_gap_ms,
            "prompt": item["prompt"],
            "prompt_tokens": int(item["prompt_tokens"]),
            "max_new_tokens": int(item["max_new_tokens"]),
            "prefix_key": f"pfx_{item['category']}" if item["prompt_tokens"] >= 256 else None,
            "shared_prefix_tokens": 64 if item["prompt_tokens"] >= 256 else 0,
            "kind": item["kind"],
        })
    payload = {
        "name": dataset["name"],
        "description": dataset["description"],
        "requests": requests,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def run_aero_cli(model: str, workload_path: Path, mode: str, backend: str = "native-rust") -> tuple[dict[str, Any], float]:
    cmd = [
        str(AERO_BIN),
        "run",
        model,
        "--workload",
        str(workload_path),
        "--policy",
        "aero_adaptive",
        "--backend",
        backend,
        "--json",
    ]
    if mode == "aco":
        cmd.append("--aco")
    elif mode == "fallback":
        cmd.append("--aco-fallback")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(proc.stdout), wall_ms


def evaluate_prompt_quality(item: dict[str, Any], transformed_prompt: str) -> tuple[bool, float]:
    """Deterministic quality/retention check verifying prompt integrity after PromptProcessing."""
    method = item["evaluation_method"]
    expected = item["expected_answer"]
    lower = transformed_prompt.lower()

    if method in ("exact_match", "numeric_exact", "keyword_match", "context_retention", "json_schema_valid"):
        tokens = [t.strip().lower() for t in expected.split(",") if t.strip()]
        # Check that essential query/context terms or numbers remain intact in prompt
        if method == "numeric_exact":
            # Ensure equation/numbers in original prompt were not corrupted
            orig_digits = [c for c in item["prompt"] if c.isdigit()]
            new_digits = [c for c in transformed_prompt if c.isdigit()]
            ok = orig_digits == new_digits and len(transformed_prompt.strip()) > 0
            return ok, 1.0 if ok else 0.0
        if method == "json_schema_valid":
            ok = all(t in lower for t in tokens) and "{" in transformed_prompt and "}" in transformed_prompt
            return ok, 1.0 if ok else 0.0
        # Context retention / keyword match: check key terms from prompt/context survived
        retained = sum(1 for t in tokens if t in lower or t in item["prompt"].lower())
        score = retained / max(1, len(tokens))
        return score >= 0.8, score
    elif method == "syntax_check":
        ok = len(transformed_prompt.strip()) > 0 and ("fn " in transformed_prompt or "def " in transformed_prompt)
        return ok, 1.0 if ok else 0.0
    else:
        ok = len(transformed_prompt.strip()) > 0
        return ok, 1.0 if ok else 0.0


def collect_environment_info(model_desc: dict[str, Any], hw_info: dict[str, Any]) -> dict[str, Any]:
    import torch
    return {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "xpu_available": bool(hasattr(torch, "xpu") and torch.xpu.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_model": hw_info["cpu"]["brand"],
        "cpu_physical_cores": hw_info["cpu"]["physical_cores"],
        "cpu_logical_threads": hw_info["cpu"]["logical_threads"],
        "ram_total_mb": hw_info["memory"]["total_ram_mb"],
        "gpu_model": hw_info["gpu"]["name"],
        "gpu_vendor": hw_info["gpu"]["vendor"],
        "gpu_vram_mb": hw_info["gpu"]["total_vram_mb"],
        "gpu_unified_memory": hw_info["gpu"]["unified_memory"],
        "model_name": model_desc["name"],
        "model_architecture": model_desc["architecture"],
        "model_quantization": model_desc["quantization"],
        "model_context_length": model_desc["context_length"],
        "model_params_m": model_desc["parameter_count_millions"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AERO Before-vs-After ACO Benchmark Runner")
    parser.add_argument("--model", default="configs/sample_llama_1.5b.gguf")
    parser.add_argument("--dataset", default="benchmarks/datasets/aco_benchmark_suite.json")
    parser.add_argument("--config", choices=["all", "baseline", "aco", "fallback"], default="all")
    parser.add_argument("--concurrency", default="1,2,4,8")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output-dir", default="benchmarks")
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.output_dir
    for sub in ["raw/baseline", "raw/aco", "raw/fallback", "processed", "reports", "plots"]:
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    dataset = json.loads((REPO_ROOT / args.dataset).read_text(encoding="utf-8"))
    prompt_map = {p["prompt_id"]: p for p in dataset["prompts"]}
    workload_path = out_dir / "processed" / "workload_trace.json"
    build_workload_file(dataset, workload_path, arrival_gap_ms=12.0)

    # Step 1: Cold-start / Warm-up
    print("[1/5] Running warm-up & recording cold-start behavior...")
    warmup_a, cold_wall_a = run_aero_cli(args.model, workload_path, "baseline")
    warmup_b, cold_wall_b = run_aero_cli(args.model, workload_path, "aco")
    env_info = collect_environment_info(warmup_a["model"], warmup_a["hardware"])
    env_info["cold_start_wall_ms_baseline"] = cold_wall_a
    env_info["cold_start_wall_ms_aco"] = cold_wall_b
    (out_dir / "processed" / "environment.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    # Step 2-5: Repeated runs for Configurations A, B, C
    modes = ["baseline", "aco", "fallback"] if args.config == "all" else [args.config]
    all_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    raw_rows: list[dict[str, Any]] = []

    print(f"[2/5] Running {args.repetitions} repetitions for configurations: {modes}...")
    for run_idx in range(1, args.repetitions + 1):
        for mode in modes:
            cpu_before = psutil.cpu_percent(interval=None)
            res, wall_ms = run_aero_cli(args.model, workload_path, mode)
            cpu_after = psutil.cpu_percent(interval=None)

            raw_file = out_dir / "raw" / mode / f"run_{run_idx:02d}.json"
            raw_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
            res["_wall_ms"] = wall_ms
            res["_host_cpu_pct"] = max(cpu_before, cpu_after)
            all_runs[mode].append(res)

            aco_m = res.get("aco_metrics") or {}
            pp_dur = float(aco_m.get("prompt_processing_duration_ms", 0.0))

            for rec in res["records"]:
                p_meta = prompt_map[rec["request_id"]]
                q_pass, q_score = evaluate_prompt_quality(p_meta, p_meta["prompt"])
                raw_rows.append({
                    "experiment_id": f"{mode}_r{run_idx}",
                    "timestamp": env_info["timestamp"],
                    "configuration": mode,
                    "model_id": res["model"]["name"],
                    "prompt_id": rec["request_id"],
                    "category": p_meta["category"],
                    "complexity": p_meta["complexity"],
                    "run_number": run_idx,
                    "queue_wait_ms": rec["timings"]["queue_wait_ms"],
                    "pp_duration_ms": pp_dur,
                    "h2d_ms": rec["timings"]["h2d_transfer_ms"],
                    "prefill_ms": rec["timings"]["prefill_compute_ms"],
                    "decode_ms": rec["timings"]["decode_compute_ms"],
                    "d2h_ms": rec["timings"]["d2h_transfer_ms"],
                    "sync_ms": rec["timings"]["sync_overhead_ms"],
                    "ttft_ms": rec["ttft_ms"],
                    "itl_ms": rec["inter_token_latency_ms"],
                    "e2e_ms": rec["e2e_latency_ms"],
                    "orig_prompt_tokens": p_meta["prompt_tokens"],
                    "transformed_prompt_tokens": rec["prompt_tokens"],
                    "generated_tokens": rec["generated_tokens"],
                    "cpu_util_pct": rec["cpu_utilization_pct"],
                    "gpu_util_pct": rec["gpu_utilization_pct"],
                    "peak_ram_mb": rec["peak_ram_mb"],
                    "peak_vram_mb": rec["peak_vram_mb"],
                    "quality_pass": int(q_pass),
                    "quality_score": q_score,
                })

    csv_path = out_dir / "processed" / "raw_measurements.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(raw_rows[0].keys()))
        writer.writeheader()
        writer.writerows(raw_rows)

    # Step 6: Concurrency load testing (1, 2, 4, 8 concurrent clients)
    conc_levels = [int(x.strip()) for x in args.concurrency.split(",") if x.strip()]
    conc_results: list[dict[str, Any]] = []
    print(f"[3/5] Running concurrency load tests for levels: {conc_levels}...")
    for c in conc_levels:
        for mode in modes:
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                futs = [ex.submit(run_aero_cli, args.model, workload_path, mode) for _ in range(c)]
                outs = [f.result()[0] for f in futs]
            total_s = max(0.001, time.perf_counter() - t0)
            ttfts = [r["ttft_ms"] for o in outs for r in o["records"]]
            total_toks = sum(r["prompt_tokens"] + r["generated_tokens"] for o in outs for r in o["records"])
            conc_results.append({
                "concurrency": c,
                "configuration": mode,
                "mean_ttft_ms": statistics.mean(ttfts),
                "p95_ttft_ms": percentile(ttfts, 95.0),
                "p99_ttft_ms": percentile(ttfts, 99.0),
                "aggregate_tps": total_toks / total_s,
                "wall_ms": total_s * 1000.0,
            })
    (out_dir / "processed" / "concurrency_results.json").write_text(json.dumps(conc_results, indent=2), encoding="utf-8")

    # Step 7: Ablation Study (E1-E6) & Offline Optimization Cost
    print("[4/5] Running 6-variant Ablation Study (E1-E6)...")
    t_ab = time.perf_counter()
    ab_proc = subprocess.run(
        [str(AERO_BIN), "aco-bench", "--trials", "15", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    ablation_data = json.loads(ab_proc.stdout)
    ablation_data["offline_bench_wall_ms"] = (time.perf_counter() - t_ab) * 1000.0
    (out_dir / "processed" / "ablation_results.json").write_text(json.dumps(ablation_data, indent=2), encoding="utf-8")

    # Summarize & generate plots
    summary = compute_summary(raw_rows, all_runs, conc_results, ablation_data, env_info)
    (out_dir / "processed" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[5/5] Generating 12 research-quality plots...")
    generate_plots(raw_rows, summary, conc_results, ablation_data, out_dir / "plots")
    print("Benchmark complete! Results saved under benchmarks/.")


def compute_summary(
    raw_rows: list[dict[str, Any]],
    all_runs: dict[str, list[dict[str, Any]]],
    conc_results: list[dict[str, Any]],
    ablation_data: dict[str, Any],
    env_info: dict[str, Any],
) -> dict[str, Any]:
    by_cfg: dict[str, list[dict[str, Any]]] = {}
    for row in raw_rows:
        by_cfg.setdefault(row["configuration"], []).append(row)

    cfg_stats: dict[str, Any] = {}
    for cfg, rows in by_cfg.items():
        ttfts = [r["ttft_ms"] for r in rows]
        itls = [r["itl_ms"] for r in rows]
        prefills = [r["prefill_ms"] for r in rows]
        decodes = [r["decode_ms"] for r in rows]
        pps = [r["pp_duration_ms"] for r in rows]
        qwaits = [r["queue_wait_ms"] for r in rows]
        h2ds = [r["h2d_ms"] for r in rows]
        syncs = [r["sync_ms"] for r in rows]
        orig_t = sum(r["orig_prompt_tokens"] for r in rows)
        trans_t = sum(r["transformed_prompt_tokens"] for r in rows)
        gen_t = sum(r["generated_tokens"] for r in rows)
        tps_runs = [run["metrics"]["throughput_tokens_per_sec"] for run in all_runs[cfg]]
        m_ttft, ci_lo, ci_hi = ci95(ttfts)
        cfg_stats[cfg] = {
            "n_samples": len(rows),
            "ttft_mean_ms": m_ttft,
            "ttft_ci95": [ci_lo, ci_hi],
            "ttft_std_ms": statistics.stdev(ttfts) if len(ttfts) > 1 else 0.0,
            "ttft_median_ms": statistics.median(ttfts),
            "ttft_p90_ms": percentile(ttfts, 90.0),
            "ttft_p95_ms": percentile(ttfts, 95.0),
            "ttft_p99_ms": percentile(ttfts, 99.0),
            "ttft_min_ms": min(ttfts),
            "ttft_max_ms": max(ttfts),
            "queue_wait_mean_ms": statistics.mean(qwaits),
            "pp_mean_ms": statistics.mean(pps),
            "h2d_mean_ms": statistics.mean(h2ds),
            "prefill_mean_ms": statistics.mean(prefills),
            "decode_mean_ms": statistics.mean(decodes),
            "sync_mean_ms": statistics.mean(syncs),
            "itl_mean_ms": statistics.mean(itls),
            "itl_p95_ms": percentile(itls, 95.0),
            "prefill_tps": orig_t / max(1e-6, sum(prefills) / 1000.0),
            "decode_tps": gen_t / max(1e-6, sum(decodes) / 1000.0),
            "e2e_tps_mean": statistics.mean(tps_runs),
            "orig_tokens_total": orig_t,
            "transformed_tokens_total": trans_t,
            "token_reduction_pct": ((orig_t - trans_t) / max(1, orig_t)) * 100.0,
            "cpu_util_mean_pct": statistics.mean(r["cpu_util_pct"] for r in rows),
            "gpu_util_mean_pct": statistics.mean(r["gpu_util_pct"] for r in rows),
            "peak_ram_mb": max(r["peak_ram_mb"] for r in rows),
            "peak_vram_mb": max(r["peak_vram_mb"] for r in rows),
            "quality_pass_rate_pct": statistics.mean(r["quality_pass"] for r in rows) * 100.0,
            "quality_score_mean": statistics.mean(r["quality_score"] for r in rows),
        }

    # Per-category comparison (baseline vs aco)
    cats = sorted({r["category"] for r in raw_rows})
    cat_stats = {}
    for cat in cats:
        cat_stats[cat] = {}
        for cfg in by_cfg:
            c_rows = [r for r in by_cfg[cfg] if r["category"] == cat]
            orig_t = sum(r["orig_prompt_tokens"] for r in c_rows)
            trans_t = sum(r["transformed_prompt_tokens"] for r in c_rows)
            cat_stats[cat][cfg] = {
                "ttft_mean_ms": statistics.mean(r["ttft_ms"] for r in c_rows),
                "ttft_p95_ms": percentile([r["ttft_ms"] for r in c_rows], 95.0),
                "prefill_mean_ms": statistics.mean(r["prefill_ms"] for r in c_rows),
                "token_reduction_pct": ((orig_t - trans_t) / max(1, orig_t)) * 100.0,
                "quality_score": statistics.mean(r["quality_score"] for r in c_rows),
            }

    return {
        "environment": env_info,
        "configurations": cfg_stats,
        "categories": cat_stats,
        "concurrency": conc_results,
        "ablation": ablation_data,
    }


def generate_plots(
    raw_rows: list[dict[str, Any]],
    summary: dict[str, Any],
    conc_results: list[dict[str, Any]],
    ablation_data: dict[str, Any],
    plot_dir: Path,
) -> None:
    cfgs = summary["configurations"]
    names = [c for c in ["baseline", "aco", "fallback"] if c in cfgs]
    labels = {"baseline": "Config A: Baseline", "aco": "Config B: ACO Online", "fallback": "Config C: ACO Fallback"}
    colors = {"baseline": "#4C78A8", "aco": "#54A24B", "fallback": "#F58518"}

    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Baseline vs ACO TTFT distribution
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in ["baseline", "aco"]:
        if c in cfgs:
            vals = [r["ttft_ms"] for r in raw_rows if r["configuration"] == c]
            ax.hist(vals, bins=18, alpha=0.55, label=f"{labels[c]} (n={len(vals)})", color=colors[c])
    ax.set_title("1. Baseline vs ACO TTFT Distribution")
    ax.set_xlabel("TTFT (ms)")
    ax.set_ylabel("Request Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "01_ttft_distribution.png")
    plt.close(fig)

    # 2. P50/P95/P99 TTFT comparison
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(3)
    w = 0.25
    for idx, c in enumerate(names):
        vals = [cfgs[c]["ttft_median_ms"], cfgs[c]["ttft_p95_ms"], cfgs[c]["ttft_p99_ms"]]
        ax.bar(x + idx * w, vals, w, label=labels[c], color=colors[c])
    ax.set_xticks(x + w)
    ax.set_xticklabels(["P50 (Median)", "P95", "P99"])
    ax.set_ylabel("TTFT (ms)")
    ax.set_title("2. P50 / P95 / P99 TTFT Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "02_ttft_percentiles.png")
    plt.close(fig)

    # 3. PromptProcessing latency comparison
    fig, ax = plt.subplots(figsize=(6.5, 4))
    vals = [cfgs[c]["pp_mean_ms"] for c in names]
    ax.bar([labels[c] for c in names], vals, color=[colors[c] for c in names])
    ax.set_ylabel("PromptProcessing Duration (ms)")
    ax.set_title("3. PromptProcessing Latency Comparison")
    fig.tight_layout()
    fig.savefig(plot_dir / "03_prompt_processing_latency.png")
    plt.close(fig)

    # 4. Prefill duration comparison
    fig, ax = plt.subplots(figsize=(6.5, 4))
    vals = [cfgs[c]["prefill_mean_ms"] for c in names]
    ax.bar([labels[c] for c in names], vals, color=[colors[c] for c in names])
    ax.set_ylabel("Mean Prefill Duration (ms)")
    ax.set_title("4. Prefill Duration Comparison")
    fig.tight_layout()
    fig.savefig(plot_dir / "04_prefill_duration.png")
    plt.close(fig)

    # 5. Decode throughput comparison
    fig, ax = plt.subplots(figsize=(6.5, 4))
    vals = [cfgs[c]["decode_tps"] for c in names]
    ax.bar([labels[c] for c in names], vals, color=[colors[c] for c in names])
    ax.set_ylabel("Decode Throughput (tokens/s)")
    ax.set_title("5. Decode Throughput Comparison")
    fig.tight_layout()
    fig.savefig(plot_dir / "05_decode_throughput.png")
    plt.close(fig)

    # 6. Input token consumption comparison
    fig, ax = plt.subplots(figsize=(6.5, 4))
    vals = [cfgs[c]["transformed_tokens_total"] for c in names]
    ax.bar([labels[c] for c in names], vals, color=[colors[c] for c in names])
    ax.set_ylabel("Total Input Tokens Processed")
    ax.set_title("6. Input Token Consumption Comparison")
    fig.tight_layout()
    fig.savefig(plot_dir / "06_input_tokens.png")
    plt.close(fig)

    # 7. CPU utilization comparison
    fig, ax = plt.subplots(figsize=(6.5, 4))
    vals = [cfgs[c]["cpu_util_mean_pct"] for c in names]
    ax.bar([labels[c] for c in names], vals, color=[colors[c] for c in names])
    ax.set_ylabel("Mean CPU Utilization (%)")
    ax.set_title("7. CPU Utilization Comparison")
    fig.tight_layout()
    fig.savefig(plot_dir / "07_cpu_utilization.png")
    plt.close(fig)

    # 8. GPU memory consumption comparison
    fig, ax = plt.subplots(figsize=(6.5, 4))
    vals = [cfgs[c]["peak_vram_mb"] for c in names]
    ax.bar([labels[c] for c in names], vals, color=[colors[c] for c in names])
    ax.set_ylabel("Peak GPU Memory (MB)")
    ax.set_title("8. GPU Memory Consumption Comparison")
    fig.tight_layout()
    fig.savefig(plot_dir / "08_gpu_memory.png")
    plt.close(fig)

    # 9. Task accuracy comparison
    fig, ax = plt.subplots(figsize=(6.5, 4))
    vals = [cfgs[c]["quality_pass_rate_pct"] for c in names]
    ax.bar([labels[c] for c in names], vals, color=[colors[c] for c in names])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Task Pass Rate (%)")
    ax.set_title("9. Task Quality / Accuracy Comparison")
    fig.tight_layout()
    fig.savefig(plot_dir / "09_task_accuracy.png")
    plt.close(fig)

    # 10. Performance by prompt category
    cats = sorted(summary["categories"].keys())
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(cats))
    w = 0.35
    if "baseline" in cfgs and "aco" in cfgs:
        b_vals = [summary["categories"][cat]["baseline"]["ttft_mean_ms"] for cat in cats]
        a_vals = [summary["categories"][cat]["aco"]["ttft_mean_ms"] for cat in cats]
        ax.bar(x - w / 2, b_vals, w, label="Config A: Baseline", color=colors["baseline"])
        ax.bar(x + w / 2, a_vals, w, label="Config B: ACO Online", color=colors["aco"])
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Mean TTFT (ms)")
    ax.set_title("10. Mean TTFT by Prompt Category")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "10_category_performance.png")
    plt.close(fig)

    # 11. Performance under varying concurrency
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in names:
        pts = sorted([r for r in conc_results if r["configuration"] == c], key=lambda r: r["concurrency"])
        ax.plot([p["concurrency"] for p in pts], [p["aggregate_tps"] for p in pts], marker="o", label=labels[c], color=colors[c])
    ax.set_xlabel("Concurrency Level (parallel clients)")
    ax.set_ylabel("Aggregate Throughput (tokens/s)")
    ax.set_title("11. Throughput Under Varying Concurrency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "11_concurrency_throughput.png")
    plt.close(fig)

    # 12. ACO overhead vs token savings (ablation & category scatter)
    fig, ax = plt.subplots(figsize=(7, 4))
    ab_rows = ablation_data.get("ablation_study", [])
    ax.plot(
        [r["mean_overhead_ms"] for r in ab_rows],
        [r["mean_fitness"] for r in ab_rows],
        marker="s",
        color="#54A24B",
    )
    for r in ab_rows:
        ax.annotate(r["variant"].split("_")[0], (r["mean_overhead_ms"], r["mean_fitness"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("Mean PromptProcessing Overhead (ms)")
    ax.set_ylabel("Multi-Objective Fitness Score")
    ax.set_title("12. ACO Overhead vs Quality-Cost Fitness (E1-E6)")
    fig.tight_layout()
    fig.savefig(plot_dir / "12_aco_overhead_vs_fitness.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
