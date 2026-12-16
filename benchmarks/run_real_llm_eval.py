"""Real LLM (Ollama llama3.2:latest) Multi-Turn Accuracy & Latency Benchmark (Config A vs B vs C)."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import statistics
import subprocess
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


def aco_process_prompt(prompt: str, kind: str, mode: str) -> dict[str, Any]:
    if mode == "baseline":
        return {
            "processed_prompt": prompt,
            "strategy_id": "baseline",
            "used_fallback": True,
            "overhead_ms": 0.0,
            "transformations_applied": 0,
            "category": "none",
        }
    proc = subprocess.run(
        [str(AERO_BIN), "aco-process", "--prompt", prompt, "--kind", kind, "--mode", mode],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def ollama_chat_turn(
    model: str,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    num_ctx: int = 2048,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": "15m",
        "options": {
            "temperature": 0.0,
            "seed": 42,
            "num_predict": max_new_tokens,
            "num_ctx": num_ctx,
        },
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}

    t0 = time.perf_counter()
    ttft_ms = None
    chunks: list[str] = []
    final: dict[str, Any] = {}

    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=180)
    try:
        conn.request("POST", "/api/chat", body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status >= 400:
            raise RuntimeError(f"Ollama HTTP {resp.status}: {resp.read().decode()}")
        while True:
            line = resp.readline()
            if not line:
                break
            if not line.strip():
                continue
            d = json.loads(line)
            msg = d.get("message") or {}
            piece = msg.get("content") or ""
            if piece and ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            if piece:
                chunks.append(piece)
            if d.get("done"):
                final = d
                break
    finally:
        conn.close()

    e2e_ms = (time.perf_counter() - t0) * 1000.0
    prompt_tokens = int(final.get("prompt_eval_count") or 1)
    eval_tokens = int(final.get("eval_count") or max(1, len(chunks)))
    prefill_ms = float(final.get("prompt_eval_duration") or 0) / 1e6
    decode_ms = float(final.get("eval_duration") or 0) / 1e6
    load_ms = float(final.get("load_duration") or 0) / 1e6
    if ttft_ms is None:
        ttft_ms = load_ms + prefill_ms + (decode_ms / max(1, eval_tokens))

    return {
        "response": "".join(chunks),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": eval_tokens,
        "load_ms": load_ms,
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "itl_ms": decode_ms / max(1, eval_tokens),
    }


def grade_task(task: dict[str, Any], response: str) -> tuple[bool, str]:
    ev = task["eval_type"]
    if ev == "gsm8k_numeric":
        expected = str(task["expected"]).strip()
        m = re.search(r"####\s*([-+]?\d[\d,]*\.?\d*)", response)
        if m:
            got = m.group(1).replace(",", "").rstrip(".")
            if got.endswith(".0"):
                got = got[:-2]
            return (got == expected), f"extracted={got}"
        # Fallback: last number in response
        nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", response)
        got = nums[-1].replace(",", "").rstrip(".") if nums else ""
        if got.endswith(".0"):
            got = got[:-2]
        return (got == expected), f"fallback_last_num={got}"

    if ev == "humaneval_exec":
        code_blocks = re.findall(r"```(?:python)?\s*(.*?)```", response, flags=re.DOTALL | re.IGNORECASE)
        code = code_blocks[0] if code_blocks else response
        ns: dict[str, Any] = {}
        try:
            exec(code, ns)
            exec(task["test_code"], ns)
            return True, "all_asserts_passed"
        except Exception as exc:
            return False, f"exec_error={type(exc).__name__}: {exc}"

    if ev == "keyword_all":
        lower = response.lower()
        kws = [k.lower() for k in task["expected"]]
        ok = all(k in lower for k in kws)
        return ok, f"matched={sum(1 for k in kws if k in lower)}/{len(kws)}"

    if ev == "json_keys":
        m = re.search(r"\{.*\}", response, flags=re.DOTALL)
        if not m:
            return False, "no_json_object"
        try:
            obj = json.loads(m.group(0))
            ok = isinstance(obj, dict) and all(k in obj for k in task["expected"])
            return ok, f"keys={list(obj.keys()) if isinstance(obj, dict) else 'invalid'}"
        except Exception as exc:
            return False, f"json_error={exc}"

    return False, "unknown_eval"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="llama3.2:latest")
    parser.add_argument("--dataset", default="benchmarks/datasets/real_llm_multiturn_suite.json")
    parser.add_argument("--output-dir", default="benchmarks")
    args = parser.parse_args()

    out_dir = REPO_ROOT / args.output_dir
    dataset = json.loads((REPO_ROOT / args.dataset).read_text(encoding="utf-8"))
    tasks = dataset["tasks"]

    # Warm up model in Ollama so cold load doesn't skew Config A
    print(f"[Warmup] Loading `{args.model}` into Ollama...")
    warm = ollama_chat_turn(args.model, [{"role": "user", "content": "Reply OK."}], 8)
    print(f"[Warmup] Done (load_ms={warm['load_ms']:.1f}ms, ttft_ms={warm['ttft_ms']:.1f}ms)")

    modes = ["baseline", "aco", "fallback"]
    all_records: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"model": args.model, "warmup_load_ms": warm["load_ms"], "configurations": {}}

    for mode in modes:
        print(f"\n[Running] Configuration `{mode}` across {len(tasks)} real LLM tasks...")
        mode_records = []
        for task in tasks:
            messages: list[dict[str, str]] = []
            task_ttfts = []
            task_pp_ms = 0.0
            task_prompt_tokens = 0
            task_gen_tokens = 0
            task_prefill_ms = 0.0
            task_decode_ms = 0.0
            last_resp = ""

            for turn_idx, raw_prompt in enumerate(task["turns"]):
                pp = aco_process_prompt(raw_prompt, task["kind"], mode)
                task_pp_ms += float(pp["overhead_ms"])
                messages.append({"role": "user", "content": pp["processed_prompt"]})

                res = ollama_chat_turn(args.model, messages, int(task["max_new_tokens"]))
                messages.append({"role": "assistant", "content": res["response"]})
                last_resp = res["response"]

                task_ttfts.append(res["ttft_ms"] + float(pp["overhead_ms"]))
                task_prompt_tokens += res["prompt_tokens"]
                task_gen_tokens += res["generated_tokens"]
                task_prefill_ms += res["prefill_ms"]
                task_decode_ms += res["decode_ms"]

            passed, detail = grade_task(task, last_resp)
            rec = {
                "configuration": mode,
                "task_id": task["task_id"],
                "benchmark": task["benchmark"],
                "category": task["category"],
                "turns": len(task["turns"]),
                "mean_ttft_ms": statistics.mean(task_ttfts),
                "pp_overhead_ms": task_pp_ms,
                "prefill_ms": task_prefill_ms,
                "decode_ms": task_decode_ms,
                "prompt_tokens": task_prompt_tokens,
                "generated_tokens": task_gen_tokens,
                "passed": passed,
                "detail": detail,
            }
            mode_records.append(rec)
            all_records.append(rec)
            print(f"  {task['task_id']:12s} | {task['benchmark']:15s} | TTFT={rec['mean_ttft_ms']:6.1f}ms | tok={rec['prompt_tokens']:4d} | pass={passed} ({detail})")

        # Aggregate per configuration and per benchmark
        by_bench = {}
        for bname in sorted({r["benchmark"] for r in mode_records}):
            b_recs = [r for r in mode_records if r["benchmark"] == bname]
            by_bench[bname] = {
                "count": len(b_recs),
                "pass_rate_pct": (sum(1 for r in b_recs if r["passed"]) / len(b_recs)) * 100.0,
                "mean_ttft_ms": statistics.mean(r["mean_ttft_ms"] for r in b_recs),
                "prompt_tokens": sum(r["prompt_tokens"] for r in b_recs),
            }

        summary["configurations"][mode] = {
            "total_tasks": len(mode_records),
            "overall_pass_rate_pct": (sum(1 for r in mode_records if r["passed"]) / len(mode_records)) * 100.0,
            "mean_ttft_ms": statistics.mean(r["mean_ttft_ms"] for r in mode_records),
            "median_ttft_ms": statistics.median(r["mean_ttft_ms"] for r in mode_records),
            "mean_pp_overhead_ms": statistics.mean(r["pp_overhead_ms"] for r in mode_records),
            "total_prefill_ms": sum(r["prefill_ms"] for r in mode_records),
            "total_decode_ms": sum(r["decode_ms"] for r in mode_records),
            "total_prompt_tokens": sum(r["prompt_tokens"] for r in mode_records),
            "total_generated_tokens": sum(r["generated_tokens"] for r in mode_records),
            "by_benchmark": by_bench,
        }

    (out_dir / "processed" / "real_llm_records.json").write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    (out_dir / "processed" / "real_llm_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Generate real LLM comparison plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    cfgs = ["baseline", "aco", "fallback"]
    labels = ["Config A: Baseline", "Config B: ACO", "Config C: Fallback"]
    colors = ["#4C78A8", "#54A24B", "#F58518"]
    benches = ["gsm8k", "humaneval", "multiturn_qa", "structured_json"]

    x = np.arange(len(benches))
    w = 0.25
    for idx, (c, lbl, col) in enumerate(zip(cfgs, labels, colors)):
        accs = [summary["configurations"][c]["by_benchmark"][b]["pass_rate_pct"] for b in benches]
        ax1.bar(x + idx * w, accs, w, label=lbl, color=col)
    ax1.set_xticks(x + w)
    ax1.set_xticklabels(["GSM8K", "HumanEval", "Multi-Turn QA", "JSON Extract"], fontsize=9)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Accuracy / Pass Rate (%)")
    ax1.set_title(f"Real LLM ({args.model}) Accuracy by Benchmark")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    ttfts = [summary["configurations"][c]["mean_ttft_ms"] for c in cfgs]
    ax2.bar(labels, ttfts, color=colors)
    ax2.set_ylabel("Mean TTFT (ms)")
    ax2.set_title(f"Real LLM ({args.model}) Mean TTFT")
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "plots" / "13_real_llm_accuracy_and_ttft.png", dpi=140)
    plt.close(fig)
    print("\nReal LLM benchmark complete! Saved to benchmarks/processed/real_llm_summary.json")


if __name__ == "__main__":
    main()
