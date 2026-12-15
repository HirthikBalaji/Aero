"""JSON-over-stdin/stdout bridge invoked by Rust `PythonBridgeBackend`."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from .backends import (
    OnnxRuntimeRunner,
    PyTorchTransformerBlockRunner,
    RealOllamaRunner,
    RealOnnxFileRunner,
    RealSafeTensorsBertRunner,
)

_DEFAULT_PROMPTS = [
    "Explain why memory bandwidth limits autoregressive token generation at batch size 1.",
    "Summarize how KV cache prefix reuse reduces prefill compute in multi-turn RAG.",
    "Compare static micro-batching against latency-bounded continuous batching for p99 SLAs.",
]

_RUNNER_CACHE: dict[tuple[Any, ...], Any] = {}


def _get_cached_runner(key: tuple[Any, ...], factory: Any) -> Any:
    runner = _RUNNER_CACHE.get(key)
    if runner is None:
        runner = factory()
        _RUNNER_CACHE[key] = runner
    return runner


def _request_prompt_text(req: dict[str, Any], idx: int) -> str:
    if req.get("prompt"):
        return str(req["prompt"])
    base = _DEFAULT_PROMPTS[idx % len(_DEFAULT_PROMPTS)]
    prefix = req.get("prefix_key")
    if prefix:
        return f"[System Context: {prefix}] {base}"
    return base


def handle_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    backend = payload.get("backend", "pytorch_cpu")
    batch = payload.get("batch", [])
    queue_waits = payload.get("queue_waits_ms", [0.0] * len(batch))
    cache_hits = payload.get("cache_hits", [0] * len(batch))
    policy = payload.get("policy", {})
    model = payload.get("model", {})
    active_kv_mb = float(payload.get("active_kv_mb", 0.0))

    b = max(1, len(batch))
    prompts_txt = [_request_prompt_text(r, i) for i, r in enumerate(batch)]
    prompts = [int(r.get("prompt_tokens", 64)) for r in batch]
    gens = [int(r.get("max_new_tokens", 16)) for r in batch]
    flops_per_tok = 2.0 * float(model.get("parameter_count_millions", 500.0)) * 1e6
    weight_bytes = float(model.get("weight_size_mb", 300.0)) * 1024.0 * 1024.0

    # 0. AERO AirLLM Intelligence Engine (AAIE) routing for `airllm` or `auto`
    if backend in ("airllm", "auto"):
        from .aaie import AirLLMIntelligenceEngine

        air_cfg = dict(payload.get("airllm") or {})
        if backend == "airllm" and "enabled" not in air_cfg:
            air_cfg["enabled"] = True
        engine = AirLLMIntelligenceEngine(config=air_cfg)
        model_spec = str(model.get("path") or model.get("name") or "")
        decision, hw_snap, m_analysis = engine.plan_execution(
            model_desc=model,
            model_spec=model_spec,
            hardware_hint=payload.get("hardware"),
            batch_size=b,
            prompt_tokens=max(prompts) if prompts else 64,
            expected_output_tokens=max(gens) if gens else 16,
        )
        if decision.warnings:
            for w in decision.warnings:
                sys.stderr.write(f"[AAIE WARNING] {w}\n")

        if decision.selected_backend == "airllm":
            try:
                return engine.execute_upstream(
                    model_spec=model_spec,
                    prompts=prompts_txt,
                    batch=batch,
                    queue_waits_ms=queue_waits,
                    cache_hits=cache_hits,
                    model_analysis=m_analysis,
                    hw=hw_snap,
                    fallback_triggered=decision.fallback_from_airllm,
                )
            except Exception as exc:
                if not engine.config.fallback_enabled:
                    raise
                sys.stderr.write(f"[AAIE FALLBACK] Upstream AirLLM failed ({exc}); falling back to compatible AERO backend.\n")
                fallback_mode = engine.planner._conventional_backend_for(
                    m_analysis, hw_snap, max(prompts) if prompts else 64, max(gens) if gens else 16
                )
                return handle_payload({**payload, "backend": fallback_mode})

        chosen = decision.selected_backend if decision.selected_backend not in ("airllm", "auto") else "pytorch_cpu"
        sys.stderr.write(f"[AAIE PLAN] Selected `{chosen}`: {decision.reason}\n")
        return handle_payload({**payload, "backend": chosen})

    # 1. Real Ollama / llama.cpp GGUF inference
    if backend == "ollama":
        meta = model.get("metadata") or {}
        tag = meta.get("ollama.model") or model.get("name") or "tev1:0.8b"
        placement = policy.get("placement", "gpu_only")
        num_layers = int(model.get("num_layers", 24))
        if placement == "cpu_only":
            num_gpu = 0
        elif placement == "hybrid_offload":
            num_gpu = max(1, int(num_layers * float(policy.get("gpu_layer_ratio", 0.8))))
        else:
            num_gpu = 99

        num_batch = max(256, int(policy.get("prefill_chunk_tokens", 512) or 512))
        num_thread = max(1, int(policy.get("concurrency_limit", 4)))
        raw_conc = max(1, int(policy.get("concurrency_limit", 1)))
        # Keep parallel KV slots within pre-warmed contention-free ceiling (<= 2 unless greedy)
        mode = str(policy.get("mode", "aero_adaptive"))
        concurrency = 1 if mode == "fifo" else min(raw_conc, 2)
        max_total_toks = max((p + g for p, g in zip(prompts, gens)), default=256)
        num_ctx = 512 if max_total_toks <= 400 else (1024 if max_total_toks <= 900 else 2048)
        prefix_keys = [r.get("prefix_key") for r in batch] if policy.get("memory") == "prefix_kv_reuse" else None

        runner = RealOllamaRunner(model_tag=tag)
        raw_results = runner.run_batch(
            prompts=prompts_txt,
            max_new_tokens_list=gens,
            num_batch=num_batch,
            num_thread=num_thread,
            num_gpu=num_gpu,
            concurrency=concurrency,
            num_ctx=num_ctx,
            stagger_ms=8.0 if concurrency > 1 else 0.0,
            prefix_keys=prefix_keys,
            warm_slots=True,
        )

        records: list[dict[str, Any]] = []
        for idx, (req, res) in enumerate(zip(batch, raw_results)):
            q_ms = float(queue_waits[idx]) if idx < len(queue_waits) else 0.0
            prefill_ms = float(res["prefill_ms"])
            decode_ms = float(res["decode_ms"])
            load_ms = float(res["load_ms"])
            overhead_ms = max(0.0, float(res["e2e_ms"]) - prefill_ms - decode_ms - load_ms)
            p_tok = int(res["prompt_tokens"])
            g_tok = int(res["generated_tokens"])
            flops = (p_tok + g_tok) * flops_per_tok
            moved = weight_bytes * (g_tok + 1) + (p_tok + g_tok) * 16384.0
            e2e_ms = q_ms + float(res["e2e_ms"])
            records.append(
                {
                    "request_id": req.get("id", f"req-{idx}"),
                    "prompt_tokens": p_tok,
                    "generated_tokens": g_tok,
                    "batch_size": b,
                    "placement_used": f"ollama({tag},gpu_layers={num_gpu})",
                    "cache_hit_tokens": cache_hits[idx],
                    "timings": {
                        "queue_wait_ms": q_ms,
                        "h2d_transfer_ms": load_ms,
                        "prefill_compute_ms": prefill_ms,
                        "decode_compute_ms": decode_ms,
                        "d2h_transfer_ms": 0.0,
                        "sync_overhead_ms": overhead_ms,
                    },
                    "ttft_ms": q_ms + float(res["ttft_ms"]),
                    "inter_token_latency_ms": float(res["itl_ms"]),
                    "e2e_latency_ms": e2e_ms,
                    "peak_ram_mb": float(res["ram_mb"]),
                    "peak_vram_mb": float(model.get("weight_size_mb", 0.0)) if num_gpu > 0 else 0.0,
                    "cpu_utilization_pct": float(res.get("cpu_util_pct", 0.0)),
                    "gpu_utilization_pct": 0.0 if num_gpu == 0 else 55.0,
                    "arithmetic_intensity": flops / max(moved, 1.0),
                    "flops_executed": flops,
                    "bytes_moved": moved,
                    "energy_joules": 35.0 * (e2e_ms / 1000.0),
                }
            )
        return records

    # 2. Real ONNX file on disk (when model.path exists and ends with .onnx)
    model_path = str(model.get("path", ""))
    if backend == "onnxruntime" and model_path.lower().endswith(".onnx") and os.path.exists(model_path):
        threads = max(1, int(policy.get("concurrency_limit", 4)))
        runner = _get_cached_runner(
            ("onnx_file", model_path, threads),
            lambda: RealOnnxFileRunner(model_path=model_path, intra_op_threads=threads),
        )
        measured = runner.run_batch(prompts_txt)
        tok_counts = measured["token_counts"]
        total_toks = max(1, sum(tok_counts))
        records = []
        for idx, req in enumerate(batch):
            q_ms = float(queue_waits[idx]) if idx < len(queue_waits) else 0.0
            tok_n = max(1, tok_counts[idx])
            frac = tok_n / total_toks
            prefill_ms = float(measured["infer_ms"]) * frac
            tok_prep_ms = float(measured["tokenize_ms"]) * frac
            e2e_ms = q_ms + tok_prep_ms + prefill_ms
            flops = tok_n * flops_per_tok
            moved = (weight_bytes / b) + tok_n * 16384.0
            records.append(
                {
                    "request_id": req.get("id", f"req-{idx}"),
                    "prompt_tokens": tok_n,
                    "generated_tokens": tok_n,  # Encoder throughput measured in real encoded tokens
                    "batch_size": b,
                    "placement_used": "onnxruntime_real_cpu",
                    "cache_hit_tokens": 0,
                    "timings": {
                        "queue_wait_ms": q_ms,
                        "h2d_transfer_ms": 0.0,
                        "prefill_compute_ms": prefill_ms,
                        "decode_compute_ms": 0.0,
                        "d2h_transfer_ms": 0.0,
                        "sync_overhead_ms": tok_prep_ms,
                    },
                    "ttft_ms": e2e_ms,
                    "inter_token_latency_ms": prefill_ms / tok_n,
                    "e2e_latency_ms": e2e_ms,
                    "peak_ram_mb": float(measured["ram_mb"]),
                    "peak_vram_mb": 0.0,
                    "cpu_utilization_pct": float(measured["cpu_util_pct"]),
                    "gpu_utilization_pct": 0.0,
                    "arithmetic_intensity": flops / max(moved, 1.0),
                    "flops_executed": flops,
                    "bytes_moved": moved,
                    "energy_joules": 28.0 * (e2e_ms / 1000.0) / (b ** 0.5),
                }
            )
        return records

    # 2b. Real SafeTensors BERT model on disk (PyTorch XPU, CUDA, or CPU)
    if (
        backend in ("pytorch_xpu", "pytorch_cuda", "pytorch_cpu")
        and model_path.lower().endswith(".safetensors")
        and os.path.exists(model_path)
    ):
        if policy.get("placement") == "cpu_only":
            dev = "cpu"
        elif backend == "pytorch_cuda":
            dev = "cuda"
        elif backend == "pytorch_xpu":
            dev = "xpu"
        else:
            dev = "cpu"
        runner = _get_cached_runner(
            ("safetensors", model_path, dev),
            lambda: RealSafeTensorsBertRunner(model_path=model_path, device=dev),
        )
        measured = runner.run_batch(prompts_txt)
        tok_counts = measured["token_counts"]
        total_toks = max(1, sum(tok_counts))
        records = []
        for idx, req in enumerate(batch):
            q_ms = float(queue_waits[idx]) if idx < len(queue_waits) else 0.0
            tok_n = max(1, tok_counts[idx])
            frac = tok_n / total_toks
            h2d_ms = float(measured["h2d_ms"]) / b
            prefill_ms = float(measured["infer_ms"]) * frac
            d2h_ms = float(measured["d2h_ms"]) / b
            sync_ms = float(measured["tokenize_ms"]) * frac
            e2e_ms = q_ms + h2d_ms + prefill_ms + d2h_ms + sync_ms
            flops = tok_n * flops_per_tok
            moved = (weight_bytes / b) + tok_n * 16384.0
            is_gpu = measured["device"].endswith("xpu") or measured["device"].endswith("cuda")
            records.append(
                {
                    "request_id": req.get("id", f"req-{idx}"),
                    "prompt_tokens": tok_n,
                    "generated_tokens": tok_n,
                    "batch_size": b,
                    "placement_used": measured["device"],
                    "cache_hit_tokens": 0,
                    "timings": {
                        "queue_wait_ms": q_ms,
                        "h2d_transfer_ms": h2d_ms,
                        "prefill_compute_ms": prefill_ms,
                        "decode_compute_ms": 0.0,
                        "d2h_transfer_ms": d2h_ms,
                        "sync_overhead_ms": sync_ms,
                    },
                    "ttft_ms": e2e_ms,
                    "inter_token_latency_ms": prefill_ms / tok_n,
                    "e2e_latency_ms": e2e_ms,
                    "peak_ram_mb": float(measured["ram_mb"]),
                    "peak_vram_mb": float(measured["vram_mb"]),
                    "cpu_utilization_pct": 24.0 if is_gpu else 65.0,
                    "gpu_utilization_pct": 68.0 if is_gpu else 0.0,
                    "arithmetic_intensity": flops / max(moved, 1.0),
                    "flops_executed": flops,
                    "bytes_moved": moved,
                    "energy_joules": 32.0 * (e2e_ms / 1000.0) / (b ** 0.5),
                }
            )
        return records

    # 3. Fallback PyTorch / ORT block runner
    hidden_dim = min(max(int(model.get("hidden_dim", 512)) // 4, 128), 768)
    num_layers = min(max(int(model.get("num_layers", 4)) // 4, 2), 6)
    use_pinned = policy.get("memory") in ("pinned_zero_copy", "prefix_kv_reuse")

    if backend == "onnxruntime":
        runner = _get_cached_runner(
            ("ort_block", hidden_dim),
            lambda: OnnxRuntimeRunner(hidden_dim=hidden_dim),
        )
        measured = runner.run_batch(prompts, gens)
        placement_label = "onnxruntime_cpu"
        gpu_util = 0.0
        cpu_util = 78.0
    else:
        if policy.get("placement") == "cpu_only":
            dev = "cpu"
        elif backend == "pytorch_cuda":
            dev = "cuda"
        elif backend == "pytorch_xpu":
            dev = "xpu"
        else:
            dev = "cpu"
        if dev == "cuda":
            hidden_dim = max(hidden_dim, 512)
            num_layers = max(num_layers, 6)
        runner = _get_cached_runner(
            ("pt_block", dev, hidden_dim, num_layers),
            lambda: PyTorchTransformerBlockRunner(
                device=dev, hidden_dim=hidden_dim, num_layers=num_layers
            ),
        )
        measured = runner.run_batch(
            prompts, gens, cache_hits=cache_hits, use_pinned=use_pinned
        )
        arch_tag = measured.get("cuda_arch")
        if arch_tag:
            pin_tag = "pinned" if use_pinned else "pageable"
            placement_label = f"pytorch_cuda({arch_tag},{pin_tag})"
        else:
            placement_label = f"pytorch_{measured['device']}"
        gpu_util = (25.0 + (b / (b + 3.5)) * 68.0) if measured["device"] in ("xpu", "cuda") else 0.0
        cpu_util = 28.0 if gpu_util > 0 else 82.0

    total_eff_prompt = max(1, sum(max(1, p - c) for p, c in zip(prompts, cache_hits)))
    records = []
    for idx, req in enumerate(batch):
        eff_p = max(1, prompts[idx] - cache_hits[idx])
        p_frac = eff_p / total_eff_prompt
        q_ms = float(queue_waits[idx]) if idx < len(queue_waits) else 0.0
        h2d_ms = float(measured["h2d_ms"]) / b
        prefill_ms = float(measured["prefill_ms"]) * p_frac
        decode_ms = float(measured["decode_ms"])
        d2h_ms = float(measured["d2h_ms"]) / b
        sync_ms = 0.35

        e2e_ms = q_ms + h2d_ms + prefill_ms + decode_ms + d2h_ms + sync_ms
        ttft_ms = q_ms + h2d_ms + prefill_ms + (decode_ms / max(1, gens[idx])) + sync_ms * 0.5
        itl_ms = (decode_ms + d2h_ms) / max(1, gens[idx])

        flops = (eff_p + gens[idx]) * flops_per_tok
        moved = (weight_bytes / b) * (gens[idx] + 1) + (prompts[idx] + gens[idx]) * 16384.0
        ai = flops / max(moved, 1.0)
        ram_mb = float(measured["ram_mb"]) + active_kv_mb
        vram_mb = (
            float(model.get("weight_size_mb", 300.0)) + active_kv_mb
            if measured["device"] in ("xpu", "cuda")
            else 0.0
        )

        records.append(
            {
                "request_id": req.get("id", f"req-{idx}"),
                "prompt_tokens": prompts[idx],
                "generated_tokens": gens[idx],
                "batch_size": b,
                "placement_used": placement_label,
                "cache_hit_tokens": cache_hits[idx],
                "timings": {
                    "queue_wait_ms": q_ms,
                    "h2d_transfer_ms": h2d_ms,
                    "prefill_compute_ms": prefill_ms,
                    "decode_compute_ms": decode_ms,
                    "d2h_transfer_ms": d2h_ms,
                    "sync_overhead_ms": sync_ms,
                },
                "ttft_ms": ttft_ms,
                "inter_token_latency_ms": itl_ms,
                "e2e_latency_ms": e2e_ms,
                "peak_ram_mb": ram_mb,
                "peak_vram_mb": vram_mb,
                "cpu_utilization_pct": cpu_util,
                "gpu_utilization_pct": gpu_util,
                "arithmetic_intensity": ai,
                "flops_executed": flops,
                "bytes_moved": moved,
                "energy_joules": (35.0 * (e2e_ms / 1000.0)) / (b ** 0.5),
            }
        )

    return records


def main() -> None:
    if "--worker" in sys.argv:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            out = handle_payload(payload)
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        os._exit(0)

    raw = sys.stdin.read()
    payload = json.loads(raw)
    out = handle_payload(payload)
    sys.stdout.write(json.dumps(out))
    sys.stdout.flush()
    # Avoid Windows Intel XPU Level Zero/UR atexit teardown crash (0xc0000005) after clean stdout write.
    os._exit(0)


if __name__ == "__main__":
    main()
