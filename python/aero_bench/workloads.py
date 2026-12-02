"""Reproducible workload trace generators for AERO benchmarking."""

from __future__ import annotations

import random
from typing import Any


def generate_mixed_length_rag(
    num_requests: int = 48,
    seed: int = 42,
    shared_prefix_ratio: float = 0.65,
) -> dict[str, Any]:
    rng = random.Random(seed)
    requests = []
    t = 0.0
    for i in range(num_requests):
        t += rng.uniform(6.0, 22.0)
        bucket = rng.random()
        if bucket < 0.20:
            prompt_tokens = rng.randint(768, 1280)
            max_new_tokens = rng.randint(40, 80)
        elif bucket < 0.55:
            prompt_tokens = rng.randint(256, 512)
            max_new_tokens = rng.randint(24, 48)
        else:
            prompt_tokens = rng.randint(64, 192)
            max_new_tokens = rng.randint(12, 32)

        has_prefix = rng.random() < shared_prefix_ratio
        prefix_id = f"sys_rag_{i % 3}" if has_prefix else None
        shared_tokens = int(prompt_tokens * 0.6) if has_prefix else 0
        requests.append(
            {
                "id": f"rag-{i:04d}",
                "arrival_time_ms": round(t, 2),
                "prompt_tokens": prompt_tokens,
                "max_new_tokens": max_new_tokens,
                "prefix_key": prefix_id,
                "shared_prefix_tokens": shared_tokens,
                "kind": "rag_query",
            }
        )
    return {
        "name": f"mixed_rag_n{num_requests}_s{seed}",
        "description": "Mixed prompt/output lengths with shared system prefixes",
        "requests": requests,
    }


def generate_transfer_heavy(num_requests: int = 36, seed: int = 7) -> dict[str, Any]:
    rng = random.Random(seed)
    requests = []
    t = 0.0
    for i in range(num_requests):
        t += rng.uniform(5.0, 15.0)
        requests.append(
            {
                "id": f"xfer-{i:04d}",
                "arrival_time_ms": round(t, 2),
                "prompt_tokens": rng.randint(32, 96),
                "max_new_tokens": rng.randint(8, 20),
                "prefix_key": None,
                "shared_prefix_tokens": 0,
                "kind": "embedding",
                "payload_transfer_bytes": rng.choice([1024 * 1024, 2 * 1024 * 1024, 4 * 1024 * 1024]),
            }
        )
    return {
        "name": f"transfer_heavy_n{num_requests}_s{seed}",
        "description": "Short compute kernels with heavy host-device payload transfers",
        "requests": requests,
    }


def generate_concurrency_sweep_trace(
    num_requests: int = 60,
    arrival_rate_rps: float = 40.0,
    seed: int = 99,
) -> dict[str, Any]:
    rng = random.Random(seed)
    requests = []
    t = 0.0
    mean_gap_ms = 1000.0 / max(arrival_rate_rps, 1.0)
    for i in range(num_requests):
        t += rng.expovariate(1.0 / mean_gap_ms)
        requests.append(
            {
                "id": f"conc-{i:04d}",
                "arrival_time_ms": round(t, 2),
                "prompt_tokens": rng.choice([96, 128, 256, 512]),
                "max_new_tokens": rng.choice([16, 24, 32, 48]),
                "prefix_key": f"chat_sys_{i % 2}" if i % 3 != 0 else None,
                "shared_prefix_tokens": 64 if i % 3 != 0 else 0,
                "kind": "chat",
            }
        )
    return {
        "name": f"concurrency_{arrival_rate_rps:.0f}rps_n{num_requests}",
        "description": f"Poisson arrival trace at {arrival_rate_rps:.1f} req/s",
        "requests": requests,
    }
