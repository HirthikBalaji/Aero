"""Statistical analysis utilities for reproducible MLSys benchmarking."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats


def summarize_ci95(values: list[float]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0, "n": 0}
    mean = float(np.mean(arr))
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci95_low": mean, "ci95_high": mean, "n": 1}
    std = float(np.std(arr, ddof=1))
    sem = std / np.sqrt(n)
    margin = float(stats.t.ppf(0.975, df=n - 1) * sem)
    return {
        "mean": mean,
        "std": std,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
        "n": n,
    }


def paired_ttest_pvalue(a: list[float], b: list[float]) -> float:
    if len(a) < 2 or len(a) != len(b):
        return 1.0
    _, p = stats.ttest_rel(a, b)
    if np.isnan(p):
        return 1.0
    return float(p)
