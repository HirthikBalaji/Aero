"""Adaptive performance intelligence learning from historical AERO & AirLLM profiling traces."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class AdaptiveDiagnosis:
    regime: str  # compute_bound | memory_bound | storage_io_bound | transfer_bound | balanced
    prefetch_effective: bool
    prefetch_overlap_ratio: float
    airllm_unsuitable: bool
    conventional_preferred: bool
    observed_io_mbps: float | None = None
    recommended_action: str = ""
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "prefetch_effective": self.prefetch_effective,
            "prefetch_overlap_ratio": round(self.prefetch_overlap_ratio, 3),
            "airllm_unsuitable": self.airllm_unsuitable,
            "conventional_preferred": self.conventional_preferred,
            "observed_io_mbps": round(self.observed_io_mbps, 2) if self.observed_io_mbps else None,
            "recommended_action": self.recommended_action,
            "evidence": self.evidence,
        }


class PerformancePredictor(Protocol):
    """Replaceable predictor interface for future learned ML/statistical backend estimators."""

    def predict(
        self,
        model_name: str,
        device_kind: str,
        history_entries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ...


class HeuristicStatisticalPredictor:
    """Explainable EWMA statistical predictor over prior measured AERO + AirLLM runs."""

    def predict(
        self,
        model_name: str,
        device_kind: str,
        history_entries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        relevant = [
            e
            for e in history_entries
            if e.get("model_name") == model_name and e.get("device_kind") == device_kind
        ]
        if not relevant:
            relevant = [e for e in history_entries if e.get("device_kind") == device_kind]
        if not relevant:
            return {"has_prior": False, "airllm_unsuitable": False}

        airllm_runs = [e for e in relevant if "airllm" in str(e.get("backend", "")) or "layer_stream" in str(e.get("backend", ""))]
        conv_runs = [e for e in relevant if e not in airllm_runs]

        mean_io_mbps = None
        storage_io_bound_count = 0
        if airllm_runs:
            ios = [float(r["storage_io_throughput_mbps"]) for r in airllm_runs if float(r.get("storage_io_throughput_mbps", 0.0)) > 0]
            if ios:
                mean_io_mbps = sum(ios) / len(ios)
            storage_io_bound_count = sum(1 for r in airllm_runs if r.get("regime") == "storage_io_bound")

        airllm_unsuitable = False
        if airllm_runs and conv_runs:
            best_conv_tps = max(float(r.get("tokens_per_sec", 0.0)) for r in conv_runs)
            best_air_tps = max(float(r.get("tokens_per_sec", 0.0)) for r in airllm_runs)
            if best_conv_tps > 0 and best_air_tps > 0 and best_conv_tps > best_air_tps * 3.0 and any(r.get("fits_vram_or_ram", False) for r in conv_runs):
                airllm_unsuitable = True
        elif airllm_runs and storage_io_bound_count >= max(2, len(airllm_runs)):
            # Check if severe storage bottleneck + low throughput suggests quantized conventional offload if fits
            if all(float(r.get("tokens_per_sec", 99.0)) < 1.5 for r in airllm_runs):
                airllm_unsuitable = False  # Still needed if conventional OOMs, Planner checks fits_ram gate

        return {
            "has_prior": True,
            "samples": len(relevant),
            "observed_io_mbps": mean_io_mbps,
            "airllm_unsuitable": airllm_unsuitable,
        }


class AdaptiveOptimizer:
    """Learns from executed profiling records to refine future backend & prefetching decisions."""

    def __init__(
        self,
        history_path: str | Path = ".aero/aaie_history.json",
        predictor: PerformancePredictor | None = None,
    ):
        self.history_path = Path(history_path)
        self.predictor = predictor or HeuristicStatisticalPredictor()

    def _load(self) -> list[dict[str, Any]]:
        if not self.history_path.exists():
            return []
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self, entries: list[dict[str, Any]]) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep bounded rolling history of last 250 runs
        self.history_path.write_text(json.dumps(entries[-250:], indent=2), encoding="utf-8")

    def diagnose_records(self, records: list[dict[str, Any]]) -> AdaptiveDiagnosis:
        if not records:
            return AdaptiveDiagnosis(
                regime="balanced",
                prefetch_effective=False,
                prefetch_overlap_ratio=0.0,
                airllm_unsuitable=False,
                conventional_preferred=False,
                recommended_action="No telemetry records yet.",
            )

        ls_list = [r["layer_streaming"] for r in records if r.get("layer_streaming")]
        n = len(records)
        mean_h2d = sum(r["timings"]["h2d_transfer_ms"] for r in records) / n
        mean_pre = sum(r["timings"]["prefill_compute_ms"] for r in records) / n
        mean_dec = sum(r["timings"]["decode_compute_ms"] for r in records) / n
        mean_d2h = sum(r["timings"]["d2h_transfer_ms"] for r in records) / n
        mean_tot = max(1e-6, sum(r["e2e_latency_ms"] for r in records) / n)

        evidence: list[str] = []
        if ls_list:
            m = len(ls_list)
            disk_ms = sum(float(x.get("disk_to_cpu_transfer_ms", 0.0)) for x in ls_list) / m
            comp_ms = sum(float(x.get("per_layer_compute_ms", 0.0)) * max(1, int(x.get("layers_streamed", 1))) for x in ls_list) / m
            wait_ms = sum(float(x.get("prefetch_wait_ms", 0.0)) for x in ls_list) / m
            over_ms = sum(float(x.get("overlapped_io_ms", 0.0)) for x in ls_list) / m
            io_mbps = sum(float(x.get("storage_io_throughput_mbps", 0.0)) for x in ls_list) / m
            tps = sum(float(x.get("tokens_per_sec", 0.0)) for x in ls_list) / m

            overlap_ratio = min(1.0, over_ms / max(disk_ms, 1e-6)) if disk_ms > 0 else 0.0
            prefetch_eff = overlap_ratio >= 0.25 or (wait_ms < disk_ms * 0.75)

            io_share = wait_ms / max(wait_ms + comp_ms + mean_h2d, 1e-6)
            if io_share >= 0.45:
                regime = "storage_io_bound"
                evidence.append(
                    f"Storage wait consumes {io_share*100:.1f}% of layer pipeline ({wait_ms:.1f}ms wait @ {io_mbps:.1f} MB/s)."
                )
            elif (mean_h2d + mean_d2h) / mean_tot >= 0.25:
                regime = "transfer_bound"
                evidence.append(f"Host-device transfer is {(mean_h2d+mean_d2h)/mean_tot*100:.1f}% of latency.")
            elif comp_ms >= wait_ms * 1.4:
                regime = "compute_bound" if mean_pre > mean_dec else "memory_bound"
                evidence.append(f"Compute dominates over storage read ({comp_ms:.1f}ms vs {wait_ms:.1f}ms I/O).")
            else:
                regime = "balanced"
                evidence.append(f"Storage I/O ({wait_ms:.1f}ms) and compute ({comp_ms:.1f}ms) are balanced.")

            unsuitable = (regime == "storage_io_bound" and not prefetch_eff and tps < 2.0)
            action = (
                "Prefer quantized conventional execution or enable 4-bit compression / adaptive prefetching"
                if regime == "storage_io_bound"
                else ("Keep adaptive prefetching active" if prefetch_eff else "Consider conventional GPU/CPU if model fits")
            )
            return AdaptiveDiagnosis(
                regime=regime,
                prefetch_effective=prefetch_eff,
                prefetch_overlap_ratio=overlap_ratio,
                airllm_unsuitable=unsuitable,
                conventional_preferred=unsuitable,
                observed_io_mbps=io_mbps if io_mbps > 0 else None,
                recommended_action=action,
                evidence=evidence,
            )

        # Conventional non-AirLLM run classification
        if (mean_h2d + mean_d2h) / mean_tot >= 0.20:
            regime = "transfer_bound"
            evidence.append(f"PCIe/fabric transfers take {(mean_h2d+mean_d2h)/mean_tot*100:.1f}% of wall time.")
        elif mean_dec > mean_pre * 1.5:
            regime = "memory_bound"
            evidence.append(f"Decode memory-bandwidth streaming ({mean_dec:.1f}ms) dominates prefill ({mean_pre:.1f}ms).")
        else:
            regime = "compute_bound"
            evidence.append(f"Prefill/kernel compute ({mean_pre + mean_dec:.1f}ms) dominates execution.")
        return AdaptiveDiagnosis(
            regime=regime,
            prefetch_effective=False,
            prefetch_overlap_ratio=0.0,
            airllm_unsuitable=False,
            conventional_preferred=True,
            recommended_action="Conventional AERO backend performing within expected regime.",
            evidence=evidence,
        )

    def record_run(
        self,
        model_name: str,
        device_kind: str,
        backend: str,
        records: list[dict[str, Any]],
        fits_vram_or_ram: bool = True,
    ) -> AdaptiveDiagnosis:
        diag = self.diagnose_records(records)
        if not records:
            return diag
        mean_lat = sum(r["e2e_latency_ms"] for r in records) / len(records)
        total_tok = sum(r["generated_tokens"] for r in records)
        tps = total_tok / max((sum(r["e2e_latency_ms"] - r["timings"]["queue_wait_ms"] for r in records)) / 1000.0, 1e-6)
        entry = {
            "timestamp": time.time(),
            "model_name": model_name,
            "device_kind": device_kind,
            "backend": backend,
            "regime": diag.regime,
            "prefetch_effective": diag.prefetch_effective,
            "storage_io_throughput_mbps": diag.observed_io_mbps or 0.0,
            "mean_latency_ms": round(mean_lat, 2),
            "tokens_per_sec": round(tps, 2),
            "fits_vram_or_ram": fits_vram_or_ram,
        }
        entries = self._load()
        entries.append(entry)
        self._save(entries)
        return diag

    def query_prior(self, model_name: str, device_kind: str) -> dict[str, Any]:
        return self.predictor.predict(model_name, device_kind, self._load())
