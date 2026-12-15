"""Explainable multi-factor execution planner for AAIE + conventional AERO backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .analyzer import ModelAnalysis
from .config import AirLLMConfig
from .hardware import HardwareSnapshot
from .memory import MemoryEstimate, MemoryEstimator


@dataclass
class ExecutionDecision:
    selected_backend: str
    reason: str
    memory_strategy: str
    prefetch_enabled: bool
    prefetch_strategy: str
    estimated_storage_requirement: str
    estimated_peak_memory: str
    estimated_storage_requirement_mb: float
    estimated_peak_vram_mb: float
    estimated_peak_ram_mb: float
    estimated_ttft_ms: float
    estimated_tokens_per_sec: float
    confidence: str  # "measured" | "mixed_measured_and_estimated" | "estimated"
    fallback_from_airllm: bool = False
    warnings: list[str] = field(default_factory=list)
    provenance: dict[str, str] = field(default_factory=dict)
    memory_breakdown: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_backend": self.selected_backend,
            "reason": self.reason,
            "memory_strategy": self.memory_strategy,
            "prefetch_enabled": self.prefetch_enabled,
            "prefetch_strategy": self.prefetch_strategy,
            "estimated_storage_requirement": self.estimated_storage_requirement,
            "estimated_peak_memory": self.estimated_peak_memory,
            "estimated_storage_requirement_mb": round(self.estimated_storage_requirement_mb, 2),
            "estimated_peak_vram_mb": round(self.estimated_peak_vram_mb, 2),
            "estimated_peak_ram_mb": round(self.estimated_peak_ram_mb, 2),
            "estimated_ttft_ms": round(self.estimated_ttft_ms, 2),
            "estimated_tokens_per_sec": round(self.estimated_tokens_per_sec, 2),
            "confidence": self.confidence,
            "fallback_from_airllm": self.fallback_from_airllm,
            "warnings": self.warnings,
            "provenance": self.provenance,
            "memory_breakdown": self.memory_breakdown,
        }


class ExecutionPlanner:
    """Evaluates resource measurements, model geometry, storage speed, and historical priors
    to choose between Conventional GPU, Conventional CPU, AirLLM layer-wise streaming,
    or existing AERO backends (`ollama`, `onnxruntime`, `pytorch_*`).
    """

    def __init__(self, estimator: MemoryEstimator | None = None):
        self.estimator = estimator or MemoryEstimator()

    def _conventional_backend_for(
        self,
        model: ModelAnalysis,
        hw: HardwareSnapshot,
        prompt_tokens: int,
        expected_out: int,
    ) -> str:
        if model.format == "onnx":
            return "onnxruntime"
        if model.format == "gguf" and model.has_ollama_tag:
            return "ollama"
        if hw.gpu_available:
            if hw.device_kind == "cuda":
                # Tiny prompts (<48 tok) with tiny weights on PCIe GPUs can be transfer-bound -> CPU
                if not hw.unified_memory and model.weight_size_mb < 180.0 and prompt_tokens < 48 and expected_out <= 8:
                    return "pytorch_cpu"
                return "pytorch_cuda"
            if hw.device_kind == "xpu":
                if model.weight_size_mb < 160.0 and prompt_tokens < 40 and expected_out <= 4:
                    return "pytorch_cpu"
                return "pytorch_xpu"
        return "pytorch_cpu"

    def _check_airllm_compatibility(
        self,
        model: ModelAnalysis,
        hw: HardwareSnapshot,
        cfg: AirLLMConfig,
    ) -> tuple[bool, list[str]]:
        warnings: list[str] = []
        status = hw.airllm_status
        if not status.installed:
            warnings.append("Upstream `airllm` package is not installed in the active Python environment.")

        if not model.airllm_supported:
            warnings.append(f"Model architecture/format mismatch: {model.airllm_notes}")

        dev_compat = status.device_compatibility.get(hw.device_kind, {})
        if dev_compat and not dev_compat.get("hardware_capable", False):
            warnings.append(f"Hardware device `{hw.device_kind}` is not AirLLM-capable: {dev_compat.get('notes', '')}")

        for w in dev_compat.get("warnings", []):
            warnings.append(w)

        if cfg.compression and not status.compression_4bit_8bit_supported:
            warnings.append(
                f"AirLLM shard compression (`{cfg.compression}`) requires NVIDIA CUDA + `bitsandbytes`, unavailable on `{hw.device_kind}`."
            )

        # Compatibility for running AirLLM (hardware + architecture; package absence triggers fallback unless offline test/mock)
        arch_ok = model.airllm_supported
        hw_ok = bool(dev_compat.get("hardware_capable", True))
        if cfg.compression and hw.device_kind != "cuda":
            hw_ok = False
        return (arch_ok and hw_ok and status.installed), warnings

    def plan(
        self,
        model: ModelAnalysis,
        hw: HardwareSnapshot,
        cfg: AirLLMConfig,
        batch_size: int = 1,
        prompt_tokens: int = 128,
        expected_output_tokens: int = 64,
        sla_max_p95_ms: float | None = None,
        history_bias: dict[str, Any] | None = None,
    ) -> ExecutionDecision:
        cfg.normalize()
        est: MemoryEstimate = self.estimator.estimate(
            model=model,
            hw=hw,
            cfg=cfg,
            batch_size=batch_size,
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            prefetch_depth=cfg.prefetch_queue_size if cfg.prefetching else 0,
        )
        budget_mb = cfg.resolve_memory_budget_mb(hw.total_vram_mb, hw.available_ram_mb, hw.gpu_available)
        conv_backend = self._conventional_backend_for(model, hw, prompt_tokens, expected_output_tokens)
        airllm_ready, warnings = self._check_airllm_compatibility(model, hw, cfg)

        # Storage capacity check for disk shards
        storage_avail_mb = hw.storage.available_disk_mb
        storage_ok = storage_avail_mb <= 0.0 or storage_avail_mb >= est.estimated_storage_requirement_mb * 1.05
        if cfg.enabled and not storage_ok:
            warnings.append(
                f"Insufficient storage space: need {est.estimated_storage_requirement_mb:.0f} MB shards, only {storage_avail_mb:.0f} MB free."
            )

        # Estimate AirLLM throughput vs conventional latency
        io_mbps = max(50.0, float((history_bias or {}).get("observed_io_mbps") or hw.storage.read_throughput_mbps or 1200.0))
        effective_layer_mb = est.single_layer_mb * (0.2813 if cfg.compression == "4bit" else (0.50 if cfg.compression == "8bit" else 1.0))
        overlap = 0.65 if (cfg.prefetching and cfg.compression is None) else 0.0
        io_wait_per_layer_ms = ((effective_layer_mb / io_mbps) * 1000.0) * (1.0 - overlap)
        compute_per_layer_ms = max(0.35, (2.0 * (model.parameter_count_millions * 1e6 / max(1, model.num_layers)) * 1e-9) * (0.04 if hw.gpu_available else 0.8))
        per_tok_airllm_ms = max(1.0, model.num_layers * max(io_wait_per_layer_ms, compute_per_layer_ms))
        est_airllm_tps = 1000.0 / per_tok_airllm_ms
        est_airllm_ttft_ms = per_tok_airllm_ms * max(1.0, prompt_tokens / 64.0)

        # Conventional TPS estimate
        conv_bw_gbps = (38.0 if hw.unified_memory else 500.0) if hw.gpu_available else 60.0
        if hw.device_kind == "cuda":
            conv_bw_gbps = 900.0
        per_tok_conv_ms = max(1.5, ((model.weight_size_mb / 1024.0) / conv_bw_gbps) * 1000.0 + 1.2)
        est_conv_tps = min(400.0, 1000.0 / per_tok_conv_ms)
        est_conv_ttft_ms = per_tok_conv_ms * max(1.0, prompt_tokens / 128.0)

        prefetch_eff = bool(cfg.prefetching and cfg.compression is None)
        if cfg.compression is not None and cfg.prefetching:
            warnings.append("Upstream AirLLM disables layer prefetching automatically when `compression` is enabled.")

        # Decision logic
        gpu_vram_fits = hw.gpu_available and est.estimated_peak_vram_conventional_mb <= (hw.free_vram_mb if hw.free_vram_mb > 0 else hw.total_vram_mb) * 0.90
        ram_fits = est.estimated_peak_vram_conventional_mb <= hw.available_ram_mb * 0.85
        needs_offload = not gpu_vram_fits

        selected = conv_backend
        mem_strategy = "gpu_resident" if gpu_vram_fits else ("unified_or_ram_resident" if ram_fits else "hybrid_offload")
        reason = ""
        fallback = False
        chosen_peak_vram = min(hw.total_vram_mb, est.estimated_peak_vram_conventional_mb) if gpu_vram_fits else (est.estimated_peak_vram_airllm_mb if selected == "airllm" else min(hw.total_vram_mb, est.estimated_peak_vram_conventional_mb * 0.7))
        chosen_peak_ram = est.estimated_peak_ram_airllm_mb
        est_tps = est_conv_tps
        est_ttft = est_conv_ttft_ms

        hist_penalizes_airllm = bool((history_bias or {}).get("airllm_unsuitable", False))

        if cfg.execution_mode == "disabled" or not cfg.enabled:
            selected = conv_backend
            reason = f"AirLLM disabled (`enabled={cfg.enabled}`, `execution_mode={cfg.execution_mode}`); selected optimal AERO backend `{conv_backend}`."
            chosen_peak_vram = est.estimated_peak_vram_conventional_mb if hw.gpu_available else 0.0
            chosen_peak_ram = est.total_weight_mb * 0.25 + est.kv_cache_mb + est.activation_memory_mb
        elif cfg.execution_mode == "force_airllm":
            if airllm_ready and storage_ok:
                selected = "airllm"
                mem_strategy = "layer_wise_streaming"
                chosen_peak_vram = est.estimated_peak_vram_airllm_mb if hw.gpu_available else 0.0
                chosen_peak_ram = est.estimated_peak_ram_airllm_mb
                est_tps = est_airllm_tps
                est_ttft = est_airllm_ttft_ms
                reason = "Explicitly forced AirLLM execution mode (`execution_mode=force_airllm`) on verified compatible hardware & storage."
            elif cfg.fallback_enabled:
                selected = conv_backend
                fallback = True
                reason = f"AirLLM forced mode could not activate safely ({'; '.join(warnings[:2])}); fell back to `{conv_backend}`."
                chosen_peak_vram = min(hw.total_vram_mb, est.estimated_peak_vram_conventional_mb) if hw.gpu_available else 0.0
                chosen_peak_ram = min(hw.available_ram_mb, est.total_weight_mb + est.kv_cache_mb)
            else:
                raise RuntimeError(f"AirLLM forced mode failed and `fallback_enabled=false`: {warnings}")
        else:
            # Auto intelligent decision
            if gpu_vram_fits:
                selected = conv_backend
                mem_strategy = "gpu_resident_kv_cache"
                chosen_peak_vram = est.estimated_peak_vram_conventional_mb
                chosen_peak_ram = est.kv_cache_mb * 0.2 + 320.0
                reason = (
                    f"Conventional `{conv_backend}` chosen: full estimated memory "
                    f"({est.estimated_peak_vram_conventional_mb:.0f} MB) fits comfortably inside available VRAM "
                    f"({hw.free_vram_mb or hw.total_vram_mb:.0f} MB), avoiding slow disk shard streaming."
                )
            elif hw.unified_memory and ram_fits:
                selected = conv_backend
                mem_strategy = "uma_shared_memory_resident"
                chosen_peak_vram = min(hw.total_vram_mb, est.estimated_peak_vram_conventional_mb)
                chosen_peak_ram = est.estimated_peak_vram_conventional_mb
                reason = (
                    f"Conventional `{conv_backend}` chosen over AirLLM: `{hw.device_name}` uses Unified Memory Architecture (UMA) "
                    f"and model ({est.estimated_peak_vram_conventional_mb:.0f} MB) fits system RAM ({hw.available_ram_mb:.0f} MB); "
                    "disk-streaming shards would add disk I/O without saving physical memory."
                )
            elif needs_offload and hist_penalizes_airllm and ram_fits:
                selected = conv_backend
                mem_strategy = "hybrid_or_ram_offload"
                chosen_peak_vram = budget_mb
                chosen_peak_ram = est.estimated_peak_vram_conventional_mb
                reason = f"AdaptiveOptimizer history marks AirLLM storage-I/O-bound for `{model.name}` vs conventional `{conv_backend}`."
            elif needs_offload and airllm_ready and storage_ok:
                if est.estimated_peak_vram_airllm_mb <= budget_mb * 1.15:
                    if sla_max_p95_ms and est_airllm_ttft_ms > sla_max_p95_ms * 1.5 and ram_fits and model.format == "gguf":
                        selected = "ollama"
                        mem_strategy = "mmap_hybrid_offload"
                        reason = f"Model exceeds VRAM but GGUF fits system RAM cleanly within strict {sla_max_p95_ms:.0f}ms SLA."
                    else:
                        selected = "airllm"
                        mem_strategy = "layer_wise_streaming"
                        chosen_peak_vram = est.estimated_peak_vram_airllm_mb if hw.gpu_available else 0.0
                        chosen_peak_ram = est.estimated_peak_ram_airllm_mb
                        est_tps = est_airllm_tps
                        est_ttft = est_airllm_ttft_ms
                        reason = (
                            f"Estimated conventional memory ({est.estimated_peak_vram_conventional_mb:.0f} MB) exceeds "
                            f"available accelerator memory ({hw.free_vram_mb or hw.total_vram_mb:.0f} MB), while layer-wise "
                            f"streaming fits within budget ({est.estimated_peak_vram_airllm_mb:.0f} MB <= {budget_mb:.0f} MB) "
                            f"with {storage_avail_mb:.0f} MB free disk."
                        )
                else:
                    selected = conv_backend
                    fallback = True
                    warnings.append(
                        f"Even single-layer AirLLM peak VRAM ({est.estimated_peak_vram_airllm_mb:.0f} MB) exceeds budget ({budget_mb:.0f} MB)."
                    )
                    reason = f"Single-layer footprint + KV/activations exceeds memory budget; selected fallback `{conv_backend}`."
            else:
                selected = conv_backend
                if needs_offload:
                    fallback = True
                    reason = (
                        f"Model exceeds accelerator VRAM ({est.estimated_peak_vram_conventional_mb:.0f} MB > "
                        f"{hw.free_vram_mb or hw.total_vram_mb:.0f} MB), but AirLLM is unavailable/incompatible "
                        f"({warnings[0] if warnings else 'constraints not met'}); fell back to `{conv_backend}`."
                    )
                else:
                    reason = f"Selected `{conv_backend}` based on model format `{model.format}` and hardware profile."

        measured_bits = [k for k, v in hw.provenance.items() if "measured" in v]
        est_bits = [k for k, v in est.provenance.items() if v == "estimated"]
        confidence = "measured" if not est_bits else ("mixed_measured_and_estimated" if measured_bits else "estimated")

        provenance = {
            "ram_available": hw.provenance.get("ram", "measured"),
            "vram_available": hw.provenance.get("vram", "estimated"),
            "storage_throughput": hw.provenance.get("storage_throughput", "estimated"),
            "model_weights": model.provenance.get("weight_size_mb", "estimated"),
            "estimated_peak_memory": "estimated",
            "estimated_storage_requirement": "estimated",
        }

        peak_str = f"{chosen_peak_vram:.1f} MB VRAM / {chosen_peak_ram:.1f} MB RAM" if hw.gpu_available else f"{chosen_peak_ram:.1f} MB RAM"
        stor_str = f"{est.estimated_storage_requirement_mb:.1f} MB ({'compressed ' + cfg.compression if cfg.compression else 'uncompressed'})"

        return ExecutionDecision(
            selected_backend=selected,
            reason=reason,
            memory_strategy=mem_strategy,
            prefetch_enabled=prefetch_eff if selected == "airllm" else False,
            prefetch_strategy=cfg.prefetch_strategy if (selected == "airllm" and prefetch_eff) else "none",
            estimated_storage_requirement=stor_str,
            estimated_peak_memory=peak_str,
            estimated_storage_requirement_mb=est.estimated_storage_requirement_mb,
            estimated_peak_vram_mb=chosen_peak_vram,
            estimated_peak_ram_mb=chosen_peak_ram,
            estimated_ttft_ms=est_ttft,
            estimated_tokens_per_sec=est_tps,
            confidence=confidence,
            fallback_from_airllm=fallback,
            warnings=warnings,
            provenance=provenance,
            memory_breakdown=est.to_dict(),
        )
