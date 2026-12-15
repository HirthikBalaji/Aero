"""Unified AERO AirLLM Intelligence Engine (AAIE) facade."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .analyzer import ModelAnalysis, ModelAnalyzer
from .config import AirLLMConfig
from .hardware import HardwareCapabilityDetector, HardwareSnapshot
from .memory import CacheManager, MemoryEstimator, MemoryMonitor
from .optimizer import AdaptiveOptimizer
from .planner import ExecutionDecision, ExecutionPlanner
from .profiler import AirLLMPerformanceProfiler
from .streaming import LayerStreamingCoordinator


class AirLLMIntelligenceEngine:
    """High-level orchestrator exposing all AAIE subsystems cleanly and keeping AirLLM optional."""

    def __init__(self, config: AirLLMConfig | dict[str, Any] | None = None):
        self.config = config if isinstance(config, AirLLMConfig) else AirLLMConfig.from_dict(config)
        self.config.normalize()

        self.detector = HardwareCapabilityDetector()
        self.analyzer = ModelAnalyzer()
        self.memory_estimator = MemoryEstimator()
        self.planner = ExecutionPlanner(estimator=self.memory_estimator)
        self.cache_manager = CacheManager(self.config)
        self.memory_monitor = MemoryMonitor(device_kind="cpu")
        self.coordinator = LayerStreamingCoordinator(
            cfg=self.config,
            memory_monitor=self.memory_monitor,
            cache_manager=self.cache_manager,
        )
        self.profiler = AirLLMPerformanceProfiler()
        self.optimizer = AdaptiveOptimizer(history_path=self.config.history_path)

    def inspect_hardware(
        self,
        hardware_hint: dict[str, Any] | None = None,
        run_storage_probe: bool = False,
    ) -> HardwareSnapshot:
        snap = self.detector.detect(
            hardware_hint=hardware_hint,
            cache_dir=self.config.resolved_cache_dir(),
            run_storage_probe=run_storage_probe,
        )
        self.memory_monitor.device_kind = snap.device_kind
        self.memory_monitor.memory_budget_mb = self.config.resolve_memory_budget_mb(
            snap.total_vram_mb, snap.available_ram_mb, snap.gpu_available
        )
        return snap

    def plan_execution(
        self,
        model_desc: dict[str, Any] | None = None,
        model_spec: str | None = None,
        hardware_hint: dict[str, Any] | None = None,
        batch_size: int = 1,
        prompt_tokens: int = 128,
        expected_output_tokens: int = 64,
        sla_max_p95_ms: float | None = None,
        run_storage_probe: bool = False,
    ) -> tuple[ExecutionDecision, HardwareSnapshot, ModelAnalysis]:
        hw = self.inspect_hardware(hardware_hint=hardware_hint, run_storage_probe=run_storage_probe)
        model = self.analyzer.analyze(model_desc=model_desc, model_spec=model_spec, os_name=hw.os_name)
        prior = self.optimizer.query_prior(model.name, hw.device_kind)
        decision = self.planner.plan(
            model=model,
            hw=hw,
            cfg=self.config,
            batch_size=batch_size,
            prompt_tokens=prompt_tokens,
            expected_output_tokens=expected_output_tokens,
            sla_max_p95_ms=sla_max_p95_ms,
            history_bias=prior,
        )
        return decision, hw, model

    def execute_upstream(
        self,
        model_spec: str,
        prompts: list[str],
        batch: list[dict[str, Any]],
        queue_waits_ms: list[float],
        cache_hits: list[int],
        model_analysis: ModelAnalysis,
        hw: HardwareSnapshot,
        fallback_triggered: bool = False,
    ) -> list[dict[str, Any]]:
        max_new = max((int(r.get("max_new_tokens", 16)) for r in batch), default=16)
        raw_exec = self.coordinator.run_upstream_airllm(
            model_id_or_path=model_spec,
            prompts=prompts,
            max_new_tokens=max_new,
            device="cuda:0" if hw.device_kind == "cuda" else hw.device_kind,
        )
        records = self.profiler.build_request_records(
            batch=batch,
            queue_waits_ms=queue_waits_ms,
            cache_hits=cache_hits,
            model=model_analysis,
            raw_exec=raw_exec,
            prefetch_strategy=self.config.prefetch_strategy,
            fallback_triggered=fallback_triggered,
        )
        self.optimizer.record_run(
            model_name=model_analysis.name,
            device_kind=hw.device_kind,
            backend="airllm",
            records=records,
            fits_vram_or_ram=False,
        )
        return records

    def doctor_summary(self, hardware_hint: dict[str, Any] | None = None) -> str:
        hw = self.inspect_hardware(hardware_hint=hardware_hint, run_storage_probe=False)
        st = hw.airllm_status
        compat = st.device_compatibility.get(hw.device_kind, {})
        return (
            f"torch={st.torch_version} | device={hw.device_kind} ({hw.device_name}) | "
            f"airllm_installed={st.installed} (v={st.version or 'none'}) | "
            f"compression_bnb={st.compression_4bit_8bit_supported} | "
            f"device_supported={compat.get('supported', False)} | "
            f"storage_free={hw.storage.available_disk_mb:.0f}MB @ {hw.storage.read_throughput_mbps:.0f}MB/s"
        )
