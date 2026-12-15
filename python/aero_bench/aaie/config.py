"""Configuration schema for AERO AirLLM Intelligence Engine (AAIE)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class AirLLMConfig:
    """Configuration for AAIE layer-wise planning, caching, streaming, and fallback."""

    enabled: bool = False
    execution_mode: str = "auto"  # auto | force_airllm | disabled
    memory_budget: str | float | int = "auto"
    prefetching: bool = True
    prefetch_strategy: str = "adaptive"  # adaptive | sequential | bounded_queue
    prefetch_queue_size: int = 1
    cache_enabled: bool = True
    profiling: bool = True
    max_concurrent_models: int = 1
    storage_cache_directory: str | None = None
    fallback_enabled: bool = True
    compression: str | None = None  # None | "4bit" | "8bit"
    delete_original: bool = False
    clean_memory_per_layer: bool = True
    max_seq_len: int = 512
    kv_cache_budget_ratio: float = 0.25
    history_path: str = ".aero/aaie_history.json"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "AirLLMConfig":
        if not raw:
            return cls()
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        for k, v in raw.items():
            if k in known:
                kwargs[k] = v
            else:
                extra[k] = v
        cfg = cls(**kwargs, extra=extra)
        cfg.normalize()
        return cfg

    def normalize(self) -> None:
        self.execution_mode = str(self.execution_mode or "auto").lower()
        if self.execution_mode not in ("auto", "force_airllm", "disabled"):
            self.execution_mode = "auto"
        self.prefetch_strategy = str(self.prefetch_strategy or "adaptive").lower()
        if self.prefetch_strategy not in ("adaptive", "sequential", "bounded_queue"):
            self.prefetch_strategy = "adaptive"
        self.prefetch_queue_size = max(1, min(4, int(self.prefetch_queue_size)))
        self.max_concurrent_models = max(1, int(self.max_concurrent_models))
        if self.compression is not None:
            comp = str(self.compression).lower().strip()
            self.compression = comp if comp in ("4bit", "8bit") else None
        self.max_seq_len = max(64, int(self.max_seq_len))
        if self.enabled is False and self.execution_mode == "force_airllm":
            self.enabled = True

    def resolved_cache_dir(self) -> Path:
        if self.storage_cache_directory:
            return Path(self.storage_cache_directory).expanduser()
        return Path.home() / ".cache" / "aero" / "airllm_shards"

    def resolve_memory_budget_mb(self, total_vram_mb: float, available_ram_mb: float, has_gpu: bool) -> float:
        """Resolves `"auto"`, fraction (`0 < x <= 1`), or explicit MB string into MB."""
        raw = self.memory_budget
        base = total_vram_mb if (has_gpu and total_vram_mb > 0.0) else available_ram_mb
        if isinstance(raw, (int, float)):
            val = float(raw)
            return base * val if 0.0 < val <= 1.0 else max(256.0, val)
        s = str(raw).strip().lower()
        if s in ("", "auto"):
            # Keep safe 78% ceiling so activations, KV cache, and allocator headroom never OOM
            return max(256.0, base * 0.78)
        try:
            if s.endswith("gb"):
                return max(256.0, float(s[:-2]) * 1024.0)
            if s.endswith("mb"):
                return max(256.0, float(s[:-2]))
            num = float(s)
            return base * num if 0.0 < num <= 1.0 else max(256.0, num)
        except ValueError:
            return max(256.0, base * 0.78)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "execution_mode": self.execution_mode,
            "memory_budget": self.memory_budget,
            "prefetching": self.prefetching,
            "prefetch_strategy": self.prefetch_strategy,
            "prefetch_queue_size": self.prefetch_queue_size,
            "cache_enabled": self.cache_enabled,
            "profiling": self.profiling,
            "max_concurrent_models": self.max_concurrent_models,
            "storage_cache_directory": str(self.resolved_cache_dir()),
            "fallback_enabled": self.fallback_enabled,
            "compression": self.compression,
            "delete_original": self.delete_original,
            "clean_memory_per_layer": self.clean_memory_per_layer,
            "max_seq_len": self.max_seq_len,
        }
