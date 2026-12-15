"""Intelligent memory estimation, monitoring, residency tracking, and shard cache management."""

from __future__ import annotations

import ctypes
import gc
import json
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil

from .analyzer import ModelAnalysis
from .config import AirLLMConfig
from .hardware import HardwareSnapshot


@dataclass
class MemoryEstimate:
    """Comprehensive memory and disk footprint estimate for conventional vs layer-wise execution."""

    total_weight_mb: float
    single_layer_mb: float
    resident_modules_mb: float
    activation_memory_mb: float
    kv_cache_mb: float
    prefetch_buffer_mb: float
    runtime_overhead_mb: float
    estimated_peak_vram_conventional_mb: float
    estimated_peak_vram_airllm_mb: float
    estimated_peak_ram_airllm_mb: float
    estimated_storage_requirement_mb: float
    provenance: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_weight_mb": round(self.total_weight_mb, 2),
            "single_layer_mb": round(self.single_layer_mb, 2),
            "resident_modules_mb": round(self.resident_modules_mb, 2),
            "activation_memory_mb": round(self.activation_memory_mb, 2),
            "kv_cache_mb": round(self.kv_cache_mb, 2),
            "prefetch_buffer_mb": round(self.prefetch_buffer_mb, 2),
            "runtime_overhead_mb": round(self.runtime_overhead_mb, 2),
            "estimated_peak_vram_conventional_mb": round(self.estimated_peak_vram_conventional_mb, 2),
            "estimated_peak_vram_airllm_mb": round(self.estimated_peak_vram_airllm_mb, 2),
            "estimated_peak_ram_airllm_mb": round(self.estimated_peak_ram_airllm_mb, 2),
            "estimated_storage_requirement_mb": round(self.estimated_storage_requirement_mb, 2),
            "provenance": self.provenance,
        }


class MemoryEstimator:
    """Estimates weights, activations, KV cache, prefetch staging, runtime overhead, and shard disk needs."""

    def estimate(
        self,
        model: ModelAnalysis,
        hw: HardwareSnapshot,
        cfg: AirLLMConfig,
        batch_size: int = 1,
        prompt_tokens: int = 128,
        expected_output_tokens: int = 64,
        prefetch_depth: int = 1,
    ) -> MemoryEstimate:
        b = max(1, batch_size)
        seq_total = max(1, prompt_tokens + expected_output_tokens)
        L = max(1, model.num_layers)
        H = max(128, model.hidden_dim)

        # Effective shard factor for compression
        comp_factor = 1.0
        if cfg.compression == "4bit":
            comp_factor = 0.2813  # Verified from upstream lyogavin/airllm/utils.py:486
        elif cfg.compression == "8bit":
            comp_factor = 0.50

        weight_mb = max(1.0, model.weight_size_mb)
        vocab_embed_mb = (model.vocab_size * H * model.bytes_per_param * (1 if model.tie_word_embeddings else 2)) / (1024.0 * 1024.0)
        vocab_embed_mb = min(vocab_embed_mb, weight_mb * 0.35)
        decoder_total_mb = max(1.0, weight_mb - vocab_embed_mb)
        raw_single_layer_mb = decoder_total_mb / L
        # For sparse MoE, per-expert streaming materializes active experts instead of all experts
        if model.is_moe and model.num_experts > 1 and cfg.compression is None:
            single_layer_mb = raw_single_layer_mb * (max(1, model.active_experts) / model.num_experts) * 1.15
        else:
            single_layer_mb = raw_single_layer_mb

        # Account for tied embeddings + rotary inv_freq + vision/norm resident buffers
        resident_mb = vocab_embed_mb * (1.0 if model.tie_word_embeddings else 0.5) + 32.0

        # Peak activation + attention scratch workspace (prefill seq * hidden * ~14 bytes FP16 workspace)
        activation_mb = (b * seq_total * H * 16.0) / (1024.0 * 1024.0) + max(32.0, (b * max(1, prompt_tokens) * model.num_heads * 4.0) / 1024.0)

        # KV cache in runtime dtype (2 * layers * kv_heads * head_dim * dtype_bytes * batch * seq)
        head_dim = H / max(1, model.num_heads)
        kv_dtype_bytes = 4.0 if "32" in model.precision else 2.0
        kv_bytes_per_tok = 2.0 * L * max(1, model.num_kv_heads) * head_dim * kv_dtype_bytes
        kv_cache_mb = (kv_bytes_per_tok * b * seq_total) / (1024.0 * 1024.0)

        # PyTorch CUDA / XPU context, allocator fragmentation margin, and kernels workspace
        runtime_overhead_mb = 420.0 if hw.gpu_available and not hw.unified_memory else (180.0 if hw.gpu_available else 120.0)

        # Even with AirLLM streaming, 1-2 active layers + decompressed buffers + KV + activations + overhead live on GPU!
        prefetch_slots = max(0, prefetch_depth) if cfg.prefetching and cfg.compression is None else 0
        prefetch_buffer_mb = min(single_layer_mb * max(1, prefetch_slots), 2048.0 * max(1, prefetch_slots)) if prefetch_slots > 0 else 0.0

        peak_vram_conv_mb = weight_mb + kv_cache_mb + activation_mb + runtime_overhead_mb
        # Active layer + safety multiplier (1.5x during shard swap/decompression) + resident + KV + activations + runtime
        peak_vram_airllm_mb = (single_layer_mb * 1.5) + resident_mb + kv_cache_mb + activation_mb + runtime_overhead_mb
        peak_ram_airllm_mb = prefetch_buffer_mb + single_layer_mb + 450.0 + (0.0 if hw.gpu_available else kv_cache_mb + activation_mb)

        # Disk requirement: split shards + original checkpoint unless delete_original=True
        shard_size_mb = weight_mb * comp_factor
        storage_req_mb = shard_size_mb if cfg.delete_original else (weight_mb + shard_size_mb)

        return MemoryEstimate(
            total_weight_mb=weight_mb,
            single_layer_mb=single_layer_mb,
            resident_modules_mb=resident_mb,
            activation_memory_mb=activation_mb,
            kv_cache_mb=kv_cache_mb,
            prefetch_buffer_mb=prefetch_buffer_mb,
            runtime_overhead_mb=runtime_overhead_mb,
            estimated_peak_vram_conventional_mb=peak_vram_conv_mb,
            estimated_peak_vram_airllm_mb=peak_vram_airllm_mb,
            estimated_peak_ram_airllm_mb=peak_ram_airllm_mb,
            estimated_storage_requirement_mb=storage_req_mb,
            provenance={
                "total_weight_mb": model.provenance.get("weight_size_mb", "estimated"),
                "single_layer_mb": "estimated",
                "activation_memory_mb": "estimated",
                "kv_cache_mb": "estimated",
                "estimated_peak_vram_airllm_mb": "estimated",
                "estimated_storage_requirement_mb": "estimated",
            },
        )


def clean_device_memory(device_kind: str = "cpu") -> None:
    """Safely collects Python garbage and flushes CUDA or XPU allocator caches without failing on CPU."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    try:
        import torch

        if device_kind == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif device_kind == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
    except Exception:
        pass


class MemoryMonitor:
    """Tracks host RAM, GPU VRAM, fragmentation, and layer residency states safely."""

    def __init__(self, device_kind: str = "cpu", memory_budget_mb: float | None = None):
        self.device_kind = device_kind
        self.memory_budget_mb = memory_budget_mb
        self._lock = threading.Lock()
        self.residency: dict[str, str] = {}
        self.peak_ram_mb: float = 0.0
        self.peak_vram_mb: float = 0.0

    def sample(self) -> dict[str, Any]:
        proc = psutil.Process()
        proc_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
        vm = psutil.virtual_memory()
        avail_ram_mb = vm.available / (1024.0 * 1024.0)
        ram_util_pct = float(vm.percent)

        gpu_alloc_mb = 0.0
        gpu_reserved_mb = 0.0
        gpu_free_mb = 0.0
        frag_mb = 0.0
        try:
            import torch

            if self.device_kind == "cuda" and torch.cuda.is_available():
                gpu_alloc_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)
                gpu_reserved_mb = torch.cuda.memory_reserved(0) / (1024.0 * 1024.0)
                frag_mb = max(0.0, gpu_reserved_mb - gpu_alloc_mb)
                gpu_free_mb = torch.cuda.mem_get_info(0)[0] / (1024.0 * 1024.0)
                max_alloc = torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
                self.peak_vram_mb = max(self.peak_vram_mb, max_alloc, gpu_alloc_mb)
            elif self.device_kind == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
                gpu_alloc_mb = torch.xpu.memory_allocated(0) / (1024.0 * 1024.0)
                gpu_reserved_mb = getattr(torch.xpu, "memory_reserved", lambda _: 0)(0) / (1024.0 * 1024.0)
                frag_mb = max(0.0, gpu_reserved_mb - gpu_alloc_mb)
                self.peak_vram_mb = max(self.peak_vram_mb, getattr(torch.xpu, "max_memory_allocated", lambda _: 0)(0) / (1024.0 * 1024.0), gpu_alloc_mb)
        except Exception:
            pass

        with self._lock:
            self.peak_ram_mb = max(self.peak_ram_mb, proc_rss_mb)
            active_layers = sum(1 for st in self.residency.values() if st == "device_active")
            staged_layers = sum(1 for st in self.residency.values() if st == "cpu_staged")

        pressure_level = "low"
        if avail_ram_mb < 384.0 or (self.memory_budget_mb and gpu_alloc_mb > self.memory_budget_mb * 0.92):
            pressure_level = "critical"
        elif avail_ram_mb < 768.0 or ram_util_pct >= 96.0 or (self.memory_budget_mb and gpu_alloc_mb > self.memory_budget_mb * 0.78):
            pressure_level = "high"
        elif avail_ram_mb < 1536.0 or ram_util_pct >= 88.0:
            pressure_level = "moderate"

        return {
            "process_rss_mb": round(proc_rss_mb, 2),
            "available_ram_mb": round(avail_ram_mb, 2),
            "ram_util_pct": round(ram_util_pct, 1),
            "gpu_allocated_mb": round(gpu_alloc_mb, 2),
            "gpu_reserved_mb": round(gpu_reserved_mb, 2),
            "gpu_fragmentation_mb": round(frag_mb, 2),
            "gpu_free_mb": round(gpu_free_mb, 2),
            "peak_ram_mb": round(self.peak_ram_mb, 2),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
            "active_layers": active_layers,
            "staged_layers": staged_layers,
            "pressure_level": pressure_level,
        }

    def set_layer_state(self, layer_name: str, state: str) -> None:
        with self._lock:
            self.residency[layer_name] = state

    def evict_all_non_resident(self) -> None:
        with self._lock:
            for k in list(self.residency.keys()):
                if self.residency[k] != "resident":
                    self.residency[k] = "meta"
        clean_device_memory(self.device_kind)


class CacheManager:
    """Manages AirLLM shard storage directory, LRU metadata, concurrency locks, and cleanup."""

    _CONCURRENCY_LOCK = threading.Lock()
    _SEMAPHORES: dict[int, threading.BoundedSemaphore] = {}

    def __init__(self, cfg: AirLLMConfig):
        self.cfg = cfg
        self.root = cfg.resolved_cache_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "aero_shard_manifest.json"
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def acquire_model_slot(self, timeout_s: float = 30.0) -> threading.BoundedSemaphore:
        limit = max(1, self.cfg.max_concurrent_models)
        with self._CONCURRENCY_LOCK:
            sem = self._SEMAPHORES.get(limit)
            if sem is None:
                sem = threading.BoundedSemaphore(limit)
                self._SEMAPHORES[limit] = sem
        if not sem.acquire(timeout=timeout_s):
            raise TimeoutError(f"Timed out waiting for AAIE concurrent model slot (max_concurrent_models={limit})")
        return sem

    def _load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {"entries": {}}
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception:
            return {"entries": {}}

    def _save_manifest(self, data: dict[str, Any]) -> None:
        self.manifest_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def model_shard_dir(self, model_key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in model_key)
        suffix = f"_{self.cfg.compression}" if self.cfg.compression else ""
        return self.root / f"{safe}{suffix}"

    def is_cached(self, model_key: str) -> bool:
        if not self.cfg.cache_enabled:
            self._misses += 1
            return False
        sdir = self.model_shard_dir(model_key)
        done_marker = sdir / ".shards_complete"
        if sdir.exists() and (done_marker.exists() or any(sdir.glob("*.safetensors"))):
            self._hits += 1
            return True
        self._misses += 1
        return False

    def record_cached_shards(self, model_key: str, shard_dir: Path, bytes_total: float) -> None:
        if not self.cfg.cache_enabled:
            return
        with self._lock:
            man = self._load_manifest()
            man.setdefault("entries", {})[model_key] = {
                "path": str(shard_dir),
                "size_mb": round(bytes_total / (1024.0 * 1024.0), 2),
                "last_access": time.time(),
            }
            self._save_manifest(man)

    def storage_utilization(self) -> dict[str, Any]:
        usage = shutil.disk_usage(self.root)
        shard_bytes = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
        return {
            "cache_dir": str(self.root),
            "cache_used_mb": round(shard_bytes / (1024.0 * 1024.0), 2),
            "disk_free_mb": round(usage.free / (1024.0 * 1024.0), 2),
            "disk_total_mb": round(usage.total / (1024.0 * 1024.0), 2),
            "cache_hits": self._hits,
            "cache_misses": self._misses,
            "hit_rate_pct": round((self._hits / max(1, self._hits + self._misses)) * 100.0, 2),
        }

    def prune_lru_if_needed(self, required_free_mb: float, active_model_key: str | None = None) -> list[str]:
        """Evicts oldest cached AAIE shards (never user HF cache) only when disk headroom is insufficient."""
        usage = shutil.disk_usage(self.root)
        free_mb = usage.free / (1024.0 * 1024.0)
        removed: list[str] = []
        if free_mb >= required_free_mb:
            return removed

        with self._lock:
            man = self._load_manifest()
            entries = sorted(
                man.get("entries", {}).items(),
                key=lambda kv: float(kv[1].get("last_access", 0.0)),
            )
            for key, info in entries:
                if key == active_model_key:
                    continue
                target = Path(str(info.get("path", "")))
                # Only prune paths strictly inside AAIE managed shard root
                try:
                    target.resolve().relative_to(self.root.resolve())
                except ValueError:
                    continue
                if target.exists() and target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                    removed.append(key)
                    man["entries"].pop(key, None)
                    free_mb = shutil.disk_usage(self.root).free / (1024.0 * 1024.0)
                    if free_mb >= required_free_mb:
                        break
            self._save_manifest(man)
        return removed
