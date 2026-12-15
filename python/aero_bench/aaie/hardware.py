"""Hardware capability detection and AirLLM compatibility assessment.

Grounded strictly in verified upstream ``lyogavin/airllm`` (v4.0.1) behavior:
- ``utils.default_device()`` checks ``cuda:0``, ``mps``, then ``cpu`` (never ``xpu``).
- ``compressed / bitsandbytes`` 4bit/8bit paths call ``.cuda()`` directly and only work on CUDA.
- ``clean_memory()`` only flushes ``torch.cuda.empty_cache()``.
- ``profiler.py`` assumes CUDA ``torch.cuda.mem_get_info()`` when ``print_memory=True``.
- macOS uses ``AirLLMLlamaMlx`` strictly for ``LlamaForCausalLM`` / ``MistralForCausalLM``.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _module_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass
class StorageProbeResult:
    cache_dir: str
    total_disk_mb: float
    available_disk_mb: float
    read_throughput_mbps: float
    write_throughput_mbps: float
    measured: bool
    probe_error: str | None = None


@dataclass
class AirLLMRuntimeStatus:
    installed: bool
    version: str | None
    torch_version: str
    transformers_version: str | None
    accelerate_installed: bool
    safetensors_installed: bool
    bitsandbytes_installed: bool
    huggingface_hub_installed: bool
    mlx_installed: bool
    compression_4bit_8bit_supported: bool
    pin_memory_supported: bool
    device_compatibility: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "installed": self.installed,
            "version": self.version,
            "torch_version": self.torch_version,
            "transformers_version": self.transformers_version,
            "accelerate_installed": self.accelerate_installed,
            "safetensors_installed": self.safetensors_installed,
            "bitsandbytes_installed": self.bitsandbytes_installed,
            "huggingface_hub_installed": self.huggingface_hub_installed,
            "mlx_installed": self.mlx_installed,
            "compression_4bit_8bit_supported": self.compression_4bit_8bit_supported,
            "pin_memory_supported": self.pin_memory_supported,
            "device_compatibility": self.device_compatibility,
        }


@dataclass
class HardwareSnapshot:
    os_name: str
    arch: str
    cpu_cores: int
    cpu_threads: int
    total_ram_mb: float
    available_ram_mb: float
    device_kind: str  # cuda | xpu | mps | directml | cpu
    device_name: str
    gpu_available: bool
    total_vram_mb: float
    free_vram_mb: float
    unified_memory: bool
    cuda_compute_capability: str
    storage: StorageProbeResult
    airllm_status: AirLLMRuntimeStatus
    provenance: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "os_name": self.os_name,
            "arch": self.arch,
            "cpu_cores": self.cpu_cores,
            "cpu_threads": self.cpu_threads,
            "total_ram_mb": round(self.total_ram_mb, 2),
            "available_ram_mb": round(self.available_ram_mb, 2),
            "device_kind": self.device_kind,
            "device_name": self.device_name,
            "gpu_available": self.gpu_available,
            "total_vram_mb": round(self.total_vram_mb, 2),
            "free_vram_mb": round(self.free_vram_mb, 2),
            "unified_memory": self.unified_memory,
            "cuda_compute_capability": self.cuda_compute_capability,
            "storage": self.storage.__dict__,
            "airllm_status": self.airllm_status.to_dict(),
            "provenance": self.provenance,
        }


class HardwareCapabilityDetector:
    """Detects CPU, RAM, GPU/XPU/CUDA/MPS, Storage I/O speed, and AirLLM compatibility."""

    def probe_storage(
        self,
        cache_dir: str | Path | None = None,
        run_io_benchmark: bool = False,
        probe_size_mb: float = 4.0,
    ) -> StorageProbeResult:
        target = Path(cache_dir).expanduser() if cache_dir else (Path.home() / ".cache" / "aero" / "airllm_shards")
        try:
            target.mkdir(parents=True, exist_ok=True)
            usage = shutil.disk_usage(target)
            total_mb = usage.total / (1024.0 * 1024.0)
            free_mb = usage.free / (1024.0 * 1024.0)
        except OSError as exc:
            return StorageProbeResult(
                cache_dir=str(target),
                total_disk_mb=0.0,
                available_disk_mb=0.0,
                read_throughput_mbps=0.0,
                write_throughput_mbps=0.0,
                measured=False,
                probe_error=str(exc),
            )

        read_mbps = 1200.0
        write_mbps = 600.0
        measured = False
        probe_error = None
        if run_io_benchmark and free_mb > max(32.0, probe_size_mb * 4.0):
            payload = os.urandom(int(probe_size_mb * 1024 * 1024))
            tmp_path: str | None = None
            try:
                fd, tmp_path = tempfile.mkstemp(prefix=".aero_io_", suffix=".tmp", dir=str(target))
                t_w0 = time.perf_counter()
                with os.fdopen(fd, "wb") as wf:
                    wf.write(payload)
                    wf.flush()
                    os.fsync(wf.fileno())
                write_s = max(time.perf_counter() - t_w0, 1e-5)
                write_mbps = min(15000.0, max(20.0, probe_size_mb / write_s))

                t_r0 = time.perf_counter()
                with open(tmp_path, "rb") as rf:
                    _ = rf.read()
                read_s = max(time.perf_counter() - t_r0, 1e-5)
                read_mbps = min(18000.0, max(20.0, probe_size_mb / read_s))
                measured = True
            except OSError as exc:
                probe_error = str(exc)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

        return StorageProbeResult(
            cache_dir=str(target),
            total_disk_mb=total_mb,
            available_disk_mb=free_mb,
            read_throughput_mbps=round(read_mbps, 2),
            write_throughput_mbps=round(write_mbps, 2),
            measured=measured,
            probe_error=probe_error,
        )

    def detect_airllm_status(
        self,
        cuda_ok: bool,
        xpu_ok: bool,
        mps_ok: bool,
        unified_memory: bool,
    ) -> AirLLMRuntimeStatus:
        airllm_installed = _module_available("airllm")
        bnb_installed = _module_available("bitsandbytes")
        import torch

        # Compatibility rules directly derived from upstream lyogavin/airllm (v4.0.1)
        cuda_compat = {
            "supported": bool(cuda_ok and airllm_installed),
            "hardware_capable": bool(cuda_ok),
            "compression_supported": bool(cuda_ok and bnb_installed),
            "prefetch_pinned_supported": bool(cuda_ok),
            "notes": "Primary upstream AirLLM backend (cuda:0 + pin_memory + optional bitsandbytes 4bit/8bit)."
            if cuda_ok
            else "CUDA GPU not detected.",
        }

        xpu_warnings = [
            "Upstream airllm utils.default_device() does not auto-select 'xpu' (checks cuda -> mps -> cpu only).",
            "Upstream compression ('4bit'/'8bit') hardcodes .cuda()/bnb CUDA kernels and is NOT compatible with Intel XPU.",
            "Upstream clean_memory() calls torch.cuda.empty_cache() only (AERO wrapper adds torch.xpu.empty_cache() cleanup).",
        ]
        if unified_memory:
            xpu_warnings.append(
                "Detected Unified Memory Architecture (UMA): disk-to-RAM layer streaming shares physical memory with CPU and rarely beats quantized in-RAM execution (GGUF/ONNX/XPU) unless weights exceed system RAM."
            )
        xpu_compat = {
            "supported": bool(xpu_ok and airllm_installed),
            "hardware_capable": bool(xpu_ok),
            "experimental": True,
            "compression_supported": False,
            "prefetch_pinned_supported": False,
            "warnings": xpu_warnings if xpu_ok else ["Intel XPU not detected."],
            "notes": (
                "Experimental: requires explicit device='xpu', compression=None, and AERO XPU cache cleanup; unsupported for compressed shards or bitsandbytes."
                if xpu_ok
                else "Intel XPU not detected."
            ),
        }

        mps_compat = {
            "supported": bool(mps_ok and airllm_installed),
            "hardware_capable": bool(mps_ok),
            "compression_supported": False,
            "mlx_architectures": ["LlamaForCausalLM", "MistralForCausalLM"] if sys.platform == "darwin" else [],
            "notes": (
                "macOS uses AirLLMLlamaMlx (Llama/Mistral only) or AirLLMBaseModel on MPS without bitsandbytes compression."
                if mps_ok
                else "Apple MPS not detected."
            ),
        }

        cpu_compat = {
            "supported": bool(airllm_installed),
            "hardware_capable": True,
            "compression_supported": False,
            "prefetch_pinned_supported": False,
            "notes": (
                "Supported unquantized via AirLLMBaseModel(device='cpu'), though heavily disk-I/O bound; conventional quantized GGUF/CPU inference is strongly preferred if weights fit RAM."
            ),
        }

        return AirLLMRuntimeStatus(
            installed=airllm_installed,
            version=_module_version("airllm"),
            torch_version=torch.__version__,
            transformers_version=_module_version("transformers"),
            accelerate_installed=_module_available("accelerate"),
            safetensors_installed=_module_available("safetensors"),
            bitsandbytes_installed=bnb_installed,
            huggingface_hub_installed=_module_available("huggingface-hub") or _module_available("huggingface_hub"),
            mlx_installed=_module_available("mlx"),
            compression_4bit_8bit_supported=bool(cuda_ok and bnb_installed),
            pin_memory_supported=bool(cuda_ok),
            device_compatibility={
                "cuda": cuda_compat,
                "xpu": xpu_compat,
                "mps": mps_compat,
                "cpu": cpu_compat,
            },
        )

    def detect(
        self,
        hardware_hint: dict[str, Any] | None = None,
        cache_dir: str | Path | None = None,
        run_storage_probe: bool = False,
    ) -> HardwareSnapshot:
        import torch

        vm = psutil.virtual_memory()
        total_ram_mb = vm.total / (1024.0 * 1024.0)
        avail_ram_mb = vm.available / (1024.0 * 1024.0)
        cpu_cores = psutil.cpu_count(logical=False) or 4
        cpu_threads = psutil.cpu_count(logical=True) or cpu_cores

        cuda_ok = bool(torch.cuda.is_available())
        xpu_ok = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
        mps_ok = bool(getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available())

        device_kind = "cpu"
        device_name = "CPU"
        gpu_avail = False
        total_vram_mb = 0.0
        free_vram_mb = 0.0
        unified_memory = False
        cuda_cc = ""
        vram_prov = "none"

        if hardware_hint and hardware_hint.get("gpu"):
            g = hardware_hint["gpu"]
            vendor = str(g.get("vendor", "none")).lower()
            hint_avail = bool(g.get("available", False))
            if hint_avail:
                gpu_avail = True
                device_name = str(g.get("name", "GPU"))
                total_vram_mb = float(g.get("total_vram_mb", 0.0))
                free_vram_mb = float(g.get("free_vram_mb", 0.0))
                unified_memory = bool(g.get("unified_memory", False))
                if "cuda" in vendor:
                    device_kind = "cuda"
                    cuda_ok = True
                    vram_prov = "measured"
                elif "xpu" in vendor:
                    device_kind = "xpu"
                    xpu_ok = True
                    vram_prov = "estimated" if unified_memory else "measured"
                elif "metal" in vendor:
                    device_kind = "mps"
                    mps_ok = True
                    vram_prov = "estimated"
                elif "direct" in vendor:
                    device_kind = "directml"
                    vram_prov = "estimated"
            m = hardware_hint.get("memory") or {}
            if float(m.get("total_ram_mb", 0.0)) > 0.0:
                total_ram_mb = float(m["total_ram_mb"])
            if float(m.get("available_ram_mb", 0.0)) > 0.0:
                avail_ram_mb = float(m["available_ram_mb"])
        else:
            if cuda_ok:
                device_kind = "cuda"
                gpu_avail = True
                device_name = torch.cuda.get_device_name(0)
                maj, min_ = torch.cuda.get_device_capability(0)
                cuda_cc = f"sm_{maj}{min_}"
                free_b, total_b = torch.cuda.mem_get_info(0)
                free_vram_mb = free_b / (1024.0 * 1024.0)
                total_vram_mb = total_b / (1024.0 * 1024.0)
                vram_prov = "measured"
            elif xpu_ok:
                device_kind = "xpu"
                gpu_avail = True
                unified_memory = True
                try:
                    props = torch.xpu.get_device_properties(0)
                    device_name = getattr(props, "name", "Intel XPU")
                    total_b = getattr(props, "total_memory", 0)
                    if total_b:
                        total_vram_mb = total_b / (1024.0 * 1024.0)
                        free_vram_mb = total_vram_mb * 0.80
                        vram_prov = "measured_total_estimated_free"
                    else:
                        total_vram_mb = min(8192.0, total_ram_mb * 0.5)
                        free_vram_mb = total_vram_mb * 0.80
                        vram_prov = "estimated"
                except Exception:
                    device_name = "Intel XPU"
                    total_vram_mb = min(8192.0, total_ram_mb * 0.5)
                    free_vram_mb = total_vram_mb * 0.80
                    vram_prov = "estimated"
            elif mps_ok:
                device_kind = "mps"
                gpu_avail = True
                unified_memory = True
                device_name = "Apple Silicon MPS"
                total_vram_mb = total_ram_mb * 0.70
                free_vram_mb = avail_ram_mb * 0.80
                vram_prov = "estimated"

        hint_storage = (hardware_hint or {}).get("storage")
        if hint_storage and not run_storage_probe and (cache_dir is None or str(cache_dir) == hint_storage.get("cache_dir")):
            storage = StorageProbeResult(
                cache_dir=str(hint_storage.get("cache_dir", "")),
                total_disk_mb=float(hint_storage.get("total_disk_mb", 0.0)),
                available_disk_mb=float(hint_storage.get("available_disk_mb", 0.0)),
                read_throughput_mbps=float(hint_storage.get("read_throughput_mbps", 1200.0)),
                write_throughput_mbps=float(hint_storage.get("write_throughput_mbps", 600.0)),
                measured=bool(hint_storage.get("measured", False)),
            )
        else:
            storage = self.probe_storage(cache_dir=cache_dir, run_io_benchmark=run_storage_probe)

        airllm_status = self.detect_airllm_status(cuda_ok=cuda_ok, xpu_ok=xpu_ok, mps_ok=mps_ok, unified_memory=unified_memory)

        return HardwareSnapshot(
            os_name=platform.system().lower(),
            arch=platform.machine().lower(),
            cpu_cores=cpu_cores,
            cpu_threads=cpu_threads,
            total_ram_mb=total_ram_mb,
            available_ram_mb=avail_ram_mb,
            device_kind=device_kind,
            device_name=device_name,
            gpu_available=gpu_avail,
            total_vram_mb=total_vram_mb,
            free_vram_mb=free_vram_mb,
            unified_memory=unified_memory,
            cuda_compute_capability=cuda_cc,
            storage=storage,
            airllm_status=airllm_status,
            provenance={
                "ram": "measured",
                "vram": vram_prov,
                "storage_capacity": "measured" if storage.total_disk_mb > 0 else "estimated",
                "storage_throughput": "measured" if storage.measured else "estimated",
                "airllm_package": "measured",
            },
        )
