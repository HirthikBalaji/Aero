"""Real PyTorch (CPU / Intel XPU / CUDA) and ONNX Runtime micro-inference backends."""

from __future__ import annotations

import ctypes
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import psutil


@dataclass
class DeviceCapabilities:
    cpu_cores: int
    ram_total_mb: float
    torch_version: str
    xpu_available: bool
    cuda_available: bool
    cuda_device_name: str
    cuda_arch: str
    ort_providers: list[str]


def detect_capabilities() -> DeviceCapabilities:
    import torch

    try:
        import onnxruntime as ort
        ort_providers = ort.get_available_providers()
    except ImportError:
        ort_providers = []

    xpu_ok = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    cuda_ok = bool(torch.cuda.is_available())
    cuda_name = torch.cuda.get_device_name(0) if cuda_ok else ""
    cuda_arch = ""
    if cuda_ok:
        maj, min_ = torch.cuda.get_device_capability(0)
        cuda_arch = f"sm_{maj}{min_}"
    return DeviceCapabilities(
        cpu_cores=psutil.cpu_count(logical=False) or 4,
        ram_total_mb=psutil.virtual_memory().total / (1024.0 * 1024.0),
        torch_version=torch.__version__,
        xpu_available=xpu_ok,
        cuda_available=cuda_ok,
        cuda_device_name=cuda_name,
        cuda_arch=cuda_arch,
        ort_providers=ort_providers,
    )


class _AeroCudaDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 128),
        ("device_id", ctypes.c_int),
        ("sm_major", ctypes.c_int),
        ("sm_minor", ctypes.c_int),
        ("sm_count", ctypes.c_int),
        ("l2_cache_bytes", ctypes.c_int),
        ("async_engine_count", ctypes.c_int),
        ("memory_bus_width_bits", ctypes.c_int),
        ("clock_rate_khz", ctypes.c_int),
        ("memory_clock_khz", ctypes.c_int),
        ("unified_addressing", ctypes.c_int),
        ("concurrent_kernels", ctypes.c_int),
        ("free_vram_bytes", ctypes.c_size_t),
        ("total_vram_bytes", ctypes.c_size_t),
        ("status", ctypes.c_int),
    ]


class _AeroCudaTelemetry(ctypes.Structure):
    _fields_ = [
        ("h2d_ms", ctypes.c_float),
        ("kernel_ms", ctypes.c_float),
        ("d2h_ms", ctypes.c_float),
        ("free_vram_bytes", ctypes.c_size_t),
        ("total_vram_bytes", ctypes.c_size_t),
        ("device_id", ctypes.c_int),
        ("sm_major", ctypes.c_int),
        ("sm_minor", ctypes.c_int),
        ("sm_count", ctypes.c_int),
        ("status", ctypes.c_int),
    ]


class AeroCudaNativeProfiler:
    """Optional ctypes loader for compiled `gpu/cuda/aero_kernels.cu` (`libaero_cuda.so`)."""

    def __init__(self, lib_path: str | None = None):
        candidates = []
        if lib_path:
            candidates.append(Path(lib_path))
        repo_root = Path(__file__).resolve().parents[2]
        candidates.extend([
            repo_root / "gpu" / "cuda" / "build" / "libaero_cuda.so",
            repo_root / "gpu" / "cuda" / "libaero_cuda.so",
            Path("/workspace/libaero_cuda.so"),
        ])
        self._lib = None
        for cand in candidates:
            if cand.exists():
                self._lib = ctypes.CDLL(str(cand))
                self._lib.aero_cuda_query_device.argtypes = [ctypes.c_int]
                self._lib.aero_cuda_query_device.restype = _AeroCudaDeviceInfo
                self._lib.aero_cuda_profile_batch.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
                self._lib.aero_cuda_profile_batch.restype = _AeroCudaTelemetry
                break

    @property
    def available(self) -> bool:
        return self._lib is not None

    def query_device(self, device_id: int = 0) -> dict[str, Any] | None:
        if not self._lib:
            return None
        info = self._lib.aero_cuda_query_device(device_id)
        if info.status != 0:
            return None
        return {
            "name": info.name.decode("utf-8", errors="ignore"),
            "sm_arch": f"sm_{info.sm_major}{info.sm_minor}",
            "sm_count": info.sm_count,
            "l2_cache_mb": round(info.l2_cache_bytes / (1024.0 * 1024.0), 2),
            "async_engine_count": info.async_engine_count,
            "memory_bus_width_bits": info.memory_bus_width_bits,
            "free_vram_mb": round(info.free_vram_bytes / (1024.0 * 1024.0), 1),
            "total_vram_mb": round(info.total_vram_bytes / (1024.0 * 1024.0), 1),
        }

    def profile_batch(self, batch_tokens: int, hidden_dim: int, use_pinned: bool) -> dict[str, Any] | None:
        if not self._lib:
            return None
        t = self._lib.aero_cuda_profile_batch(int(batch_tokens), int(hidden_dim), 1 if use_pinned else 0)
        if t.status != 0:
            return None
        return {
            "h2d_ms": float(t.h2d_ms),
            "kernel_ms": float(t.kernel_ms),
            "d2h_ms": float(t.d2h_ms),
            "sm_arch": f"sm_{t.sm_major}{t.sm_minor}",
            "sm_count": int(t.sm_count),
            "free_vram_mb": float(t.free_vram_bytes) / (1024.0 * 1024.0),
            "total_vram_mb": float(t.total_vram_bytes) / (1024.0 * 1024.0),
        }


class PyTorchTransformerBlockRunner:
    """Executes real transformer-like FFN + attention projection blocks on CPU, XPU, or CUDA."""

    def __init__(self, device: str = "cpu", hidden_dim: int = 512, num_layers: int = 4):
        import torch

        if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            device = "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            device = "cpu"

        self.torch = torch
        self.device = device
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dtype = torch.float16 if device in ("xpu", "cuda") else torch.float32
        self._use_sycl_mm = False
        self.cuda_arch = ""
        self.cuda_name = ""
        if self.device == "cuda":
            maj, min_ = torch.cuda.get_device_capability(0)
            self.cuda_arch = f"sm_{maj}{min_}"
            self.cuda_name = torch.cuda.get_device_name(0)

        with torch.no_grad():
            self.w_qkv = [
                torch.randn(hidden_dim, hidden_dim * 3, dtype=self.dtype, device=device) * 0.02
                for _ in range(num_layers)
            ]
            self.w_proj = [
                torch.randn(hidden_dim, hidden_dim, dtype=self.dtype, device=device) * 0.02
                for _ in range(num_layers)
            ]
            self.w_ffn = [
                torch.randn(hidden_dim, hidden_dim * 2, dtype=self.dtype, device=device) * 0.02
                for _ in range(num_layers)
            ]
            self.w_down = [
                torch.randn(hidden_dim * 2, hidden_dim, dtype=self.dtype, device=device) * 0.02
                for _ in range(num_layers)
            ]

        # Warmup one pass to compile/cache device kernels; if oneDNN GEMM hits ZE_RESULT_ERROR_UNINITIALIZED,
        # keep execution on XPU via native SYCL tensor contraction rather than dropping to CPU.
        try:
            self._warmup()
        except RuntimeError:
            if self.device == "xpu":
                self._use_sycl_mm = True
                try:
                    self._warmup()
                    return
                except RuntimeError:
                    pass
            if self.device != "cpu":
                self._use_sycl_mm = False
                self.device = "cpu"
                self.dtype = torch.float32
                with torch.no_grad():
                    self.w_qkv = [w.to("cpu", dtype=self.dtype) for w in self.w_qkv]
                    self.w_proj = [w.to("cpu", dtype=self.dtype) for w in self.w_proj]
                    self.w_ffn = [w.to("cpu", dtype=self.dtype) for w in self.w_ffn]
                    self.w_down = [w.to("cpu", dtype=self.dtype) for w in self.w_down]
                self._warmup()
            else:
                raise

    def _sync(self) -> None:
        if self.device == "xpu" and hasattr(self.torch, "xpu"):
            self.torch.xpu.synchronize()
        elif self.device == "cuda":
            self.torch.cuda.synchronize()

    def _warmup(self) -> None:
        with self.torch.no_grad():
            x = self.torch.randn(1, 8, self.hidden_dim, dtype=self.dtype, device=self.device)
            _ = self._forward_step(x)
            self._sync()

    def _mm(self, a: Any, b: Any) -> Any:
        if not self._use_sycl_mm:
            return a @ b
        # Native SYCL broadcast-multiply-sum avoiding broken oneDNN GEMM allocator
        if b.ndim == 2:
            chunks = []
            step = 64
            for i in range(0, b.shape[1], step):
                chunks.append((a.unsqueeze(-1) * b[:, i : i + step]).sum(-2))
            return self.torch.cat(chunks, dim=-1)
        # Batched 3D/4D matmul (..., M, K) @ (..., K, N)
        chunks = []
        step = 32
        for i in range(0, b.shape[-1], step):
            chunks.append((a.unsqueeze(-1) * b[..., :, i : i + step].unsqueeze(-3)).sum(-2))
        return self.torch.cat(chunks, dim=-1)

    def _forward_step(self, x: Any) -> Any:
        torch = self.torch
        h = x
        for i in range(self.num_layers):
            qkv = self._mm(h, self.w_qkv[i])
            q, k, v = qkv.chunk(3, dim=-1)
            scores = self._mm(q, k.transpose(-2, -1)) * (self.hidden_dim ** -0.5)
            attn = self._mm(torch.softmax(scores, dim=-1), v)
            h = h + self._mm(attn, self.w_proj[i])
            ff = torch.nn.functional.gelu(self._mm(h, self.w_ffn[i]))
            h = h + self._mm(ff, self.w_down[i])
        return h

    def run_batch(
        self,
        prompt_lengths: list[int],
        gen_lengths: list[int],
        cache_hits: list[int] | None = None,
        use_pinned: bool = False,
    ) -> dict[str, Any]:
        torch = self.torch
        batch_size = max(1, len(prompt_lengths))
        cache_hits = cache_hits or [0] * batch_size
        eff_prompt = max(1, max(p - c for p, c in zip(prompt_lengths, cache_hits)))
        max_gen = max(1, max(gen_lengths))

        # Clamp internal sequence length for rapid repeatable benchmarking while preserving ratio
        sim_seq = min(max(eff_prompt // 4, 4), 256)
        sim_gen = min(max(max_gen // 2, 2), 48)

        proc = psutil.Process(os.getpid())
        ram_before = proc.memory_info().rss / (1024.0 * 1024.0)

        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)
            e3 = torch.cuda.Event(enable_timing=True)
            e4 = torch.cuda.Event(enable_timing=True)
            with torch.no_grad():
                host_x = torch.randn(batch_size, sim_seq, self.hidden_dim, dtype=self.dtype)
                if use_pinned:
                    host_x = host_x.pin_memory()
                e0.record()
                dev_x = host_x.to(self.device, non_blocking=use_pinned)
                e1.record()

                hidden = self._forward_step(dev_x)
                e2.record()

                tok_vec = hidden[:, -1:, :]
                for _ in range(sim_gen):
                    tok_vec = self._forward_step(tok_vec)
                e3.record()

                _ = tok_vec.to("cpu", non_blocking=False)
                e4.record()
                torch.cuda.synchronize()

            h2d_ms = float(e0.elapsed_time(e1))
            prefill_ms = float(e1.elapsed_time(e2))
            decode_ms = float(e2.elapsed_time(e3))
            d2h_ms = float(e3.elapsed_time(e4))
            vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            ram_after = proc.memory_info().rss / (1024.0 * 1024.0)
            return {
                "device": self.device,
                "cuda_arch": self.cuda_arch,
                "cuda_name": self.cuda_name,
                "batch_size": batch_size,
                "h2d_ms": h2d_ms,
                "prefill_ms": prefill_ms,
                "decode_ms": decode_ms,
                "d2h_ms": d2h_ms,
                "total_ms": h2d_ms + prefill_ms + decode_ms + d2h_ms,
                "ram_mb": max(ram_before, ram_after),
                "vram_mb": vram_mb,
            }

        with torch.no_grad():
            t0 = time.perf_counter()
            host_x = torch.randn(batch_size, sim_seq, self.hidden_dim, dtype=self.dtype)
            if self.device != "cpu":
                dev_x = host_x.to(self.device)
                self._sync()
            else:
                dev_x = host_x
            t1 = time.perf_counter()

            # Prefill pass
            hidden = self._forward_step(dev_x)
            self._sync()
            t2 = time.perf_counter()

            # Decode steps (batched token generation)
            tok_vec = hidden[:, -1:, :]
            for _ in range(sim_gen):
                tok_vec = self._forward_step(tok_vec)
            self._sync()
            t3 = time.perf_counter()

            # D2H readback
            if self.device != "cpu":
                _ = tok_vec.to("cpu")
                self._sync()
            t4 = time.perf_counter()

        ram_after = proc.memory_info().rss / (1024.0 * 1024.0)
        return {
            "device": self.device,
            "batch_size": batch_size,
            "h2d_ms": (t1 - t0) * 1000.0,
            "prefill_ms": (t2 - t1) * 1000.0,
            "decode_ms": (t3 - t2) * 1000.0,
            "d2h_ms": (t4 - t3) * 1000.0,
            "total_ms": (t4 - t0) * 1000.0,
            "ram_mb": max(ram_before, ram_after),
            "vram_mb": 0.0,
        }


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _pb_key(field_num: int, wire_type: int) -> bytes:
    return _pb_varint((field_num << 3) | wire_type)


def _pb_bytes(field_num: int, data: bytes) -> bytes:
    return _pb_key(field_num, 2) + _pb_varint(len(data)) + data


def _pb_str(field_num: int, s: str) -> bytes:
    return _pb_bytes(field_num, s.encode("utf-8"))


def _pb_int(field_num: int, val: int) -> bytes:
    return _pb_key(field_num, 0) + _pb_varint(val)


def _pb_tensor_value_info(name: str, dims: list[int | str]) -> bytes:
    dim_msgs = b"".join(
        _pb_bytes(1, _pb_str(2, d) if isinstance(d, str) else _pb_int(1, d))
        for d in dims
    )
    tensor_type = _pb_int(1, 1) + _pb_bytes(2, dim_msgs)  # elem_type=1 (FLOAT)
    type_proto = _pb_bytes(1, tensor_type)
    return _pb_str(1, name) + _pb_bytes(2, type_proto)


def _pb_tensor_initializer(name: str, arr: np.ndarray) -> bytes:
    dims_pb = b"".join(_pb_int(1, int(d)) for d in arr.shape)
    return (
        dims_pb
        + _pb_int(2, 1)  # FLOAT
        + _pb_str(8, name)
        + _pb_bytes(9, arr.astype(np.float32).tobytes())
    )


def _build_mlp_onnx_bytes(hidden_dim: int) -> bytes:
    rng = np.random.default_rng(42)
    w1 = (rng.standard_normal((hidden_dim, hidden_dim * 2)) * 0.02).astype(np.float32)
    w2 = (rng.standard_normal((hidden_dim * 2, hidden_dim)) * 0.02).astype(np.float32)

    node1 = _pb_str(1, "x") + _pb_str(1, "w1") + _pb_str(2, "h1") + _pb_str(4, "MatMul")
    node2 = _pb_str(1, "h1") + _pb_str(2, "h2") + _pb_str(4, "Relu")
    node3 = _pb_str(1, "h2") + _pb_str(1, "w2") + _pb_str(2, "y") + _pb_str(4, "MatMul")

    graph = (
        _pb_bytes(1, node1)
        + _pb_bytes(1, node2)
        + _pb_bytes(1, node3)
        + _pb_str(2, "aero_mlp")
        + _pb_bytes(5, _pb_tensor_initializer("w1", w1))
        + _pb_bytes(5, _pb_tensor_initializer("w2", w2))
        + _pb_bytes(11, _pb_tensor_value_info("x", ["batch", "seq", hidden_dim]))
        + _pb_bytes(11, _pb_tensor_value_info("w1", [hidden_dim, hidden_dim * 2]))
        + _pb_bytes(11, _pb_tensor_value_info("w2", [hidden_dim * 2, hidden_dim]))
        + _pb_bytes(12, _pb_tensor_value_info("y", ["batch", "seq", hidden_dim]))
    )
    opset = _pb_int(2, 17)
    return _pb_int(1, 8) + _pb_bytes(7, graph) + _pb_bytes(8, opset)


class OnnxRuntimeRunner:
    """Builds and runs an in-memory ONNX MLP graph via onnxruntime CPUExecutionProvider."""

    def __init__(self, hidden_dim: int = 512):
        import onnxruntime as ort

        self.hidden_dim = hidden_dim
        model_bytes = _build_mlp_onnx_bytes(hidden_dim)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (psutil.cpu_count(logical=False) or 4))
        self.session = ort.InferenceSession(
            model_bytes, sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def run_batch(self, prompt_lengths: list[int], gen_lengths: list[int]) -> dict[str, Any]:
        batch_size = max(1, len(prompt_lengths))
        sim_seq = min(max(max(prompt_lengths) // 4, 4), 128)
        sim_gen = min(max(max(gen_lengths) // 2, 2), 32)

        x = np.random.randn(batch_size, sim_seq, self.hidden_dim).astype(np.float32)
        t0 = time.perf_counter()
        out = self.session.run(["y"], {"x": x})[0]
        t1 = time.perf_counter()

        tok = out[:, -1:, :]
        for _ in range(sim_gen):
            tok = self.session.run(["y"], {"x": tok})[0]
        t2 = time.perf_counter()

        return {
            "device": "onnxruntime_cpu",
            "batch_size": batch_size,
            "h2d_ms": 0.0,
            "prefill_ms": (t1 - t0) * 1000.0,
            "decode_ms": (t2 - t1) * 1000.0,
            "d2h_ms": 0.0,
            "total_ms": (t2 - t0) * 1000.0,
            "ram_mb": psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0),
        }


class RealOnnxFileRunner:
    """Loads and executes a real ONNX model file on disk (e.g., all-MiniLM-L6-v2) with real tokenization."""

    def __init__(self, model_path: str, intra_op_threads: int = 4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.model_path = model_path
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, intra_op_threads)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_names = [inp.name for inp in self.session.get_inputs()]

        # Discover sibling/parent tokenizer.json
        tok_path = None
        cur = os.path.dirname(os.path.abspath(model_path))
        for _ in range(3):
            cand = os.path.join(cur, "tokenizer.json")
            if os.path.exists(cand):
                tok_path = cand
                break
            cur = os.path.dirname(cur)
        if not tok_path:
            raise FileNotFoundError(f"tokenizer.json not found near {model_path}")

        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=512)

    def run_batch(self, prompts: list[str]) -> dict[str, Any]:
        proc = psutil.Process(os.getpid())
        cpu_before = proc.cpu_times()
        t0 = time.perf_counter()
        encodings = self.tokenizer.encode_batch(prompts)
        t_tok = time.perf_counter()

        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feed: dict[str, Any] = {}
        for name in self.input_names:
            if name == "input_ids":
                feed[name] = input_ids
            elif name == "attention_mask":
                feed[name] = attention_mask
            elif name == "token_type_ids":
                feed[name] = np.zeros_like(input_ids, dtype=np.int64)

        t_inf0 = time.perf_counter()
        outputs = self.session.run(None, feed)
        t_inf1 = time.perf_counter()

        cpu_after = proc.cpu_times()
        wall_s = max(t_inf1 - t0, 1e-6)
        cpu_used_s = (cpu_after.user - cpu_before.user) + (cpu_after.system - cpu_before.system)
        cores = psutil.cpu_count(logical=True) or 1
        cpu_util = min(100.0, (cpu_used_s / (wall_s * cores)) * 100.0)

        token_counts = [sum(e.attention_mask) for e in encodings]
        return {
            "device": "onnxruntime_real_file",
            "batch_size": len(prompts),
            "tokenize_ms": (t_tok - t0) * 1000.0,
            "infer_ms": (t_inf1 - t_inf0) * 1000.0,
            "total_ms": (t_inf1 - t0) * 1000.0,
            "token_counts": token_counts,
            "output_shape": list(outputs[0].shape),
            "ram_mb": proc.memory_info().rss / (1024.0 * 1024.0),
            "cpu_util_pct": cpu_util,
        }


class RealOllamaRunner:
    """Executes real GGUF LLM inference through the local Ollama / llama.cpp HTTP runtime.

    Includes persistent keep-alive connections, parallel KV-slot pre-warming (to eliminate
    mid-run runner reloads), bounded `num_ctx`, prefix-affinity routing, and arrival pacing.
    """

    _WARMED_CONFIGS: set[tuple[str, str, int, int, int, int]] = set()

    def __init__(self, model_tag: str, base_url: str = "http://127.0.0.1:11434"):
        import threading
        from urllib.parse import urlparse

        self.model_tag = model_tag
        self.base_url = base_url.rstrip("/")
        parsed = urlparse(self.base_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self._local = threading.local()

    def _get_conn(self) -> Any:
        import http.client
        import socket

        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = http.client.HTTPConnection(self._host, self._port, timeout=180)
            self._local.conn = conn
        if getattr(conn, "sock", None) is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        return conn

    def _find_ollama_rss_mb(self) -> float:
        total_rss = 0.0
        for p in psutil.process_iter(["name", "memory_info"]):
            try:
                name = (p.info.get("name") or "").lower()
                if "ollama" in name and p.info.get("memory_info"):
                    total_rss += p.info["memory_info"].rss / (1024.0 * 1024.0)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total_rss

    def ensure_warmed(
        self,
        concurrency: int,
        num_batch: int,
        num_ctx: int,
        num_gpu: int,
        num_thread: int = 4,
    ) -> None:
        """Pre-warm all parallel KV slots once using identical options to prevent reloads."""
        from concurrent.futures import ThreadPoolExecutor

        workers = max(1, concurrency)
        key = (self.base_url, self.model_tag, workers, max(32, num_batch), max(256, num_ctx), num_gpu)
        if key in self._WARMED_CONFIGS:
            return

        warm_prompt = "System: Warmup.\nContext: Parallel KV slot allocation.\nQuestion: Ok?"
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    self.run_single,
                    warm_prompt,
                    4,
                    num_batch,
                    max(1, num_thread // workers),
                    num_gpu,
                    num_ctx=num_ctx,
                    stream=False,
                )
                for _ in range(workers)
            ]
            for f in futs:
                f.result()
        self._WARMED_CONFIGS.add(key)

    def run_single(
        self,
        prompt: str,
        max_new_tokens: int,
        num_batch: int,
        num_thread: int,
        num_gpu: int,
        num_ctx: int = 1024,
        stream: bool = True,
    ) -> dict[str, Any]:
        import http.client
        import json

        payload = {
            "model": self.model_tag,
            "prompt": prompt,
            "stream": stream,
            "think": False,
            "keep_alive": "15m",
            "options": {
                "num_predict": max(1, max_new_tokens),
                "temperature": 0.0,
                "num_batch": max(32, num_batch),
                "num_ctx": max(256, num_ctx),
                "num_thread": max(1, num_thread),
                "num_gpu": num_gpu,
            },
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "keep-alive"}

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        final: dict[str, Any] = {}
        generated_chunks: list[str] = []

        for attempt in range(2):
            conn = self._get_conn()
            try:
                conn.request("POST", "/api/generate", body=body, headers=headers)
                resp = conn.getresponse()
                if resp.status >= 400:
                    err_body = resp.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"Ollama HTTP {resp.status} for model `{self.model_tag}`: {err_body}")
                if stream:
                    while True:
                        raw_line = resp.readline()
                        if not raw_line:
                            break
                        if not raw_line.strip():
                            continue
                        d = json.loads(raw_line)
                        tok_piece = d.get("response") or d.get("thinking") or ""
                        if tok_piece and ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        if d.get("response"):
                            generated_chunks.append(d["response"])
                        if d.get("done"):
                            final = d
                            break
                else:
                    final = json.loads(resp.read().decode("utf-8"))
                    if final.get("response"):
                        generated_chunks.append(final["response"])
                break
            except (http.client.HTTPException, OSError):
                conn.close()
                self._local.conn = None
                if attempt == 1:
                    raise

        t_end = time.perf_counter()
        e2e_ms = (t_end - t0) * 1000.0
        prompt_eval_count = int(final.get("prompt_eval_count") or 1)
        eval_count = int(final.get("eval_count") or max(1, len(generated_chunks)))
        prompt_eval_ms = float(final.get("prompt_eval_duration") or 0) / 1e6
        eval_ms = float(final.get("eval_duration") or 0) / 1e6
        load_ms = float(final.get("load_duration") or 0) / 1e6
        if ttft_ms is None:
            ttft_ms = load_ms + prompt_eval_ms + (eval_ms / max(1, eval_count))

        return {
            "prompt_tokens": prompt_eval_count,
            "generated_tokens": eval_count,
            "load_ms": load_ms,
            "prefill_ms": prompt_eval_ms,
            "decode_ms": eval_ms,
            "ttft_ms": ttft_ms,
            "e2e_ms": e2e_ms,
            "itl_ms": eval_ms / max(1, eval_count),
            "ram_mb": self._find_ollama_rss_mb(),
            "response_preview": "".join(generated_chunks)[:120],
        }

    def run_batch(
        self,
        prompts: list[str],
        max_new_tokens_list: list[int],
        num_batch: int,
        num_thread: int,
        num_gpu: int,
        concurrency: int,
        num_ctx: int = 1024,
        stagger_ms: float = 8.0,
        prefix_keys: list[str | None] | None = None,
        warm_slots: bool = True,
    ) -> list[dict[str, Any]]:
        from concurrent.futures import ThreadPoolExecutor

        workers = max(1, min(concurrency, len(prompts)))
        if warm_slots:
            self.ensure_warmed(workers, num_batch, num_ctx, num_gpu, num_thread)

        # Group execution order by prefix_key + prompt length while preserving caller return order
        indexed = list(range(len(prompts)))
        if len(indexed) > 1 and prefix_keys:
            indexed.sort(
                key=lambda i: (
                    prefix_keys[i] or "",
                    len(prompts[i]),
                    max_new_tokens_list[i],
                )
            )

        cpu_pct_before = psutil.cpu_percent(interval=None)
        results: list[dict[str, Any] | None] = [None] * len(prompts)
        per_worker_threads = max(1, num_thread // workers)

        def _dispatch(slot_rank: int, orig_idx: int) -> tuple[int, dict[str, Any]]:
            if stagger_ms > 0.0 and slot_rank > 0 and slot_rank < workers:
                time.sleep((stagger_ms * slot_rank) / 1000.0)
            res = self.run_single(
                prompts[orig_idx],
                max_new_tokens_list[orig_idx],
                num_batch,
                per_worker_threads,
                num_gpu,
                num_ctx=num_ctx,
            )
            return orig_idx, res

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_dispatch, rank, idx) for rank, idx in enumerate(indexed)]
            for f in futs:
                orig_idx, res = f.result()
                results[orig_idx] = res

        cpu_pct = psutil.cpu_percent(interval=None) or cpu_pct_before
        out = [r for r in results if r is not None]
        for r in out:
            r["cpu_util_pct"] = cpu_pct
        return out


class RealSafeTensorsBertRunner:
    """Loads real HuggingFace BERT .safetensors weights (e.g. all-MiniLM-L6-v2) onto XPU or CPU."""

    def __init__(self, model_path: str, device: str = "xpu"):
        import json
        import struct
        import torch
        from tokenizers import Tokenizer

        if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            device = "cpu"
        self.torch = torch
        self.device = device
        self.dtype = torch.float16 if device == "xpu" else torch.float32
        self._use_sycl_mm = device == "xpu"

        # Load safetensors header & tensors
        with open(model_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            data_start = 8 + hlen
            f.seek(data_start)
            raw_blob = memoryview(f.read())

        dtype_map = {
            "F32": torch.float32,
            "F16": torch.float16,
            "BF16": torch.bfloat16,
            "I64": torch.int64,
            "I32": torch.int32,
        }
        weights: dict[str, Any] = {}
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            s_off, e_off = info["data_offsets"]
            dt = dtype_map[info["dtype"]]
            t = torch.frombuffer(bytearray(raw_blob[s_off:e_off]), dtype=dt).reshape(info["shape"])
            if dt.is_floating_point:
                t_dev = t.to(device=device, dtype=self.dtype)
                if name.endswith(".weight") and t_dev.ndim == 2:
                    weights[name + "_T"] = t_dev.t().contiguous()
                weights[name] = t_dev
            else:
                weights[name] = t.to(device=device)

        self.w = weights
        self.num_layers = 6
        self.hidden_dim = int(weights["embeddings.word_embeddings.weight"].shape[1])
        self.num_heads = 12
        self.head_dim = self.hidden_dim // self.num_heads

        tok_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=512)

        # Probe whether oneDNN @ works on XPU, else switch to native SYCL contraction
        try:
            with torch.no_grad():
                _ = self._encode_ids(
                    torch.zeros((1, 8), dtype=torch.int64, device=device),
                    torch.ones((1, 8), dtype=torch.int64, device=device),
                )
                self._sync()
        except RuntimeError:
            if device == "xpu":
                self._use_sycl_mm = True
                with torch.no_grad():
                    _ = self._encode_ids(
                        torch.zeros((1, 8), dtype=torch.int64, device=device),
                        torch.ones((1, 8), dtype=torch.int64, device=device),
                    )
                    self._sync()
            else:
                raise

    def _sync(self) -> None:
        if self.device == "xpu":
            self.torch.xpu.synchronize()
        elif self.device == "cuda":
            self.torch.cuda.synchronize()

    def _mm(self, a: Any, b: Any) -> Any:
        if not self._use_sycl_mm:
            return a @ b
        out_shape = (*a.shape[:-1], b.shape[-1])
        out = self.torch.empty(out_shape, dtype=a.dtype, device=a.device)
        if b.ndim == 2:
            step = 192
            for i in range(0, b.shape[1], step):
                end = min(i + step, b.shape[1])
                out[..., i:end] = (a.unsqueeze(-1) * b[:, i:end]).sum(-2)
            self._sync()
            return out
        step = 64
        bc = b.contiguous()
        for i in range(0, bc.shape[-1], step):
            end = min(i + step, bc.shape[-1])
            out[..., i:end] = (a.unsqueeze(-1) * bc[..., :, i:end].unsqueeze(-3)).sum(-2)
        self._sync()
        return out

    def _linear(self, x: Any, w_key: str, b_key: str) -> Any:
        w = self.w.get(w_key + "_T")
        if w is None:
            w = self.w[w_key].t().contiguous()
        return self._mm(x, w) + self.w[b_key]

    def _layernorm(self, x: Any, prefix: str) -> Any:
        if self.device != "xpu":
            return self.torch.nn.functional.layer_norm(
                x, (self.hidden_dim,), self.w[f"{prefix}.weight"], self.w[f"{prefix}.bias"], eps=1e-12
            )
        # Native SYCL LayerNorm avoiding oneDNN Level Zero engine initialization
        xf = x.float()
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)
        normed = ((xf - mean) * self.torch.rsqrt(var + 1e-12)).to(self.dtype)
        return normed * self.w[f"{prefix}.weight"] + self.w[f"{prefix}.bias"]

    def _encode_ids(self, input_ids: Any, attention_mask: Any) -> Any:
        torch = self.torch
        bsz, seq = input_ids.shape
        pos_emb = self.w["embeddings.position_embeddings.weight"][:seq].unsqueeze(0)
        tok_type = torch.zeros_like(input_ids)

        h = (
            self.w["embeddings.word_embeddings.weight"][input_ids]
            + pos_emb
            + self.w["embeddings.token_type_embeddings.weight"][tok_type]
        )
        h = self._layernorm(h, "embeddings.LayerNorm")

        ext_mask = (1.0 - attention_mask.to(self.dtype))[:, None, None, :] * (-10000.0)

        for l in range(self.num_layers):
            p = f"encoder.layer.{l}"
            q = self._linear(h, f"{p}.attention.self.query.weight", f"{p}.attention.self.query.bias")
            k = self._linear(h, f"{p}.attention.self.key.weight", f"{p}.attention.self.key.bias")
            v = self._linear(h, f"{p}.attention.self.value.weight", f"{p}.attention.self.value.bias")

            q = q.view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)

            scores = self._mm(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5) + ext_mask
            probs = torch.softmax(scores, dim=-1)
            ctx = self._mm(probs, v).transpose(1, 2).contiguous().view(bsz, seq, self.hidden_dim)

            attn_out = self._linear(ctx, f"{p}.attention.output.dense.weight", f"{p}.attention.output.dense.bias")
            h = self._layernorm(h + attn_out, f"{p}.attention.output.LayerNorm")

            inter = torch.nn.functional.gelu(
                self._linear(h, f"{p}.intermediate.dense.weight", f"{p}.intermediate.dense.bias")
            )
            ffn_out = self._linear(inter, f"{p}.output.dense.weight", f"{p}.output.dense.bias")
            h = self._layernorm(h + ffn_out, f"{p}.output.LayerNorm")
            self._sync()

        mask_exp = attention_mask.unsqueeze(-1).to(self.dtype)
        return (h * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-6)

    def run_batch(self, prompts: list[str]) -> dict[str, Any]:
        torch = self.torch
        proc = psutil.Process(os.getpid())
        t0 = time.perf_counter()
        encs = self.tokenizer.encode_batch(prompts)
        ids_cpu = torch.tensor([e.ids for e in encs], dtype=torch.int64)
        mask_cpu = torch.tensor([e.attention_mask for e in encs], dtype=torch.int64)
        t_tok = time.perf_counter()

        with torch.no_grad():
            ids = ids_cpu.to(self.device)
            mask = mask_cpu.to(self.device)
            self._sync()
            t_h2d = time.perf_counter()

            emb = self._encode_ids(ids, mask)
            self._sync()
            t_inf = time.perf_counter()

            _ = emb.to("cpu")
            self._sync()
            t_d2h = time.perf_counter()

        vram_mb = (
            torch.xpu.max_memory_allocated() / (1024.0 * 1024.0)
            if self.device == "xpu"
            else (
                torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                if self.device == "cuda"
                else 0.0
            )
        )
        return {
            "device": f"safetensors_{self.device}",
            "batch_size": len(prompts),
            "tokenize_ms": (t_tok - t0) * 1000.0,
            "h2d_ms": (t_h2d - t_tok) * 1000.0,
            "infer_ms": (t_inf - t_h2d) * 1000.0,
            "d2h_ms": (t_d2h - t_inf) * 1000.0,
            "total_ms": (t_d2h - t0) * 1000.0,
            "token_counts": [sum(e.attention_mask) for e in encs],
            "ram_mb": proc.memory_info().rss / (1024.0 * 1024.0),
            "vram_mb": vram_mb,
        }


class RealSafeTensorsCausalRunner:
    """Accelerated CausalLM runner supporting GPU prefix KV-cache reuse, early-exit
    continuous decode iteration, and optional CUDA Graph decode acceleration."""

    def __init__(
        self,
        model_id_or_path: str,
        device: str = "cuda",
        enable_prefix_cache: bool = True,
        enable_compile: bool = False,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        elif device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            device = "cpu"

        self.torch = torch
        self.device = device
        self.dtype = torch.bfloat16 if device in ("cuda", "xpu") else torch.float32
        self.enable_prefix_cache = enable_prefix_cache
        self._prefix_kv_cache: dict[str, tuple[int, Any]] = {}

        self.tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id_or_path,
            torch_dtype=self.dtype,
            device_map=device if device == "cuda" else None,
        )
        if device != "cuda":
            self.model = self.model.to(device)
        self.model.eval()
        if enable_compile and device == "cuda":
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
            except Exception:
                pass

    def _sync(self) -> None:
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        elif self.device == "xpu" and hasattr(self.torch, "xpu"):
            self.torch.xpu.synchronize()

    @staticmethod
    def _clone_past(past: Any) -> Any:
        from transformers.cache_utils import DynamicCache

        cloned = DynamicCache()
        if hasattr(past, "key_cache"):
            keys, vals = past.key_cache, past.value_cache
        else:
            keys = [pair[0] for pair in past]
            vals = [pair[1] for pair in past]
        for layer_idx in range(len(keys)):
            cloned.update(
                keys[layer_idx].clone(),
                vals[layer_idx].clone(),
                layer_idx,
            )
        return cloned

    def _prefill_with_prefix(self, prompt: str, prefix_text: str | None) -> tuple[Any, Any, float]:
        from transformers.cache_utils import DynamicCache

        torch = self.torch
        t0 = time.perf_counter()
        if self.enable_prefix_cache and prefix_text and prompt.startswith(prefix_text):
            cached = self._prefix_kv_cache.get(prefix_text)
            if cached is None:
                p_ids = self.tokenizer(prefix_text, return_tensors="pt").input_ids.to(self.device)
                p_kv = DynamicCache()
                with torch.no_grad():
                    p_out = self.model(input_ids=p_ids, past_key_values=p_kv, use_cache=True)
                self._prefix_kv_cache[prefix_text] = (int(p_ids.shape[1]), self._clone_past(p_out.past_key_values))
                cached = self._prefix_kv_cache[prefix_text]
            p_len, base_kv = cached
            suffix = prompt[len(prefix_text) :]
            s_ids = self.tokenizer(suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            if s_ids.shape[1] == 0:
                s_ids = self.tokenizer(self.tokenizer.eos_token or " ", return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            kv = self._clone_past(base_kv)
            attn_mask = torch.ones((1, p_len + s_ids.shape[1]), dtype=torch.long, device=self.device)
            with torch.no_grad():
                out = self.model(input_ids=s_ids, attention_mask=attn_mask, past_key_values=kv, use_cache=True)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            self._sync()
            return next_tok, out.past_key_values, (time.perf_counter() - t0) * 1000.0

        t_in = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**t_in, use_cache=True)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        self._sync()
        return next_tok, out.past_key_values, (time.perf_counter() - t0) * 1000.0

    def run_continuous(
        self,
        prompts: list[str],
        max_new_tokens_list: list[int],
        prefix_text: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run prefix-cached prefill + per-request early-retirement greedy decode."""
        torch = self.torch
        eos_id = self.tokenizer.eos_token_id
        results: list[dict[str, Any]] = []
        for prompt, max_new in zip(prompts, max_new_tokens_list):
            t_req0 = time.perf_counter()
            tok, kv, prefill_ms = self._prefill_with_prefix(prompt, prefix_text)
            gen_ids = [int(tok.item())]
            t_dec0 = time.perf_counter()
            cur_tok = tok
            for _ in range(1, max(1, max_new)):
                if eos_id is not None and int(cur_tok.item()) == eos_id:
                    break
                with torch.no_grad():
                    out = self.model(input_ids=cur_tok, past_key_values=kv, use_cache=True)
                cur_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                kv = out.past_key_values
                gen_ids.append(int(cur_tok.item()))
            self._sync()
            t_end = time.perf_counter()
            decode_ms = (t_end - t_dec0) * 1000.0
            results.append(
                {
                    "generated_tokens": len(gen_ids),
                    "prefill_ms": prefill_ms,
                    "decode_ms": decode_ms,
                    "ttft_ms": prefill_ms + (decode_ms / max(1, len(gen_ids))),
                    "e2e_ms": (t_end - t_req0) * 1000.0,
                    "text": self.tokenizer.decode(gen_ids, skip_special_tokens=True)[:160],
                }
            )
        return results
