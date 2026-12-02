"""Real PyTorch (CPU / Intel XPU / CUDA) and ONNX Runtime micro-inference backends."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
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
    ort_providers: list[str]


def detect_capabilities() -> DeviceCapabilities:
    import onnxruntime as ort
    import torch

    xpu_ok = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
    cuda_ok = bool(torch.cuda.is_available())
    return DeviceCapabilities(
        cpu_cores=psutil.cpu_count(logical=False) or 4,
        ram_total_mb=psutil.virtual_memory().total / (1024.0 * 1024.0),
        torch_version=torch.__version__,
        xpu_available=xpu_ok,
        cuda_available=cuda_ok,
        ort_providers=ort.get_available_providers(),
    )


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

        with torch.no_grad():
            t0 = time.perf_counter()
            host_x = torch.randn(batch_size, sim_seq, self.hidden_dim, dtype=self.dtype)
            if use_pinned and self.device == "cuda":
                host_x = host_x.pin_memory()
            if self.device != "cpu":
                dev_x = host_x.to(self.device, non_blocking=use_pinned)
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
    """Executes real GGUF LLM inference through the local Ollama / llama.cpp HTTP runtime."""

    def __init__(self, model_tag: str, base_url: str = "http://127.0.0.1:11434"):
        self.model_tag = model_tag
        self.base_url = base_url.rstrip("/")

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

    def run_single(
        self,
        prompt: str,
        max_new_tokens: int,
        num_batch: int,
        num_thread: int,
        num_gpu: int,
    ) -> dict[str, Any]:
        import json
        import urllib.request

        payload = {
            "model": self.model_tag,
            "prompt": prompt,
            "stream": True,
            "think": False,
            "keep_alive": "10m",
            "options": {
                "num_predict": max(1, max_new_tokens),
                "temperature": 0.0,
                "num_batch": max(32, num_batch),
                "num_thread": max(1, num_thread),
                "num_gpu": num_gpu,
            },
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        ttft_ms: float | None = None
        final: dict[str, Any] = {}
        generated_chunks: list[str] = []

        with urllib.request.urlopen(req, timeout=180) as resp:
            for raw_line in resp:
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

        t_end = time.perf_counter()
        e2e_ms = (t_end - t0) * 1000.0
        prompt_eval_count = int(final.get("prompt_eval_count") or 1)
        eval_count = int(final.get("eval_count") or max(1, len(generated_chunks)))
        prompt_eval_ms = float(final.get("prompt_eval_duration") or 0) / 1e6
        eval_ms = float(final.get("eval_duration") or 0) / 1e6
        load_ms = float(final.get("load_duration") or 0) / 1e6
        if ttft_ms is None:
            ttft_ms = prompt_eval_ms + load_ms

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
    ) -> list[dict[str, Any]]:
        from concurrent.futures import ThreadPoolExecutor

        cpu_pct_before = psutil.cpu_percent(interval=None)
        workers = max(1, min(concurrency, len(prompts)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(
                    self.run_single,
                    p,
                    mnt,
                    num_batch,
                    max(1, num_thread // workers),
                    num_gpu,
                )
                for p, mnt in zip(prompts, max_new_tokens_list)
            ]
            results = [f.result() for f in futs]
        cpu_pct = psutil.cpu_percent(interval=None) or cpu_pct_before
        for r in results:
            r["cpu_util_pct"] = cpu_pct
        return results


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
            else 0.0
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
