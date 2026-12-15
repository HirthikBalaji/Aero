"""Model analysis & upstream AirLLM architecture compatibility resolver."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Exact architecture overrides verified in upstream lyogavin/airllm/auto_model.py
AIRLLM_ARCH_OVERRIDES: dict[str, str] = {
    "ChatGLMModel": "AirLLMChatGLM",
    "ChatGLMForConditionalGeneration": "AirLLMChatGLM",
    "QWenLMHeadModel": "AirLLMQWen",
    "BaichuanForCausalLM": "AirLLMBaichuan",
    "BaiChuanForCausalLM": "AirLLMBaichuan",
    "InternLMForCausalLM": "AirLLMInternLM",
    "KimiK3ForConditionalGeneration": "AirLLMKimiK3",
    "Qwen3_5ForConditionalGeneration": "AirLLMQwen3_5",
    "Qwen4ExpForConditionalGeneration": "AirLLMQwen4Exp",
}
AIRLLM_MLX_ARCHITECTURES: set[str] = {"LlamaForCausalLM", "MistralForCausalLM"}


@dataclass
class ModelAnalysis:
    name: str
    path_or_id: str
    format: str  # pytorch | safetensors | gguf | onnx | synthetic
    architecture: str
    parameter_count_millions: float
    weight_size_mb: float
    num_layers: int
    hidden_dim: int
    intermediate_dim: int
    num_heads: int
    num_kv_heads: int
    vocab_size: int
    context_length: int
    bytes_per_param: float
    precision: str
    tie_word_embeddings: bool = False
    is_moe: bool = False
    num_experts: int = 1
    active_experts: int = 1
    airllm_class: str = "AirLLMBaseModel"
    airllm_supported: bool = True
    airllm_notes: str = ""
    has_ollama_tag: bool = False
    provenance: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _dtype_bytes_and_name(raw_dtype: Any) -> tuple[float, str]:
    s = str(raw_dtype or "").lower()
    if "bfloat16" in s or "bf16" in s:
        return 2.0, "BF16"
    if "float16" in s or "fp16" in s or "f16" in s:
        return 2.0, "FP16"
    if "float32" in s or "fp32" in s or "f32" in s:
        return 4.0, "FP32"
    if "q4" in s or "4bit" in s or "nf4" in s or "int4" in s:
        return 0.58, "4bit"
    if "q8" in s or "8bit" in s or "fp8" in s:
        return 1.05, "8bit"
    return 2.0, "BF16"


class ModelAnalyzer:
    """Extracts architectural & footprint parameters from model descriptors or local configs."""

    def analyze(
        self,
        model_desc: dict[str, Any] | None = None,
        model_spec: str | None = None,
        os_name: str = "linux",
    ) -> ModelAnalysis:
        desc = dict(model_desc or {})
        raw_path = str(desc.get("path") or model_spec or desc.get("name") or "synthetic:1500")
        name = str(desc.get("name") or Path(raw_path).name or raw_path)

        cfg_data: dict[str, Any] = {}
        index_weight_bytes = 0
        cfg_measured = False

        local_dir: Path | None = None
        if raw_path and not raw_path.startswith(("synthetic:", "ollama:")):
            p = Path(raw_path)
            if p.is_dir():
                local_dir = p
            elif p.is_file() and p.parent.is_dir():
                local_dir = p.parent

        if local_dir and (local_dir / "config.json").exists():
            try:
                cfg_data = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
                cfg_measured = True
            except Exception:
                cfg_data = {}

        if local_dir:
            for st_idx in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
                idx_file = local_dir / st_idx
                if idx_file.exists():
                    try:
                        meta = json.loads(idx_file.read_text(encoding="utf-8")).get("metadata") or {}
                        index_weight_bytes = int(meta.get("total_size", 0))
                    except Exception:
                        pass
                    break
            if index_weight_bytes == 0 and (local_dir / "model.safetensors").exists():
                index_weight_bytes = (local_dir / "model.safetensors").stat().st_size

        # Extract architecture / shape parameters prioritizing measured HF config, then descriptor
        text_cfg = cfg_data.get("text_config") or cfg_data
        archs = cfg_data.get("architectures") or []
        arch = str(archs[0] if archs else desc.get("architecture") or "LlamaForCausalLM")

        num_layers = int(text_cfg.get("num_hidden_layers") or desc.get("num_layers") or 32)
        hidden_dim = int(text_cfg.get("hidden_size") or desc.get("hidden_dim") or 2048)
        inter_dim = int(text_cfg.get("intermediate_size") or (hidden_dim * 4))
        num_heads = int(text_cfg.get("num_attention_heads") or desc.get("num_heads") or max(1, hidden_dim // 128))
        num_kv_heads = int(text_cfg.get("num_key_value_heads") or desc.get("num_kv_heads") or max(1, num_heads // 2))
        vocab_size = int(text_cfg.get("vocab_size") or 32000)
        ctx_len = int(text_cfg.get("max_position_embeddings") or desc.get("context_length") or 4096)
        tie_emb = bool(text_cfg.get("tie_word_embeddings", cfg_data.get("tie_word_embeddings", False)))

        num_experts = int(text_cfg.get("num_local_experts") or text_cfg.get("num_experts") or 1)
        active_experts = int(text_cfg.get("num_experts_per_tok") or 1)
        is_moe = num_experts > 1

        if cfg_data and ("torch_dtype" in text_cfg or "dtype" in text_cfg):
            bpp, precision = _dtype_bytes_and_name(text_cfg.get("torch_dtype") or text_cfg.get("dtype"))
        else:
            bpp = float(desc.get("bytes_per_param") or 0.0)
            precision = str(desc.get("quantization") or "")
            if bpp <= 0.0:
                bpp, precision = _dtype_bytes_and_name(precision or "BF16")
            if not precision:
                _, precision = _dtype_bytes_and_name(bpp)

        params_m = float(desc.get("parameter_count_millions") or 0.0)
        if cfg_measured and params_m <= 0.0:
            # Estimate parameter count from actual HF config geometry
            head_dim = hidden_dim / max(1, num_heads)
            qkv_o = (hidden_dim * hidden_dim) + 2.0 * (hidden_dim * num_kv_heads * head_dim) + (hidden_dim * hidden_dim)
            mlp_mult = 3.0 if "llama" in arch.lower() or "qwen" in arch.lower() or "mistral" in arch.lower() else 2.0
            mlp = mlp_mult * hidden_dim * inter_dim * num_experts
            emb = vocab_size * hidden_dim * (1.0 if tie_emb else 2.0)
            params_m = (num_layers * (qkv_o + mlp) + emb) / 1e6
        if params_m <= 0.0:
            params_m = 1500.0

        if index_weight_bytes > 0:
            weight_mb = index_weight_bytes / (1024.0 * 1024.0)
            weight_prov = "measured"
        elif float(desc.get("weight_size_mb") or 0.0) > 0.0:
            weight_mb = float(desc["weight_size_mb"])
            weight_prov = "measured" if str(desc.get("format", "")).lower() in ("gguf", "onnx", "pytorch") and Path(raw_path).exists() else "estimated"
        else:
            weight_mb = (params_m * 1e6 * bpp) / (1024.0 * 1024.0)
            weight_prov = "estimated"

        fmt = str(desc.get("format") or "").lower()
        if not fmt:
            if raw_path.endswith(".gguf") or raw_path.startswith("ollama:"):
                fmt = "gguf"
            elif raw_path.endswith(".onnx"):
                fmt = "onnx"
            else:
                fmt = "safetensors" if local_dir else "pytorch"

        # Determine AirLLM format + architecture compatibility
        airllm_class = AIRLLM_ARCH_OVERRIDES.get(arch, "AirLLMBaseModel")
        airllm_supported = True
        notes = f"Routed via {airllm_class}."
        if fmt == "onnx":
            airllm_supported = False
            notes = "ONNX static graphs do not use AirLLM PyTorch layer hooks; use ONNX Runtime."
        elif fmt == "gguf":
            airllm_supported = False
            notes = "GGUF checkpoints already support mmap/partial GPU offload in llama.cpp/Ollama without Safetensors resharding."
        elif "bert" in arch.lower() or "encoder" in arch.lower():
            airllm_supported = False
            notes = "Encoder-only BERT/embedding architecture is outside AirLLM CausalLM streaming."
        elif os_name == "darwin" and arch not in AIRLLM_MLX_ARCHITECTURES:
            airllm_supported = False
            notes = f"macOS MLX AirLLM supports Llama/Mistral only ({arch} unsupported on MLX)."

        return ModelAnalysis(
            name=name,
            path_or_id=raw_path,
            format=fmt,
            architecture=arch,
            parameter_count_millions=round(params_m, 2),
            weight_size_mb=round(weight_mb, 2),
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            intermediate_dim=inter_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            vocab_size=vocab_size,
            context_length=ctx_len,
            bytes_per_param=bpp,
            precision=precision,
            tie_word_embeddings=tie_emb,
            is_moe=is_moe,
            num_experts=num_experts,
            active_experts=active_experts,
            airllm_class=airllm_class,
            airllm_supported=airllm_supported,
            airllm_notes=notes,
            has_ollama_tag=bool((desc.get("metadata") or {}).get("ollama.model") or raw_path.startswith("ollama:")),
            provenance={
                "architecture_shape": "measured" if cfg_measured or fmt == "gguf" else "estimated",
                "weight_size_mb": weight_prov,
                "parameter_count": "measured" if cfg_measured else "estimated",
            },
        )
