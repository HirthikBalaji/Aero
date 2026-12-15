"""Generate AAIE integration architecture, execution lifecycle, memory flow, and backend flowchart figures."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def _box(ax, x, y, w, h, title, body="", fc="#F8FAFC", ec="#1D4ED8", title_color="#0F172A", fs=9):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=fs - 1.5, color="#334155")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=title_color)


def _arrow(ax, x1, y1, x2, y2, color="#334155"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, shrinkA=2, shrinkB=2))


def generate_all(out_dir: Path = Path("docs/diagrams")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: AERO + AAIE Integration Architecture
    fig, ax = plt.subplots(figsize=(12, 6.8), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.96, "AERO + AirLLM Intelligence Engine (AAIE) Integration Architecture", ha="center", va="center", fontsize=13, fontweight="bold", color="#0F172A")

    _box(ax, 0.04, 0.78, 0.28, 0.12, "CLI / YAML Config / PyO3 API", "aero run | aero plan | aero doctor\nexperiment.yaml (optional airllm:)", "#EFF6FF", "#1D4ED8")
    _box(ax, 0.36, 0.78, 0.28, 0.12, "AERO Scheduler & Controller", "LengthBucketed | Tail-Skew Guard\nPrefixKvCache | Continuous Timing", "#F0FDF4", "#15803D")
    _box(ax, 0.68, 0.78, 0.28, 0.12, "Profiler & Analyzer + Review", "6 Core Stages + StorageIoBound\n95% CI + Accept/Reject Proposals", "#FEFCE8", "#B45309")

    _arrow(ax, 0.32, 0.84, 0.36, 0.84)
    _arrow(ax, 0.64, 0.84, 0.68, 0.84)

    # AAIE Container
    outer = FancyBboxPatch((0.04, 0.28), 0.92, 0.43, boxstyle="round,pad=0.015,rounding_size=0.02", facecolor="#F8FAFC", edgecolor="#0F172A", linewidth=1.8, linestyle="--")
    ax.add_patch(outer)
    ax.text(0.5, 0.685, "AERO AirLLM Intelligence Engine (AAIE)", ha="center", va="center", fontsize=11, fontweight="bold", color="#1E3A8A")

    _box(ax, 0.06, 0.50, 0.20, 0.14, "HardwareCapabilityDetector", "CUDA / XPU / MPS / CPU\nStorage MB/s + AirLLM Audit", "#EEF2FF", "#4338CA", fs=8.5)
    _box(ax, 0.29, 0.50, 0.20, 0.14, "ModelAnalyzer & Estimator", "Shapes, Quant, MoE Experts\nWeights+KV+Act+Overhead", "#EEF2FF", "#4338CA", fs=8.5)
    _box(ax, 0.52, 0.50, 0.20, 0.14, "ExecutionPlanner", "GPU vs CPU vs AirLLM\nProvenance & Warnings", "#ECFEFF", "#0E7490", fs=8.5)
    _box(ax, 0.75, 0.50, 0.19, 0.14, "AdaptiveOptimizer", "EWMA History Priors\nRegime + Prefetch Benefit", "#ECFDF5", "#047857", fs=8.5)

    _box(ax, 0.06, 0.31, 0.28, 0.13, "MemoryMonitor & CacheManager", "Residency Map + Fragmentation\nBounded LRU Shard Cache + Lock", "#FFF7ED", "#C2410C", fs=8.5)
    _box(ax, 0.36, 0.31, 0.28, 0.13, "LayerStreamingCoordinator", "Sequential | BoundedQueue | Adaptive\nPinned Prefetch + Clean Eviction", "#FFF7ED", "#C2410C", fs=8.5)
    _box(ax, 0.66, 0.31, 0.28, 0.13, "AirLLMPerformanceProfiler", "Non-Double-Counted Async Overlap\n15 Granular Metrics -> 6 Stages", "#FEF2F2", "#B91C1C", fs=8.5)

    _arrow(ax, 0.26, 0.57, 0.29, 0.57)
    _arrow(ax, 0.49, 0.57, 0.52, 0.57)
    _arrow(ax, 0.75, 0.57, 0.72, 0.57)
    _arrow(ax, 0.50, 0.78, 0.50, 0.71)
    _arrow(ax, 0.62, 0.50, 0.50, 0.44)
    _arrow(ax, 0.34, 0.375, 0.36, 0.375)
    _arrow(ax, 0.64, 0.375, 0.66, 0.375)
    _arrow(ax, 0.80, 0.44, 0.84, 0.50)

    # Bottom Execution Backends
    _box(ax, 0.04, 0.06, 0.21, 0.15, "Upstream AirLLM", "AutoModel / AirLLMBaseModel\nLayer Hooks (CUDA/CPU/MPS)", "#FEF3C7", "#B45309", fs=8.5)
    _box(ax, 0.29, 0.06, 0.21, 0.15, "PyTorch CUDA / XPU / CPU", "BF16 CUDA-Graph / SYCL\nFull or Hybrid Resident", "#E0F2FE", "#0369A1", fs=8.5)
    _box(ax, 0.54, 0.06, 0.20, 0.15, "GGUF / Ollama", "llama.cpp mmap / Q4_K_M\nPre-warmed Slot Pacing", "#E0F2FE", "#0369A1", fs=8.5)
    _box(ax, 0.78, 0.06, 0.18, 0.15, "ONNX Runtime", "ORT CPU / CUDA EP\nLength-Bucketed Graph", "#E0F2FE", "#0369A1", fs=8.5)

    _arrow(ax, 0.45, 0.31, 0.15, 0.21)
    _arrow(ax, 0.56, 0.50, 0.40, 0.21)
    _arrow(ax, 0.60, 0.50, 0.64, 0.21)
    _arrow(ax, 0.65, 0.50, 0.86, 0.21)

    plt.tight_layout()
    fig.savefig(out_dir / "aaie_integration_architecture.png", dpi=180)
    plt.close(fig)

    # Figure 2: Lifecycle + Memory Flow + Decision Tree
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2), dpi=180)
    for a in axes:
        a.set_xlim(0, 1)
        a.set_ylim(0, 1)
        a.axis("off")

    ax0 = axes[0]
    ax0.text(0.5, 0.95, "Layer-Wise Execution & Memory Lifecycle", ha="center", va="center", fontsize=11.5, fontweight="bold")
    stages = [
        ("1. Queue Wait & Plan", "Inspect RAM/VRAM/Disk + Prefetch Policy", "#EFF6FF", "#1D4ED8"),
        ("2. Model Init (Meta Device)", "Skeleton instantiated with near-zero RAM/VRAM", "#EEF2FF", "#4338CA"),
        ("3. Shard Load (Disk -> CPU)", "Read .safetensors shard (async prefetch overlap)", "#FFF7ED", "#C2410C"),
        ("4. H2D Transfer (Pinned/Async)", "Materialize single layer (+ active KV/activations)", "#FEFCE8", "#B45309"),
        ("5. Layer Compute (Prefill/Decode)", "Execute transformer block; update Prefetch depth", "#F0FDF4", "#15803D"),
        ("6. Layer Release & Clean Memory", "Reset params -> 'meta'; flush CUDA/XPU/gc cache", "#FEF2F2", "#B91C1C"),
        ("7. D2H Transfer & Sync", "Record 6 stages + 15 AirLLM metrics (zero dbl-cnt)", "#F1F5F9", "#334155"),
    ]
    y = 0.82
    for idx, (t, b, fc, ec) in enumerate(stages):
        _box(ax0, 0.08, y, 0.84, 0.095, t, b, fc, ec, fs=8.5)
        if idx < len(stages) - 1:
            _arrow(ax0, 0.5, y, 0.5, y - 0.025)
        y -= 0.12

    ax1 = axes[1]
    ax1.text(0.5, 0.95, "AAIE Explainable Backend Selection Flowchart", ha="center", va="center", fontsize=11.5, fontweight="bold")
    _box(ax1, 0.12, 0.81, 0.76, 0.09, "Inspect Hardware + Model + Prompt/Gen", "Measure RAM, VRAM, Storage MB/s, Arch, Quant", "#EFF6FF", "#1D4ED8", fs=8.5)
    _box(ax1, 0.12, 0.65, 0.76, 0.09, "Fits Accelerator VRAM (weights + KV + act + ctx)?", "Check measured free VRAM * 0.90 threshold", "#FEFCE8", "#B45309", fs=8.5)
    _box(ax1, 0.04, 0.47, 0.40, 0.10, "YES -> Conventional GPU", "pytorch_cuda / pytorch_xpu\nollama / onnxruntime", "#F0FDF4", "#15803D", fs=8)
    _box(ax1, 0.52, 0.47, 0.44, 0.10, "NO -> UMA & Fits System RAM?", "Intel Arc / MPS shared memory check", "#FFF7ED", "#C2410C", fs=8)
    _box(ax1, 0.04, 0.27, 0.40, 0.11, "UMA Fits RAM -> No Streaming", "Quantized in-RAM beats disk I/O\n(Emit UMA advisory warning)", "#E0F2FE", "#0369A1", fs=8)
    _box(ax1, 0.52, 0.27, 0.44, 0.11, "AirLLM Ready + Disk OK + Budget OK?", "Verify package, arch, device, free disk", "#EEF2FF", "#4338CA", fs=8)
    _box(ax1, 0.52, 0.07, 0.44, 0.11, "Select `airllm` (or Safe Fallback)", "Layer-wise streaming w/ bounded prefetch\nor compatible AERO backend + warning", "#FEF3C7", "#B45309", fs=8)

    _arrow(ax1, 0.50, 0.81, 0.50, 0.74)
    _arrow(ax1, 0.32, 0.65, 0.24, 0.57)
    _arrow(ax1, 0.68, 0.65, 0.74, 0.57)
    _arrow(ax1, 0.56, 0.47, 0.30, 0.38)
    _arrow(ax1, 0.74, 0.47, 0.74, 0.38)
    _arrow(ax1, 0.74, 0.27, 0.74, 0.18)

    plt.tight_layout()
    fig.savefig(out_dir / "aaie_lifecycle_memory_flowchart.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    generate_all()
    print("Generated AAIE diagrams in docs/diagrams/")
