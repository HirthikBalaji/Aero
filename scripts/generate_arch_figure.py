#!/usr/bin/env python3
"""Generate clean, collision-free Figure 1 (AERO Architecture) for the technical report."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def draw_box(ax, x, y, w, h, title, subtitle, fc, ec, title_color="#0F172A", sub_color="#334155", title_fs=10.2, sub_fs=8.2, lw=1.6):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.31, subtitle, ha="center", va="center",
                fontsize=sub_fs, color=sub_color, linespacing=1.32, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, p1, p2, color="#1E293B", lw=1.7, rad=0.0, ls="-", label=None, lx=0, ly=0, lfs=8.0):
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        color=color, linewidth=lw, linestyle=ls, zorder=5
    )
    ax.add_patch(arr)
    if label:
        ax.text(lx, ly, label, ha="center", va="center", fontsize=lfs,
                color=color, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="none", alpha=0.95),
                zorder=6)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    paper_dir = repo_root / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(14.0, 7.8), dpi=300)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # Tier 1: Entrypoint / CLI + Workload Inputs (top row: y=6.45..7.45)
    draw_box(
        ax, 0.45, 6.45, 3.65, 0.95,
        "Workloads & SLA Targets",
        "workload_*.json, p95 / p99 / TTFT limits\nModels (.gguf, .onnx, .safetensors)",
        fc="#F1F5F9", ec="#64748B", title_fs=10.0, sub_fs=8.2
    )
    draw_box(
        ax, 4.55, 6.45, 9.00, 0.95,
        "AERO CLI & HTTP Server (aero-cli)",
        "run   |   profile   |   apply   |   inspect   |   doctor   |   serve",
        fc="#DBEAFE", ec="#1D4ED8", title_color="#1E3A8A", sub_color="#1E40AF", title_fs=11.0, sub_fs=9.2
    )

    # Outer grouping band for Core Runtime (y=2.45..5.90)
    runtime_bg = FancyBboxPatch(
        (0.35, 2.45), 13.30, 3.45,
        boxstyle="round,pad=0.02,rounding_size=0.18",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=1.2, linestyle="--", zorder=1
    )
    ax.add_patch(runtime_bg)
    ax.text(2.55, 5.62, "AERO Closed-Loop Runtime & Optimization Pipeline (Rust Workspace)",
            ha="left", va="center", fontsize=9.4, fontweight="bold", color="#475569", zorder=2)

    # Tier 2: 4 Core Subsystems in Clean Left-to-Right Pipeline (y=2.75..4.75)
    y2, h2, w2 = 2.75, 2.00, 2.85
    xs = [0.55, 3.85, 7.15, 10.45]

    draw_box(
        ax, xs[0], y2, w2, h2,
        "1. Profiling",
        "aero-profiler\nProbes CPU / RAM / GPU\nRecords 6 stages:\nQueue, H2D, Prefill,\nDecode, D2H, Sync",
        fc="#EFF6FF", ec="#2563EB", title_fs=10.2, sub_fs=8.1
    )
    draw_box(
        ax, xs[1], y2, w2, h2,
        "2. Bottleneck Diagnosis",
        "aero-analyzer\nComputes stage shares\n& roofline ridge point (I*)\nClassifies 9 bottlenecks\nwith severity & evidence",
        fc="#EFF6FF", ec="#2563EB", title_fs=10.2, sub_fs=8.1
    )
    draw_box(
        ax, xs[2], y2, w2, h2,
        "3. Adaptive Scheduling",
        "aero-scheduler\nLength-bucketed batching\nConcurrency & placement\nPrefixKvCache (LRU)\nClosed-loop SLA guard",
        fc="#EEF2FF", ec="#4F46E5", title_fs=10.2, sub_fs=8.1
    )
    draw_box(
        ax, xs[3], y2, w2, h2,
        "4. Benchmark & Proposals",
        "aero-benchmark\nMulti-trial 95% CI sweeps\nFilters out SLA failures\nGenerates Accept / Reject\noptimization proposals",
        fc="#ECFDF5", ec="#059669", title_fs=9.9, sub_fs=8.1
    )

    # Tier 3: Adapters, Real Backends, and Proposal Review (y=0.35..1.80)
    y3, h3 = 0.35, 1.45
    draw_box(
        ax, 0.45, y3, 3.25, h3,
        "Model Inspectors",
        "aero-adapters\nGGUF v2/v3, ONNX graphs,\nSafeTensors, Ollama manifests",
        fc="#F8FAFC", ec="#475569", title_fs=10.0, sub_fs=8.1
    )
    draw_box(
        ax, 4.10, y3, 5.45, h3,
        "Real Model Execution Backends",
        "NVIDIA H100 CUDA (sm_90, cuBLAS, ORT-CUDA, PyTorch BF16)\nIntel Arc XPU (SYCL)  |  ONNX Runtime CPU  |  Ollama GGUF",
        fc="#FFF7ED", ec="#D97706", title_color="#7C2D12", sub_color="#9A3412", title_fs=10.0, sub_fs=8.1
    )
    draw_box(
        ax, 9.95, y3, 3.60, h3,
        "Proposal Review & Governance",
        "React Observatory UI  |  report.md\naero apply -> .aero/active_policy.json\n(No silent code modification)",
        fc="#ECFDF5", ec="#15803D", title_color="#14532D", sub_color="#166534", title_fs=10.0, sub_fs=8.1
    )

    # Arrows: Tier 1 -> Tier 2 (clean vertical / non-overlapping)
    draw_arrow(ax, (4.10, 6.92), (4.55, 6.92), color="#475569")
    draw_arrow(ax, (2.25, 6.45), (2.25, 4.78), color="#475569", label="trace & SLAs", lx=1.50, ly=6.12, lfs=7.8)
    draw_arrow(ax, (8.55, 6.45), (8.55, 4.78), color="#4F46E5", label="execute", lx=9.08, ly=6.12, lfs=7.8)
    draw_arrow(ax, (11.88, 6.45), (11.88, 4.78), color="#059669", label="profile", lx=12.38, ly=6.12, lfs=7.8)

    # Arrows: Tier 2 left-to-right pipeline
    draw_arrow(ax, (xs[0] + w2, y2 + h2 / 2), (xs[1], y2 + h2 / 2), color="#1D4ED8")
    draw_arrow(ax, (xs[1] + w2, y2 + h2 / 2), (xs[2], y2 + h2 / 2), color="#4F46E5")
    draw_arrow(ax, (xs[2] + w2, y2 + h2 / 2), (xs[3], y2 + h2 / 2), color="#059669")

    # Closed-loop feedback arc strictly inside [4.75 .. 5.45] below the header text (5.62)
    draw_arrow(
        ax, (xs[2] + w2 * 0.42, y2 + h2), (xs[0] + w2 * 0.55, y2 + h2),
        color="#4F46E5", lw=1.5, rad=0.16, ls="--",
        label="Closed-loop telemetry & SLA-slack feedback", lx=5.28, ly=5.27, lfs=8.0
    )

    # Arrows: Tier 2 <-> Tier 3 (cleanly spaced labels)
    draw_arrow(ax, (1.98, 1.80), (1.98, 2.75), color="#475569", label="model metadata", lx=1.22, ly=2.14, lfs=7.8)
    draw_arrow(ax, (5.75, 1.80), (2.55, 2.75), color="#D97706", ls="--", label="6-stage timings", lx=4.15, ly=2.14, lfs=7.8)
    draw_arrow(ax, (8.30, 2.75), (7.60, 1.80), color="#D97706", label="batch & placement", lx=8.72, ly=2.14, lfs=7.8)
    draw_arrow(ax, (11.88, 2.75), (11.88, 1.80), color="#15803D", label="proposals.json", lx=12.68, ly=2.14, lfs=7.8)

    out_png = paper_dir / "fig_aero_architecture.png"
    out_pdf = paper_dir / "fig_aero_architecture.pdf"
    fig.savefig(out_png, bbox_inches="tight", dpi=300)
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved: {out_png} ({out_png.stat().st_size} B)")
    print(f"Saved: {out_pdf} ({out_pdf.stat().st_size} B)")


if __name__ == "__main__":
    main()
