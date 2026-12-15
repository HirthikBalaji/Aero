# AERO: Adaptive Execution Runtime for AI

**AERO** is a hardware-aware execution runtime and optimization platform that online-profiles AI inference workloads, diagnoses dominant computational bottlenecks, and jointly adapts batching, CPU/GPU placement, concurrency, and KV-cache memory policies under strict p95/p99 latency constraints.

## Core Subsystems

1. **AERO Profiler (`crates/aero-profiler`)** — Probes host CPU, RAM, NVIDIA CUDA, Intel XPU/Arc, and DirectML devices, calibrates compute/bandwidth rooflines, and records stage-level timings (Queue Wait, H2D Transfer, Prefill Compute, Decode Compute, D2H Transfer, Synchronization), TTFT, ITL, p50/p95/p99 latency, RAM/VRAM, and energy estimates.
2. **AERO Analyzer (`crates/aero-analyzer`)** — Classifies bottlenecks (`ComputeBoundCpu`, `ComputeBoundGpu`, `MemoryBandwidthBound`, `IoTransferBound`, `SynchronizationBound`, `UnderBatchedLatencyUnderutilized`, `CacheMissRedundantPrefill`, `SlaTailLatencyViolation`) with quantitative root-cause attribution.
3. **AERO Scheduler (`crates/aero-scheduler`)** — Implements a closed-loop joint multi-objective adaptive controller (`AeroAdaptiveController`) alongside established baselines (`Fifo`, `StaticBatch`, `ThroughputGreedy`), prefix-aware paged KV-cache (`PrefixKvCache`), and length-bucketed batching to prevent head-of-line tail latency spikes.
4. **AERO Benchmark (`crates/aero-benchmark` & `python/aero_bench`)** — Executes controlled, repeated-trial experiments with 95% confidence intervals, exports raw CSV/JSON/Markdown reports, and generates **explicit Accept/Reject optimization proposals** without blindly mutating application code.
5. **AERO AirLLM Intelligence Engine (`python/aero_bench/aaie`)** — Integrates optional [lyogavin/airllm](https://github.com/lyogavin/airllm) layer-wise streaming with memory/KV/activation/storage estimation, explainable backend selection (`aero plan`), bounded async shard prefetching, hardware compatibility checks (CUDA vs. Intel XPU vs. MPS vs. CPU), and historical adaptive learning. See [`docs/AAIE_ARCHITECTURE.md`](docs/AAIE_ARCHITECTURE.md).

## Workspace Layout

| Component | Path | Purpose |
|---|---|---|
| Rust Core & Runtime | `crates/aero-core`, `aero-profiler`, `aero-analyzer`, `aero-scheduler`, `aero-adapters`, `aero-benchmark` | Core types, GGUF/ONNX inspection, native parallel kernels, adaptive scheduler, statistical benchmark runner |
| CLI & HTTP Server | `crates/aero-cli` (`aero`) | `run`, `profile`, `apply`, `inspect`, `doctor`, `serve` |
| Python Bindings | `crates/aero-py` | PyO3 extension module (`aero_runtime`) |
| CUDA Integration | `gpu/cuda/aero_kernels.cu` | Tiled GEMM + pinned/pageable H2D/kernel/D2H CUDA event profiler |
| Python Benchmarking | `python/aero_bench` | Real PyTorch (CPU & Intel XPU) + ONNX Runtime bridge and 6-experiment MLSys suite |
| React Dashboard | `dashboard/` | Interactive Observatory for bottleneck attribution, Pareto frontier, timeline, and proposal review |

## Quick Start

```powershell
# 1. Generate a valid sample GGUF v3 metadata artifact
python scripts/generate_sample_gguf.py --out configs/sample_llama_1.5b.gguf

# 2. Check hardware & ML backend capabilities
cargo run -p aero-cli -- doctor

# 3. Run a workload with AERO online profiling & adaptive scheduling
cargo run -p aero-cli -- run configs/sample_llama_1.5b.gguf --workload configs/workload_mixed.json

# 4. Run controlled multi-policy experiment & produce optimization report
cargo run -p aero-cli -- profile --config configs/experiment.yaml

# 5. Explicitly accept or reject a proposed optimization
cargo run -p aero-cli -- apply --proposals aero_reports/proposals.json --proposal opt-aero_adaptive

# 6. Build and serve the React Dashboard + HTTP API
cd dashboard && npm install && npm run build && cd ..
cargo run -p aero-cli -- serve --port 8420
```
