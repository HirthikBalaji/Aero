# AERO: Adaptive Execution Runtime for AI

**AERO** is a hardware-aware execution runtime and optimization platform that online-profiles AI inference workloads, diagnoses dominant computational bottlenecks, and jointly adapts batching, CPU/GPU placement, concurrency, and KV-cache memory policies under strict p95/p99 latency constraints.

## Core Subsystems

1. **AERO Profiler (`crates/aero-profiler`)** — Probes host CPU, RAM, NVIDIA CUDA, Intel XPU/Arc, and DirectML devices, calibrates compute/bandwidth rooflines, and records stage-level timings (Queue Wait, H2D Transfer, Prefill Compute, Decode Compute, D2H Transfer, Synchronization), TTFT, ITL, p50/p95/p99 latency, RAM/VRAM, and energy estimates.
2. **AERO Analyzer (`crates/aero-analyzer`)** — Classifies bottlenecks (`ComputeBoundCpu`, `ComputeBoundGpu`, `MemoryBandwidthBound`, `IoTransferBound`, `SynchronizationBound`, `UnderBatchedLatencyUnderutilized`, `CacheMissRedundantPrefill`, `SlaTailLatencyViolation`) with quantitative root-cause attribution.
3. **AERO Scheduler (`crates/aero-scheduler`)** — Implements a closed-loop joint multi-objective adaptive controller (`AeroAdaptiveController`) alongside established baselines (`Fifo`, `StaticBatch`, `ThroughputGreedy`), prefix-aware paged KV-cache (`PrefixKvCache`), and length-bucketed batching to prevent head-of-line tail latency spikes.
4. **AERO Benchmark (`crates/aero-benchmark` & `python/aero_bench`)** — Executes controlled, repeated-trial experiments with 95% confidence intervals, exports raw CSV/JSON/Markdown reports, and generates **explicit Accept/Reject optimization proposals** without blindly mutating application code.
5. **AERO AirLLM Intelligence Engine (`python/aero_bench/aaie`)** — Integrates optional [lyogavin/airllm](https://github.com/lyogavin/airllm) layer-wise streaming with memory/KV/activation/storage estimation, explainable backend selection (`aero plan`), bounded async shard prefetching, hardware compatibility checks (CUDA vs. Intel XPU vs. MPS vs. CPU), and historical adaptive learning. See [`docs/AAIE_ARCHITECTURE.md`](docs/AAIE_ARCHITECTURE.md).
6. **Latency-Aware ACO PromptProcessing (`crates/aero-aco`)** — Two-plane Ant Colony Optimization subsystem that decouples asynchronous/offline colony exploration from ultra-low-latency online strategy lookup, category-aware prompt transformations, and atomic checksum-validated snapshot publication. See [`docs/ACO_ARCHITECTURE.md`](docs/ACO_ARCHITECTURE.md).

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

## Measured Benchmarks & Highlights

### 1. NVIDIA H100 80GB HBM3 (`sm_90`) — Real Models Across Formats ([`aero_reports/real_models_h100_report.md`](aero_reports/real_models_h100_report.md))

- **`BAAI/bge-large-en-v1.5` (1.34 GB FP32 ONNX, ORT CUDA)**: `aero_adaptive_cuda` length-bucketing achieved **`58,972.78 tok/s`** (**`92.32×`** vs. CPU `baseline_fifo` at `638.76 tok/s`, **`2.20×`** vs. `static_batch_4_cuda` at `26,864.32 tok/s`) and cut E2E p95 latency to **`8.17 ms`** (`-60.6%` vs. `static_batch_4_cuda`).
- **`Qwen/Qwen2.5-3B-Instruct` (~6 GB BF16 SafeTensors, PyTorch CUDA)**: `aero_adaptive` achieved **`265.42 tok/s`** (**`5.09×` / `+409.4%`** over `baseline_fifo` at `52.10 tok/s`), cutting wall time from `11,977.1 ms` to **`2,531.8 ms`** and H2D overhead from `0.85 ms` to **`0.14 ms`** (`6.1×` reduction) for `+1.6%` VRAM.
- **`llama3.2:3b` & `qwen2.5:7b` (Q4_K_M GGUF, Ollama CUDA)**: `aero_adaptive` (`C=4`, `num_batch=512`) improved aggregate throughput by **`+28.9%`** (`37.39 -> 48.21 tok/s`) on `llama3.2:3b` and **`+22.7%`** (`36.25 -> 44.49 tok/s`) on `qwen2.5:7b`.

### 2. NVIDIA H100 80GB HBM3 (`sm_90`) — CUDA Kernel & 4-Policy Evaluation ([`aero_reports/cuda_h100_technical_report.md`](aero_reports/cuda_h100_technical_report.md))

- **Throughput & Latency (`aero_adaptive` vs. `baseline_gpu_fifo`)**: **`7,562.5 tok/s`** vs. `3,274.0 tok/s` (**`+131.0%` / `2.31×`**), E2E p95 **`15.44 ms`** vs. `253.13 ms` (**`-93.9%` / `16.39×` faster**), E2E p99 **`15.62 ms`** vs. `263.75 ms` (**`-94.1%` / `16.89×` faster**), and TTFT p95 **`4.59 ms`** vs. `244.32 ms` (**`-98.1%` / `53.23×` faster**), with **`35.2%`** KV prefix cache hit rate and full SLA compliance.
- **Pinned Zero-Copy CUDA Microbenchmark (`cudaEventElapsedTime`)**: `cudaMallocHost` pinned async H2D achieved **`5.32×`** speedup at `B=1` (`0.301 ms -> 0.057 ms`) and **`3.69×`** at `B=16` (`1.231 ms -> 0.333 ms`).

### 3. Local Mixed-RAG Evaluation (Intel Core Ultra 7 155H + Intel Arc XPU) ([`aero_reports/report.md`](aero_reports/report.md))

- **`aero_adaptive` vs. `baseline_fifo`**: **`446.5 tok/s`** vs. `22.2 tok/s` (**`+1909.5%`**), E2E p95 **`1,108.6 ms`** vs. `32,907.3 ms` (**`-96.6%`**), TTFT p95 **`704.0 ms`** vs. `32,413.5 ms` (**`-97.8%`**), **`27.1%`** KV prefix hit rate, and the only policy passing all SLA targets (`baseline_fifo`, `static_batch_4`, and `throughput_greedy` failed).

### 4. Latency-Aware ACO PromptProcessing & Real LLM Evaluation ([`benchmarks/reports/AERO_ACO_EVALUATION_REPORT.md`](benchmarks/reports/AERO_ACO_EVALUATION_REPORT.md))

- **Sub-Millisecond Online ACO Overhead**: `0.0058 ms` mean PromptProcessing overhead (`0.12%` of the `5.0 ms` budget) on `NativeRustBackend` (`n = 120` paired evaluations), and `0.0421 ms` in-process Rust ACO overhead on real `llama3.2:latest` inference.
- **TTFT & Prefill Improvements**: Improved mean TTFT by **+0.36%** (`107.33 ms -> 106.94 ms`), P95 TTFT by **+0.88%** (`399.04 ms -> 395.51 ms`), P99 TTFT by **+1.03%** (`450.02 ms -> 445.39 ms`), and prefill throughput by **+1.58%** (`8,354.9 -> 8,487.2 tok/s`), with `0.00 MB` RAM overhead and `-3.47 MB` peak VRAM.
- **Selective Token Efficiency**: Reduced verbose `long_context` input tokens by **2.12%** and `summarization` tokens by **0.96%** while preserving `0.00%` compression on dense math/coding/factual prompts.
- **6-Variant Ablation Study (`E1–E6`)**: Multi-objective quality-cost-latency fitness improved monotonically from `0.7674` (`1_static_pipeline`) → `0.8156` (`2_rule_based`) → `0.8266` (`3_random_selection`) → `0.8622` (`4_aco_no_persistence`) → `0.8904` (`5_aco_with_persistence`) → **`0.8964`** (`6_full_aco_adaptive_offline`).
- **Real LLM Multi-Turn Accuracy (`llama3.2:latest` via Ollama)**: Achieved **100.0% pass rate (`16/16`)** across GSM8K (`6/6`), HumanEval Python `assert` suite (`5/5`), Multi-Turn QA (`3/3`), and Structured JSON Extraction (`2/2`) with zero quality regression.

```powershell
# Run ACO TTFT & 6-variant ablation benchmark
cargo run --release -p aero-cli -- aco-bench --trials 15

# Run full reproducible evaluation suite (Config A, B, C, concurrency 1/2/4/8, 12 plots)
python benchmarks/run_aco_eval.py --repetitions 5 --concurrency 1,2,4,8

# Run real LLM multi-turn accuracy & latency suite via Ollama
python benchmarks/run_real_llm_eval.py --model llama3.2:latest
```
