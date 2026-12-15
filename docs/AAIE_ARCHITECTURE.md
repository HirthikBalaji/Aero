# AERO AirLLM Intelligence Engine (AAIE) Architecture & Reference

The **AERO AirLLM Intelligence Engine (AAIE)** integrates memory-frugal layer-wise LLM execution from [lyogavin/airllm](https://github.com/lyogavin/airllm) into **AERO** (*Adaptive Execution Runtime for AI*) while keeping `airllm` strictly optional and preserving every existing AERO backend (`calibrated`, `native_rust`, `pytorch_cuda`, `pytorch_xpu`, `pytorch_cpu`, `onnxruntime`, `ollama`).

![AERO + AAIE Integration Architecture](diagrams/aaie_integration_architecture.png)

---

## 1. Existing Six-Stage Pipeline & Extended AirLLM Instrumentation

AERO retains its six canonical latency stages in `crates/aero-core/src/telemetry.rs` (`StageTimingsMs`):

```
Queue Wait
    ↓
Model Initialization
    ↓
Layer Shard Loading
    ↓
H2D Transfer
    ↓
Layer Computation
    ↓
Layer Release
    ↓
Prefetch Next Layer   (async background I/O overlapped with compute; tracked separately!)
    ↓
Prefill / Decode
    ↓
D2H Transfer
    ↓
Synchronization
```

### Non-Double-Counting Accounting
Because asynchronous prefetch overlaps disk reads with active layer computation, AAIE records **raw total disk I/O** (`disk_to_cpu_transfer_ms`) and **overlapped I/O** (`overlapped_io_ms`) separately inside `RequestTelemetry.layer_streaming` (`LayerStreamingTelemetry`), while mapping **critical-path non-overlapped stall + transfer + compute + release** into `StageTimingsMs` so `e2e_latency_ms == sum(6 core stages)`.

**15 Granular AAIE / AirLLM Metrics Recorded:**
1. `model_init_ms`
2. `initial_decomposition_ms`
3. `layer_shard_loading_ms`
4. `disk_to_cpu_transfer_ms`
5. `cpu_to_gpu_transfer_ms`
6. `per_layer_compute_ms`
7. `layer_release_ms`
8. `prefetch_wait_ms` (and separate `overlapped_io_ms`)
9. `cache_hit_rate_pct`
10. `storage_io_throughput_mbps`
11. `peak_gpu_memory_mb`
12. `peak_ram_memory_mb`
13. `tokens_per_sec`
14. `ttft_ms`
15. `total_inference_latency_ms`

---

## 2. Subsystems & Public API (`python/aero_bench/aaie/`)

| Module | Class | Responsibility |
|---|---|---|
| `engine.py` | `AirLLMIntelligenceEngine` | Top-level facade connecting planning, execution, monitoring, profiling, and learning |
| `hardware.py` | `HardwareCapabilityDetector` | Probes CPU, RAM, CUDA/XPU/MPS, storage capacity + read/write MB/s, and upstream `airllm` dependencies |
| `analyzer.py` | `ModelAnalyzer` | Parses HF `config.json` / index metadata / GGUF / ONNX descriptors and routes `ARCH_OVERRIDES` vs `AirLLMBaseModel` |
| `memory.py` | `MemoryEstimator`, `MemoryMonitor`, `CacheManager` | Non-deceptive memory estimation, live pressure/fragmentation tracking, LRU shard cache, concurrency semaphore |
| `planner.py` | `ExecutionPlanner` | Explainable backend selector choosing among CUDA/XPU/CPU/ORT/Ollama/AirLLM with measured vs estimated provenance |
| `streaming.py` | `PrefetchController`, `LayerStreamingCoordinator` | Upstream `airllm.AutoModel` hook coordinator + bounded prefetch strategies + safe `aero_layer_stream_local` runner |
| `profiler.py` | `AirLLMPerformanceProfiler` | Maps layer traces + 15 AirLLM metrics into AERO telemetry cleanly |
| `optimizer.py` | `AdaptiveOptimizer` | Learns regime (`compute_bound`, `memory_bound`, `storage_io_bound`, `transfer_bound`) and prefetch efficiency across runs |

---

## 3. Execution Lifecycle, Memory Management & Backend Flowchart

![AAIE Execution Lifecycle and Decision Flowchart](diagrams/aaie_lifecycle_memory_flowchart.png)

### Honest Memory Accounting
Layer-wise loading does **not** reduce GPU VRAM requirement to zero. `MemoryEstimator` explicitly sums:
- Single active decoder layer shard (`single_layer_mb * 1.5` during swap/decompression, or active MoE experts)
- Resident modules (`embed_tokens`, tied `lm_head`, vision towers, rotary buffers)
- Prefill/decode **activation workspace**
- Runtime **KV cache** (`2 * layers * kv_heads * head_dim * dtype_bytes * batch * total_seq`)
- PyTorch/CUDA/XPU **runtime context & allocator overhead** (`~180–420 MB`)
- Prefetch host staging buffer (bounded up to upstream `2 GiB` `pin_memory` safety ceiling)
- Shard storage requirement (`2x` model size when `delete_original: false`, or compressed `0.28x`/`0.50x` for 4-bit/8-bit CUDA shards)

---

## 4. Hardware Compatibility Matrix (Verified Against Upstream `lyogavin/airllm` v4.0.1)

| Accelerator | Package / API Support | `bitsandbytes` 4-bit/8-bit Compression | Pinned Prefetch | Notes & Limitations |
|---|---|---|---|---|
| **NVIDIA CUDA** | **Supported** (`AirLLMBaseModel` / `AutoModel`) | **Supported** (with `bitsandbytes`) | **Supported** (`pin_memory`) | Primary upstream target (`cuda:0`); AAIE selects when model exceeds free VRAM cleanly |
| **Intel XPU (Arc / Data Center)** | **Experimental** (explicit `device="xpu"` only) | **Unsupported** (upstream `.cuda()` calls) | Disabled (PCIe `pin_memory` CUDA-only) | Upstream `default_device()` ignores XPU and `clean_memory()` omits `torch.xpu.empty_cache()`. On **UMA iGPUs** (e.g., Intel Arc integrated), disk-to-RAM streaming offers no memory gain unless weights exceed total system RAM — AAIE warns and selects quantized in-RAM/XPU execution instead |
| **Apple Silicon (MPS / MLX)** | **Supported** (`AirLLMLlamaMlx` for Llama/Mistral; `mps` base) | **Unsupported** (`bitsandbytes` CUDA-only) | Disabled | Upstream macOS MLX rejects non-Llama/Mistral architectures cleanly |
| **CPU Only** | **Supported** (`device="cpu"`, unquantized) | **Unsupported** | N/A | Heavily disk-I/O bound; conventional quantized GGUF/ORT preferred whenever weights fit RAM |
| **GGUF / ONNX Graphs** | **N/A** (handled by Ollama / ORT) | N/A | N/A | AAIE rejects AirLLM cleanly and routes to `ollama` or `onnxruntime` |

---

## 5. Installation & Configuration Reference

Core AERO installs without heavy optional dependencies:
```powershell
pip install -e python/
```
Optional upstream AirLLM support (NVIDIA CUDA Linux/Windows hosts):
```powershell
pip install airllm transformers>=4.49 accelerate>=1.0 safetensors sentencepiece
# Optional for 4-bit / 8-bit disk shard compression on NVIDIA CUDA:
pip install bitsandbytes
```

### YAML Configuration (`airllm:` section)
See [`configs/experiment_airllm.yaml`](../configs/experiment_airllm.yaml):
```yaml
airllm:
  enabled: false              # Set true to activate AAIE AirLLM evaluation
  execution_mode: auto        # auto | force_airllm | disabled
  memory_budget: auto         # "auto" (78% available VRAM/RAM), fraction (0.75), or MB ("4096mb")
  prefetching: true           # Async next-layer prefetch
  prefetch_strategy: adaptive # adaptive | sequential | bounded_queue
  prefetch_queue_size: 1      # Bounded depth (1..4)
  cache_enabled: true         # Reuse sharded layers cleanly
  profiling: true             # Collect 15 granular AirLLM metrics
  max_concurrent_models: 1    # BoundedSemaphore concurrency safety guard
  storage_cache_directory: null # Defaults to ~/.cache/aero/airllm_shards
  fallback_enabled: true      # Safe fallback with explicit compatibility warning
  compression: null           # null | 4bit | 8bit (CUDA + bitsandbytes only)
  delete_original: false      # Keep original HF weights safe by default
  clean_memory_per_layer: true
  max_seq_len: 512
```

### CLI Usage
```powershell
# Inspect hardware, storage throughput, and AirLLM compatibility
aero doctor

# Explainable backend planning (never assumes AirLLM blindly)
aero plan synthetic:70000 --airllm --execution-mode auto

# Run with AAIE auto routing or AirLLM mode
aero run configs/sample_llama_1.5b.gguf --workload configs/workload_mixed.json --backend auto

# Run full YAML experiment & AAIE streaming benchmarks
aero profile --config configs/experiment_airllm.yaml
python -m aero_bench run-aaie-bench --out-dir aero_reports/aaie
```
