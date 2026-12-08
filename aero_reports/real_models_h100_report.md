# AERO Real-Model Evaluation Report on NVIDIA H100 80GB HBM3 (`sm_90`)

- **Hardware:** `NVIDIA H100 80GB HBM3` (`sm_90`, `81,559 MiB` VRAM, Nebius AI Cloud `eu-north1`)
- **Workload JSON:** [`configs/workload_real_cluster.json`](../configs/workload_real_cluster.json) — 12 real natural-language ML systems RAG queries (mixed short queries `33–38` tokens and long context queries `98–148` tokens with shared prefixes)
- **IP / Security Constraint:** Binary-only execution (`aero_real_runner` compiled locally, `GLIBC <= 2.34`; no AERO source code uploaded)
- **Nebius Jobs:** `aijob-e00b1xdqpzz0hh88tn` (GGUF), `aijob-e00bt8f0j98kbp7stt` (ONNX + SafeTensors) — both **`COMPLETED`**

---

## 1. Cross-Format Summary: `baseline_fifo` vs. `aero_adaptive` on H100

| Model & Format | Engine / Provider | Policy | Wall Time | Throughput (tok/s) | E2E p50 (ms) | E2E p95 (ms) | Peak VRAM | Speedup |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **`BAAI/bge-large-en-v1.5`** (1.34 GB FP32 **ONNX**, 335M) | ORT `CPUExecutionProvider` | `baseline_fifo_cpu` (`B=1`) | `1487.3 ms` | `638.76` | `79.87` | `255.12` | — | `1.00×` |
| **`BAAI/bge-large-en-v1.5`** (1.34 GB FP32 **ONNX**, 335M) | ORT `CUDAExecutionProvider` | `static_batch_4_cuda` (`B=4`) | `35.4 ms` | `26,864.32` | `7.97` | `20.73` | `6026.5 MB` | `42.06×` |
| **`BAAI/bge-large-en-v1.5`** (1.34 GB FP32 **ONNX**, 335M) | ORT `CUDAExecutionProvider` | **`aero_adaptive_cuda`** (`B<=8`, bucketed) | **`16.1 ms`** | **`58,972.78`** | **`7.92`** | **`8.17`** | `6026.5 MB` | **`92.32×`** (`2.20×` vs `static_batch_4`) |
| **`Qwen/Qwen2.5-3B-Instruct`** (~6 GB BF16 **SafeTensors**) | PyTorch `cuda:0` (`torch.cuda.Event`) | `baseline_fifo` (`B=1`) | `11,977.1 ms` | `52.10` | `928.91` | `1237.77` | `6047.2 MB` | `1.00×` |
| **`Qwen/Qwen2.5-3B-Instruct`** (~6 GB BF16 **SafeTensors**) | PyTorch `cuda:0` (`torch.cuda.Event`) | **`aero_adaptive`** (`B<=6`, bucketed) | **`2,531.8 ms`** | **`265.42`** | `1265.87` | `1433.27` | `6145.0 MB` | **`5.09×` (`+409.4%`)** |
| **`llama3.2:3b`** (2.0 GB Q4_K_M **GGUF**) | Ollama / `llama.cpp` CUDA | `baseline_fifo` (`C=1`, `num_batch=64`) | `16,687.9 ms` | `37.39` | `147.45` | `5712.65` | — | `1.00×` |
| **`llama3.2:3b`** (2.0 GB Q4_K_M **GGUF**) | Ollama / `llama.cpp` CUDA | **`aero_adaptive`** (`C=4`, `num_batch=512`) | **`12,943.8 ms`** | **`48.21`** | `318.68` | `12416.85` | — | **`1.29×` (`+28.9%`)** |
| **`qwen2.5:7b`** (4.7 GB Q4_K_M **GGUF**) | Ollama / `llama.cpp` CUDA | `baseline_fifo` (`C=1`, `num_batch=64`) | `16,825.8 ms` | `36.25` | `203.66` | `6635.03` | — | `1.00×` |
| **`qwen2.5:7b`** (4.7 GB Q4_K_M **GGUF**) | Ollama / `llama.cpp` CUDA | **`aero_adaptive`** (`C=4`, `num_batch=512`) | **`13,372.5 ms`** | **`44.49`** | `334.66` | `12701.77` | — | **`1.23×` (`+22.7%`)** |

---

## 2. Key Technical Findings Across Formats

1. **ONNX (`BAAI/bge-large-en-v1.5`, 1.34 GB FP32) — Proof of Length-Bucketing Efficiency:**
   * Moving from `CPUExecutionProvider` (`B=1`, `638.76 tok/s`, `p95 = 255.12 ms`) to `static_batch_4_cuda` (`26,864.32 tok/s`, `p95 = 20.73 ms`) yielded a `42×` speedup, **but** mixing short and long RAG prompts in fixed batches padded the tensor shape to `[4, 198, 1024]`.
   * **`aero_adaptive_cuda`** grouped length-compatible queries (`[8, 107, 1024]`), cutting padding waste and doubling CUDA throughput to **`58,972.78 tok/s`** (**`92.3×` vs CPU**, **`2.20×` vs `static_batch_4_cuda`**) while slashing `E2E p95` to **`8.17 ms`** (`-60.6%` vs `static_batch_4_cuda`) with identical embedding output (`norm0 = 17.765`).

2. **SafeTensors BF16 (`Qwen/Qwen2.5-3B-Instruct`) — Weight-Bandwidth Amortization on H100:**
   * Sequential `B=1` generation (`baseline_fifo`) took `11,977.1 ms` (`52.10 tok/s`) because every decode token streamed `~6 GB` of BF16 weights from HBM3 for a single sequence.
   * **`aero_adaptive`** length-bucketed batching (`B<=6`, non-blocking H2D) cut total wall time to **`2,531.8 ms`** (**`265.42 tok/s`**, **`5.09×` higher throughput**) and cut H2D overhead from `0.85 ms` to **`0.14 ms`** (`6.1×` reduction) using only `+97.8 MB` (`+1.6%`) additional peak VRAM.

3. **GGUF (`llama3.2:3b` & `qwen2.5:7b` via Ollama CUDA) — Concurrency vs. Tail-Latency Tradeoff:**
   * Increasing concurrency (`C=1 → 4`) and `num_batch` (`64 → 512`) improved aggregate throughput by **`+28.9%`** (`37.39 → 48.21 tok/s`) on `llama3.2:3b` and **`+22.7%`** (`36.25 → 44.49 tok/s`) on `qwen2.5:7b`.
   * However, launching all 12 bursty queries simultaneously onto Ollama's 4 parallel KV slots caused KV-slot reallocation (`mean_load_ms = 1098 ms` on `llama3.2:3b`) and head-of-line queueing (`p95 ≈ 12.4–12.7 s`), directly illustrating why AERO's closed-loop SLA slack guard limits concurrency bursts on engines without pre-allocated paged KV pools.
