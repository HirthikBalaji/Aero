# AERO Optimization Report: aero_aaie_layer_streaming_evaluation

- **Generated:** 2026-12-15T16:20:54.705079400+00:00
- **Host CPU:** Intel(R) Core(TM) Ultra 7 155H (16 cores / 22 threads, ~608 GFLOP/s, 76.8 GB/s BW)
- **GPU:** Intel(R) Arc(TM) Graphics (available=true, VRAM=7933 MB, unified=true)
- **Model:** aero-tiny-llama-1.5b-q4km (Gguf, arch=llama, 1500.0M params, quant=Q4_K_M)
- **Workload:** 24 requests, mean prompt=412.8 tok, mean gen=32.8 tok, prefix reuse potential=31.0%
- **SLA Targets:** p95 <= 1500 ms, p99 <= 2200 ms, TTFT p95 <= 800 ms

## Policy Benchmark Comparison (Mean ± 95% CI)

| Policy | Throughput (tok/s) | E2E p50 (ms) | E2E p95 (ms) | E2E p99 (ms) | TTFT p95 (ms) | KV Hit % | GPU Util % | SLA Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_fifo` | 539.0 [511.9, 566.1] | 94.6 | 136.7 | 149.1 | 86.4 | 0.0% | 0.0% | PASS |
| `static_batch_4` | 529.6 [444.0, 615.2] | 324.5 | 507.0 | 767.0 | 346.2 | 0.0% | 41.7% | PASS |
| `aero_adaptive` | 543.2 [538.9, 547.5] | 119.8 | 204.6 | 217.2 | 54.6 | 27.1% | 41.7% | PASS |

## Bottleneck Diagnosis

### `baseline_fifo` — Primary: `UnderBatchedLatencyUnderutilized` (92% confidence)
Mean batch size 1.00 leaves GPU underutilized (0.0% util); micro-batching can amortize weight reads

### `static_batch_4` — Primary: `ComputeBoundGpu` (92% confidence)
GPU kernels dominate execution (91.1% of time; AI=44.99 >= 32.73 ridge, GPU util=41.7%)

### `aero_adaptive` — Primary: `ComputeBoundGpu` (92% confidence)
GPU kernels dominate execution (89.1% of time; AI=29.15 >= 32.73 ridge, GPU util=41.7%)

## Actionable Optimization Proposals (Accept / Reject)

- **Adopt `aero_adaptive` Execution Policy** (`opt-aero_adaptive`)
  - Addresses baseline bottleneck (UnderBatchedLatencyUnderutilized): throughput +0.8%, p95 +49.6%, p99 +45.6%, KV hit rate 27.1% while meeting SLA targets.
  - Throughput: `+0.8%` | p95 Latency: `+49.6%` | p99 Latency: `+45.6%` | TTFT: `-36.9%`
  - Status: `PendingReview` (Apply via `aero apply --proposal opt-aero_adaptive`)
- **Adopt `static_batch_4` Execution Policy** (`opt-static_batch_4`)
  - Addresses baseline bottleneck (UnderBatchedLatencyUnderutilized): throughput -1.7%, p95 +270.8%, p99 +414.3%, KV hit rate 0.0% while meeting SLA targets.
  - Throughput: `-1.7%` | p95 Latency: `+270.8%` | p99 Latency: `+414.3%` | TTFT: `+300.5%`
  - Status: `PendingReview` (Apply via `aero apply --proposal opt-static_batch_4`)
