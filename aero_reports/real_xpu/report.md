# AERO Optimization Report: real_minilm_intel_xpu_benchmark

- **Generated:** 2026-12-01T18:59:03.164775700+00:00
- **Host CPU:** Intel(R) Core(TM) Ultra 7 155H (16 cores / 22 threads, ~608 GFLOP/s, 76.8 GB/s BW)
- **GPU:** Intel(R) Arc(TM) Graphics (available=true, VRAM=7933 MB, unified=true)
- **Model:** model (PyTorch, arch=bert_safetensors, 22.7M params, quant=FP32)
- **Workload:** 6 requests, mean prompt=59.7 tok, mean gen=33.3 tok, prefix reuse potential=25.1%
- **SLA Targets:** p95 <= 1500 ms, p99 <= 2000 ms, TTFT p95 <= 1500 ms

## Policy Benchmark Comparison (Mean ± 95% CI)

| Policy | Throughput (tok/s) | E2E p50 (ms) | E2E p95 (ms) | E2E p99 (ms) | TTFT p95 (ms) | KV Hit % | GPU Util % | SLA Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_fifo` | 648.3 [-302.0, 1598.5] | 238.2 | 379.9 | 407.8 | 379.9 | 0.0% | 68.0% | PASS |
| `static_batch_4` | 1412.8 [1399.2, 1426.4] | 77.0 | 153.5 | 156.4 | 153.5 | 0.0% | 68.0% | PASS |
| `aero_adaptive` | 1448.2 [1377.2, 1519.2] | 79.7 | 153.4 | 155.8 | 153.4 | 0.0% | 68.0% | PASS |

## Bottleneck Diagnosis

### `baseline_fifo` — Primary: `SynchronizationBound` (90% confidence)
Queueing and synchronization barriers account for 52.2% of stage time (queue=52.0%, sync=0.2%)

### `static_batch_4` — Primary: `ComputeBoundGpu` (92% confidence)
GPU kernels dominate execution (91.4% of time; AI=38.87 >= 32.73 ridge, GPU util=68.0%)

### `aero_adaptive` — Primary: `ComputeBoundGpu` (92% confidence)
GPU kernels dominate execution (90.9% of time; AI=32.26 >= 32.73 ridge, GPU util=68.0%)

## Actionable Optimization Proposals (Accept / Reject)

- **Adopt `aero_adaptive` Execution Policy** (`opt-aero_adaptive`)
  - Addresses baseline bottleneck (SynchronizationBound): throughput +123.4%, p95 -59.6%, p99 -61.8%, KV hit rate 0.0% while meeting SLA targets.
  - Throughput: `+123.4%` | p95 Latency: `-59.6%` | p99 Latency: `-61.8%` | TTFT: `-59.6%`
  - Status: `PendingReview` (Apply via `aero apply --proposal opt-aero_adaptive`)
- **Adopt `static_batch_4` Execution Policy** (`opt-static_batch_4`)
  - Addresses baseline bottleneck (SynchronizationBound): throughput +117.9%, p95 -59.6%, p99 -61.7%, KV hit rate 0.0% while meeting SLA targets.
  - Throughput: `+117.9%` | p95 Latency: `-59.6%` | p99 Latency: `-61.7%` | TTFT: `-59.6%`
  - Status: `PendingReview` (Apply via `aero apply --proposal opt-static_batch_4`)
