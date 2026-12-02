# AERO Optimization Report: real_minilm_onnx_benchmark

- **Generated:** 2026-12-01T18:13:53.489609300+00:00
- **Host CPU:** Intel(R) Core(TM) Ultra 7 155H (16 cores / 22 threads, ~608 GFLOP/s, 76.8 GB/s BW)
- **GPU:** Intel(R) Arc(TM) Graphics (available=true, VRAM=7933 MB, unified=true)
- **Model:** model (Onnx, arch=onnx_graph, 22.6M params, quant=FP32)
- **Workload:** 6 requests, mean prompt=59.7 tok, mean gen=33.3 tok, prefix reuse potential=25.1%
- **SLA Targets:** p95 <= 250 ms, p99 <= 350 ms, TTFT p95 <= 250 ms

## Policy Benchmark Comparison (Mean ± 95% CI)

| Policy | Throughput (tok/s) | E2E p50 (ms) | E2E p95 (ms) | E2E p99 (ms) | TTFT p95 (ms) | KV Hit % | GPU Util % | SLA Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_fifo` | 1675.8 [1532.0, 1819.6] | 14.9 | 33.5 | 34.6 | 33.5 | 0.0% | 0.0% | PASS |
| `static_batch_4` | 1909.3 [1876.9, 1941.7] | 7.7 | 13.0 | 13.1 | 13.0 | 0.0% | 0.0% | PASS |
| `aero_adaptive` | 1893.7 [1604.0, 2183.3] | 8.5 | 17.0 | 18.2 | 17.0 | 0.0% | 0.0% | PASS |

## Bottleneck Diagnosis

### `baseline_fifo` — Primary: `ComputeBoundCpu` (95% confidence)
CPU compute saturates execution (95.5% compute share, CPU util=7.7%)

### `static_batch_4` — Primary: `ComputeBoundCpu` (93% confidence)
CPU compute saturates execution (91.7% compute share, CPU util=20.7%)

### `aero_adaptive` — Primary: `ComputeBoundCpu` (93% confidence)
CPU compute saturates execution (90.1% compute share, CPU util=30.7%)

## Actionable Optimization Proposals (Accept / Reject)

- **Adopt `static_batch_4` Execution Policy** (`opt-static_batch_4`)
  - Addresses baseline bottleneck (ComputeBoundCpu): throughput +13.9%, p95 -61.3%, p99 -62.1%, KV hit rate 0.0% while meeting SLA targets.
  - Throughput: `+13.9%` | p95 Latency: `-61.3%` | p99 Latency: `-62.1%` | TTFT: `-61.3%`
  - Status: `PendingReview` (Apply via `aero apply --proposal opt-static_batch_4`)
- **Adopt `aero_adaptive` Execution Policy** (`opt-aero_adaptive`)
  - Addresses baseline bottleneck (ComputeBoundCpu): throughput +13.0%, p95 -49.3%, p99 -47.4%, KV hit rate 0.0% while meeting SLA targets.
  - Throughput: `+13.0%` | p95 Latency: `-49.3%` | p99 Latency: `-47.4%` | TTFT: `-49.3%`
  - Status: `PendingReview` (Apply via `aero apply --proposal opt-aero_adaptive`)
