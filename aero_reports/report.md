# AERO Optimization Report: aero_mixed_rag_evaluation

- **Generated:** 2026-12-01T18:03:00.448301+00:00
- **Host CPU:** Intel(R) Core(TM) Ultra 7 155H (16 cores / 22 threads, ~608 GFLOP/s, 76.8 GB/s BW)
- **GPU:** Intel(R) Arc(TM) Graphics (available=true, VRAM=7933 MB, unified=true)
- **Model:** aero-tiny-llama-1.5b-q4km (Gguf, arch=llama, 1500.0M params, quant=Q4_K_M)
- **Workload:** 24 requests, mean prompt=412.8 tok, mean gen=32.8 tok, prefix reuse potential=31.0%
- **SLA Targets:** p95 <= 1150 ms, p99 <= 1200 ms, TTFT p95 <= 750 ms

## Policy Benchmark Comparison (Mean ± 95% CI)

| Policy | Throughput (tok/s) | E2E p50 (ms) | E2E p95 (ms) | E2E p99 (ms) | TTFT p95 (ms) | KV Hit % | GPU Util % | SLA Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_fifo` | 22.2 [22.2, 22.2] | 18113.0 | 32907.3 | 33848.0 | 32413.5 | 0.0% | 0.0% | FAIL |
| `static_batch_4` | 280.5 [280.4, 280.6] | 1063.6 | 1733.4 | 1860.8 | 1355.1 | 0.0% | 58.8% | FAIL |
| `throughput_greedy` | 385.5 [385.5, 385.6] | 532.3 | 1186.6 | 1239.3 | 799.8 | 0.0% | 66.2% | FAIL |
| `aero_adaptive` | 446.5 [446.5, 446.5] | 540.6 | 1108.6 | 1157.2 | 704.0 | 27.1% | 59.1% | PASS |

## Bottleneck Diagnosis

### `baseline_fifo` — Primary: `SlaTailLatencyViolation` (97% confidence)
Tail latency violates SLA (p95=32908.3ms vs 1150.0ms target, p99=33848.8ms vs 1200.0ms target; queue wait 91.7%)

### `static_batch_4` — Primary: `SlaTailLatencyViolation` (97% confidence)
Tail latency violates SLA (p95=1732.9ms vs 1150.0ms target, p99=1861.0ms vs 1200.0ms target; queue wait 56.7%)

### `throughput_greedy` — Primary: `ComputeBoundGpu` (85% confidence)
GPU kernels dominate execution (70.4% of time; AI=252.39 >= 32.73 ridge, GPU util=66.2%)

### `aero_adaptive` — Primary: `SynchronizationBound` (83% confidence)
Queueing and synchronization barriers account for 39.5% of stage time (queue=39.3%, sync=0.2%)

## Actionable Optimization Proposals (Accept / Reject)

- **Adopt `aero_adaptive` Execution Policy** (`opt-aero_adaptive`)
  - Addresses baseline bottleneck (SlaTailLatencyViolation): throughput +1909.5%, p95 -96.6%, p99 -96.6%, KV hit rate 27.1% while meeting SLA targets.
  - Throughput: `+1909.5%` | p95 Latency: `-96.6%` | p99 Latency: `-96.6%` | TTFT: `-97.8%`
  - Status: `PendingReview` (Apply via `aero apply --proposal opt-aero_adaptive`)
