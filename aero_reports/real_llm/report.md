# AERO Optimization Report: real_tev1_gguf_ollama_benchmark

- **Generated:** 2026-12-01T18:41:37.128548900+00:00
- **Host CPU:** Intel(R) Core(TM) Ultra 7 155H (16 cores / 22 threads, ~608 GFLOP/s, 76.8 GB/s BW)
- **GPU:** Intel(R) Arc(TM) Graphics (available=true, VRAM=7933 MB, unified=true)
- **Model:** Tev1 0.8B Experimental (Gguf, arch=qwen35, 765.9M params, quant=Q8_0)
- **Workload:** 6 requests, mean prompt=59.7 tok, mean gen=33.3 tok, prefix reuse potential=25.1%
- **SLA Targets:** p95 <= 3500 ms, p99 <= 5000 ms, TTFT p95 <= 2000 ms

## Policy Benchmark Comparison (Mean ± 95% CI)

| Policy | Throughput (tok/s) | E2E p50 (ms) | E2E p95 (ms) | E2E p99 (ms) | TTFT p95 (ms) | KV Hit % | GPU Util % | SLA Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_fifo` | 7.4 [7.4, 7.4] | 14326.2 | 22841.2 | 23711.3 | 20697.6 | 0.0% | 0.0% | FAIL |
| `aero_adaptive` | 23.0 [23.0, 23.0] | 7666.0 | 10413.3 | 10776.9 | 9238.7 | 11.6% | 55.0% | FAIL |

## Bottleneck Diagnosis

### `baseline_fifo` — Primary: `SlaTailLatencyViolation` (97% confidence)
Tail latency violates SLA (p95=22841.2ms vs 3500.0ms target, p99=23711.3ms vs 5000.0ms target; queue wait 72.0%)

### `aero_adaptive` — Primary: `SlaTailLatencyViolation` (97% confidence)
Tail latency violates SLA (p95=10413.3ms vs 3500.0ms target, p99=10776.9ms vs 5000.0ms target; queue wait 32.8%)

## Actionable Optimization Proposals (Accept / Reject)

No SLA-compliant candidate outperformed the baseline configuration.
