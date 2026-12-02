# Research Paper Framing (MLSys Track)

## Title Idea
**AERO: Joint Online Bottleneck Diagnosis and SLA-Bounded Adaptive Scheduling for Heterogeneous AI Inference**

## Research Question
*Can online workload characterization and joint adaptive resource scheduling improve inference throughput while maintaining strict p95/p99 latency constraints on heterogeneous hardware?*

## Key Differentiation from Existing Systems
- **vLLM / SGLang / LMCache** optimize specific axes (paged attention, radix prompt reuse, KV offloading) primarily for homogeneous datacenter GPUs.
- **AERO** targets heterogeneous environments (CPU + integrated/discrete GPU/XPU) and demonstrates that **single-variable optimization fails under mixed workloads**:
  1. Maximizing batch size (`throughput_greedy`) boosts tokens/s but violates p95/p99 latency SLAs via queueing & head-of-line blocking.
  2. Blindly offloading short/transfer-heavy workloads to GPU loses to H2D/D2H latency.
  3. Jointly adapting batching strategy (length-bucketed + bounded wait), placement (CPU vs GPU vs hybrid), and memory policy (prefix KV reuse + pinned zero-copy) achieves a superior Pareto operating point.

## Experimental Matrix (`python/aero_bench/experiments.py` & `configs/experiment.yaml`)
1. **Baseline vs AERO**: End-to-end latency & throughput under identical traces.
2. **Fixed vs Adaptive Batching**: Throughput vs tail latency trade-off.
3. **Memory & Transfer Policies**: Standard vs Prefix KV Reuse vs Pinned Zero-Copy vs Paged Eviction.
4. **Mixed Request Lengths**: Length-bucketed + chunked prefill impact on p95/p99.
5. **CPU vs GPU/XPU Placement**: Real PyTorch CPU, PyTorch Intel XPU, and ONNX Runtime CPU measurements.
6. **Concurrency Sweep**: 20–120 req/s Pareto frontier with 95% confidence intervals across repeated trials.
