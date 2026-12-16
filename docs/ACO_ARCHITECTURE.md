# AERO Latency-Aware Ant Colony Optimization (ACO) Architecture

## Overview

AERO's ACO subsystem optimizes **PromptProcessing** strategies using a strict **two-plane architecture** that decouples offline/asynchronous colony exploration from ultra-low-latency online inference:

- **Online Execution Plane (`aero_aco::OnlinePromptProcessor`)**:
  1. Extracts lightweight `PromptFeatures` (`extract_prompt_features`) in bounded $O(\min(N, 2048))$ time with zero LLM calls.
  2. Classifies the prompt into one of 8 supported `PromptCategory` classes (plus `Unknown` fallback).
  3. Atomically reads the latest immutable `StrategySnapshot` (`SnapshotStore::load()`).
  4. Applies budget-guarded deterministic transformations (`apply_lightweight_ops`) within `online_overhead_budget_ms`.
  5. Immediately falls back to `default_passthrough` / `default_fallback` if ACO is disabled, no snapshot is loaded, or the latency budget is exceeded.
  6. Preserves all 6 AERO inference stages (`queue_wait`, `h2d_transfer`, `prefill_compute`, `decode_compute`, `d2h_transfer`, `sync_overhead`).

- **Offline Optimization Plane (`aero_aco::OfflineOptimizer`)**:
  1. Collects sanitized `FeedbackRecord`s (no raw user prompts stored) via a bounded `sync_channel` (`try_send` with backpressure).
  2. Generates valid candidate pipelines (`AntGenerator`) over the `OperationGraph` DAG, enforcing operation dependencies.
  3. Evaluates multi-objective fitness (`FitnessEvaluator`) balancing quality, latency overhead, token cost, and failure penalties.
  4. Updates bounded pheromones (`PheromoneManager`: Max-Min `[pheromone_min, pheromone_max]` with evaporation and elitist reinforcement).
  5. Builds, checksums, validates, and atomically publishes `StrategySnapshot`s (`SnapshotStore::publish()`), with automatic rollback on invalid/corrupted snapshots.

## Configuration

Add an `aco:` block to your experiment YAML (e.g., `configs/experiment.yaml`):

```yaml
aco:
  enabled: true
  execution_mode: offline          # offline | async_background | disabled
  online_strategy_lookup: true
  background_learning: true
  default_fallback: true
  ants_per_iteration: 8
  iterations: 5
  alpha: 1.0
  beta: 2.0
  evaporation_rate: 0.25
  online_overhead_budget_ms: 5.0
  pheromone_min: 0.01
  pheromone_max: 10.0
  max_background_workers: 1
  feedback_queue_size: 1000
  persist_snapshots: true
  automatic_rollback: true
```

To disable ACO, set `aco.enabled: false` (or omit `--aco` in `aero run`). All values are validated by `AcoConfig::validate()`.

## Public API (`aero_aco::ACOOptimizer`)

- `ACOOptimizer::initialize(config: AcoConfig) -> Result<Self>`
- `ACOOptimizer::get_strategy(&self, prompt_features: &PromptFeatures) -> Option<StrategyEntry>`
- `ACOOptimizer::process_prompt(&self, prompt: Option<&str>, prompt_tokens: usize, shared_prefix_tokens: usize, kind: RequestKind) -> PromptProcessingResult`
- `ACOOptimizer::submit_feedback(&self, result: FeedbackRecord)`
- `ACOOptimizer::run_offline_optimization_now(&self, records: &[FeedbackRecord]) -> Result<u64>`
- `ACOOptimizer::get_metrics(&self) -> AcoMetricsSnapshot`
- `ACOOptimizer::rollback_snapshot(&self) -> Option<u64>`
- `ACOOptimizer::shutdown(&self)`

## Commands

```powershell
# Run Rust workspace tests (unit + integration)
cargo test --workspace

# Run CLI with ACO enabled
cargo run -p aero-cli -- run configs/sample_llama_1.5b.gguf --workload configs/workload_mixed.json --aco

# Run TTFT overhead & 6-variant ablation benchmark
cargo run -p aero-cli -- aco-bench --trials 15
```
