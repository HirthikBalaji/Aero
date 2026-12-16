use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

/// Snapshot of all ACO, PromptProcessing, and Inference metrics (Section 12).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AcoMetricsSnapshot {
    // ACO metrics
    pub aco_strategy_selected_total: u64,
    pub aco_strategy_fallback_total: u64,
    pub aco_snapshot_version: u64,
    pub aco_pheromone_updates_total: u64,
    pub aco_optimization_duration_ms: f64,
    pub aco_background_queue_depth: u64,
    pub aco_background_dropped_total: u64,
    pub aco_strategy_fitness: f64,

    // PromptProcessing metrics
    pub prompt_processing_duration_ms: f64,
    pub prompt_processing_input_tokens: u64,
    pub prompt_processing_output_tokens: u64,
    pub prompt_processing_transformation_count: u64,

    // Inference metrics (latest/mean observed)
    pub aero_ttft_ms: f64,
    pub aero_queue_wait_ms: f64,
    pub aero_prefill_duration_ms: f64,
    pub aero_decode_duration_ms: f64,
    pub aero_tokenization_duration_ms: f64,
}

/// Lock-free atomic metrics registry safe for concurrent online reads and background updates.
#[derive(Default)]
pub struct AcoMetricsRegistry {
    strategy_selected_total: AtomicU64,
    strategy_fallback_total: AtomicU64,
    snapshot_version: AtomicU64,
    pheromone_updates_total: AtomicU64,
    optimization_duration_bits: AtomicU64,
    background_queue_depth: AtomicU64,
    background_dropped_total: AtomicU64,
    strategy_fitness_bits: AtomicU64,

    prompt_processing_duration_bits: AtomicU64,
    prompt_processing_input_tokens: AtomicU64,
    prompt_processing_output_tokens: AtomicU64,
    prompt_processing_transformation_count: AtomicU64,

    aero_ttft_bits: AtomicU64,
    aero_queue_wait_bits: AtomicU64,
    aero_prefill_bits: AtomicU64,
    aero_decode_bits: AtomicU64,
    aero_tokenization_bits: AtomicU64,
}

impl AcoMetricsRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_online_selection(&self, used_fallback: bool, duration_ms: f64, in_tokens: usize, out_tokens: usize, transforms: usize) {
        if used_fallback {
            self.strategy_fallback_total.fetch_add(1, Ordering::Relaxed);
        } else {
            self.strategy_selected_total.fetch_add(1, Ordering::Relaxed);
        }
        self.prompt_processing_duration_bits
            .store(duration_ms.to_bits(), Ordering::Relaxed);
        self.prompt_processing_input_tokens
            .fetch_add(in_tokens as u64, Ordering::Relaxed);
        self.prompt_processing_output_tokens
            .fetch_add(out_tokens as u64, Ordering::Relaxed);
        self.prompt_processing_transformation_count
            .fetch_add(transforms as u64, Ordering::Relaxed);
    }

    pub fn record_optimization_cycle(&self, version: u64, pheromone_updates: u64, duration_ms: f64, mean_fitness: f64) {
        self.snapshot_version.store(version, Ordering::Relaxed);
        self.pheromone_updates_total
            .fetch_add(pheromone_updates, Ordering::Relaxed);
        self.optimization_duration_bits
            .store(duration_ms.to_bits(), Ordering::Relaxed);
        self.strategy_fitness_bits
            .store(mean_fitness.to_bits(), Ordering::Relaxed);
    }

    pub fn set_queue_depth(&self, depth: usize) {
        self.background_queue_depth.store(depth as u64, Ordering::Relaxed);
    }

    pub fn inc_dropped(&self) {
        self.background_dropped_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_inference_timings(
        &self,
        ttft_ms: f64,
        queue_wait_ms: f64,
        prefill_ms: f64,
        decode_ms: f64,
        tokenization_ms: f64,
    ) {
        self.aero_ttft_bits.store(ttft_ms.to_bits(), Ordering::Relaxed);
        self.aero_queue_wait_bits
            .store(queue_wait_ms.to_bits(), Ordering::Relaxed);
        self.aero_prefill_bits
            .store(prefill_ms.to_bits(), Ordering::Relaxed);
        self.aero_decode_bits
            .store(decode_ms.to_bits(), Ordering::Relaxed);
        self.aero_tokenization_bits
            .store(tokenization_ms.to_bits(), Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> AcoMetricsSnapshot {
        AcoMetricsSnapshot {
            aco_strategy_selected_total: self.strategy_selected_total.load(Ordering::Relaxed),
            aco_strategy_fallback_total: self.strategy_fallback_total.load(Ordering::Relaxed),
            aco_snapshot_version: self.snapshot_version.load(Ordering::Relaxed),
            aco_pheromone_updates_total: self.pheromone_updates_total.load(Ordering::Relaxed),
            aco_optimization_duration_ms: f64::from_bits(
                self.optimization_duration_bits.load(Ordering::Relaxed),
            ),
            aco_background_queue_depth: self.background_queue_depth.load(Ordering::Relaxed),
            aco_background_dropped_total: self.background_dropped_total.load(Ordering::Relaxed),
            aco_strategy_fitness: f64::from_bits(self.strategy_fitness_bits.load(Ordering::Relaxed)),
            prompt_processing_duration_ms: f64::from_bits(
                self.prompt_processing_duration_bits.load(Ordering::Relaxed),
            ),
            prompt_processing_input_tokens: self
                .prompt_processing_input_tokens
                .load(Ordering::Relaxed),
            prompt_processing_output_tokens: self
                .prompt_processing_output_tokens
                .load(Ordering::Relaxed),
            prompt_processing_transformation_count: self
                .prompt_processing_transformation_count
                .load(Ordering::Relaxed),
            aero_ttft_ms: f64::from_bits(self.aero_ttft_bits.load(Ordering::Relaxed)),
            aero_queue_wait_ms: f64::from_bits(self.aero_queue_wait_bits.load(Ordering::Relaxed)),
            aero_prefill_duration_ms: f64::from_bits(self.aero_prefill_bits.load(Ordering::Relaxed)),
            aero_decode_duration_ms: f64::from_bits(self.aero_decode_bits.load(Ordering::Relaxed)),
            aero_tokenization_duration_ms: f64::from_bits(
                self.aero_tokenization_bits.load(Ordering::Relaxed),
            ),
        }
    }
}
