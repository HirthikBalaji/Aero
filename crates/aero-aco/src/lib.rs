pub mod classifier;
pub mod fitness;
pub mod graph;
pub mod metrics;
pub mod online;
pub mod optimizer;
pub mod pheromone;
pub mod snapshot;

pub use classifier::{
    default_category_rules, extract_prompt_features, CategoryRule, ComplexityBucket,
    PromptCategory, PromptFeatures,
};
pub use fitness::{FeedbackRecord, FitnessEvaluator, FitnessWeights};
pub use graph::{
    heuristic_desirability, operation_spec, transition_probabilities, AntGenerator, AntPath,
    DeterministicRng, OperationGraph, OperationSpec, PromptOp,
};
pub use metrics::{AcoMetricsRegistry, AcoMetricsSnapshot};
pub use online::{OnlinePromptProcessor, PromptProcessingResult};
pub use optimizer::OfflineOptimizer;
pub use pheromone::PheromoneManager;
pub use snapshot::{
    SnapshotStore, SnapshotValidationStatus, StrategyEntry, StrategySnapshot,
    SNAPSHOT_COMPAT_VERSION,
};

use aero_core::{AcoConfig, AcoExecutionMode, RequestKind, Result};
use std::sync::Arc;

/// Unified facade for AERO's Latency-Aware Ant Colony Optimization (ACO) subsystem.
///
/// Separates the **Online Execution Plane** (lock-free/atomic snapshot lookup, bounded overhead,
/// immediate fallback) from the **Offline Optimization Plane** (asynchronous ant exploration,
/// multi-objective fitness evaluation, pheromone updates, and atomic snapshot publication).
pub struct ACOOptimizer {
    config: AcoConfig,
    snapshot_store: Arc<SnapshotStore>,
    metrics: Arc<AcoMetricsRegistry>,
    online: OnlinePromptProcessor,
    offline: Arc<OfflineOptimizer>,
}

impl ACOOptimizer {
    /// Initializes the ACO subsystem with validated configuration.
    /// When `config.enabled` is true and no persisted snapshot was loaded, runs a fast initial
    /// offline seed pass if `execution_mode == Offline` or `AsyncBackground` so online inference
    /// has a validated strategy snapshot ready without blocking requests.
    pub fn initialize(config: AcoConfig) -> Result<Self> {
        Self::initialize_with_rules(config, Vec::new())
    }

    pub fn initialize_with_rules(config: AcoConfig, custom_rules: Vec<CategoryRule>) -> Result<Self> {
        config.validate()?;
        let graph = OperationGraph::new();
        let snapshot_store = Arc::new(SnapshotStore::new(
            graph,
            config.online_overhead_budget_ms,
            config.automatic_rollback,
        ));
        let metrics = Arc::new(AcoMetricsRegistry::new());
        let offline = OfflineOptimizer::new(
            config.clone(),
            Arc::clone(&snapshot_store),
            Arc::clone(&metrics),
        )?;
        let online = OnlinePromptProcessor::new(
            config.clone(),
            Arc::clone(&snapshot_store),
            Arc::clone(&metrics),
            custom_rules,
        );

        // Seed initial validated snapshot offline at initialization if none loaded from disk.
        if config.enabled
            && config.execution_mode != AcoExecutionMode::Disabled
            && snapshot_store.load().is_none()
        {
            let _ = offline.run_optimization_cycle();
        }

        Ok(Self {
            config,
            snapshot_store,
            metrics,
            online,
            offline,
        })
    }

    pub fn config(&self) -> &AcoConfig {
        &self.config
    }

    /// Online lookup: returns the cached strategy for `prompt_features` without blocking.
    pub fn get_strategy(&self, prompt_features: &PromptFeatures) -> Option<StrategyEntry> {
        self.online.get_strategy(prompt_features)
    }

    /// Online PromptProcessing: extracts features, looks up cached strategy, applies lightweight
    /// transformations within budget, and returns processed prompt metadata.
    pub fn process_prompt(
        &self,
        prompt: Option<&str>,
        prompt_tokens: usize,
        shared_prefix_tokens: usize,
        kind: RequestKind,
    ) -> PromptProcessingResult {
        self.online
            .process_prompt(prompt, prompt_tokens, shared_prefix_tokens, kind)
    }

    /// Non-blocking submission of sanitized evaluation feedback to the background optimizer.
    pub fn submit_feedback(&self, result: FeedbackRecord) {
        self.offline.submit_feedback(result);
    }

    /// Triggers an offline optimization cycle immediately (useful for batch training or tests).
    pub fn run_offline_optimization_now(&self, records: &[FeedbackRecord]) -> Result<u64> {
        self.offline.train_on_records(records)
    }

    /// Returns a point-in-time snapshot of all ACO, PromptProcessing, and Inference metrics.
    pub fn get_metrics(&self) -> AcoMetricsSnapshot {
        self.metrics.snapshot()
    }

    pub fn metrics_registry(&self) -> &Arc<AcoMetricsRegistry> {
        &self.metrics
    }

    pub fn snapshot_store(&self) -> &Arc<SnapshotStore> {
        &self.snapshot_store
    }

    pub fn rollback_snapshot(&self) -> Option<u64> {
        self.snapshot_store.rollback()
    }

    /// Gracefully stops background optimization workers.
    pub fn shutdown(&self) {
        self.offline.shutdown();
    }
}

impl Drop for ACOOptimizer {
    fn drop(&mut self) {
        self.shutdown();
    }
}
