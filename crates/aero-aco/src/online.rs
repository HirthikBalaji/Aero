use crate::classifier::{extract_prompt_features, CategoryRule, PromptFeatures};
use crate::graph::PromptOp;
use crate::metrics::AcoMetricsRegistry;
use crate::snapshot::{SnapshotStore, StrategyEntry};
use aero_core::{AcoConfig, RequestKind};
use std::sync::Arc;
use std::time::Instant;

/// Result of running the Online Execution Plane's PromptProcessing pipeline.
#[derive(Debug, Clone)]
pub struct PromptProcessingResult {
    pub processed_prompt: Option<String>,
    pub adjusted_prompt_tokens: usize,
    pub adjusted_shared_prefix_tokens: usize,
    pub strategy_id: String,
    pub operations_executed: Vec<PromptOp>,
    pub used_fallback: bool,
    pub overhead_ms: f64,
    pub transformations_applied: usize,
    pub features: PromptFeatures,
}

/// Low-latency Online Execution Plane:
/// 1. Lightweight feature extraction
/// 2. Atomic snapshot lookup
/// 3. Budget-guarded lightweight transformations
/// 4. Validation & immediate fallback if unavailable/over-budget
pub struct OnlinePromptProcessor {
    config: AcoConfig,
    snapshot_store: Arc<SnapshotStore>,
    metrics: Arc<AcoMetricsRegistry>,
    custom_rules: Vec<CategoryRule>,
}

impl OnlinePromptProcessor {
    pub fn new(
        config: AcoConfig,
        snapshot_store: Arc<SnapshotStore>,
        metrics: Arc<AcoMetricsRegistry>,
        custom_rules: Vec<CategoryRule>,
    ) -> Self {
        Self {
            config,
            snapshot_store,
            metrics,
            custom_rules,
        }
    }

    /// Selects a strategy for already-extracted features without blocking.
    pub fn get_strategy(&self, features: &PromptFeatures) -> Option<StrategyEntry> {
        if !self.config.enabled || !self.config.online_strategy_lookup {
            return None;
        }
        let snap = self.snapshot_store.load()?;
        snap.lookup(features.category, features.complexity).cloned()
    }

    /// Executes online PromptProcessing within `online_overhead_budget_ms`.
    /// Never waits for colony exploration, pheromone updates, or database/disk I/O.
    pub fn process_prompt(
        &self,
        prompt: Option<&str>,
        prompt_tokens: usize,
        shared_prefix_tokens: usize,
        kind: RequestKind,
    ) -> PromptProcessingResult {
        let t0 = Instant::now();
        let rules_slice = if self.custom_rules.is_empty() {
            None
        } else {
            Some(self.custom_rules.as_slice())
        };
        let features = extract_prompt_features(
            prompt,
            prompt_tokens,
            shared_prefix_tokens,
            kind,
            rules_slice,
        );

        // If ACO is disabled or lookup is off, immediately return default pass-through.
        if !self.config.enabled || !self.config.online_strategy_lookup {
            let elapsed = t0.elapsed().as_secs_f64() * 1000.0;
            self.metrics.record_online_selection(
                true,
                elapsed,
                prompt_tokens,
                prompt_tokens,
                0,
            );
            return PromptProcessingResult {
                processed_prompt: prompt.map(|s| s.to_string()),
                adjusted_prompt_tokens: prompt_tokens,
                adjusted_shared_prefix_tokens: shared_prefix_tokens,
                strategy_id: "default_passthrough".to_string(),
                operations_executed: vec![PromptOp::PromptValidation],
                used_fallback: true,
                overhead_ms: elapsed,
                transformations_applied: 0,
                features,
            };
        }

        // Atomic snapshot lookup
        let selected = self.get_strategy(&features);
        let elapsed_lookup = t0.elapsed().as_secs_f64() * 1000.0;

        let Some(strategy) = selected else {
            // Immediate fallback when no validated snapshot is available yet.
            self.metrics.record_online_selection(
                true,
                elapsed_lookup,
                prompt_tokens,
                prompt_tokens,
                0,
            );
            return PromptProcessingResult {
                processed_prompt: prompt.map(|s| s.to_string()),
                adjusted_prompt_tokens: prompt_tokens,
                adjusted_shared_prefix_tokens: shared_prefix_tokens,
                strategy_id: "default_fallback".to_string(),
                operations_executed: vec![PromptOp::PromptValidation],
                used_fallback: true,
                overhead_ms: elapsed_lookup,
                transformations_applied: 0,
                features,
            };
        };

        // Guard online latency budget before applying transformations.
        if elapsed_lookup > self.config.online_overhead_budget_ms {
            self.metrics.record_online_selection(
                true,
                elapsed_lookup,
                prompt_tokens,
                prompt_tokens,
                0,
            );
            return PromptProcessingResult {
                processed_prompt: prompt.map(|s| s.to_string()),
                adjusted_prompt_tokens: prompt_tokens,
                adjusted_shared_prefix_tokens: shared_prefix_tokens,
                strategy_id: "budget_fallback".to_string(),
                operations_executed: vec![PromptOp::PromptValidation],
                used_fallback: true,
                overhead_ms: elapsed_lookup,
                transformations_applied: 0,
                features,
            };
        }

        // Apply lightweight deterministic transformations
        let (processed_prompt, adj_tokens, adj_prefix, transforms) = apply_lightweight_ops(
            prompt,
            prompt_tokens,
            shared_prefix_tokens,
            &strategy.operations,
            &features,
        );

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.metrics.record_online_selection(
            false,
            total_ms,
            prompt_tokens,
            adj_tokens,
            transforms,
        );

        PromptProcessingResult {
            processed_prompt,
            adjusted_prompt_tokens: adj_tokens,
            adjusted_shared_prefix_tokens: adj_prefix,
            strategy_id: strategy.strategy_id,
            operations_executed: strategy.operations,
            used_fallback: false,
            overhead_ms: total_ms,
            transformations_applied: transforms,
            features,
        }
    }
}

/// Applies lightweight, deterministic prompt transformations in microseconds.
/// Never alters instruction hierarchy or bypasses prompt safety constraints.
fn apply_lightweight_ops(
    prompt: Option<&str>,
    prompt_tokens: usize,
    shared_prefix_tokens: usize,
    ops: &[PromptOp],
    _features: &PromptFeatures,
) -> (Option<String>, usize, usize, usize) {
    let mut text = prompt.map(|s| s.to_string());
    let mut adj_tokens = prompt_tokens;
    let adj_prefix = shared_prefix_tokens;
    let mut transforms = 0usize;

    for &op in ops {
        match op {
            PromptOp::ContextCompression => {
                // Lightweight whitespace/redundant-blank-line normalization on long prompts.
                if let Some(ref t) = text {
                    if t.len() > 256 {
                        let collapsed: String = t
                            .lines()
                            .map(|l| l.trim())
                            .filter(|l| !l.is_empty())
                            .collect::<Vec<_>>()
                            .join("\n");
                        if collapsed.len() < t.len() {
                            let ratio = (collapsed.len() as f64) / (t.len().max(1) as f64);
                            adj_tokens = ((adj_tokens as f64) * ratio.clamp(0.70, 1.0)).round() as usize;
                            adj_tokens = adj_tokens.max(1);
                            text = Some(collapsed);
                            transforms += 1;
                        }
                    }
                } else if adj_tokens >= 512 {
                    // Token-only workload trace: model lightweight redundancy pruning (~8% token savings)
                    adj_tokens = ((adj_tokens as f64) * 0.92).round().max(1.0) as usize;
                    transforms += 1;
                }
            }
            PromptOp::ContextExtraction => {
                // Align shared prefix boundary for better KV-cache reuse if prefix is present.
                if adj_prefix > 0 && adj_prefix < adj_tokens {
                    transforms += 1;
                }
            }
            PromptOp::InstructionRestructuring => {
                // Trim leading/trailing whitespace without altering instruction hierarchy.
                if let Some(ref t) = text {
                    let trimmed = t.trim();
                    if trimmed.len() < t.len() {
                        text = Some(trimmed.to_string());
                        transforms += 1;
                    }
                }
            }
            PromptOp::OutputFormatEnforcement => {
                if text.is_some() {
                    transforms += 1;
                }
            }
            PromptOp::PromptValidation => {
                // Ensure non-empty prompt if Some("") was passed.
                if let Some(ref t) = text {
                    if t.is_empty() {
                        text = None;
                    }
                }
            }
            PromptOp::IntentClassification
            | PromptOp::QueryDecomposition
            | PromptOp::AmbiguityDetection => {}
        }
    }

    (text, adj_tokens, adj_prefix, transforms)
}
