use crate::classifier::{ComplexityBucket, PromptCategory};
use crate::graph::{operation_spec, AntPath, PromptOp};
use serde::{Deserialize, Serialize};

/// Historical benchmark/feedback record used by the offline optimizer.
/// Contains NO raw user prompts (data minimization & redaction).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedbackRecord {
    pub strategy_id: String,
    pub category: PromptCategory,
    pub complexity: ComplexityBucket,
    pub processing_duration_ms: f64,
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub benchmark_correctness: Option<f64>,
    pub quality_score: f64,
    pub failed: bool,
    pub failure_reason: Option<String>,
    /// Optional operations executed if known.
    #[serde(default)]
    pub operations: Vec<PromptOp>,
}

/// Multi-objective weights for evaluating candidate ant paths.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitnessWeights {
    pub quality_weight: f64,
    pub latency_weight: f64,
    pub token_cost_weight: f64,
    pub failure_penalty: f64,
    pub target_overhead_ms: f64,
}

impl Default for FitnessWeights {
    fn default() -> Self {
        Self {
            quality_weight: 0.50,
            latency_weight: 0.30,
            token_cost_weight: 0.20,
            failure_penalty: 0.45,
            target_overhead_ms: 2.0,
        }
    }
}

/// Evaluates candidate ant paths using a bounded, normalized multi-objective fitness score in [0, 1].
#[derive(Debug, Clone)]
pub struct FitnessEvaluator {
    pub weights: FitnessWeights,
}

impl Default for FitnessEvaluator {
    fn default() -> Self {
        Self::new(FitnessWeights::default())
    }
}

impl FitnessEvaluator {
    pub fn new(weights: FitnessWeights) -> Self {
        Self { weights }
    }

    /// Computes normalized fitness in [0.0, 1.0] for `ant` given matching historical records.
    pub fn evaluate(&self, ant: &AntPath, history: &[FeedbackRecord]) -> f64 {
        // Prior estimates from the operation graph
        let mut prior_quality = 0.45_f64;
        let mut prior_token_ratio = 1.0_f64;
        for &op in &ant.operations {
            let spec = operation_spec(op);
            prior_quality += spec.base_quality_gain * self.category_op_relevance(ant.category, op);
            prior_token_ratio *= spec.token_retention_ratio;
        }
        prior_quality = prior_quality.clamp(0.0, 1.0);

        // Empirical adjustment from matching historical records (either exact strategy_id or same category)
        let exact_matches: Vec<&FeedbackRecord> = history
            .iter()
            .filter(|r| r.strategy_id == ant.strategy_id)
            .collect();
        let cat_matches: Vec<&FeedbackRecord> = history
            .iter()
            .filter(|r| r.category == ant.category && r.complexity == ant.complexity)
            .collect();

        let (emp_quality, emp_latency_ms, emp_fail_rate, emp_weight) = if !exact_matches.is_empty() {
            let n = exact_matches.len() as f64;
            let q = exact_matches
                .iter()
                .map(|r| r.benchmark_correctness.unwrap_or(r.quality_score))
                .sum::<f64>()
                / n;
            let lat = exact_matches.iter().map(|r| r.processing_duration_ms).sum::<f64>() / n;
            let fail = exact_matches.iter().filter(|r| r.failed).count() as f64 / n;
            (q, lat, fail, 0.70)
        } else if !cat_matches.is_empty() {
            let n = cat_matches.len() as f64;
            let q = cat_matches
                .iter()
                .map(|r| r.benchmark_correctness.unwrap_or(r.quality_score))
                .sum::<f64>()
                / n;
            let lat = cat_matches.iter().map(|r| r.processing_duration_ms).sum::<f64>() / n;
            let fail = cat_matches.iter().filter(|r| r.failed).count() as f64 / n;
            (q, lat, fail, 0.35)
        } else {
            (prior_quality, ant.estimated_overhead_ms, 0.0, 0.0)
        };

        let blended_quality =
            (1.0 - emp_weight) * prior_quality + emp_weight * emp_quality.clamp(0.0, 1.0);
        let blended_latency =
            (1.0 - emp_weight) * ant.estimated_overhead_ms + emp_weight * emp_latency_ms.max(0.0);

        // Latency score: 1.0 when <= target_overhead_ms, decays smoothly as latency rises.
        let latency_score =
            1.0 / (1.0 + (blended_latency / self.weights.target_overhead_ms.max(0.1)).powi(2));

        // Token efficiency: compressing long contexts is rewarded, bloat is penalized.
        let token_score = match ant.category {
            PromptCategory::LongContext | PromptCategory::Summarization => {
                (1.15 - prior_token_ratio).clamp(0.0, 1.0)
            }
            _ => (1.05 - (prior_token_ratio - 0.95).abs()).clamp(0.0, 1.0),
        };

        let raw = self.weights.quality_weight * blended_quality
            + self.weights.latency_weight * latency_score
            + self.weights.token_cost_weight * token_score
            - self.weights.failure_penalty * emp_fail_rate;

        raw.clamp(0.0, 1.0)
    }

    fn category_op_relevance(&self, category: PromptCategory, op: PromptOp) -> f64 {
        match (category, op) {
            (PromptCategory::SimpleFactual, PromptOp::PromptValidation) => 1.4,
            (PromptCategory::SimpleFactual, PromptOp::ContextCompression) => 0.1,
            (PromptCategory::SimpleFactual, PromptOp::QueryDecomposition) => 0.1,
            (PromptCategory::LongContext, PromptOp::ContextCompression) => 1.5,
            (PromptCategory::LongContext, PromptOp::ContextExtraction) => 1.4,
            (PromptCategory::ComplexMultiStep, PromptOp::QueryDecomposition) => 1.5,
            (PromptCategory::ComplexMultiStep, PromptOp::InstructionRestructuring) => 1.3,
            (PromptCategory::StructuredExtraction, PromptOp::OutputFormatEnforcement) => 1.6,
            (PromptCategory::Coding, PromptOp::InstructionRestructuring) => 1.3,
            (PromptCategory::MathematicalReasoning, PromptOp::QueryDecomposition) => 1.4,
            (PromptCategory::Summarization, PromptOp::ContextCompression) => 1.4,
            _ => 0.8,
        }
    }
}
