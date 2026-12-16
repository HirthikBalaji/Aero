use crate::classifier::{ComplexityBucket, PromptCategory};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

/// Atomic prompt-processing operations that form the directed strategy graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptOp {
    IntentClassification,
    ContextExtraction,
    QueryDecomposition,
    AmbiguityDetection,
    ContextCompression,
    InstructionRestructuring,
    OutputFormatEnforcement,
    PromptValidation,
}

impl PromptOp {
    pub const ALL: [PromptOp; 8] = [
        PromptOp::IntentClassification,
        PromptOp::ContextExtraction,
        PromptOp::QueryDecomposition,
        PromptOp::AmbiguityDetection,
        PromptOp::ContextCompression,
        PromptOp::InstructionRestructuring,
        PromptOp::OutputFormatEnforcement,
        PromptOp::PromptValidation,
    ];

    pub fn index(&self) -> usize {
        match self {
            PromptOp::IntentClassification => 0,
            PromptOp::ContextExtraction => 1,
            PromptOp::QueryDecomposition => 2,
            PromptOp::AmbiguityDetection => 3,
            PromptOp::ContextCompression => 4,
            PromptOp::InstructionRestructuring => 5,
            PromptOp::OutputFormatEnforcement => 6,
            PromptOp::PromptValidation => 7,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            PromptOp::IntentClassification => "intent_classification",
            PromptOp::ContextExtraction => "context_extraction",
            PromptOp::QueryDecomposition => "query_decomposition",
            PromptOp::AmbiguityDetection => "ambiguity_detection",
            PromptOp::ContextCompression => "context_compression",
            PromptOp::InstructionRestructuring => "instruction_restructuring",
            PromptOp::OutputFormatEnforcement => "output_format_enforcement",
            PromptOp::PromptValidation => "prompt_validation",
        }
    }
}

/// Static metadata & heuristic priors for each prompt-processing operation.
#[derive(Debug, Clone)]
pub struct OperationSpec {
    pub op: PromptOp,
    pub base_overhead_ms: f64,
    pub token_retention_ratio: f64,
    pub base_quality_gain: f64,
    /// Optional prerequisite: at least one of these ops must appear earlier if non-empty.
    pub requires_any: &'static [PromptOp],
}

pub fn operation_spec(op: PromptOp) -> OperationSpec {
    match op {
        PromptOp::IntentClassification => OperationSpec {
            op,
            base_overhead_ms: 0.08,
            token_retention_ratio: 1.0,
            base_quality_gain: 0.06,
            requires_any: &[],
        },
        PromptOp::ContextExtraction => OperationSpec {
            op,
            base_overhead_ms: 0.18,
            token_retention_ratio: 0.96,
            base_quality_gain: 0.12,
            requires_any: &[],
        },
        PromptOp::QueryDecomposition => OperationSpec {
            op,
            base_overhead_ms: 0.25,
            token_retention_ratio: 1.04,
            base_quality_gain: 0.16,
            requires_any: &[PromptOp::IntentClassification, PromptOp::AmbiguityDetection],
        },
        PromptOp::AmbiguityDetection => OperationSpec {
            op,
            base_overhead_ms: 0.10,
            token_retention_ratio: 1.0,
            base_quality_gain: 0.08,
            requires_any: &[],
        },
        PromptOp::ContextCompression => OperationSpec {
            op,
            base_overhead_ms: 0.30,
            token_retention_ratio: 0.82,
            base_quality_gain: 0.05,
            requires_any: &[PromptOp::ContextExtraction],
        },
        PromptOp::InstructionRestructuring => OperationSpec {
            op,
            base_overhead_ms: 0.15,
            token_retention_ratio: 0.98,
            base_quality_gain: 0.14,
            requires_any: &[],
        },
        PromptOp::OutputFormatEnforcement => OperationSpec {
            op,
            base_overhead_ms: 0.08,
            token_retention_ratio: 1.02,
            base_quality_gain: 0.12,
            requires_any: &[],
        },
        PromptOp::PromptValidation => OperationSpec {
            op,
            base_overhead_ms: 0.05,
            token_retention_ratio: 1.0,
            base_quality_gain: 0.05,
            requires_any: &[],
        },
    }
}

/// Directed Acyclic Graph (DAG) of valid prompt-processing transitions.
#[derive(Debug, Clone)]
pub struct OperationGraph {
    /// Allowed directed transitions from `op` -> next `PromptOp`s.
    edges: BTreeMap<PromptOp, Vec<PromptOp>>,
    /// Allowed entry operations from virtual START node.
    start_ops: Vec<PromptOp>,
}

impl Default for OperationGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl OperationGraph {
    pub fn new() -> Self {
        let mut edges = BTreeMap::new();
        edges.insert(
            PromptOp::IntentClassification,
            vec![
                PromptOp::ContextExtraction,
                PromptOp::AmbiguityDetection,
                PromptOp::QueryDecomposition,
                PromptOp::InstructionRestructuring,
                PromptOp::OutputFormatEnforcement,
                PromptOp::PromptValidation,
            ],
        );
        edges.insert(
            PromptOp::AmbiguityDetection,
            vec![
                PromptOp::QueryDecomposition,
                PromptOp::ContextExtraction,
                PromptOp::InstructionRestructuring,
                PromptOp::PromptValidation,
            ],
        );
        edges.insert(
            PromptOp::ContextExtraction,
            vec![
                PromptOp::ContextCompression,
                PromptOp::InstructionRestructuring,
                PromptOp::OutputFormatEnforcement,
                PromptOp::PromptValidation,
            ],
        );
        edges.insert(
            PromptOp::QueryDecomposition,
            vec![
                PromptOp::ContextExtraction,
                PromptOp::InstructionRestructuring,
                PromptOp::OutputFormatEnforcement,
                PromptOp::PromptValidation,
            ],
        );
        edges.insert(
            PromptOp::ContextCompression,
            vec![
                PromptOp::InstructionRestructuring,
                PromptOp::OutputFormatEnforcement,
                PromptOp::PromptValidation,
            ],
        );
        edges.insert(
            PromptOp::InstructionRestructuring,
            vec![PromptOp::OutputFormatEnforcement, PromptOp::PromptValidation],
        );
        edges.insert(
            PromptOp::OutputFormatEnforcement,
            vec![PromptOp::PromptValidation],
        );
        edges.insert(PromptOp::PromptValidation, vec![]);

        let start_ops = vec![
            PromptOp::IntentClassification,
            PromptOp::ContextExtraction,
            PromptOp::AmbiguityDetection,
            PromptOp::InstructionRestructuring,
            PromptOp::OutputFormatEnforcement,
            PromptOp::PromptValidation,
        ];

        Self { edges, start_ops }
    }

    pub fn start_ops(&self) -> &[PromptOp] {
        &self.start_ops
    }

    pub fn neighbors(&self, op: PromptOp) -> &[PromptOp] {
        self.edges.get(&op).map(|v| v.as_slice()).unwrap_or(&[])
    }

    /// Returns valid next operations given already-visited operations, enforcing DAG order and dependencies.
    pub fn valid_next_ops(&self, current: Option<PromptOp>, visited: &HashSet<PromptOp>) -> Vec<PromptOp> {
        let candidates = match current {
            None => self.start_ops.as_slice(),
            Some(op) => self.neighbors(op),
        };
        candidates
            .iter()
            .copied()
            .filter(|cand| {
                if visited.contains(cand) {
                    return false;
                }
                let spec = operation_spec(*cand);
                if spec.requires_any.is_empty() {
                    true
                } else {
                    spec.requires_any.iter().any(|req| visited.contains(req))
                }
            })
            .collect()
    }

    /// Validates that a sequence of operations is a legal path in the DAG ending in `PromptValidation`.
    pub fn is_valid_path(&self, path: &[PromptOp]) -> bool {
        if path.is_empty() || path.last() != Some(&PromptOp::PromptValidation) {
            return false;
        }
        let mut visited = HashSet::new();
        let mut prev: Option<PromptOp> = None;
        for &op in path {
            let valid = self.valid_next_ops(prev, &visited);
            if !valid.contains(&op) {
                return false;
            }
            visited.insert(op);
            prev = Some(op);
        }
        true
    }
}

/// Heuristic desirability η(op, category, complexity) favoring low-latency/high-gain ops.
pub fn heuristic_desirability(
    op: PromptOp,
    category: PromptCategory,
    complexity: ComplexityBucket,
) -> f64 {
    let spec = operation_spec(op);
    let latency_factor = 1.0 / (0.1 + spec.base_overhead_ms);

    let category_affinity = match (category, op) {
        (PromptCategory::SimpleFactual, PromptOp::PromptValidation) => 2.5,
        (PromptCategory::SimpleFactual, PromptOp::IntentClassification) => 1.3,
        (PromptCategory::SimpleFactual, PromptOp::ContextCompression) => 0.2,
        (PromptCategory::SimpleFactual, PromptOp::QueryDecomposition) => 0.15,

        (PromptCategory::LongContext, PromptOp::ContextExtraction) => 2.2,
        (PromptCategory::LongContext, PromptOp::ContextCompression) => 2.4,
        (PromptCategory::LongContext, PromptOp::PromptValidation) => 1.2,

        (PromptCategory::ComplexMultiStep, PromptOp::QueryDecomposition) => 2.3,
        (PromptCategory::ComplexMultiStep, PromptOp::InstructionRestructuring) => 2.0,
        (PromptCategory::ComplexMultiStep, PromptOp::AmbiguityDetection) => 1.6,

        (PromptCategory::StructuredExtraction, PromptOp::OutputFormatEnforcement) => 2.6,
        (PromptCategory::StructuredExtraction, PromptOp::ContextExtraction) => 1.7,

        (PromptCategory::Coding, PromptOp::InstructionRestructuring) => 1.9,
        (PromptCategory::Coding, PromptOp::OutputFormatEnforcement) => 1.6,

        (PromptCategory::MathematicalReasoning, PromptOp::QueryDecomposition) => 2.0,
        (PromptCategory::MathematicalReasoning, PromptOp::AmbiguityDetection) => 1.5,

        (PromptCategory::Summarization, PromptOp::ContextExtraction) => 1.8,
        (PromptCategory::Summarization, PromptOp::ContextCompression) => 1.9,

        _ => 1.0,
    };

    let complexity_scale = match (complexity, op) {
        (ComplexityBucket::Low, PromptOp::PromptValidation) => 1.8,
        (ComplexityBucket::Low, PromptOp::QueryDecomposition) => 0.3,
        (ComplexityBucket::High, PromptOp::ContextCompression) => 1.4,
        (ComplexityBucket::High, PromptOp::InstructionRestructuring) => 1.3,
        _ => 1.0,
    };

    (spec.base_quality_gain * 4.0 + latency_factor * 0.25) * category_affinity * complexity_scale
}

/// Candidate pipeline constructed by an ant.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AntPath {
    pub strategy_id: String,
    pub category: PromptCategory,
    pub complexity: ComplexityBucket,
    pub operations: Vec<PromptOp>,
    pub estimated_overhead_ms: f64,
}

/// Deterministic PRNG (SplitMix64) for reproducible ant exploration.
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1_u64 << 53) as f64)
    }
}

/// Computes ACO transition probabilities P(i -> j) = [τ_ij]^α * [η_ij]^β / Σ([τ_ik]^α * [η_ik]^β).
pub fn transition_probabilities(
    candidates: &[PromptOp],
    pheromones: &[f64],
    heuristics: &[f64],
    alpha: f64,
    beta: f64,
) -> Vec<f64> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let weights: Vec<f64> = candidates
        .iter()
        .enumerate()
        .map(|(idx, _)| {
            let tau = pheromones.get(idx).copied().unwrap_or(1.0).max(1e-6);
            let eta = heuristics.get(idx).copied().unwrap_or(1.0).max(1e-6);
            tau.powf(alpha) * eta.powf(beta)
        })
        .collect();
    let sum: f64 = weights.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let uniform = 1.0 / (candidates.len() as f64);
        return vec![uniform; candidates.len()];
    }
    weights.into_iter().map(|w| w / sum).collect()
}

pub struct AntGenerator {
    graph: OperationGraph,
}

impl Default for AntGenerator {
    fn default() -> Self {
        Self::new(OperationGraph::new())
    }
}

impl AntGenerator {
    pub fn new(graph: OperationGraph) -> Self {
        Self { graph }
    }

    pub fn graph(&self) -> &OperationGraph {
        &self.graph
    }

    /// Generates one valid candidate `AntPath` for `(category, complexity)` using edge pheromones.
    pub fn generate_ant<F>(
        &self,
        category: PromptCategory,
        complexity: ComplexityBucket,
        alpha: f64,
        beta: f64,
        rng: &mut DeterministicRng,
        edge_pheromone: F,
    ) -> AntPath
    where
        F: Fn(Option<PromptOp>, PromptOp) -> f64,
    {
        let mut ops = Vec::new();
        let mut visited = HashSet::new();
        let mut current: Option<PromptOp> = None;

        // Bound max path length to number of operations.
        for _ in 0..PromptOp::ALL.len() {
            let candidates = self.graph.valid_next_ops(current, &visited);
            if candidates.is_empty() {
                break;
            }
            let taus: Vec<f64> = candidates
                .iter()
                .map(|&next| edge_pheromone(current, next))
                .collect();
            let etas: Vec<f64> = candidates
                .iter()
                .map(|&next| heuristic_desirability(next, category, complexity))
                .collect();
            let probs = transition_probabilities(&candidates, &taus, &etas, alpha, beta);

            let r = rng.next_f64();
            let mut cum = 0.0;
            let mut chosen = *candidates.last().unwrap();
            for (cand, p) in candidates.iter().zip(probs.iter()) {
                cum += p;
                if r <= cum {
                    chosen = *cand;
                    break;
                }
            }

            ops.push(chosen);
            visited.insert(chosen);
            current = Some(chosen);

            if chosen == PromptOp::PromptValidation {
                break;
            }
        }

        if ops.last() != Some(&PromptOp::PromptValidation) {
            ops.push(PromptOp::PromptValidation);
        }

        let estimated_overhead_ms: f64 = ops.iter().map(|op| operation_spec(*op).base_overhead_ms).sum();
        let strategy_id = format!(
            "aco-{}-{}-{}",
            category.as_str(),
            match complexity {
                ComplexityBucket::Low => "low",
                ComplexityBucket::Medium => "med",
                ComplexityBucket::High => "high",
            },
            ops.iter().map(|o| (o.index() + 1).to_string()).collect::<String>()
        );

        AntPath {
            strategy_id,
            category,
            complexity,
            operations: ops,
            estimated_overhead_ms,
        }
    }
}
