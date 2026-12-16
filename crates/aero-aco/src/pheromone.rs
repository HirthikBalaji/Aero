use crate::classifier::{ComplexityBucket, PromptCategory};
use crate::graph::{AntPath, PromptOp};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Edge identifier in the operation graph: `from = None` represents START.
pub type EdgeKey = (Option<PromptOp>, PromptOp);

/// Manages bounded pheromone trails per `(PromptCategory, ComplexityBucket)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PheromoneManager {
    pub pheromone_min: f64,
    pub pheromone_max: f64,
    pub evaporation_rate: f64,
    trails: BTreeMap<(PromptCategory, ComplexityBucket), BTreeMap<EdgeKey, f64>>,
}

impl PheromoneManager {
    pub fn new(pheromone_min: f64, pheromone_max: f64, evaporation_rate: f64) -> Self {
        Self {
            pheromone_min: pheromone_min.max(1e-6),
            pheromone_max: pheromone_max.max(pheromone_min + 1e-3),
            evaporation_rate: evaporation_rate.clamp(0.001, 0.999),
            trails: BTreeMap::new(),
        }
    }

    pub fn get(&self, category: PromptCategory, complexity: ComplexityBucket, from: Option<PromptOp>, to: PromptOp) -> f64 {
        self.trails
            .get(&(category, complexity))
            .and_then(|m| m.get(&(from, to)))
            .copied()
            .unwrap_or(1.0)
            .clamp(self.pheromone_min, self.pheromone_max)
    }

    /// Applies pheromone evaporation τ <- clamp((1 - ρ) * τ, τ_min, τ_max) for a category/complexity.
    pub fn evaporate(&mut self, category: PromptCategory, complexity: ComplexityBucket) {
        let keep = 1.0 - self.evaporation_rate;
        let min_v = self.pheromone_min;
        let max_v = self.pheromone_max;
        if let Some(map) = self.trails.get_mut(&(category, complexity)) {
            for val in map.values_mut() {
                *val = (*val * keep).clamp(min_v, max_v);
            }
        }
    }

    /// Reinforces all edges along `ant.operations` proportional to `fitness` (bounded in [τ_min, τ_max]).
    pub fn reinforce(&mut self, ant: &AntPath, fitness: f64) {
        let delta = fitness.clamp(0.0, 1.0) * 2.0;
        if delta <= 0.0 {
            return;
        }
        let min_v = self.pheromone_min;
        let max_v = self.pheromone_max;
        let map = self
            .trails
            .entry((ant.category, ant.complexity))
            .or_default();

        let mut prev: Option<PromptOp> = None;
        for &op in &ant.operations {
            let entry = map.entry((prev, op)).or_insert(1.0);
            *entry = (*entry + delta).clamp(min_v, max_v);
            prev = Some(op);
        }
    }

    pub fn edge_count(&self) -> usize {
        self.trails.values().map(|m| m.len()).sum()
    }
}
