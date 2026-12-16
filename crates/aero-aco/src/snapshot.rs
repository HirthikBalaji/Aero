use crate::classifier::{ComplexityBucket, PromptCategory};
use crate::graph::{OperationGraph, PromptOp};
use aero_core::{AeroError, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SNAPSHOT_COMPAT_VERSION: &str = "aero-aco-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotValidationStatus {
    Valid,
    Invalid,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyEntry {
    pub strategy_id: String,
    pub category: PromptCategory,
    pub complexity: ComplexityBucket,
    pub operations: Vec<PromptOp>,
    pub fitness_score: f64,
    pub expected_overhead_ms: f64,
    pub validated: bool,
}

/// Immutable, versioned strategy snapshot consumed by the online execution plane.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategySnapshot {
    pub version: u64,
    pub created_at_epoch_ms: u64,
    pub compatibility_version: String,
    pub validation_status: SnapshotValidationStatus,
    pub strategies: BTreeMap<(PromptCategory, ComplexityBucket), StrategyEntry>,
    pub checksum: u64,
}

impl StrategySnapshot {
    pub fn build(
        version: u64,
        strategies: BTreeMap<(PromptCategory, ComplexityBucket), StrategyEntry>,
    ) -> Self {
        let created_at_epoch_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let mut snap = Self {
            version,
            created_at_epoch_ms,
            compatibility_version: SNAPSHOT_COMPAT_VERSION.to_string(),
            validation_status: SnapshotValidationStatus::Valid,
            strategies,
            checksum: 0,
        };
        snap.checksum = snap.compute_checksum();
        snap
    }

    pub fn compute_checksum(&self) -> u64 {
        // Deterministic FNV-1a 64-bit hash over version, compat, and strategy entries.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&mut h, &self.version.to_le_bytes());
        mix(&mut h, self.compatibility_version.as_bytes());
        for ((cat, comp), entry) in &self.strategies {
            mix(&mut h, cat.as_str().as_bytes());
            mix(&mut h, &[(*comp) as u8]);
            mix(&mut h, entry.strategy_id.as_bytes());
            for op in &entry.operations {
                mix(&mut h, &[op.index() as u8]);
            }
            mix(&mut h, &entry.fitness_score.to_bits().to_le_bytes());
        }
        h
    }

    /// Validates compatibility, checksum integrity, non-empty strategies, finite fitness scores,
    /// and DAG validity of every strategy's operations.
    pub fn validate(&self, graph: &OperationGraph, max_overhead_budget_ms: f64) -> Result<()> {
        if self.compatibility_version != SNAPSHOT_COMPAT_VERSION {
            return Err(AeroError::InvalidConfig(format!(
                "Incompatible snapshot version: {}",
                self.compatibility_version
            )));
        }
        if self.validation_status != SnapshotValidationStatus::Valid {
            return Err(AeroError::InvalidConfig(
                "Snapshot marked as invalid".to_string(),
            ));
        }
        if self.checksum != self.compute_checksum() {
            return Err(AeroError::InvalidConfig(
                "Snapshot checksum verification failed (corrupted snapshot)".to_string(),
            ));
        }
        if self.strategies.is_empty() {
            return Err(AeroError::InvalidConfig(
                "Snapshot contains no strategies".to_string(),
            ));
        }
        for ((cat, comp), entry) in &self.strategies {
            if entry.category != *cat || entry.complexity != *comp {
                return Err(AeroError::InvalidConfig(format!(
                    "Mismatched key/entry category for {}",
                    entry.strategy_id
                )));
            }
            if !entry.fitness_score.is_finite() || !(0.0..=1.0).contains(&entry.fitness_score) {
                return Err(AeroError::InvalidConfig(format!(
                    "Invalid fitness score for {}",
                    entry.strategy_id
                )));
            }
            if !entry.expected_overhead_ms.is_finite()
                || entry.expected_overhead_ms < 0.0
                || entry.expected_overhead_ms > max_overhead_budget_ms * 2.0
            {
                return Err(AeroError::InvalidConfig(format!(
                    "Overhead {}ms out of bounds for {}",
                    entry.expected_overhead_ms, entry.strategy_id
                )));
            }
            if !entry.validated || !graph.is_valid_path(&entry.operations) {
                return Err(AeroError::InvalidConfig(format!(
                    "Invalid operation DAG path in strategy {}",
                    entry.strategy_id
                )));
            }
        }
        Ok(())
    }

    pub fn lookup(&self, category: PromptCategory, complexity: ComplexityBucket) -> Option<&StrategyEntry> {
        self.strategies
            .get(&(category, complexity))
            .or_else(|| self.strategies.get(&(category, ComplexityBucket::Medium)))
            .or_else(|| self.strategies.get(&(PromptCategory::Unknown, complexity)))
            .or_else(|| self.strategies.get(&(PromptCategory::Unknown, ComplexityBucket::Low)))
    }

    pub fn mean_fitness(&self) -> f64 {
        if self.strategies.is_empty() {
            return 0.0;
        }
        self.strategies.values().map(|e| e.fitness_score).sum::<f64>() / (self.strategies.len() as f64)
    }
}

/// Thread-safe, atomic-swap snapshot store with rollback support.
pub struct SnapshotStore {
    current: RwLock<Option<Arc<StrategySnapshot>>>,
    previous_valid: RwLock<Option<Arc<StrategySnapshot>>>,
    graph: OperationGraph,
    max_overhead_budget_ms: f64,
    automatic_rollback: bool,
}

impl SnapshotStore {
    pub fn new(graph: OperationGraph, max_overhead_budget_ms: f64, automatic_rollback: bool) -> Self {
        Self {
            current: RwLock::new(None),
            previous_valid: RwLock::new(None),
            graph,
            max_overhead_budget_ms,
            automatic_rollback,
        }
    }

    /// Lock-free-style fast pointer clone for online inference.
    pub fn load(&self) -> Option<Arc<StrategySnapshot>> {
        self.current.read().ok().and_then(|guard| guard.clone())
    }

    /// Validates and atomically swaps in a new snapshot, keeping the prior valid snapshot for rollback.
    pub fn publish(&self, snapshot: StrategySnapshot) -> Result<u64> {
        if let Err(err) = snapshot.validate(&self.graph, self.max_overhead_budget_ms) {
            if self.automatic_rollback {
                let _ = self.rollback();
            }
            return Err(err);
        }
        let version = snapshot.version;
        let arc = Arc::new(snapshot);
        if let Ok(mut cur) = self.current.write() {
            if let Some(prev) = cur.take() {
                if let Ok(mut prev_guard) = self.previous_valid.write() {
                    *prev_guard = Some(prev);
                }
            }
            *cur = Some(arc);
        }
        Ok(version)
    }

    /// Rolls back to the last known valid snapshot if available.
    pub fn rollback(&self) -> Option<u64> {
        let prev = self.previous_valid.write().ok()?.take()?;
        let version = prev.version;
        if let Ok(mut cur) = self.current.write() {
            *cur = Some(prev);
        }
        Some(version)
    }

    pub fn save_to_path(&self, path: &Path) -> Result<()> {
        let snap = self
            .load()
            .ok_or_else(|| AeroError::InvalidConfig("No active snapshot to persist".to_string()))?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(snap.as_ref())?;
        // Atomic write via temp file + rename where possible.
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn load_from_path(&self, path: &Path) -> Result<u64> {
        let raw = std::fs::read_to_string(path)?;
        let snap: StrategySnapshot = serde_json::from_str(&raw)?;
        self.publish(snap)
    }
}
