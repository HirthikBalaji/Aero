use crate::classifier::{ComplexityBucket, PromptCategory};
use crate::fitness::{FeedbackRecord, FitnessEvaluator};
use crate::graph::{AntGenerator, AntPath, DeterministicRng, OperationGraph, PromptOp};
use crate::metrics::AcoMetricsRegistry;
use crate::pheromone::PheromoneManager;
use crate::snapshot::{SnapshotStore, StrategyEntry, StrategySnapshot};
use aero_core::{AcoConfig, AcoExecutionMode, Result};
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Runs the Offline Optimization Plane: ant generation, multi-objective fitness evaluation,
/// pheromone evaporation & reinforcement, snapshot construction, validation, and atomic publication.
pub struct OfflineOptimizer {
    config: AcoConfig,
    graph: OperationGraph,
    ant_gen: AntGenerator,
    evaluator: FitnessEvaluator,
    pheromones: Mutex<PheromoneManager>,
    history: Mutex<VecDeque<FeedbackRecord>>,
    rng: Mutex<DeterministicRng>,
    version_counter: AtomicU64,
    snapshot_store: Arc<SnapshotStore>,
    metrics: Arc<AcoMetricsRegistry>,
    queue_depth: Arc<AtomicUsize>,
    tx: Option<SyncSender<FeedbackRecord>>,
    stop_flag: Arc<AtomicBool>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl OfflineOptimizer {
    pub fn new(
        config: AcoConfig,
        snapshot_store: Arc<SnapshotStore>,
        metrics: Arc<AcoMetricsRegistry>,
    ) -> Result<Arc<Self>> {
        config.validate()?;
        let graph = OperationGraph::new();
        let ant_gen = AntGenerator::new(graph.clone());
        let pheromones = PheromoneManager::new(
            config.pheromone_min,
            config.pheromone_max,
            config.evaporation_rate,
        );
        let rng = DeterministicRng::new(config.seed);

        // Try loading persisted snapshot if configured
        let mut initial_version = 0_u64;
        if config.persist_snapshots {
            if let Some(ref p) = config.snapshot_path {
                let path = PathBuf::from(p);
                if path.exists() {
                    if let Ok(ver) = snapshot_store.load_from_path(&path) {
                        initial_version = ver;
                    }
                }
            }
        }

        let (tx, rx) = mpsc::sync_channel::<FeedbackRecord>(config.feedback_queue_size);
        let stop_flag = Arc::new(AtomicBool::new(false));
        let queue_depth = Arc::new(AtomicUsize::new(0));

        let opt = Arc::new(Self {
            config: config.clone(),
            graph,
            ant_gen,
            evaluator: FitnessEvaluator::default(),
            pheromones: Mutex::new(pheromones),
            history: Mutex::new(VecDeque::with_capacity(config.max_history_records.min(4096))),
            rng: Mutex::new(rng),
            version_counter: AtomicU64::new(initial_version),
            snapshot_store,
            metrics,
            queue_depth,
            tx: Some(tx),
            stop_flag,
            workers: Mutex::new(Vec::new()),
        });

        // Spawn bounded background worker if enabled and not in Disabled mode.
        if config.enabled
            && config.background_learning
            && config.execution_mode != AcoExecutionMode::Disabled
        {
            let opt_bg = Arc::clone(&opt);
            let rx_mutex = Arc::new(Mutex::new(rx));
            let mut handles = opt.workers.lock().unwrap();
            // Bound to 1 worker receiving from the mpsc channel (respecting max_background_workers >= 1).
            let handle = thread::Builder::new()
                .name("aero-aco-bg-opt".to_string())
                .spawn(move || {
                    opt_bg.background_loop(rx_mutex);
                })
                .ok();
            if let Some(h) = handle {
                handles.push(h);
            }
        }

        Ok(opt)
    }

    /// Non-blocking feedback submission from the online plane.
    /// Applies backpressure by dropping when the bounded queue is full (never blocks inference).
    pub fn submit_feedback(&self, mut record: FeedbackRecord) {
        if !self.config.enabled || !self.config.background_learning {
            return;
        }
        // Data minimization: sanitize failure_reason length if present.
        if self.config.redact_prompts {
            if let Some(ref mut reason) = record.failure_reason {
                if reason.len() > 128 {
                    reason.truncate(128);
                }
            }
        }
        if let Some(ref tx) = self.tx {
            match tx.try_send(record) {
                Ok(()) => {
                    let depth = self.queue_depth.fetch_add(1, Ordering::Relaxed) + 1;
                    self.metrics.set_queue_depth(depth);
                }
                Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                    self.metrics.inc_dropped();
                }
            }
        }
    }

    fn background_loop(&self, rx_mutex: Arc<Mutex<mpsc::Receiver<FeedbackRecord>>>) {
        let batch_trigger = 16usize;
        let mut pending_since_opt = 0usize;

        while !self.stop_flag.load(Ordering::Relaxed) {
            let msg = {
                let Ok(rx) = rx_mutex.lock() else {
                    break;
                };
                rx.recv_timeout(Duration::from_millis(50))
            };

            match msg {
                Ok(rec) => {
                    let depth = self.queue_depth.saturating_sub_one();
                    self.metrics.set_queue_depth(depth);
                    self.push_history(rec);
                    pending_since_opt += 1;

                    if pending_since_opt >= batch_trigger {
                        pending_since_opt = 0;
                        // Isolate worker errors so background optimization never crashes runtime.
                        let _ = self.run_optimization_cycle();
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if pending_since_opt > 0 && !self.stop_flag.load(Ordering::Relaxed) {
                        pending_since_opt = 0;
                        let _ = self.run_optimization_cycle();
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
    }

    fn push_history(&self, rec: FeedbackRecord) {
        if let Ok(mut hist) = self.history.lock() {
            while hist.len() >= self.config.max_history_records.max(1) {
                hist.pop_front();
            }
            hist.push_back(rec);
        }
    }

    /// Runs a full offline ACO optimization cycle over the operation graph & historical records,
    /// producing and atomically publishing a validated `StrategySnapshot`.
    pub fn run_optimization_cycle(&self) -> Result<u64> {
        let t0 = Instant::now();
        let history_snapshot: Vec<FeedbackRecord> = self
            .history
            .lock()
            .map(|h| h.iter().cloned().collect())
            .unwrap_or_default();

        let mut strategies: BTreeMap<(PromptCategory, ComplexityBucket), StrategyEntry> =
            BTreeMap::new();
        let mut total_pheromone_updates = 0_u64;

        let complexities = [
            ComplexityBucket::Low,
            ComplexityBucket::Medium,
            ComplexityBucket::High,
        ];

        for &category in &PromptCategory::ALL {
            for &complexity in &complexities {
                let mut best_ant: Option<(AntPath, f64)> = None;

                for _iter in 0..self.config.iterations {
                    let mut iter_ants: Vec<(AntPath, f64)> =
                        Vec::with_capacity(self.config.ants_per_iteration);

                    for _ant_idx in 0..self.config.ants_per_iteration {
                        let ant = {
                            let pher = self.pheromones.lock().unwrap();
                            let mut rng = self.rng.lock().unwrap();
                            self.ant_gen.generate_ant(
                                category,
                                complexity,
                                self.config.alpha,
                                self.config.beta,
                                &mut rng,
                                |from, to| pher.get(category, complexity, from, to),
                            )
                        };
                        let fitness = self.evaluator.evaluate(&ant, &history_snapshot);
                        iter_ants.push((ant, fitness));
                    }

                    // Sort iteration ants descending by fitness
                    iter_ants.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                    });

                    if let Some((top_ant, top_fit)) = iter_ants.first() {
                        if best_ant.as_ref().map(|(_, f)| *top_fit > *f).unwrap_or(true) {
                            best_ant = Some((top_ant.clone(), *top_fit));
                        }
                    }

                    // Evaporate + reinforce top-2 elitist ants
                    if let Ok(mut pher) = self.pheromones.lock() {
                        pher.evaporate(category, complexity);
                        for (ant, fit) in iter_ants.iter().take(2) {
                            pher.reinforce(ant, *fit);
                            total_pheromone_updates += 1;
                        }
                    }
                }

                if let Some((ant, fitness)) = best_ant {
                    let valid = self.graph.is_valid_path(&ant.operations)
                        && ant.estimated_overhead_ms <= self.config.online_overhead_budget_ms;
                    let entry = if valid {
                        StrategyEntry {
                            strategy_id: ant.strategy_id,
                            category,
                            complexity,
                            operations: ant.operations,
                            fitness_score: fitness,
                            expected_overhead_ms: ant.estimated_overhead_ms,
                            validated: true,
                        }
                    } else {
                        // Safe minimal fallback strategy
                        StrategyEntry {
                            strategy_id: format!("fallback-{}", category.as_str()),
                            category,
                            complexity,
                            operations: vec![PromptOp::PromptValidation],
                            fitness_score: 0.5,
                            expected_overhead_ms: 0.05,
                            validated: true,
                        }
                    };
                    strategies.insert((category, complexity), entry);
                }
            }
        }

        let version = self.version_counter.fetch_add(1, Ordering::SeqCst) + 1;
        let snapshot = StrategySnapshot::build(version, strategies);
        let mean_fitness = snapshot.mean_fitness();

        let published_ver = self.snapshot_store.publish(snapshot)?;

        if self.config.persist_snapshots {
            if let Some(ref p) = self.config.snapshot_path {
                let _ = self.snapshot_store.save_to_path(&PathBuf::from(p));
            }
        }

        let duration_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.metrics.record_optimization_cycle(
            published_ver,
            total_pheromone_updates,
            duration_ms,
            mean_fitness,
        );

        Ok(published_ver)
    }

    /// Adds historical records directly (for offline batch training / tests) and runs an optimization cycle.
    pub fn train_on_records(&self, records: &[FeedbackRecord]) -> Result<u64> {
        for rec in records {
            self.push_history(rec.clone());
        }
        self.run_optimization_cycle()
    }

    pub fn shutdown(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Ok(mut workers) = self.workers.lock() {
            for handle in workers.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

trait SaturatingSubOne {
    fn saturating_sub_one(&self) -> usize;
}

impl SaturatingSubOne for AtomicUsize {
    fn saturating_sub_one(&self) -> usize {
        let mut cur = self.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(1);
            match self.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return next,
                Err(actual) => cur = actual,
            }
        }
    }
}
