use aero_aco::{
    extract_prompt_features, transition_probabilities, ACOOptimizer, AntGenerator,
    ComplexityBucket, DeterministicRng, FeedbackRecord, FitnessEvaluator, OperationGraph,
    PheromoneManager, PromptCategory, PromptOp, SnapshotStore,
    StrategyEntry, StrategySnapshot,
};
use aero_core::{AcoConfig, AcoExecutionMode, RequestKind};
use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;
use std::thread;

#[test]
fn test_ant_path_generation_and_valid_graph_traversal() {
    let graph = OperationGraph::new();
    let gen = AntGenerator::new(graph.clone());
    let mut rng = DeterministicRng::new(123);

    for &cat in &PromptCategory::ALL {
        for comp in [ComplexityBucket::Low, ComplexityBucket::Medium, ComplexityBucket::High] {
            let ant = gen.generate_ant(cat, comp, 1.0, 2.0, &mut rng, |_, _| 1.0);
            assert!(
                graph.is_valid_path(&ant.operations),
                "Generated invalid path {:?} for {:?}",
                ant.operations,
                cat
            );
            assert_eq!(ant.operations.last(), Some(&PromptOp::PromptValidation));
        }
    }

    // Verify dependency enforcement: QueryDecomposition cannot appear without IntentClassification or AmbiguityDetection
    assert!(!graph.is_valid_path(&[PromptOp::QueryDecomposition, PromptOp::PromptValidation]));
    assert!(graph.is_valid_path(&[
        PromptOp::IntentClassification,
        PromptOp::QueryDecomposition,
        PromptOp::PromptValidation
    ]));
}

#[test]
fn test_transition_probability_calculation() {
    let candidates = vec![
        PromptOp::IntentClassification,
        PromptOp::ContextExtraction,
        PromptOp::PromptValidation,
    ];
    let pheromones = vec![1.0, 2.0, 1.0];
    let heuristics = vec![1.0, 2.0, 1.0];
    let probs = transition_probabilities(&candidates, &pheromones, &heuristics, 1.0, 2.0);
    assert_eq!(probs.len(), 3);
    let sum: f64 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-9);
    // Candidate 1 has tau=2, eta=2 -> weight 2^1 * 2^2 = 8 vs 1 for others -> 8/10 = 0.8
    assert!((probs[1] - 0.8).abs() < 1e-9);
}

#[test]
fn test_pheromone_evaporation_and_reinforcement_bounded() {
    let mut pm = PheromoneManager::new(0.01, 10.0, 0.25);
    let ant = aero_aco::AntPath {
        strategy_id: "test".into(),
        category: PromptCategory::Coding,
        complexity: ComplexityBucket::Medium,
        operations: vec![PromptOp::InstructionRestructuring, PromptOp::PromptValidation],
        estimated_overhead_ms: 0.2,
    };

    let init = pm.get(PromptCategory::Coding, ComplexityBucket::Medium, None, PromptOp::InstructionRestructuring);
    assert!((init - 1.0).abs() < 1e-9);

    pm.reinforce(&ant, 1.0);
    let reinforced = pm.get(PromptCategory::Coding, ComplexityBucket::Medium, None, PromptOp::InstructionRestructuring);
    assert!(reinforced > init && reinforced <= 10.0);

    pm.evaporate(PromptCategory::Coding, ComplexityBucket::Medium);
    let evaporated = pm.get(PromptCategory::Coding, ComplexityBucket::Medium, None, PromptOp::InstructionRestructuring);
    assert!(evaporated < reinforced && evaporated >= 0.01);

    // Repeated evaporation must never drop below pheromone_min
    for _ in 0..100 {
        pm.evaporate(PromptCategory::Coding, ComplexityBucket::Medium);
    }
    let floor = pm.get(PromptCategory::Coding, ComplexityBucket::Medium, None, PromptOp::InstructionRestructuring);
    assert!((floor - 0.01).abs() < 1e-9);
}

#[test]
fn test_fitness_normalization() {
    let eval = FitnessEvaluator::default();
    let ant = aero_aco::AntPath {
        strategy_id: "norm-test".into(),
        category: PromptCategory::LongContext,
        complexity: ComplexityBucket::High,
        operations: vec![
            PromptOp::ContextExtraction,
            PromptOp::ContextCompression,
            PromptOp::PromptValidation,
        ],
        estimated_overhead_ms: 0.53,
    };

    let f_prior = eval.evaluate(&ant, &[]);
    assert!((0.0..=1.0).contains(&f_prior));

    let failed_history = vec![FeedbackRecord {
        strategy_id: "norm-test".into(),
        category: PromptCategory::LongContext,
        complexity: ComplexityBucket::High,
        processing_duration_ms: 10.0,
        input_tokens: 1200,
        output_tokens: 1200,
        benchmark_correctness: Some(0.1),
        quality_score: 0.1,
        failed: true,
        failure_reason: Some("timeout".into()),
        operations: ant.operations.clone(),
    }];
    let f_fail = eval.evaluate(&ant, &failed_history);
    assert!((0.0..=1.0).contains(&f_fail));
    assert!(f_fail < f_prior);
}

#[test]
fn test_snapshot_validation_publication_and_rollback() {
    let graph = OperationGraph::new();
    let store = SnapshotStore::new(graph.clone(), 5.0, true);

    let mut m1 = BTreeMap::new();
    m1.insert(
        (PromptCategory::SimpleFactual, ComplexityBucket::Low),
        StrategyEntry {
            strategy_id: "s1".into(),
            category: PromptCategory::SimpleFactual,
            complexity: ComplexityBucket::Low,
            operations: vec![PromptOp::PromptValidation],
            fitness_score: 0.85,
            expected_overhead_ms: 0.05,
            validated: true,
        },
    );
    let snap1 = StrategySnapshot::build(1, m1);
    assert_eq!(store.publish(snap1).unwrap(), 1);

    // Corrupted checksum must be rejected and retain/rollback to v1
    let mut m2 = BTreeMap::new();
    m2.insert(
        (PromptCategory::SimpleFactual, ComplexityBucket::Low),
        StrategyEntry {
            strategy_id: "s2".into(),
            category: PromptCategory::SimpleFactual,
            complexity: ComplexityBucket::Low,
            operations: vec![PromptOp::PromptValidation],
            fitness_score: 0.90,
            expected_overhead_ms: 0.05,
            validated: true,
        },
    );
    let mut corrupted = StrategySnapshot::build(2, m2);
    corrupted.checksum ^= 0xDEAD_BEEF;
    assert!(store.publish(corrupted).is_err());
    assert_eq!(store.load().unwrap().version, 1);

    // Invalid DAG path must be rejected
    let mut m3 = BTreeMap::new();
    m3.insert(
        (PromptCategory::Coding, ComplexityBucket::Medium),
        StrategyEntry {
            strategy_id: "bad-dag".into(),
            category: PromptCategory::Coding,
            complexity: ComplexityBucket::Medium,
            operations: vec![PromptOp::QueryDecomposition, PromptOp::PromptValidation],
            fitness_score: 0.7,
            expected_overhead_ms: 0.3,
            validated: true,
        },
    );
    let bad_snap = StrategySnapshot::build(3, m3);
    assert!(store.publish(bad_snap).is_err());
    assert_eq!(store.load().unwrap().version, 1);

    // Valid v2 then explicit rollback to v1
    let mut m_v2 = BTreeMap::new();
    m_v2.insert(
        (PromptCategory::SimpleFactual, ComplexityBucket::Low),
        StrategyEntry {
            strategy_id: "s2-valid".into(),
            category: PromptCategory::SimpleFactual,
            complexity: ComplexityBucket::Low,
            operations: vec![PromptOp::PromptValidation],
            fitness_score: 0.92,
            expected_overhead_ms: 0.05,
            validated: true,
        },
    );
    let snap2 = StrategySnapshot::build(2, m_v2);
    assert_eq!(store.publish(snap2).unwrap(), 2);
    assert_eq!(store.load().unwrap().version, 2);
    assert_eq!(store.rollback(), Some(1));
    assert_eq!(store.load().unwrap().version, 1);
}

#[test]
fn test_configuration_validation() {
    let valid = AcoConfig::default();
    assert!(valid.validate().is_ok());

    let mut bad_evap = AcoConfig::default();
    bad_evap.evaporation_rate = 1.5;
    assert!(bad_evap.validate().is_err());

    let mut bad_pher = AcoConfig::default();
    bad_pher.pheromone_min = 5.0;
    bad_pher.pheromone_max = 2.0;
    assert!(bad_pher.validate().is_err());

    let mut bad_ants = AcoConfig::default();
    bad_ants.ants_per_iteration = 0;
    assert!(bad_ants.validate().is_err());
}

#[test]
fn test_integration_enabled_disabled_missing_corrupted_and_fallback() {
    // 1. ACO enabled
    let opt_on = ACOOptimizer::initialize(AcoConfig::default()).unwrap();
    let res_on = opt_on.process_prompt(
        Some("Extract JSON schema fields {id, name} from this log."),
        180,
        0,
        RequestKind::Completion,
    );
    assert!(!res_on.used_fallback);
    assert_eq!(res_on.features.category, PromptCategory::StructuredExtraction);
    opt_on.shutdown();

    // 2. ACO disabled -> immediate default passthrough fallback
    let mut cfg_off = AcoConfig::default();
    cfg_off.enabled = false;
    let opt_off = ACOOptimizer::initialize(cfg_off).unwrap();
    let res_off = opt_off.process_prompt(Some("hello world"), 10, 0, RequestKind::Chat);
    assert!(res_off.used_fallback);
    assert_eq!(res_off.strategy_id, "default_passthrough");
    opt_off.shutdown();

    // 3. Missing snapshot (Disabled execution_mode prevents seeding) -> default_fallback
    let mut cfg_missing = AcoConfig::default();
    cfg_missing.execution_mode = AcoExecutionMode::Disabled;
    let opt_missing = ACOOptimizer::initialize(cfg_missing).unwrap();
    let res_missing = opt_missing.process_prompt(Some("hello"), 10, 0, RequestKind::Chat);
    assert!(res_missing.used_fallback);
    assert_eq!(res_missing.strategy_id, "default_fallback");
    opt_missing.shutdown();

    // 4. Corrupted persisted snapshot file -> ignored safely, falls back cleanly
    let tmp_path = std::env::temp_dir().join("aero_corrupted_aco_snap.json");
    std::fs::write(&tmp_path, "{corrupted json").unwrap();
    let mut cfg_corrupt = AcoConfig::default();
    cfg_corrupt.snapshot_path = Some(tmp_path.display().to_string());
    let opt_corrupt = ACOOptimizer::initialize(cfg_corrupt).unwrap();
    let res_corrupt = opt_corrupt.process_prompt(Some("What is 2+2?"), 12, 0, RequestKind::Chat);
    assert!(!res_corrupt.strategy_id.is_empty());
    opt_corrupt.shutdown();
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_integration_background_queue_overload_and_concurrency() {
    let mut cfg = AcoConfig::default();
    cfg.feedback_queue_size = 8;
    let opt = Arc::new(ACOOptimizer::initialize(cfg).unwrap());

    // Flood feedback queue far beyond capacity=8; must never block or panic
    for i in 0..200 {
        opt.submit_feedback(FeedbackRecord {
            strategy_id: format!("s-{i}"),
            category: PromptCategory::Coding,
            complexity: ComplexityBucket::Medium,
            processing_duration_ms: 0.25,
            input_tokens: 200,
            output_tokens: 50,
            benchmark_correctness: Some(0.9),
            quality_score: 0.9,
            failed: false,
            failure_reason: None,
            operations: vec![PromptOp::PromptValidation],
        });
    }

    // Concurrent online lookups + concurrent offline snapshot updates
    let mut readers = Vec::new();
    for _ in 0..4 {
        let o = Arc::clone(&opt);
        readers.push(thread::spawn(move || {
            for _ in 0..50 {
                let r = o.process_prompt(Some("fn main() {}"), 64, 0, RequestKind::Completion);
                assert!(!r.strategy_id.is_empty());
                assert!(r.overhead_ms < 50.0);
            }
        }));
    }

    let writer_opt = Arc::clone(&opt);
    let writer = thread::spawn(move || {
        for _ in 0..3 {
            let _ = writer_opt.run_offline_optimization_now(&[]);
        }
    });

    for r in readers {
        r.join().unwrap();
    }
    writer.join().unwrap();

    let metrics = opt.get_metrics();
    assert_eq!(metrics.aco_strategy_selected_total, 200);
    assert!(metrics.aco_snapshot_version >= 1);
    opt.shutdown();
}

#[test]
fn test_lightweight_prompt_category_classification() {
    let cases = [
        ("What is the boiling point of water?", 16, RequestKind::Chat, PromptCategory::SimpleFactual),
        ("Solve the integral of x^2 dx.", 40, RequestKind::Chat, PromptCategory::MathematicalReasoning),
        ("```rust\nfn add(a: i32, b: i32) -> i32 { a + b }\n```", 80, RequestKind::Completion, PromptCategory::Coding),
        ("Summarize the key points of this article.", 120, RequestKind::BatchSummarization, PromptCategory::Summarization),
        ("Long document context", 1500, RequestKind::RagQuery, PromptCategory::LongContext),
        ("Analyze and design a step-by-step migration plan.", 220, RequestKind::Chat, PromptCategory::ComplexMultiStep),
        ("Extract JSON schema fields from this payload.", 100, RequestKind::Completion, PromptCategory::StructuredExtraction),
        ("Write a creative poem about stars.", 60, RequestKind::Chat, PromptCategory::CreativeGeneration),
    ];

    let mut seen = HashSet::new();
    for (text, tok, kind, expected) in cases {
        let feat = extract_prompt_features(Some(text), tok, 0, kind, None);
        assert_eq!(feat.category, expected, "Failed for prompt: {text}");
        seen.insert(feat.category);
    }
    assert_eq!(seen.len(), 8);
}
