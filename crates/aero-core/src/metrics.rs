use crate::policy::ExecutionPolicy;
use crate::telemetry::{BottleneckDiagnosis, SchedulerDecisionEvent, StageSharesPct};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencyDistribution {
    pub mean_ms: f64,
    pub std_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMetrics {
    pub throughput_tokens_per_sec: f64,
    pub requests_per_sec: f64,
    pub ttft: LatencyDistribution,
    pub inter_token_latency: LatencyDistribution,
    pub e2e_latency: LatencyDistribution,
    pub peak_ram_mb: f64,
    pub peak_vram_mb: f64,
    pub mean_cpu_utilization_pct: f64,
    pub mean_gpu_utilization_pct: f64,
    pub kv_cache_hit_rate_pct: f64,
    pub total_energy_joules: f64,
    pub tokens_per_joule: f64,
    pub stage_shares_pct: StageSharesPct,
    pub sla_p95_compliant: bool,
    pub sla_p99_compliant: bool,
    pub sla_ttft_compliant: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfidenceInterval {
    pub mean: f64,
    pub std_dev: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub trials: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyTrialAggregate {
    pub policy: ExecutionPolicy,
    pub backend_mode: String,
    pub throughput_tps: ConfidenceInterval,
    pub e2e_p50_ms: ConfidenceInterval,
    pub e2e_p95_ms: ConfidenceInterval,
    pub e2e_p99_ms: ConfidenceInterval,
    pub ttft_p95_ms: ConfidenceInterval,
    pub itl_mean_ms: ConfidenceInterval,
    pub peak_ram_mb: f64,
    pub peak_vram_mb: f64,
    pub mean_gpu_util_pct: f64,
    pub mean_cpu_util_pct: f64,
    pub kv_cache_hit_rate_pct: f64,
    pub energy_joules: f64,
    pub sla_compliant: bool,
    pub diagnosis: BottleneckDiagnosis,
    pub decisions: Vec<SchedulerDecisionEvent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProposalStatus {
    PendingReview,
    Accepted,
    Rejected,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptimizationProposal {
    pub id: String,
    pub title: String,
    pub rationale: String,
    pub baseline_policy: String,
    pub recommended_policy: ExecutionPolicy,
    pub throughput_delta_pct: f64,
    pub p95_latency_delta_pct: f64,
    pub p99_latency_delta_pct: f64,
    pub ttft_delta_pct: f64,
    pub vram_delta_pct: f64,
    pub sla_compliant: bool,
    pub status: ProposalStatus,
}

pub fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let rank = (p / 100.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

pub fn compute_distribution(values: &[f64]) -> LatencyDistribution {
    if values.is_empty() {
        return LatencyDistribution {
            mean_ms: 0.0,
            std_ms: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            min_ms: 0.0,
            max_ms: 0.0,
        };
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len() as f64;
    let mean = sorted.iter().sum::<f64>() / n;
    let var = if sorted.len() > 1 {
        sorted.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    LatencyDistribution {
        mean_ms: mean,
        std_ms: var.sqrt(),
        p50_ms: percentile(&sorted, 50.0),
        p95_ms: percentile(&sorted, 95.0),
        p99_ms: percentile(&sorted, 99.0),
        min_ms: sorted[0],
        max_ms: sorted[sorted.len() - 1],
    }
}

pub fn compute_ci95(values: &[f64]) -> ConfidenceInterval {
    let trials = values.len();
    if trials == 0 {
        return ConfidenceInterval {
            mean: 0.0,
            std_dev: 0.0,
            ci95_low: 0.0,
            ci95_high: 0.0,
            trials: 0,
        };
    }
    let mean = values.iter().sum::<f64>() / trials as f64;
    if trials == 1 {
        return ConfidenceInterval {
            mean,
            std_dev: 0.0,
            ci95_low: mean,
            ci95_high: mean,
            trials: 1,
        };
    }
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (trials - 1) as f64;
    let std_dev = var.sqrt();
    // Student's t critical value at 95% two-sided for small df, 1.96 for df >= 30.
    let t_crit = match trials - 1 {
        1 => 12.706,
        2 => 4.303,
        3 => 3.182,
        4 => 2.776,
        5 => 2.571,
        6 => 2.447,
        7 => 2.365,
        8 => 2.306,
        9 => 2.262,
        10..=15 => 2.131,
        16..=29 => 2.045,
        _ => 1.960,
    };
    let margin = t_crit * std_dev / (trials as f64).sqrt();
    ConfidenceInterval {
        mean,
        std_dev,
        ci95_low: mean - margin,
        ci95_high: mean + margin,
        trials,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_distribution_percentiles() {
        let vals: Vec<f64> = (1..=100).map(|x| x as f64).collect();
        let dist = compute_distribution(&vals);
        assert!((dist.p50_ms - 50.5).abs() < 1e-6);
        assert!((dist.p95_ms - 95.05).abs() < 1e-6);
        assert!((dist.p99_ms - 99.01).abs() < 1e-6);
    }

    #[test]
    fn test_ci95() {
        let vals = vec![10.0, 12.0, 11.0, 13.0, 9.0];
        let ci = compute_ci95(&vals);
        assert!((ci.mean - 11.0).abs() < 1e-6);
        assert!(ci.ci95_low < ci.mean && ci.ci95_high > ci.mean);
    }
}
