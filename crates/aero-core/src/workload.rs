use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestKind {
    Chat,
    Completion,
    Embedding,
    RagQuery,
    BatchSummarization,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InferenceRequest {
    pub id: String,
    #[serde(default = "default_arrival_ms")]
    pub arrival_time_ms: f64,
    #[serde(default)]
    pub prompt: Option<String>,
    pub prompt_tokens: usize,
    pub max_new_tokens: usize,
    #[serde(default)]
    pub prefix_key: Option<String>,
    #[serde(default)]
    pub shared_prefix_tokens: usize,
    #[serde(default = "default_kind")]
    pub kind: RequestKind,
    #[serde(default)]
    pub sla_deadline_ms: Option<f64>,
    #[serde(default)]
    pub payload_transfer_bytes: Option<usize>,
}

fn default_arrival_ms() -> f64 {
    0.0
}

fn default_kind() -> RequestKind {
    RequestKind::Chat
}

impl InferenceRequest {
    pub fn total_tokens(&self) -> usize {
        self.prompt_tokens + self.max_new_tokens
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkloadTrace {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub requests: Vec<InferenceRequest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkloadSummary {
    pub total_requests: usize,
    pub total_prompt_tokens: usize,
    pub total_output_tokens: usize,
    pub min_prompt_tokens: usize,
    pub max_prompt_tokens: usize,
    pub mean_prompt_tokens: f64,
    pub mean_output_tokens: f64,
    pub prefix_reuse_ratio: f64,
    pub arrival_rate_rps: f64,
}

impl WorkloadTrace {
    pub fn summarize(&self) -> WorkloadSummary {
        let n = self.requests.len();
        if n == 0 {
            return WorkloadSummary {
                total_requests: 0,
                total_prompt_tokens: 0,
                total_output_tokens: 0,
                min_prompt_tokens: 0,
                max_prompt_tokens: 0,
                mean_prompt_tokens: 0.0,
                mean_output_tokens: 0.0,
                prefix_reuse_ratio: 0.0,
                arrival_rate_rps: 0.0,
            };
        }

        let mut total_prompt = 0usize;
        let mut total_output = 0usize;
        let mut total_shared = 0usize;
        let mut min_prompt = usize::MAX;
        let mut max_prompt = 0usize;
        let mut min_arr = f64::INFINITY;
        let mut max_arr = f64::NEG_INFINITY;

        for req in &self.requests {
            total_prompt += req.prompt_tokens;
            total_output += req.max_new_tokens;
            total_shared += req.shared_prefix_tokens.min(req.prompt_tokens);
            min_prompt = min_prompt.min(req.prompt_tokens);
            max_prompt = max_prompt.max(req.prompt_tokens);
            min_arr = min_arr.min(req.arrival_time_ms);
            max_arr = max_arr.max(req.arrival_time_ms);
        }

        let span_s = ((max_arr - min_arr) / 1000.0).max(0.001);
        WorkloadSummary {
            total_requests: n,
            total_prompt_tokens: total_prompt,
            total_output_tokens: total_output,
            min_prompt_tokens: min_prompt,
            max_prompt_tokens: max_prompt,
            mean_prompt_tokens: total_prompt as f64 / n as f64,
            mean_output_tokens: total_output as f64 / n as f64,
            prefix_reuse_ratio: if total_prompt > 0 {
                total_shared as f64 / total_prompt as f64
            } else {
                0.0
            },
            arrival_rate_rps: n as f64 / span_s,
        }
    }
}
