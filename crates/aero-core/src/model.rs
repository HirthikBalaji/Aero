use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelFormat {
    Gguf,
    Onnx,
    PyTorch,
    Synthetic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelDescriptor {
    pub name: String,
    pub path: String,
    pub format: ModelFormat,
    pub architecture: String,
    pub parameter_count_millions: f64,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub context_length: usize,
    pub bytes_per_param: f64,
    pub quantization: String,
    pub weight_size_mb: f64,
    pub metadata: BTreeMap<String, String>,
}

impl ModelDescriptor {
    /// Approximate FLOPs required per token in forward pass (2 * N_params).
    pub fn flops_per_token(&self) -> f64 {
        2.0 * self.parameter_count_millions * 1e6
    }

    /// Approximate KV cache size in bytes per token across all layers (K + V in FP16).
    pub fn kv_bytes_per_token(&self) -> f64 {
        let head_dim = (self.hidden_dim / self.num_heads.max(1)).max(1);
        let kv_dim = head_dim * self.num_kv_heads.max(1);
        // 2 tensors (K, V) * num_layers * kv_dim * 2 bytes (fp16)
        2.0 * (self.num_layers.max(1) as f64) * (kv_dim as f64) * 2.0
    }

    /// Estimated weight bytes moved during single decode step.
    pub fn weight_bytes(&self) -> f64 {
        self.weight_size_mb * 1024.0 * 1024.0
    }

    /// Default descriptor for quick benchmarks or when only model size is known.
    pub fn synthetic_llm(name: impl Into<String>, params_m: f64) -> Self {
        let hidden_dim = if params_m < 500.0 {
            1024
        } else if params_m < 3000.0 {
            2048
        } else {
            4096
        };
        let num_layers = if params_m < 500.0 {
            16
        } else if params_m < 3000.0 {
            24
        } else {
            32
        };
        let bytes_per_param = 0.55; // ~Q4_K_M effective bytes/param
        let weight_size_mb = (params_m * 1e6 * bytes_per_param) / (1024.0 * 1024.0);
        Self {
            name: name.into(),
            path: "synthetic://llm".to_string(),
            format: ModelFormat::Synthetic,
            architecture: "llama".to_string(),
            parameter_count_millions: params_m,
            hidden_dim,
            num_layers,
            num_heads: hidden_dim / 128,
            num_kv_heads: (hidden_dim / 128).max(4) / 2,
            context_length: 8192,
            bytes_per_param,
            quantization: "Q4_K_M".to_string(),
            weight_size_mb,
            metadata: BTreeMap::new(),
        }
    }
}
