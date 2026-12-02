pub mod gguf;
pub mod native_engine;
pub mod onnx;

pub use gguf::inspect_gguf;
pub use native_engine::{
    BackendMode, CalibratedBackend, InferenceBackend, NativeRustBackend, PythonBridgeBackend,
};
pub use onnx::inspect_onnx;

use aero_core::{ModelDescriptor, ModelFormat, Result};
use std::path::Path;

/// Auto-detects model format (`.gguf`, `.onnx`, `ollama:<tag>`, or synthetic spec) and loads its descriptor.
pub fn load_model_descriptor(path_or_spec: &str) -> Result<ModelDescriptor> {
    if let Some(tag) = path_or_spec.strip_prefix("ollama:") {
        if let Some(mut desc) = try_load_ollama_manifest_gguf(tag) {
            desc.metadata
                .insert("ollama.model".to_string(), tag.to_string());
            return Ok(desc);
        }
        let mut desc = ModelDescriptor::synthetic_llm(tag, 1500.0);
        desc.path = format!("ollama:{tag}");
        desc.metadata
            .insert("ollama.model".to_string(), tag.to_string());
        return Ok(desc);
    }
    if let Some(rest) = path_or_spec.strip_prefix("synthetic:") {
        let params_m: f64 = rest.trim().parse().unwrap_or(1500.0);
        return Ok(ModelDescriptor::synthetic_llm(
            format!("synthetic-{params_m:.0}M"),
            params_m,
        ));
    }
    let path = Path::new(path_or_spec);
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "gguf" => inspect_gguf(path),
        "onnx" => inspect_onnx(path),
        "safetensors" => inspect_safetensors(path),
        _ => {
            if path.exists() {
                // Attempt GGUF magic check first (handles Ollama sha256-* blobs without .gguf extension!)
                if let Ok(desc) = inspect_gguf(path) {
                    return Ok(desc);
                }
            }
            Ok(ModelDescriptor::synthetic_llm(path_or_spec, 1500.0))
        }
    }
}

fn inspect_safetensors(path: &Path) -> Result<ModelDescriptor> {
    let meta = std::fs::metadata(path)?;
    let size_mb = (meta.len() as f64) / (1024.0 * 1024.0);
    let mut metadata = std::collections::BTreeMap::new();
    metadata.insert("safetensors.file_bytes".to_string(), meta.len().to_string());
    Ok(ModelDescriptor {
        name: path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("safetensors-model")
            .to_string(),
        path: path.display().to_string(),
        format: ModelFormat::PyTorch,
        architecture: "bert_safetensors".to_string(),
        parameter_count_millions: (meta.len() as f64 / 4.0) / 1e6,
        hidden_dim: 384,
        num_layers: 6,
        num_heads: 12,
        num_kv_heads: 12,
        context_length: 512,
        bytes_per_param: 4.0,
        quantization: "FP32".to_string(),
        weight_size_mb: size_mb,
        metadata,
    })
}

fn try_load_ollama_manifest_gguf(tag: &str) -> Option<ModelDescriptor> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    let (repo, ver) = match tag.split_once(':') {
        Some((r, v)) => (r, v),
        None => (tag, "latest"),
    };
    let manifest_path = Path::new(&home)
        .join(".ollama")
        .join("models")
        .join("manifests")
        .join("registry.ollama.ai")
        .join("library")
        .join(repo)
        .join(ver);
    let raw = std::fs::read_to_string(&manifest_path).ok()?;
    let val: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let layers = val.get("layers")?.as_array()?;
    let model_layer = layers.iter().find(|l| {
        l.get("mediaType").and_then(|m| m.as_str()) == Some("application/vnd.ollama.image.model")
    })?;
    let digest = model_layer.get("digest")?.as_str()?.replace(':', "-");
    let blob_path = Path::new(&home)
        .join(".ollama")
        .join("models")
        .join("blobs")
        .join(digest);
    inspect_gguf(&blob_path).ok()
}
