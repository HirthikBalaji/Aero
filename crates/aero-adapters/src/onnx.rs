use aero_core::{AeroError, ModelDescriptor, ModelFormat, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// Inspects an ONNX file's size and optional metadata into a `ModelDescriptor`.
pub fn inspect_onnx(path: &Path) -> Result<ModelDescriptor> {
    let meta = std::fs::metadata(path).map_err(|e| AeroError::InvalidModel {
        path: path.display().to_string(),
        reason: format!("Unable to read ONNX file: {e}"),
    })?;
    let size_bytes = meta.len();
    if size_bytes < 16 {
        return Err(AeroError::InvalidModel {
            path: path.display().to_string(),
            reason: "File too small to be a valid ONNX protobuf".to_string(),
        });
    }

    let size_mb = (size_bytes as f64) / (1024.0 * 1024.0);
    let params_m = (size_bytes as f64 / 4.0) / 1e6; // assume FP32 weights if unquantized
    let mut metadata = BTreeMap::new();
    metadata.insert("onnx.file_bytes".to_string(), size_bytes.to_string());

    Ok(ModelDescriptor {
        name: path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("onnx-model")
            .to_string(),
        path: path.display().to_string(),
        format: ModelFormat::Onnx,
        architecture: "onnx_graph".to_string(),
        parameter_count_millions: params_m.max(10.0),
        hidden_dim: 1024,
        num_layers: 12,
        num_heads: 16,
        num_kv_heads: 8,
        context_length: 2048,
        bytes_per_param: 4.0,
        quantization: "FP32".to_string(),
        weight_size_mb: size_mb.max(40.0),
        metadata,
    })
}
