use aero_core::{AeroError, ModelDescriptor, ModelFormat, Result};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone)]
enum GgufValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl GgufValue {
    fn as_usize(&self) -> Option<usize> {
        match self {
            GgufValue::Uint8(v) => Some(*v as usize),
            GgufValue::Int8(v) if *v >= 0 => Some(*v as usize),
            GgufValue::Uint16(v) => Some(*v as usize),
            GgufValue::Int16(v) if *v >= 0 => Some(*v as usize),
            GgufValue::Uint32(v) => Some(*v as usize),
            GgufValue::Int32(v) if *v >= 0 => Some(*v as usize),
            GgufValue::Uint64(v) => Some(*v as usize),
            GgufValue::Int64(v) if *v >= 0 => Some(*v as usize),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            GgufValue::Float32(v) => Some(*v as f64),
            GgufValue::Float64(v) => Some(*v),
            other => other.as_usize().map(|v| v as f64),
        }
    }

    fn display_short(&self) -> String {
        match self {
            GgufValue::Uint8(v) => v.to_string(),
            GgufValue::Int8(v) => v.to_string(),
            GgufValue::Uint16(v) => v.to_string(),
            GgufValue::Int16(v) => v.to_string(),
            GgufValue::Uint32(v) => v.to_string(),
            GgufValue::Int32(v) => v.to_string(),
            GgufValue::Float32(v) => format!("{v:.4}"),
            GgufValue::Bool(v) => v.to_string(),
            GgufValue::String(s) => s.clone(),
            GgufValue::Array(arr) => format!("[array len={}]", arr.len()),
            GgufValue::Uint64(v) => v.to_string(),
            GgufValue::Int64(v) => v.to_string(),
            GgufValue::Float64(v) => format!("{v:.4}"),
        }
    }
}

fn read_u8(r: &mut impl Read) -> std::io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_u16(r: &mut impl Read) -> std::io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32(r: &mut impl Read) -> std::io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64(r: &mut impl Read) -> std::io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_gguf_string(r: &mut impl Read) -> std::io::Result<String> {
    let len = read_u64(r)? as usize;
    if len > 16 * 1024 * 1024 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GGUF string length exceeds 16MB limit",
        ));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).to_string())
}

fn read_gguf_value(r: &mut impl Read, vtype: u32, depth: usize) -> std::io::Result<GgufValue> {
    if depth > 4 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "GGUF nested array depth exceeded",
        ));
    }
    Ok(match vtype {
        0 => GgufValue::Uint8(read_u8(r)?),
        1 => GgufValue::Int8(read_u8(r)? as i8),
        2 => GgufValue::Uint16(read_u16(r)?),
        3 => GgufValue::Int16(read_u16(r)? as i16),
        4 => GgufValue::Uint32(read_u32(r)?),
        5 => GgufValue::Int32(read_u32(r)? as i32),
        6 => GgufValue::Float32(read_f32(r)?),
        7 => GgufValue::Bool(read_u8(r)? != 0),
        8 => GgufValue::String(read_gguf_string(r)?),
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)? as usize;
            if count > 2_000_000 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "GGUF array too large",
                ));
            }
            let mut items = Vec::with_capacity(count.min(4096));
            for idx in 0..count {
                let val = read_gguf_value(r, elem_type, depth + 1)?;
                // Keep bounded sample for huge vocabulary arrays to avoid memory spikes
                if idx < 64 {
                    items.push(val);
                }
            }
            GgufValue::Array(items)
        }
        10 => GgufValue::Uint64(read_u64(r)?),
        11 => GgufValue::Int64(read_u64(r)? as i64),
        12 => GgufValue::Float64(read_f64(r)?),
        other => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("Unsupported GGUF value type {other}"),
            ))
        }
    })
}

fn map_file_type(ft: usize) -> (&'static str, f64) {
    match ft {
        0 => ("F32", 4.0),
        1 => ("F16", 2.0),
        2 => ("Q4_0", 0.56),
        3 => ("Q4_1", 0.63),
        7 => ("Q8_0", 1.06),
        10 => ("Q2_K", 0.34),
        12 => ("Q3_K_M", 0.44),
        15 => ("Q4_K_M", 0.58),
        17 => ("Q5_K_M", 0.70),
        18 => ("Q6_K", 0.82),
        _ => ("Q4_K_M", 0.58),
    }
}

/// Parses a GGUF v2/v3 file header and metadata into a `ModelDescriptor`.
pub fn inspect_gguf(path: &Path) -> Result<ModelDescriptor> {
    let file_len = std::fs::metadata(path)?.len();
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).map_err(|e| AeroError::InvalidModel {
        path: path.display().to_string(),
        reason: format!("Failed to read GGUF magic: {e}"),
    })?;
    if &magic != GGUF_MAGIC {
        return Err(AeroError::InvalidModel {
            path: path.display().to_string(),
            reason: format!("Invalid GGUF magic bytes: {:?}", magic),
        });
    }

    let version = read_u32(&mut reader)?;
    if !(2..=3).contains(&version) {
        return Err(AeroError::InvalidModel {
            path: path.display().to_string(),
            reason: format!("Unsupported GGUF version {version} (expected 2 or 3)"),
        });
    }

    let tensor_count = read_u64(&mut reader)?;
    let kv_count = read_u64(&mut reader)?;

    let mut raw_kv: BTreeMap<String, GgufValue> = BTreeMap::new();
    let mut metadata: BTreeMap<String, String> = BTreeMap::new();
    metadata.insert("gguf.version".to_string(), version.to_string());
    metadata.insert("gguf.tensor_count".to_string(), tensor_count.to_string());
    metadata.insert("gguf.kv_count".to_string(), kv_count.to_string());

    for _ in 0..kv_count.min(4096) {
        let key = read_gguf_string(&mut reader)?;
        let vtype = read_u32(&mut reader)?;
        let val = read_gguf_value(&mut reader, vtype, 0)?;
        if !key.contains("tokens") && !key.contains("merges") {
            metadata.insert(key.clone(), val.display_short());
        }
        raw_kv.insert(key, val);
    }

    let arch = raw_kv
        .get("general.architecture")
        .map(|v| v.display_short())
        .unwrap_or_else(|| "llama".to_string());
    let name = raw_kv
        .get("general.name")
        .map(|v| v.display_short())
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("gguf-model")
                .to_string()
        });

    let ft = raw_kv
        .get("general.file_type")
        .and_then(|v| v.as_usize())
        .unwrap_or(15);
    let (quant_label, bytes_per_param) = map_file_type(ft);

    let hidden_dim = raw_kv
        .get(&format!("{arch}.embedding_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(2048);
    let num_layers = raw_kv
        .get(&format!("{arch}.block_count"))
        .and_then(|v| v.as_usize())
        .unwrap_or(24);
    let num_heads = raw_kv
        .get(&format!("{arch}.attention.head_count"))
        .and_then(|v| v.as_usize())
        .unwrap_or(16);
    let num_kv_heads = raw_kv
        .get(&format!("{arch}.attention.head_count_kv"))
        .and_then(|v| v.as_usize())
        .unwrap_or((num_heads / 2).max(1));
    let context_length = raw_kv
        .get(&format!("{arch}.context_length"))
        .and_then(|v| v.as_usize())
        .unwrap_or(4096);

    // Prefer explicit parameter hint if present (useful for compact test GGUFs), otherwise infer from file size or arch.
    let explicit_params_m = raw_kv
        .get("aero.parameter_count_millions")
        .and_then(|v| v.as_f64());
    let file_size_mb = (file_len as f64) / (1024.0 * 1024.0);

    let parameter_count_millions = if let Some(p) = explicit_params_m {
        p
    } else if file_len > 10_000_000 {
        (file_len as f64 / bytes_per_param) / 1e6
    } else {
        // Estimate from transformer shape: ~12 * L * d_model^2
        (12.0 * (num_layers as f64) * (hidden_dim as f64).powi(2)) / 1e6
    };

    let weight_size_mb = if file_len > 10_000_000 {
        file_size_mb
    } else {
        (parameter_count_millions * 1e6 * bytes_per_param) / (1024.0 * 1024.0)
    };

    Ok(ModelDescriptor {
        name,
        path: path.display().to_string(),
        format: ModelFormat::Gguf,
        architecture: arch,
        parameter_count_millions,
        hidden_dim,
        num_layers,
        num_heads,
        num_kv_heads,
        context_length,
        bytes_per_param,
        quantization: quant_label.to_string(),
        weight_size_mb,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn test_parse_minimal_gguf_v3() {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&12u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&4u64.to_le_bytes()); // kv_count

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        // 1: general.architecture = "llama"
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "llama");

        // 2: llama.embedding_length = 2048
        write_str(&mut buf, "llama.embedding_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2048u32.to_le_bytes());

        // 3: llama.block_count = 22
        write_str(&mut buf, "llama.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&22u32.to_le_bytes());

        // 4: general.file_type = 15 (Q4_K_M)
        write_str(&mut buf, "general.file_type");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&15u32.to_le_bytes());

        let tmp = std::env::temp_dir().join("aero_test_model.gguf");
        let mut f = File::create(&tmp).unwrap();
        f.write_all(&buf).unwrap();

        let desc = inspect_gguf(&tmp).unwrap();
        std::fs::remove_file(&tmp).ok();

        assert_eq!(desc.format, ModelFormat::Gguf);
        assert_eq!(desc.architecture, "llama");
        assert_eq!(desc.hidden_dim, 2048);
        assert_eq!(desc.num_layers, 22);
        assert_eq!(desc.quantization, "Q4_K_M");
    }
}
