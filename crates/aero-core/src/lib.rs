pub mod hardware;
pub mod metrics;
pub mod model;
pub mod policy;
pub mod telemetry;
pub mod workload;

pub use hardware::*;
pub use metrics::*;
pub use model::*;
pub use policy::*;
pub use telemetry::*;
pub use workload::*;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AeroError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serialization error: {0}")]
    SerdeJson(#[from] serde_json::Error),

    #[error("Invalid model file ({path}): {reason}")]
    InvalidModel { path: String, reason: String },

    #[error("Invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("Execution backend failed: {0}")]
    BackendFailure(String),
}

pub type Result<T> = std::result::Result<T, AeroError>;
