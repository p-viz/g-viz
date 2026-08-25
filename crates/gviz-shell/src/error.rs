//! Shared subsystem error types.

use std::io;

/// Errors produced while loading/saving [`crate::config::Config`].
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    /// The file existed but could not be read or written.
    #[error("config io error: {0}")]
    Io(#[from] io::Error),
    /// The file content was not valid JSON.
    #[error("config is not valid JSON: {0}")]
    Parse(#[from] serde_json::Error),
}
