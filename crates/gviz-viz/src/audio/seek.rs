use std::time::Duration;

/// Error types for seek operations.
#[derive(Debug)]
pub enum SeekError {
    /// Target position is beyond the total duration.
    InvalidPosition,
    /// Decoder/format error during seek.
    DecodeError(String),
    /// Format does not support seeking.
    UnsupportedSeek,
}

impl std::fmt::Display for SeekError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SeekError::InvalidPosition => write!(f, "seek position beyond total duration"),
            SeekError::DecodeError(msg) => write!(f, "decode error during seek: {}", msg),
            SeekError::UnsupportedSeek => write!(f, "format does not support seeking"),
        }
    }
}

impl std::error::Error for SeekError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

/// Target position for audio seeking.
pub struct SeekTarget {
    pub position: Duration,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn test_seek_target_construction() {
        // Test basic, zero, large, and sub-second duration construction
        let cases = [
            Duration::from_secs(30),
            Duration::ZERO,
            Duration::from_secs(999_999),
            Duration::from_millis(1500),
        ];

        for &pos in &cases {
            let target = SeekTarget { position: pos };
            assert_eq!(target.position, pos);
        }
    }
}
