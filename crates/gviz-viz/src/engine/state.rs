//! Engine-state types (extracted from t-viz `engine/state.rs`).
//!
//! g-viz keeps only [`TransientState`] — the piece the lifted shader
//! ecosystem (hot-reload handler + effect registry) shares with the host.
//! The full EngineState machinery is replaced by the shell's Stage seam and
//! the UI's shared links.

/// Transient state shared between threads: hot-reload error display and
/// effect registry dirty flag.
#[derive(Clone, Default)]
pub struct TransientState {
    pub last_hot_reload_error: Option<String>,
    pub hot_reload_error_frames_remaining: u32,
    pub effects_dirty: bool,
}
