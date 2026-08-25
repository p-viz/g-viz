//! gviz-viz — visualization core for g-viz.
//!
//! Lifted from t-viz's transport-agnostic layers: audio engine, FFT
//! features, the contract-bound render graph, and built-in visual effects.
//! The terminal transport and controls are replaced by the g-viz shell +
//! ImGui overlay.

pub mod analysis;
pub mod audio;
pub mod fft;
pub mod renderer;
pub mod stage;
pub mod vis;
