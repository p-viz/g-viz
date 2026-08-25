//! gviz-viz — visualization core for g-viz.
//!
//! Lifted from t-viz's transport-agnostic layers: audio engine, FFT
//! features, the contract-bound render graph, the full shader ecosystem
//! (WGSL/GLSL/ShaderToy/ISF/MilkDrop via l-viz) and built-in visual
//! effects. The terminal transport and controls are replaced by the g-viz
//! shell + ImGui overlay.

pub mod analysis;
pub mod audio;
pub mod config;
pub mod engine;
pub mod fft;
pub mod renderer;
pub mod shaders;
pub mod stage;
pub mod vis;
