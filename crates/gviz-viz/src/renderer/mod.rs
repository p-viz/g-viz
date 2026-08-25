//! GPU rendering layer (lifted from t-viz).
//!
//! The headless/readback pieces (`gpu.rs`, `texture.rs`) are not part of the
//! GUI spike: g-viz renders effects directly against a shell-provided
//! surface view. They rejoin in the audio phase.

pub mod bindings;
pub mod f16;
pub mod pipeline;
pub mod render_graph;
pub mod uniform;

pub use render_graph::{
    CompositeGridDraw, FullscreenQuadDraw, NodeInput, PassLoadOp, RenderGraph, RenderGraphDraw,
    RenderGraphNode,
};
pub use uniform::ShaderUniforms;
pub use uniform::{TransitionUniforms, set_rand_frame_seed};

#[derive(Clone)]
pub struct RenderConfig {
    pub width: u32,
    pub height: u32,
    pub grid_width: u32,
    pub grid_height: u32,
    pub texture_format: wgpu::TextureFormat,
    pub transition_speed: TransitionSpeed,
    pub grid_refresh_rate: u32,
    pub enable_profiling: bool,
}

#[derive(Clone)]
pub enum TransitionSpeed {
    Slow,
    Standard,
    Fast,
    Random,
    Custom(f32),
}

impl TransitionSpeed {
    pub fn transition_duration_ms(&self) -> f32 {
        match self {
            TransitionSpeed::Slow => 1000.0,
            TransitionSpeed::Standard => 500.0,
            TransitionSpeed::Fast => 200.0,
            TransitionSpeed::Random => rand::random::<f32>() * 750.0 + 250.0,
            TransitionSpeed::Custom(ms) => *ms,
        }
    }
}
