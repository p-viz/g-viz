//! GPU rendering layer (lifted from t-viz).
//!
//! g-viz renders effects into an offscreen scene target that is copied to
//! the swapchain (same format, same size — a pure GPU copy), mirroring the
//! t-viz render-target flow minus the readback/terminal tail.

pub mod bindings;
pub mod pipeline;
pub mod render_graph;
pub mod texture;
pub mod uniform;

pub use pipeline::{create_blit_pipeline, create_linear_sampler, create_transition_pipeline};
pub use render_graph::{
    CompositeGridDraw, FullscreenQuadDraw, NodeInput, PassLoadOp, RenderGraph, RenderGraphDraw,
    RenderGraphNode,
};
pub use texture::AudioTexture;
pub use texture::RenderTexture;
pub use texture::{create_audio_texture, create_render_texture};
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

#[derive(Clone, Debug)]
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
