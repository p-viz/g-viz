pub mod error_log;
pub mod hot_reload;
pub mod isf;
pub mod loader;
pub mod milkdrop;
pub mod shadertoy;
pub mod transpile;
pub mod zip_loader;

use crate::fft::features::AudioFeatures;
pub use isf::{IsfField, IsfMetadata, IsfParam, transpile_isf};

pub use l_viz::milkdrop_engine::{
    DynamicDrawCall, EngineAudio, GeomDrawSource, GeometryVertex, MathEngine, VertexContext,
    WarpVertex,
};

/// Convert the app's FFT feature snapshot into the host-agnostic audio DTO
/// the migrated [`MathEngine`](l_viz::milkdrop_engine::MathEngine) consumes.
impl From<&AudioFeatures> for EngineAudio {
    fn from(f: &AudioFeatures) -> Self {
        Self {
            bass: f.bass,
            mid: f.mid,
            treble: f.treble,
            bass_rel: f.bass_rel,
            mid_rel: f.mid_rel,
            treble_rel: f.treble_rel,
            bass_att: f.bass_att,
            mid_att: f.mid_att,
            treble_att: f.treble_att,
            milkdrop_bins_l: f.milkdrop_bins_l,
            milkdrop_bins_r: f.milkdrop_bins_r,
            waveform: f.waveform,
            waveform_l: f.waveform_l,
            waveform_r: f.waveform_r,
        }
    }
}

use std::path::PathBuf;

pub use error_log::{
    ShaderErrorContext, ShaderStage, clear_error_log, extract_naga_span, log_shader_error,
    log_shader_error_with, write_error_entry,
};
pub use hot_reload::{HotReloadHandler, watch_shader_directory};
pub use loader::{load_shader_as_effect, prepare_shader_source, read_shader_source};
pub use milkdrop::{
    MilkDropPreset, TEXPACK_NAMES, detect_texpack_texture, detect_texpack_texture_in_sources,
    is_milk_content, parse_milk_file,
};
pub use shadertoy::{
    ShaderToyInput, ShaderToyMetadata, ShaderToyPass, inject_shadertoy_preamble, transpile_preset,
};
pub use transpile::{
    Diagnostic, check_compatibility, detect_ichannel_references, glsl_to_wgsl, normalize_version,
};

#[derive(Debug, Clone, PartialEq)]
pub enum ShaderFormat {
    Wgsl,
    GlslShaderToy,
    GlslGeneric,
    MilkDrop,
    Unknown,
    Incompatible,
}

#[derive(Debug, Clone)]
pub struct ShaderSource {
    pub path: PathBuf,
    pub name: String,
    pub source: String,
    pub format: ShaderFormat,
    pub isf_metadata: Option<IsfMetadata>,
    pub shadertoy_metadata: Option<ShaderToyMetadata>,
    pub hash: u64,
    pub cached_wgsl: Option<String>,
    pub cached_warp_wgsl: Option<String>,
    pub cached_comp_wgsl: Option<String>,
    pub cached_per_pixel_wgsl: Option<String>,
    /// P1 per-frame compute module (flag-gated; see RENDER-CONTRACT 2.1).
    pub cached_per_frame_wgsl: Option<String>,
    /// Initial contents of the module's persistent user-state buffer
    /// (binding 34, baked default/preset values). Empty when the preset
    /// keeps no cross-frame user variables.
    pub cached_per_frame_state: Vec<f32>,
    /// P3 geometry compute module + required state slots (shape region
    /// followed by wave region when waves are emitted). `structure_static`
    /// is false when any program assigns a structure-bearing parameter,
    /// forcing CPU geometry evaluation even under the GPU flag.
    pub cached_geometry_wgsl: Option<String>,
    pub cached_geometry_state_slots: u32,
    /// Initial contents of the geometry state buffer (binding 32) in buffer
    /// order: engine `*_init` snapshots per the module's state layout, with
    /// main-context-then-zero fallback. Empty when the module keeps no
    /// persistent geometry state.
    pub cached_geometry_state_init: Vec<f32>,
    pub cached_geometry_structure_static: bool,
    /// False when an enabled custom slot lacks a GPU program (CPU must draw it).
    pub cached_geometry_custom_covered: bool,
}
