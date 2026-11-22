/// GPU bind group binding indices shared across renderer and vis layers.
///
/// These constants must match the WGSL preamble strings in
/// `src/shaders/transpile.rs` (WGSL_ICANAL_PREAMBLE) and
/// `src/shaders/milkdrop.rs` (generate_milkdrop_preamble).
///
/// Uniform buffer (ShaderUniforms / MilkDrop Q uniforms).
pub const BINDING_UNIFORM: u32 = 0;
/// Storage buffer (feedback / read-write data).
pub const BINDING_STORAGE: u32 = 1;
/// ISF uniform buffer (optional, at binding 2).
pub const BINDING_ISF_UNIFORM: u32 = 2;
/// Feedback / intermediate texture view.
pub const BINDING_FEEDBACK: u32 = 3;
/// Global sampler used for all texture reads.
pub const BINDING_SAMPLER: u32 = 24;
/// MilkDrop Q uniforms storage buffer (optional, at binding 25).
pub const BINDING_MILKDROP_Q: u32 = 25;
/// MilkDrop composite hue uniform buffer (optional, at binding 26).
pub const BINDING_HUE: u32 = 26;
/// Per-instance megabuf storage (MilkDrop, binding 27) — shared by the
/// per-frame/geometry compute passes and (read-only) the per-pixel
/// fragment pass.
pub const BINDING_MEGABUF: u32 = 27;
/// Global megabuf storage (MilkDrop, binding 28) — same sharing as 27.
pub const BINDING_GMEGABUF: u32 = 28;
/// Geometry consts storage buffer (MilkDrop, binding 31) — shared
/// tail is the warp displacement field (binding 35 alias at byte 256).
pub const BINDING_GEOM_CONSTS: u32 = 31;
/// Warp displacement field alias (compute stage, binding 35) — same
/// buffer as `BINDING_GEOM_CONSTS` at byte offset 256.
pub const BINDING_WARP_FIELD: u32 = 35;

/// Base binding index for iChannel textures. iChannel `n` texture is at `BINDING_ICHANNEL_BASE + n * 2`.
pub const BINDING_ICHANNEL_BASE: u32 = 4;

/// Texture binding for iChannel `n`.
pub const fn ichannel_texture(n: u32) -> u32 {
    BINDING_ICHANNEL_BASE + n * 2
}

/// Sampler binding for iChannel `n`.
pub const fn ichannel_sampler(n: u32) -> u32 {
    BINDING_ICHANNEL_BASE + n * 2 + 1
}
