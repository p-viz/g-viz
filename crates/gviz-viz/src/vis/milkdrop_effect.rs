use super::VisualEffect;
use crate::fft::features::AudioFeatures;
use crate::renderer::pipeline;
use crate::renderer::{
    CompositeGridDraw, NodeInput, PassLoadOp, RenderConfig, RenderGraph, RenderGraphNode,
    ShaderUniforms,
};
use crate::shaders::{
    DynamicDrawCall, EngineAudio, GeomDrawSource, GeometryVertex, MathEngine, WarpVertex,
};
use crate::vis::dynamic_effect::{
    MilkDropBorderDraw, MilkDropDecayDraw, MilkDropGeometryDraw, MilkDropVideoEchoDraw,
    MilkDropWarpDraw, NoiseTextures,
};
use crate::vis::{GeometryPipelines, MilkDropPipelines, bind_group};
use bytemuck::Zeroable;
use bytemuck::cast_slice;
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

/// Maximum number of u32 words in the geometry draw-plan storage buffer (binding 30).
/// Sized to 65536 u32s (256 KB) to accommodate presets with large draw plans
/// (e.g. shapes with up to 1024 instances, waves, motion vectors).
const MAX_GEOM_PLAN_U32S: usize = 65536;
/// Max vertices per frame in the shared geometry vertex buffer. Sized to
/// 131,072 (4 MB) so high-instance MilkDrop presets (e.g. 1024×20×3 shapes)
/// fit without truncation.
const MAX_GEOM_VERTICES: usize = 131_072;

/// GPU-side buffers for the P3 geometry compute pass.
struct GeometryComputeBuffers {
    plan: wgpu::Buffer,
    consts: wgpu::Buffer,
    /// Host-uploaded audio ([bins_l][bins_r][wave_l][wave_r], binding 33).
    wave_data: wgpu::Buffer,
}

/// Baked custom-shape draw structure (flip mode): everything needed to
/// synthesize draw calls + plan entries without running equations. Valid
/// only while the module's `structure_static` holds.
#[derive(Clone, Copy)]
struct BakedShapeDraw {
    slot: u32,
    additive: bool,
    textured: bool,
    num_inst: u32,
    sides: u32,
    border: bool,
    thick: bool,
}

type SharedNoiseCache = (wgpu::Device, NoiseTextures, bool);
type SharedRandCache = (wgpu::Device, Vec<(wgpu::Texture, wgpu::TextureView)>, bool);

static SHARED_NOISE_TEXTURES: Mutex<Option<SharedNoiseCache>> = Mutex::new(None);
static SHARED_RAND_TEXTURES: Mutex<Option<SharedRandCache>> = Mutex::new(None);

/// Clear all process-global MilkDrop GPU resource caches (layouts, static
/// pipelines, geometry pipelines, noise & random textures).
pub fn clear_all_static_caches() {
    crate::vis::milkdrop_pipelines::MilkDropPipelines::clear_static_caches();
    crate::vis::geom_pipelines::GeometryPipelines::clear_static_cache();
    *SHARED_NOISE_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
    *SHARED_RAND_TEXTURES
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = None;
    crate::vis::texture_registry::TextureRegistry::clear_static_cache();
}

/// Baked custom-wave draw structure (flip mode).
#[derive(Clone, Copy)]
struct BakedWaveDraw {
    slot: u32,
    dots: bool,
    additive: bool,
    thick: bool,
    samples: u32,
}

impl BakedWaveDraw {
    /// Vertices the geometry kernel emits for this wave: dots draw the raw
    /// points; line waves are Catmull-Rom tessellated to 2n−1 (and nothing
    /// when a line wave has fewer than 2 samples — CPU parity). Must match
    /// `wave_exec_N` in the generated WGSL exactly.
    fn vertex_count(&self) -> u32 {
        if self.dots {
            self.samples
        } else if self.samples >= 2 {
            2 * self.samples - 1
        } else {
            0
        }
    }
}

pub struct MilkDropEffect {
    name: String,
    bind_group_layout: Option<wgpu::BindGroupLayout>,
    uniform_buffer: Option<wgpu::Buffer>,
    storage_buffer: Option<wgpu::Buffer>,
    uniforms: ShaderUniforms,
    dummy_texture: Option<wgpu::Texture>,
    sampler: Option<wgpu::Sampler>,
    repeat_sampler: Option<wgpu::Sampler>,
    math_engine: MathEngine,
    milkdrop_uniform_buffer: Option<wgpu::Buffer>,
    vertex_buffer: Option<Arc<wgpu::Buffer>>,
    mesh_vertex_count: u32,
    geom_vertex_buffer: Option<Arc<wgpu::Buffer>>,
    geom_draw_calls: Vec<DynamicDrawCall>,
    /// Generator attribution aligned with `geom_draw_calls` (which custom
    /// wave/shape/builtin produced each draw) — drives the GPU draw plan.
    geom_draw_sources: Vec<GeomDrawSource>,
    /// Feedback texture+sampler bind group for the geometry pipelines
    /// (textured shape fills sample it); refreshed on every rebind.
    geom_tex_bind_group: Arc<Mutex<Option<wgpu::BindGroup>>>,
    geom_tex_bgl: Option<wgpu::BindGroupLayout>,
    geom_pipelines: Option<Arc<GeometryPipelines>>,
    decay_factor: f32,
    border_vertex_buffer: Option<Arc<wgpu::Buffer>>,
    border_active: bool,
    milkdrop_pipelines: Option<MilkDropPipelines>,
    warp_bind_group: Option<wgpu::BindGroup>,
    composite_bind_group: Option<wgpu::BindGroup>,
    warp_wgsl_source: Option<String>,
    composite_wgsl_source: Option<String>,
    milkdrop_decay_factor: Arc<std::sync::atomic::AtomicU32>,
    milkdrop_geom_draw_calls: Arc<Mutex<Vec<DynamicDrawCall>>>,
    milkdrop_warp_vertex_count: Arc<std::sync::atomic::AtomicU32>,
    noise_textures: Option<NoiseTextures>,
    noise_initialized: bool,
    noise_update_counter: u32,
    composite_vertex_buffer: Option<Arc<wgpu::Buffer>>,
    composite_index_buffer: Option<Arc<wgpu::Buffer>>,
    composite_index_count: u32,
    hue_buffer: Option<wgpu::Buffer>,
    blur_textures: Vec<Option<(wgpu::Texture, wgpu::TextureView)>>,
    blur_pipeline: Option<wgpu::RenderPipeline>,

    rand_textures: Vec<Option<(wgpu::Texture, wgpu::TextureView)>>,
    composite_vertices: Vec<[f32; 6]>,
    has_custom_warp: bool,
    render_graph: RenderGraph,
    bind_groups_dirty: bool,
    /// Dual-phase bind group cache (see
    /// `dynamic_effect::NodeBgVariantCache`). Populated on a
    /// `bind_groups_dirty` epoch; per-frame `bind_textures` rebinds then only
    /// select the variant matching the current feedback phase (Arc clone —
    /// no ~28-entry bind group rebuilds and descriptor churn every frame).
    node_bg_cache: Vec<crate::vis::dynamic_effect::NodeBgVariantCache>,
    /// Blur1 bind groups indexed by the feedback swap state (its source
    /// ping-pongs between the graph's feedback textures).
    blur_bg_variants: [Option<wgpu::BindGroup>; 2],
    /// Geometry textured-shape bind groups indexed by the feedback swap state
    /// (samples MilkDrop's previous-frame internal feedback texture, never the
    /// host stage's stale single-pass feedback target).
    geom_tex_bg_variants: [Option<wgpu::BindGroup>; 2],
    /// Blur2/blur3 bind groups — their sources (blur1/blur2 textures) are
    /// phase-independent, so a single build serves every frame.
    blur_fixed_bgs: [Option<wgpu::BindGroup>; 2],
    /// Monotonic count of dual-phase cache rebuilds (observability/tests).
    bg_cache_rebuilds: u64,
    /// Geometry consts buffer (binding 31, 1600 floats) — shared with
    /// compute passes at offset 256 for the warp field. Also bound to
    /// fragment warp for D-02(A) mesh-equivalent sampling.
    geom_consts_buffer: Option<wgpu::Buffer>,
    /// Name of the texture-pack texture this preset references (e.g. "lichen",
    /// "cells"). Detected from the preset's warp/comp source at init time.
    /// `None` means the preset doesn't reference any texpack texture.
    texpack_texture_name: Option<String>,
    /// GPU texture view for the texpack texture, loaded lazily from
    /// `TextureRegistry::ensure_loaded` on the first `update()` call. Bound at
    /// `BINDING_TEXPACK_TEXTURE` in every milkdrop bind group so the layout
    /// validates for presets that don't reference any texpack texture (the
    /// dummy view is bound in that case).
    texpack_texture_view: Option<wgpu::TextureView>,
    /// Directory containing the `.milk` preset file, used to resolve external
    /// MilkDrop textures (next to the preset or in `../textures`) when a
    /// referenced texture isn't in the built-in pack.
    texpack_preset_dir: Option<std::path::PathBuf>,
    /// Cache key in the shared `TextureRegistry` for deferred pixel upload.
    texpack_cache_key: Option<String>,
    /// P1 per-frame compute module (RENDER-CONTRACT 2.1). `Some` when the
    /// preset has per-frame equations and codegen succeeded. Dispatch is
    /// the default path (post 2026-08-27); the CPU engine is retained only
    /// as a fallback for structure-mutating presets and as a parity
    /// reference in tests.
    per_frame_compute_wgsl: Option<String>,
    per_frame_compute_pipeline: Option<wgpu::ComputePipeline>,
    per_frame_bind_group: Option<wgpu::BindGroup>,
    /// Initial contents of the module's persistent user-state buffer
    /// (binding 34). Empty when the preset keeps no cross-frame user vars.
    per_frame_state_init: Vec<f32>,
    /// True when the composed per-frame module fills the warp displacement
    /// field (binding 35 alias) — i.e. the preset has a per_vertex program.
    per_frame_writes_warp_field: bool,
    /// P3 geometry compute module + required state slots (shape region
    /// followed by wave region when waves are emitted).
    geometry_compute_wgsl: Option<(String, u32)>,
    /// Initial contents of the geometry state buffer (binding 32) in buffer
    /// order: engine `*_init` snapshots per the module's state layout.
    /// Empty when the module keeps no persistent geometry state.
    geometry_state_init: Vec<f32>,
    /// Shared megabuf buffers (bindings 27/28) for the per-frame/geometry
    /// compute passes — also bound (read-only) to the per-pixel fragment
    /// pass so per-pixel megabuf reads observe post-per-frame values.
    megabuf_buffers: Option<(wgpu::Buffer, wgpu::Buffer)>,
    /// True unless a program assigns a structure-bearing parameter
    /// (shape `sides`/`border_a`/`thickoutline`, wave `samples`).
    geometry_structure_static: bool,
    /// True when every ENABLED custom shape/wave slot has a composed GPU
    /// program (program-less enabled slots can only be drawn by the CPU).
    geometry_custom_covered: bool,
    /// Baked draw structure for flip-mode synthesis.
    baked_shapes: Vec<BakedShapeDraw>,
    baked_waves: Vec<BakedWaveDraw>,
    geometry_pipeline: Option<wgpu::ComputePipeline>,
    geometry_bind_group: Option<wgpu::BindGroup>,
    geometry_buffers: Option<GeometryComputeBuffers>,
    /// Preset-timeline state for the `progress`/`frame` uniform fields:
    /// start time is captured on the first update(), duration mirrors
    /// MilkDrop2's preset-length ramp (default: t-viz's 15 s interval).
    preset_start_time: Option<f32>,
    preset_duration_secs: f32,
    /// Device handle (cheap Arc clone) so update() can encode the P1 compute pass.
    device: Option<wgpu::Device>,
}

impl MilkDropEffect {
    /// Build the geometry draw-plan buffer contents from the CPU engine's
    /// authoritative draw-call list: one entry per (shape, instance) in
    /// exact CPU emission order, as `[slot, inst, base_vertex, vert_count]`
    /// quads preceded by an entry count header. Shape slots are resolved by
    /// scanning `shapecode_N_enabled` in slot order against the running
    /// instance cursor; custom-wave draws map to slots 4..8 via their
    /// `GeomDrawSource`, deduplicated (the CPU emits a duplicate range for
    /// thick outlines — the GPU computes the vertices once and the render
    /// graph still draws the range twice).
    fn build_geometry_plan(
        &self,
        geom_draw_calls: &[DynamicDrawCall],
        geom_draw_sources: &[GeomDrawSource],
    ) -> Vec<u32> {
        let mut plan: Vec<u32> = Vec::with_capacity(1 + geom_draw_calls.len() * 4);
        // (enabled?, num_inst) per slot — resolve slot for each fill group.
        let slot_iter: Vec<(bool, u32)> = (0..4)
            .map(|s| {
                (
                    self.math_engine
                        .get_param_float(&format!("shapecode_{s}_enabled"), 0.0)
                        != 0.0,
                    self.math_engine
                        .get_param_float(&format!("shapecode_{s}_num_inst"), 1.0)
                        .clamp(1.0, 1024.0) as u32,
                )
            })
            .collect();
        let mut cursor_slot = 0usize;
        let mut cursor_inst = 0u32;

        plan.push(0); // header patched after collection
        let mut i = 0;
        while i < geom_draw_calls.len() {
            let dc = &geom_draw_calls[i];
            if !dc.pipeline_type.starts_with("shape_fill") {
                i += 1;
                continue;
            }
            // Advance to the next enabled slot that still has instances.
            while cursor_slot < 4 && cursor_inst >= slot_iter[cursor_slot].1 {
                cursor_slot += 1;
                cursor_inst = 0;
            }
            if cursor_slot >= 4 {
                break;
            }
            // Accumulate all draws belonging to this instance (fill +
            // border [+ thick]) until the next shape_fill or end.
            let base = dc.vertex_offset;
            let mut count = dc.vertex_count;
            let mut j = i + 1;
            while j < geom_draw_calls.len()
                && geom_draw_calls[j].pipeline_type.starts_with("border")
            {
                count += geom_draw_calls[j].vertex_count;
                j += 1;
            }
            plan.push(cursor_slot as u32);
            plan.push(cursor_inst);
            plan.push(base);
            plan.push(count);
            plan[0] += 1;
            cursor_inst += 1;
            i = j;
        }

        // Custom-wave entries (slots 4..8): one per distinct wave draw range.
        let mut last_wave_entry: Option<(u32, u32, u32)> = None;
        for (dc, source) in geom_draw_calls.iter().zip(geom_draw_sources) {
            let GeomDrawSource::Wave(w) = source else {
                continue;
            };
            let key = (4u32 + *w as u32, dc.vertex_offset, dc.vertex_count);
            if last_wave_entry != Some(key) {
                plan.push(key.0);
                plan.push(0); // instance — waves are single-instance
                plan.push(dc.vertex_offset);
                plan.push(dc.vertex_count);
                plan[0] += 1;
                last_wave_entry = Some(key);
            }
        }
        plan
    }

    /// Pipeline name for the builtin wave from live context params
    /// (`bwavethick` duplicates the draw call, never the compute range).
    fn builtin_wave_pipeline(&self) -> (String, bool) {
        let dots = self.math_engine.get_param_float("bwaveusedots", 0.0) != 0.0;
        let additive = self.math_engine.get_param_float(
            "badditivewaves",
            self.math_engine.get_param_float("badditivewave", 0.0),
        ) != 0.0;
        let thick = self.math_engine.get_param_float("bwavethick", 0.0) != 0.0 && !dots;
        let pipeline = match (dots, additive) {
            (true, true) => "point_additive",
            (true, false) => "point",
            (false, true) => "line_additive",
            (false, false) => "line",
        };
        (pipeline.to_string(), thick)
    }

    /// Builtin-wave smoothed vertex counts per draw range, mirroring the CPU
    /// mode bodies exactly (pure arithmetic — no equations involved).
    fn builtin_wave_draw_counts(&self, resolution: (u32, u32)) -> Vec<u32> {
        let wave_a = self
            .math_engine
            .get_param_float("wave_a", crate::config::get_milkdrop_default("fwavealpha"));
        if wave_a <= 0.0 {
            return Vec::new();
        }
        let raw = self.math_engine.get_param_float("nwavemode", 0.0);
        let mode = if !raw.is_finite() || raw <= 0.0 {
            0u32
        } else {
            ((raw.trunc() as u64) % 16) as u32
        };
        let resw = resolution.0.max(1) as f64;
        let shrink = |n: u32| {
            if n as f64 > resw / 3.0 { n / 3 } else { n }
        };
        let raws: Vec<u32> = match mode {
            // Mode 0 duplicates vertex 0 to close the circle before
            // smoothing (raw 241 → 481 emitted); every other count is
            // unchanged.
            0 => vec![241],
            1 => vec![240],
            2 | 3 | 5 => vec![480],
            4 => vec![shrink(480)],
            6 | 9 => vec![shrink(240)],
            7 | 10 | 11 => vec![shrink(240), shrink(240)],
            8 => vec![256],
            _ => vec![240],
        };
        raws.iter().map(|n| 2 * n - 1).collect()
    }

    /// Motion-vector vertex count from live context params (0 = disabled).
    /// Mirrors `motion_vectors_exec`: counts clamp to 64×48 and the kernel
    /// emits exactly mx*my pairs (out-of-range vectors collapse to
    /// zero-length segments), so the plan stays exact.
    fn motion_vector_count(&self) -> u32 {
        let mv_a = self
            .math_engine
            .get_param_float("mv_a", crate::config::get_milkdrop_default("mv_a"));
        if mv_a < 0.001 {
            return 0;
        }
        let mx = self
            .math_engine
            .get_param_float("mv_x", crate::config::get_milkdrop_default("mv_x"))
            .max(0.0)
            .trunc()
            .min(64.0) as u32;
        let my = self
            .math_engine
            .get_param_float("mv_y", crate::config::get_milkdrop_default("mv_y"))
            .max(0.0)
            .trunc()
            .min(48.0) as u32;
        if mx == 0 || my == 0 { 0 } else { mx * my * 2 }
    }

    /// Appends builtin-wave (slot 8) + motion-vector (slot 9) plan entries,
    /// optionally synthesizing the matching draw calls, starting at `cursor`.
    /// Returns the advanced cursor. Both modes share this: in dual mode the
    /// CPU already produced identical ranges, in flip mode this IS the data.
    #[allow(clippy::too_many_arguments)]
    fn append_fixed_generator_geometry(
        &self,
        plan: &mut Vec<u32>,
        mut synth_calls: Option<&mut Vec<DynamicDrawCall>>,
        mut cursor: u32,
        resolution: (u32, u32),
    ) -> u32 {
        for count in self.builtin_wave_draw_counts(resolution) {
            plan.push(8);
            plan.push(0);
            plan.push(cursor);
            plan.push(count);
            plan[0] += 1;
            if let Some(calls) = synth_calls.as_mut() {
                let (pipeline, thick) = self.builtin_wave_pipeline();
                calls.push(DynamicDrawCall {
                    pipeline_type: pipeline.clone(),
                    vertex_offset: cursor,
                    vertex_count: count,
                });
                if thick {
                    calls.push(DynamicDrawCall {
                        pipeline_type: pipeline,
                        vertex_offset: cursor,
                        vertex_count: count,
                    });
                }
            }
            cursor += count;
        }
        let mv_count = self.motion_vector_count();
        if mv_count > 0 {
            plan.push(9);
            plan.push(0);
            plan.push(cursor);
            plan.push(mv_count);
            plan[0] += 1;
            if let Some(calls) = synth_calls.as_mut() {
                calls.push(DynamicDrawCall {
                    pipeline_type: "line".to_string(),
                    vertex_offset: cursor,
                    vertex_count: mv_count,
                });
            }
            cursor += mv_count;
        }
        cursor
    }

    /// Fills the geometry consts buffer (@31) post-per-frame. Layout must
    /// match `render_geometry_contract_wgsl`'s doc comment exactly.
    fn write_geometry_consts(&self, consts: &mut [f32], w: f64, h: f64, features: &AudioFeatures) {
        let get = |name: &str, default: f64| self.math_engine.get_param_float(name, default) as f32;
        consts[0] = if w > 0.0 && h > 0.0 {
            (h / w).min(1.0) as f32
        } else {
            1.0
        };
        consts[1] = if w > 0.0 && h > 0.0 {
            (w / h).min(1.0) as f32
        } else {
            1.0
        };
        consts[2] = get(
            "fwavescale",
            crate::config::get_milkdrop_default("fwavescale"),
        );
        consts[3] = w as f32;
        consts[4] = h as f32;
        consts[5] = 1.0;
        consts[6] = 1.0;
        for i in 1..=8usize {
            consts[7 + i] = get(&format!("t{i}"), 0.0);
        }
        consts[16] = get("nwavemode", 0.0);
        consts[17] = get("wave_r", 1.0);
        consts[18] = get("wave_g", 1.0);
        consts[19] = get("wave_b", 1.0);
        consts[20] = get("wave_x", 0.5);
        consts[21] = get("wave_y", 0.5);
        consts[22] = get("wave_a", crate::config::get_milkdrop_default("fwavealpha"));
        consts[23] = get("fwavenwaveparam", 0.0);
        consts[24] = (get("bmaximizewavecolor", 1.0) != 0.0) as u32 as f32;
        // Brighten resolves through wave_brighten → bmaximizewavecolor → 1,
        // mirroring the CPU fallback chain (presence test against context).
        let brighten = self
            .math_engine
            .context_scope()
            .get_opt("wave_brighten")
            .map(|v| v as f32)
            .unwrap_or(get("bmaximizewavecolor", 1.0));
        consts[25] = (brighten > 0.0) as u32 as f32;
        consts[26] =
            (get("badditivewaves", f64::from(get("badditivewave", 0.0))) != 0.0) as u32 as f32;
        consts[27] = (get("bwaveusedots", 0.0) != 0.0) as u32 as f32;
        consts[28] = (get("bwavethick", 0.0) != 0.0) as u32 as f32;
        consts[29] = (get("bmodwavealphabyvolume", 0.0) != 0.0) as u32 as f32;
        consts[30] = get("fwavesmoothing", 0.75).clamp(0.0, 1.0);
        consts[31] = get("modwavealphastart", 0.75);
        consts[32] = get("modwavealphaend", 0.95);
        let vol_raw = (features.bass_rel + features.mid_rel + features.treble_rel) * 0.333;
        let volume = self
            .math_engine
            .context_scope()
            .get_opt("volume")
            .map(|v| v as f32)
            .unwrap_or(vol_raw);
        consts[33] = volume;
        consts[34] = vol_raw;
        consts[35] = get("treb", 0.0);
        consts[36] = get("bass", 0.0);
        consts[37] = get("mid", 0.0);
        consts[38] = get("treble", 0.0);
        consts[39] = get("fshader", 0.0);
        consts[40] = get("mv_x", crate::config::get_milkdrop_default("mv_x"));
        consts[41] = get("mv_y", crate::config::get_milkdrop_default("mv_y"));
        consts[42] = get("mv_l", crate::config::get_milkdrop_default("mv_l"));
        consts[43] = get("mv_r", crate::config::get_milkdrop_default("mv_r"));
        consts[44] = get("mv_g", crate::config::get_milkdrop_default("mv_g"));
        consts[45] = get("mv_b", crate::config::get_milkdrop_default("mv_b"));
        consts[46] = get("mv_a", crate::config::get_milkdrop_default("mv_a"));
        consts[47] = get("mv_dx", crate::config::get_milkdrop_default("mv_dx"));
        consts[48] = get("mv_dy", crate::config::get_milkdrop_default("mv_dy"));
    }

    /// Total vertices the flip-mode synthesis would emit (capacity guard).
    fn projected_flip_vertex_count(&self, resolution: (u32, u32)) -> u64 {
        let mut n: u64 = 0;
        for sh in &self.baked_shapes {
            let border_strip = if sh.border { (sh.sides + 1) * 2 } else { 0 };
            let per_inst = (sh.sides * 3 + border_strip) as u64
                + u64::from(sh.border && sh.thick) * border_strip as u64;
            n += per_inst * sh.num_inst as u64;
        }
        for wv in &self.baked_waves {
            n += u64::from(wv.vertex_count());
        }
        n += self
            .builtin_wave_draw_counts(resolution)
            .iter()
            .map(|c| u64::from(*c))
            .sum::<u64>();
        n += u64::from(self.motion_vector_count());
        n
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        math_engine: MathEngine,
        warp_wgsl_source: Option<String>,
        composite_wgsl_source: Option<String>,
        _per_pixel_wgsl_source: Option<String>,
        has_custom_warp: bool,
    ) -> Self {
        Self {
            name: name.into(),
            bind_group_layout: None,
            uniform_buffer: None,
            storage_buffer: None,
            uniforms: ShaderUniforms::zeroed(),
            dummy_texture: None,
            sampler: None,
            repeat_sampler: None,
            math_engine,
            milkdrop_uniform_buffer: None,
            vertex_buffer: None,
            mesh_vertex_count: 0,
            geom_vertex_buffer: None,
            geom_draw_calls: Vec::new(),
            geom_draw_sources: Vec::new(),
            geom_tex_bind_group: Arc::new(Mutex::new(None)),
            geom_tex_bgl: None,
            geom_pipelines: None,
            decay_factor: 1.0,
            border_vertex_buffer: None,
            border_active: false,
            milkdrop_pipelines: None,
            warp_bind_group: None,
            composite_bind_group: None,
            warp_wgsl_source,
            composite_wgsl_source,
            milkdrop_decay_factor: Arc::new(std::sync::atomic::AtomicU32::new(1.0f32.to_bits())),
            milkdrop_geom_draw_calls: Arc::new(Mutex::new(Vec::new())),
            milkdrop_warp_vertex_count: Arc::new(std::sync::atomic::AtomicU32::new(0)),
            noise_textures: None,
            noise_initialized: false,
            noise_update_counter: 0,
            composite_vertex_buffer: None,
            composite_index_buffer: None,
            composite_index_count: 0,
            hue_buffer: None,
            blur_textures: vec![None, None, None],
            blur_pipeline: None,

            rand_textures: (0..16).map(|_| None).collect(),
            composite_vertices: Vec::new(),
            has_custom_warp,
            render_graph: RenderGraph::new(),
            bind_groups_dirty: true,
            node_bg_cache: Vec::new(),
            blur_bg_variants: [None, None],
            geom_tex_bg_variants: [None, None],
            blur_fixed_bgs: [None, None],
            bg_cache_rebuilds: 0,
            geom_consts_buffer: None,
            texpack_texture_name: None,
            texpack_texture_view: None,
            texpack_preset_dir: None,
            texpack_cache_key: None,
            per_frame_compute_wgsl: None,
            per_frame_compute_pipeline: None,
            per_frame_bind_group: None,
            per_frame_state_init: Vec::new(),
            per_frame_writes_warp_field: false,
            geometry_compute_wgsl: None,
            megabuf_buffers: None,
            geometry_state_init: Vec::new(),
            geometry_structure_static: true,
            geometry_custom_covered: true,
            baked_shapes: Vec::new(),
            baked_waves: Vec::new(),
            geometry_pipeline: None,
            geometry_bind_group: None,
            geometry_buffers: None,
            preset_start_time: None,
            preset_duration_secs: 15.0,
            device: None,
        }
    }

    /// Override the preset duration used for the `progress` uniform ramp.
    /// Defaults to t-viz's standard 15 s auto-advance interval.
    pub fn set_preset_duration(&mut self, secs: f32) {
        self.preset_duration_secs = secs.max(0.001);
    }

    /// Attach the P1 per-frame compute module (generated at load time).
    /// Call before `init()`.
    pub fn set_per_frame_compute_wgsl(&mut self, wgsl: Option<String>) {
        self.per_frame_compute_wgsl = wgsl;
    }

    /// Attach the per-frame module's persistent user-state initial contents
    /// (binding 34). Call before `init()` alongside the compute WGSL.
    pub fn set_per_frame_state_init(&mut self, state: Vec<f32>) {
        self.per_frame_state_init = state;
    }

    /// Attach the P3 geometry compute module (generated at load time).
    /// `state_slots` sizes the persistent state buffer (shape blocks first,
    /// wave blocks appended). `structure_static` / `custom_covered` gate the
    /// CPU-fallback flip. Call before `init()`.
    pub fn set_geometry_compute_wgsl(
        &mut self,
        wgsl: String,
        state_slots: u32,
        structure_static: bool,
        custom_covered: bool,
    ) {
        self.geometry_compute_wgsl = Some((wgsl, state_slots));
        self.geometry_structure_static = structure_static;
        self.geometry_custom_covered = custom_covered;
    }

    /// Attach the geometry module's state-buffer initial contents
    /// (binding 32, in buffer order — see `resolve_geometry_state_init` in
    /// the loader). Call before `init()` alongside the compute WGSL.
    pub fn set_geometry_state_init(&mut self, state: Vec<f32>) {
        self.geometry_state_init = state;
    }

    /// Introspection (tests/diagnostics): whether the P3 geometry compute
    /// pipeline was created.
    pub fn geometry_compute_active(&self) -> bool {
        self.geometry_pipeline.is_some()
    }

    /// Introspection (tests): whether update() takes the fallback-only flip
    /// — the GPU module covers every enabled generator with static draw
    /// structure, so CPU geometry evaluation is skipped entirely.
    pub fn geometry_gpu_authoritative(&self) -> bool {
        self.geometry_pipeline.is_some()
            && self.geometry_structure_static
            && self.geometry_custom_covered
    }

    /// Introspection (tests/diagnostics): the geometry compute WGSL source.
    pub fn geometry_wgsl_source(&self) -> Option<&str> {
        self.geometry_compute_wgsl
            .as_ref()
            .map(|(wgsl, ..)| wgsl.as_str())
    }
    /// Whether the P1 per-frame compute pipeline was created for this
    /// effect (requires per-frame equations; the GPU path is unconditional
    /// post 2026-08-30 — the env-var gate is retired). Introspection for
    /// tests and hosts.
    pub fn per_frame_compute_active(&self) -> bool {
        self.per_frame_compute_pipeline.is_some()
    }

    pub fn bind_group_layout(&self) -> Option<&wgpu::BindGroupLayout> {
        self.bind_group_layout.as_ref()
    }

    pub fn uniform_buffer(&self) -> Option<&wgpu::Buffer> {
        self.uniform_buffer.as_ref()
    }

    pub fn storage_buffer(&self) -> Option<&wgpu::Buffer> {
        self.storage_buffer.as_ref()
    }

    pub fn milkdrop_uniform_buffer(&self) -> Option<&wgpu::Buffer> {
        self.milkdrop_uniform_buffer.as_ref()
    }

    pub fn hue_buffer(&self) -> Option<&wgpu::Buffer> {
        self.hue_buffer.as_ref()
    }

    pub fn geom_consts_buffer(&self) -> Option<&wgpu::Buffer> {
        self.geom_consts_buffer.as_ref()
    }

    /// Shared megabuf buffers `(mb, gm)` for fragment-stage binding
    /// (per-pixel pass, bindings 27/28). Created in `init()` alongside the
    /// compute passes.
    pub fn megabuf_buffers(&self) -> Option<(&wgpu::Buffer, &wgpu::Buffer)> {
        self.megabuf_buffers.as_ref().map(|(mb, gm)| (mb, gm))
    }

    pub fn dummy_texture(&self) -> &Option<wgpu::Texture> {
        &self.dummy_texture
    }

    pub fn sampler(&self) -> Option<&wgpu::Sampler> {
        self.sampler.as_ref()
    }

    pub fn repeat_sampler(&self) -> Option<&wgpu::Sampler> {
        self.repeat_sampler.as_ref()
    }

    pub fn tex_wrap(&self) -> bool {
        self.math_engine.get_param_float("btexwrap", 1.0) != 0.0
    }

    pub fn blur_textures(&self) -> &[Option<(wgpu::Texture, wgpu::TextureView)>] {
        &self.blur_textures
    }

    pub fn rand_textures(&self) -> &[Option<(wgpu::Texture, wgpu::TextureView)>] {
        &self.rand_textures
    }

    pub fn noise_textures(&self) -> &Option<NoiseTextures> {
        &self.noise_textures
    }

    /// Handle to the geometry feedback-texture bind group (textured fills).
    pub fn geom_tex_bind_group(&self) -> Arc<Mutex<Option<wgpu::BindGroup>>> {
        Arc::clone(&self.geom_tex_bind_group)
    }

    /// Layout used by the geometry feedback-texture bind group.
    pub fn geom_tex_bgl(&self) -> Option<&wgpu::BindGroupLayout> {
        self.geom_tex_bgl.as_ref()
    }

    /// Mutable handle for the rebind path.
    pub fn geom_tex_bind_group_handle(&self) -> Arc<Mutex<Option<wgpu::BindGroup>>> {
        Arc::clone(&self.geom_tex_bind_group)
    }

    /// Name of the texture-pack texture this preset references, if any.
    /// Detected at init time from the warp/comp source strings.
    pub fn texpack_texture_name(&self) -> Option<&str> {
        self.texpack_texture_name.as_deref()
    }

    /// Override the texture-pack texture name before `init()`. The harness
    /// (and slice loader) detects it from the original HLSL where the WGSL
    /// emission canonicalizes the sampler name away.
    pub fn set_texpack_texture_name(&mut self, name: Option<String>) {
        self.texpack_texture_name = name;
    }

    /// Set the directory containing the `.milk` preset file so external
    /// textures next to the preset or in `../textures` can be resolved at
    /// `init()` time when not found in the built-in texture pack.
    pub fn set_texpack_preset_dir(&mut self, dir: Option<std::path::PathBuf>) {
        self.texpack_preset_dir = dir;
    }

    /// GPU texture view for the texture-pack texture loaded for this preset.
    /// `None` if the preset doesn't reference any texpack texture or if the
    /// texture name wasn't found in the registry.
    pub fn texpack_texture_view(&self) -> Option<&wgpu::TextureView> {
        self.texpack_texture_view.as_ref()
    }

    pub fn render_graph(&self) -> &RenderGraph {
        &self.render_graph
    }

    pub fn render_graph_mut(&mut self) -> &mut RenderGraph {
        &mut self.render_graph
    }

    pub fn name_str(&self) -> &str {
        &self.name
    }

    /// True when the dual-phase bind group cache must be rebuilt (epoch
    /// invalidation: init, graph rebuild, audio rebind).
    pub fn bind_group_cache_dirty(&self) -> bool {
        self.bind_groups_dirty
    }

    pub fn set_bind_group_cache_dirty(&mut self, dirty: bool) {
        self.bind_groups_dirty = dirty;
    }

    pub fn node_bg_cache(&self) -> &[crate::vis::dynamic_effect::NodeBgVariantCache] {
        &self.node_bg_cache
    }

    pub fn set_node_bg_cache(
        &mut self,
        cache: Vec<crate::vis::dynamic_effect::NodeBgVariantCache>,
    ) {
        self.node_bg_cache = cache;
    }

    pub fn blur_bg_variants(&self) -> &[Option<wgpu::BindGroup>; 2] {
        &self.blur_bg_variants
    }

    pub fn geom_tex_bg_variants(&self) -> &[Option<wgpu::BindGroup>; 2] {
        &self.geom_tex_bg_variants
    }

    pub fn set_geom_tex_bg_variants(&mut self, variants: [Option<wgpu::BindGroup>; 2]) {
        self.geom_tex_bg_variants = variants;
    }

    pub fn blur_fixed_bgs(&self) -> &[Option<wgpu::BindGroup>; 2] {
        &self.blur_fixed_bgs
    }

    pub fn set_blur_bg_cache(
        &mut self,
        variants: [Option<wgpu::BindGroup>; 2],
        fixed: [Option<wgpu::BindGroup>; 2],
    ) {
        self.blur_bg_variants = variants;
        self.blur_fixed_bgs = fixed;
    }

    pub fn bg_cache_rebuilds(&self) -> u64 {
        self.bg_cache_rebuilds
    }

    pub fn record_bg_cache_rebuild(&mut self) {
        self.bg_cache_rebuilds += 1;
    }

    /// Build one blur-chain bind group sampling `src_view`. Shared by the
    /// dual-phase cache build (rebind path) and the per-frame fallback in
    /// `render_blurs`.
    pub fn build_blur_bind_group(
        &self,
        device: &wgpu::Device,
        src_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let dummy_view = bind_group::dummy_view_helper(&self.dummy_texture);
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: self
                    .uniform_buffer
                    .as_ref()
                    .expect("uniform_buffer set in init()")
                    .as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: self
                    .storage_buffer
                    .as_ref()
                    .expect("storage_buffer set in init()")
                    .as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(src_view),
            },
            wgpu::BindGroupEntry {
                binding: 24,
                resource: wgpu::BindingResource::Sampler(
                    self.sampler.as_ref().expect("sampler set in init()"),
                ),
            },
        ];

        if let Some(ref milkdrop_buf) = self.milkdrop_uniform_buffer {
            entries.push(wgpu::BindGroupEntry {
                binding: 25,
                resource: milkdrop_buf.as_entire_binding(),
            });
        }
        if let Some(ref hue_buf) = self.hue_buffer {
            entries.push(wgpu::BindGroupEntry {
                binding: 26,
                resource: hue_buf.as_entire_binding(),
            });
        }
        if let Some(ref consts_buf) = self.geom_consts_buffer {
            entries.push(wgpu::BindGroupEntry {
                binding: 31,
                resource: consts_buf.as_entire_binding(),
            });
        }
        // Megabuf bindings (contract 27/28): required by the shared MilkDrop
        // layout (the per-pixel pass reads through them); unused by the blur
        // shader itself.
        if let Some((mb_buf, gm_buf)) = self.megabuf_buffers() {
            entries.push(wgpu::BindGroupEntry {
                binding: crate::renderer::bindings::BINDING_MEGABUF,
                resource: mb_buf.as_entire_binding(),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: crate::renderer::bindings::BINDING_GMEGABUF,
                resource: gm_buf.as_entire_binding(),
            });
        }

        for n in 0..10 {
            let tex_binding = (4 + n * 2) as u32;
            let samp_binding = (4 + n * 2 + 1) as u32;
            entries.push(wgpu::BindGroupEntry {
                binding: tex_binding,
                resource: wgpu::BindingResource::TextureView(&dummy_view),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: samp_binding,
                resource: wgpu::BindingResource::Sampler(
                    self.sampler.as_ref().expect("sampler set in init()"),
                ),
            });
        }

        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Blur Bind Group"),
            layout: self
                .bind_group_layout
                .as_ref()
                .expect("bind_group_layout set in init()"),
            entries: &entries,
        })
    }

    fn noise_hash_u8(x: u32, y: u32, z: u32, ch: u32, seed: u64) -> u8 {
        let mut h = seed
            ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (y as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (z as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ (ch as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((h ^ (h >> 31)) >> 56) as u8
    }

    /// MilkDrop2-faithful static 4-channel RGBA periodic noise texture.
    /// `grid_size == size` gives crisp white noise (`noise_lq`); smaller
    /// `grid_size` bilinearly upscales a periodic lattice (`noise_mq`/`hq`).
    fn write_static_noise_2d(
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        size: u32,
        grid_size: u32,
        seed: u64,
    ) {
        let mut data = vec![0u8; (size * size * 4) as usize];
        let g = grid_size.max(1);
        for y in 0..size {
            let gy_f = (y as f32 / size as f32) * g as f32;
            let gy0 = (gy_f.floor() as u32) % g;
            let gy1 = (gy0 + 1) % g;
            let fy = gy_f - gy_f.floor();
            for x in 0..size {
                let gx_f = (x as f32 / size as f32) * g as f32;
                let gx0 = (gx_f.floor() as u32) % g;
                let gx1 = (gx0 + 1) % g;
                let fx = gx_f - gx_f.floor();
                let idx = ((y * size + x) * 4) as usize;
                for ch in 0..4u32 {
                    let v = if g == size {
                        Self::noise_hash_u8(x, y, 0, ch, seed)
                    } else {
                        let c00 = Self::noise_hash_u8(gx0, gy0, 0, ch, seed) as f32;
                        let c10 = Self::noise_hash_u8(gx1, gy0, 0, ch, seed) as f32;
                        let c01 = Self::noise_hash_u8(gx0, gy1, 0, ch, seed) as f32;
                        let c11 = Self::noise_hash_u8(gx1, gy1, 0, ch, seed) as f32;
                        let top = c00 + (c10 - c00) * fx;
                        let bot = c01 + (c11 - c01) * fx;
                        (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8
                    };
                    data[idx + ch as usize] = v;
                }
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size * 4),
                rows_per_image: Some(size),
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
    }

    fn write_static_noise_volume_atlas(
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        tile_size: u32,
        num_slices: u32,
        seed: u64,
    ) {
        let atlas_width = tile_size * num_slices;
        let atlas_height = tile_size;
        let mut data = vec![0u8; (atlas_width * atlas_height * 4) as usize];
        for z in 0..num_slices {
            for y in 0..tile_size {
                for x in 0..tile_size {
                    let atlas_x = x + z * tile_size;
                    let idx = ((y * atlas_width + atlas_x) * 4) as usize;
                    for ch in 0..4u32 {
                        data[idx + ch as usize] = Self::noise_hash_u8(x, y, z, ch, seed);
                    }
                }
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(atlas_width * 4),
                rows_per_image: Some(atlas_height),
            },
            wgpu::Extent3d {
                width: atlas_width,
                height: atlas_height,
                depth_or_array_layers: 1,
            },
        );
    }

    /// Populate a `sampler_randNN` texture with tileable multi-octave colorful RGBA.
    fn write_static_rand_texture(queue: &wgpu::Queue, tex: &wgpu::Texture, size: u32, slot: u64) {
        let seed_a =
            0x5241_4E44_0000_0001u64.wrapping_add(slot.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let seed_b = seed_a ^ 0xA5A5_5A5A_F0F0_0F0Fu64;
        let mut data = vec![0u8; (size * size * 4) as usize];
        let sample_octave = |x: u32, y: u32, g: u32, ch: u32, seed: u64| -> f32 {
            let gy_f = (y as f32 / size as f32) * g as f32;
            let gy0 = (gy_f.floor() as u32) % g;
            let gy1 = (gy0 + 1) % g;
            let fy = gy_f - gy_f.floor();
            let gx_f = (x as f32 / size as f32) * g as f32;
            let gx0 = (gx_f.floor() as u32) % g;
            let gx1 = (gx0 + 1) % g;
            let fx = gx_f - gx_f.floor();
            let c00 = Self::noise_hash_u8(gx0, gy0, 0, ch, seed) as f32;
            let c10 = Self::noise_hash_u8(gx1, gy0, 0, ch, seed) as f32;
            let c01 = Self::noise_hash_u8(gx0, gy1, 0, ch, seed) as f32;
            let c11 = Self::noise_hash_u8(gx1, gy1, 0, ch, seed) as f32;
            let top = c00 + (c10 - c00) * fx;
            let bot = c01 + (c11 - c01) * fx;
            top + (bot - top) * fy
        };
        for y in 0..size {
            for x in 0..size {
                let idx = ((y * size + x) * 4) as usize;
                for ch in 0..3u32 {
                    let v = 0.65 * sample_octave(x, y, 8, ch, seed_a)
                        + 0.35 * sample_octave(x, y, 16, ch, seed_b);
                    data[idx + ch as usize] = v.round().clamp(0.0, 255.0) as u8;
                }
                data[idx + 3] = 255;
            }
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size * 4),
                rows_per_image: Some(size),
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
    }

    fn squish_to_center(x: f32, exponent: f32) -> f32 {
        if x > 0.5 {
            (x * 2.0 - 1.0).powf(exponent) * 0.5 + 0.5
        } else {
            (1.0 - (1.0 - x * 2.0).powf(exponent)) * 0.5
        }
    }

    fn generate_composite_grid_mesh(&mut self, device: &wgpu::Device, config: &RenderConfig) {
        const GRID_W: u32 = 32;
        const GRID_H: u32 = 24;
        const INDEX_COUNT: usize = ((GRID_W - 2) * (GRID_H - 2) * 6) as usize;

        let aspect_x = config.width as f32 / config.height as f32;
        let aspect_y = 1.0;
        let half_tex_w = 0.5 / config.width as f32;
        let half_tex_h = 0.5 / config.height as f32;
        let divided_by_x = 1.0 / (GRID_W - 2) as f32;
        let divided_by_y = 1.0 / (GRID_H - 2) as f32;

        let mut vertices: Vec<[f32; 6]> = Vec::with_capacity((GRID_W * GRID_H) as usize);

        for gy in 0..GRID_H {
            let gy2 = gy - gy / (GRID_H / 2);
            let v = Self::squish_to_center(gy2 as f32 * divided_by_y, 3.0);
            let sy = -(v * 2.0 - 1.0);

            for gx in 0..GRID_W {
                let gx2 = gx - gx / (GRID_W / 2);
                let u = Self::squish_to_center(gx2 as f32 * divided_by_x, 3.0);
                let sx = u * 2.0 - 1.0;

                let px = (u * 2.0 - 1.0) * aspect_x;
                let py = (v * 2.0 - 1.0) * aspect_y;
                let rad =
                    (px * px + py * py).sqrt() / (aspect_x * aspect_x + aspect_y * aspect_y).sqrt();
                let mut ang = py.atan2(px);
                if ang < 0.0 {
                    ang += 6.283_185_5;
                }

                vertices.push([sx, sy, u + half_tex_w, v + half_tex_h, rad, ang]);
            }
        }

        let mut indices: Vec<u32> = Vec::with_capacity(INDEX_COUNT);
        for gy in 0..GRID_H - 1 {
            if gy == GRID_H / 2 - 1 {
                continue;
            }
            for gx in 0..GRID_W - 1 {
                if gx == GRID_W / 2 - 1 {
                    continue;
                }
                let left = gx < GRID_W / 2;
                let top = gy < GRID_H / 2;
                let center4 = gx == GRID_W / 2 && gy == GRID_H / 2;
                let parity = (left as u32 + top as u32 + center4 as u32) % 2;
                if parity == 1 {
                    indices.extend_from_slice(&[
                        gy * GRID_W + gx,
                        gy * GRID_W + gx + 1,
                        (gy + 1) * GRID_W + gx + 1,
                        (gy + 1) * GRID_W + gx + 1,
                        (gy + 1) * GRID_W + gx,
                        gy * GRID_W + gx,
                    ]);
                } else {
                    indices.extend_from_slice(&[
                        (gy + 1) * GRID_W + gx,
                        gy * GRID_W + gx,
                        gy * GRID_W + gx + 1,
                        gy * GRID_W + gx + 1,
                        (gy + 1) * GRID_W + gx + 1,
                        (gy + 1) * GRID_W + gx,
                    ]);
                }
            }
        }

        self.composite_vertex_buffer = Some(Arc::new(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("Composite Grid Vertex Buffer"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            },
        )));
        self.composite_index_buffer = Some(Arc::new(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("Composite Grid Index Buffer"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            },
        )));
        self.composite_index_count = indices.len() as u32;
        self.composite_vertices = vertices;
    }

    fn init_blur(
        &mut self,
        device: &wgpu::Device,
        config: &RenderConfig,
        pipeline_layout: &wgpu::PipelineLayout,
    ) {
        for (level, slot) in self.blur_textures.iter_mut().enumerate().take(3) {
            // projectM size ladder (user levels blur1/2/3 ≈ 1/4, 1/8, 1/16
            // of main — NOT 1/2, 1/4, 1/8; see projectm_blur_sizes).
            let (w, h) =
                crate::renderer::texture::projectm_blur_sizes(config.width, config.height)[level];
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(&format!("Blur{} Texture", level + 1)),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: config.texture_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            *slot = Some((tex, view));
        }

        self.blur_pipeline = Some(MilkDropPipelines::shared_blur_pipeline(
            device,
            config.texture_format,
            pipeline_layout,
        ));
    }

    fn init_rand_textures(&mut self, device: &wgpu::Device) {
        let mut guard = SHARED_RAND_TEXTURES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let needs_create = !matches!(guard.as_ref(), Some((dev, _, _)) if dev == device);
        if needs_create {
            let mut textures = Vec::with_capacity(16);
            for n in 0..16 {
                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(&format!("Rand{:02} Texture", n)),
                    size: wgpu::Extent3d {
                        width: 64,
                        height: 64,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                textures.push((tex, view));
            }
            *guard = Some((device.clone(), textures, false));
        }
        if let Some((_, ref shared, _)) = *guard {
            self.rand_textures = shared
                .iter()
                .map(|(t, v)| Some((t.clone(), v.clone())))
                .collect();
        }
    }
}

impl VisualEffect for MilkDropEffect {
    fn name(&self) -> &str {
        &self.name
    }

    fn shader_type(&self) -> &'static str {
        "MilkDrop"
    }

    fn init(&mut self, device: &wgpu::Device, config: &RenderConfig) {
        self.device = Some(device.clone());
        let (bgl, pipeline_layout) = MilkDropPipelines::shared_layout(device);
        self.bind_group_layout = Some(bgl);

        self.uniform_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{} Uniforms", self.name)),
                contents: cast_slice(&[self.uniforms]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
        );

        self.storage_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{} FFT Storage", self.name)),
                contents: bytemuck::cast_slice(&[0.0f32; 512]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
        );

        let mut q_data = [0.0f32; 44];
        q_data[32] = crate::config::get_milkdrop_default("dx") as f32;
        q_data[33] = crate::config::get_milkdrop_default("dy") as f32;
        q_data[34] = crate::config::get_milkdrop_default("cx") as f32;
        q_data[35] = crate::config::get_milkdrop_default("cy") as f32;
        q_data[36] = crate::config::get_milkdrop_default("sx") as f32;
        q_data[37] = crate::config::get_milkdrop_default("sy") as f32;
        q_data[38] = crate::config::get_milkdrop_default("warp") as f32;
        q_data[39] = crate::config::get_milkdrop_default("zoom") as f32;
        q_data[40] = crate::config::get_milkdrop_default("rot") as f32;
        q_data[41] = crate::config::get_milkdrop_default("fvideoechozoom") as f32;
        q_data[42] = crate::config::get_milkdrop_default("fvideoechoalpha") as f32;
        q_data[43] = crate::config::get_milkdrop_default("nvideoechoorientation") as f32;
        self.milkdrop_uniform_buffer = Some(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{} MilkDrop QVars Storage", self.name)),
                contents: bytemuck::cast_slice(&q_data),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            },
        ));

        // P1 per-frame compute path (flag-gated). The module reads the shared
        // uniform block @0 and rewrites the Q storage @25; the CPU engine
        // still runs and its values are what this pass starts from.

        // Megabuffer storage (contract extension): MEGABUF_SLOTS slots each;
        // shared by the per-frame and geometry compute passes. Sized from the
        // same nseel2 constant the CPU engine clamps indices with.
        let mb_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{} Megabuf", self.name)),
            size: (l_viz::milkdrop_engine::nseel2::MEGABUF_SLOTS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let gm_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{} Gmegabuf", self.name)),
            size: (l_viz::milkdrop_engine::nseel2::GMEGABUF_TOTAL_SLOTS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Retained for the per-pixel fragment pass (bindings 27/28,
        // read-only) alongside the compute passes.
        self.megabuf_buffers = Some((mb_buf.clone(), gm_buf.clone()));
        // Geometry consts buffer — shared with the per-frame module, which
        // aliases its tail as the warp displacement field (binding 35,
        // offset 256 bytes = float 64; layout: [49]=field_valid flag,
        // [64..1600) = 32x24x2 displacements).
        // Also bound to the fragment warp pipeline at binding 31 for D-02(A)
        // mesh-equivalent sampling.
        let consts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("{} Geom Consts", self.name)),
            size: 1600 * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.geom_consts_buffer = Some(consts_buf.clone());
        let consts_writes_warp_field = self
            .per_frame_compute_wgsl
            .as_ref()
            .is_some_and(|w| w.contains("@binding(35)"));
        self.per_frame_writes_warp_field = consts_writes_warp_field;

        if let (Some(wgsl), Some(ubo), Some(q_buf)) = (
            self.per_frame_compute_wgsl.clone(),
            self.uniform_buffer.as_ref(),
            self.milkdrop_uniform_buffer.as_ref(),
        ) {
            // Persistent user-state buffer (binding 34): present only when
            // the composed module declares it, initialized from the baked
            // default/preset values derived at load time.
            let state_buf = if !self.per_frame_state_init.is_empty() {
                use wgpu::util::DeviceExt;
                Some(
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(&format!("{} Per-Frame State", self.name)),
                        contents: bytemuck::cast_slice(&self.per_frame_state_init),
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    }),
                )
            } else {
                None
            };

            let mut bgl_entries = vec![
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 25,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 27,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 28,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ];
            let mut bg_entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 25,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 27,
                    resource: mb_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 28,
                    resource: gm_buf.as_entire_binding(),
                },
            ];
            if let Some(ref buf) = state_buf {
                let storage = || wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                };
                bgl_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: 34,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: storage(),
                    count: None,
                });
                bg_entries.push(wgpu::BindGroupEntry {
                    binding: 34,
                    resource: buf.as_entire_binding(),
                });
            }
            // Warp displacement field alias (binding 35): the SAME geometry
            // consts buffer, bound at byte offset 256 (= float offset 64) so
            // emitted `warp_field[...]` indices start at zero.
            if consts_writes_warp_field {
                bgl_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: 35,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                });
                bg_entries.push(wgpu::BindGroupEntry {
                    binding: 35,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &consts_buf,
                        offset: 256,
                        size: None,
                    }),
                });
            }
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(&format!("{} Per-Frame Compute BGL", self.name)),
                entries: &bgl_entries,
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&format!("{} Per-Frame Compute", self.name)),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(wgsl)),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{} Per-Frame Compute Layout", self.name)),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            // The WGSL was naga-validated by the facade composer, so
            // creation is expected to succeed; a device error here would
            // be caught by the loader's catch_unwind around init().
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{} Per-Frame Compute Pipeline", self.name)),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            });
            // The compute BGL differs from the fragment BGL only in
            // visibility, so a dedicated small bind group is built
            // against the SAME underlying buffers.
            self.per_frame_bind_group =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("{} Per-Frame Compute BG", self.name)),
                    layout: &bgl,
                    entries: &bg_entries,
                }));
            self.per_frame_compute_pipeline = Some(pipeline);
            tracing::info!("preset '{}': GPU per-frame compute active", self.name);
        }

        // P3 geometry compute path. Writes the shape + custom wave portions
        // of the vertex stream into a GPU-side f32 buffer using the CPU draw
        // plan; persistent shape/wave state lives in a single storage
        // buffer, and wave audio is uploaded per frame.
        if let (Some((wgsl, state_slots)), Some(ubo), Some(q_buf)) = (
            self.geometry_compute_wgsl.clone(),
            self.uniform_buffer.as_ref(),
            self.milkdrop_uniform_buffer.as_ref(),
        ) {
            // The compute pass writes the SAME buffer the render graph draws
            // from (VERTEX|STORAGE usage) — no copy-back needed. In dual
            // mode the CPU upload lands first on the queue timeline and the
            // kernel overwrites exactly the planned ranges.
            let geom_vertex_buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{} Geometry Vertex Buffer", self.name)),
                size: (MAX_GEOM_VERTICES * 8 * 4) as u64,
                usage: wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.geom_vertex_buffer = Some(geom_vertex_buf.clone());
            let plan_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{} Geom Plan", self.name)),
                size: (MAX_GEOM_PLAN_U32S * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            // consts_buf was created above (shared with the per-frame
            // module's binding-35 alias).
            // Shape/wave state buffer (binding 32): seeded from the engine
            // `*_init` snapshots when the module keeps persistent state,
            // zeroed otherwise (WebGPU zero-initializes).
            let state_buf = if !self.geometry_state_init.is_empty() {
                use wgpu::util::DeviceExt;
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("{} Shape State", self.name)),
                    contents: bytemuck::cast_slice(&self.geometry_state_init),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                })
            } else {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("{} Shape State", self.name)),
                    size: (state_slots.max(1) as u64 * 4).max(4),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            };
            // wave_data layout (f32 x 12288 = 48 KB):
            //   [0..2048):     host-uploaded audio ([bins_l][bins_r][wave_l][wave_r])
            //   [2048..10752): compute scratch space for wave/builtin-wave arrays
            let wave_data_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("{} Wave Data", self.name)),
                size: 12288 * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(&format!("{} Geometry Compute BGL", self.name)),
                entries: &[0u32, 25, 27, 28, 29, 30, 31, 32, 33]
                    .iter()
                    .map(|&binding| match binding {
                        0 => wgpu::BindGroupLayoutEntry {
                            binding,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        b if b == 25 || b == 27 || b == 28 || b >= 29 => {
                            wgpu::BindGroupLayoutEntry {
                                binding: b,
                                visibility: wgpu::ShaderStages::COMPUTE,
                                ty: wgpu::BindingType::Buffer {
                                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                                    has_dynamic_offset: false,
                                    min_binding_size: None,
                                },
                                count: None,
                            }
                        }
                        _ => unreachable!(),
                    })
                    .collect::<Vec<_>>(),
            });
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&format!("{} Geometry Compute", self.name)),
                source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(wgsl)),
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{} Geometry Compute Layout", self.name)),
                bind_group_layouts: &[Some(&bgl)],
                immediate_size: 0,
            });
            // WGSL was naga-validated by the facade composer.
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&format!("{} Geometry Compute Pipeline", self.name)),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("cs_main"),
                compilation_options: Default::default(),
                cache: None,
            });
            let resources: [(u32, &wgpu::Buffer); 9] = [
                (0, ubo),
                (25, q_buf),
                (27, &mb_buf),
                (28, &gm_buf),
                (29, geom_vertex_buf.as_ref()),
                (30, &plan_buf),
                (31, &consts_buf),
                (32, &state_buf),
                (33, &wave_data_buf),
            ];
            self.geometry_bind_group = Some(
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("{} Geometry Compute BG", self.name)),
                    layout: &bgl,
                    entries: &resources
                        .iter()
                        .map(|(b, buf)| wgpu::BindGroupEntry {
                            binding: *b,
                            resource: buf.as_entire_binding(),
                        })
                        .collect::<Vec<_>>(),
                }),
            );
            self.geometry_pipeline = Some(pipeline);
            self.geometry_buffers = Some(GeometryComputeBuffers {
                plan: plan_buf,
                consts: consts_buf,
                wave_data: wave_data_buf,
            });
            // Baked draw structure for flip-mode synthesis (mirrors the CPU
            // engine's pre-program context reads exactly).
            for s in 0..4u32 {
                if self
                    .math_engine
                    .get_param_float(&format!("shapecode_{s}_enabled"), 0.0)
                    != 0.0
                {
                    let sides = self
                        .math_engine
                        .get_param_float(&format!("shapecode_{s}_sides"), 4.0)
                        .max(0.0)
                        .trunc()
                        .clamp(3.0, 100.0) as u32;
                    let num_inst = self
                        .math_engine
                        .get_param_float(&format!("shapecode_{s}_num_inst"), 1.0)
                        .max(0.0)
                        .trunc()
                        .clamp(1.0, 1024.0) as u32;
                    let border = self
                        .math_engine
                        .get_param_float(&format!("shapecode_{s}_border_a"), 0.1)
                        > 0.0;
                    let thick = self
                        .math_engine
                        .get_param_float(&format!("shapecode_{s}_thickoutline"), 0.0)
                        != 0.0;
                    let additive = self
                        .math_engine
                        .get_param_float(&format!("shapecode_{s}_additive"), 0.0)
                        != 0.0;
                    let textured = self
                        .math_engine
                        .get_param_float(&format!("shapecode_{s}_textured"), 0.0)
                        != 0.0;
                    self.baked_shapes.push(BakedShapeDraw {
                        slot: s,
                        additive,
                        textured,
                        num_inst,
                        sides,
                        border,
                        thick,
                    });
                }
            }
            for w in 0..4u32 {
                if self
                    .math_engine
                    .get_param_float(&format!("wavecode_{w}_enabled"), 0.0)
                    != 0.0
                {
                    let mode_zero = self
                        .math_engine
                        .get_param_float(&format!("wavecode_{w}_mode"), 1.0)
                        == 0.0;
                    let dots = mode_zero
                        || self
                            .math_engine
                            .get_param_float(&format!("wavecode_{w}_busedots"), 0.0)
                            != 0.0;
                    let additive = self
                        .math_engine
                        .get_param_float(&format!("wavecode_{w}_badditive"), 0.0)
                        != 0.0;
                    let thick = self
                        .math_engine
                        .get_param_float(&format!("wavecode_{w}_bdrawthick"), 0.0)
                        != 0.0;
                    let samples = self
                        .math_engine
                        .get_param_float(&format!("wavecode_{w}_samples"), 512.0)
                        .max(0.0)
                        .trunc()
                        .clamp(1.0, 512.0) as u32;
                    self.baked_waves.push(BakedWaveDraw {
                        slot: w,
                        dots,
                        additive,
                        thick,
                        samples,
                    });
                }
            }
            tracing::info!("preset '{}': GPU geometry compute active", self.name);
        }

        // The warp mesh is a STATIC fullscreen quad (D-02): upload the real
        // vertices once here. Per-vertex equations run inside the per-frame
        // dispatch (center-vertex semantics, default post 2026-08-27), so
        // update() never needs to re-upload or re-evaluate.
        let static_mesh = [
            WarpVertex {
                position: [-1.0, 1.0],
                uv: [0.0, 0.0],
            },
            WarpVertex {
                position: [-1.0, -1.0],
                uv: [0.0, 1.0],
            },
            WarpVertex {
                position: [1.0, 1.0],
                uv: [1.0, 0.0],
            },
            WarpVertex {
                position: [1.0, 1.0],
                uv: [1.0, 0.0],
            },
            WarpVertex {
                position: [-1.0, -1.0],
                uv: [0.0, 1.0],
            },
            WarpVertex {
                position: [1.0, -1.0],
                uv: [1.0, 1.0],
            },
        ];
        self.vertex_buffer = Some(Arc::new(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{} Mesh Vertex Buffer", self.name)),
                contents: bytemuck::cast_slice(&static_mesh),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            },
        )));
        self.mesh_vertex_count = static_mesh.len() as u32;

        // CPU-only path: create the geometry vertex buffer here. When the
        // GPU compute is active it was already created (VERTEX|STORAGE)
        // above and the kernel owns its contents. Contents are
        // zero-initialized by WebGPU; the first update() overwrites exactly
        // the planned vertex ranges, so no host-side staging upload is
        // needed here (create_buffer_init would stage 2 MB per compile).
        if self.geom_vertex_buffer.is_none() {
            self.geom_vertex_buffer =
                Some(Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("{} Geometry Vertex Buffer", self.name)),
                    size: (MAX_GEOM_VERTICES * std::mem::size_of::<GeometryVertex>()) as u64,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })));
        }

        let (geom_pipes, geom_tex_bgl) =
            GeometryPipelines::get_or_create(device, config.texture_format);
        self.geom_tex_bgl = Some(geom_tex_bgl);
        self.geom_pipelines = Some(geom_pipes);

        let dummy_border = vec![0.0f32; 288];
        self.border_vertex_buffer = Some(Arc::new(device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{} Border Vertex Buffer", self.name)),
                contents: bytemuck::cast_slice(&dummy_border),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            },
        )));

        let mut noise_guard = SHARED_NOISE_TEXTURES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let needs_noise = !matches!(noise_guard.as_ref(), Some((dev, _, _)) if dev == device);
        if needs_noise {
            let lq_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Noise LQ Texture"),
                size: wgpu::Extent3d {
                    width: 256,
                    height: 256,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let mq_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Noise MQ Texture"),
                size: wgpu::Extent3d {
                    width: 256,
                    height: 256,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let hq_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Noise HQ Texture"),
                size: wgpu::Extent3d {
                    width: 256,
                    height: 256,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let vol_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Noise Vol Atlas Texture"),
                size: wgpu::Extent3d {
                    width: 1024,
                    height: 32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let lq_view = lq_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let mq_view = mq_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let hq_view = hq_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let vol_view = vol_tex.create_view(&wgpu::TextureViewDescriptor::default());
            *noise_guard = Some((
                device.clone(),
                NoiseTextures {
                    lq: (lq_tex, lq_view),
                    mq: (mq_tex, mq_view),
                    hq: (hq_tex, hq_view),
                    vol_hq: (vol_tex, vol_view),
                },
                false,
            ));
        }
        self.noise_textures = noise_guard.as_ref().map(|(_, nt, _)| nt.clone());

        self.dummy_texture = Some(crate::vis::bind_group::create_dummy_ichannel_texture(
            device,
        ));
        let sampler = pipeline::create_linear_sampler(device);
        self.sampler = Some(sampler);
        let repeat_sampler = pipeline::create_repeat_sampler(device);
        self.repeat_sampler = Some(repeat_sampler);

        // Bind the geometry texture group with a placeholder view; it is
        // refreshed with the real feedback view on every rebind (before any
        // frame renders).
        {
            let bgl = self.geom_tex_bgl.as_ref().expect("geom tex bgl");
            let dummy_view = bind_group::dummy_view_helper(&self.dummy_texture);
            let sampler = self.sampler.as_ref().expect("sampler set in init()");
            let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{} Geom Tex BG", self.name)),
                layout: bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&dummy_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 24,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ],
            });
            *self
                .geom_tex_bind_group
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(group);
        }

        // Phase 5: detect which texture-pack texture (if any) this preset
        // references from its warp/comp source. We allocate the GPU texture
        // in init() (queue is not available here), then upload the JPEG data
        // lazily on the first `update()` call which does have a queue. The
        // bind group rebinds on every bind_textures() call so the real pixels
        // land in the texture before the first frame renders. Until the
        // upload happens, the texture view is still bound — it just renders
        // zeroed RGBA. That's acceptable for the brief init→update window.
        let texpack_sources = [
            self.warp_wgsl_source.as_deref(),
            self.composite_wgsl_source.as_deref(),
        ];
        let texpack_sources_ref: Vec<&str> = texpack_sources.iter().filter_map(|s| *s).collect();
        let detected_name = self.texpack_texture_name.clone().or_else(|| {
            crate::shaders::milkdrop::detect_texpack_texture_in_sources(&texpack_sources_ref)
        });
        if let Some(ref name) = detected_name {
            if let Some((cache_key, view)) =
                crate::vis::texture_registry::TextureRegistry::allocate_or_get_shared(
                    device,
                    name,
                    self.texpack_preset_dir.as_deref(),
                )
            {
                self.texpack_cache_key = Some(cache_key);
                self.texpack_texture_view = Some(view);
            }
            tracing::debug!(
                "Detected texpack texture '{}' for preset '{}' (upload deferred to first update)",
                name,
                self.name
            );
        }
        self.texpack_texture_name = detected_name;

        self.hue_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{} Composite Hue Uniform", self.name)),
                contents: bytemuck::cast_slice(&[1.0f32, 1.0, 1.0, 1.0]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
        );

        let dummy_view = bind_group::dummy_view_helper(&self.dummy_texture);
        let (warp_bg, comp_bg) = bind_group::recreate_bind_groups_milkdrop(
            device,
            self.bind_group_layout
                .as_ref()
                .expect("bind_group_layout set in init()"),
            self.uniform_buffer
                .as_ref()
                .expect("uniform_buffer set in init()"),
            self.storage_buffer
                .as_ref()
                .expect("storage_buffer set in init()"),
            None,
            self.milkdrop_uniform_buffer.as_ref(),
            self.hue_buffer.as_ref(),
            self.geom_consts_buffer.as_ref(),
            self.megabuf_buffers
                .as_ref()
                .map(|(mb, gm)| (mb as &wgpu::Buffer, gm as &wgpu::Buffer)),
            self.sampler.as_ref().expect("sampler set in init()"),
            &self.dummy_texture,
            &self.blur_textures,
            &self.rand_textures,
            &dummy_view,
            &dummy_view,
            &dummy_view,
            self.texpack_texture_view.as_ref(),
            &self.name,
        );
        self.warp_bind_group = Some(warp_bg);
        self.composite_bind_group = Some(comp_bg);

        self.milkdrop_pipelines = Some(MilkDropPipelines::new(
            device,
            config.texture_format,
            &pipeline_layout,
            self.warp_wgsl_source
                .as_ref()
                .expect("warp_wgsl_source set in init()"),
            self.composite_wgsl_source
                .as_ref()
                .expect("composite_wgsl_source set in init()"),
            // `per_pixel_*` equations now route through the per-frame compute
            // warp field; skip compiling the unused legacy fragment pipeline.
            None,
        ));

        self.generate_composite_grid_mesh(device, config);

        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.init_blur(device, config, &pipeline_layout);
        }));
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.init_rand_textures(device);
        }));

        let mut graph = RenderGraph::new();
        if let Some(mp) = self.milkdrop_pipelines.take() {
            // Note: `per_pixel_*` equations now route through the 32x24
            // per-vertex warp field in the per-frame compute pass (MilkDrop2 /
            // projectM parity). The legacy `per_pixel_pipeline` fragment pass
            // raced on `q_vars[0..40]` and discarded its output, so we do not
            // schedule it.
            let _ = mp.per_pixel_pipeline;

            let warp_node = RenderGraphNode {
                name: "Warp Pass".to_string(),
                pipeline: Some(mp.warp_pipeline),
                bind_group: None,
                output: Some("feedback".to_string()),
                inputs: vec![NodeInput::Feedback("feedback".to_string())],
                load_op: PassLoadOp::Clear(wgpu::Color::BLACK),
                draw_call: Box::new(MilkDropWarpDraw {
                    vertex_buffer: self
                        .vertex_buffer
                        .as_ref()
                        .expect("vertex_buffer set in init()")
                        .clone(),
                    vertex_count: Arc::clone(&self.milkdrop_warp_vertex_count),
                }),
            };

            let decay_node = RenderGraphNode {
                name: "Decay Pass".to_string(),
                pipeline: Some(mp.decay_pipeline),
                bind_group: None,
                output: Some("feedback".to_string()),
                inputs: vec![NodeInput::Texture("feedback".to_string())],
                load_op: PassLoadOp::Load,
                draw_call: Box::new(MilkDropDecayDraw {
                    decay_factor: Arc::clone(&self.milkdrop_decay_factor),
                }),
            };

            // MilkDrop2/projectM parity: Video Echo is a display-only composite
            // blend on the final output target, NEVER written back into the
            // feedback buffer (where `fVideoEchoAlpha = 1.0` would erase Warp).
            let echo_node = RenderGraphNode {
                name: "Video Echo Pass".to_string(),
                pipeline: Some(mp.video_echo_pipeline),
                bind_group: None,
                output: None,
                inputs: vec![NodeInput::Texture("feedback".to_string())],
                load_op: PassLoadOp::Load,
                draw_call: Box::new(MilkDropVideoEchoDraw),
            };

            let geom_node = RenderGraphNode {
                name: "Geometry Pass".to_string(),
                pipeline: None,
                bind_group: None,
                output: Some("feedback".to_string()),
                inputs: vec![NodeInput::Texture("feedback".to_string())],
                load_op: PassLoadOp::Load,
                draw_call: Box::new(MilkDropGeometryDraw {
                    geom_draw_calls: Arc::clone(&self.milkdrop_geom_draw_calls),
                    geom_pipelines: self
                        .geom_pipelines
                        .as_ref()
                        .expect("geom_pipelines set in init()")
                        .clone(),
                    geom_vertex_buffer: self
                        .geom_vertex_buffer
                        .as_ref()
                        .expect("geom_vertex_buffer set in init()")
                        .clone(),
                    geom_tex_bind_group: self.geom_tex_bind_group(),
                }),
            };

            let border_node = RenderGraphNode {
                name: "Border Pass".to_string(),
                pipeline: Some(mp.border_pipeline),
                bind_group: None,
                output: Some("feedback".to_string()),
                inputs: vec![],
                load_op: PassLoadOp::Load,
                draw_call: Box::new(MilkDropBorderDraw {
                    vertex_buffer: self
                        .border_vertex_buffer
                        .as_ref()
                        .expect("border_vertex_buffer set in init()")
                        .clone(),
                }),
            };

            let comp_node = RenderGraphNode {
                name: "Composite Pass".to_string(),
                pipeline: Some(mp.composite_pipeline),
                bind_group: None,
                output: None,
                inputs: vec![NodeInput::Texture("feedback".to_string())],
                load_op: PassLoadOp::Clear(wgpu::Color::BLACK),
                draw_call: Box::new(CompositeGridDraw {
                    vertex_buffer: self
                        .composite_vertex_buffer
                        .as_ref()
                        .expect("composite_vertex_buffer set in init()")
                        .clone(),
                    index_buffer: self
                        .composite_index_buffer
                        .as_ref()
                        .expect("composite_index_buffer set in init()")
                        .clone(),
                    index_count: self.composite_index_count,
                }),
            };

            graph.add_node(warp_node);
            // MilkDrop2/projectM parity: custom warp shaders manage their own
            // decay (`fDecay` / `decay` only applies to the default warp).
            if !self.has_custom_warp {
                graph.add_node(decay_node);
            }
            graph.add_node(geom_node);
            graph.add_node(border_node);
            graph.add_node(comp_node);
            if !self.has_custom_warp {
                graph.add_node(echo_node);
            }

            let _ = graph.compile(device, config);
        }
        self.render_graph = graph;
        self.bind_groups_dirty = true;
    }

    fn update(
        &mut self,
        queue: &wgpu::Queue,
        features: &AudioFeatures,
        time: f32,
        dt: f32,
        resolution: (u32, u32),
    ) {
        for swapped in self.render_graph.feedback_swapped.borrow_mut().values_mut() {
            *swapped = !*swapped;
        }

        // Phase 5: lazy upload of the texpack texture data (allocated in
        // init() without a queue). The view is already bound at BINDING_TEXPACK_TEXTURE
        // since init() — this just fills in the actual pixels. After upload,
        // the bind group will pick up the now-populated texture on the next
        // recreate_milkdrop_bind_groups() call (triggered by bind_textures()).
        if let Some(ref cache_key) = self.texpack_cache_key
            && self.texpack_texture_view.is_some()
        {
            crate::vis::texture_registry::TextureRegistry::upload_pending_shared(cache_key, queue);
        }

        if !self.noise_initialized {
            self.noise_initialized = true;
            let zero_data = vec![0u8; 4 * 2];
            if let Some(ref tex) = self.dummy_texture {
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &zero_data,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(8),
                        rows_per_image: Some(1),
                    },
                    wgpu::Extent3d {
                        width: 1,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
            }
            let should_upload_noise = {
                let mut guard = SHARED_NOISE_TEXTURES
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                match guard.as_mut() {
                    Some((_, _, uploaded)) if !*uploaded => {
                        *uploaded = true;
                        true
                    }
                    _ => false,
                }
            };
            if should_upload_noise && let Some(ref nt) = self.noise_textures {
                Self::write_static_noise_2d(queue, &nt.lq.0, 256, 256, 0x4E4F_4953_455F_4C51);
                Self::write_static_noise_2d(queue, &nt.mq.0, 256, 32, 0x4E4F_4953_455F_4D51);
                Self::write_static_noise_2d(queue, &nt.hq.0, 256, 8, 0x4E4F_4953_455F_4851);
                Self::write_static_noise_volume_atlas(
                    queue,
                    &nt.vol_hq.0,
                    32,
                    32,
                    0x4E4F_4953_455F_564C,
                );
            }
            let should_upload_rand = {
                let mut guard = SHARED_RAND_TEXTURES
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                match guard.as_mut() {
                    Some((_, _, uploaded)) if !*uploaded => {
                        *uploaded = true;
                        true
                    }
                    _ => false,
                }
            };
            if should_upload_rand {
                for (slot, entry) in self.rand_textures.iter().enumerate() {
                    if let Some((tex, _)) = entry {
                        Self::write_static_rand_texture(queue, tex, 64, slot as u64);
                    }
                }
            }
            if let Some((_, ref gm_buf)) = self.megabuf_buffers {
                let regs = self.math_engine.reg_init_values();
                queue.write_buffer(
                    gm_buf,
                    (l_viz::milkdrop_engine::nseel2::MEGABUF_SLOTS * 4) as u64,
                    bytemuck::cast_slice(&regs),
                );
            }
        }
        let _ = self.noise_update_counter;

        if let Some(ref hue_buf) = self.hue_buffer {
            let tf = time;
            // MilkDrop2 `hue_shader`: positive RGB channels normalized so the
            // brightest component is always 1.0 (never negative, never dims
            // `pow(hue_shader, N)` shaders to black).
            let r = 0.6 + 0.4 * (tf * 0.27 + 3.0).sin();
            let g = 0.6 + 0.4 * (tf * 0.13 + 0.8).sin();
            let b = 0.6 + 0.4 * (tf * 0.09 + 1.2).sin();
            let peak = r.max(g).max(b).max(1e-6);
            let hue = [r / peak, g / peak, b / peak, 1.0];
            queue.write_buffer(hue_buf, 0, bytemuck::cast_slice(&hue));
        }

        // Build this frame's uniforms BEFORE the CPU engine runs so it can
        // be seeded from the same rand_frame words the GPU modules will
        // dispatch with: the shared PCG (`nseel2::PcgRand`) then produces
        // bit-identical sequences on both paths.
        self.uniforms
            .update_with_milkdrop(features, time, dt, resolution, true);

        // Timeline (contract amendment): `frame` counts frames since the
        // preset started — the uniforms field doubles as the counter,
        // starting at 1 on the first update exactly like the CPU engine's.
        // `progress` ramps 0..1 over the preset duration, clamped.
        if self.preset_start_time.is_none() {
            self.preset_start_time = Some(time);
        }
        let elapsed = (time - self.preset_start_time.unwrap_or(time)).max(0.0);
        self.uniforms.progress = (elapsed / self.preset_duration_secs).clamp(0.0, 1.0);
        self.uniforms.frame = self.uniforms.frame.wrapping_add(1);

        let rand_frame_seed = ((self.uniforms.rand_frame[0].to_bits() as u64) << 32)
            | self.uniforms.rand_frame[1].to_bits() as u64;
        // Mirror the per-frame module's per-dispatch seeding, and feed the
        // engine the same progress value the modules read from uniforms.
        self.math_engine.reseed_rand(rand_frame_seed);
        self.math_engine.set_progress(self.uniforms.progress);

        self.math_engine
            .run_per_frame(&EngineAudio::from(features), time, dt, resolution);

        self.decay_factor = self
            .math_engine
            .get_param_float("fdecay", crate::config::get_milkdrop_default("fdecay"))
            as f32;
        let decay_blend = self.decay_factor;
        self.milkdrop_decay_factor
            .store(decay_blend.to_bits(), std::sync::atomic::Ordering::Relaxed);

        let ob_a = self
            .math_engine
            .get_param_float("ob_a", crate::config::get_milkdrop_default("ob_a"))
            as f32;
        let ib_a = self
            .math_engine
            .get_param_float("ib_a", crate::config::get_milkdrop_default("ib_a"))
            as f32;
        if ob_a > 0.001 || ib_a > 0.001 {
            let ob_size = self
                .math_engine
                .get_param_float("ob_size", crate::config::get_milkdrop_default("ob_size"))
                as f32;
            let ib_size = self
                .math_engine
                .get_param_float("ib_size", crate::config::get_milkdrop_default("ib_size"))
                as f32;
            let ob_r = self
                .math_engine
                .get_param_float("ob_r", crate::config::get_milkdrop_default("ob_r"))
                as f32;
            let ob_g = self
                .math_engine
                .get_param_float("ob_g", crate::config::get_milkdrop_default("ob_g"))
                as f32;
            let ob_b = self
                .math_engine
                .get_param_float("ob_b", crate::config::get_milkdrop_default("ob_b"))
                as f32;
            let ib_r = self
                .math_engine
                .get_param_float("ib_r", crate::config::get_milkdrop_default("ib_r"))
                as f32;
            let ib_g = self
                .math_engine
                .get_param_float("ib_g", crate::config::get_milkdrop_default("ib_g"))
                as f32;
            let ib_b = self
                .math_engine
                .get_param_float("ib_b", crate::config::get_milkdrop_default("ib_b"))
                as f32;

            let ob_outer = 1.0f32;
            let ob_inner = (1.0 - ob_size.clamp(0.0, 1.0)).max(0.0);
            let ib_outer = ob_inner;
            let ib_inner = (ib_outer - ib_size.clamp(0.0, 1.0)).max(0.0);

            let mut border_data = [0.0f32; 288];

            let outer_tris: [[[f32; 2]; 3]; 8] = [
                [
                    [ob_outer, ob_outer],
                    [ob_inner, ob_inner],
                    [ob_outer, -ob_outer],
                ],
                [
                    [ob_inner, ob_inner],
                    [ob_inner, -ob_inner],
                    [ob_outer, -ob_outer],
                ],
                [
                    [-ob_outer, ob_outer],
                    [ob_outer, ob_outer],
                    [-ob_inner, ob_inner],
                ],
                [
                    [ob_outer, ob_outer],
                    [ob_inner, ob_inner],
                    [-ob_inner, ob_inner],
                ],
                [
                    [-ob_outer, -ob_outer],
                    [-ob_inner, -ob_inner],
                    [-ob_outer, ob_outer],
                ],
                [
                    [-ob_inner, -ob_inner],
                    [-ob_inner, ob_inner],
                    [-ob_outer, ob_outer],
                ],
                [
                    [ob_outer, -ob_outer],
                    [ob_inner, -ob_inner],
                    [-ob_outer, -ob_outer],
                ],
                [
                    [ob_inner, -ob_inner],
                    [-ob_inner, -ob_inner],
                    [-ob_outer, -ob_outer],
                ],
            ];
            for (ti, tri) in outer_tris.iter().enumerate() {
                for (vi, v) in tri.iter().enumerate() {
                    let idx = (ti * 3 + vi) * 6;
                    border_data[idx] = v[0];
                    border_data[idx + 1] = v[1];
                    border_data[idx + 2] = ob_r;
                    border_data[idx + 3] = ob_g;
                    border_data[idx + 4] = ob_b;
                    border_data[idx + 5] = ob_a;
                }
            }

            let inner_tris: [[[f32; 2]; 3]; 8] = [
                [
                    [ib_outer, ib_outer],
                    [ib_inner, ib_inner],
                    [ib_outer, -ib_outer],
                ],
                [
                    [ib_inner, ib_inner],
                    [ib_inner, -ib_inner],
                    [ib_outer, -ib_outer],
                ],
                [
                    [-ib_outer, ib_outer],
                    [ib_outer, ib_outer],
                    [-ib_inner, ib_inner],
                ],
                [
                    [ib_outer, ib_outer],
                    [ib_inner, ib_inner],
                    [-ib_inner, ib_inner],
                ],
                [
                    [-ib_outer, -ib_outer],
                    [-ib_inner, -ib_inner],
                    [-ib_outer, ib_outer],
                ],
                [
                    [-ib_inner, -ib_inner],
                    [-ib_inner, ib_inner],
                    [-ib_outer, ib_outer],
                ],
                [
                    [ib_outer, -ib_outer],
                    [ib_inner, -ib_inner],
                    [-ib_outer, -ib_outer],
                ],
                [
                    [ib_inner, -ib_inner],
                    [-ib_inner, -ib_inner],
                    [-ib_outer, -ib_outer],
                ],
            ];
            for (ti, tri) in inner_tris.iter().enumerate() {
                for (vi, v) in tri.iter().enumerate() {
                    let idx = 144 + (ti * 3 + vi) * 6;
                    border_data[idx] = v[0];
                    border_data[idx + 1] = v[1];
                    border_data[idx + 2] = ib_r;
                    border_data[idx + 3] = ib_g;
                    border_data[idx + 4] = ib_b;
                    border_data[idx + 5] = ib_a;
                }
            }

            if let Some(ref b_buf) = self.border_vertex_buffer {
                queue.write_buffer(b_buf, 0, bytemuck::cast_slice(&border_data));
            }
            self.border_active = true;
        } else if self.border_active {
            if let Some(ref b_buf) = self.border_vertex_buffer {
                let empty = [0.0f32; 288];
                queue.write_buffer(b_buf, 0, bytemuck::cast_slice(&empty));
            }
            self.border_active = false;
        }

        let q_vals = self.math_engine.get_milkdrop_uniforms();
        if let Some(ref buf) = self.milkdrop_uniform_buffer {
            queue.write_buffer(buf, 0, bytemuck::cast_slice(&q_vals));
        }

        // Warp mesh: with the GPU per-frame module active, the per-vertex
        // pass already ran inside that dispatch (center-vertex warp-param
        // propagation into Q slots 32..40) and the mesh itself is a static
        // quad uploaded at init — skip both the CPU evaluation and the
        // redundant upload. Without the module the CPU engine stays
        // authoritative exactly as before.
        if self.per_frame_compute_pipeline.is_none() {
            let mesh = self.math_engine.generate_warp_mesh(32, 24);
            self.mesh_vertex_count = mesh.len() as u32;
            if let Some(ref v_buf) = self.vertex_buffer {
                queue.write_buffer(v_buf, 0, bytemuck::cast_slice(&mesh));
            }
        }

        let mut geom_verts = Vec::new();
        let mut engine_warp_field: Vec<f32> = Vec::new();
        self.geom_draw_calls.clear();
        self.geom_draw_sources.clear();
        let engine_audio = EngineAudio::from(features);

        // Full-P3 flip: when the GPU module covers every enabled generator
        // and no program mutates draw structure, skip CPU geometry
        // evaluation entirely — draw calls and plan are synthesized from
        // baked parameters + live context queries. Otherwise the CPU engine
        // stays authoritative and the kernel overwrites its ranges.
        let flip_possible = self.geometry_pipeline.is_some()
            && self.geometry_structure_static
            && self.geometry_custom_covered;
        let mut flipped = false;
        // Entry-count header first — build_geometry_plan's convention. The
        // kernel reads n_entries from plan[0]; without this, plan[0] += 1
        // mutates the first entry's slot and every kernel read shifts.
        let mut plan: Vec<u32> = vec![0];
        if flip_possible && self.projected_flip_vertex_count(resolution) <= MAX_GEOM_VERTICES as u64
        {
            let mut cursor = 0u32;
            for sh in &self.baked_shapes {
                let fill = sh.sides * 3;
                let strip = if sh.border { (sh.sides + 1) * 2 } else { 0 };
                let total = fill + strip + u32::from(sh.border && sh.thick) * strip;
                let fill_pipeline = match (sh.textured, sh.additive) {
                    (true, true) => "shape_fill_textured_additive",
                    (true, false) => "shape_fill_textured",
                    (false, true) => "shape_fill_additive",
                    (false, false) => "shape_fill",
                };
                let border_pipeline = if sh.additive {
                    "border_additive"
                } else {
                    "border"
                };
                for inst in 0..sh.num_inst {
                    let vertex_base = cursor;
                    plan.push(sh.slot);
                    plan.push(inst);
                    plan.push(vertex_base);
                    plan.push(total);
                    plan[0] += 1;
                    self.geom_draw_calls.push(DynamicDrawCall {
                        pipeline_type: fill_pipeline.to_string(),
                        vertex_offset: vertex_base,
                        vertex_count: fill,
                    });
                    let mut off = vertex_base + fill;
                    if sh.border {
                        self.geom_draw_calls.push(DynamicDrawCall {
                            pipeline_type: border_pipeline.to_string(),
                            vertex_offset: off,
                            vertex_count: strip,
                        });
                        off += strip;
                        if sh.thick {
                            self.geom_draw_calls.push(DynamicDrawCall {
                                pipeline_type: border_pipeline.to_string(),
                                vertex_offset: off,
                                vertex_count: strip,
                            });
                        }
                    }
                    cursor += total;
                }
            }
            for wv in &self.baked_waves {
                let pipeline = match (wv.dots, wv.additive) {
                    (true, true) => "point_additive",
                    (true, false) => "point",
                    (false, true) => "line_additive",
                    (false, false) => "line",
                };
                let count = wv.vertex_count();
                plan.push(4 + wv.slot);
                plan.push(0);
                plan.push(cursor);
                plan.push(count);
                plan[0] += 1;
                self.geom_draw_calls.push(DynamicDrawCall {
                    pipeline_type: pipeline.to_string(),
                    vertex_offset: cursor,
                    vertex_count: count,
                });
                if wv.thick && !wv.dots && count > 0 {
                    self.geom_draw_calls.push(DynamicDrawCall {
                        pipeline_type: pipeline.to_string(),
                        vertex_offset: cursor,
                        vertex_count: count,
                    });
                }
                cursor += count;
            }
            let mut fixed_calls = Vec::new();
            self.append_fixed_generator_geometry(
                &mut plan,
                Some(&mut fixed_calls),
                cursor,
                resolution,
            );
            self.geom_draw_calls.extend(fixed_calls);
            flipped = true;
        }

        if !flipped {
            // Mirror the geometry module's per-dispatch seeding so custom
            // wave/shape programs draw the same random values the GPU
            // kernel overwrites into these ranges.
            self.math_engine.reseed_rand(rand_frame_seed);
            self.math_engine.evaluate_custom_geometry_with_sources(
                &engine_audio,
                &mut geom_verts,
                &mut self.geom_draw_calls,
                &mut self.geom_draw_sources,
            );
            // CPU-built displacement field (present when the preset has a
            // per_vertex program): uploaded into the consts tail so the GPU
            // motion-vector kernel bilinearly samples the SAME field.
            engine_warp_field = self.math_engine.take_warp_field();

            if !geom_verts.is_empty() {
                if geom_verts.len() > MAX_GEOM_VERTICES {
                    geom_verts.truncate(MAX_GEOM_VERTICES);
                    for draw in &mut self.geom_draw_calls {
                        if draw.vertex_offset >= MAX_GEOM_VERTICES as u32 {
                            draw.vertex_count = 0;
                        } else if draw.vertex_offset + draw.vertex_count > MAX_GEOM_VERTICES as u32
                        {
                            draw.vertex_count = MAX_GEOM_VERTICES as u32 - draw.vertex_offset;
                        }
                    }
                }
                if let Some(ref g_buf) = self.geom_vertex_buffer {
                    queue.write_buffer(g_buf, 0, bytemuck::cast_slice(&geom_verts));
                }
            }
        }

        *self
            .milkdrop_geom_draw_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = self.geom_draw_calls.clone();
        self.milkdrop_warp_vertex_count
            .store(self.mesh_vertex_count, std::sync::atomic::Ordering::Relaxed);

        // Uniforms were updated at the top of update() (before engine
        // evaluation) so the CPU RNG could be seeded from rand_frame; only
        // the upload remains here.
        queue.write_buffer(
            self.uniform_buffer
                .as_ref()
                .expect("uniform_buffer set in init()"),
            0,
            cast_slice(&[self.uniforms]),
        );
        queue.write_buffer(
            self.storage_buffer
                .as_ref()
                .expect("storage_buffer set in init()"),
            0,
            bytemuck::cast_slice(&features.bins),
        );

        // P1 GPU per-frame pass + P3 geometry pass: run after the CPU
        // engine's writes on the queue timeline, submitted in dependency
        // order (per-frame Q → geometry vertices) inside one encoder.
        // Presets without per-frame equations still need the geometry pass
        // dispatched (otherwise flip mode skips CPU and never runs GPU).
        let has_per_frame_gpu =
            self.per_frame_compute_pipeline.is_some() && self.per_frame_bind_group.is_some();
        let has_geometry_gpu = self.geometry_pipeline.is_some()
            && self.geometry_bind_group.is_some()
            && self.geometry_buffers.is_some();
        if let Some(device) = self.device.as_ref()
            && (has_per_frame_gpu || has_geometry_gpu)
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&format!("{} GPU Compute", self.name)),
            });
            if let (Some(pipeline), Some(bind_group)) = (
                self.per_frame_compute_pipeline.as_ref(),
                self.per_frame_bind_group.as_ref(),
            ) {
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(&format!("{} Per-Frame Compute Pass", self.name)),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, Some(bind_group), &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }

            // P3 geometry pass: upload plan + consts + wave audio, then
            // dispatch. Dual mode: the kernel overwrites exactly the vertex
            // ranges the CPU wrote (same base offsets). Flip mode: the
            // kernel IS the source of every custom-geometry vertex.
            if let (Some(gp), Some(gbg), Some(gbufs)) = (
                self.geometry_pipeline.as_ref(),
                self.geometry_bind_group.as_ref(),
                self.geometry_buffers.as_ref(),
            ) {
                if !flipped {
                    let mut cpu_plan =
                        self.build_geometry_plan(&self.geom_draw_calls, &self.geom_draw_sources);
                    self.append_fixed_generator_geometry(
                        &mut cpu_plan,
                        None,
                        geom_verts.len() as u32,
                        resolution,
                    );
                    plan = cpu_plan;
                }
                if plan.len() > MAX_GEOM_PLAN_U32S {
                    let entries = (MAX_GEOM_PLAN_U32S - 1) / 4;
                    plan.truncate(1 + entries * 4);
                    plan[0] = entries as u32;
                }
                queue.write_buffer(&gbufs.plan, 0, bytemuck::cast_slice(&plan));

                // Custom-wave audio (binding 33): [bins_l][bins_r][wave_l][wave_r].
                let mut wave_data = [0.0f32; 2048];
                wave_data[..512].copy_from_slice(&engine_audio.milkdrop_bins_l);
                wave_data[512..1024].copy_from_slice(&engine_audio.milkdrop_bins_r);
                wave_data[1024..1536].copy_from_slice(&engine_audio.waveform_l);
                wave_data[1536..2048].copy_from_slice(&engine_audio.waveform_r);
                queue.write_buffer(&gbufs.wave_data, 0, bytemuck::cast_slice(&wave_data));

                let w = resolution.0.max(1) as f64;
                let h = resolution.1.max(1) as f64;
                let mut consts = [0.0f32; 1600];
                self.write_geometry_consts(&mut consts[..64], w, h, features);
                // Warp displacement field: dual mode uploads the CPU-built
                // field; flip mode keeps the per-frame module's GPU-computed
                // field (validity flag set, region NOT overwritten). Without
                // a per_vertex program the flag stays 0 and the kernel falls
                // back to the pointwise analytic flow.
                if !engine_warp_field.is_empty() {
                    consts[49] = 1.0;
                    consts[64..64 + engine_warp_field.len()].copy_from_slice(&engine_warp_field);
                    queue.write_buffer(
                        &gbufs.consts,
                        256,
                        bytemuck::cast_slice(&engine_warp_field),
                    );
                } else if flipped && self.per_frame_writes_warp_field {
                    consts[49] = 1.0;
                }
                queue.write_buffer(&gbufs.consts, 0, bytemuck::cast_slice(&consts));

                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some(&format!("{} Geometry Compute Pass", self.name)),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(gp);
                    pass.set_bind_group(0, Some(gbg), &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
            }
            queue.submit(std::iter::once(encoder.finish()));
        }
    }

    fn render(
        &self,
        _encoder: &mut wgpu::CommandEncoder,
        _target_view: &wgpu::TextureView,
        _intermediate_view: Option<&wgpu::TextureView>,
        _feedback_view: Option<&wgpu::TextureView>,
    ) {
    }

    fn bind_audio_texture(
        &mut self,
        device: &wgpu::Device,
        audio_view: &wgpu::TextureView,
        _audio_view_isf_fft: &wgpu::TextureView,
        _audio_view_isf_wave: &wgpu::TextureView,
    ) {
        self.bind_groups_dirty = true;
        // No fresh feedback view in this callback — the geometry texture
        // group keeps its previous view; bind_textures refreshes it.
        crate::vis::dynamic_effect::recreate_milkdrop_bind_groups(self, device, audio_view, None);
    }

    fn bind_textures(
        &mut self,
        device: &wgpu::Device,
        audio_view: &wgpu::TextureView,
        _audio_view_isf_fft: &wgpu::TextureView,
        _audio_view_isf_wave: &wgpu::TextureView,
        feedback_view: &wgpu::TextureView,
        _intermediate_view: &wgpu::TextureView,
    ) {
        crate::vis::dynamic_effect::recreate_milkdrop_bind_groups(
            self,
            device,
            audio_view,
            Some(feedback_view),
        );
        // The rebind path owns `bind_groups_dirty`: a cache miss rebuilds
        // both phase variants and clears the flag; a hit only reselects.
    }

    fn is_multi_pass(&self) -> bool {
        true
    }

    fn is_milkdrop(&self) -> bool {
        true
    }

    fn get_fft_attack_decay(&self) -> (f32, f32) {
        let attack = self.math_engine.get_param_float("fftattack", 0.15) as f32;
        let decay = self.math_engine.get_param_float("fftdecay", 0.15) as f32;
        (attack, decay)
    }

    fn render_graph(&self) -> Option<&RenderGraph> {
        Some(&self.render_graph)
    }

    fn render_blurs(&self, encoder: &mut wgpu::CommandEncoder, device: &wgpu::Device) {
        let pipeline = match self.blur_pipeline.as_ref() {
            Some(p) => p,
            None => return,
        };
        let _ = device; // only needed by the on-demand fallback builds below

        // Cached bind groups: blur1's source ping-pongs with the feedback
        // phase, blur2/blur3 sample fixed blur-chain textures. The cache is
        // populated by the rebind path (recreate_milkdrop_bind_groups);
        // the unwrap_or_else fallback covers any pre-rebind invocation.
        let swapped = *self
            .render_graph
            .feedback_swapped
            .borrow()
            .get("feedback")
            .unwrap_or(&false);

        // Blur1: source is the CURRENT frame's feedback texture (written by
        // Warp + Geometry + Border: swapped → v1, !swapped → v0).
        if let (Some((_, blur1_view)), Some((v0, v1))) = (
            self.blur_textures[0].as_ref(),
            self.render_graph.feedback_texture_views.get("feedback"),
        ) {
            let feedback_view = if swapped { v1 } else { v0 };
            let blur1_bg = self.blur_bg_variants[swapped as usize]
                .clone()
                .unwrap_or_else(|| self.build_blur_bind_group(device, feedback_view));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Blur1 Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: blur1_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &blur1_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Blur2: source is blur1 output
        if let (Some((_, blur2_view)), Some((_, blur1_view))) = (
            self.blur_textures[1].as_ref(),
            self.blur_textures[0].as_ref(),
        ) {
            let blur2_bg = self.blur_fixed_bgs[0]
                .clone()
                .unwrap_or_else(|| self.build_blur_bind_group(device, blur1_view));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Blur2 Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: blur2_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &blur2_bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // Blur3: source is blur2 output
        if let (Some((_, blur3_view)), Some((_, blur2_view))) = (
            self.blur_textures[2].as_ref(),
            self.blur_textures[1].as_ref(),
        ) {
            let blur3_bg = self.blur_fixed_bgs[1]
                .clone()
                .unwrap_or_else(|| self.build_blur_bind_group(device, blur2_view));
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Blur3 Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: blur3_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &blur3_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    fn seed_feedback_from(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        source: &wgpu::Texture,
    ) {
        let Some((tex_a, tex_b)) = self.render_graph.feedback_textures.get("feedback") else {
            return;
        };
        let mut copied = false;
        for dst in [tex_a, tex_b] {
            if source.width() == dst.width()
                && source.height() == dst.height()
                && source.format() == dst.format()
            {
                encoder.copy_texture_to_texture(
                    source.as_image_copy(),
                    dst.as_image_copy(),
                    dst.size(),
                );
                copied = true;
            }
        }
        if copied {
            // Pre-populate blur1/2/3 from the seeded feedback texture so even
            // frame-1 warp shaders reading GetBlur* see the seeded state.
            self.render_blurs(encoder, device);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn make_test_effect() -> MilkDropEffect {
        let empty: Vec<String> = vec![];
        let empty4: [Vec<String>; 4] = [vec![], vec![], vec![], vec![]];
        let me = MathEngine::new(
            &empty,
            &empty,
            &empty,
            &empty4,
            &empty4,
            &empty4,
            &empty4,
            &empty4,
            HashMap::new(),
        );
        MilkDropEffect::new("test", me, None, None, None, false)
    }

    #[test]
    fn test_milkdrop_effect_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<MilkDropEffect>();
    }

    #[test]
    fn test_blur_textures_default_empty() {
        let effect = make_test_effect();
        let blur = effect.blur_textures();
        assert_eq!(blur.len(), 3, "blur must have exactly 3 levels");
        for (i, entry) in blur.iter().enumerate() {
            assert!(
                entry.is_none(),
                "blur_textures[{i}] must be None before init()"
            );
        }
    }

    #[test]
    fn test_blur_pipeline_none_before_init() {
        let effect = make_test_effect();
        assert!(
            effect.blur_pipeline.is_none(),
            "blur_pipeline must be None before init()"
        );
    }

    #[test]
    fn test_blur_textures_accessor_matches_field() {
        let effect = make_test_effect();
        let accessor = effect.blur_textures();
        assert_eq!(accessor.len(), effect.blur_textures.len());
        assert!(std::ptr::eq(
            accessor.as_ptr(),
            effect.blur_textures.as_ptr()
        ));
    }

    #[test]
    fn test_rand_textures_default_count() {
        let effect = make_test_effect();
        assert_eq!(effect.rand_textures.len(), 16);
    }

    #[test]
    fn test_render_graph_accessible_before_init() {
        let effect = make_test_effect();
        assert!(effect.render_graph().nodes.is_empty());
    }

    #[test]
    fn test_is_multi_pass() {
        let effect = make_test_effect();
        let v: &dyn VisualEffect = &effect;
        assert!(v.is_multi_pass());
    }

    #[test]
    fn test_is_milkdrop() {
        let effect = make_test_effect();
        let v: &dyn VisualEffect = &effect;
        assert!(v.is_milkdrop());
    }

    #[test]
    fn test_blur_shader_kernel_weights_sum_to_one() {
        let weights: [f32; 25] = [
            0.003765, 0.015019, 0.023792, 0.015019, 0.003765, 0.015019, 0.059912, 0.094907,
            0.059912, 0.015019, 0.023792, 0.094907, 0.150342, 0.094907, 0.023792, 0.015019,
            0.059912, 0.094907, 0.059912, 0.015019, 0.003765, 0.015019, 0.023792, 0.015019,
            0.015019,
        ];
        let sum: f32 = weights.iter().sum();
        assert!(
            (sum - 1.0).abs() < 0.02,
            "blur kernel weights must sum to ~1.0, got {sum}"
        );
    }

    #[test]
    fn test_blur_kernel_offsets_are_5x5_grid() {
        let offsets: [[f32; 2]; 25] = [
            [-2.0, -2.0],
            [-1.0, -2.0],
            [0.0, -2.0],
            [1.0, -2.0],
            [2.0, -2.0],
            [-2.0, -1.0],
            [-1.0, -1.0],
            [0.0, -1.0],
            [1.0, -1.0],
            [2.0, -1.0],
            [-2.0, 0.0],
            [-1.0, 0.0],
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [-2.0, 1.0],
            [-1.0, 1.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, 1.0],
            [-2.0, 2.0],
            [-1.0, 2.0],
            [0.0, 2.0],
            [1.0, 2.0],
            [2.0, 2.0],
        ];
        assert_eq!(offsets.len(), 25);
        for row in 0..5 {
            for col in 0..5 {
                let idx = row * 5 + col;
                let expected_x = col as f32 - 2.0;
                let expected_y = row as f32 - 2.0;
                assert!(
                    (offsets[idx][0] - expected_x).abs() < f32::EPSILON
                        && (offsets[idx][1] - expected_y).abs() < f32::EPSILON,
                    "offset[{idx}] = {:?}, expected ({expected_x}, {expected_y})",
                    offsets[idx],
                );
            }
        }
    }

    #[test]
    fn test_blur_texture_sizes_follow_projectm_ladder() {
        // projectM AllocateTextures ladder: user levels ≈ 1/4, 1/8, 1/16
        // of main with 16×4 block rounding (lifted from t-viz; keep in sync).
        assert_eq!(
            crate::renderer::texture::projectm_blur_sizes(800, 600),
            [(192, 152), (96, 76), (48, 40)]
        );
        assert_eq!(
            crate::renderer::texture::projectm_blur_sizes(1024, 768),
            [(256, 192), (128, 96), (64, 48)]
        );
        assert_eq!(
            crate::renderer::texture::projectm_blur_sizes(480, 320),
            [(112, 80), (48, 40), (32, 20)]
        );
        assert_eq!(
            crate::renderer::texture::projectm_blur_sizes(120, 80),
            [(32, 20), (16, 16), (16, 16)]
        );
    }

    #[test]
    fn test_blur_chain_cascading_pattern() {
        let effect = make_test_effect();
        let blur = effect.blur_textures();
        assert_eq!(blur.len(), 3);
        assert!(blur[0].is_none());
        assert!(blur[1].is_none());
        assert!(blur[2].is_none());
    }

    // ── Device-backed tests: dual-phase bind group cache ────────────────

    /// Minimal warp/composite fragment source: enough for the pipelines and
    /// graph to build headlessly without any preset equations.
    const MINIMAL_FS_WGSL: &str = r#"
        @fragment
        fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
            return vec4<f32>(uv, 0.0, 1.0);
        }
    "#;

    fn test_device() -> Option<&'static (wgpu::Device, wgpu::Queue)> {
        static DEVICE: std::sync::OnceLock<Option<(wgpu::Device, wgpu::Queue)>> =
            std::sync::OnceLock::new();
        DEVICE
            .get_or_init(|| {
                let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::all(),
                    flags: wgpu::InstanceFlags::default(),
                    memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                    backend_options: wgpu::BackendOptions::default(),
                    display: None,
                });
                let adapter = pollster::block_on(
                    instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
                )
                .ok()?;
                pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
            })
            .as_ref()
    }

    fn device_effect() -> Option<(MilkDropEffect, &'static wgpu::Device, &'static wgpu::Queue)> {
        let (device, queue) = test_device()?;
        // A single process-global device mirrors production (one renderer
        // device), so the shared noise/rand statics behave identically and
        // no cross-instance resource handles can appear in parallel tests.
        let empty: Vec<String> = vec![];
        let empty4: [Vec<String>; 4] = [vec![], vec![], vec![], vec![]];
        let me = MathEngine::new(
            &empty,
            &empty,
            &empty,
            &empty4,
            &empty4,
            &empty4,
            &empty4,
            &empty4,
            HashMap::new(),
        );
        let mut effect = MilkDropEffect::new(
            "bg-cache-test",
            me,
            Some(MINIMAL_FS_WGSL.to_string()),
            Some(MINIMAL_FS_WGSL.to_string()),
            None,
            false,
        );
        let config = RenderConfig {
            width: 64,
            height: 48,
            grid_width: 32,
            grid_height: 24,
            texture_format: wgpu::TextureFormat::Bgra8UnormSrgb,
            transition_speed: crate::renderer::TransitionSpeed::Standard,
            grid_refresh_rate: 1,
            enable_profiling: false,
        };
        effect.init(device, &config);
        Some((effect, device, queue))
    }

    /// One texture per bind_textures slot, mirroring the stage's stable
    /// per-frame view handles (audio/fft/wave/feedback/intermediate).
    fn slot_views(device: &wgpu::Device) -> Vec<wgpu::TextureView> {
        (0..5)
            .map(|n| {
                device
                    .create_texture(&wgpu::TextureDescriptor {
                        label: Some(&format!("cache test slot {n}")),
                        size: wgpu::Extent3d {
                            width: 4,
                            height: 4,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                        view_formats: &[],
                    })
                    .create_view(&wgpu::TextureViewDescriptor::default())
            })
            .collect()
    }

    /// Simulate one stage frame: flip the graph's feedback phase (mirrors
    /// update()) then rebind (mirrors the stage's per-frame bind_textures).
    fn frame_bind(effect: &mut MilkDropEffect, device: &wgpu::Device, views: &[wgpu::TextureView]) {
        for swapped in effect
            .render_graph
            .feedback_swapped
            .borrow_mut()
            .values_mut()
        {
            *swapped = !*swapped;
        }
        effect.bind_textures(
            device, &views[0], &views[1], &views[2], &views[3], &views[4],
        );
    }

    #[test]
    fn bind_group_cache_rebuilt_once_per_dirty_epoch() {
        let Some((mut effect, device, _queue)) = device_effect() else {
            return;
        };
        let views = slot_views(device);

        // Frame 1: dirty from init() → full dual-phase rebuild.
        frame_bind(&mut effect, device, &views);
        assert_eq!(
            effect.bg_cache_rebuilds, 1,
            "first rebind must populate the cache"
        );
        assert_eq!(
            effect.node_bg_cache.len(),
            4,
            "expected cached variants for Warp / Video Echo / Border / Composite"
        );
        for entry in &effect.node_bg_cache {
            assert!(
                entry.variants[0].is_some(),
                "{}: phase-false variant missing",
                entry.node_name
            );
            assert!(
                entry.variants[1].is_some(),
                "{}: phase-true variant missing",
                entry.node_name
            );
        }

        // Frame 2: rebind with the flipped phase must NOT rebuild.
        frame_bind(&mut effect, device, &views);
        assert_eq!(
            effect.bg_cache_rebuilds, 1,
            "per-frame rebinds must select cached variants, not rebuild"
        );
        // And every bind-group-needing node got an assigned bind group.
        for node in &effect.render_graph.nodes {
            if node.name == "Decay Pass" || node.name == "Geometry Pass" {
                continue;
            }
            assert!(
                node.bind_group.is_some(),
                "{}: bind group missing after rebind",
                node.name
            );
        }

        // Forcing dirty (e.g. bind_audio_texture) must rebuild exactly once.
        effect.bind_groups_dirty = true;
        frame_bind(&mut effect, device, &views);
        assert_eq!(
            effect.bg_cache_rebuilds, 2,
            "dirty epoch must rebuild the cache"
        );
    }

    #[test]
    fn blur_bind_groups_cached_per_phase() {
        let Some((mut effect, device, _queue)) = device_effect() else {
            return;
        };
        let views = slot_views(device);

        frame_bind(&mut effect, device, &views);
        assert!(
            effect.blur_bg_variants[0].is_some() && effect.blur_bg_variants[1].is_some(),
            "blur1 needs both feedback-phase variants"
        );
        assert!(
            effect.blur_fixed_bgs[0].is_some() && effect.blur_fixed_bgs[1].is_some(),
            "blur2/blur3 sources are phase-independent and must be cached once"
        );

        // Rebinding without dirty must not invalidate the blur cache.
        frame_bind(&mut effect, device, &views);
        assert!(effect.blur_bg_variants[0].is_some() && effect.blur_fixed_bgs[0].is_some());
    }

    #[test]
    fn geometry_vertex_buffer_matches_grid_capacity() {
        let Some((effect, _device, _queue)) = device_effect() else {
            return;
        };
        let buf = effect
            .geom_vertex_buffer
            .as_ref()
            .expect("CPU-path geometry vertex buffer set in init()");
        // GeometryVertex = pos(2) + color(4) + uv(2) = 8 floats.
        assert_eq!(
            buf.size(),
            (MAX_GEOM_VERTICES * std::mem::size_of::<GeometryVertex>()) as u64,
            "geometry vertex buffer must hold the full MAX_GEOM_VERTICES stream"
        );
        assert!(buf.usage().contains(wgpu::BufferUsages::VERTEX));
    }

    #[test]
    fn seed_feedback_from_populates_feedback_textures() {
        let Some((mut effect, device, queue)) = device_effect() else {
            return;
        };
        let views = slot_views(device);
        frame_bind(&mut effect, device, &views);

        let (tex_a, _tex_b) = effect
            .render_graph
            .feedback_textures
            .get("feedback")
            .expect("feedback ping-pong textures allocated");
        let w = tex_a.width();
        let h = tex_a.height();
        let fmt = tex_a.format();

        // Build a bright source texture matching feedback size/format.
        let src = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Seed Source Test Texture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let pixels = vec![180u8; (w * h * 4) as usize];
        queue.write_texture(
            src.as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * w),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        // Also test mismatched size source (must no-op cleanly).
        let mismatched = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Mismatched Seed Source"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: fmt,
            usage: wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Seed Feedback Test Encoder"),
        });
        effect.seed_feedback_from(&mut encoder, device, &mismatched);
        effect.seed_feedback_from(&mut encoder, device, &src);

        // Read back tex_a to confirm seeded pixels landed.
        let (_, padded_bpr) = crate::renderer::texture::padded_bytes_per_row(w, 4);
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Seed Readback Buffer"),
            size: (padded_bpr * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let (tex_a, _) = effect
            .render_graph
            .feedback_textures
            .get("feedback")
            .unwrap();
        encoder.copy_texture_to_buffer(
            tex_a.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        assert_eq!(
            data[0], 180,
            "seeded feedback texture must carry source pixel data"
        );
    }
}
