use std::fs;
use std::path::{Path, PathBuf};

use super::{Diagnostic, ShaderFormat, ShaderSource};

pub use crate::renderer::RenderConfig;

fn read_shader_source_from_zip(zip_path: &Path) -> Result<ShaderSource, String> {
    let (_entry_name, content, format) = super::zip_loader::read_shader_from_zip(zip_path)?;

    let mut name = zip_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    if format == ShaderFormat::GlslShaderToy {
        #[derive(serde::Deserialize)]
        struct ShaderToyJson {
            #[serde(default)]
            info: Option<ShaderToyJsonInfo>,
            renderpass: Vec<super::shadertoy::ShaderToyPass>,
        }

        #[derive(serde::Deserialize)]
        struct ShaderToyJsonInfo {
            #[serde(default)]
            name: Option<String>,
        }

        let json_data: ShaderToyJson = serde_json::from_str(&content).map_err(|e| {
            format!(
                "Failed to parse ShaderToy JSON in {}: {}",
                zip_path.display(),
                e
            )
        })?;

        if let Some(json_name) = json_data.info.as_ref().and_then(|i| i.name.as_ref())
            && !json_name.is_empty()
        {
            name = json_name.clone();
        }

        let image_pass = json_data
            .renderpass
            .iter()
            .find(|p| p.type_ == "image")
            .ok_or_else(|| {
                format!(
                    "No 'image' pass found in ShaderToy JSON: {}",
                    zip_path.display()
                )
            })?;

        let common_pass = json_data.renderpass.iter().find(|p| p.type_ == "common");
        let common_code = common_pass.map(|p| p.code.as_str()).unwrap_or("");

        let final_source = if common_code.is_empty() {
            image_pass.code.clone()
        } else {
            format!("{}\n{}", common_code, image_pass.code)
        };

        let mut audio_channel = 0;
        let mut found_audio = false;
        for input in &image_pass.inputs {
            if input.type_ == "music" || input.type_ == "musicstream" || input.type_ == "mic" {
                audio_channel = input.channel;
                found_audio = true;
                break;
            }
        }
        if !found_audio {
            for input in &image_pass.inputs {
                if input.type_ == "buffer" {
                    audio_channel = input.channel;
                    break;
                }
            }
        }

        let shadertoy_metadata = Some(super::ShaderToyMetadata {
            audio_channel,
            passes: json_data.renderpass,
        });

        let hash = {
            use std::hash::{Hash, Hasher};
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            content.hash(&mut hasher);
            final_source.hash(&mut hasher);
            if let Ok(json_str) = serde_json::to_string(&shadertoy_metadata) {
                json_str.hash(&mut hasher);
            }
            hasher.finish()
        };

        return Ok(ShaderSource {
            path: zip_path.to_path_buf(),
            name,
            source: content,
            format: ShaderFormat::GlslShaderToy,
            isf_metadata: None,
            shadertoy_metadata,
            hash,
            cached_wgsl: None,
            cached_warp_wgsl: None,
            cached_comp_wgsl: None,
            cached_per_pixel_wgsl: None,
            cached_geometry_wgsl: None,
            cached_geometry_state_slots: 0,
            cached_geometry_state_init: Vec::new(),
            cached_geometry_structure_static: true,
            cached_geometry_custom_covered: true,
            cached_per_frame_wgsl: None,
            cached_per_frame_state: Vec::new(),
        });
    }

    let isf_metadata = match super::isf::extract_isf_block(&content) {
        Some(json_str) => match super::isf::deserialize_isf(&json_str) {
            Ok(metadata) => Some(metadata),
            Err(e) => {
                return Err(format!(
                    "ISF metadata deserialization error in {}: {}",
                    zip_path.display(),
                    e
                ));
            }
        },
        None => None,
    };

    let detected_format = if isf_metadata.is_some() {
        ShaderFormat::GlslGeneric
    } else {
        format
    };

    let hash = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        content.hash(&mut hasher);
        if let Some(ref isf_meta) = isf_metadata
            && let Ok(json_str) = serde_json::to_string(isf_meta)
        {
            json_str.hash(&mut hasher);
        }
        hasher.finish()
    };

    Ok(ShaderSource {
        path: zip_path.to_path_buf(),
        name,
        source: content,
        format: detected_format,
        isf_metadata,
        shadertoy_metadata: None,
        hash,
        cached_wgsl: None,
        cached_warp_wgsl: None,
        cached_comp_wgsl: None,
        cached_per_pixel_wgsl: None,
        cached_per_frame_wgsl: None,
        cached_per_frame_state: Vec::new(),
        cached_geometry_wgsl: None,
        cached_geometry_state_slots: 0,
        cached_geometry_state_init: Vec::new(),
        cached_geometry_structure_static: true,
        cached_geometry_custom_covered: true,
    })
}

pub fn detect_format(path: &Path, content: &str) -> ShaderFormat {
    match path.extension().and_then(|e| e.to_str()) {
        Some("wgsl") => ShaderFormat::Wgsl,
        Some("fs") => {
            if content.contains("mainImage") {
                ShaderFormat::GlslShaderToy
            } else {
                ShaderFormat::GlslGeneric
            }
        }
        Some("json") => {
            if content.contains("\"renderpass\"")
                && content.contains("\"code\"")
                && content.contains("mainImage")
            {
                ShaderFormat::GlslShaderToy
            } else {
                ShaderFormat::Unknown
            }
        }
        Some("milk") => ShaderFormat::MilkDrop,
        _ => ShaderFormat::Unknown,
    }
}

pub fn read_shader_source(path: &Path) -> Result<ShaderSource, String> {
    let extension = path.extension().and_then(|e| e.to_str());

    if extension == Some("zip") {
        return read_shader_source_from_zip(path);
    }

    let mut name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let bytes = fs::read(path).map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
    let raw_content = String::from_utf8_lossy(&bytes).into_owned();

    let mut isf_metadata = None;
    let mut shadertoy_metadata = None;
    let mut final_source;
    let format;

    if extension == Some("json") {
        #[derive(serde::Deserialize)]
        struct Info {
            #[serde(default)]
            name: Option<String>,
        }

        #[derive(serde::Deserialize)]
        struct ShaderToyJson {
            #[serde(default)]
            info: Option<Info>,
            renderpass: Vec<super::shadertoy::ShaderToyPass>,
        }

        let json_data: ShaderToyJson = serde_json::from_str(&raw_content).map_err(|e| {
            format!(
                "Failed to parse ShaderToy JSON in {}: {}",
                path.display(),
                e
            )
        })?;

        if let Some(json_name) = json_data.info.as_ref().and_then(|i| i.name.as_ref())
            && !json_name.is_empty()
        {
            name = json_name.clone();
        }

        let image_pass = json_data
            .renderpass
            .iter()
            .find(|p| p.type_ == "image")
            .ok_or_else(|| {
                format!(
                    "No 'image' pass found in ShaderToy JSON: {}",
                    path.display()
                )
            })?;

        final_source = raw_content.clone();

        let mut audio_channel = 0;
        let mut found_audio = false;

        for input in &image_pass.inputs {
            if input.type_ == "music" || input.type_ == "musicstream" || input.type_ == "mic" {
                audio_channel = input.channel;
                found_audio = true;
                break;
            }
        }

        if !found_audio {
            for input in &image_pass.inputs {
                if input.type_ == "buffer" {
                    audio_channel = input.channel;
                    break;
                }
            }
        }

        format = ShaderFormat::GlslShaderToy;
        shadertoy_metadata = Some(super::ShaderToyMetadata {
            audio_channel,
            passes: json_data.renderpass,
        });
    } else {
        format = detect_format(path, &raw_content);
        final_source = raw_content.clone();

        if format == ShaderFormat::GlslShaderToy {
            let json_path = path.with_extension("json");
            let mut passes = Vec::new();
            let mut audio_channel = 0;
            if json_path.exists()
                && let Ok(json_content) = fs::read_to_string(&json_path)
            {
                #[derive(serde::Deserialize)]
                struct ShaderToyJson {
                    renderpass: Vec<super::shadertoy::ShaderToyPass>,
                }

                if let Ok(json_data) = serde_json::from_str::<ShaderToyJson>(&json_content) {
                    passes = json_data.renderpass;
                    let common_pass = passes.iter().find(|p| p.type_ == "common");
                    if let Some(common) = common_pass {
                        final_source = format!("{}\n{}", common.code, final_source);
                    }

                    if let Some(image_pass) = passes.iter().find(|p| p.type_ == "image") {
                        let mut found_audio = false;
                        for input in &image_pass.inputs {
                            if input.type_ == "music"
                                || input.type_ == "musicstream"
                                || input.type_ == "mic"
                            {
                                audio_channel = input.channel;
                                found_audio = true;
                                break;
                            }
                        }

                        if !found_audio {
                            for input in &image_pass.inputs {
                                if input.type_ == "buffer" {
                                    audio_channel = input.channel;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            if passes.is_empty() {
                let mut inputs = Vec::new();
                let ichannels = super::transpile::detect_ichannel_references(&final_source);
                for ch in ichannels {
                    let type_ = if ch == 0 {
                        "music".to_string()
                    } else {
                        "texture".to_string()
                    };
                    inputs.push(super::shadertoy::ShaderToyInput {
                        channel: ch,
                        type_,
                        id: None,
                        filepath: None,
                        sampler: None,
                    });
                }
                passes.push(super::shadertoy::ShaderToyPass {
                    name: "Image".to_string(),
                    type_: "image".to_string(),
                    code: final_source.clone(),
                    inputs,
                    wgsl: None,
                });
            } else {
                // Update image pass's code with the actual glsl file contents (which might be hot-reloaded)
                if let Some(image_pass) = passes.iter_mut().find(|p| p.type_ == "image") {
                    image_pass.code = final_source.clone();
                }
            }

            shadertoy_metadata = Some(super::ShaderToyMetadata {
                audio_channel,
                passes,
            });
        }

        isf_metadata = match super::isf::extract_isf_block(&final_source) {
            Some(json_str) => match super::isf::deserialize_isf(&json_str) {
                Ok(metadata) => Some(metadata),
                Err(e) => {
                    return Err(format!(
                        "ISF metadata deserialization error in {}: {}",
                        path.display(),
                        e
                    ));
                }
            },
            None => None,
        };
    }

    let hash = {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        raw_content.hash(&mut hasher);
        final_source.hash(&mut hasher);
        if let Some(ref st_meta) = shadertoy_metadata
            && let Ok(json_str) = serde_json::to_string(st_meta)
        {
            json_str.hash(&mut hasher);
        }
        if let Some(ref isf_meta) = isf_metadata
            && let Ok(json_str) = serde_json::to_string(isf_meta)
        {
            json_str.hash(&mut hasher);
        }
        hasher.finish()
    };

    Ok(ShaderSource {
        path: path.to_path_buf(),
        name,
        source: final_source,
        format,
        isf_metadata,
        shadertoy_metadata,
        hash,
        cached_wgsl: None,
        cached_warp_wgsl: None,
        cached_comp_wgsl: None,
        cached_per_pixel_wgsl: None,
        cached_per_frame_wgsl: None,
        cached_per_frame_state: Vec::new(),
        cached_geometry_wgsl: None,
        cached_geometry_state_slots: 0,
        cached_geometry_state_init: Vec::new(),
        cached_geometry_structure_static: true,
        cached_geometry_custom_covered: true,
    })
}

type PerFrameModule = (String, Vec<f32>);
/// P3 geometry compute module (lifted from t-viz: same shape).
pub(crate) struct MilkdropGeometryModule {
    pub wgsl: String,
    pub state_slots: u32,
    pub structure_static: bool,
    pub custom_covered: bool,
    /// Buffer-indexed state variable layout for seeding the GPU state
    /// buffer from engine init snapshots (see `resolve_geometry_state_init`).
    pub state_layout: Vec<l_viz::GeomStateEntry>,
}

/// Composes the P1 per-frame(+vertex) and P3 geometry compute modules for a
/// parsed MilkDrop preset. Shared by fresh loads and cached-WGSL reloads so
/// registry/prefetch reuse keeps both compute pipelines.
///
/// The per-frame module is composed via
/// `render_milkdrop_per_frame_wgsl_with_init`: the init program runs once
/// here and its q1..q32 results are baked as the module's every-frame reset
/// values (MilkDrop2 Q semantics — see RENDER-CONTRACT 2.1).
fn generate_milkdrop_compute_modules(
    preset: &super::milkdrop::MilkDropPreset,
    params: &std::collections::HashMap<String, f32>,
) -> (Option<PerFrameModule>, Option<MilkdropGeometryModule>) {
    // P3: geometry compute module for custom shapes + custom waves. Wave
    // audio (binding 33) is uploaded per frame from the FFT snapshot when
    // the module is active.
    let mut geometry = None;
    {
        let mut shape_programs: [Option<String>; 4] = [None, None, None, None];
        for (i, eqs) in preset.custom_shape_per_frame_eqs.iter().enumerate() {
            if !eqs.is_empty() {
                shape_programs[i] = Some(eqs.join("\n"));
            }
        }
        let mut wave_programs: [Option<l_viz::WavePrograms>; 4] = Default::default();
        for (i, slot) in wave_programs.iter_mut().enumerate() {
            let pf = preset.custom_wave_per_frame_eqs[i].join("\n");
            let pp = preset.custom_wave_per_point_eqs[i].join("\n");
            if !pf.is_empty() || !pp.is_empty() {
                *slot = Some(l_viz::WavePrograms {
                    per_frame: pf,
                    per_point: pp,
                });
            }
        }
        match l_viz::render_milkdrop_geometry_wgsl(&shape_programs, &wave_programs, params) {
            Ok(info) if !info.wgsl.is_empty() => {
                // Fixed-generator consts (builtin wave + motion vectors) are
                // uploaded post-per-frame from the CPU context (geom_consts
                // [16..49)). A per-frame write to any of them never reaches
                // that upload in flip mode — the CPU context is skipped — so
                // such presets stay dual-path, where the live upload handles
                // the computed values. `fshader` (geom_consts[39]) was the
                // first known member; wave color/position/flag cycling and
                // mv_* motion/color are the common cases (e.g. per-frame
                // wave_r/g/b color sweeps rendering baked-white lines).
                const FLIP_BREAKING_PER_FRAME_WRITES: &[&str] = &[
                    "fshader",
                    "wave_r",
                    "wave_g",
                    "wave_b",
                    "wave_a",
                    "wave_x",
                    "wave_y",
                    "wave_mystery",
                    "wave_usedots",
                    "wave_thick",
                    "wave_additive",
                    "wave_brighten",
                    "modwavealphastart",
                    "modwavealphaend",
                    "mv_x",
                    "mv_y",
                    "mv_l",
                    "mv_r",
                    "mv_g",
                    "mv_b",
                    "mv_a",
                    "mv_dx",
                    "mv_dy",
                ];
                let mut structure_static = info.structure_static;
                if !preset.per_frame_eqs.is_empty()
                    && l_viz::program_assigns_any(
                        &preset.per_frame_eqs.join("\n"),
                        FLIP_BREAKING_PER_FRAME_WRITES,
                    )
                {
                    structure_static = false;
                }
                geometry = Some(MilkdropGeometryModule {
                    wgsl: info.wgsl,
                    state_slots: info.state_slots,
                    structure_static,
                    custom_covered: info.custom_generators_covered,
                    state_layout: info.state_layout,
                });
            }
            Ok(_) => {}
            Err(e) => tracing::warn!("geometry compute WGSL emission failed: {e}"),
        }
    }

    // P1: per-frame equations (+ folded per-vertex block) as one dispatch.
    // The composition also derives the persistent user-state region
    // (binding 34) so non-standard variables carry across frames like the
    // CPU engine's context scope.
    let mut per_frame = None;
    if !preset.per_frame_eqs.is_empty() || !preset.per_vertex_eqs.is_empty() {
        let per_vertex_src = if preset.per_vertex_eqs.is_empty() {
            None
        } else {
            Some(preset.per_vertex_eqs.join("\n"))
        };
        match l_viz::compose_milkdrop_per_frame_module(
            &preset.per_frame_eqs.join("\n"),
            Some(preset.per_frame_init_eqs.join("\n")).as_deref(),
            params,
            per_vertex_src.as_deref(),
        ) {
            Ok(m) if !m.wgsl.is_empty() => per_frame = Some((m.wgsl, m.state_init)),
            Ok(_) => {}
            Err(e) => tracing::warn!("per-frame compute WGSL emission failed: {e}"),
        }
    }

    (per_frame, geometry)
}

/// Seed values for the geometry state buffer (binding 32) in buffer order:
/// engine `*_init` snapshots per the module's state layout, with
/// main-context-then-zero fallback — mirroring the CPU engine's
/// chained-read rule (init scope, then shared inputs, then zero). The
/// engine must be fresh (no frames run) so its main context still holds
/// the post-`per_frame_init` values; init snapshots themselves are
/// immutable after construction.
///
/// `pub` for test/harness use (mirrors t-viz).
pub fn resolve_geometry_state_init(
    engine: &super::MathEngine,
    layout: &[l_viz::GeomStateEntry],
    state_slots: u32,
) -> Vec<f32> {
    let mut init = vec![0.0f32; state_slots as usize];
    if layout.is_empty() {
        return init;
    }
    let ctx = engine.context_scope();
    for e in layout {
        let v = match e.origin {
            l_viz::GeomStateOrigin::Shape(s) => engine.shape_init_value(s as usize, &e.var),
            l_viz::GeomStateOrigin::Wave(w) => engine.wave_init_value(w as usize, &e.var),
        }
        .or_else(|| ctx.get_opt(e.var.as_str()))
        .unwrap_or(0.0);
        if let Some(slot) = init.get_mut(e.index as usize) {
            *slot = v as f32;
        }
    }
    init
}

/// CPU-only preparation pass for background prefetch: parses and transpiles
/// `shader_source` into its cached WGSL fields without touching `wgpu::Device`.
/// Keeping GPU pipeline creation strictly on the main render thread prevents
/// cross-thread Mesa/Vulkan deadlocks during preset transitions.
pub fn prepare_shader_source(shader_source: &mut ShaderSource) -> Result<(), String> {
    build_dynamic_effect(shader_source).map(|_| ())
}

/// Load a shader as a DynamicEffect, handling all format variants.
///
/// Returns `Ok(DynamicEffect)` if the shader compiled successfully,
/// or `Err(String)` with an error description.
/// Used by both initial loading and hot-reload.
pub fn load_shader_as_effect(
    shader_source: &mut ShaderSource,
    device: &wgpu::Device,
    config: &RenderConfig,
) -> Result<crate::vis::dynamic_effect::DynamicEffect, String> {
    let mut effect = build_dynamic_effect(shader_source)?;
    let init_ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        use crate::vis::effect_trait::VisualEffect;
        effect.init(device, config);
    }))
    .is_ok();
    if init_ok {
        Ok(effect)
    } else {
        Err(format!("Failed to init effect '{}'", shader_source.name))
    }
}

fn build_dynamic_effect(
    shader_source: &mut ShaderSource,
) -> Result<crate::vis::dynamic_effect::DynamicEffect, String> {
    let mut math_engine = None;
    let mut warp_wgsl = None;
    let mut comp_wgsl = None;
    let mut per_pixel_wgsl = None;
    let mut per_frame_compute_wgsl = None;
    let mut geometry_wgsl: Option<(String, u32)> = None;
    let mut geometry_layout: Vec<l_viz::GeomStateEntry> = Vec::new();
    let mut isf_metadata = shader_source.isf_metadata.clone();
    let mut shadertoy_metadata = shader_source.shadertoy_metadata.clone();
    if isf_metadata.is_some() {
        shadertoy_metadata = None;
    }
    let mut has_custom_warp = false;
    let mut texpack_texture: Option<String> = None;

    let wgsl_source: String = if let Some(ref cached) = shader_source.cached_wgsl {
        if shader_source.format == ShaderFormat::MilkDrop {
            warp_wgsl = shader_source.cached_warp_wgsl.clone();
            comp_wgsl = shader_source.cached_comp_wgsl.clone();
            per_pixel_wgsl = shader_source.cached_per_pixel_wgsl.clone();

            let preset = super::milkdrop::parse_milk_file(&shader_source.path)
                .map_err(|e| format!("Failed to parse .milk file: {}", e))?;
            has_custom_warp = preset.warp_shader.is_some();
            texpack_texture = super::milkdrop::detect_texpack_texture(&preset);

            let mut params = preset.params.clone();
            for (k, v) in &preset.q_vars {
                params.insert(k.clone(), *v);
            }

            // Reuse compute modules already transpiled during background
            // prefetch; only regenerate if a caller populated `cached_wgsl`
            // without them (e.g. legacy hot-reload hash-match path).
            if shader_source.cached_per_frame_wgsl.is_some()
                || shader_source.cached_geometry_wgsl.is_some()
            {
                per_frame_compute_wgsl = shader_source.cached_per_frame_wgsl.clone();
                geometry_wgsl = shader_source
                    .cached_geometry_wgsl
                    .clone()
                    .map(|w| (w, shader_source.cached_geometry_state_slots));
            } else {
                let (pf_module, geo_wgsl) = generate_milkdrop_compute_modules(&preset, &params);
                if let Some((w, state)) = &pf_module {
                    shader_source.cached_per_frame_wgsl = Some(w.clone());
                    shader_source.cached_per_frame_state = state.clone();
                }
                per_frame_compute_wgsl = pf_module.map(|(w, _)| w);
                if let Some(m) = &geo_wgsl {
                    shader_source.cached_geometry_wgsl = Some(m.wgsl.clone());
                    shader_source.cached_geometry_state_slots = m.state_slots;
                    shader_source.cached_geometry_structure_static = m.structure_static;
                    shader_source.cached_geometry_custom_covered = m.custom_covered;
                    geometry_wgsl = Some((m.wgsl.clone(), m.state_slots));
                    geometry_layout = m.state_layout.clone();
                }
            }

            let engine = super::MathEngine::new(
                &preset.per_frame_init_eqs,
                &preset.per_frame_eqs,
                &preset.per_vertex_eqs,
                &preset.custom_wave_init_eqs,
                &preset.custom_wave_per_frame_eqs,
                &preset.custom_wave_per_point_eqs,
                &preset.custom_shape_init_eqs,
                &preset.custom_shape_per_frame_eqs,
                params,
            );
            if !geometry_layout.is_empty() {
                shader_source.cached_geometry_state_init = resolve_geometry_state_init(
                    &engine,
                    &geometry_layout,
                    shader_source.cached_geometry_state_slots,
                );
            }
            math_engine = Some(engine);
        }
        cached.clone()
    } else {
        let wgsl = match shader_source.format {
            ShaderFormat::Wgsl => shader_source.source.clone(),
            ShaderFormat::GlslShaderToy | ShaderFormat::GlslGeneric => {
                let is_isf = isf_metadata.is_some();
                if is_isf {
                    let (wgsl, pass_wgsls) =
                        super::isf::transpile_isf_passes(&shader_source.source)
                            .map_err(|e| format!("ISF WGSL-IN conversion error: {e}"))?;
                    if let Some(ref mut m) = isf_metadata {
                        if !pass_wgsls.is_empty() && pass_wgsls.len() == m.passes.len() {
                            for (pass, w) in m.passes.iter_mut().zip(pass_wgsls) {
                                pass.wgsl = Some(w);
                            }
                        } else {
                            m.passes = Vec::new();
                        }
                    }
                    shader_source.isf_metadata = isf_metadata.clone();
                    wgsl
                } else if let Some(ref mut st_meta) = shadertoy_metadata {
                    let outcome = l_viz::transpile_shadertoy(&shader_source.source)
                        .map_err(|e| format!("Shadertoy WGSL conversion error: {e}"))?;
                    if !outcome.validated
                        && let Some(err) = outcome.error
                    {
                        return Err(format!("Shadertoy WGSL validation error: {err}"));
                    }
                    for pass in &mut st_meta.passes {
                        if let Some((_, w)) =
                            outcome.passes.iter().find(|(name, _)| name == &pass.name)
                        {
                            pass.wgsl = Some(w.clone());
                        }
                    }
                    shader_source.shadertoy_metadata = Some(st_meta.clone());
                    outcome.wgsl
                } else {
                    let outcome = l_viz::transpile_shadertoy(&shader_source.source)
                        .map_err(|e| format!("Shadertoy WGSL conversion error: {e}"))?;
                    if !outcome.validated
                        && let Some(err) = outcome.error
                    {
                        return Err(format!("Shadertoy WGSL validation error: {err}"));
                    }
                    outcome.wgsl
                }
            }
            ShaderFormat::MilkDrop => {
                let preset = super::milkdrop::parse_milk_file(&shader_source.path)
                    .map_err(|e| format!("Failed to parse .milk file: {}", e))?;

                let mut params = preset.params.clone();
                for (k, v) in &preset.q_vars {
                    params.insert(k.clone(), *v);
                }

                // P1/P3 compute modules (per-frame+vertex dispatch,
                // geometry kernel), RENDER-CONTRACT 2.1. The GPU dispatch is
                // unconditional (post 2026-08-30; the env-var gate is
                // retired); the CPU engine remains only for
                // structure-mutating fallback, host-side params and parity
                // reference. Generated before `params` moves into the
                // MathEngine. The per-frame module bakes the per_frame_init
                // Q reset values via `_with_init`.
                {
                    let (pf_module, geo_wgsl) = generate_milkdrop_compute_modules(&preset, &params);
                    if let Some((w, state)) = &pf_module {
                        shader_source.cached_per_frame_wgsl = Some(w.clone());
                        shader_source.cached_per_frame_state = state.clone();
                    }
                    per_frame_compute_wgsl = pf_module.map(|(w, _)| w);
                    if let Some(m) = &geo_wgsl {
                        shader_source.cached_geometry_wgsl = Some(m.wgsl.clone());
                        shader_source.cached_geometry_state_slots = m.state_slots;
                        shader_source.cached_geometry_structure_static = m.structure_static;
                        shader_source.cached_geometry_custom_covered = m.custom_covered;
                        geometry_wgsl = Some((m.wgsl.clone(), m.state_slots));
                        geometry_layout = m.state_layout.clone();
                    }
                }

                let engine = super::MathEngine::new(
                    &preset.per_frame_init_eqs,
                    &preset.per_frame_eqs,
                    &preset.per_vertex_eqs,
                    &preset.custom_wave_init_eqs,
                    &preset.custom_wave_per_frame_eqs,
                    &preset.custom_wave_per_point_eqs,
                    &preset.custom_shape_init_eqs,
                    &preset.custom_shape_per_frame_eqs,
                    params,
                );
                // Geometry state init snapshot (fresh engine — see above).
                shader_source.cached_geometry_state_init = resolve_geometry_state_init(
                    &engine,
                    &geometry_layout,
                    shader_source.cached_geometry_state_slots,
                );
                math_engine = Some(engine);

                has_custom_warp = preset.warp_shader.is_some();
                // Detect the texpack texture from the original HLSL: the
                // transpiled WGSL canonicalizes sampler names, so WGSL-based
                // detection fails on the contract path.
                texpack_texture = super::milkdrop::detect_texpack_texture(&preset);

                let out = l_viz::transpile_contract(&shader_source.source)
                    .map_err(|e| format!("MilkDrop contract transpile error: {e}"))?;
                warp_wgsl = out.warp;
                comp_wgsl = out.composite;
                per_pixel_wgsl = out.per_pixel;
                if let Some(w) = &warp_wgsl {
                    shader_source.cached_warp_wgsl = Some(w.clone());
                }
                if let Some(c) = &comp_wgsl {
                    shader_source.cached_comp_wgsl = Some(c.clone());
                }
                if let Some(p) = &per_pixel_wgsl {
                    shader_source.cached_per_pixel_wgsl = Some(p.clone());
                }

                String::new()
            }
            ShaderFormat::Unknown => {
                return Err(format!(
                    "Unknown preset format: {}",
                    shader_source.path.display()
                ));
            }
            ShaderFormat::Incompatible => {
                return Err("incompatible shader".to_string());
            }
        };
        shader_source.cached_wgsl = Some(wgsl.clone());
        wgsl
    };

    let mut effect = crate::vis::dynamic_effect::DynamicEffect::new(
        shader_source.name.clone(),
        wgsl_source,
        isf_metadata,
        shadertoy_metadata,
        math_engine,
        warp_wgsl,
        comp_wgsl,
        per_pixel_wgsl,
        has_custom_warp,
    );
    if let crate::vis::dynamic_effect::DynamicEffect::MilkDrop(e) = &mut effect {
        e.set_per_frame_compute_wgsl(per_frame_compute_wgsl);
        if !shader_source.cached_per_frame_state.is_empty() {
            e.set_per_frame_state_init(shader_source.cached_per_frame_state.clone());
        }
        if let Some((wgsl, slots)) = geometry_wgsl {
            e.set_geometry_compute_wgsl(
                wgsl,
                slots,
                shader_source.cached_geometry_structure_static,
                shader_source.cached_geometry_custom_covered,
            );
            if !shader_source.cached_geometry_state_init.is_empty() {
                e.set_geometry_state_init(shader_source.cached_geometry_state_init.clone());
            }
        }
        e.set_texpack_preset_dir(shader_source.path.parent().map(|p| p.to_path_buf()));
        if let Some(name) = texpack_texture {
            e.set_texpack_texture_name(Some(name));
        }
    }
    Ok(effect)
}

/// Try to extract the `name` field from a ShaderToy JSON file.
/// Returns `Some(name)` if the file is valid JSON with a non-empty name field, `None` otherwise.
pub fn try_extract_json_name(path: &Path) -> Option<String> {
    let extension = path.extension().and_then(|e| e.to_str())?;

    if extension == "json" {
        let content = fs::read_to_string(path).ok()?;
        let value: serde_json::Value = serde_json::from_str(&content).ok()?;
        let name = value.get("info")?.get("name")?.as_str()?.to_string();
        if name.is_empty() { None } else { Some(name) }
    } else if extension == "zip" {
        let (_entry_name, content) = super::zip_loader::read_zip_entry(path, ".json").ok()?;
        let value: serde_json::Value = serde_json::from_str(&content).ok()?;
        let name = value.get("info")?.get("name")?.as_str()?.to_string();
        if name.is_empty() { None } else { Some(name) }
    } else {
        None
    }
}

pub fn discover_shaders_with_check(
    preset_dir: &Path,
) -> Vec<(PathBuf, ShaderFormat, Option<Diagnostic>)> {
    if !preset_dir.exists() {
        return Vec::new();
    }
    let mut results = Vec::new();
    discover_recursive_with_check(preset_dir, &mut results);
    results.sort_by(|a, b| a.0.cmp(&b.0));
    results
}

fn discover_recursive_with_check(
    dir: &Path,
    results: &mut Vec<(PathBuf, ShaderFormat, Option<Diagnostic>)>,
) {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(_) => return,
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str())
                && !name.starts_with('.')
            {
                discover_recursive_with_check(&path, results);
            }
        } else if path.is_file()
            && let Some(ext) = path.extension().and_then(|e| e.to_str())
        {
            match ext {
                "wgsl" | "fs" | "milk" | "json" => {
                    if let Ok(bytes) = fs::read(&path) {
                        let content = String::from_utf8_lossy(&bytes);
                        let format = detect_format(&path, &content);
                        if format == ShaderFormat::Unknown {
                            continue;
                        }
                        let is_isf = super::isf::extract_isf_block(&content).is_some();
                        let diag = match format {
                            ShaderFormat::GlslShaderToy | ShaderFormat::GlslGeneric => {
                                super::transpile::check_compatibility(&content, is_isf).err()
                            }
                            _ => None,
                        };
                        let format = if diag.is_some() {
                            ShaderFormat::Incompatible
                        } else {
                            format
                        };
                        results.push((path, format, diag));
                    }
                }
                "zip" => {
                    if let Ok((_entry_name, content, format)) =
                        super::zip_loader::read_shader_from_zip(&path)
                    {
                        if format == ShaderFormat::Unknown {
                            continue;
                        }
                        let is_isf = super::isf::extract_isf_block(&content).is_some();
                        let diag = match format {
                            ShaderFormat::GlslShaderToy | ShaderFormat::GlslGeneric => {
                                super::transpile::check_compatibility(&content, is_isf).err()
                            }
                            _ => None,
                        };
                        let format = if diag.is_some() {
                            ShaderFormat::Incompatible
                        } else {
                            format
                        };
                        results.push((path, format, diag));
                    }
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shader_cache_bypasses_transpilation() {
        let (device, _queue, has_gpu) = pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                backend_options: wgpu::BackendOptions::default(),
                display: None,
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await;
            if let Ok(adapter) = adapter {
                if let Ok((device, queue)) = adapter
                    .request_device(&wgpu::DeviceDescriptor::default())
                    .await
                {
                    (Some(device), Some(queue), true)
                } else {
                    (None, None, false)
                }
            } else {
                (None, None, false)
            }
        });

        if !has_gpu {
            return;
        }
        let dev = device.as_ref().unwrap();

        let render_config = crate::renderer::RenderConfig {
            width: 800,
            height: 600,
            grid_width: 80,
            grid_height: 24,
            texture_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            transition_speed: crate::renderer::TransitionSpeed::Standard,
            grid_refresh_rate: 60,
            enable_profiling: false,
        };

        let mut source = ShaderSource {
            name: "test_cache_bypass".to_string(),
            path: std::path::PathBuf::from("dummy.glsl"),
            format: ShaderFormat::GlslShaderToy,
            source: "GARBAGE / INVALID GLSL THAT WOULD FAIL NAGA / COMPATIBILITY CHECK".to_string(),
            isf_metadata: None,
            shadertoy_metadata: None,
            hash: 12345,
            cached_wgsl: Some(
                r#"
struct AudioUniforms {
    bass: f32, mid: f32, treble: f32, total_energy: f32,
    spectral_flux: f32, beat: u32, time: f32, delta_time: f32,
    resolution: vec2<f32>,
};
@group(0) @binding(0) var<uniform> audio: AudioUniforms;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#
                .to_string(),
            ),
            cached_warp_wgsl: None,
            cached_comp_wgsl: None,
            cached_per_pixel_wgsl: None,
            cached_geometry_wgsl: None,
            cached_geometry_state_slots: 0,
            cached_geometry_state_init: Vec::new(),
            cached_geometry_structure_static: true,
            cached_geometry_custom_covered: true,
            cached_per_frame_wgsl: None,
            cached_per_frame_state: Vec::new(),
        };

        let effect_res = load_shader_as_effect(&mut source, dev, &render_config);
        assert!(
            effect_res.is_ok(),
            "Failed to compile cached WGSL (transpilation bypass failed): {:?}",
            effect_res.err()
        );
    }

    #[test]
    fn l_viz_contract_emits_fragment_for_milkdrop() {
        // The vertical-slice contract path: l-viz transpiles a MilkDrop
        // warp/composite shader body to a fragment module targeting the frozen
        // render contract (Uniforms at binding 0, sampler_main at 3/24).
        let milk = "per_frame_1=` a = 1.0;\n\
                    comp_1=ret = saturate(lerp(tex2D(sampler_main, uv).rgb, vec3(bass), 0.5));\n";
        let out = l_viz::transpile_contract(milk).expect("contract transpile");
        let fs = out
            .composite
            .expect("composite WGSL emitted for a comp_* preset");
        assert!(fs.contains("@fragment"), "must be a fragment module:\n{fs}");
        assert!(fs.contains("fn fs_main"));
        assert!(fs.contains("struct Uniforms"));
        assert!(fs.contains("@group(0) @binding(3)"), "feedback tex at 3");
        assert!(fs.contains("vec4f(ret, 1.0)"), "writes ret color");
    }

    fn bare_preset() -> crate::shaders::milkdrop::MilkDropPreset {
        crate::shaders::milkdrop::MilkDropPreset {
            path: std::path::PathBuf::from("test.milk"),
            name: "test".into(),
            warp_shader: None,
            composite_shader: None,
            per_frame_init_eqs: Vec::new(),
            per_frame_eqs: Vec::new(),
            per_vertex_eqs: Vec::new(),
            per_pixel_eqs: Vec::new(),
            params: std::collections::HashMap::new(),
            q_vars: std::collections::HashMap::new(),
            raw: std::collections::HashMap::new(),
            custom_wave_init_eqs: Default::default(),
            custom_wave_per_frame_eqs: Default::default(),
            custom_wave_per_point_eqs: Default::default(),
            custom_shape_init_eqs: Default::default(),
            custom_shape_per_frame_eqs: Default::default(),
        }
    }

    #[test]
    fn flip_disabled_when_per_frame_writes_fshader() {
        // A per-frame `fshader` write gates the GPU builtin wave through
        // geom_consts[39]; flip mode cannot observe the computed value, so
        // the loader must keep the preset dual-path (structure_static off).
        let mut preset = bare_preset();
        preset.per_frame_eqs = vec!["fshader = q1 * 2;".to_string()];
        let (_, geo) = generate_milkdrop_compute_modules(&preset, &Default::default());
        let m = geo.expect("geometry module composed");
        let structure_static = m.structure_static;
        assert!(
            !structure_static,
            "per-frame fshader write must disable the flip"
        );

        // The same program without an fshader write keeps the flip eligible.
        preset.per_frame_eqs = vec!["zoom = zoom + 0.001;".to_string()];
        let (_, geo) = generate_milkdrop_compute_modules(&preset, &Default::default());
        let m = geo.expect("geometry module composed");
        let structure_static = m.structure_static;
        assert!(structure_static);
    }

    #[test]
    fn flip_disabled_when_per_frame_writes_fixed_generator_params() {
        // Per-frame wave/mv color+position writes feed the fixed-generator
        // consts upload (geom_consts [16..49)); flip mode cannot observe
        // them, so the loader must keep such presets dual-path — otherwise
        // builtin waves / motion vectors render with baked-default colors
        // (white) and positions.
        for name in ["wave_r", "wave_g", "mv_a", "wave_x", "wave_brighten"] {
            let mut preset = bare_preset();
            preset.per_frame_eqs = vec![format!("{name} = q1 * 0.5;")];
            let (_, geo) = generate_milkdrop_compute_modules(&preset, &Default::default());
            let m = geo.expect("geometry module composed");
            let structure_static = m.structure_static;
            assert!(
                !structure_static,
                "per-frame {name} write must disable the flip"
            );
        }
    }

    #[test]
    fn discover_skips_non_shader_json_files() {
        let dir =
            std::env::temp_dir().join(format!("gviz-discover-json-test-{}", std::process::id()));
        let val_dir = dir.join("validation");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&val_dir).expect("create temp dirs");
        fs::write(
            val_dir.join("milkdrop-baseline.json"),
            r#"{"total": 9713, "e2e_ok": 9713, "failed_files": []}"#,
        )
        .expect("write baseline json");
        fs::write(
            dir.join("valid_shadertoy.json"),
            r#"{"info":{"name":"Test"},"renderpass":[{"name":"Image","type":"image","code":"void mainImage(out vec4 fragColor, in vec2 fragCoord) { fragColor = vec4(1.0); }","inputs":[]}]}"#,
        )
        .expect("write shadertoy json");

        let found = discover_shaders_with_check(&dir);
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(found.len(), 1);
        assert_eq!(
            found[0].0.file_name().and_then(|n| n.to_str()),
            Some("valid_shadertoy.json")
        );
        assert_eq!(found[0].1, ShaderFormat::GlslShaderToy);
    }
}
