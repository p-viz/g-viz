use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

/// Built-in MilkDrop texture-pack texture names. All map to `sampler_texpack`
/// in the GLSL preamble and to binding 22-23 in the GPU bind group. At preset
/// load time we scan the warp/comp/per_pixel sources for `sampler_<name>`
/// references and pick the first match; the corresponding texture is loaded
/// from the registry and bound to the texture-pack slot.
pub const TEXPACK_NAMES: &[&str] = &[
    "clouds",
    "clouds2",
    "cells",
    "onefish",
    "manyfish",
    "prayerwheel",
    "smalltiled_colors3",
    "smalltiled_electric_nebula",
    "smalltiled_ensign_meat",
    "smalltiled_lizard_scales",
    "fire_alpha",
    "fire_alpha3",
    "fire_alpha4",
    "fire_alpha5",
    "fire_alpha8",
    "fire_base",
    "fire_dis4",
    "fire_dis5",
    "sky",
    "sunrise",
    "heart",
    "kaite",
    "lichen",
    "moss1",
    "seaweed",
    "seaweed_ORIGINAL",
    "sin_lookup",
    "sinl",
    "ruin",
    "paper",
    "wrenches",
    "videoalpha",
    "grad",
    "grad2",
    "grad16",
    "colors",
    "colors7",
    "devboxb",
    "eyeball",
    "facade01",
    "pano_earth",
    "pano_earth_clouds",
    "pano_earth_night",
    "pano_earth_spec",
    "pano_starsmap",
    "bw3",
    "cartunemask1",
    "OctagonalRoach",
    "VITRIOL",
    "OIbeans1",
    "OIcafewall",
    "OIchess1",
    "OIcurved1",
    "OIcurved2",
    "OIcurved3",
    "OIcurved4",
    "OIkametanjo",
    "OIparallel1",
    "OIpoggendo",
    "PEcubes1",
    "PEcubesBW",
    "PElosang1",
    "PEpyramid1",
    "PEsticks1",
    "PEsticks2",
    "Image415",
    "AbalonyStosich",
    "Suff5",
    "suff5",
    "chloemall",
    "chloemallCornerMask",
    "colors3",
    "font1l",
    "grad3",
    "noise64",
    "pic",
    "plane",
    "portal1",
    "portal2",
    "rose",
    "shub1",
    "skull",
    "test",
    "winamp_woofer",
];

static CUSTOM_SAMPLER_RE: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\bsampler(?:_fw|_fc|_bw|_bc|_pw|_pc)?_([A-Za-z0-9_]+)\b")
        .expect("valid custom sampler regex")
});

fn strip_hlsl_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            // Preserve valid UTF-8 characters.
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn is_builtin_or_ignored_sampler(stem: &str) -> bool {
    let lower = stem.to_lowercase();
    matches!(
        lower.as_str(),
        "main"
            | "worms"
            | "audio"
            | "noise_lq"
            | "noise_mq"
            | "noise_hq"
            | "noisevol_lq"
            | "noisevol_hq"
            | "blur1"
            | "blur2"
            | "blur3"
            | "state"
            | "texpack"
            | "comparison"
    ) || lower.starts_with("rand")
        || lower.starts_with("sampler_")
}

/// Scan the preset's warp/composite source strings for any custom
/// `sampler_<name>` reference (built-in texture pack OR external disk texture),
/// excluding MilkDrop's built-in samplers (`main`, `noise_*`, `blur*`, `rand*`,
/// `audio`, `worms`) and HLSL's `sampler_state` keyword.
///
/// Returns the first match — there is currently one `sampler_texpack` binding
/// slot (bindings 22-23). Returns `None` if no custom texture is referenced
/// (the bind group then falls back to the 1×1 dummy texture).
pub fn detect_texpack_texture(preset: &MilkDropPreset) -> Option<String> {
    let mut sources: Vec<&str> = Vec::new();
    if let Some(ref w) = preset.warp_shader {
        sources.push(w.as_str());
    }
    if let Some(ref c) = preset.composite_shader {
        sources.push(c.as_str());
    }
    detect_texpack_texture_in_sources(&sources)
}

/// Like [`detect_texpack_texture`] but takes the source strings directly.
/// Useful for callers that don't have a parsed preset (e.g. tests).
pub fn detect_texpack_texture_in_sources(sources: &[&str]) -> Option<String> {
    for source in sources {
        let cleaned = strip_hlsl_comments(source);
        for caps in CUSTOM_SAMPLER_RE.captures_iter(&cleaned) {
            let full = caps.get(0).unwrap();
            let rest = cleaned[full.end()..].trim_start();
            // Function-call syntax like `sampler_foo(...)` is not a texture sampler.
            if rest.starts_with('(') {
                continue;
            }
            let stem = caps.get(1).unwrap().as_str();
            if !is_builtin_or_ignored_sampler(stem) {
                return Some(stem.to_string());
            }
        }
    }
    None
}

#[derive(Debug, Clone)]
pub struct MilkDropPreset {
    pub path: std::path::PathBuf,
    pub name: String,
    pub warp_shader: Option<String>,
    pub composite_shader: Option<String>,
    pub per_frame_init_eqs: Vec<String>,
    pub per_frame_eqs: Vec<String>,
    pub per_vertex_eqs: Vec<String>,
    /// Per-pixel equations (per_pixel_1, per_pixel_2, ...) — D-02.
    /// Split from per_vertex_eqs so per_pixel can run as a true
    /// fragment-shader pass instead of being evaluated against the
    /// 32x24 CPU warp grid. The AST is parsed lazily at effect compile
    /// time and transpiled to WGSL.
    pub per_pixel_eqs: Vec<String>,
    pub params: HashMap<String, f32>,
    pub q_vars: HashMap<String, f32>,
    pub raw: HashMap<String, String>,
    pub custom_wave_init_eqs: [Vec<String>; 4],
    pub custom_wave_per_frame_eqs: [Vec<String>; 4],
    pub custom_wave_per_point_eqs: [Vec<String>; 4],
    pub custom_shape_init_eqs: [Vec<String>; 4],
    pub custom_shape_per_frame_eqs: [Vec<String>; 4],
}

impl MilkDropPreset {
    pub fn get_param(&self, key: &str, default: f32) -> f32 {
        self.params.get(key).copied().unwrap_or(default)
    }

    pub fn get_q(&self, key: &str, default: f32) -> f32 {
        self.q_vars.get(key).copied().unwrap_or(default)
    }

    pub fn display_name(&self) -> &str {
        if !self.name.is_empty() {
            &self.name
        } else {
            "MilkDrop Preset"
        }
    }
}

pub fn parse_milk_file(path: &Path) -> Result<MilkDropPreset, String> {
    let bytes = fs::read(path)
        .map_err(|e| format!("Failed to read .milk file {}: {}", path.display(), e))?;
    let content = String::from_utf8_lossy(&bytes);

    let mut preset = MilkDropPreset {
        path: path.to_path_buf(),
        name: String::new(),
        warp_shader: None,
        composite_shader: None,
        per_frame_init_eqs: Vec::new(),
        per_frame_eqs: Vec::new(),
        per_vertex_eqs: Vec::new(),
        per_pixel_eqs: Vec::new(),
        params: HashMap::new(),
        q_vars: HashMap::new(),
        raw: HashMap::new(),
        custom_wave_init_eqs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        custom_wave_per_frame_eqs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        custom_wave_per_point_eqs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        custom_shape_init_eqs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        custom_shape_per_frame_eqs: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
    };

    let mut current_section = String::new();
    let mut temp_per_frame_init = Vec::new();
    let mut temp_per_frame = Vec::new();
    let mut temp_per_vertex = Vec::new();
    let mut temp_per_pixel = Vec::new();
    let mut temp_wave_init = vec![Vec::new(); 4];
    let mut temp_wave_per_frame = vec![Vec::new(); 4];
    let mut temp_wave_per_point = vec![Vec::new(); 4];
    let mut temp_shape_init = vec![Vec::new(); 4];
    let mut temp_shape_per_frame = vec![Vec::new(); 4];

    let get_suffix_num = |key: &str| -> usize {
        if let Some(last_underscore) = key.rfind('_') {
            key[last_underscore + 1..].parse::<usize>().unwrap_or(0)
        } else {
            0
        }
    };

    let get_suffix_num_for_key = |key: &str| -> usize {
        let mut idx = key.len();
        while idx > 0 && key.as_bytes()[idx - 1].is_ascii_digit() {
            idx -= 1;
        }
        if idx < key.len() {
            key[idx..].parse::<usize>().unwrap_or(0)
        } else {
            0
        }
    };

    for line in content.lines() {
        let trimmed = line.trim();

        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('#') {
            continue;
        }

        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            current_section = trimmed[1..trimmed.len() - 1].to_string();
            continue;
        }

        if let Some(eq_pos) = trimmed.find('=') {
            let key = trimmed[..eq_pos].trim().to_lowercase();
            let value = trimmed[eq_pos + 1..].trim();

            if (key == "warp_name" || key == "composite_name") && preset.name.is_empty() {
                preset.name = value.to_string();
            }

            if key == "shader_body" {
                if current_section.contains("warp") {
                    preset.warp_shader = Some(value.to_string());
                } else if current_section.contains("composite") {
                    preset.composite_shader = Some(value.to_string());
                }
            }

            let is_wave_eq = key.starts_with("wave_")
                && (key.contains("_per_frame")
                    || key.contains("_per_point")
                    || key.contains("_init"));
            let is_shape_eq =
                key.starts_with("shape_") && (key.contains("_per_frame") || key.contains("_init"));

            if key.starts_with("per_frame_init_") {
                let num = get_suffix_num(&key);
                temp_per_frame_init.push((num, value.to_string()));
            } else if key.starts_with("per_frame_") {
                let num = get_suffix_num(&key);
                temp_per_frame.push((num, value.to_string()));
            } else if key.starts_with("per_vertex_") {
                let num = get_suffix_num(&key);
                temp_per_vertex.push((num, value.to_string()));
            } else if key.starts_with("per_pixel_") {
                // D-02: route per_pixel_* to a dedicated temp_per_pixel slot
                // so the equations become a true per-fragment-shader pass
                // (the AST is transpiled to WGSL and run on the GPU once
                // per pixel) instead of being evaluated on the CPU against
                // the per_vertex 32x24 grid.
                let num = get_suffix_num(&key);
                temp_per_pixel.push((num, value.to_string()));
            } else if is_wave_eq {
                if let Some(wave_idx_str) = key.split('_').nth(1)
                    && let Ok(wave_idx) = wave_idx_str.parse::<usize>()
                    && wave_idx < 4
                {
                    let num = get_suffix_num_for_key(&key);
                    if key.contains("_per_frame") {
                        temp_wave_per_frame[wave_idx].push((num, value.to_string()));
                    } else if key.contains("_per_point") {
                        temp_wave_per_point[wave_idx].push((num, value.to_string()));
                    } else if key.contains("_init") {
                        temp_wave_init[wave_idx].push((num, value.to_string()));
                    }
                }
            } else if is_shape_eq
                && let Some(shape_idx_str) = key.split('_').nth(1)
                && let Ok(shape_idx) = shape_idx_str.parse::<usize>()
                && shape_idx < 4
            {
                let num = get_suffix_num_for_key(&key);
                if key.contains("_per_frame") {
                    temp_shape_per_frame[shape_idx].push((num, value.to_string()));
                } else if key.contains("_init") {
                    temp_shape_init[shape_idx].push((num, value.to_string()));
                }
            }

            if key.starts_with('q')
                && key.len() <= 4
                && let Ok(val) = value.parse::<f32>()
            {
                let suffix = &key[1..];
                if suffix.chars().all(|c| c.is_ascii_digit()) {
                    preset.q_vars.entry(key.to_string()).or_insert(val);
                    continue;
                }
            }

            if let Ok(val) = value.parse::<f32>() {
                preset.params.entry(key.to_string()).or_insert(val);
            } else {
                preset
                    .raw
                    .entry(key.to_string())
                    .or_insert(value.to_string());
            }
        }
    }

    // Sort equations by their numerical index to ensure correct evaluation order
    temp_per_frame_init.sort_by_key(|item| item.0);
    temp_per_frame.sort_by_key(|item| item.0);
    temp_per_vertex.sort_by_key(|item| item.0);
    temp_per_pixel.sort_by_key(|item| item.0);

    preset.per_frame_init_eqs = temp_per_frame_init.into_iter().map(|item| item.1).collect();
    preset.per_frame_eqs = temp_per_frame.into_iter().map(|item| item.1).collect();
    preset.per_vertex_eqs = temp_per_vertex.into_iter().map(|item| item.1).collect();
    // MilkDrop2/projectM parity: `.milk` files name per-vertex mesh equations
    // `per_pixel_*`. Join continuation lines and route them into
    // `per_vertex_eqs` so the 32x24 warp displacement field evaluates them
    // cleanly without the legacy racing fragment pass.
    let mut joined_per_pixel: Vec<String> = Vec::new();
    for (_idx, eq) in temp_per_pixel {
        let trimmed = eq.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        if let Some(last) = joined_per_pixel.last_mut()
            && !last.ends_with(';')
        {
            last.push_str(trimmed);
            continue;
        }
        joined_per_pixel.push(trimmed.to_string());
    }
    let joined_per_pixel: Vec<String> = joined_per_pixel
        .into_iter()
        .map(|eq| eq.trim_end_matches(';').trim().to_string())
        .filter(|eq| !eq.is_empty())
        .collect();
    preset
        .per_vertex_eqs
        .extend(joined_per_pixel.iter().cloned());
    preset.per_pixel_eqs = joined_per_pixel;

    for i in 0..4 {
        temp_wave_init[i].sort_by_key(|item| item.0);
        preset.custom_wave_init_eqs[i] = temp_wave_init[i]
            .iter()
            .map(|item| item.1.clone())
            .collect();

        temp_wave_per_frame[i].sort_by_key(|item| item.0);
        preset.custom_wave_per_frame_eqs[i] = temp_wave_per_frame[i]
            .iter()
            .map(|item| item.1.clone())
            .collect();

        temp_wave_per_point[i].sort_by_key(|item| item.0);
        preset.custom_wave_per_point_eqs[i] = temp_wave_per_point[i]
            .iter()
            .map(|item| item.1.clone())
            .collect();

        temp_shape_init[i].sort_by_key(|item| item.0);
        preset.custom_shape_init_eqs[i] = temp_shape_init[i]
            .iter()
            .map(|item| item.1.clone())
            .collect();

        temp_shape_per_frame[i].sort_by_key(|item| item.0);
        preset.custom_shape_per_frame_eqs[i] = temp_shape_per_frame[i]
            .iter()
            .map(|item| item.1.clone())
            .collect();
    }

    // Reconstruct warp and composite shaders from raw key-values
    let mut warp_lines = Vec::new();
    let mut comp_lines = Vec::new();
    for (k, v) in &preset.raw {
        if k.starts_with("warp_") {
            let num = get_suffix_num(k);
            warp_lines.push((num, v.clone()));
        } else if k.starts_with("comp_") {
            let num = get_suffix_num(k);
            comp_lines.push((num, v.clone()));
        }
    }
    warp_lines.sort_by_key(|item| item.0);
    comp_lines.sort_by_key(|item| item.0);

    if !warp_lines.is_empty() {
        let mut full_warp = String::new();
        for (_, val) in warp_lines {
            let mut line = val.as_str();
            if line.starts_with('`') {
                line = &line[1..];
            }
            full_warp.push_str(line);
            full_warp.push('\n');
        }
        preset.warp_shader = Some(full_warp);
    }

    if !comp_lines.is_empty() {
        let mut full_comp = String::new();
        for (_, val) in comp_lines {
            let mut line = val.as_str();
            if line.starts_with('`') {
                line = &line[1..];
            }
            full_comp.push_str(line);
            full_comp.push('\n');
        }
        preset.composite_shader = Some(full_comp);
    }

    if preset.name.is_empty() {
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            preset.name = stem.to_string();
        } else {
            preset.name = "Unknown Preset".to_string();
        }
    }

    Ok(preset)
}

pub fn is_milk_content(content: &str) -> bool {
    content.lines().any(|line| {
        let t = line.trim();
        t.starts_with("[preset") && t.ends_with(']')
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Phase 5: Texture pack detection tests ──

    #[test]
    fn test_detect_texpack_texture_basic() {
        // References sampler_lichen — should detect "lichen"
        let sources = &["ret = tex2D(sampler_lichen, uv_in) * 0.5;"];
        assert_eq!(
            detect_texpack_texture_in_sources(sources),
            Some("lichen".to_string())
        );
    }

    #[test]
    fn test_detect_texpack_texture_fw_alias() {
        // sampler_fw_<name> is also a known texpack alias
        let sources = &["ret = tex2D(sampler_fw_cells, uv_in);"];
        assert_eq!(
            detect_texpack_texture_in_sources(sources),
            Some("cells".to_string())
        );
    }

    #[test]
    fn test_detect_texpack_texture_no_match() {
        // sampler_main / sampler_noise_lq are NOT texpack names
        let sources = &["ret = tex2D(sampler_main, uv_in) + tex2D(sampler_noise_lq, uv_in * 0.1);"];
        assert_eq!(detect_texpack_texture_in_sources(sources), None);
    }

    #[test]
    fn test_detect_texpack_texture_word_boundary() {
        // Function call syntax and non-word-boundary prefixes should NOT trigger.
        let sources = &["float x = sampler_my_lichen(uv_in);"];
        assert_eq!(detect_texpack_texture_in_sources(sources), None);
        let sources2 = &["ret = tex2D(mysampler_lichen, uv_in);"];
        assert_eq!(detect_texpack_texture_in_sources(sources2), None);
    }

    #[test]
    fn test_detect_texpack_texture_external_arbitrary_name() {
        // Arbitrary external texture names not in TEXPACK_NAMES are detected.
        let sources = &["sampler sampler_fw_Coalpano;\nret = tex2D(sampler_fw_Coalpano, uv);"];
        assert_eq!(
            detect_texpack_texture_in_sources(sources),
            Some("Coalpano".to_string())
        );
    }

    #[test]
    fn test_detect_texpack_texture_ignores_sampler_state_and_comments() {
        let sources = &["// sampler sampler_commented_out;\n\
             /* sampler sampler_block_comment; */\n\
             sampler sampler_main = sampler_state { Filter = MIN_MAG_LINEAR; };\n\
             ret = tex2D(sampler_rand00, uv) + tex2D(sampler_pc_blur2, uv);"];
        assert_eq!(detect_texpack_texture_in_sources(sources), None);
    }
    #[test]
    fn test_first_writer_wins() {
        use std::fs;
        let test_path = std::path::Path::new("temp_test_first_writer_wins.milk");
        let content = "[preset00]\n\
                       wavecode_0_r=1.0\n\
                       wavecode_0_r=0.0\n\
                       q1=5.0\n\
                       q1=10.0\n\
                       some_raw=first\n\
                       some_raw=second\n";
        fs::write(test_path, content).unwrap();
        let preset = super::parse_milk_file(test_path);
        let _ = fs::remove_file(test_path);

        let preset = preset.unwrap();
        assert_eq!(*preset.params.get("wavecode_0_r").unwrap(), 1.0);
        assert_eq!(*preset.q_vars.get("q1").unwrap(), 5.0);
        assert_eq!(preset.raw.get("some_raw").unwrap(), "first");
    }
}
