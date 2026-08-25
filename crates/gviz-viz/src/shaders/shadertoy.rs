#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ShaderToyInput {
    pub channel: usize,
    #[serde(rename = "type")]
    pub type_: String,
    pub id: Option<serde_json::Value>,
    pub filepath: Option<String>,
    #[serde(default)]
    pub sampler: Option<serde_json::Value>,
}

impl ShaderToyInput {
    /// True for inputs fed from the host's live audio FFT texture
    /// (`music` = uploaded file, `musicstream` = SoundCloud shader piped
    /// through our audio, `mic` = microphone capture).
    pub fn is_audio(&self) -> bool {
        self.type_ == "music" || self.type_ == "musicstream" || self.type_ == "mic"
    }

    /// The sampler block's `vflip` flag ("true"/"false" strings in Shadertoy
    /// JSON). Defaults to false like Shadertoy's own default.
    pub fn vflip(&self) -> bool {
        self.sampler
            .as_ref()
            .and_then(|s| s.get("vflip"))
            .and_then(|v| v.as_str())
            .map(|v| v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ShaderToyPass {
    pub name: String,
    #[serde(rename = "type")]
    pub type_: String,
    pub code: String,
    #[serde(default)]
    pub inputs: Vec<ShaderToyInput>,
    #[serde(skip)]
    pub wgsl: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ShaderToyMetadata {
    pub audio_channel: usize,
    pub passes: Vec<ShaderToyPass>,
}

/// Transpile a Shadertoy GLSL/JSON preset to WGSL via l-viz.
pub fn transpile_preset(source: &str) -> Result<String, String> {
    let outcome = l_viz::transpile_shadertoy(source)?;
    if !outcome.validated
        && let Some(err) = outcome.error
    {
        return Err(format!("Shadertoy validation error: {err}"));
    }
    Ok(outcome.wgsl)
}

/// Whether the source GLSL contains a Shadertoy `mainImage` entry point.
pub fn has_shadertoy_entry_point(glsl_source: &str) -> bool {
    glsl_source.contains("mainImage(")
        && (glsl_source.contains("fragCoord")
            || glsl_source.contains("in vec2")
            || glsl_source.contains("out vec4"))
}

/// Legacy helper kept for backward compatibility.
pub fn inject_shadertoy_preamble(glsl: &str) -> String {
    glsl.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_has_shadertoy_entry_point_true() {
        assert!(has_shadertoy_entry_point(
            "void mainImage(out vec4 c, in vec2 fragCoord) {}"
        ));
    }

    #[test]
    fn test_has_shadertoy_entry_point_false() {
        assert!(!has_shadertoy_entry_point("void main() {}"));
        assert!(!has_shadertoy_entry_point("void mainImage() {}"));
        assert!(!has_shadertoy_entry_point(
            "void someFunc(out vec4 c, in vec2 p) {}"
        ));
    }

    #[test]
    fn test_transpile_preset_ichannel() {
        // Basic iChannel passthrough
        let src = r#"void mainImage(out vec4 fragColor, in vec2 fragCoord) {
            vec2 uv = fragCoord / vec2(100.0);
            fragColor = texture(iChannel0, uv);
        }"#;
        let result = transpile_preset(src);
        assert!(
            result.is_ok(),
            "Transpile with iChannel should succeed: {:?}",
            result.err()
        );
        let wgsl = result.unwrap();
        assert!(
            wgsl.contains("tex_iChannel0"),
            "WGSL should reference tex_iChannel0 texture:\n{wgsl}"
        );
        assert!(
            wgsl.contains("fn fs_main("),
            "WGSL should contain fragment shader entry point:\n{wgsl}"
        );
        assert!(
            wgsl.contains("textureSample(tex_iChannel0, samp_iChannel0, uv)"),
            "WGSL did not contain expected textureSample:\n{}",
            wgsl
        );

        // Multiple iChannels with textureLod
        let src2 = r#"void mainImage(out vec4 fragColor, in vec2 fragCoord) {
            vec2 uv = fragCoord / vec2(100.0);
            vec4 col1 = texture(iChannel0, uv + vec2(0.1, 0.2));
            vec4 col2 = texture(iChannel0, uv * 2.0);
            vec4 col3 = textureLod(iChannel1, uv, 2.0);
            fragColor = col1 + col2 + col3;
        }"#;
        let result2 = transpile_preset(src2);
        assert!(
            result2.is_ok(),
            "Transpile with multiple iChannels failed: {:?}",
            result2.err()
        );
        let wgsl2 = result2.unwrap();
        assert!(wgsl2.contains("textureSample(tex_iChannel0, samp_iChannel0, "));
        assert!(wgsl2.contains("textureSampleLevel(tex_iChannel1, samp_iChannel1, "));
    }
}
