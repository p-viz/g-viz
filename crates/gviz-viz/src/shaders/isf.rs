use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

/// ISF input parameter (uniform)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsfParam {
    #[serde(alias = "NAME")]
    pub name: String,
    #[serde(rename = "type", alias = "TYPE")]
    pub type_: String,
    #[serde(alias = "MIN")]
    pub min: Option<serde_json::Value>,
    #[serde(alias = "MAX")]
    pub max: Option<serde_json::Value>,
    #[serde(alias = "DEFAULT")]
    pub default: Option<serde_json::Value>,
}

/// ISF metadata field
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsfField {
    #[serde(alias = "NAME")]
    pub name: String,
    #[serde(rename = "type", alias = "TYPE")]
    pub type_: String,
}

/// ISF pass description
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsfPass {
    #[serde(alias = "TARGET")]
    pub target: Option<String>,
    #[serde(alias = "PERSISTENT", default)]
    pub persistent: bool,
    #[serde(alias = "FLOAT", default)]
    pub float: bool,
    #[serde(alias = "WIDTH", default)]
    pub width: Option<serde_json::Value>,
    #[serde(alias = "HEIGHT", default)]
    pub height: Option<serde_json::Value>,
    #[serde(skip)]
    pub wgsl: Option<String>,
}

impl IsfPass {
    /// Resolve `WIDTH` / `HEIGHT` metadata (literal numbers or simple ISF
    /// `$WIDTH`/`$HEIGHT` expressions) into concrete target dimensions.
    pub fn resolve_dimensions(&self, full_width: u32, full_height: u32) -> (u32, u32) {
        let w = eval_isf_dim(self.width.as_ref(), full_width, full_height, full_width);
        let h = eval_isf_dim(self.height.as_ref(), full_width, full_height, full_height);
        (w.max(1), h.max(1))
    }
}

fn eval_isf_dim(val: Option<&serde_json::Value>, full_w: u32, full_h: u32, default: u32) -> u32 {
    let Some(v) = val else {
        return default;
    };
    if let Some(n) = v.as_u64() {
        return (n as u32).max(1);
    }
    if let Some(f) = v.as_f64() {
        return (f.round().max(1.0)) as u32;
    }
    let Some(raw) = v.as_str() else {
        return default;
    };
    let mut expr = raw.trim().to_string();
    for wrapper in ["floor(", "ceil(", "round("] {
        if expr.starts_with(wrapper) && expr.ends_with(')') {
            expr = expr[wrapper.len()..expr.len() - 1].trim().to_string();
        }
    }
    expr = expr
        .replace("$WIDTH", &full_w.to_string())
        .replace("$HEIGHT", &full_h.to_string());
    if let Ok(f) = expr.parse::<f64>() {
        return (f.round().max(1.0)) as u32;
    }
    for op in ['/', '*', '+', '-'] {
        if let Some((lhs, rhs)) = expr.split_once(op)
            && let (Ok(a), Ok(b)) = (lhs.trim().parse::<f64>(), rhs.trim().parse::<f64>())
        {
            let res = match op {
                '/' if b != 0.0 => a / b,
                '*' => a * b,
                '+' => a + b,
                '-' => a - b,
                _ => return default,
            };
            return (res.round().max(1.0)) as u32;
        }
    }
    default
}

/// Top-level ISF metadata extracted from SHADERDATA block or standard ISF comment block
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IsfMetadata {
    #[serde(alias = "INPUTS", default)]
    pub inputs: Vec<IsfParam>,
    #[serde(alias = "FIELDS", default)]
    pub fields: Vec<IsfField>,
    #[serde(alias = "PASSES", default)]
    pub passes: Vec<IsfPass>,
}

static RE_SHADERDATA: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"/\*\*\s*SHADERDATA\s*\n?(.*?)\n?\s*\*/")
        .expect("RE_SHADERDATA: valid SHADERDATA comment pattern")
});

static RE_ISF: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?s)/\*[\s\n]*(\{.*?\})[\s\n]*\*/").expect("RE_ISF: valid ISF JSON block pattern")
});

/// Extract the SHADERDATA block or standard ISF metadata block from GLSL shader source.
///
/// Returns the JSON content (trimmed) or None if no block is found.
pub fn extract_isf_block(source: &str) -> Option<String> {
    if let Some(caps) = RE_SHADERDATA.captures(source) {
        return Some(caps[1].trim().to_string());
    }

    if let Some(caps) = RE_ISF.captures(source) {
        return Some(caps[1].trim().to_string());
    }

    None
}

/// Deserialize ISF JSON string into IsfMetadata.
pub fn deserialize_isf(json_str: &str) -> Result<IsfMetadata, serde_json::Error> {
    serde_json::from_str(json_str)
}

/// Generate a GLSL uniform block from ISF parameters.
///
/// Type mapping:
/// - "float" → "float"
/// - "integer"/"long" → "int"
/// - "color" → "vec4" (Std140 aligned vec4 for RGBA)
/// - "point2D" → "vec2"
/// - "bool" → "bool"
pub fn generate_uniform_struct(params: &[IsfParam]) -> String {
    let mut fields = String::new();

    for param in params {
        let safe_name = param.name.replace(' ', "_");
        match param.type_.as_str() {
            "float" => fields.push_str(&format!("    float {};\n", safe_name)),
            "integer" | "long" => fields.push_str(&format!("    int {};\n", safe_name)),
            "color" => fields.push_str(&format!("    vec4 {};\n", safe_name)),
            "point2D" => fields.push_str(&format!("    vec2 {};\n", safe_name)),
            "bool" => fields.push_str(&format!("    int _isf_bool_{};\n", safe_name)),
            "image" | "audio" | "audioFFT" | "texture" => {
                continue;
            }
            _ => {
                fields.push_str(&format!("    float {};\n", param.name));
            }
        }
    }

    if fields.is_empty() {
        String::new()
    } else {
        format!(
            "layout(binding = 2) uniform IsfUniformBlock {{\n{}}};",
            fields
        )
    }
}

/// Transpile an ISF shader (`.fs`) to WGSL via the l-viz WGSL-IN pipeline.
///
/// `l-viz` parses the GLSL body + JSON metadata header into an AST
/// (`isf-frontend`) and lowers it to a naga-valid WGSL fragment module
/// (`isf-to-wgsl`) targeting the frozen render contract: `AudioBlock` at
/// `@binding(0)`, `IsfUniforms` at `@binding(2)` when the header declares
/// scalar/vector inputs, iChannel texture/sampler pairs for image / audio /
/// audioFFT inputs, and a `fs_main` fragment entry point.
///
/// This replaces the former regex / GLSL-text rewriter that transpiled ISF
/// bodies by textual rewriting before handing them to `naga`'s GLSL front end.
pub fn transpile_isf(source: &str) -> Result<String, String> {
    let outcome =
        l_viz::transpile_isf(source).map_err(|e| format!("l-viz ISF transpile failure: {e}"))?;
    if outcome.validated {
        Ok(outcome.wgsl)
    } else {
        Err(outcome
            .error
            .unwrap_or_else(|| "l-viz ISF emission failed naga validation".to_string()))
    }
}

/// Transpile an ISF shader (`.fs`), returning `(final_wgsl, per_pass_wgsls)`.
///
/// For single-pass shaders with no `PASSES` block, `per_pass_wgsls` is empty.
/// For multi-pass shaders, `per_pass_wgsls` contains one validated WGSL module
/// per entry in `PASSES` (in declaration order).
pub fn transpile_isf_passes(source: &str) -> Result<(String, Vec<String>), String> {
    let outcome =
        l_viz::transpile_isf(source).map_err(|e| format!("l-viz ISF transpile failure: {e}"))?;
    if outcome.validated {
        Ok((outcome.wgsl, outcome.passes))
    } else {
        Err(outcome
            .error
            .unwrap_or_else(|| "l-viz ISF emission failed naga validation".to_string()))
    }
}

/// Extracts SHADERDATA block, deserializes ISF metadata, generates GLSL struct,
/// and prepends it to the source. Returns original source unchanged if no
/// SHADERDATA block is found or if deserialization fails.
pub fn inject_isf_uniforms(glsl_source: &str) -> String {
    match extract_isf_block(glsl_source) {
        None => glsl_source.to_string(),
        Some(json_str) => match deserialize_isf(&json_str) {
            Err(_) => glsl_source.to_string(),
            Ok(metadata) => {
                let struct_str = generate_uniform_struct(&metadata.inputs);
                format!("{}\n\n{}", struct_str, glsl_source)
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_isf_block_found() {
        let source = r#"#version 440 core
/** SHADERDATA { "inputs": [{"name": "test", "type": "float"}] } */
void main() {}
"#;
        let result = extract_isf_block(source);
        assert!(result.is_some());
        let json = result.unwrap();
        assert!(json.contains("inputs"));
        assert!(json.contains("test"));
    }

    #[test]
    fn test_extract_isf_block_missing() {
        let source = "#version 440 core\nvoid main() {}";
        let result = extract_isf_block(source);
        assert!(result.is_none());
    }

    #[test]
    fn test_deserialize_valid_json() {
        let json = r#"{
            "inputs": [
                {"name": "param1", "type": "float", "default": 0.5},
                {"name": "param2", "type": "integer", "min": 0, "max": 10}
            ],
            "fields": [
                {"name": "width", "type": "int"}
            ]
        }"#;
        let result = deserialize_isf(json);
        assert!(result.is_ok());
        let metadata = result.unwrap();
        assert_eq!(metadata.inputs.len(), 2);
        assert_eq!(metadata.inputs[0].name, "param1");
        assert_eq!(metadata.inputs[0].type_, "float");
        assert_eq!(
            metadata.inputs[0].default,
            Some(serde_json::Value::from(0.5f64))
        );
        assert_eq!(metadata.inputs[1].name, "param2");
        assert_eq!(metadata.inputs[1].type_, "integer");
        assert_eq!(metadata.inputs[1].min, Some(serde_json::Value::from(0)));
        assert_eq!(metadata.inputs[1].max, Some(serde_json::Value::from(10)));
        assert_eq!(metadata.fields.len(), 1);
        assert_eq!(metadata.fields[0].name, "width");
    }

    #[test]
    fn test_deserialize_uppercase_json() {
        let json = r#"{
            "INPUTS": [
                {"NAME": "param1", "TYPE": "color", "DEFAULT": [1.0, 0.0, 0.0, 1.0]}
            ]
        }"#;
        let result = deserialize_isf(json);
        assert!(result.is_ok());
        let metadata = result.unwrap();
        assert_eq!(metadata.inputs.len(), 1);
        assert_eq!(metadata.inputs[0].name, "param1");
        assert_eq!(metadata.inputs[0].type_, "color");
        assert!(metadata.inputs[0].default.is_some());
    }

    #[test]
    fn test_extract_isf_block_standard_comment() {
        let source = r#"/*
{
  "INPUTS": []
}
*/
void main() {}"#;
        let result = extract_isf_block(source);
        assert!(result.is_some());
        let json = result.unwrap();
        assert!(json.contains("INPUTS"));
    }

    #[test]
    fn test_deserialize_invalid_json() {
        let json = "{ invalid json }";
        let result = deserialize_isf(json);
        assert!(result.is_err());
    }

    #[test]
    fn test_generate_uniform_struct_float() {
        let params = vec![IsfParam {
            name: "paramName".to_string(),
            type_: "float".to_string(),
            min: None,
            max: None,
            default: None,
        }];
        let result = generate_uniform_struct(&params);
        assert!(result.contains("float paramName;"));
        assert!(result.contains("uniform IsfUniformBlock"));
    }

    #[test]
    fn test_generate_uniform_struct_mixed() {
        let params = vec![
            IsfParam {
                name: "floatParam".to_string(),
                type_: "float".to_string(),
                min: None,
                max: None,
                default: None,
            },
            IsfParam {
                name: "intParam".to_string(),
                type_: "integer".to_string(),
                min: None,
                max: None,
                default: None,
            },
            IsfParam {
                name: "colorParam".to_string(),
                type_: "color".to_string(),
                min: None,
                max: None,
                default: None,
            },
            IsfParam {
                name: "texParam".to_string(),
                type_: "texture".to_string(),
                min: None,
                max: None,
                default: None,
            },
            IsfParam {
                name: "boolParam".to_string(),
                type_: "bool".to_string(),
                min: None,
                max: None,
                default: None,
            },
        ];
        let result = generate_uniform_struct(&params);
        assert!(result.contains("float floatParam;"));
        assert!(result.contains("int intParam;"));
        assert!(result.contains("vec4 colorParam;"));
        assert!(result.contains("int _isf_bool_boolParam;"));
        assert!(
            !result.contains("texParam"),
            "texture type should be skipped"
        );
    }

    #[test]
    fn test_transpile_isf_emits_fragment_module() {
        let source = r#"/*{
  "INPUTS": [
    { "NAME": "zoom", "TYPE": "float", "DEFAULT": 0.5 }
  ],
  "ISFVSN": "2"
}*/
void main() {
    vec2 uv = gl_FragCoord.xy / RENDERSIZE;
    float c = 0.5 + 0.5 * sin(TIME * 4.0 + uv.x * 40.0);
    gl_FragColor = vec4(c, c * zoom, 1.0 - c, 1.0);
}
"#;
        let wgsl = transpile_isf(source).unwrap();
        assert!(
            wgsl.contains("@fragment"),
            "must be a fragment module:\n{wgsl}"
        );
        assert!(
            wgsl.contains("fn fs_main"),
            "must emit fs_main entry:\n{wgsl}"
        );
        assert!(
            wgsl.contains("struct AudioBlock"),
            "AudioBlock at binding 0:\n{wgsl}"
        );
        assert!(
            wgsl.contains("struct IsfUniforms"),
            "IsfUniforms for scalar inputs:\n{wgsl}"
        );
        assert!(
            wgsl.contains("@binding(2)"),
            "ISF uniform block at binding 2:\n{wgsl}"
        );
        assert!(wgsl.contains("isf.zoom"), "uniform read:\n{wgsl}");
    }

    #[test]
    fn test_transpile_isf_rejects_unsupported() {
        let source = "garbage that is not an ISF/GLSL shader";
        let result = transpile_isf(source);
        assert!(result.is_err());
    }
}
