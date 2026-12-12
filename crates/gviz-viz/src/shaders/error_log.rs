use std::fs;
use std::io::Write;
use std::path::Path;

/// Stage of the transpilation pipeline at which a shader error occurred.
/// Used to diagnose where a failure originated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShaderStage {
    #[default]
    /// Unknown / unspecified.
    Unknown,
    /// Reading the source file from disk.
    Read,
    /// Parsing the source format (e.g. .milk, .frag, .json).
    Parse,
    /// Translating HLSL→GLSL (MilkDrop only).
    Hlsl,
    /// Per-pixel preprocessing (MilkDrop only).
    Preprocess,
    /// Warp shader pass GLSL→WGSL (MilkDrop only).
    Warp,
    /// Composite shader pass GLSL→WGSL (MilkDrop only).
    Comp,
    /// Per-pixel fragment shader GLSL→WGSL (MilkDrop only).
    PerPixel,
    /// Final wgpu pipeline creation / runtime init.
    Pipeline,
    /// Internal effect registry bookkeeping.
    Registry,
}

impl ShaderStage {
    /// Short stable identifier for log entries.
    pub fn as_str(&self) -> &'static str {
        match self {
            ShaderStage::Read => "read",
            ShaderStage::Parse => "parse",
            ShaderStage::Hlsl => "hlsl",
            ShaderStage::Preprocess => "preprocess",
            ShaderStage::Warp => "warp",
            ShaderStage::Comp => "comp",
            ShaderStage::PerPixel => "per_pixel",
            ShaderStage::Pipeline => "pipeline",
            ShaderStage::Registry => "registry",
            ShaderStage::Unknown => "unknown",
        }
    }
}

impl std::str::FromStr for ShaderStage {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "read" => Ok(ShaderStage::Read),
            "parse" => Ok(ShaderStage::Parse),
            "hlsl" => Ok(ShaderStage::Hlsl),
            "preprocess" => Ok(ShaderStage::Preprocess),
            "warp" => Ok(ShaderStage::Warp),
            "comp" => Ok(ShaderStage::Comp),
            "per_pixel" => Ok(ShaderStage::PerPixel),
            "pipeline" => Ok(ShaderStage::Pipeline),
            "registry" => Ok(ShaderStage::Registry),
            _ => Ok(ShaderStage::Unknown),
        }
    }
}

/// Structured context for a shader error.
///
/// Carries the stage at which the failure occurred, the source file (for
/// reproduction), and the 1-based line/column of the Naga span (when known).
#[derive(Debug, Clone, Default)]
pub struct ShaderErrorContext {
    pub stage: ShaderStage,
    /// Path to the .milk / .frag / .json file (relative to CWD or absolute).
    pub source: Option<String>,
    /// 1-based line in the original (or post-preamble) GLSL source. `None` if unknown.
    pub line: Option<u32>,
    /// 1-based column in the original GLSL source. `None` if unknown.
    pub col: Option<u32>,
}

impl ShaderErrorContext {
    /// Convenience constructor with just the stage.
    pub fn stage(stage: ShaderStage) -> Self {
        Self {
            stage,
            ..Default::default()
        }
    }

    /// Convenience constructor with stage + source path.
    pub fn for_file(stage: ShaderStage, source: impl Into<String>) -> Self {
        Self {
            stage,
            source: Some(source.into()),
            ..Default::default()
        }
    }
}

/// Write a single error entry to shader-errors.log next to the binary.
///
/// Format: `name | stage=<stage> | source=<path> | line=<n> | col=<n> | reason=<message>`
/// (older entries written by the previous format with `name -> reason` are
/// still readable by humans — they just lack the structured fields.)
///
/// Creates the file if it doesn't exist.
pub fn write_error_entry(
    preset_name: &str,
    reason: &str,
    ctx: Option<&ShaderErrorContext>,
) -> std::io::Result<()> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "Cannot determine binary directory",
            )
        })?;

    let data_dir = gviz_shell::config::app_data_dir(&exe_dir);
    let _ = fs::create_dir_all(&data_dir);
    let log_path = data_dir.join("shader-errors.log");

    // Truncate if log exceeds 1 MB to prevent silent disk fill
    if log_path.exists()
        && let Ok(meta) = fs::metadata(&log_path)
        && meta.len() > 10_241_024
    {
        fs::OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&log_path)?;
    }

    let entry = format!("{}\n", entry_line(preset_name, reason, ctx));
    fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)?
        .write_all(entry.as_bytes())?;

    Ok(())
}

/// Write a shader error entry; on failure, emit a tracing::warn so the
/// user gets a signal that shader-errors.log is unwritable (e.g. when
/// the binary directory is not user-writable).
///
/// This is the preferred call site for production code paths.
pub fn log_shader_error(preset_name: &str, reason: &str) {
    log_shader_error_with(preset_name, reason, None);
}

/// Like [`log_shader_error`] but with structured context.
pub fn log_shader_error_with(preset_name: &str, reason: &str, ctx: Option<&ShaderErrorContext>) {
    if let Err(e) = write_error_entry(preset_name, reason, ctx) {
        tracing::warn!(
            "Failed to write shader-errors.log entry for '{}': {}",
            preset_name,
            e
        );
    }
}

use regex::Regex;
use std::sync::LazyLock;

static RE_LINE_COL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bline\s*[:\s]\s*(\d+)\b(?:\s*,\s*\bcol\s*[:\s]\s*(\d+)\b)?").unwrap()
});

/// Format a single error entry line.
/// Strips newlines, carriage returns, and pipe characters from each field
/// to prevent log injection or accidental field escaping.
fn entry_line(preset_name: &str, reason: &str, ctx: Option<&ShaderErrorContext>) -> String {
    let clean = |s: &str| -> String {
        s.chars()
            .filter(|c| *c != '\n' && *c != '\r' && *c != '|')
            .collect()
    };
    let clean_name = clean(preset_name);
    let clean_reason = clean(reason);

    // Auto-detect line/col from reason
    let mut detected_line = None;
    let mut detected_col = None;
    if let Some(caps) = RE_LINE_COL.captures(reason) {
        if let Some(m) = caps.get(1) {
            detected_line = m.as_str().parse::<u32>().ok();
        }
        if let Some(m) = caps.get(2) {
            detected_col = m.as_str().parse::<u32>().ok();
        }
    }

    let mut parts = vec![clean_name];
    if let Some(c) = ctx {
        parts.push(format!("stage={}", c.stage.as_str()));
        if let Some(src) = &c.source {
            parts.push(format!("source={}", clean(src)));
        }
        let line = c.line.or(detected_line);
        if let Some(l) = line {
            parts.push(format!("line={l}"));
        }
        let col = c.col.or(detected_col);
        if let Some(col_val) = col {
            parts.push(format!("col={col_val}"));
        }
        parts.push(format!("reason={clean_reason}"));
    } else if detected_line.is_some() || detected_col.is_some() {
        // Upgrade to structured context if line/col is found
        let mut new_ctx = ShaderErrorContext::stage(ShaderStage::Unknown);
        new_ctx.line = detected_line;
        new_ctx.col = detected_col;
        return entry_line(preset_name, reason, Some(&new_ctx));
    } else {
        // Backward-compatible legacy format.
        parts.push(format!("-> {clean_reason}"));
    }
    parts.join(" | ")
}

/// Truncate the error log file next to the binary, creating it if it doesn't exist.
/// Call this at the start of each run to get a fresh log.
pub fn clear_error_log() -> std::io::Result<()> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "Cannot determine binary directory",
            )
        })?;

    let data_dir = gviz_shell::config::app_data_dir(&exe_dir);
    let _ = fs::create_dir_all(&data_dir);
    let log_path = data_dir.join("shader-errors.log");
    fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&log_path)?;
    Ok(())
}

/// Best-effort extraction of a Naga span (`Span { start: S, end: E }`)
/// from a `Debug`-formatted error string. Used as a fallback when no
/// structured context is available (e.g. errors from non-MilkDrop paths).
pub fn extract_naga_span(reason: &str) -> Option<(u32, u32)> {
    let s_idx = reason.find("start: ")?;
    let s_rest = &reason[s_idx + "start: ".len()..];
    let s_end = s_rest.find(',')?;
    let start: u32 = s_rest[..s_end].trim().parse().ok()?;
    let e_idx = reason.find("end: ")?;
    let e_rest = &reason[e_idx + "end: ".len()..];
    let e_end = e_rest.find(|c: char| !c.is_ascii_digit())?;
    let end: u32 = e_rest[..e_end].trim().parse().ok()?;
    Some((start, end))
}

/// Helper for building context from a path and optional span.
pub fn context_for_path(stage: ShaderStage, path: &Path) -> ShaderErrorContext {
    ShaderErrorContext::for_file(stage, path.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_entry_line_format_legacy() {
        let line = entry_line("test.preset", "error reason", None);
        assert_eq!(line, "test.preset | -> error reason");
    }

    #[test]
    fn test_entry_line_format_structured() {
        let ctx = ShaderErrorContext {
            stage: ShaderStage::Warp,
            source: Some("presets/test.milk".to_string()),
            line: Some(42),
            col: Some(7),
        };
        let line = entry_line("test.preset", "error reason", Some(&ctx));
        assert_eq!(
            line,
            "test.preset | stage=warp | source=presets/test.milk | line=42 | col=7 | reason=error reason"
        );
    }

    #[test]
    fn test_entry_line_format_structured_no_line() {
        let ctx = ShaderErrorContext::stage(ShaderStage::Comp);
        let line = entry_line("test.preset", "err", Some(&ctx));
        assert_eq!(line, "test.preset | stage=comp | reason=err");
    }

    #[test]
    fn test_stage_as_str_roundtrip() {
        for stage in [
            ShaderStage::Read,
            ShaderStage::Parse,
            ShaderStage::Hlsl,
            ShaderStage::Preprocess,
            ShaderStage::Warp,
            ShaderStage::Comp,
            ShaderStage::PerPixel,
            ShaderStage::Pipeline,
            ShaderStage::Registry,
            ShaderStage::Unknown,
        ] {
            let parsed: ShaderStage = stage.as_str().parse().unwrap();
            assert_eq!(parsed, stage);
        }
    }

    #[test]
    fn test_entry_line_strips_pipes_and_newlines() {
        let ctx = ShaderErrorContext::for_file(ShaderStage::PerPixel, "src | with | pipes\n");
        let line = entry_line("shader|injected", "reason\ncrossed | with pipe", Some(&ctx));
        assert_eq!(
            line,
            "shaderinjected | stage=per_pixel | source=src  with  pipes | reason=reasoncrossed  with pipe"
        );
    }

    #[test]
    fn test_write_error_creates_log_next_to_exe() {
        let result = write_error_entry("test_shader", "test error message", None);
        assert!(result.is_ok());
    }

    #[test]
    fn test_write_error_appends() {
        let _ = write_error_entry("shader1", "error 1", None);
        let _ = write_error_entry("shader2", "error 2", None);
    }

    #[test]
    fn test_clear_error_log() {
        let result = clear_error_log();
        assert!(result.is_ok());
    }

    #[test]
    fn test_log_shader_error_does_not_panic_on_failure() {
        log_shader_error("test.preset", "test reason");
    }

    #[test]
    fn test_extract_naga_span_parses() {
        let s = r#"ParseErrors { errors: [Error { kind: Foo, meta: Span { start: 1234, end: 5678 } }] }"#;
        assert_eq!(extract_naga_span(s), Some((1234, 5678)));
    }

    #[test]
    fn test_extract_naga_span_returns_none_on_missing() {
        assert_eq!(extract_naga_span("no span here"), None);
    }

    #[test]
    fn test_legacy_entry_line_strips_carriage_returns() {
        let line = entry_line("shader\r", "reason\r\nnext", None);
        assert_eq!(line, "shader | -> reasonnext");
    }
}
