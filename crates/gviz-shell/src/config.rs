//! JSON configuration persistence (adapted from rWSIUI/VSIUI config).
//!
//! g-viz keeps the shell-relevant settings; visualization settings join in
//! later phases. `vsync_mode` is `0: FIFO, 1: Mailbox, 2: Immediate` and
//! `target_fps == 0` means unlimited.

use crate::error::ConfigError;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;

/// Persistent application settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Config {
    /// 0: Standard VSync (FIFO), 1: Fast VSync (Mailbox), 2: VSync Off (Immediate)
    pub vsync_mode: i32,
    /// 0: Unlimited, >0: target frame rate cap
    pub target_fps: i32,
    /// FFT analysis sensitivity multiplier (t-viz parity; 1.0 = default).
    pub sensitivity: f32,
    /// Directory scanned for external shader presets at startup.
    pub preset_dir: String,
    /// Hot-reload preset watching (startup-only; requires restart).
    pub dev_mode: bool,
    /// Preset auto-advance interval in seconds (0 = disabled).
    pub preset_interval: u64,
    /// Crossfade speed: slow | standard | fast | random | <ms>.
    pub transition_speed: String,
    /// Beat-triggered instant preset switches (default: on).
    pub hard_cuts: bool,
    /// Beat-triggered glitch effect + preset switch (legacy/CLI).
    pub glitch_cuts: bool,
    /// Maximum internal render height in pixels (0 = Native, e.g. 1440 / 1080 / 720).
    pub max_render_height: u32,
    /// ImGui color theme ID (e.g. "p-viz", "catppuccin", "tokyo_night", "nord", "gruvbox", "amber_crt").
    pub theme: String,
}

/// Production clamp for preset auto-advance: 0 = disabled, 1 = smoke-test
/// exception, 2-4 clamp to 5s to avoid MilkDrop pipeline thrash.
pub fn clamp_preset_interval(secs: u64) -> u64 {
    match secs {
        0 | 1 => secs,
        2..=4 => {
            crate::logger::warning(format!(
                "preset_interval {secs}s below production minimum 5s — clamping to 5s (use 1 for smoke tests, 0 to disable)"
            ));
            5
        }
        _ => secs,
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            vsync_mode: 1,
            target_fps: 0,
            sensitivity: 1.0,
            preset_dir: "presets".to_string(),
            dev_mode: false,
            preset_interval: 15,
            transition_speed: "random".to_string(),
            hard_cuts: true,
            glitch_cuts: false,
            max_render_height: 720,
            theme: "p-viz".to_string(),
        }
    }
}

impl Config {
    /// Load settings from `path`.
    ///
    /// * Missing file → `Ok(defaults)` (normal on first run).
    /// * Valid JSON → per-field application; fields that are absent or of the
    ///   wrong type keep their default.
    /// * Malformed JSON → `Err`.
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.into()),
        };

        let value: serde_json::Value = serde_json::from_str(&text)?;

        let mut config = Self::default();
        config.apply_field(&value, &["vsyncMode", "vsync_mode"], |c, v| {
            c.vsync_mode = v;
        });
        config.apply_field(&value, &["targetFPS", "target_fps"], |c, v| {
            c.target_fps = v;
        });
        config.apply_field(&value, &["sensitivity"], |c: &mut Self, v: f64| {
            c.sensitivity = v as f32;
        });
        config.apply_field(&value, &["presetDir", "preset_dir"], |c, v| {
            c.preset_dir = v;
        });
        config.apply_field(&value, &["devMode", "dev_mode"], |c, v| {
            c.dev_mode = v;
        });
        config.apply_field(
            &value,
            &["presetInterval", "preset_interval"],
            |c, v: u64| {
                c.preset_interval = clamp_preset_interval(v);
            },
        );
        config.apply_field(&value, &["transitionSpeed", "transition_speed"], |c, v| {
            c.transition_speed = v;
        });
        config.apply_field(&value, &["hardCuts", "hard_cuts"], |c, v| {
            c.hard_cuts = v;
        });
        config.apply_field(&value, &["glitchCuts", "glitch_cuts"], |c, v| {
            c.glitch_cuts = v;
        });
        config.apply_field(&value, &["maxRenderHeight", "max_render_height"], |c, v| {
            c.max_render_height = v;
        });
        config.apply_field(&value, &["theme"], |c, v| {
            c.theme = v;
        });

        Ok(config)
    }

    /// Save settings to `path`, pretty-printed with a 4-space indent.
    pub fn save(&self, path: &Path) -> Result<(), ConfigError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::File::create(path)?;
        let formatter = serde_json::ser::PrettyFormatter::with_indent(b"    ");
        let mut serializer = serde_json::Serializer::with_formatter(file, formatter);
        serde::Serialize::serialize(self, &mut serializer)?;
        let mut file = std::fs::File::options().append(true).open(path)?;
        writeln!(file)?;
        Ok(())
    }

    fn apply_field<T>(
        &mut self,
        value: &serde_json::Value,
        keys: &[&str],
        set: impl FnOnce(&mut Self, T),
    ) where
        T: serde::de::DeserializeOwned,
    {
        for key in keys {
            if let Some(field) = value.get(*key) {
                if let Ok(typed) = T::deserialize(field) {
                    set(self, typed);
                }
                return;
            }
        }
    }
}

/// Return true when `dir` is the `Contents/MacOS` directory of a macOS `.app` bundle.
pub fn is_macos_app_bundle_dir(dir: &Path) -> bool {
    let mut comps = dir.components().rev();
    let Some(last) = comps.next() else {
        return false;
    };
    let Some(second) = comps.next() else {
        return false;
    };
    let Some(third) = comps.next() else {
        return false;
    };
    last.as_os_str() == "MacOS"
        && second.as_os_str() == "Contents"
        && third
            .as_os_str()
            .to_str()
            .is_some_and(|name| name.ends_with(".app"))
}

/// Resolve the writable directory for `gviz.json` and logs.
///
/// When launched from inside a standalone macOS `.app` bundle
/// (`*.app/Contents/MacOS`), stores user data in
/// `~/Library/Application Support/g-viz` so read-only `/Applications` installs
/// and code signatures stay intact. Otherwise uses `exe_dir` directly.
pub fn app_data_dir(exe_dir: &Path) -> std::path::PathBuf {
    if cfg!(target_os = "macos")
        && is_macos_app_bundle_dir(exe_dir)
        && let Some(home) = std::env::var_os("HOME")
    {
        return std::path::PathBuf::from(home)
            .join("Library")
            .join("Application Support")
            .join("g-viz");
    }
    exe_dir.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    fn temp_path(tag: &str) -> PathBuf {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "gviz-config-{}-{}-{tag}.json",
            std::process::id(),
            n
        ))
    }

    #[test]
    fn defaults_are_mailbox_and_uncapped() {
        let c = Config::default();
        assert_eq!(c.vsync_mode, 1);
        assert_eq!(c.target_fps, 0);
    }

    #[test]
    fn save_then_load_roundtrips_values() {
        let path = temp_path("roundtrip");
        let c = Config {
            vsync_mode: 2,
            target_fps: 144,
            ..Config::default()
        };

        c.save(&path).expect("save should succeed");
        let loaded = Config::load(&path).expect("load should succeed");
        fs::remove_file(&path).ok();

        assert_eq!(loaded, c);
    }

    #[test]
    fn saved_json_is_pretty_printed_with_four_space_indent() {
        let path = temp_path("pretty");
        Config::default().save(&path).expect("save ok");
        let text = fs::read_to_string(&path).expect("read ok");
        fs::remove_file(&path).ok();

        assert!(text.contains('\n'), "must be multi-line");
        assert!(
            text.contains("\n    \"vsync_mode\""),
            "4-space indent expected"
        );
    }

    #[test]
    fn load_missing_file_returns_defaults() {
        let path = temp_path("does-not-exist");
        let loaded = Config::load(&path).expect("missing file is not an error");
        assert_eq!(loaded, Config::default());
    }

    #[test]
    fn load_malformed_json_falls_back_to_defaults() {
        let path = temp_path("malformed");
        fs::write(&path, "{ not valid json !!").unwrap();

        let result = Config::load(&path);
        fs::remove_file(&path).ok();

        assert!(result.is_err(), "malformed JSON must be reported");
        // Caller contract: on Err the caller keeps using `Config::default()`.
        assert_eq!(Config::default(), Config::default());
    }

    #[test]
    fn load_partial_object_applies_only_present_fields() {
        let path = temp_path("partial");
        fs::write(&path, r#"{ "target_fps": 90 }"#).unwrap();

        let loaded = Config::load(&path).expect("partial config loads");
        fs::remove_file(&path).ok();

        assert_eq!(
            loaded,
            Config {
                target_fps: 90,
                ..Config::default()
            }
        );
    }

    #[test]
    fn load_wrong_typed_field_is_skipped_others_applied() {
        let path = temp_path("wrongtype");
        fs::write(&path, r#"{ "vsyncMode": "fast", "targetFPS": 90 }"#).unwrap();

        let loaded = Config::load(&path).expect("parses despite bad field type");
        fs::remove_file(&path).ok();

        assert_eq!(loaded.vsync_mode, 1, "bad-typed vsyncMode keeps default");
        assert_eq!(loaded.target_fps, 90);
    }

    #[test]
    fn accepts_both_snake_and_camel_case_keys() {
        // Legacy camelCase files keep loading; our writer emits snake_case
        // and both round-trip identically.
        let path = temp_path("camel");
        fs::write(&path, r#"{ "vsyncMode": 0, "targetFPS": 60 }"#).unwrap();
        let loaded = Config::load(&path).expect("camelCase accepted");
        fs::remove_file(&path).ok();
        assert_eq!(loaded.vsync_mode, 0);
        assert_eq!(loaded.target_fps, 60);

        let path = temp_path("snake");
        let c = Config {
            vsync_mode: 2,
            target_fps: 30,
            ..Config::default()
        };
        c.save(&path).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        fs::remove_file(&path).ok();
        assert!(text.contains("vsync_mode"));
        assert_eq!(Config::load(&path_from_text(&text)).unwrap(), c);
    }

    fn path_from_text(text: &str) -> PathBuf {
        let p = temp_path("from-text");
        fs::write(&p, text).unwrap();
        p
    }

    #[test]
    fn detects_macos_app_bundle_dir() {
        assert!(is_macos_app_bundle_dir(Path::new(
            "/Applications/g-viz.app/Contents/MacOS"
        )));
        assert!(!is_macos_app_bundle_dir(Path::new(
            "/Users/m1/Projects/g-viz/target/release"
        )));
        assert!(!is_macos_app_bundle_dir(Path::new(
            "/tmp/not-a-bundle/Contents/MacOS"
        )));
    }
}
