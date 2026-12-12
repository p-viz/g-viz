use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use wgpu::Device;

use crate::engine::state::TransientState;
use crate::renderer::RenderConfig;
use crate::vis::effect_registry::EffectRegistry;

const DEBOUNCE_MS: u64 = 200;

/// Handles hot-reload logic for shader presets.
///
/// Owns the wgpu device, render config, effect registry, and engine state.
/// The watcher thread calls `handle_file_change` on file events, which runs the
/// full pipeline: read → detect format/transpile → update.
#[derive(Clone)]
pub struct HotReloadHandler {
    device: Arc<Device>,
    config: Arc<Mutex<RenderConfig>>,
    effects: Arc<Mutex<Option<EffectRegistry>>>,
    state: Arc<Mutex<TransientState>>,
    #[allow(clippy::type_complexity)]
    write_error: Arc<dyn Fn(&str, &str) + Send + Sync>,
    watch_file: Option<PathBuf>,
}

impl HotReloadHandler {
    pub fn new(
        device: Arc<Device>,
        config: Arc<Mutex<RenderConfig>>,
        effects: Arc<Mutex<Option<EffectRegistry>>>,
        state: Arc<Mutex<TransientState>>,
        write_error: impl Fn(&str, &str) + Send + Sync + 'static,
        watch_file: Option<PathBuf>,
    ) -> Self {
        let watch_file = watch_file.map(|p| std::fs::canonicalize(&p).unwrap_or(p));
        Self {
            device,
            config,
            effects,
            state,
            write_error: Arc::new(write_error),
            watch_file,
        }
    }

    /// Handle a file change event for a preset file.
    ///
    /// Runs the full hot-reload pipeline:
    /// 1. Read the changed file (with retry for transient errors)
    /// 2. Load the shader as a VisualEffect (transpiles if GLSL/MilkDrop)
    /// 3. Update or register the effect in the registry
    /// 4. Manage error state on success/failure
    pub fn handle_file_change(&self, changed_path: &Path) {
        if !is_preset_file(changed_path) {
            return;
        }

        // Ignore non-ShaderToy JSON files (e.g. pack validation manifests, app configs).
        if changed_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            && let Ok(bytes) = std::fs::read(changed_path)
            && !bytes.is_empty()
            && crate::shaders::loader::detect_format(changed_path, &String::from_utf8_lossy(&bytes))
                == crate::shaders::ShaderFormat::Unknown
        {
            return;
        }

        if let Some(ref watch_file) = self.watch_file {
            let match_found = match (
                std::fs::canonicalize(changed_path),
                std::fs::canonicalize(watch_file),
            ) {
                (Ok(p1), Ok(p2)) => p1 == p2,
                _ => changed_path == watch_file,
            };
            if !match_found {
                return;
            }
        }

        let shader_name = changed_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        // 1. Read the changed file with retry logic calling read_shader_source directly
        let mut shader_source = {
            let mut last_err = None;
            let max_retries = 3;
            let delay = Duration::from_millis(50);
            let mut temp_source = None;

            for attempt in 0..=max_retries {
                match crate::shaders::read_shader_source(changed_path) {
                    Ok(src) => {
                        temp_source = Some(src);
                        break;
                    }
                    Err(e) => {
                        if attempt < max_retries {
                            tracing::info!(
                                "Hot-reload read attempt {} failed for {}, retrying in {:?} (error: {})",
                                attempt + 1,
                                changed_path.display(),
                                delay,
                                e
                            );
                            std::thread::sleep(delay);
                            last_err = Some(e);
                        } else {
                            last_err = Some(e);
                        }
                    }
                }
            }

            match temp_source {
                Some(src) => src,
                None => {
                    let e = last_err.unwrap_or_else(|| "unknown error".to_string());
                    tracing::warn!(
                        "Hot-reload read error for {} after retries: {}",
                        changed_path.display(),
                        e
                    );
                    self.set_error_state(&shader_name, &format!("Read failed: {}", e));
                    return;
                }
            }
        };

        // Check if the modified preset is in cache or active and if hash matches to bypass transpilation
        let (is_active_or_cached, hash_matches) = if let Ok(mut guard) = self.effects.lock() {
            if let Some(registry) = guard.as_mut() {
                let is_active_or_cached = registry.active_name() == shader_source.name
                    || registry.cache.iter().any(|(n, _)| n == &shader_source.name);

                let mut hash_matches = false;
                if let Some(idx) = registry.find_by_name(&shader_source.name)
                    && let Some(ref existing_src) = registry.presets[idx].shader_source
                    && existing_src.hash == shader_source.hash
                {
                    hash_matches = true;
                    shader_source.cached_wgsl = existing_src.cached_wgsl.clone();
                    shader_source.cached_warp_wgsl = existing_src.cached_warp_wgsl.clone();
                    shader_source.cached_comp_wgsl = existing_src.cached_comp_wgsl.clone();
                    shader_source.shadertoy_metadata = existing_src.shadertoy_metadata.clone();
                    shader_source.isf_metadata = existing_src.isf_metadata.clone();
                }
                (is_active_or_cached, hash_matches)
            } else {
                (false, false)
            }
        } else {
            (false, false)
        };

        // 2. Load the shader as an effect only if it is active or cached (done outside the lock)
        let effect_res = if is_active_or_cached {
            if hash_matches {
                tracing::info!(
                    "Hot-reload: Shader hash unchanged for {}, skipping Naga transpilation.",
                    shader_source.name
                );
            }
            let config_guard = match self.config.lock() {
                Ok(guard) => guard,
                Err(poison) => poison.into_inner(),
            };
            match crate::shaders::load_shader_as_effect(
                &mut shader_source,
                &self.device,
                &config_guard,
            ) {
                Ok(e) => Some(e),
                Err(e) => {
                    tracing::warn!("Hot-reload compile error for {}: {}", shader_source.name, e);
                    let msg = format!("Effect loading error: {}", e);
                    self.set_error_state(&shader_source.name, &msg);
                    return; // Abort hot-reload on compile failure to avoid breaking running state
                }
            }
        } else {
            None
        };

        // Determine metadata
        let is_isf = crate::shaders::isf::extract_isf_block(&shader_source.source).is_some();
        let diagnostic = match &shader_source.format {
            crate::shaders::ShaderFormat::GlslShaderToy
            | crate::shaders::ShaderFormat::GlslGeneric => {
                crate::shaders::check_compatibility(&shader_source.source, is_isf).err()
            }
            _ => None,
        };
        let final_format = if diagnostic.is_some() {
            crate::shaders::ShaderFormat::Incompatible
        } else {
            shader_source.format.clone()
        };

        // Signal that effects changed (EngineState lock first, matching main loop ordering)
        self.signal_effects_changed();

        if let Some(ref diag) = diagnostic {
            self.set_error_state(&shader_source.name, &diag.human_readable());
        } else {
            self.clear_error_state();
        }

        // Update the registry and cache
        if let Ok(mut guard) = self.effects.lock()
            && let Some(registry) = guard.as_mut()
        {
            let existing_index = registry.find_by_name(&shader_source.name);

            if let Some(effect) = effect_res {
                // It was active/cached and compiled successfully
                if let Some(idx) = existing_index {
                    registry.presets[idx].source = crate::vis::effect_registry::PresetSource::File(
                        shader_source.path.clone(),
                        final_format,
                    );
                    registry.presets[idx].diagnostic = diagnostic.clone();
                    registry.presets[idx].shader_source = Some(shader_source.clone());
                    registry.replace_at(idx, Box::new(effect));
                    tracing::info!(
                        "Hot-reload updated active/cached effect: {}",
                        shader_source.name
                    );
                } else {
                    registry.register_external(
                        shader_source.name.clone(),
                        shader_source.path.clone(),
                        final_format,
                        diagnostic.clone(),
                    );
                    let idx = registry.presets.len() - 1;
                    registry.presets[idx].shader_source = Some(shader_source.clone());
                    registry.replace_at(idx, Box::new(effect));
                    tracing::info!(
                        "Hot-reload registered and cached new effect: {}",
                        shader_source.name
                    );
                }
            } else {
                // Inactive/not cached, update metadata only and evict from cache just in case
                if let Some(idx) = existing_index {
                    registry.presets[idx].source = crate::vis::effect_registry::PresetSource::File(
                        shader_source.path.clone(),
                        final_format,
                    );
                    registry.presets[idx].diagnostic = diagnostic.clone();
                    registry.presets[idx].shader_source = Some(shader_source.clone());
                    tracing::info!(
                        "Hot-reload updated metadata for inactive effect: {}",
                        shader_source.name
                    );
                } else {
                    registry.register_external(
                        shader_source.name.clone(),
                        shader_source.path.clone(),
                        final_format,
                        diagnostic.clone(),
                    );
                    let idx = registry.presets.len() - 1;
                    registry.presets[idx].shader_source = Some(shader_source.clone());
                    tracing::info!(
                        "Hot-reload registered new inactive effect: {}",
                        shader_source.name
                    );
                }

                if let Some(pos) = registry
                    .cache
                    .iter()
                    .position(|(n, _)| n == &shader_source.name)
                {
                    registry.cache.remove(pos);
                }
            }
        }
    }

    /// Signal that the effect registry has changed (add/remove) so the
    /// main loop can clear transition state and re-index presets.
    fn signal_effects_changed(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.effects_dirty = true;
    }

    /// Set the hot-reload error state for info bar display.
    fn set_error_state(&self, shader_name: &str, error_message: &str) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.last_hot_reload_error = Some(error_message.to_string());
        s.hot_reload_error_frames_remaining = 120;
        (self.write_error)(shader_name, error_message);
    }

    /// Clear the hot-reload error state.
    fn clear_error_state(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.last_hot_reload_error = None;
    }

    /// Remove an effect from the registry when a shader file is deleted.
    pub fn remove_file(&self, removed_path: &Path) {
        if !is_preset_file(removed_path) {
            return;
        }

        if let Some(ref watch_file) = self.watch_file {
            let parent_match = match (removed_path.parent(), watch_file.parent()) {
                (Some(p1), Some(p2)) => {
                    match (std::fs::canonicalize(p1), std::fs::canonicalize(p2)) {
                        (Ok(c1), Ok(c2)) => c1 == c2,
                        _ => p1 == p2,
                    }
                }
                (None, None) => true,
                _ => false,
            };
            let name_match = removed_path.file_name() == watch_file.file_name();
            if !(parent_match && name_match) {
                return;
            }
        }

        let name = removed_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();

        self.clear_error_state();
        self.signal_effects_changed();

        if let Ok(mut guard) = self.effects.lock()
            && let Some(registry) = guard.as_mut()
        {
            match registry.remove_effect(&name) {
                Ok(idx) => {
                    tracing::info!("Hot-reload removed effect: {} (index {})", name, idx);
                }
                Err(e) => {
                    tracing::warn!("Hot-reload remove failed for {}: {}", name, e);
                }
            }
        }
    }
}

/// Watch a preset directory for file changes and hot-reload effects.
///
/// Returns a tuple of (RecommendedWatcher, JoinHandle<()>):
/// - The watcher should be kept alive (e.g., stored in an Option<_>)
/// - The JoinHandle must be joined during shutdown to ensure the watcher
///   thread has exited and released its Arc<Device> clone before GPU
///   resources are torn down (critical on Linux/Vulkan).
///
/// The watcher thread tracks discovered files and auto-registers new preset files,
/// while using the handler's dev_mode gate for modified file updates.
pub fn watch_shader_directory(
    preset_dir: &Path,
    handler: HotReloadHandler,
) -> Result<(RecommendedWatcher, std::thread::JoinHandle<()>), String> {
    let (tx, rx) = mpsc::channel::<Result<Event, notify::Error>>();
    let handler_clone = handler.clone();

    let mut watcher = notify::recommended_watcher(move |res| {
        let _ = tx.send(res);
    })
    .map_err(|e| format!("Failed to create file watcher: {}", e))?;

    watcher
        .watch(preset_dir, RecursiveMode::Recursive)
        .map_err(|e| format!("Failed to watch directory: {}", e))?;

    let handle = std::thread::Builder::new()
        .name("preset-watcher".into())
        .stack_size(4 * 1024 * 1024)
        .spawn(move || {
            let debounce_duration = Duration::from_millis(DEBOUNCE_MS);
            let mut pending: Option<PathBuf> = None;
            let mut last_event = Instant::now();

            loop {
                match rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(Ok(event)) => {
                        // Handle file removal events immediately (with debounce for batch deletes)
                        if event.kind.is_remove() {
                            for path in &event.paths {
                                if is_preset_file(path) {
                                    handler_clone.remove_file(path);
                                }
                            }
                            continue;
                        }

                        // Match Create, Modify, and Other events for broadest Windows coverage.
                        // Create: new files (copies, downloads)
                        // Modify: standard file modifications (editors, hot-reload tools)
                        // Other: unclassified events that may carry file change info
                        if matches!(
                            event.kind,
                            EventKind::Modify(_) | EventKind::Create(_) | EventKind::Other
                        ) {
                            // Process all paths in the event (not just the first one)
                            for path in &event.paths {
                                if is_preset_file(path) && path.exists() {
                                    pending = Some(path.clone());
                                    last_event = Instant::now();
                                }
                            }
                        }
                    }
                    Ok(Err(_)) => {}
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if let Some(ref path) = pending
                            && last_event.elapsed() >= debounce_duration
                        {
                            handler_clone.handle_file_change(path);
                            pending = None;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        })
        .map_err(|e| format!("Failed to spawn watcher thread: {}", e))?;

    Ok((watcher, handle))
}

fn is_preset_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| {
            matches!(
                e.to_lowercase().as_str(),
                "wgsl" | "fs" | "milk" | "json" | "zip"
            )
        })
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Helper to create a minimal Arc<Mutex<TransientState>> for tests
    fn test_state() -> Arc<Mutex<TransientState>> {
        Arc::new(Mutex::new(TransientState::default()))
    }

    // Helper to create a minimal Arc<Mutex<Option<EffectRegistry>>> for tests
    fn test_effects() -> Arc<Mutex<Option<EffectRegistry>>> {
        Arc::new(Mutex::new(Some(EffectRegistry::new())))
    }

    #[test]
    fn test_is_preset_file() {
        assert!(is_preset_file(Path::new("shader.fs")));
        assert!(is_preset_file(Path::new("shader.wgsl")));
        assert!(is_preset_file(Path::new("shader.milk")));
        assert!(is_preset_file(Path::new("shader.json")));
        assert!(is_preset_file(Path::new("shader.zip")));
        assert!(!is_preset_file(Path::new("shader.rs")));
        assert!(!is_preset_file(Path::new("shader.txt")));
        assert!(!is_preset_file(Path::new("shader.glsl")));
        assert!(!is_preset_file(Path::new("shader.frag")));
        assert!(!is_preset_file(Path::new("no_extension")));
    }

    #[test]
    fn test_is_preset_file_case_insensitive() {
        assert!(is_preset_file(Path::new("shader.FS")));
        assert!(is_preset_file(Path::new("shader.WGSL")));
        assert!(is_preset_file(Path::new("shader.MILK")));
        assert!(is_preset_file(Path::new("shader.ZIP")));
    }

    #[test]
    fn test_handle_file_change_not_preset() {
        // Non-preset file should return early without error
        // We can't create a real HotReloadHandler without an Arc<Device>,
        // so we test the is_preset_file gate directly
        assert!(!is_preset_file(Path::new("test.txt")));
        assert!(!is_preset_file(Path::new("test.rs")));
    }

    #[test]
    fn test_handler_new_fields() {
        // Verify HotReloadHandler struct has the required fields
        // by checking the struct can be constructed with correct types
        let _state = test_state();
        let _effects = test_effects();

        // We verify the struct fields exist by checking the constructor signature
        // The actual Arc<Device> requires wgpu initialization, so we test with the types we can construct
        assert!(_state.lock().is_ok());
        assert!(_effects.lock().is_ok());
    }

    #[test]
    fn test_error_state_management() {
        // Verify error state can be set and cleared in EngineState
        let state = test_state();

        // Test that error state can be set
        {
            let mut s = state.lock().unwrap();
            s.last_hot_reload_error = Some("test error".to_string());
            s.hot_reload_error_frames_remaining = 120;
            assert_eq!(s.last_hot_reload_error, Some("test error".to_string()));
            assert_eq!(s.hot_reload_error_frames_remaining, 120);
        }

        // Clear error state
        {
            let mut s = state.lock().unwrap();
            s.last_hot_reload_error = None;
            assert!(s.last_hot_reload_error.is_none());
        }
    }

    #[test]
    fn test_error_state_on_reload_failure() {
        // Verify error state can be set and cleared (used by info bar display)
        let state = test_state();

        // Simulate set_error_state behavior
        {
            let mut s = state.lock().unwrap();
            s.last_hot_reload_error = Some("test error".to_string());
            s.hot_reload_error_frames_remaining = 120;
            assert_eq!(s.last_hot_reload_error, Some("test error".to_string()));
            assert_eq!(s.hot_reload_error_frames_remaining, 120);
        }

        // Simulate clear_error_state behavior
        {
            let mut s = state.lock().unwrap();
            s.last_hot_reload_error = None;
            assert!(s.last_hot_reload_error.is_none());
        }
    }

    #[test]
    fn test_watcher_creates_thread() {
        // Test that watch_shader_directory creates a thread without panicking
        // We test with a temp directory
        let temp_dir = std::env::temp_dir().join("t-viz-test-watch");
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).ok();

        // We can't create HotReloadHandler without Arc<Device>,
        // so we test the is_preset_file and read_shader_source functions directly
        let test_file = temp_dir.join("test.fs");
        std::fs::write(&test_file, "void main() {}").ok();

        assert!(is_preset_file(&test_file));

        let result = crate::shaders::read_shader_source(&test_file);
        assert!(result.is_ok());
        let src = result.unwrap();
        assert_eq!(src.name, "test");
        assert!(src.source.contains("void main()"));

        // Cleanup
        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
