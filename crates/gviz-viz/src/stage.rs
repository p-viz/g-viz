//! The active visualization stage bridging the lifted effect/audio layers
//! onto the shell's [`gviz_shell::stage::Stage`] seam.
//!
//! Owns the [`EffectRegistry`] (built-ins + external presets discovered
//! from the configured directory), compiles presets on demand with an MRU
//! cache, drives neighbor prefetch, and optionally runs the hot-reload file
//! watcher (dev mode). Audio flows through the shared [`AudioEngine`] and
//! [`AudioAnalyzer`]; playback state is published for the overlay UI.

use crate::analysis::AudioAnalyzer;
use crate::audio::AudioEngine;
use crate::engine::state::TransientState;
use crate::fft::features::AudioFeatures;
use crate::renderer::RenderConfig;
use crate::shaders::ShaderFormat;
use crate::shaders::loader::discover_shaders_with_check;
use crate::vis::effect_registry::{EffectRegistry, PresetSource};
use crate::vis::effect_trait::VisualEffect;
use crate::vis::equaliser_bars::EqualiserBarsEffect;
use gviz_shell::stage::Stage;
use notify::RecommendedWatcher;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Audio source currently driving the visualization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Source {
    #[default]
    None,
    /// Local file playback (elapsed advances with playback).
    File,
    /// System-wide loopback capture.
    Loopback,
    /// Microphone input.
    Mic,
}

/// Snapshot of playback state published for the overlay UI each frame.
#[derive(Debug, Clone, Default)]
pub struct PlaybackStatus {
    pub playing: bool,
    pub elapsed: f64,
    pub duration: Option<f64>,
    pub track: String,
    pub codec: String,
    pub sample_rate: u32,
    pub source: Source,
    /// Active preset info for the browser UI.
    pub preset_name: String,
    pub preset_index: usize,
    pub preset_count: usize,
    pub preset_names: Vec<String>,
    /// Last hot-reload / compile error surfaced by the registry.
    pub last_error: Option<String>,
}

/// UI → stage commands, consumed once per frame by [`VizStage::update`].
#[derive(Debug, Default)]
pub struct StageCommands {
    /// Relative preset step (+1/-1); 0 = none.
    pub preset_dir: i32,
    /// Absolute preset selection.
    pub preset_set: Option<usize>,
}

/// Stage tuning shared between the overlay UI and [`VizStage`].
#[derive(Debug, Clone)]
pub struct StageSettings {
    /// FFT analysis sensitivity multiplier.
    pub sensitivity: f32,
}

impl Default for StageSettings {
    fn default() -> Self {
        Self { sensitivity: 1.0 }
    }
}

/// Handles shared between the overlay UI and the stage.
///
/// The UI issues transport commands directly on the engine, reads the
/// per-frame status snapshot, mutates live tuning, and enqueues preset
/// switches via the command channel.
#[derive(Clone)]
pub struct StageLinks {
    pub audio: Arc<Mutex<AudioEngine>>,
    pub status: Arc<Mutex<PlaybackStatus>>,
    pub settings: Arc<Mutex<StageSettings>>,
    pub commands: Arc<Mutex<StageCommands>>,
}

/// Shell-facing stage owning the preset registry, analyzer and audio link.
pub struct VizStage {
    device: Arc<wgpu::Device>,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    time: f32,
    last_delta: f32,
    analyzer: AudioAnalyzer,
    features: AudioFeatures,
    fallback: EqualiserBarsEffect,
    preset_dir: PathBuf,
    dev_mode: bool,
    registry: Arc<Mutex<Option<EffectRegistry>>>,
    transient: Arc<Mutex<TransientState>>,
    render_cfg_shared: Arc<Mutex<RenderConfig>>,
    _watcher: Option<RecommendedWatcher>,
    /// Deduplication guard so a failing preset logs once, not per frame.
    last_error_logged: Option<String>,
    /// Frames since the published preset-name list was refreshed.
    frames_since_name_refresh: u32,
    links: StageLinks,
}

impl VizStage {
    /// Build the stage against the shell's swapchain format and size.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        sensitivity: f32,
        preset_dir: &Path,
        dev_mode: bool,
        links: StageLinks,
    ) -> Self {
        let device = Arc::new(device);
        let render_config = RenderConfig {
            width: size.0.max(1),
            height: size.1.max(1),
            grid_width: 16,
            grid_height: 16,
            texture_format: format,
            transition_speed: crate::renderer::TransitionSpeed::Standard,
            grid_refresh_rate: 60,
            enable_profiling: false,
        };
        let render_cfg_shared = Arc::new(Mutex::new(render_config.clone()));

        // Always-initialized fallback used while a preset compiles or fails.
        let mut fallback = EqualiserBarsEffect::new();
        fallback.init(&device, &render_config);

        let transient: Arc<Mutex<TransientState>> = Arc::new(Mutex::new(TransientState::default()));
        let registry = Arc::new(Mutex::new(Some(Self::build_registry(preset_dir, dev_mode))));

        // Dev mode: watch the preset tree and recompile on change.
        let mut watcher = None;
        if dev_mode {
            let handler = crate::shaders::HotReloadHandler::new(
                Arc::clone(&device),
                Arc::clone(&render_cfg_shared),
                Arc::clone(&registry),
                Arc::clone(&transient),
                |title, msg| {
                    gviz_shell::logger::error(format!("Hot-reload {title}: {msg}"));
                },
                None,
            );
            match crate::shaders::watch_shader_directory(preset_dir, handler) {
                Ok((w, _handle)) => {
                    gviz_shell::logger::info(format!(
                        "Hot-reload: watching {}",
                        preset_dir.display()
                    ));
                    watcher = Some(w);
                }
                Err(e) => {
                    gviz_shell::logger::warning(format!("Hot-reload unavailable: {e}"));
                }
            }
        }

        let mut stage = Self {
            device,
            queue,
            format,
            width: size.0.max(1),
            height: size.1.max(1),
            time: 0.0,
            last_delta: 0.016,
            analyzer: AudioAnalyzer::new(sensitivity),
            features: AudioFeatures::default(),
            fallback,
            preset_dir: preset_dir.to_path_buf(),
            dev_mode,
            registry,
            transient,
            render_cfg_shared,
            _watcher: watcher,
            last_error_logged: None,
            frames_since_name_refresh: 0,
            links,
        };

        // Warm the first preset.
        let active = stage.registry_owned(|reg| reg.active_index());
        stage.apply_activation(active);
        let (name, count) = stage.registry_owned(|reg| (reg.active_name().to_string(), reg.len()));
        gviz_shell::logger::info(format!(
            "VizStage: '{name}' ready at {}x{} ({format:?}); {count} presets registered",
            stage.width, stage.height
        ));
        stage.prefetch_neighbors();
        stage
    }

    /// Build a fresh registry: built-ins plus external discovery.
    ///
    /// "decrunching" is deliberately not registered as a preset — like
    /// t-viz, it is beat-cut infrastructure only.
    fn build_registry(preset_dir: &Path, dev_mode: bool) -> EffectRegistry {
        let mut registry = EffectRegistry::new();
        registry.register_builtin("Equaliser Bars", PresetSource::BuiltInEqualiser);
        registry.register_builtin("Spectrogram", PresetSource::BuiltInSpectrogram);
        registry.set_dev_mode(dev_mode);

        let discovered = discover_shaders_with_check(preset_dir);
        if discovered.is_empty() {
            gviz_shell::logger::info(format!(
                "No external preset files found in {}",
                preset_dir.display()
            ));
        }
        let mut skipped = 0usize;
        for (path, format, diagnostic) in discovered {
            let mut name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string();
            if let Some(json_name) = crate::shaders::loader::try_extract_json_name(&path) {
                name = json_name;
            }
            if format == ShaderFormat::Incompatible {
                if let Some(diag) = diagnostic {
                    gviz_shell::logger::warning(format!(
                        "Skipping {}: {}",
                        path.display(),
                        diag.human_readable()
                    ));
                } else {
                    gviz_shell::logger::warning(format!(
                        "Skipping {}: incompatible shader",
                        path.display()
                    ));
                }
                skipped += 1;
                continue;
            }
            registry.register_external(name, path, format, diagnostic);
        }
        gviz_shell::logger::info(format!(
            "Presets: {} registered ({skipped} skipped)",
            registry.len()
        ));
        registry
    }

    /// Run an owned-data read against the registry.
    fn registry_owned<T>(&self, f: impl FnOnce(&mut EffectRegistry) -> T) -> T {
        let mut guard = self.registry.lock().expect("registry mutex poisoned");
        let registry = guard.as_mut().expect("registry present");
        f(registry)
    }

    /// Activate `index`, compiling eagerly; revert to the previous preset on
    /// failure so the screen never goes blank.
    fn apply_activation(&mut self, index: usize) {
        let config = self.render_config();
        let device = Arc::clone(&self.device);
        let previous = self.registry_owned(|reg| {
            let prev = reg.active_index();
            reg.activate(index);
            match reg.get_or_compile_effect(reg.active_index(), &device, &config) {
                Ok(_) => {}
                Err(e) => return Err((prev, e)),
            }
            Ok(())
        });
        if let Err((prev, e)) = previous {
            gviz_shell::logger::error(format!("Preset activation failed: {e}"));
            self.registry_owned(|reg| reg.activate(prev));
        }
    }

    /// Queue background compilation of the active index's neighbors.
    fn prefetch_neighbors(&mut self) {
        let len = self.registry_owned(|reg| reg.len());
        if len < 2 {
            return;
        }
        let active = self.registry_owned(|reg| reg.active_index());
        let config = self.render_config();
        for delta in [-1i32, 1] {
            let target = (active as i32 + delta).rem_euclid(len as i32) as usize;
            EffectRegistry::trigger_prefetch(
                Arc::clone(&self.registry),
                target,
                Arc::clone(&self.device),
                config.clone(),
                Some(Arc::clone(&self.transient)),
            );
        }
    }

    fn render_config(&self) -> RenderConfig {
        RenderConfig {
            width: self.width,
            height: self.height,
            grid_width: 16,
            grid_height: 16,
            texture_format: self.format,
            transition_speed: crate::renderer::TransitionSpeed::Standard,
            grid_refresh_rate: 60,
            enable_profiling: false,
        }
    }

    fn sync_settings(&mut self) {
        if let Ok(settings) = self.links.settings.lock() {
            self.analyzer.sensitivity = settings.sensitivity;
        }
    }

    /// Apply pending UI preset commands.
    fn consume_commands(&mut self) {
        let (dir, set) = {
            let Ok(mut commands) = self.links.commands.lock() else {
                return;
            };
            let dir = commands.preset_dir;
            commands.preset_dir = 0;
            (dir, commands.preset_set.take())
        };

        if dir != 0 || set.is_some() {
            let (len, current) = self.registry_owned(|reg| (reg.len(), reg.active_index()));
            let target = if let Some(idx) = set {
                idx.min(len.saturating_sub(1))
            } else {
                (current as i32 + dir).rem_euclid(len.max(1) as i32) as usize
            };
            if target != current && len > 0 {
                self.apply_activation(target);
                self.prefetch_neighbors();
            }
        }
    }
}

impl Stage for VizStage {
    fn update(&mut self, delta: f32) {
        self.time += delta;
        self.last_delta = delta;
        self.sync_settings();
        self.consume_commands();

        {
            let mut engine = self
                .links
                .audio
                .lock()
                .expect("audio engine mutex poisoned");

            // Effect-driven FFT attack/decay (MilkDrop presets override).
            let (attack, decay) = {
                let config = self.render_config();
                let device = Arc::clone(&self.device);
                let mut guard = self.registry.lock().expect("registry mutex poisoned");
                match guard
                    .as_mut()
                    .map(|reg| {
                        let idx = reg.active_index();
                        reg.get_or_compile_effect(idx, &device, &config)
                            .map(|effect| effect.get_fft_attack_decay())
                    })
                    .unwrap_or(Err("no registry".into()))
                {
                    Ok((a, d)) => (a, d),
                    Err(_) => (0.15, 0.15),
                }
            };
            self.analyzer.set_fft_attack_decay(attack, decay);

            if let Some(features) = self.analyzer.analyze(&mut engine, delta) {
                self.features = features;
            }

            // Publish playback state for the overlay UI.
            let mut status = self.links.status.lock().expect("status mutex poisoned");
            status.playing = engine.is_playing();
            if status.source == Source::File && status.playing {
                status.elapsed += delta as f64;
                if let Some(dur) = status.duration {
                    status.elapsed = status.elapsed.min(dur);
                }
            }
            let (name, idx, count) = self.registry_owned(|reg| {
                (reg.active_name().to_string(), reg.active_index(), reg.len())
            });
            status.preset_name = name;
            status.preset_index = idx;
            status.preset_count = count;
            // Refresh the (potentially huge) name list lazily: on preset-count
            // change or every ~5 s, not every frame.
            self.frames_since_name_refresh += 1;
            if status.preset_names.len() != count || self.frames_since_name_refresh >= 300 {
                status.preset_names =
                    self.registry_owned(|reg| reg.presets.iter().map(|p| p.name.clone()).collect());
                self.frames_since_name_refresh = 0;
            }
            if let Ok(mut state) = self.transient.lock() {
                if state.hot_reload_error_frames_remaining > 0 {
                    state.hot_reload_error_frames_remaining -= 1;
                } else {
                    state.last_hot_reload_error = None;
                }
                status.last_error = state.last_hot_reload_error.clone();
            }
        }

        // Update the active effect; on compile failure log once and fall
        // back to Equaliser Bars so the screen never goes blank.
        {
            let config = self.render_config();
            let device = Arc::clone(&self.device);
            let mut guard = self.registry.lock().expect("registry mutex poisoned");
            let mut use_fallback = guard.as_mut().is_none();
            if let Some(reg) = guard.as_mut() {
                let idx = reg.active_index();
                match reg.get_or_compile_effect(idx, &device, &config) {
                    Ok(effect) => effect.update(
                        &self.queue,
                        &self.features,
                        self.time,
                        delta,
                        (self.width, self.height),
                    ),
                    Err(e) => {
                        let name = &reg.presets[idx % reg.presets.len()].name;
                        if self.last_error_logged.as_deref() != Some(e.as_str()) {
                            gviz_shell::logger::error(format!("Preset '{name}' failed: {e}"));
                            self.last_error_logged = Some(e);
                        }
                        use_fallback = true;
                    }
                }
            }
            drop(guard);
            if use_fallback {
                self.fallback.update(
                    &self.queue,
                    &self.features,
                    self.time,
                    delta,
                    (self.width, self.height),
                );
            }
        }
    }

    fn render_scene(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
    ) -> bool {
        let config = self.render_config();
        let device = Arc::clone(&self.device);
        let mut guard = self.registry.lock().expect("registry mutex poisoned");
        if let Some(reg) = guard.as_mut() {
            let idx = reg.active_index();
            if let Ok(effect) = reg.get_or_compile_effect(idx, &device, &config) {
                effect.render(encoder, view, None, None);
                return true;
            }
        }
        drop(guard);
        self.fallback.render(encoder, view, None, None);
        true
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);

        // Update the shared render config (hot-reload compiles pick it up)
        // and rebuild the registry: cached effects own old-size textures.
        let config = self.render_config();
        if let Ok(mut cfg) = self.render_cfg_shared.lock() {
            *cfg = config.clone();
        }
        self.fallback.init(&self.device, &config);
        *self.registry.lock().expect("registry mutex poisoned") =
            Some(Self::build_registry(&self.preset_dir, self.dev_mode));

        let active = self.registry_owned(|reg| reg.active_index());
        self.apply_activation(active);
        self.prefetch_neighbors();
        self.last_error_logged = None;
        gviz_shell::logger::debug(format!(
            "VizStage: resized to {}x{}",
            self.width, self.height
        ));
    }
}
