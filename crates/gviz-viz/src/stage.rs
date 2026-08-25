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
use crate::renderer::{
    AudioTexture, RenderConfig, RenderTexture, create_audio_texture, create_render_texture,
};
use crate::shaders::ShaderFormat;
use crate::shaders::loader::discover_shaders_with_check;
use crate::vis::effect_registry::{EffectRegistry, PresetSource};
use crate::vis::effect_trait::VisualEffect;
use crate::vis::equaliser_bars::EqualiserBarsEffect;
use gviz_shell::stage::Stage;
use notify::RecommendedWatcher;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Process-wide test hook set by the host binary (`--auto-switch <secs>`).
/// Stage reads this at construction; keeps the viz crate free of env parsing.
pub static AUTO_SWITCH_SECS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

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
    /// Final composite destination; copied to the swapchain each frame.
    scene_target: RenderTexture,
    feedback_target: RenderTexture,
    intermediate_target: RenderTexture,
    audio_texture: AudioTexture,
    audio_texture_isf_fft: AudioTexture,
    audio_texture_isf_wave: AudioTexture,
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
    /// Test hook: when GVIZ_AUTO_SWITCH_SECS is set, advance one preset
    /// every N seconds (headless smoke-testing of the full preset set).
    auto_switch_secs: Option<f32>,
    auto_switch_accum: f32,
    frame_count: u64,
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

        // Offscreen targets + audio textures (t-viz GpuRenderer parity).
        let scene_target = create_render_texture(&device, &render_config);
        let feedback_target = create_render_texture(&device, &render_config);
        let intermediate_target = create_render_texture(&device, &render_config);
        let audio_texture = create_audio_texture(&device);
        let audio_texture_isf_fft = create_audio_texture(&device);
        let audio_texture_isf_wave = create_audio_texture(&device);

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
            scene_target,
            feedback_target,
            intermediate_target,
            audio_texture,
            audio_texture_isf_fft,
            audio_texture_isf_wave,
            preset_dir: preset_dir.to_path_buf(),
            dev_mode,
            registry,
            transient,
            render_cfg_shared,
            _watcher: watcher,
            last_error_logged: None,
            frames_since_name_refresh: 0,
            auto_switch_secs: Self::env_auto_switch_secs(),
            auto_switch_accum: 0.0,
            frame_count: 0,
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
        gviz_shell::logger::info(format!(
            "VizStage: auto-switch armed = {:?}",
            stage.auto_switch_secs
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

    /// Test-hook resolution: host apps may set a process-wide override.
    fn env_auto_switch_secs() -> Option<f32> {
        AUTO_SWITCH_SECS.get().copied()
    }

    /// Test hook: cycle presets on an interval when enabled.
    fn tick_auto_switch(&mut self, delta: f32) {
        let Some(secs) = self.auto_switch_secs else {
            return;
        };
        self.auto_switch_accum += delta;
        if self.auto_switch_accum < secs {
            return;
        }
        self.auto_switch_accum = 0.0;
        let (len, current) = self.registry_owned(|reg| (reg.len(), reg.active_index()));
        if len < 2 {
            return;
        }
        let target = (current + 1) % len;
        gviz_shell::logger::info(format!(
            "Auto-switch: preset {current} '{}' -> {target}",
            self.registry_owned(|reg| reg.active_name().to_string())
        ));
        self.apply_activation(target);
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
    /// Resolve the active effect reference (compile-on-demand) or `None` on
    /// failure. The registry lock guard must be held by the caller.
    fn resolve_effect<'a>(
        guard: &'a mut Option<EffectRegistry>,
        device: &wgpu::Device,
        config: &RenderConfig,
    ) -> Option<&'a mut Box<dyn VisualEffect>> {
        let reg = guard.as_mut()?;
        let idx = reg.active_index();
        let name = reg.presets[idx % reg.presets.len()].name.clone();
        match reg.get_or_compile_effect(idx, device, config) {
            Ok(effect) => Some(effect),
            Err(e) => {
                gviz_shell::logger::error(format!("Preset '{name}' failed: {e}"));
                None
            }
        }
    }
}

impl Stage for VizStage {
    fn update(&mut self, delta: f32) {
        self.time += delta;
        self.last_delta = delta;
        self.frame_count += 1;
        if self.frame_count % 300 == 1 {
            gviz_shell::logger::debug(format!(
                "VizStage: frame {} dt={:.6} t={:.3} accum={:.2}",
                self.frame_count, delta, self.time, self.auto_switch_accum
            ));
        }
        self.sync_settings();
        self.consume_commands();
        self.tick_auto_switch(delta);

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
    }

    fn render_scene(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        swapchain_target: &wgpu::Texture,
    ) -> bool {
        // ---- Multi-pass determination + feedback ping-pong (t-viz parity).
        let config = self.render_config();
        let device = Arc::clone(&self.device);
        let use_multi_pass = {
            let mut guard = self.registry.lock().expect("registry mutex poisoned");
            Self::resolve_effect(&mut guard, &device, &config)
                .map(|effect| effect.is_multi_pass())
                .unwrap_or(false)
        };
        if !use_multi_pass {
            std::mem::swap(&mut self.scene_target, &mut self.feedback_target);
        }

        // ---- Audio texture uploads (bins choice per active preset family).
        let is_milkdrop = {
            let mut guard = self.registry.lock().expect("registry mutex poisoned");
            Self::resolve_effect(&mut guard, &device, &config)
                .map(|effect| effect.is_milkdrop())
                .unwrap_or(false)
        };
        let (bins_l, bins_r) = if is_milkdrop {
            (
                &self.features.milkdrop_bins_l,
                &self.features.milkdrop_bins_r,
            )
        } else {
            (&self.features.linear_bins_l, &self.features.linear_bins_r)
        };
        self.audio_texture.write_combined_data(
            &self.queue,
            bins_l,
            bins_r,
            &self.features.waveform,
        );
        self.audio_texture_isf_fft
            .write_isf_fft_data(&self.queue, bins_l, bins_r);
        self.audio_texture_isf_wave.write_isf_wave_data(
            &self.queue,
            &self.features.waveform_l,
            &self.features.waveform_r,
        );

        // ---- Update → bind → render into the scene target.
        {
            let at_view = &self.audio_texture.view;
            let at_fft_view = &self.audio_texture_isf_fft.view;
            let at_wave_view = &self.audio_texture_isf_wave.view;

            let mut guard = self.registry.lock().expect("registry mutex poisoned");
            match Self::resolve_effect(&mut guard, &device, &config) {
                Some(effect) => {
                    effect.update(
                        &self.queue,
                        &self.features,
                        self.time,
                        self.last_delta,
                        (self.width, self.height),
                    );
                    effect.bind_textures(
                        &self.device,
                        at_view,
                        at_fft_view,
                        at_wave_view,
                        &self.feedback_target.view,
                        &self.intermediate_target.view,
                    );
                    if let Some(graph) = effect.render_graph() {
                        let external_textures = [("audio".to_string(), at_view)];
                        graph.execute_with_callback(
                            encoder,
                            &self.scene_target.view,
                            &external_textures,
                            &self.features,
                            |enc: &mut wgpu::CommandEncoder, node_name: &str| {
                                if node_name == "Composite Pass" && effect.is_milkdrop() {
                                    effect.render_blurs(enc, &self.device);
                                }
                            },
                        );
                    } else {
                        effect.render(
                            encoder,
                            &self.scene_target.view,
                            Some(&self.intermediate_target.view),
                            Some(&self.feedback_target.view),
                        );
                    }
                }
                None => {
                    self.fallback.update(
                        &self.queue,
                        &self.features,
                        self.time,
                        self.last_delta,
                        (self.width, self.height),
                    );
                    self.fallback
                        .render(encoder, &self.scene_target.view, None, None);
                }
            }
        }

        // ---- Multi-pass feedback rotation after render (t-viz parity).
        if use_multi_pass {
            std::mem::swap(&mut self.feedback_target, &mut self.intermediate_target);
        }

        // ---- Composite: same-format, same-size copy into the swapchain.
        encoder.copy_texture_to_texture(
            self.scene_target.texture.as_image_copy(),
            swapchain_target.as_image_copy(),
            wgpu::Extent3d {
                width: self.width.min(swapchain_target.width()),
                height: self.height.min(swapchain_target.height()),
                depth_or_array_layers: 1,
            },
        );

        true
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);

        // Update the shared render config (hot-reload compiles pick it up)
        // and rebuild the registry + offscreen targets: cached effects and
        // scene/feedback/intermediate textures own old-size resources.
        let config = self.render_config();
        if let Ok(mut cfg) = self.render_cfg_shared.lock() {
            *cfg = config.clone();
        }
        self.scene_target = create_render_texture(&self.device, &config);
        self.feedback_target = create_render_texture(&self.device, &config);
        self.intermediate_target = create_render_texture(&self.device, &config);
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
