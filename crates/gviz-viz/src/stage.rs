//! The active visualization stage bridging the lifted effect/audio layers
//! onto the shell's [`gviz_shell::stage::Stage`] seam.
//!
//! Owns the [`EffectRegistry`] (built-ins + external presets discovered
//! from the configured directory), compiles presets on demand with an MRU
//! cache, drives neighbor prefetch, and optionally runs the hot-reload file
//! watcher (dev mode). Audio flows through the shared [`AudioEngine`] and
//! [`AudioAnalyzer`]; playback state is published for the overlay UI.

use crate::analysis::AudioAnalyzer;
use crate::audio::{AudioEngine, TrackMeta, scan};
use crate::engine::beat_cuts::{BeatCutController, BeatCutMode};
use crate::engine::state::TransientState;
use crate::engine::state::{PlaylistState, PresetRepeatMode, PresetState, RepeatMode};
use crate::fft::features::AudioFeatures;
use crate::renderer::{
    AudioTexture, RenderConfig, RenderTexture, create_audio_texture, create_linear_sampler,
    create_render_texture, create_transition_pipeline,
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
use std::time::{Duration, Instant};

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
    /// Playlist queue (paths), published lazily like preset names.
    pub playlist: Vec<String>,
    /// Index of the current track within `playlist`.
    pub playlist_index: usize,
    pub shuffle: bool,
    /// 0 = off, 1 = repeat all, 2 = repeat one.
    pub repeat_mode: u8,
    /// Preset auto-advance mode label: "Off" | "Sequential" | "Shuffle".
    pub preset_repeat: &'static str,
}

/// UI → stage commands, consumed once per frame by [`VizStage::update`].
#[derive(Debug, Default)]
pub struct StageCommands {
    /// Relative preset step (+1/-1); 0 = none.
    pub preset_dir: i32,
    /// Absolute preset selection.
    pub preset_set: Option<usize>,
    /// Replace the playlist queue.
    pub playlist_set: Option<Vec<String>>,
    /// Load+play the playlist entry at this index.
    pub playlist_play: Option<usize>,
    pub next_track: bool,
    pub prev_track: bool,
    pub toggle_shuffle: bool,
    pub cycle_repeat: bool,
    pub toggle_preset_shuffle: bool,
    pub cycle_preset_repeat: bool,
}

/// Construction-time tuning, resolved by the host from persisted config
/// plus CLI overrides.
pub struct VizConfig {
    pub sensitivity: f32,
    pub preset_dir: PathBuf,
    pub dev_mode: bool,
    /// Preset auto-advance interval (0 = disabled).
    pub preset_interval_secs: u64,
    pub transition_speed: crate::renderer::TransitionSpeed,
    pub hard_cuts: bool,
    pub glitch_cuts: bool,
}

/// Crossfade state between two presets (ported from t-viz GpuRenderer).
struct TransitionState {
    elapsed: f32,
    duration: f32,
    /// Ownership handles; the live GPU references are the views below.
    #[allow(dead_code)]
    old_texture: wgpu::Texture,
    #[allow(dead_code)]
    new_texture: wgpu::Texture,
    old_view: wgpu::TextureView,
    new_view: wgpu::TextureView,
    old_effect_index: usize,
    new_effect_index: usize,
    transition_bind_group: wgpu::BindGroup,
    transition_uniform_buffer: wgpu::Buffer,
    old_is_multi_pass: bool,
    new_is_multi_pass: bool,
    transition_mode: u32,
}

impl TransitionState {
    #[allow(clippy::too_many_arguments)]
    fn begin(
        device: &wgpu::Device,
        config: &RenderConfig,
        transition_bgl: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        old_effect_index: usize,
        new_effect_index: usize,
        duration: f32,
        mode: u32,
    ) -> Self {
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT;
        let make = |label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: config.width.max(1),
                    height: config.height.max(1),
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: config.texture_format,
                usage,
                view_formats: &[],
            })
        };
        let old_texture = make("Transition Old Texture");
        let new_texture = make("Transition New Texture");
        let old_view = old_texture.create_view(&Default::default());
        let new_view = new_texture.create_view(&Default::default());

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Transition Uniform Buffer"),
            size: std::mem::size_of::<crate::renderer::TransitionUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Transition Bind Group"),
            layout: transition_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&old_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&new_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniform_buffer.as_entire_binding(),
                },
            ],
        });

        Self {
            elapsed: 0.0,
            duration,
            old_texture,
            new_texture,
            old_view,
            new_view,
            old_effect_index,
            new_effect_index,
            transition_bind_group: bind_group,
            transition_uniform_buffer: uniform_buffer,
            old_is_multi_pass: false,
            new_is_multi_pass: false,
            transition_mode: mode,
        }
    }

    /// Advance; returns true when the crossfade has finished.
    fn tick(&mut self, dt: f32) -> bool {
        self.elapsed += dt;
        self.elapsed >= self.duration
    }

    fn progress(&self) -> f32 {
        if self.duration <= 0.0 {
            1.0
        } else {
            (self.elapsed / self.duration).clamp(0.0, 1.0)
        }
    }
}

/// Stage tuning shared between the overlay UI and [`VizStage`].
#[derive(Debug, Clone)]
pub struct StageSettings {
    /// FFT analysis sensitivity multiplier.
    pub sensitivity: f32,
    /// Preset auto-advance interval in seconds (0 = disabled). Live: the
    /// stage re-reads this every frame.
    pub preset_interval_secs: u64,
}

impl Default for StageSettings {
    fn default() -> Self {
        Self {
            sensitivity: 1.0,
            preset_interval_secs: 15,
        }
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
    /// Test hook: when `--auto-switch` is set, advance one preset every N
    /// seconds (headless smoke-testing of the full preset set).
    auto_switch_secs: Option<f32>,
    auto_switch_accum: f32,
    frame_count: u64,
    // ---- Playlist / preset-cycling / beat-cut orchestration (t-viz parity).
    playlist: PlaylistState,
    preset_state: PresetState,
    beat_cuts: BeatCutController,
    transition_speed: crate::renderer::TransitionSpeed,
    transition_pipeline: wgpu::RenderPipeline,
    transition_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    transition: Option<TransitionState>,
    glitch_effect: Option<Box<dyn VisualEffect>>,
    links: StageLinks,
}

impl VizStage {
    /// Build the stage against the shell's swapchain format and size.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        cfg: VizConfig,
        links: StageLinks,
    ) -> Self {
        let sensitivity = cfg.sensitivity;
        let preset_dir = cfg.preset_dir.clone();
        let dev_mode = cfg.dev_mode;
        let device = Arc::new(device);
        let render_config = RenderConfig {
            width: size.0.max(1),
            height: size.1.max(1),
            grid_width: 16,
            grid_height: 16,
            texture_format: format,
            transition_speed: cfg.transition_speed.clone(),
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

        // Transition infrastructure + glitch-cut overlay effect.
        let sampler = create_linear_sampler(&device);
        let (transition_pipeline, transition_bgl) = create_transition_pipeline(&device, format);
        let glitch_effect = if cfg.glitch_cuts {
            let mut g = crate::vis::glitch::GlitchCutEffect::new();
            g.init(&device, &render_config);
            Some(Box::new(g) as Box<dyn VisualEffect>)
        } else {
            None
        };

        // Beat-cut controller mirrors t-viz precedence: glitch > hard > off.
        let beat_mode = if cfg.glitch_cuts {
            BeatCutMode::GlitchCut
        } else if cfg.hard_cuts {
            BeatCutMode::HardCut
        } else {
            BeatCutMode::Off
        };

        let preset_state = PresetState {
            preset_interval: Duration::from_secs(cfg.preset_interval_secs),
            ..PresetState::default()
        };

        let transient: Arc<Mutex<TransientState>> = Arc::new(Mutex::new(TransientState::default()));
        let registry = Arc::new(Mutex::new(Some(Self::build_registry(
            &preset_dir,
            dev_mode,
        ))));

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
            match crate::shaders::watch_shader_directory(&preset_dir, handler) {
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
            playlist: PlaylistState::default(),
            preset_state,
            beat_cuts: BeatCutController::new(beat_mode),
            transition_speed: cfg.transition_speed.clone(),
            transition_pipeline,
            transition_bgl,
            sampler,
            transition: None,
            glitch_effect,
            links,
        };

        // Warm the first preset and sync the preset-state totals.
        let active = stage.registry_owned(|reg| reg.active_index());
        stage.apply_activation(active);
        stage.sync_preset_totals();
        let (name, count) = stage.registry_owned(|reg| (reg.active_name().to_string(), reg.len()));
        gviz_shell::logger::info(format!(
            "VizStage: '{name}' ready at {}x{} ({format:?}); {count} presets registered",
            stage.width, stage.height
        ));
        gviz_shell::logger::info(format!(
            "VizStage: auto-switch armed = {:?}; beat-cuts = {beat_mode:?}; auto-advance = {}s",
            stage.auto_switch_secs, cfg.preset_interval_secs
        ));
        stage.prefetch_neighbors();
        stage
    }

    /// Keep `preset_state.total_presets` in sync with the registry.
    fn sync_preset_totals(&mut self) {
        self.preset_state.total_presets = self.registry_owned(|reg| reg.len());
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
            let interval = Duration::from_secs(settings.preset_interval_secs);
            if interval != self.preset_state.preset_interval {
                self.preset_state.preset_interval = interval;
                gviz_shell::logger::info(format!(
                    "Preset auto-advance interval set to {}s",
                    settings.preset_interval_secs
                ));
            }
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

    /// Central preset switch: instant (beat cuts) or crossfaded (manual /
    /// auto-advance). Compiles the target first; a failed compile cancels.
    fn switch_preset_to(&mut self, idx: usize, transitioned: bool) {
        let old = self.registry_owned(|reg| reg.active_index());
        if idx == old {
            return;
        }

        // Compile eagerly so failures never start a crossfade into blackness.
        let config = self.render_config();
        let device = Arc::clone(&self.device);
        let compile_ok = self.registry_owned(|reg| {
            reg.activate(idx);
            reg.get_or_compile_effect(idx, &device, &config).is_ok()
        });
        if !compile_ok {
            gviz_shell::logger::error(format!(
                "Switch to preset {idx} aborted (compile failed); staying on {old}"
            ));
            self.registry_owned(|reg| reg.activate(old));
            return;
        }

        self.preset_state.current_preset = idx;
        self.preset_state.last_preset_advance = Instant::now();

        if !transitioned {
            return;
        }

        let duration_s = self.transition_speed.transition_duration_ms() / 1000.0;
        let mode = rand::random::<u32>() % 8;
        let mut t = TransitionState::begin(
            &self.device,
            &config,
            &self.transition_bgl,
            &self.sampler,
            old,
            idx,
            duration_s,
            mode,
        );
        let device = Arc::clone(&self.device);
        let mut guard = self.registry.lock().expect("registry mutex poisoned");
        if let Some(reg) = guard.as_mut() {
            if let Ok(e) = reg.get_or_compile_effect(t.new_effect_index, &device, &config) {
                t.new_is_multi_pass = e.is_multi_pass();
            }
            if let Ok(e) = reg.get_or_compile_effect(t.old_effect_index, &device, &config) {
                t.old_is_multi_pass = e.is_multi_pass();
            }
        }
        drop(guard);
        gviz_shell::logger::info(format!(
            "Transition: '{}' -> '{}' ({duration_s:.2}s, mode {mode})",
            self.registry_owned(|reg| reg.presets[old % reg.presets.len()].name.clone()),
            self.registry_owned(|reg| reg.presets[idx % reg.presets.len()].name.clone()),
        ));
        self.transition = Some(t);
    }

    /// Load `path` into the shared engine and start playback, updating both
    /// internal playlist bookkeeping and the published status snapshot.
    fn load_and_play(&mut self, path: &str) {
        let mut engine = self
            .links
            .audio
            .lock()
            .expect("audio engine mutex poisoned");
        match engine.load(path) {
            Ok(format) => {
                let meta = engine.get_track_meta();
                let label = Self::track_label(&meta, path);
                let duration = scan::duration_from_format(&format).map(|d| d.as_secs_f64());
                if let Err(e) = engine.play() {
                    gviz_shell::logger::error(format!("Failed to start playback: {e}"));
                } else {
                    gviz_shell::logger::info(format!("Loaded: {label} ({})", format.codec_name));
                }
                if let Some(i) = self.playlist.playlist.iter().position(|p| p == path) {
                    self.playlist.current_track_index = i;
                }
                self.playlist.current_file = Some(path.to_string());
                self.playlist.track_duration = scan::duration_from_format(&format);
                self.playlist.track_format = Some(format.clone());
                self.playlist.track_meta = meta.clone();

                let mut status = self.links.status.lock().expect("status mutex poisoned");
                *status = PlaybackStatus {
                    playing: engine.is_playing(),
                    elapsed: 0.0,
                    duration,
                    track: label,
                    codec: format.codec_name.clone(),
                    sample_rate: format.sample_rate,
                    source: Source::File,
                    ..PlaybackStatus::default()
                };
                status.playlist_index = self.playlist.current_track_index;
            }
            Err(e) => gviz_shell::logger::error(format!("Failed to load '{path}': {e}")),
        }
    }

    fn track_label(meta: &Option<TrackMeta>, path: &str) -> String {
        if let Some(meta) = meta
            && !meta.title.is_empty()
        {
            return meta.title.clone();
        }
        Path::new(path)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| path.to_string())
    }

    /// Apply pending UI commands (presets, playlist, transport toggles).
    fn consume_commands(&mut self) {
        let cmds = {
            let Ok(mut c) = self.links.commands.lock() else {
                return;
            };
            (
                c.preset_dir,
                c.preset_set.take(),
                c.playlist_set.take(),
                c.playlist_play.take(),
                std::mem::take(&mut c.next_track),
                std::mem::take(&mut c.prev_track),
                std::mem::take(&mut c.toggle_shuffle),
                std::mem::take(&mut c.cycle_repeat),
                std::mem::take(&mut c.toggle_preset_shuffle),
                std::mem::take(&mut c.cycle_preset_repeat),
            )
        };
        let (
            dir,
            set,
            playlist_set,
            playlist_play,
            next_t,
            prev_t,
            tog_shuf,
            cyc_rep,
            tog_pshuf,
            cyc_prep,
        ) = cmds;

        if let Some(files) = playlist_set {
            self.playlist.set_playlist(files);
            gviz_shell::logger::info(format!(
                "Playlist set: {} track(s)",
                self.playlist.playlist.len()
            ));
        }
        if let Some(i) = playlist_play
            && let Some(path) = self.playlist.playlist.get(i).cloned()
        {
            self.playlist.current_track_index = i;
            self.load_and_play(&path);
        }
        if next_t || prev_t {
            let next = if prev_t {
                self.playlist.previous_track()
            } else {
                self.playlist.next_track()
            };
            if let Some(path) = next {
                if let Ok(mut e) = self.links.audio.lock() {
                    e.stop();
                }
                self.load_and_play(&path);
            } else {
                gviz_shell::logger::info("End of playlist");
                if let Ok(mut e) = self.links.audio.lock() {
                    e.stop();
                }
            }
        }
        if tog_shuf {
            self.playlist.toggle_shuffle();
            gviz_shell::logger::info(format!("Shuffle: {}", self.playlist.shuffle));
        }
        if cyc_rep {
            self.playlist.cycle_repeat();
            gviz_shell::logger::info(format!("Repeat: {:?}", self.playlist.repeat_mode));
        }
        if tog_pshuf {
            self.preset_state.toggle_preset_shuffle();
        }
        if cyc_prep {
            self.preset_state.cycle_preset_repeat();
        }

        if dir != 0 || set.is_some() {
            let (len, current) = self.registry_owned(|reg| (reg.len(), reg.active_index()));
            let target = if let Some(idx) = set {
                idx.min(len.saturating_sub(1))
            } else {
                (current as i32 + dir).rem_euclid(len.max(1) as i32) as usize
            };
            if target != current && len > 0 {
                self.switch_preset_to(target, true);
                self.prefetch_neighbors();
            }
        }
    }

    /// Auto-advance presets, beat cuts, and track-end advance (t-viz parity).
    fn tick_playback_automation(&mut self, delta: f32) {
        self.sync_preset_totals();

        let is_beat = self.analyzer.last_beat();
        let playing = self.links.status.lock().map(|s| s.playing).unwrap_or(false);

        // Preset auto-advance (only while audio plays).
        let interval = self.preset_state.preset_interval;
        if playing
            && !interval.is_zero()
            && self.preset_state.preset_repeat_mode != PresetRepeatMode::Off
            && self.preset_state.total_presets > 1
            && self.preset_state.last_preset_advance.elapsed() >= interval
        {
            self.preset_state.cycle_preset_with_shuffle();
            let target = self.preset_state.current_preset;
            gviz_shell::logger::info(format!("Auto-advanced to preset {target}"));
            self.switch_preset_to(target, true);
            self.prefetch_neighbors();
        }

        // Beat-detection cuts.
        if self.beat_cuts.mode != BeatCutMode::Off
            && let Some((preset, mode)) = self.beat_cuts.tick(
                Duration::from_secs_f32(delta),
                is_beat,
                self.preset_state.total_presets,
            )
        {
            gviz_shell::logger::info(format!("{mode:?} to preset {preset}"));
            self.switch_preset_to(preset, false);
            self.prefetch_neighbors();
        }

        // Track-end auto-advance / pause. Gated on `playing` so a latched
        // track_ended flag can't re-trigger after we stop.
        if playing
            && self.source_is_file()
            && self
                .links
                .audio
                .lock()
                .map(|e| e.track_ended())
                .unwrap_or(false)
        {
            match self.playlist.next_track() {
                Some(next_path) => {
                    gviz_shell::logger::info("Track ended - advancing to next track");
                    if let Ok(mut e) = self.links.audio.lock() {
                        e.stop();
                    }
                    self.load_and_play(&next_path);
                }
                None => {
                    gviz_shell::logger::info("No more tracks in playlist - pausing playback");
                    if let Ok(mut e) = self.links.audio.lock() {
                        e.stop();
                    }
                }
            }
        }
    }

    fn source_is_file(&self) -> bool {
        self.links
            .status
            .lock()
            .map(|s| s.source == Source::File)
            .unwrap_or(false)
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
        self.tick_playback_automation(delta);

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
            // Refresh the (potentially huge) name lists lazily: on length
            // change or every ~5 s, not every frame.
            self.frames_since_name_refresh += 1;
            if status.preset_names.len() != count || self.frames_since_name_refresh >= 300 {
                status.preset_names =
                    self.registry_owned(|reg| reg.presets.iter().map(|p| p.name.clone()).collect());
                status.playlist = self.playlist.playlist.clone();
                status.playlist_index = self.playlist.current_track_index;
                self.frames_since_name_refresh = 0;
            }
            status.shuffle = self.playlist.shuffle;
            status.repeat_mode = match self.playlist.repeat_mode {
                RepeatMode::Off => 0,
                RepeatMode::RepeatAll => 1,
                RepeatMode::RepeatOne => 2,
            };
            status.preset_repeat = match self.preset_state.preset_repeat_mode {
                PresetRepeatMode::Off => "Off",
                PresetRepeatMode::Sequential => "Sequential",
                PresetRepeatMode::Shuffle => "Shuffle",
            };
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
        let use_multi_pass = if let Some(t) = &self.transition {
            t.new_is_multi_pass
        } else {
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
        //
        // Transition branch mirrors t-viz GpuRenderer::render_frame: both
        // presets render into their own textures each frame, then a
        // transition pass composites them into the scene target.
        let mut clear_transition = false;
        {
            let at_view = &self.audio_texture.view;
            let at_fft_view = &self.audio_texture_isf_fft.view;
            let at_wave_view = &self.audio_texture_isf_wave.view;

            let mut guard = self.registry.lock().expect("registry mutex poisoned");

            if let Some(mut t) = self.transition.take() {
                let done = t.tick(self.last_delta);
                let old_index = t.old_effect_index;
                let new_index = t.new_effect_index;

                fn render_into(
                    encoder: &mut wgpu::CommandEncoder,
                    stage: &VizStage,
                    guard: &mut Option<EffectRegistry>,
                    config: &RenderConfig,
                    index: usize,
                    target_view: &wgpu::TextureView,
                ) -> bool {
                    // Compile the requested index explicitly (the registry's
                    // active index is the crossfade target, not necessarily
                    // this side).
                    let reg = match guard.as_mut() {
                        Some(reg) => reg,
                        None => return false,
                    };
                    let effect = match reg.get_or_compile_effect(index, &stage.device, config) {
                        Ok(effect) => effect,
                        Err(e) => {
                            gviz_shell::logger::error(format!(
                                "Transition side {index} failed: {e}"
                            ));
                            return false;
                        }
                    };
                    effect.update(
                        &stage.queue,
                        &stage.features,
                        stage.time,
                        stage.last_delta,
                        (stage.width, stage.height),
                    );
                    effect.bind_textures(
                        &stage.device,
                        &stage.audio_texture.view,
                        &stage.audio_texture_isf_fft.view,
                        &stage.audio_texture_isf_wave.view,
                        &stage.feedback_target.view,
                        &stage.intermediate_target.view,
                    );
                    if let Some(graph) = effect.render_graph() {
                        let external_textures = [("audio".to_string(), &stage.audio_texture.view)];
                        graph.execute_with_callback(
                            encoder,
                            target_view,
                            &external_textures,
                            &stage.features,
                            |enc: &mut wgpu::CommandEncoder, node_name: &str| {
                                if node_name == "Composite Pass" && effect.is_milkdrop() {
                                    effect.render_blurs(enc, &stage.device);
                                }
                            },
                        );
                    } else {
                        effect.render(
                            encoder,
                            target_view,
                            Some(&stage.intermediate_target.view),
                            Some(&stage.feedback_target.view),
                        );
                    }
                    true
                }
                let old_ok =
                    render_into(encoder, self, &mut guard, &config, old_index, &t.old_view);
                let new_ok = old_ok
                    && render_into(encoder, self, &mut guard, &config, new_index, &t.new_view);

                if old_ok && new_ok {
                    let uniforms = crate::renderer::TransitionUniforms::new(
                        t.progress(),
                        t.transition_mode,
                        (self.width, self.height),
                    );
                    self.queue.write_buffer(
                        &t.transition_uniform_buffer,
                        0,
                        bytemuck::cast_slice(&[uniforms]),
                    );
                    {
                        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("Transition Pass"),
                            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                view: &self.scene_target.view,
                                resolve_target: None,
                                depth_slice: None,
                                ops: wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                    store: wgpu::StoreOp::Store,
                                },
                            })],
                            depth_stencil_attachment: None,
                            timestamp_writes: None,
                            occlusion_query_set: None,
                            multiview_mask: None,
                        });
                        pass.set_pipeline(&self.transition_pipeline);
                        pass.set_bind_group(0, &t.transition_bind_group, &[]);
                        pass.draw(0..3, 0..1);
                    }
                    if done {
                        clear_transition = true;
                    }
                } else {
                    // A side failed to compile: abort the crossfade. The
                    // registry already sits on the new preset; keep whatever
                    // the normal path renders next frame.
                    gviz_shell::logger::warning("Transition aborted (compile failure)");
                    clear_transition = true;
                }
                if !clear_transition {
                    // Keep crossfading next frame.
                    self.transition = Some(t);
                }
            } else {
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
        }

        if clear_transition {
            self.transition = None;
        }

        // ---- Multi-pass feedback rotation after render (t-viz parity).
        if use_multi_pass {
            std::mem::swap(&mut self.feedback_target, &mut self.intermediate_target);
        }

        // ---- Glitch-cut overlay (decrunching) while the cut timer runs.
        if self.beat_cuts.glitch_timer.is_some()
            && let Some(glitch) = self.glitch_effect.as_mut()
        {
            glitch.update(
                &self.queue,
                &self.features,
                self.time,
                self.last_delta,
                (self.width, self.height),
            );
            if let Some(graph) = glitch.render_graph() {
                let external_textures: [(String, &wgpu::TextureView); 0] = [];
                graph.execute(
                    encoder,
                    &self.scene_target.view,
                    &external_textures,
                    &self.features,
                );
            } else {
                glitch.render(encoder, &self.scene_target.view, None, None);
            }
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
