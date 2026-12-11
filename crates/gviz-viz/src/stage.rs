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
    AudioTexture, RenderConfig, RenderTexture, create_audio_texture, create_blit_pipeline,
    create_linear_sampler, create_render_texture, create_transition_pipeline,
};
use crate::shaders::ShaderFormat;
use crate::shaders::loader::discover_shaders_with_check;
use crate::vis::effect_registry::{EffectRegistry, PresetSource};
use crate::vis::effect_trait::VisualEffect;
use gviz_shell::stage::Stage;
use notify::RecommendedWatcher;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Process-wide test hook set by the host binary (`--auto-switch <secs>`).
/// Stage reads this at construction; keeps the viz crate free of env parsing.
pub static AUTO_SWITCH_SECS: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

/// Test hook (`--test-commands`): run a scripted sequence exercising the
/// full UI-command channel (beat modes, hot reload, preset root swap,
/// preset-file registration) once per boot.
pub static TEST_COMMANDS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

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
    /// Track tags from the decoder (empty = unavailable) for the info bar.
    pub track_title: String,
    pub track_artist: String,
    pub track_album: String,
    pub codec: String,
    pub sample_rate: u32,
    /// Channel count for the info-bar codec readout (0 = unknown).
    pub channels: u16,
    pub source: Source,
    /// Active preset info for the browser UI.
    pub preset_name: String,
    pub preset_type: String,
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
    /// Output volume level (0.0 to 1.0).
    pub volume: f32,
    /// Preset auto-advance mode label: "Off" | "Sequential" | "Shuffle".
    pub preset_repeat: &'static str,
    /// Independent preset-shuffle flag (info-bar ` S` indicator).
    pub preset_shuffle: bool,
    /// Active beat-cut mode label: "Off" | "Hard" | "Glitch".
    pub beat_cuts: &'static str,
    /// Whether hot-reload watching is currently active.
    pub dev_mode_active: bool,
    /// Root directory the preset registry was built from.
    pub preset_root: String,
    /// Crossfade speed label: "Slow" | "Standard" | "Fast" | "Random" | "Custom".
    pub transition_speed: &'static str,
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
    pub volume_up: bool,
    pub volume_down: bool,
    pub volume_set: Option<f32>,
    /// Rebuild the preset registry rooted at this directory.
    pub preset_root_set: Option<PathBuf>,
    /// Register additional preset files and activate the first one.
    pub presets_add: Option<Vec<PathBuf>>,
    /// Set the beat-cut mode directly (None leaves unchanged).
    pub beat_mode_set: Option<BeatCutMode>,
    /// Toggle hot-reload watching on/off.
    pub toggle_dev_mode: bool,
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
    /// Maximum internal render height in pixels (0 = Native).
    pub max_render_height: u32,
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
    /// True once the incoming MilkDrop preset's feedback buffer has been
    /// one-shot seeded from `old_texture` on the first transition frame.
    feedback_seeded: bool,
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
        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC;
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
            feedback_seeded: false,
        }
    }

    /// Advance; returns true when the crossfade has finished.
    fn tick(&mut self, dt: f32) -> bool {
        // Clamp per-frame step so a brief hitch never skips the crossfade in one frame.
        self.elapsed += dt.clamp(0.0, 0.05);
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
    /// Crossfade duration selection for preset switches.
    pub transition_speed: crate::renderer::TransitionSpeed,
    /// Maximum internal render height in pixels (0 = Native).
    pub max_render_height: u32,
}

impl Default for StageSettings {
    fn default() -> Self {
        Self {
            sensitivity: 1.0,
            preset_interval_secs: 15,
            transition_speed: crate::renderer::TransitionSpeed::Random,
            max_render_height: 720,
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
    /// Actual swapchain window dimensions in physical pixels.
    window_width: u32,
    window_height: u32,
    /// Effective offscreen render target dimensions (possibly capped by `max_render_height`).
    width: u32,
    height: u32,
    max_render_height: u32,
    time: f32,
    last_delta: f32,
    analyzer: AudioAnalyzer,
    features: AudioFeatures,
    last_successful_index: Option<usize>,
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
    /// Activation failures dedup independently of render-path failures and
    /// only clear when that index later activates successfully.
    activation_failed_key: Option<String>,
    /// Frames since the published preset-name list was refreshed.
    frames_since_name_refresh: u32,
    /// Test hook: when `--auto-switch` is set, advance one preset every N
    /// seconds (headless smoke-testing of the full preset set).
    auto_switch_secs: Option<f32>,
    auto_switch_accum: f32,
    frame_count: u64,
    /// `--test-commands` script state.
    test_script_done: bool,
    // ---- Playlist / preset-cycling / beat-cut orchestration (t-viz parity).
    playlist: PlaylistState,
    preset_state: PresetState,
    beat_cuts: BeatCutController,
    transition_speed: crate::renderer::TransitionSpeed,
    transition_pipeline: wgpu::RenderPipeline,
    transition_bgl: wgpu::BindGroupLayout,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    transition: Option<TransitionState>,
    glitch_effect: Option<Box<dyn VisualEffect>>,
    links: StageLinks,
    pending_transition: Option<PendingTransition>,
    background_gpu_compile: bool,
    /// Set on instant (non-crossfaded) preset switches so the incoming MilkDrop
    /// effect gets a one-shot feedback seed from the outgoing `scene_target`.
    pending_feedback_seed: bool,
}

#[derive(Clone, Debug)]
struct PendingTransition {
    old_effect_index: usize,
    new_effect_index: usize,
    duration: f32,
    mode: u32,
}

impl Drop for VizStage {
    fn drop(&mut self) {
        crate::vis::milkdrop_effect::clear_all_static_caches();
    }
}

impl VizStage {
    /// Compute aspect-preserving internal render dimensions capped at `max_h` (0 = native).
    pub fn capped_render_size(win_w: u32, win_h: u32, max_h: u32) -> (u32, u32) {
        let w = win_w.max(1);
        let h = win_h.max(1);
        if max_h == 0 || h <= max_h {
            (w, h)
        } else {
            let scale = max_h as f64 / h as f64;
            (((w as f64 * scale).round() as u32).max(1), max_h.max(1))
        }
    }

    /// Build the stage against the shell's swapchain format and size.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        backend: wgpu::Backend,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        cfg: VizConfig,
        links: StageLinks,
    ) -> Self {
        crate::vis::milkdrop_effect::clear_all_static_caches();
        let background_gpu_compile = backend != wgpu::Backend::Gl;
        let sensitivity = cfg.sensitivity;
        let preset_dir = cfg.preset_dir.clone();
        let dev_mode = cfg.dev_mode;
        let device = Arc::new(device);
        let window_width = size.0.max(1);
        let window_height = size.1.max(1);
        let max_render_height = cfg.max_render_height;
        let (render_w, render_h) =
            Self::capped_render_size(window_width, window_height, max_render_height);
        let render_config = RenderConfig {
            width: render_w,
            height: render_h,
            grid_width: 16,
            grid_height: 16,
            texture_format: format,
            transition_speed: cfg.transition_speed.clone(),
            grid_refresh_rate: 60,
            enable_profiling: false,
        };
        let render_cfg_shared = Arc::new(Mutex::new(render_config.clone()));

        // Offscreen targets + audio textures (t-viz GpuRenderer parity).
        let scene_target = create_render_texture(&device, &render_config);
        let feedback_target = create_render_texture(&device, &render_config);
        let intermediate_target = create_render_texture(&device, &render_config);
        let audio_texture = create_audio_texture(&device);
        let audio_texture_isf_fft = create_audio_texture(&device);
        let audio_texture_isf_wave = create_audio_texture(&device);

        // Transition & blit infrastructure + glitch-cut overlay effect.
        let sampler = create_linear_sampler(&device);
        let (transition_pipeline, transition_bgl) = create_transition_pipeline(&device, format);
        let (blit_pipeline, blit_bgl) = create_blit_pipeline(&device, format);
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
            preset_interval: Duration::from_secs(gviz_shell::config::clamp_preset_interval(
                cfg.preset_interval_secs,
            )),
            ..PresetState::default()
        };

        let transient: Arc<Mutex<TransientState>> = Arc::new(Mutex::new(TransientState::default()));
        let registry = Arc::new(Mutex::new(Some(Self::build_registry(
            &preset_dir,
            dev_mode,
            background_gpu_compile,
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
            window_width,
            window_height,
            width: render_w,
            height: render_h,
            max_render_height,
            time: 0.0,
            last_delta: 0.016,
            analyzer: AudioAnalyzer::new(sensitivity),
            features: AudioFeatures::default(),
            last_successful_index: None,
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
            activation_failed_key: None,
            frames_since_name_refresh: 0,
            auto_switch_secs: Self::env_auto_switch_secs(),
            auto_switch_accum: 0.0,
            frame_count: 0,
            test_script_done: false,
            playlist: PlaylistState::default(),
            preset_state,
            beat_cuts: BeatCutController::new(beat_mode),
            transition_speed: cfg.transition_speed.clone(),
            transition_pipeline,
            transition_bgl,
            blit_pipeline,
            blit_bgl,
            sampler,
            transition: None,
            glitch_effect,
            links,
            pending_transition: None,
            background_gpu_compile,
            pending_feedback_seed: false,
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
    fn build_registry(
        preset_dir: &Path,
        dev_mode: bool,
        background_gpu_compile: bool,
    ) -> EffectRegistry {
        let mut registry = EffectRegistry::new();
        registry.register_builtin("Equaliser Bars", PresetSource::BuiltInEqualiser);
        registry.register_builtin("Spectrogram", PresetSource::BuiltInSpectrogram);
        registry.set_dev_mode(dev_mode);
        registry.set_background_gpu_compile(background_gpu_compile);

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
        let mut guard = self.registry.lock().unwrap_or_else(|e| e.into_inner());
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
                Ok(_) => Ok(()),
                Err(e) => Err((prev, e)),
            }
        });
        match previous {
            Ok(()) => {
                // Success: clear this index's failure memory.
                self.activation_failed_key = None;
                self.last_successful_index = Some(index);
                self.preset_state.current_preset = index;
            }
            Err((prev, e)) => {
                let key = format!("activation|{index}|{e}");
                if self.activation_failed_key.as_deref() != Some(key.as_str()) {
                    gviz_shell::logger::error(format!("Preset activation failed: {e}"));
                    self.activation_failed_key = Some(key);
                }
                self.registry_owned(|reg| reg.activate(prev));
            }
        }
    }

    /// Queue background compilation of the active index's neighbors (next and previous presets).
    fn prefetch_neighbors(&mut self) {
        let len = self.registry_owned(|reg| reg.len());
        if len < 2 {
            return;
        }
        let config = self.render_config();
        let next = self.peek_next_preset();
        let prev = self.peek_prev_preset();
        for target in [next, prev] {
            EffectRegistry::trigger_prefetch(
                Arc::clone(&self.registry),
                target,
                Arc::clone(&self.device),
                config.clone(),
                Some(Arc::clone(&self.transient)),
            );
        }
    }

    fn is_effect_cached(&self, index: usize) -> bool {
        self.registry_owned(|reg| reg.is_ready_for_switch(index))
    }

    fn has_pending_transition(&self) -> bool {
        self.pending_transition.is_some()
    }

    fn poll_pending_transition(&mut self) -> bool {
        let Some(pending) = self.pending_transition.clone() else {
            return false;
        };
        let (ready, in_flight) = self.registry_owned(|reg| {
            (
                reg.is_ready_for_switch(pending.new_effect_index),
                reg.is_in_flight(pending.new_effect_index),
            )
        });
        if !ready {
            if !in_flight {
                // Background prefetch completed but failed (not ready and not in flight):
                // cancel pending transition, advance past the broken preset, and reset timer for next auto-advance.
                gviz_shell::logger::warning(format!(
                    "Deferred transition to {} aborted (compile failed in background); skipping to next preset",
                    pending.new_effect_index
                ));
                self.pending_transition = None;
                self.preset_state.cycle_preset_with_shuffle();
                self.preset_state.last_preset_advance = Instant::now();
                self.prefetch_neighbors();
            }
            return false;
        }
        self.pending_transition = None;
        let config = self.render_config();
        let device = Arc::clone(&self.device);
        let compile_res = {
            let mut guard = self.registry.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(reg) = guard.as_mut() {
                match reg.get_or_compile_effect(pending.new_effect_index, &device, &config) {
                    Ok(e) => {
                        let new_mp = e.is_multi_pass();
                        let old_mp = reg
                            .get_or_compile_effect(pending.old_effect_index, &device, &config)
                            .map(|e| e.is_multi_pass())
                            .unwrap_or(false);
                        Ok((new_mp, old_mp))
                    }
                    Err(e) => Err(e),
                }
            } else {
                Ok((false, false))
            }
        };
        let (new_is_multi_pass, old_is_multi_pass) = match compile_res {
            Ok(flags) => flags,
            Err(e) => {
                gviz_shell::logger::warning(format!(
                    "Deferred transition to {} aborted (GPU compile failed: {e}); skipping to next preset",
                    pending.new_effect_index
                ));
                self.preset_state.cycle_preset_with_shuffle();
                self.preset_state.last_preset_advance = Instant::now();
                self.prefetch_neighbors();
                return false;
            }
        };
        self.preset_state.current_preset = pending.new_effect_index;
        self.preset_state.last_preset_advance = Instant::now();
        let mut t = TransitionState::begin(
            &self.device,
            &config,
            &self.transition_bgl,
            &self.sampler,
            pending.old_effect_index,
            pending.new_effect_index,
            pending.duration,
            pending.mode,
        );
        t.new_is_multi_pass = new_is_multi_pass;
        t.old_is_multi_pass = old_is_multi_pass;
        self.transition = Some(t);
        self.prefetch_neighbors();
        gviz_shell::logger::info(format!(
            "Deferred transition to {} now ready — crossfading",
            pending.new_effect_index
        ));
        true
    }

    fn peek_next_preset(&self) -> usize {
        self.preset_state.peek_next_preset()
    }

    fn peek_prev_preset(&self) -> usize {
        self.preset_state.peek_prev_preset()
    }

    fn trigger_prefetch(&self, index: usize) {
        let config = self.render_config();
        EffectRegistry::trigger_prefetch(
            Arc::clone(&self.registry),
            index,
            Arc::clone(&self.device),
            config,
            Some(Arc::clone(&self.transient)),
        );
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
        let mut new_max_height = None;
        if let Ok(settings) = self.links.settings.lock() {
            self.analyzer.sensitivity = settings.sensitivity;
            self.transition_speed = settings.transition_speed.clone();
            let clamped = gviz_shell::config::clamp_preset_interval(settings.preset_interval_secs);
            let interval = Duration::from_secs(clamped);
            if interval != self.preset_state.preset_interval {
                self.preset_state.preset_interval = interval;
                gviz_shell::logger::info(format!(
                    "Preset auto-advance interval set to {}s",
                    settings.preset_interval_secs
                ));
            }
            if settings.max_render_height != self.max_render_height {
                new_max_height = Some(settings.max_render_height);
            }
        }
        if let Some(cap) = new_max_height {
            self.max_render_height = cap;
            let (new_w, new_h) =
                Self::capped_render_size(self.window_width, self.window_height, cap);
            if new_w != self.width || new_h != self.height {
                self.rebuild_render_targets(new_w, new_h);
            }
        }
    }

    /// Set the active beat-cut mode, lazily building the decrunching overlay
    /// effect and arming a fresh cut window when enabling.
    fn set_beat_mode(&mut self, mode: BeatCutMode) {
        if mode == BeatCutMode::GlitchCut && self.glitch_effect.is_none() {
            let mut g = crate::vis::glitch::GlitchCutEffect::new();
            g.init(&self.device, &self.render_config());
            self.glitch_effect = Some(Box::new(g));
        }
        self.beat_cuts.mode = mode;
        self.beat_cuts.reset();
        gviz_shell::logger::info(format!("Beat cuts: {mode:?}"));
    }

    /// Enable/disable hot-reload watching at runtime.
    fn set_dev_mode(&mut self, enable: bool) {
        if enable == self.dev_mode {
            return;
        }
        self.dev_mode = enable;
        if !enable {
            // Dropping the watcher stops the background thread on its next
            // 50 ms channel timeout (notify's Watcher handle owns it).
            self._watcher = None;
            self.registry_owned(|reg| reg.set_dev_mode(false));
            gviz_shell::logger::info("Hot-reload disabled");
            return;
        }
        self.registry_owned(|reg| reg.set_dev_mode(true));
        let handler = crate::shaders::HotReloadHandler::new(
            Arc::clone(&self.device),
            Arc::clone(&self.render_cfg_shared),
            Arc::clone(&self.registry),
            Arc::clone(&self.transient),
            |title, msg| {
                gviz_shell::logger::error(format!("Hot-reload {title}: {msg}"));
            },
            None,
        );
        match crate::shaders::watch_shader_directory(&self.preset_dir, handler) {
            Ok((w, _)) => {
                gviz_shell::logger::info(format!(
                    "Hot-reload enabled: watching {}",
                    self.preset_dir.display()
                ));
                self._watcher = Some(w);
            }
            Err(e) => {
                gviz_shell::logger::warning(format!("Hot-reload unavailable: {e}"));
                self.dev_mode = false;
                self.registry_owned(|reg| reg.set_dev_mode(false));
            }
        }
    }

    /// Rebuild the registry rooted at a new directory, preserving the active
    /// preset by name when possible.
    fn set_preset_root(&mut self, dir: PathBuf) {
        let active_name = self.registry_owned(|reg| reg.active_name().to_string());
        self.preset_dir = dir.clone();
        *self.registry.lock().unwrap_or_else(|e| e.into_inner()) = Some(Self::build_registry(
            &dir,
            self.dev_mode,
            self.background_gpu_compile,
        ));
        self.sync_preset_totals();

        let target =
            self.registry_owned(|reg| reg.find_by_name(&active_name).unwrap_or(reg.active_index()));
        self.apply_activation(target);
        self.prefetch_neighbors();
        self.last_error_logged = None;
        gviz_shell::logger::info(format!("Preset root set to {}", dir.display()));
    }

    /// Register additional preset files (single Open… picks) and activate
    /// the first successfully registered one.
    fn add_presets(&mut self, paths: Vec<PathBuf>) {
        let mut first_added: Option<usize> = None;
        for path in paths {
            let content = match std::fs::read(&path) {
                Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
                Err(e) => {
                    gviz_shell::logger::warning(format!("Skipping {}: {e}", path.display()));
                    continue;
                }
            };
            let format = crate::shaders::loader::detect_format(&path, &content);
            if format == ShaderFormat::Unknown {
                gviz_shell::logger::warning(format!(
                    "Skipping {}: unrecognized preset format",
                    path.display()
                ));
                continue;
            }
            let is_isf = crate::shaders::isf::extract_isf_block(&content).is_some();
            let diagnostic = match format {
                ShaderFormat::GlslShaderToy | ShaderFormat::GlslGeneric => {
                    crate::shaders::check_compatibility(&content, is_isf).err()
                }
                _ => None,
            };
            let (format, diagnostic) = if diagnostic.is_some() {
                (ShaderFormat::Incompatible, diagnostic)
            } else {
                (format, diagnostic)
            };
            if format == ShaderFormat::Incompatible {
                let reason = diagnostic
                    .map(|d| d.human_readable())
                    .unwrap_or_else(|| "incompatible shader".to_string());
                gviz_shell::logger::warning(format!("Skipping {}: {reason}", path.display()));
                continue;
            }
            let mut name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string();
            if let Some(json_name) = crate::shaders::loader::try_extract_json_name(&path) {
                name = json_name;
            }
            let already = self.registry_owned(|reg| reg.find_by_name(&name).is_some());
            if already {
                gviz_shell::logger::info(format!("Preset '{}' already registered", name));
                continue;
            }
            self.registry_owned(|reg| {
                reg.register_external(name.clone(), path.clone(), format, diagnostic)
            });
            if first_added.is_none() {
                first_added = Some(self.registry_owned(|reg| reg.find_by_name(&name).unwrap_or(0)));
            }
            gviz_shell::logger::info(format!("Registered preset '{name}'"));
        }

        if let Some(idx) = first_added {
            self.sync_preset_totals();
            self.switch_preset_to(idx, true);
            self.prefetch_neighbors();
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

        if !transitioned {
            // Instant switch (beat cuts): compile eagerly, cancel on failure.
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
            let had_prev_frame = self.last_successful_index.is_some();
            self.last_successful_index = Some(idx);
            self.preset_state.current_preset = idx;
            self.preset_state.last_preset_advance = Instant::now();
            if had_prev_frame {
                self.pending_feedback_seed = true;
            }
            return;
        }

        // Crossfaded switch: non-blocking — defer if target not cached.
        if !self.is_effect_cached(idx) && idx != old {
            let duration_s = self.transition_speed.transition_duration_ms() / 1000.0;
            let mode = rand::random::<u32>() % 8;
            self.trigger_prefetch(idx);
            self.pending_transition = Some(PendingTransition {
                old_effect_index: old,
                new_effect_index: idx,
                duration: duration_s,
                mode,
            });
            gviz_shell::logger::info(format!(
                "Transition {}->{} deferred (not yet cached) — compiling in background",
                old, idx
            ));
            return;
        }

        // Target ready or same index — compile GPU pipeline (if CPU-only prefetched on GL)
        // before starting the crossfade so broken shaders abort cleanly.
        self.pending_transition = None;
        let config = self.render_config();
        let device = Arc::clone(&self.device);
        let compile_res = {
            let mut guard = self.registry.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(reg) = guard.as_mut() {
                match reg.get_or_compile_effect(idx, &device, &config) {
                    Ok(e) => {
                        let new_mp = e.is_multi_pass();
                        let old_mp = reg
                            .get_or_compile_effect(old, &device, &config)
                            .map(|e| e.is_multi_pass())
                            .unwrap_or(false);
                        Ok((new_mp, old_mp))
                    }
                    Err(e) => Err(e),
                }
            } else {
                Ok((false, false))
            }
        };
        let (new_is_multi_pass, old_is_multi_pass) = match compile_res {
            Ok(flags) => flags,
            Err(e) => {
                gviz_shell::logger::error(format!(
                    "Transition to preset {idx} aborted (compile failed: {e}); staying on {old}"
                ));
                return;
            }
        };

        self.preset_state.current_preset = idx;
        self.preset_state.last_preset_advance = Instant::now();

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
        t.new_is_multi_pass = new_is_multi_pass;
        t.old_is_multi_pass = old_is_multi_pass;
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
                    self.analyzer.reset_milkdrop_averages();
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
                    track_title: meta.as_ref().map(|m| m.title.clone()).unwrap_or_default(),
                    track_artist: meta.as_ref().map(|m| m.artist.clone()).unwrap_or_default(),
                    track_album: meta.as_ref().map(|m| m.album.clone()).unwrap_or_default(),
                    codec: format.codec_name.clone(),
                    sample_rate: format.sample_rate,
                    channels: format.channels,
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
            vol_up,
            vol_down,
            vol_set,
            root_set,
            presets_add,
            beat_set,
            tog_dev,
        ) = {
            let Ok(mut c) = self.links.commands.lock() else {
                return;
            };
            (
                // NOTE: preset_dir MUST be reset here — a stale ±1 would
                // switch one preset per frame forever.
                std::mem::take(&mut c.preset_dir),
                c.preset_set.take(),
                c.playlist_set.take(),
                c.playlist_play.take(),
                std::mem::take(&mut c.next_track),
                std::mem::take(&mut c.prev_track),
                std::mem::take(&mut c.toggle_shuffle),
                std::mem::take(&mut c.cycle_repeat),
                std::mem::take(&mut c.toggle_preset_shuffle),
                std::mem::take(&mut c.cycle_preset_repeat),
                std::mem::take(&mut c.volume_up),
                std::mem::take(&mut c.volume_down),
                c.volume_set.take(),
                c.preset_root_set.take(),
                c.presets_add.take(),
                c.beat_mode_set.take(),
                std::mem::take(&mut c.toggle_dev_mode),
            )
        };
        if let Some(v) = vol_set
            && let Ok(mut e) = self.links.audio.lock()
        {
            e.set_volume(v);
        }
        if vol_up && let Ok(mut e) = self.links.audio.lock() {
            e.volume_up();
        }
        if vol_down && let Ok(mut e) = self.links.audio.lock() {
            e.volume_down();
        }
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
            self.prefetch_neighbors();
        }
        if cyc_prep {
            self.preset_state.cycle_preset_repeat();
        }
        if let Some(root) = root_set {
            self.set_preset_root(root);
        }
        if let Some(paths) = presets_add {
            self.add_presets(paths);
        }
        if let Some(mode) = beat_set {
            self.set_beat_mode(mode);
        }
        if tog_dev {
            let enable = !self.dev_mode;
            self.set_dev_mode(enable);
        }

        if dir != 0 || set.is_some() {
            let len = self.registry_owned(|reg| reg.len());
            let current = self.preset_state.current_preset;
            let target = if let Some(idx) = set {
                idx.min(len.saturating_sub(1))
            } else if dir > 0 {
                self.peek_next_preset()
            } else {
                self.peek_prev_preset()
            };
            if target != current && len > 0 {
                self.switch_preset_to(target, true);
                self.prefetch_neighbors();
            }
        }
        self.tick_command_test_script();
    }

    /// Scripted command-channel exercise for `--test-commands` smokes.
    fn tick_command_test_script(&mut self) {
        if TEST_COMMANDS.get().is_none() || self.test_script_done {
            return;
        }
        let f = self.frame_count;
        let enqueue = |apply: &mut dyn FnMut(&mut StageCommands)| {
            if let Ok(mut c) = self.links.commands.lock() {
                apply(&mut c);
            }
        };
        // Fire each step once, spaced ~1s apart (60 fps nominal).
        match f {
            120 => {
                gviz_shell::logger::info("SMOKE: beat_mode_set(HardCut)");
                enqueue(&mut |c| c.beat_mode_set = Some(BeatCutMode::HardCut));
            }
            180 => {
                gviz_shell::logger::info("SMOKE: toggle_dev_mode(on)");
                enqueue(&mut |c| c.toggle_dev_mode = true);
            }
            240 => {
                // Swap root to a subdirectory of the current one if present.
                let sub = ["shadertoy", "milkdrop", "isf"]
                    .iter()
                    .map(|d| self.preset_dir.join(d))
                    .find(|p| p.is_dir());
                if let Some(sub) = sub {
                    gviz_shell::logger::info(format!("SMOKE: preset_root_set({})", sub.display()));
                    enqueue(&mut |c| c.preset_root_set = Some(sub.clone()));
                }
            }
            300 => {
                // Register one preset file from the original root.
                let file = std::fs::read_dir(&self.preset_dir).ok().and_then(|rd| {
                    rd.flatten().map(|e| e.path()).find(|p| {
                        p.extension().is_some_and(|e| {
                            matches!(e.to_str(), Some("milk") | Some("wgsl") | Some("fs"))
                        })
                    })
                });
                if let Some(file) = file {
                    gviz_shell::logger::info(format!("SMOKE: presets_add({})", file.display()));
                    enqueue(&mut |c| c.presets_add = Some(vec![file.clone()]));
                } else {
                    gviz_shell::logger::info("SMOKE: presets_add skipped (no candidate file)");
                }
            }
            360 => {
                gviz_shell::logger::info("SMOKE: beat_mode_set(Off) + dev off");
                enqueue(&mut |c| {
                    c.beat_mode_set = Some(BeatCutMode::Off);
                    c.toggle_dev_mode = true;
                });
                self.test_script_done = true;
                gviz_shell::logger::info("SMOKE: command script complete");
            }
            _ => {}
        }
    }

    /// Auto-advance presets, beat cuts, and track-end advance (t-viz parity).
    fn tick_playback_automation(&mut self, delta: f32) {
        // Promote any deferred transition whose background compile finished.
        self.poll_pending_transition();

        self.sync_preset_totals();

        let is_beat = self.analyzer.last_beat();
        let playing = self.links.status.lock().map(|s| s.playing).unwrap_or(false);

        // Preset auto-advance (only while audio plays).
        // Non-blocking: if the next preset isn't cached, defer and compile it in
        // the background instead of freezing the render thread.
        let interval = self.preset_state.preset_interval;
        let has_pending = self.has_pending_transition() || self.transition.is_some();
        if !has_pending
            && playing
            && !interval.is_zero()
            && self.preset_state.preset_repeat_mode != PresetRepeatMode::Off
            && self.preset_state.total_presets > 1
            && self.preset_state.last_preset_advance.elapsed() >= interval
        {
            let target = self.peek_next_preset();
            let old = self.registry_owned(|reg| reg.active_index());
            if target != old && !self.is_effect_cached(target) {
                let duration_s = self.transition_speed.transition_duration_ms() / 1000.0;
                let mode = rand::random::<u32>() % 8;
                self.trigger_prefetch(target);
                self.pending_transition = Some(PendingTransition {
                    old_effect_index: old,
                    new_effect_index: target,
                    duration: duration_s,
                    mode,
                });
                gviz_shell::logger::info(format!(
                    "Auto-advance to {} deferred (not yet cached) — compiling in background",
                    target
                ));
                // Don't bump last_preset_advance; poll_pending_transition will handle it.
            } else {
                self.preset_state.cycle_preset_with_shuffle();
                let target = self.preset_state.current_preset;
                gviz_shell::logger::info(format!("Auto-advanced to preset {target}"));
                self.switch_preset_to(target, true);
                self.prefetch_neighbors();
            }
        }

        // Beat-detection cuts (disabled while preset lock / auto-advance Off is active).
        if playing
            && self.beat_cuts.mode != BeatCutMode::Off
            && self.preset_state.preset_repeat_mode != PresetRepeatMode::Off
        {
            if let Some((preset, mode)) = self.beat_cuts.tick(
                Duration::from_secs_f32(delta),
                is_beat,
                self.preset_state.total_presets,
            ) {
                gviz_shell::logger::info(format!("{mode:?} to preset {preset}"));
                self.switch_preset_to(preset, false);
                self.prefetch_neighbors();
            }
        } else if self.preset_state.preset_repeat_mode == PresetRepeatMode::Off {
            self.beat_cuts.glitch_timer = None;
            self.beat_cuts.pending_preset = None;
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
    ///
    /// Deliberately silent: this is probed several times per frame (render,
    /// multi-pass/MilkDrop checks, FFT coefficients), so failure logging is
    /// owned by the render path's one-shot dedup — see
    /// `log_failure_once`/`last_error_logged`.
    fn resolve_effect<'a>(
        guard: &'a mut Option<EffectRegistry>,
        device: &wgpu::Device,
        config: &RenderConfig,
    ) -> Option<&'a mut Box<dyn VisualEffect>> {
        let reg = guard.as_mut()?;
        let idx = reg.active_index();
        reg.get_or_compile_effect(idx, device, config).ok()
    }

    // Failure logging is owned by `render_scene` via a frame-local dedup key
    // (`failure_key` → `last_error_logged`): resolve_effect is probed several
    // times per frame, so it must stay silent.
}

impl Stage for VizStage {
    fn update(&mut self, delta: f32) {
        self.time += delta;
        self.last_delta = delta;
        self.frame_count += 1;
        if self.frame_count % 3600 == 1 {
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

            // Effect-driven FFT attack/decay + MilkDrop gating (MilkDrop
            // presets override the 0.15 defaults and band-relative values).
            let ((attack, decay), is_milkdrop) = {
                let config = self.render_config();
                let device = Arc::clone(&self.device);
                let mut guard = self.registry.lock().unwrap_or_else(|e| e.into_inner());
                match guard
                    .as_mut()
                    .map(|reg| {
                        let idx = reg.active_index();
                        reg.get_or_compile_effect(idx, &device, &config)
                            .map(|effect| (effect.get_fft_attack_decay(), effect.is_milkdrop()))
                    })
                    .unwrap_or(Err("no registry".into()))
                {
                    Ok(((a, d), m)) => ((a, d), m),
                    Err(_) => ((0.15, 0.15), false),
                }
            };
            self.analyzer.set_fft_attack_decay(attack, decay);
            self.analyzer.set_is_milkdrop(is_milkdrop);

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
            let (name, ptype, idx, count) = self.registry_owned(|reg| {
                (
                    reg.active_name().to_string(),
                    reg.active_shader_type().to_string(),
                    reg.active_index(),
                    reg.len(),
                )
            });
            status.preset_name = name;
            status.preset_type = ptype;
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
            status.volume = engine.volume();
            status.preset_repeat = match self.preset_state.preset_repeat_mode {
                PresetRepeatMode::Off => "Off",
                PresetRepeatMode::Sequential => "Sequential",
                PresetRepeatMode::Shuffle => "Shuffle",
            };
            status.preset_shuffle = self.preset_state.preset_shuffle;
            status.beat_cuts = match self.beat_cuts.mode {
                BeatCutMode::Off => "Off",
                BeatCutMode::HardCut => "Hard",
                BeatCutMode::GlitchCut => "Glitch",
            };
            status.dev_mode_active = self.dev_mode;
            status.preset_root = self.preset_dir.to_string_lossy().to_string();
            use crate::renderer::TransitionSpeed as Ts;
            status.transition_speed = match self.transition_speed {
                Ts::Slow => "Slow",
                Ts::Standard => "Standard",
                Ts::Fast => "Fast",
                Ts::Random => "Random",
                Ts::Custom(_) => "Custom",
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
            let mut guard = self.registry.lock().unwrap_or_else(|e| e.into_inner());
            Self::resolve_effect(&mut guard, &device, &config)
                .map(|effect| effect.is_multi_pass())
                .unwrap_or(false)
        };
        if !use_multi_pass {
            std::mem::swap(&mut self.scene_target, &mut self.feedback_target);
        }

        // ---- Audio texture uploads (bins choice per active preset family).
        let is_milkdrop = {
            let mut guard = self.registry.lock().unwrap_or_else(|e| e.into_inner());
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
        // One-shot failure dedup for this frame's render path; written back
        // to `last_error_logged` at the end.
        let mut failure_key = self.last_error_logged.clone();
        {
            let at_view = &self.audio_texture.view;
            let at_fft_view = &self.audio_texture_isf_fft.view;
            let at_wave_view = &self.audio_texture_isf_wave.view;

            let mut guard = self.registry.lock().unwrap_or_else(|e| e.into_inner());

            if let Some(mut t) = self.transition.take() {
                let done = t.tick(self.last_delta);
                let old_index = t.old_effect_index;
                let new_index = t.new_effect_index;

                #[allow(clippy::too_many_arguments)]
                fn render_into(
                    encoder: &mut wgpu::CommandEncoder,
                    stage: &VizStage,
                    guard: &mut Option<EffectRegistry>,
                    config: &RenderConfig,
                    failure_key: &mut Option<String>,
                    index: usize,
                    target_view: &wgpu::TextureView,
                    seed_source: Option<&wgpu::Texture>,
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
                            let name = reg.presets[index % reg.presets.len()].name.clone();
                            let key = format!("{name}|{e}");
                            if failure_key.as_deref() != Some(key.as_str()) {
                                gviz_shell::logger::error(format!("Preset '{name}' failed: {e}"));
                                *failure_key = Some(key);
                            }
                            return false;
                        }
                    };
                    *failure_key = None;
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
                    if let Some(src) = seed_source {
                        effect.seed_feedback_from(encoder, &stage.device, src);
                    }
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
                let old_ok = render_into(
                    encoder,
                    self,
                    &mut guard,
                    &config,
                    &mut failure_key,
                    old_index,
                    &t.old_view,
                    None,
                );
                let seed_src = if !t.feedback_seeded {
                    Some(&t.old_texture)
                } else {
                    None
                };
                let new_ok = old_ok
                    && render_into(
                        encoder,
                        self,
                        &mut guard,
                        &config,
                        &mut failure_key,
                        new_index,
                        &t.new_view,
                        seed_src,
                    );
                if new_ok {
                    t.feedback_seeded = true;
                }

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
                        if let Some(reg) = guard.as_mut() {
                            reg.activate(new_index);
                        }
                        self.preset_state.current_preset = new_index;
                        self.last_successful_index = Some(new_index);
                        self.preset_state.last_preset_advance = Instant::now();
                        clear_transition = true;
                    }
                } else {
                    // A side failed to compile: abort the crossfade. Revert to old preset, skip failed target.
                    gviz_shell::logger::warning(
                        "Transition aborted (compile failure); skipping to next preset",
                    );
                    if let Some(reg) = guard.as_mut() {
                        reg.activate(old_index);
                    }
                    self.preset_state.current_preset = old_index;
                    self.preset_state.cycle_preset_with_shuffle();
                    self.preset_state.last_preset_advance = Instant::now();
                    clear_transition = true;
                }
                if !clear_transition {
                    // Keep crossfading next frame.
                    self.transition = Some(t);
                }
            } else {
                // Resolve with the preset name captured for one-shot failure
                // logging (resolve_effect itself is deliberately silent — it
                // is probed several times per frame).
                let mut reg_idx = guard.as_ref().map(|r| r.active_index()).unwrap_or(0);
                let (resolved, fail_info) = {
                    let reg = guard.as_mut().expect("registry present");
                    let name = reg.presets[reg_idx % reg.presets.len()].name.clone();
                    match reg.get_or_compile_effect(reg_idx, &device, &config) {
                        Ok(effect) => (Some(effect), None),
                        Err(e) => {
                            // Target failed: try remaining on last_successful_index if available
                            if let Some(prev_idx) = self.last_successful_index
                                && prev_idx != reg_idx
                            {
                                reg.activate(prev_idx);
                                self.preset_state.current_preset = prev_idx;
                                reg_idx = prev_idx;
                                match reg.get_or_compile_effect(prev_idx, &device, &config) {
                                    Ok(prev_effect) => (Some(prev_effect), Some((name, e))),
                                    Err(_) => {
                                        reg.activate(0);
                                        self.preset_state.current_preset = 0;
                                        reg_idx = 0;
                                        match reg.get_or_compile_effect(0, &device, &config) {
                                            Ok(builtin_effect) => {
                                                (Some(builtin_effect), Some((name, e)))
                                            }
                                            Err(_) => (None, Some((name, e))),
                                        }
                                    }
                                }
                            } else {
                                reg.activate(0);
                                self.preset_state.current_preset = 0;
                                reg_idx = 0;
                                match reg.get_or_compile_effect(0, &device, &config) {
                                    Ok(builtin_effect) => (Some(builtin_effect), Some((name, e))),
                                    Err(_) => (None, Some((name, e))),
                                }
                            }
                        }
                    }
                };
                if let Some((name, e)) = fail_info {
                    let key = format!("{name}|{e}");
                    if failure_key.as_deref() != Some(key.as_str()) {
                        gviz_shell::logger::error(format!("Preset '{name}' failed: {e}"));
                        failure_key = Some(key);
                    }
                    self.preset_state.cycle_preset_with_shuffle();
                    self.preset_state.last_preset_advance = Instant::now();
                } else {
                    failure_key = None;
                }

                if let Some(effect) = resolved {
                    self.last_successful_index = Some(reg_idx);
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
                    if self.pending_feedback_seed {
                        self.pending_feedback_seed = false;
                        effect.seed_feedback_from(
                            encoder,
                            &self.device,
                            &self.scene_target.texture,
                        );
                    }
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
            }
        }

        if clear_transition {
            self.transition = None;
        }
        self.last_error_logged = failure_key;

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

        // ---- Composite into the swapchain: fast GPU copy at native size when
        // supported, or bilinear fullscreen blit when capped or on backends
        // (e.g. GLES) whose swapchain does not support COPY_DST.
        if self.width == swapchain_target.width()
            && self.height == swapchain_target.height()
            && swapchain_target
                .usage()
                .contains(wgpu::TextureUsages::COPY_DST)
        {
            encoder.copy_texture_to_texture(
                self.scene_target.texture.as_image_copy(),
                swapchain_target.as_image_copy(),
                wgpu::Extent3d {
                    width: self.width,
                    height: self.height,
                    depth_or_array_layers: 1,
                },
            );
        } else {
            let swap_view = swapchain_target.create_view(&wgpu::TextureViewDescriptor::default());
            let blit_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Blit Bind Group"),
                layout: &self.blit_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&self.scene_target.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gviz-blit-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &swap_view,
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
            rpass.set_pipeline(&self.blit_pipeline);
            rpass.set_bind_group(0, &blit_bg, &[]);
            rpass.draw(0..3, 0..1);
        }

        true
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.window_width = width.max(1);
        self.window_height = height.max(1);
        let (new_w, new_h) = Self::capped_render_size(
            self.window_width,
            self.window_height,
            self.max_render_height,
        );
        if new_w != self.width || new_h != self.height {
            self.rebuild_render_targets(new_w, new_h);
        }
    }
}

impl VizStage {
    fn rebuild_render_targets(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);

        // Update the shared render config (hot-reload compiles pick it up)
        // and recreate offscreen targets + GPU effect cache for the new size,
        // preserving the preset list, active preset index, and cached WGSL.
        let config = self.render_config();
        if let Ok(mut cfg) = self.render_cfg_shared.lock() {
            *cfg = config.clone();
        }
        self.transition = None;
        self.pending_transition = None;
        self.scene_target = create_render_texture(&self.device, &config);
        self.feedback_target = create_render_texture(&self.device, &config);
        self.intermediate_target = create_render_texture(&self.device, &config);
        let active = self.registry_owned(|reg| {
            let active = reg.active_index();
            reg.init_all(&self.device, &config);
            active
        });

        self.apply_activation(active);
        self.prefetch_neighbors();
        self.last_error_logged = None;
        gviz_shell::logger::info(format!(
            "VizStage: render target {}x{} (window {}x{}, cap={}p, kept preset {active})",
            self.width, self.height, self.window_width, self.window_height, self.max_render_height
        ));
    }
}
