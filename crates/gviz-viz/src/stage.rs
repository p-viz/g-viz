//! The active visualization stage bridging the lifted effect/audio layers
//! onto the shell's [`gviz_shell::stage::Stage`] seam.
//!
//! Phase 1 scope: the three t-viz built-in presets driven by the real FFT
//! pipeline over an [`AudioEngine`] shared with the overlay UI, plus a
//! published [`PlaybackStatus`] snapshot for transport widgets. External
//! shader presets join in the shader-ecosystem phase.

use crate::analysis::AudioAnalyzer;
use crate::audio::AudioEngine;
use crate::fft::features::AudioFeatures;
use crate::renderer::RenderConfig;
use crate::vis::{EqualiserBarsEffect, GlitchCutEffect, SpectrogramEffect, VisualEffect};
use gviz_shell::stage::Stage;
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

/// Shell-facing stage owning the active effect, the analyzer and the
/// shared audio engine handle.
pub struct VizStage {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    time: f32,
    analyzer: AudioAnalyzer,
    features: AudioFeatures,
    effects: Vec<Box<dyn VisualEffect>>,
    initialized: Vec<bool>,
    current: usize,
    links: StageLinks,
}

impl VizStage {
    /// Build the stage against the shell's swapchain format and size.
    ///
    /// Build the stage against the shell's swapchain format and size.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        format: wgpu::TextureFormat,
        size: (u32, u32),
        sensitivity: f32,
        links: StageLinks,
    ) -> Self {
        let effects: Vec<Box<dyn VisualEffect>> = vec![
            Box::new(EqualiserBarsEffect::new()),
            Box::new(SpectrogramEffect::new()),
            Box::new(GlitchCutEffect::new()),
        ];
        let mut stage = Self {
            device,
            queue,
            format,
            width: size.0.max(1),
            height: size.1.max(1),
            time: 0.0,
            analyzer: AudioAnalyzer::new(sensitivity),
            features: AudioFeatures::default(),
            effects,
            initialized: vec![false; 3],
            current: 0,
            links,
        };
        stage.ensure_init(0);
        gviz_shell::logger::info(format!(
            "VizStage: '{}' ready at {}x{} ({format:?})",
            stage.preset_name(),
            stage.width,
            stage.height
        ));
        stage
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

    fn ensure_init(&mut self, idx: usize) {
        if self.initialized[idx] {
            return;
        }
        let config = self.render_config();
        self.effects[idx].init(&self.device, &config);
        self.initialized[idx] = true;
    }

    /// Cycle presets (+1/-1); returns the new preset name.
    pub fn cycle_preset(&mut self, dir: i32) -> String {
        let count = self.effects.len() as i32;
        let next = (self.current as i32 + dir).rem_euclid(count);
        self.set_preset(next as usize);
        self.preset_name().to_string()
    }

    /// Select a preset by index (clamped); returns its name.
    pub fn set_preset(&mut self, idx: usize) -> String {
        self.current = idx.min(self.effects.len() - 1);
        self.ensure_init(self.current);
        self.preset_name().to_string()
    }

    pub fn preset_index(&self) -> usize {
        self.current
    }

    pub fn preset_count(&self) -> usize {
        self.effects.len()
    }

    pub fn preset_names(&self) -> Vec<&str> {
        self.effects.iter().map(|e| e.name()).collect()
    }

    pub fn preset_name(&self) -> &str {
        self.effects[self.current].name()
    }

    /// Pull the latest shared tuning into the analyzer.
    fn sync_settings(&mut self) {
        if let Ok(settings) = self.links.settings.lock() {
            self.analyzer.sensitivity = settings.sensitivity;
        }
    }

    /// Apply pending UI preset commands.
    fn consume_commands(&mut self) {
        let Ok(mut commands) = self.links.commands.lock() else {
            return;
        };
        let dir = commands.preset_dir;
        commands.preset_dir = 0;
        let set = commands.preset_set.take();
        drop(commands);

        if dir != 0 {
            self.cycle_preset(dir);
        }
        if let Some(idx) = set {
            self.set_preset(idx);
        }
    }
}

impl Stage for VizStage {
    fn update(&mut self, delta: f32) {
        self.time += delta;
        self.sync_settings();
        self.consume_commands();

        {
            let mut engine = self
                .links
                .audio
                .lock()
                .expect("audio engine mutex poisoned");

            let (attack, decay) = self.effects[self.current].get_fft_attack_decay();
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
            status.preset_name = self.preset_name().to_string();
            status.preset_index = self.current;
            status.preset_count = self.effects.len();
        }

        self.effects[self.current].update(
            &self.queue,
            &self.features,
            self.time,
            delta,
            (self.width, self.height),
        );
    }

    fn render_scene(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
    ) -> bool {
        self.effects[self.current].render(encoder, view, None, None);
        true
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        // Re-init every initialized effect against the new surface size.
        let config = self.render_config();
        for idx in 0..self.effects.len() {
            if self.initialized[idx] {
                self.effects[idx].init(&self.device, &config);
            }
        }
        gviz_shell::logger::debug(format!(
            "VizStage: resized to {}x{}",
            self.width, self.height
        ));
    }
}
