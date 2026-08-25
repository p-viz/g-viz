//! The active visualization stage bridging t-viz's effect layer onto the
//! shell's [`gviz_shell::stage::Stage`] seam.
//!
//! Spike scope: a single built-in effect (Equaliser Bars) driven by a
//! synthetic spectrum so the full pipeline (window → surface → contract
//! render graph → ImGui overlay) is exercised end-to-end. Phase 1 replaces
//! `demo_features` with the real audio/FFT pipeline.

use crate::fft::features::{AudioFeatures, BeatDetector};
use crate::renderer::RenderConfig;
use crate::vis::{EqualiserBarsEffect, VisualEffect};
use gviz_shell::stage::Stage;

/// Shell-facing stage owning the current effect and its GPU resources.
pub struct VizStage {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    time: f32,
    features: AudioFeatures,
    beat: BeatDetector,
    effect: Box<dyn VisualEffect>,
}

impl VizStage {
    /// Build the stage against the shell's swapchain format and size.
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        format: wgpu::TextureFormat,
        size: (u32, u32),
    ) -> Self {
        let mut stage = Self {
            device,
            queue,
            format,
            width: size.0.max(1),
            height: size.1.max(1),
            time: 0.0,
            features: AudioFeatures::default(),
            beat: BeatDetector::new(0.3, 120),
            effect: Box::new(EqualiserBarsEffect::new()),
        };
        stage.init_effect();
        gviz_shell::logger::info(format!(
            "VizStage: '{}' ready at {}x{} ({format:?})",
            stage.effect.name(),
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

    fn init_effect(&mut self) {
        let config = self.render_config();
        self.effect.init(&self.device, &config);
    }

    /// Synthetic spectrum standing in for the FFT pipeline until the audio
    /// phase lands: a tilted, pulsing band shape with light jitter.
    fn demo_features(&mut self) {
        let t = self.time;
        let pulse = 0.55 + 0.45 * (t * std::f32::consts::TAU * 2.0).sin();
        let mut bass = 0.0f32;
        let mut mid = 0.0f32;
        let mut treble = 0.0f32;

        for i in 0..512 {
            let f = i as f32 / 511.0;
            let wave = 0.5 + 0.5 * (f * 24.0 - t * 3.0).sin();
            let tilt = (1.0 - f).powf(1.6);
            let jitter = rand::random::<f32>() * 0.15;
            let v = ((wave * tilt * pulse) + jitter * tilt).clamp(0.0, 1.0);
            self.features.bins[i] = v;
            match i {
                0..=63 => bass += v,
                64..=223 => mid += v,
                _ => treble += v,
            }
        }
        // Normalize to [0, 1] ranges like the max-normalized band energies.
        let bands = [bass / 64.0, mid / 160.0, treble / 288.0];
        self.features.bass = bands[0];
        self.features.mid = bands[1];
        self.features.treble = bands[2];
        self.features.total_energy = bands[0] + bands[1] + bands[2];

        if self.beat.detect(&self.features) {
            self.features.set_beat(true);
        }
    }
}

impl Stage for VizStage {
    fn update(&mut self, delta: f32) {
        self.time += delta;
        self.demo_features();
        self.effect.update(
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
        self.effect.render(encoder, view, None, None);
        true
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.width = width.max(1);
        self.height = height.max(1);
        self.init_effect();
        gviz_shell::logger::debug(format!(
            "VizStage: resized to {}x{}",
            self.width, self.height
        ));
    }
}
