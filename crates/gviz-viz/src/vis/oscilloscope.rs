use super::VisualEffect;
use crate::fft::features::AudioFeatures;
use crate::renderer::pipeline::{create_fullscreen_pipeline, create_linear_sampler};
use crate::renderer::{
    FullscreenQuadDraw, PassLoadOp, RenderConfig, RenderGraph, RenderGraphNode, ShaderUniforms,
};
use bytemuck::{Zeroable, cast_slice};
use wgpu::util::DeviceExt;

const TRACE_SAMPLES: usize = 256;

/// Find a rising zero-crossing in the first half of a 512-sample buffer so
/// periodic waveforms lock cleanly instead of jittering horizontally.
fn find_rising_trigger(samples: &[f32; 512]) -> usize {
    for i in 1..TRACE_SAMPLES {
        if samples[i - 1] <= 0.0 && samples[i] > 0.0 {
            return i;
        }
    }
    0
}

/// Pack 256 trigger-stabilized Left samples into `[0..256)` and 256 Right
/// samples into `[256..512)`. During silence / demo mode, synthesize a gentle
/// breathing dual-sine idle trace so the scope remains visually alive.
fn pack_stereo_trace(features: &AudioFeatures, time: f32) -> [f32; 512] {
    let mut out = [0.0f32; 512];
    let peak = features
        .waveform_l
        .iter()
        .chain(features.waveform_r.iter())
        .fold(0.0f32, |acc, &s| acc.max(s.abs()));

    if peak < 1e-4 {
        for i in 0..TRACE_SAMPLES {
            let x = i as f32 / (TRACE_SAMPLES - 1) as f32;
            let phase = x * std::f32::consts::TAU * 2.0;
            out[i] = (phase + time * 1.6).sin() * 0.16;
            out[TRACE_SAMPLES + i] = (phase * 1.5 - time * 1.2 + 0.8).sin() * 0.12;
        }
        return out;
    }

    let trigger = find_rising_trigger(&features.waveform);
    out[..TRACE_SAMPLES].copy_from_slice(&features.waveform_l[trigger..trigger + TRACE_SAMPLES]);
    out[TRACE_SAMPLES..].copy_from_slice(&features.waveform_r[trigger..trigger + TRACE_SAMPLES]);
    out
}

pub struct OscilloscopeEffect {
    name: String,
    render_graph: RenderGraph,
    uniform_buffer: Option<wgpu::Buffer>,
    storage_buffer: Option<wgpu::Buffer>,
    uniforms: ShaderUniforms,
    dummy_texture: Option<wgpu::Texture>,
    sampler: Option<wgpu::Sampler>,
}

impl Default for OscilloscopeEffect {
    fn default() -> Self {
        Self::new()
    }
}

impl OscilloscopeEffect {
    pub fn new() -> Self {
        Self {
            name: "Oscilloscope".to_string(),
            render_graph: RenderGraph::new(),
            uniform_buffer: None,
            storage_buffer: None,
            uniforms: ShaderUniforms::zeroed(),
            dummy_texture: None,
            sampler: None,
        }
    }
}

impl VisualEffect for OscilloscopeEffect {
    fn name(&self) -> &str {
        &self.name
    }

    fn init(&mut self, device: &wgpu::Device, config: &RenderConfig) {
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/oscilloscope.wgsl"));

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Oscilloscope Bind Group Layout"),
            entries: &crate::vis::dynamic_effect::create_base_layout_entries(
                /* include_milkdrop_ichannels= */ true, /* has_isf= */ false,
                /* has_milkdrop= */ false,
            ),
        });

        self.uniform_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Oscilloscope Uniforms"),
                contents: cast_slice(&[self.uniforms]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
        );

        self.storage_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Oscilloscope Samples"),
                contents: bytemuck::cast_slice(&[0.0f32; 512]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
        );

        self.dummy_texture = Some(crate::vis::bind_group::create_dummy_ichannel_texture(
            device,
        ));
        let dummy_view = crate::vis::bind_group::dummy_view_helper(&self.dummy_texture);
        let sampler = create_linear_sampler(device);
        self.sampler = Some(sampler);

        let bind_group = crate::vis::bind_group::recreate_bind_group(
            device,
            &bind_group_layout,
            self.uniform_buffer
                .as_ref()
                .expect("uniform_buffer: set in init()"),
            self.storage_buffer
                .as_ref()
                .expect("storage_buffer: set in init()"),
            None,
            None,
            self.sampler.as_ref().expect("sampler: set in init()"),
            &self.dummy_texture,
            &dummy_view,
            &dummy_view,
            &self.name,
        );

        let pipeline =
            create_fullscreen_pipeline(device, &shader, config.texture_format, &bind_group_layout);

        let mut graph = RenderGraph::new();
        graph.add_node(RenderGraphNode {
            name: "Oscilloscope Pass".to_string(),
            pipeline: Some(pipeline),
            bind_group: Some(bind_group),
            output: None,
            inputs: vec![],
            load_op: PassLoadOp::Clear(wgpu::Color::BLACK),
            draw_call: Box::new(FullscreenQuadDraw),
        });

        let _ = graph.compile(device, config);
        self.render_graph = graph;
    }

    fn update(
        &mut self,
        queue: &wgpu::Queue,
        features: &AudioFeatures,
        time: f32,
        dt: f32,
        resolution: (u32, u32),
    ) {
        self.uniforms.update(features, time, dt, resolution);
        queue.write_buffer(
            self.uniform_buffer
                .as_ref()
                .expect("uniform_buffer: set in init()"),
            0,
            cast_slice(&[self.uniforms]),
        );
        let trace = pack_stereo_trace(features, time);
        queue.write_buffer(
            self.storage_buffer
                .as_ref()
                .expect("storage_buffer: set in init()"),
            0,
            bytemuck::cast_slice(&trace),
        );
    }

    fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        _intermediate_view: Option<&wgpu::TextureView>,
        _feedback_view: Option<&wgpu::TextureView>,
    ) {
        let external_textures: [(String, &wgpu::TextureView); 0] = [];
        self.render_graph.execute(
            encoder,
            target_view,
            &external_textures,
            &AudioFeatures::default(),
        );
    }

    fn render_graph(&self) -> Option<&RenderGraph> {
        Some(&self.render_graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::RenderConfig;

    #[test]
    fn test_oscilloscope_name() {
        let effect = OscilloscopeEffect::new();
        assert_eq!(effect.name(), "Oscilloscope");
    }

    #[test]
    fn test_rising_trigger_locks_zero_crossing() {
        let mut wave = [-0.5f32; 512];
        for sample in wave.iter_mut().skip(42) {
            *sample = 0.5;
        }
        assert_eq!(find_rising_trigger(&wave), 42);
    }

    #[test]
    fn test_pack_stereo_trace_synthesizes_idle_wave_on_silence() {
        let features = AudioFeatures::default();
        let trace = pack_stereo_trace(&features, 0.5);
        let max_l = trace[..TRACE_SAMPLES]
            .iter()
            .fold(0.0f32, |a, &b| a.max(b.abs()));
        let max_r = trace[TRACE_SAMPLES..]
            .iter()
            .fold(0.0f32, |a, &b| a.max(b.abs()));
        assert!(max_l > 0.05 && max_l <= 0.2);
        assert!(max_r > 0.05 && max_r <= 0.2);
    }

    #[test]
    fn test_oscilloscope_gpu_init() {
        let has_gpu = pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                backend_options: wgpu::BackendOptions::default(),
                display: None,
            });
            instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .is_ok()
        });

        if !has_gpu {
            return;
        }

        let (device, _queue) = pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                backend_options: wgpu::BackendOptions::default(),
                display: None,
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .unwrap();
            adapter
                .request_device(&wgpu::DeviceDescriptor::default())
                .await
                .unwrap()
        });

        let config = RenderConfig {
            width: 80,
            height: 80,
            grid_width: 10,
            grid_height: 10,
            texture_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            transition_speed: crate::renderer::TransitionSpeed::Standard,
            grid_refresh_rate: 60,
            enable_profiling: false,
        };

        let mut effect = OscilloscopeEffect::new();
        effect.init(&device, &config);
        assert!(effect.uniform_buffer.is_some());
        assert!(effect.storage_buffer.is_some());
    }
}
