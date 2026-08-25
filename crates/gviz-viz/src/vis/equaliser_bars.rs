use super::VisualEffect;
use crate::fft::features::AudioFeatures;
use crate::renderer::pipeline::{create_fullscreen_pipeline, create_linear_sampler};
use crate::renderer::{
    FullscreenQuadDraw, PassLoadOp, RenderConfig, RenderGraph, RenderGraphNode, ShaderUniforms,
};
use crate::vis::layout_entries::create_base_layout_entries;
use bytemuck::Zeroable;
use bytemuck::cast_slice;
use wgpu::util::DeviceExt;

pub struct EqualiserBarsEffect {
    name: String,
    render_graph: RenderGraph,
    uniform_buffer: Option<wgpu::Buffer>,
    storage_buffer: Option<wgpu::Buffer>,
    uniforms: ShaderUniforms,
    dummy_texture: Option<wgpu::Texture>,
    sampler: Option<wgpu::Sampler>,
}

impl Default for EqualiserBarsEffect {
    fn default() -> Self {
        Self::new()
    }
}

impl EqualiserBarsEffect {
    pub fn new() -> Self {
        Self {
            name: "Equaliser Bars".to_string(),
            render_graph: RenderGraph::new(),
            uniform_buffer: None,
            storage_buffer: None,
            uniforms: ShaderUniforms::zeroed(),
            dummy_texture: None,
            sampler: None,
        }
    }
}

impl VisualEffect for EqualiserBarsEffect {
    fn name(&self) -> &str {
        &self.name
    }

    fn init(&mut self, device: &wgpu::Device, config: &RenderConfig) {
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/equaliser.wgsl"));

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Equaliser Bind Group Layout"),
            entries: &create_base_layout_entries(
                /* include_milkdrop_ichannels= */ true, /* has_isf= */ false,
                /* has_milkdrop= */ false,
            ),
        });

        self.uniform_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Equaliser Uniforms"),
                contents: cast_slice(&[self.uniforms]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
        );

        self.storage_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Equaliser Bins"),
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
            name: "Equaliser Pass".to_string(),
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
        queue.write_buffer(
            self.storage_buffer
                .as_ref()
                .expect("storage_buffer: set in init()"),
            0,
            bytemuck::cast_slice(&features.bins),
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
    use crate::renderer::{RenderConfig, TransitionSpeed};

    #[test]
    fn test_equaliser_bars_name() {
        let effect = EqualiserBarsEffect::new();
        assert_eq!(effect.name(), "Equaliser Bars");
    }

    #[test]
    fn test_equaliser_bars_gpu_init() {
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
            transition_speed: TransitionSpeed::Standard,
            grid_refresh_rate: 60,
            enable_profiling: false,
        };

        let mut effect = EqualiserBarsEffect::new();
        effect.init(&device, &config);
        assert!(effect.uniform_buffer.is_some());
        assert!(effect.storage_buffer.is_some());
    }
}
