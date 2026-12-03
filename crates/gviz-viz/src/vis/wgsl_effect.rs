use super::VisualEffect;
use crate::fft::features::AudioFeatures;
use crate::renderer::pipeline;
use crate::renderer::{
    FullscreenQuadDraw, PassLoadOp, RenderConfig, RenderGraph, RenderGraphNode, ShaderUniforms,
};
use crate::vis::bind_group;
use bytemuck::Zeroable;
use bytemuck::cast_slice;
use std::borrow::Cow;
use wgpu::util::DeviceExt;

pub struct WgslEffect {
    name: String,
    pipeline: Option<wgpu::RenderPipeline>,
    bind_group: Option<wgpu::BindGroup>,
    bind_group_layout: Option<wgpu::BindGroupLayout>,
    uniform_buffer: Option<wgpu::Buffer>,
    storage_buffer: Option<wgpu::Buffer>,
    uniforms: ShaderUniforms,
    wgsl_source: String,
    dummy_texture: Option<wgpu::Texture>,
    sampler: Option<wgpu::Sampler>,
    render_graph: RenderGraph,
    bind_groups_dirty: bool,
}

impl WgslEffect {
    pub fn new(name: impl Into<String>, wgsl_source: String) -> Self {
        Self {
            name: name.into(),
            pipeline: None,
            bind_group: None,
            bind_group_layout: None,
            uniform_buffer: None,
            storage_buffer: None,
            uniforms: ShaderUniforms::zeroed(),
            wgsl_source,
            dummy_texture: None,
            sampler: None,
            render_graph: RenderGraph::new(),
            bind_groups_dirty: true,
        }
    }

    pub fn bind_group_layout(&self) -> Option<&wgpu::BindGroupLayout> {
        self.bind_group_layout.as_ref()
    }

    pub fn bind_group_mut(&mut self) -> &mut Option<wgpu::BindGroup> {
        &mut self.bind_group
    }

    pub fn uniform_buffer(&self) -> Option<&wgpu::Buffer> {
        self.uniform_buffer.as_ref()
    }

    pub fn storage_buffer(&self) -> Option<&wgpu::Buffer> {
        self.storage_buffer.as_ref()
    }

    pub fn dummy_texture(&self) -> &Option<wgpu::Texture> {
        &self.dummy_texture
    }

    pub fn sampler(&self) -> Option<&wgpu::Sampler> {
        self.sampler.as_ref()
    }

    pub fn render_graph(&self) -> &RenderGraph {
        &self.render_graph
    }

    pub fn render_graph_mut(&mut self) -> &mut RenderGraph {
        &mut self.render_graph
    }
}

impl VisualEffect for WgslEffect {
    fn name(&self) -> &str {
        &self.name
    }

    fn shader_type(&self) -> &'static str {
        "WGSL"
    }

    fn init(&mut self, device: &wgpu::Device, config: &RenderConfig) {
        let layout_entries =
            crate::vis::dynamic_effect::create_base_layout_entries(true, false, false);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(&format!("{} BGL", self.name)),
            entries: &layout_entries,
        });
        self.bind_group_layout = Some(bgl);

        self.uniform_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{} Uniforms", self.name)),
                contents: cast_slice(&[self.uniforms]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
        );

        self.storage_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("{} FFT Storage", self.name)),
                contents: bytemuck::cast_slice(&[0.0f32; 512]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            }),
        );

        self.dummy_texture = Some(crate::vis::bind_group::create_dummy_ichannel_texture(
            device,
        ));
        let sampler = pipeline::create_linear_sampler(device);
        self.sampler = Some(sampler);

        let dummy_view = bind_group::dummy_view_helper(&self.dummy_texture);
        self.bind_group = Some(bind_group::recreate_bind_group(
            device,
            self.bind_group_layout
                .as_ref()
                .expect("bind_group_layout set in init()"),
            self.uniform_buffer
                .as_ref()
                .expect("uniform_buffer set in init()"),
            self.storage_buffer
                .as_ref()
                .expect("storage_buffer set in init()"),
            None,
            None,
            self.sampler.as_ref().expect("sampler set in init()"),
            &self.dummy_texture,
            &dummy_view,
            &dummy_view,
            &self.name,
        ));

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{} Pipeline Layout", self.name)),
            bind_group_layouts: &[Some(
                self.bind_group_layout
                    .as_ref()
                    .expect("bind_group_layout set in init()"),
            )],
            immediate_size: 0,
        });

        let vs_module =
            device.create_shader_module(wgpu::include_wgsl!("shaders/fullscreen_quad.wgsl"));
        let fs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(&format!("{} Shader", self.name)),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(self.wgsl_source.clone())),
        });

        self.pipeline = Some(
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&format!("{} Pipeline", self.name)),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &vs_module,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &fs_module,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: config.texture_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            }),
        );

        let mut graph = RenderGraph::new();
        graph.add_node(RenderGraphNode {
            name: self.name.clone(),
            pipeline: self.pipeline.take(),
            bind_group: self.bind_group.take(),
            output: None,
            inputs: vec![],
            load_op: PassLoadOp::Clear(wgpu::Color::BLACK),
            draw_call: Box::new(FullscreenQuadDraw),
        });
        let _ = graph.compile(device, config);
        self.render_graph = graph;
        self.bind_groups_dirty = true;
    }

    fn update(
        &mut self,
        queue: &wgpu::Queue,
        features: &AudioFeatures,
        time: f32,
        dt: f32,
        resolution: (u32, u32),
    ) {
        for swapped in self.render_graph.feedback_swapped.borrow_mut().values_mut() {
            *swapped = !*swapped;
        }
        self.uniforms.update(features, time, dt, resolution);
        queue.write_buffer(
            self.uniform_buffer
                .as_ref()
                .expect("uniform_buffer set in init()"),
            0,
            cast_slice(&[self.uniforms]),
        );
        self.uniforms.frame = self.uniforms.frame.wrapping_add(1);
        queue.write_buffer(
            self.storage_buffer
                .as_ref()
                .expect("storage_buffer set in init()"),
            0,
            bytemuck::cast_slice(&features.bins),
        );
    }

    fn render(
        &self,
        _encoder: &mut wgpu::CommandEncoder,
        _target_view: &wgpu::TextureView,
        _intermediate_view: Option<&wgpu::TextureView>,
        _feedback_view: Option<&wgpu::TextureView>,
    ) {
    }

    fn bind_audio_texture(
        &mut self,
        device: &wgpu::Device,
        audio_view: &wgpu::TextureView,
        _audio_view_isf_fft: &wgpu::TextureView,
        _audio_view_isf_wave: &wgpu::TextureView,
    ) {
        self.bind_groups_dirty = true;
        let dummy_view = bind_group::dummy_view_helper(&self.dummy_texture);
        let bg = bind_group::recreate_bind_group(
            device,
            self.bind_group_layout
                .as_ref()
                .expect("bind_group_layout set in init()"),
            self.uniform_buffer
                .as_ref()
                .expect("uniform_buffer set in init()"),
            self.storage_buffer
                .as_ref()
                .expect("storage_buffer set in init()"),
            None,
            None,
            self.sampler.as_ref().expect("sampler set in init()"),
            &self.dummy_texture,
            audio_view,
            &dummy_view,
            &self.name,
        );
        if !self.render_graph.nodes.is_empty() {
            self.render_graph.nodes[0].bind_group = Some(bg);
        } else {
            self.bind_group = Some(bg);
        }
    }

    fn bind_textures(
        &mut self,
        device: &wgpu::Device,
        audio_view: &wgpu::TextureView,
        _audio_view_isf_fft: &wgpu::TextureView,
        _audio_view_isf_wave: &wgpu::TextureView,
        feedback_view: &wgpu::TextureView,
        _intermediate_view: &wgpu::TextureView,
    ) {
        let bg = bind_group::recreate_bind_group(
            device,
            self.bind_group_layout
                .as_ref()
                .expect("bind_group_layout set in init()"),
            self.uniform_buffer
                .as_ref()
                .expect("uniform_buffer set in init()"),
            self.storage_buffer
                .as_ref()
                .expect("storage_buffer set in init()"),
            None,
            None,
            self.sampler.as_ref().expect("sampler set in init()"),
            &self.dummy_texture,
            audio_view,
            feedback_view,
            &self.name,
        );
        if !self.render_graph.nodes.is_empty() {
            self.render_graph.nodes[0].bind_group = Some(bg);
        } else {
            self.bind_group = Some(bg);
        }
        self.bind_groups_dirty = false;
    }

    fn render_graph(&self) -> Option<&RenderGraph> {
        Some(&self.render_graph)
    }
}
