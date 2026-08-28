use super::VisualEffect;
use crate::fft::features::AudioFeatures;
use crate::renderer::pipeline;
use crate::renderer::{
    FullscreenQuadDraw, NodeInput, PassLoadOp, RenderConfig, RenderGraph, RenderGraphNode,
    ShaderUniforms,
};
use crate::shaders::isf::IsfMetadata;
use crate::vis::isf_uniform;
use bytemuck::Zeroable;
use bytemuck::cast_slice;
use std::borrow::Cow;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

pub struct IsfEffect {
    name: String,
    bind_group_layout: Option<wgpu::BindGroupLayout>,
    uniform_buffer: Option<wgpu::Buffer>,
    storage_buffer: Option<wgpu::Buffer>,
    uniforms: ShaderUniforms,
    dummy_texture: Option<wgpu::Texture>,
    sampler: Option<wgpu::Sampler>,
    pub(crate) isf_metadata: IsfMetadata,
    pub(crate) wgsl_source: String,
    isf_uniform_buffer: Option<wgpu::Buffer>,
    isf_uniform_data: Vec<u8>,
    render_graph: RenderGraph,
    bind_groups_dirty: bool,
    auto_phases: HashMap<String, f32>,
    isf_image: Option<crate::vis::isf_texture::IsfImageTexture>,
}

impl IsfEffect {
    pub fn new(name: impl Into<String>, isf_metadata: IsfMetadata, wgsl_source: String) -> Self {
        Self {
            name: name.into(),
            bind_group_layout: None,
            uniform_buffer: None,
            storage_buffer: None,
            uniforms: ShaderUniforms::zeroed(),
            dummy_texture: None,
            sampler: None,
            isf_metadata,
            wgsl_source,
            isf_uniform_buffer: None,
            isf_uniform_data: Vec::new(),
            render_graph: RenderGraph::new(),
            bind_groups_dirty: true,
            auto_phases: HashMap::new(),
            isf_image: None,
        }
    }

    pub fn bind_group_layout(&self) -> Option<&wgpu::BindGroupLayout> {
        self.bind_group_layout.as_ref()
    }

    pub fn isf_uniform_buffer(&self) -> Option<&wgpu::Buffer> {
        self.isf_uniform_buffer.as_ref()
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

    fn serialize_isf_data(&mut self, features: &AudioFeatures, dt: f32) -> Vec<u8> {
        let overrides = isf_uniform::generate_isf_auto_values(
            &self.isf_metadata.inputs,
            &mut self.auto_phases,
            features,
            dt,
        );
        isf_uniform::create_isf_uniform_data_with_overrides(&self.isf_metadata.inputs, &overrides)
    }

    pub(crate) fn isf_image_view(&self) -> Option<&wgpu::TextureView> {
        self.isf_image.as_ref().map(|t| &t.view)
    }
}

impl VisualEffect for IsfEffect {
    fn name(&self) -> &str {
        &self.name
    }

    fn shader_type(&self) -> &'static str {
        "ISF"
    }

    fn init(&mut self, device: &wgpu::Device, config: &RenderConfig) {
        let isf_buffer_size = isf_uniform::calculate_isf_buffer_size(&self.isf_metadata.inputs);
        let layout_entries = crate::vis::dynamic_effect::create_base_layout_entries(
            true,
            isf_buffer_size > 0,
            false,
        );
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

        if isf_buffer_size > 0 {
            self.isf_uniform_data = isf_uniform::create_isf_uniform_data(&self.isf_metadata.inputs);
            self.isf_uniform_buffer = Some(device.create_buffer_init(
                &wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("{} ISF Uniforms", self.name)),
                    contents: &self.isf_uniform_data,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                },
            ));
        }

        self.dummy_texture = Some(crate::vis::bind_group::create_dummy_ichannel_texture(
            device,
        ));
        let sampler = pipeline::create_linear_sampler(device);
        self.sampler = Some(sampler);

        let wants_image = self
            .isf_metadata
            .inputs
            .iter()
            .any(|p| matches!(p.type_.as_str(), "image" | "texture"));
        if wants_image && self.isf_image.is_none() {
            self.isf_image = crate::vis::isf_texture::create_pviz_texture(device);
        }

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(&format!("{} Pipeline Layout", self.name)),
            bind_group_layouts: &[Some(
                self.bind_group_layout
                    .as_ref()
                    .expect("bind_group_layout set in init()"),
            )],
            immediate_size: 0,
        });

        let mut graph = RenderGraph::new();
        if !self.isf_metadata.passes.is_empty() {
            for (pass_idx, pass) in self.isf_metadata.passes.iter().enumerate() {
                let is_last = pass_idx == self.isf_metadata.passes.len() - 1;
                let output = if let Some(ref target) = pass.target {
                    Some(target.clone())
                } else if is_last {
                    None
                } else {
                    Some(format!("_isf_pass_{}", pass_idx))
                };

                let mut node_inputs = Vec::new();
                for param in &self.isf_metadata.inputs {
                    match param.type_.as_str() {
                        "image" | "audio" | "audioFFT" | "texture" => {
                            node_inputs.push(NodeInput::External("audio".to_string()));
                        }
                        _ => {}
                    }
                }

                for (other_pass_idx, other_pass) in self.isf_metadata.passes.iter().enumerate() {
                    if let Some(ref target) = other_pass.target {
                        let node_input = if other_pass_idx >= pass_idx {
                            NodeInput::Feedback(target.clone())
                        } else {
                            NodeInput::Texture(target.clone())
                        };
                        node_inputs.push(node_input);
                    }
                }

                let vs_module = device
                    .create_shader_module(wgpu::include_wgsl!("shaders/fullscreen_quad.wgsl"));
                let fs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&format!("{} ISF Pass Shader: Pass {}", self.name, pass_idx)),
                    source: wgpu::ShaderSource::Wgsl(Cow::Owned(
                        pass.wgsl.as_ref().expect("pass WGSL source loaded").clone(),
                    )),
                });

                let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(&format!(
                        "{} ISF Pass Pipeline: Pass {}",
                        self.name, pass_idx
                    )),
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
                });

                graph.add_node(RenderGraphNode {
                    name: format!("Pass {}", pass_idx),
                    pipeline: Some(pipeline),
                    bind_group: None,
                    output,
                    inputs: node_inputs,
                    load_op: PassLoadOp::Clear(wgpu::Color::BLACK),
                    draw_call: Box::new(FullscreenQuadDraw),
                });
            }

            if let Some(ref last_target) = self
                .isf_metadata
                .passes
                .last()
                .expect("passes non-empty")
                .target
            {
                let blit_pipeline = {
                    let vs_module = device
                        .create_shader_module(wgpu::include_wgsl!("shaders/fullscreen_quad.wgsl"));
                    let blit_wgsl = r#"
                        @group(0) @binding(0) var<uniform> uniforms: vec4<f32>;
                        @group(0) @binding(4) var t_diffuse: texture_2d<f32>;
                        @group(0) @binding(5) var s_diffuse: sampler;

                        @fragment
                        fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
                            return textureSample(t_diffuse, s_diffuse, uv);
                        }
                    "#;
                    let fs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("ISF Blit Shader"),
                        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(blit_wgsl)),
                    });
                    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                        label: Some("ISF Blit Pipeline"),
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
                    })
                };

                graph.add_node(RenderGraphNode {
                    name: "__screen_blit".to_string(),
                    pipeline: Some(blit_pipeline),
                    bind_group: None,
                    output: None,
                    inputs: vec![NodeInput::Texture(last_target.clone())],
                    load_op: PassLoadOp::Clear(wgpu::Color::BLACK),
                    draw_call: Box::new(FullscreenQuadDraw),
                });
            }
        } else {
            let vs_module =
                device.create_shader_module(wgpu::include_wgsl!("shaders/fullscreen_quad.wgsl"));
            let fs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&format!("{} Shader", self.name)),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(self.wgsl_source.clone())),
            });

            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
            });

            graph.add_node(RenderGraphNode {
                name: self.name.clone(),
                pipeline: Some(pipeline),
                bind_group: None,
                output: None,
                inputs: vec![],
                load_op: PassLoadOp::Clear(wgpu::Color::BLACK),
                draw_call: Box::new(FullscreenQuadDraw),
            });
        }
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
        queue.write_buffer(
            self.storage_buffer
                .as_ref()
                .expect("storage_buffer set in init()"),
            0,
            bytemuck::cast_slice(&features.bins),
        );

        if let Some(image) = self.isf_image.as_mut() {
            let _ = image.upload(queue);
        }

        let isf_data = self.serialize_isf_data(features, dt);
        if !isf_data.is_empty() {
            queue.write_buffer(
                self.isf_uniform_buffer
                    .as_ref()
                    .expect("isf_uniform_buffer: set in init()"),
                0,
                &isf_data,
            );
        }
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
        audio_view_isf_fft: &wgpu::TextureView,
        audio_view_isf_wave: &wgpu::TextureView,
    ) {
        self.bind_groups_dirty = true;
        crate::vis::dynamic_effect::recreate_isf_bind_groups(
            self,
            device,
            audio_view,
            audio_view_isf_fft,
            audio_view_isf_wave,
            None,
        );
    }

    fn bind_textures(
        &mut self,
        device: &wgpu::Device,
        audio_view: &wgpu::TextureView,
        audio_view_isf_fft: &wgpu::TextureView,
        audio_view_isf_wave: &wgpu::TextureView,
        feedback_view: &wgpu::TextureView,
        _intermediate_view: &wgpu::TextureView,
    ) {
        crate::vis::dynamic_effect::recreate_isf_bind_groups(
            self,
            device,
            audio_view,
            audio_view_isf_fft,
            audio_view_isf_wave,
            Some(feedback_view),
        );
        self.bind_groups_dirty = false;
    }

    fn is_multi_pass(&self) -> bool {
        self.isf_metadata.passes.len() > 1
    }

    fn render_graph(&self) -> Option<&RenderGraph> {
        Some(&self.render_graph)
    }
}
