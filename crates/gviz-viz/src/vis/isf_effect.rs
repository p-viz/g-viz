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
    pass_uniform_buffers: HashMap<usize, ((u32, u32), wgpu::Buffer)>,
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
            pass_uniform_buffers: HashMap::new(),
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

    pub fn pass_uniform_buffer(&self, pass_idx: usize) -> Option<&wgpu::Buffer> {
        self.pass_uniform_buffers.get(&pass_idx).map(|(_, b)| b)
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

        self.uniforms.frame = 0;
        self.pass_uniform_buffers.clear();
        let float_format = if device
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE)
        {
            wgpu::TextureFormat::Rgba32Float
        } else {
            wgpu::TextureFormat::Rgba16Float
        };

        let mut graph = RenderGraph::new();
        if !self.isf_metadata.passes.is_empty() {
            let mut last_pass_blit_target: Option<String> = None;
            for (pass_idx, pass) in self.isf_metadata.passes.iter().enumerate() {
                let is_last = pass_idx == self.isf_metadata.passes.len() - 1;
                let needs_intermediate = !is_last || pass.persistent;
                let output = if needs_intermediate {
                    let target_name = pass
                        .target
                        .clone()
                        .unwrap_or_else(|| format!("_isf_pass_{}", pass_idx));
                    if is_last {
                        last_pass_blit_target = Some(target_name.clone());
                    }
                    Some(target_name)
                } else {
                    None
                };

                let (pass_w, pass_h) = if needs_intermediate {
                    pass.resolve_dimensions(config.width, config.height)
                } else {
                    (config.width, config.height)
                };
                let target_format = if needs_intermediate && pass.float {
                    float_format
                } else {
                    config.texture_format
                };
                if let Some(ref out_name) = output {
                    graph.set_target_spec(out_name.clone(), pass_w, pass_h, target_format);
                }
                if (pass_w, pass_h) != (config.width, config.height) {
                    let mut pass_uniforms = self.uniforms;
                    pass_uniforms.resolution = [pass_w as f32, pass_h as f32];
                    let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(&format!("{} Pass {} Uniforms", self.name, pass_idx)),
                        contents: cast_slice(&[pass_uniforms]),
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    });
                    self.pass_uniform_buffers
                        .insert(pass_idx, ((pass_w, pass_h), buf));
                }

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
                        if other_pass_idx < pass_idx {
                            node_inputs.push(NodeInput::Texture(target.clone()));
                        } else if other_pass.persistent {
                            node_inputs.push(NodeInput::Feedback(target.clone()));
                        }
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
                            format: target_format,
                            // `Rgba32Float` is not blendable in wgpu; `None`
                            // overwrites directly (equivalent to REPLACE).
                            blend: None,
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

            if let Some(last_target) = last_pass_blit_target {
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
        for ((pw, ph), buf) in self.pass_uniform_buffers.values() {
            let mut pass_uniforms = self.uniforms;
            pass_uniforms.resolution = [*pw as f32, *ph as f32];
            queue.write_buffer(buf, 0, cast_slice(&[pass_uniforms]));
        }
        self.uniforms.frame = self.uniforms.frame.wrapping_add(1);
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
        self.isf_metadata.passes.len() > 1 || self.isf_metadata.passes.iter().any(|p| p.persistent)
    }

    fn render_graph(&self) -> Option<&RenderGraph> {
        Some(&self.render_graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::isf::{deserialize_isf, extract_isf_block, transpile_isf_passes};

    fn test_device_queue() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;
        let mut features = wgpu::Features::empty();
        if adapter
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE)
        {
            features |= wgpu::Features::FLOAT32_FILTERABLE;
        }
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("isf-test-device"),
            required_features: features,
            ..Default::default()
        }))
        .ok()
    }

    fn readback_rgba(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex: &wgpu::Texture,
        w: u32,
        h: u32,
    ) -> Vec<u8> {
        let bpr = (w * 4).div_ceil(256) * 256;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("isf-readback"),
            size: (bpr * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(enc.finish()));
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range().unwrap();
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h as usize {
            let start = row * bpr as usize;
            pixels.extend_from_slice(&data[start..start + (w * 4) as usize]);
        }
        drop(data);
        staging.unmap();
        pixels
    }

    #[test]
    fn multipass_isf_accumulates_persistent_float_buffers_across_frames() {
        let Some((device, queue)) = test_device_queue() else {
            return;
        };
        let src = r#"/*{
  "INPUTS": [
    { "NAME": "speed", "TYPE": "float", "DEFAULT": 1.0, "MIN": 1.0, "MAX": 1.0 }
  ],
  "PASSES": [
    { "TARGET": "timeBuffer", "PERSISTENT": true, "FLOAT": true, "WIDTH": 1, "HEIGHT": 1 },
    { "TARGET": "slotBuffer", "PERSISTENT": true, "FLOAT": true, "WIDTH": 4, "HEIGHT": 1 },
    { "TARGET": "finalOutput" }
  ],
  "ISFVSN": "2"
}*/
void main() {
    if (PASSINDEX == 0) {
        vec4 prev = IMG_NORM_PIXEL(timeBuffer, vec2(0.5));
        float t = (FRAMEINDEX == 0) ? 0.1 : prev.r + speed * TIMEDELTA;
        gl_FragColor = vec4(t, 0.0, 0.0, 1.0);
    } else if (PASSINDEX == 1) {
        float x = isf_FragNormCoord.x;
        if (x < 0.25) { gl_FragColor = vec4(0.2, 0.0, 0.0, 1.0); }
        else if (x < 0.5) { gl_FragColor = vec4(0.4, 0.0, 0.0, 1.0); }
        else if (x < 0.75) { gl_FragColor = vec4(0.6, 0.0, 0.0, 1.0); }
        else { gl_FragColor = vec4(0.8, 0.0, 0.0, 1.0); }
    } else {
        float t = IMG_NORM_PIXEL(timeBuffer, vec2(0.5)).r;
        float slot3 = IMG_NORM_PIXEL(slotBuffer, vec2(0.875, 0.5)).r;
        gl_FragColor = vec4(clamp(t, 0.0, 1.0), slot3, 0.5, 1.0);
    }
}
"#;
        let json = extract_isf_block(src).expect("ISF JSON block");
        let mut meta = deserialize_isf(&json).expect("ISF metadata");
        let (final_wgsl, pass_wgsls) = transpile_isf_passes(src).expect("transpile multipass ISF");
        assert_eq!(pass_wgsls.len(), 3);
        for (p, w) in meta.passes.iter_mut().zip(pass_wgsls) {
            p.wgsl = Some(w);
        }

        let (w, h) = (16u32, 16u32);
        let config = RenderConfig {
            width: w,
            height: h,
            grid_width: w,
            grid_height: h,
            texture_format: wgpu::TextureFormat::Rgba8Unorm,
            transition_speed: crate::renderer::TransitionSpeed::Standard,
            grid_refresh_rate: 60,
            enable_profiling: false,
        };

        let mut effect = IsfEffect::new("test_multipass", meta, final_wgsl);
        effect.init(&device, &config);
        assert!(effect.is_multi_pass());

        let mk_tex = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let target = mk_tex("target");
        let dummy = mk_tex("dummy");
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let dummy_view = dummy.create_view(&wgpu::TextureViewDescriptor::default());
        let features = AudioFeatures::default();

        let mut render_frame = |time: f32, dt: f32| -> [u8; 4] {
            effect.update(&queue, &features, time, dt, (w, h));
            effect.bind_textures(
                &device,
                &dummy_view,
                &dummy_view,
                &dummy_view,
                &dummy_view,
                &dummy_view,
            );
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let ext = [("audio".to_string(), &dummy_view)];
            effect
                .render_graph()
                .execute(&mut enc, &target_view, &ext, &features);
            queue.submit(Some(enc.finish()));
            let px = readback_rgba(&device, &queue, &target, w, h);
            [px[0], px[1], px[2], px[3]]
        };

        // Frame 0: FRAMEINDEX == 0 -> t = 0.1 (~26), slot3 = 0.8 (~204), b = 0.5 (~128)
        let f0 = render_frame(10.0, 0.25);
        // Frame 1: FRAMEINDEX == 1 -> t = 0.1 + 0.25 = 0.35 (~89)
        let f1 = render_frame(10.25, 0.25);
        // Frame 2: FRAMEINDEX == 2 -> t = 0.35 + 0.25 = 0.60 (~153)
        let f2 = render_frame(10.50, 0.25);

        assert!(
            (f0[0] as i32 - 26).abs() <= 4,
            "Frame 0 red should be ~26 (0.1), got {f0:?}"
        );
        assert!(
            (f0[1] as i32 - 204).abs() <= 4,
            "Frame 0 green (4x1 slot3) should be ~204 (0.8), got {f0:?}"
        );
        assert!(
            (f1[0] as i32 - 89).abs() <= 4,
            "Frame 1 red should accumulate to ~89 (0.35), got {f1:?}"
        );
        assert!(
            (f2[0] as i32 - 153).abs() <= 4,
            "Frame 2 red should accumulate to ~153 (0.60), got {f2:?}"
        );
    }
}
