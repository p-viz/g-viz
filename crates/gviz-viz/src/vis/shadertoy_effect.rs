use super::VisualEffect;
use super::shadertoy_textures::{ShadertoyTextureRegistry, resolve_asset};
use crate::fft::features::AudioFeatures;
use crate::renderer::pipeline;
use crate::renderer::{
    FullscreenQuadDraw, NodeInput, PassLoadOp, RenderConfig, RenderGraph, RenderGraphNode,
    ShaderUniforms,
};
use crate::shaders::{ShaderToyMetadata, ShaderToyPass};
use bytemuck::Zeroable;
use bytemuck::cast_slice;
use std::borrow::Cow;
use wgpu::util::DeviceExt;

/// Host binding class of an iChannel, derived from the union of every
/// render pass's JSON inputs for that channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ChannelClass {
    /// Live audio FFT texture (music / musicstream / mic).
    #[default]
    Unbound,
    Audio,
    Buffer,
    Texture2D,
    Cubemap,
    Volume,
}

impl ChannelClass {
    fn from_input_type(type_: &str) -> Self {
        match type_ {
            "music" | "musicstream" | "mic" => ChannelClass::Audio,
            "buffer" => ChannelClass::Buffer,
            "texture" => ChannelClass::Texture2D,
            "cubemap" => ChannelClass::Cubemap,
            "volume" => ChannelClass::Volume,
            _ => ChannelClass::Unbound,
        }
    }

    fn view_dimension(self) -> wgpu::TextureViewDimension {
        match self {
            ChannelClass::Cubemap => wgpu::TextureViewDimension::Cube,
            ChannelClass::Volume => wgpu::TextureViewDimension::D3,
            _ => wgpu::TextureViewDimension::D2,
        }
    }
}

/// Classify each channel as seen by ONE render pass. Every pass gets its own
/// bind group layout derived from its own JSON inputs: cross-pass conflicts
/// (e.g. ch0 is a cubemap for Image but buffer feedback for Buffer A) are
/// resolved by giving each pass pipeline a layout matching what its WGSL
/// declares (`texture_cube<f32>` vs `texture_2d<f32>`), instead of degrading
/// both to D2 and failing shader-vs-layout validation.
pub(crate) fn classify_pass_channels(pass: &ShaderToyPass) -> [ChannelClass; 10] {
    let mut classes = [ChannelClass::Unbound; 10];
    if pass.type_ == "common" || pass.type_ == "sound" {
        return classes;
    }
    for input in &pass.inputs {
        if input.channel >= 10 {
            continue;
        }
        classes[input.channel] = ChannelClass::from_input_type(&input.type_);
    }
    classes
}

pub struct ShaderToyEffect {
    name: String,
    /// Per-pass bind group layouts (one per rendered pass, keyed by pass
    /// name). Passes whose WGSL declares different channel dimensions for
    /// the same binding (cubemap vs 2D feedback) each get a matching layout.
    pass_bind_group_layouts: Vec<(String, wgpu::BindGroupLayout)>,
    uniform_buffer: Option<wgpu::Buffer>,
    storage_buffer: Option<wgpu::Buffer>,
    uniforms: ShaderUniforms,
    dummy_texture: Option<wgpu::Texture>,
    /// 6-layer dummy for Cube-dimensioned iChannel slots.
    dummy_cube_texture: Option<wgpu::Texture>,
    /// 3D dummy for D3-dimensioned iChannel slots.
    dummy_volume_texture: Option<wgpu::Texture>,
    sampler: Option<wgpu::Sampler>,
    pub(crate) shadertoy_metadata: ShaderToyMetadata,
    render_graph: RenderGraph,
    bind_groups_dirty: bool,
    /// Embedded Shadertoy media textures allocated for this effect.
    texture_registry: ShadertoyTextureRegistry,
    /// `(channel, hash)` pairs awaiting pixel upload on first queued update.
    pending_assets: Vec<(usize, String)>,
}

impl ShaderToyEffect {
    pub fn new(name: impl Into<String>, shadertoy_metadata: ShaderToyMetadata) -> Self {
        Self {
            name: name.into(),
            pass_bind_group_layouts: Vec::new(),
            uniform_buffer: None,
            storage_buffer: None,
            uniforms: ShaderUniforms::zeroed(),
            dummy_texture: None,
            dummy_cube_texture: None,
            dummy_volume_texture: None,
            sampler: None,
            shadertoy_metadata,
            render_graph: RenderGraph::new(),
            bind_groups_dirty: true,
            texture_registry: ShadertoyTextureRegistry::new(),
            pending_assets: Vec::new(),
        }
    }

    /// The view of an embedded pack texture, if allocated.
    pub(crate) fn pack_view(&self, hash: &str) -> Option<&wgpu::TextureView> {
        self.texture_registry.view(hash)
    }

    /// The bind group layout created for one specific pass.
    pub(crate) fn pass_bind_group_layout(&self, pass_name: &str) -> Option<&wgpu::BindGroupLayout> {
        self.pass_bind_group_layouts
            .iter()
            .find(|(name, _)| name == pass_name)
            .map(|(_, bgl)| bgl)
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

    pub(crate) fn dummy_cube_texture(&self) -> &Option<wgpu::Texture> {
        &self.dummy_cube_texture
    }

    pub(crate) fn dummy_volume_texture(&self) -> &Option<wgpu::Texture> {
        &self.dummy_volume_texture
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

impl VisualEffect for ShaderToyEffect {
    fn name(&self) -> &str {
        &self.name
    }

    fn shader_type(&self) -> &'static str {
        "ShaderToy"
    }

    fn init(&mut self, device: &wgpu::Device, config: &RenderConfig) {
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
        // Dimension-matched dummies so every iChannel slot in a pass layout
        // can be bound even when the channel is unbound/unresolvable.
        self.dummy_cube_texture = Some(device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Dummy iChannel Cubemap Texture"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }));
        self.dummy_volume_texture = Some(device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Dummy iChannel Volume Texture"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        }));
        let sampler = pipeline::create_linear_sampler(device);
        self.sampler = Some(sampler);

        // Allocate embedded Shadertoy media textures (no pixel upload yet —
        // that happens on the first update() that owns the queue).
        for pass in &self.shadertoy_metadata.passes {
            if pass.type_ == "common" || pass.type_ == "sound" {
                continue;
            }
            for input in &pass.inputs {
                if input.channel >= 10
                    || self.pending_assets.iter().any(|(c, _)| *c == input.channel)
                {
                    continue;
                }
                let kind_ok = matches!(
                    ChannelClass::from_input_type(&input.type_),
                    ChannelClass::Texture2D | ChannelClass::Cubemap | ChannelClass::Volume
                );
                if !kind_ok {
                    continue;
                }
                let Some(filepath) = input.filepath.as_deref() else {
                    continue;
                };
                let Some(asset) = resolve_asset(filepath) else {
                    tracing::warn!(
                        "preset '{}': shadertoy media '{}' not in embedded pack; binding dummy",
                        self.name,
                        filepath
                    );
                    continue;
                };
                if let Some(_view) = self.texture_registry.create_empty(&asset, device) {
                    self.texture_registry.set_flip_y(&asset.hash, input.vflip());
                    self.pending_assets.push((input.channel, asset.hash));
                }
            }
        }

        self.uniforms.frame = 0;
        let buffer_format = if device
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE)
        {
            wgpu::TextureFormat::Rgba32Float
        } else {
            wgpu::TextureFormat::Rgba16Float
        };

        let mut graph = RenderGraph::new();
        self.pass_bind_group_layouts.clear();
        for pass in &self.shadertoy_metadata.passes {
            if pass.type_ == "common" || pass.type_ == "sound" {
                continue;
            }
            let is_image = pass.type_ == "image";
            let output = if is_image {
                None
            } else {
                // ShaderToy Buffer A..D are linear floating-point render targets
                // (never sRGB-encoded), matching WebGL RGBA32F semantics.
                graph.set_target_spec(
                    pass.name.clone(),
                    config.width,
                    config.height,
                    buffer_format,
                );
                Some(pass.name.clone())
            };
            let target_format = if is_image {
                config.texture_format
            } else {
                buffer_format
            };

            let mut inputs = Vec::new();
            for input in &pass.inputs {
                if input.type_ == "music" || input.type_ == "musicstream" || input.type_ == "mic" {
                    inputs.push(NodeInput::External("audio".to_string()));
                } else if input.type_ == "buffer" {
                    let fp = input.filepath.as_deref().unwrap_or("");
                    let id = input.id.as_ref().and_then(|v| v.as_str()).unwrap_or("");
                    let dest_name = if fp.contains("buffer00") || id == "4dXGR8" {
                        Some("Buffer A")
                    } else if fp.contains("buffer01") || id == "XsXGR8" {
                        Some("Buffer B")
                    } else if fp.contains("buffer02") || id == "4sXGR8" {
                        Some("Buffer C")
                    } else if fp.contains("buffer03") || id == "XdfGR8" {
                        Some("Buffer D")
                    } else {
                        None
                    };
                    if let Some(dest_name) = dest_name {
                        let src_idx = match pass.name.as_str() {
                            "Buffer A" => 0,
                            "Buffer B" => 1,
                            "Buffer C" => 2,
                            "Buffer D" => 3,
                            _ => 4,
                        };
                        let dest_idx = match dest_name {
                            "Buffer A" => 0,
                            "Buffer B" => 1,
                            "Buffer C" => 2,
                            "Buffer D" => 3,
                            _ => 4,
                        };
                        if dest_idx >= src_idx {
                            inputs.push(NodeInput::Feedback(dest_name.to_string()));
                        } else {
                            inputs.push(NodeInput::Texture(dest_name.to_string()));
                        }
                    }
                }
            }

            let vs_module =
                device.create_shader_module(wgpu::include_wgsl!("shaders/fullscreen_quad.wgsl"));
            let fs_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&format!("{} Pass Shader: {}", self.name, pass.name)),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(
                    pass.wgsl.as_ref().expect("pass WGSL source loaded").clone(),
                )),
            });

            // Per-pass layout from THIS pass's channel kinds so a pass whose
            // WGSL declares `texture_cube<f32>`/`texture_3d<f32>` at binding
            // 4+2n validates even when sibling passes bind the same channel
            // as plain 2D feedback.
            let classes = classify_pass_channels(pass);
            let channel_dims: [wgpu::TextureViewDimension; 10] =
                std::array::from_fn(|n| classes[n].view_dimension());
            let layout_entries =
                crate::vis::dynamic_effect::create_shadertoy_layout_entries(&channel_dims);
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(&format!("{} BGL: {}", self.name, pass.name)),
                entries: &layout_entries,
            });
            self.pass_bind_group_layouts.push((pass.name.clone(), bgl));
            let pass_bgl = self
                .pass_bind_group_layouts
                .last()
                .map(|(_, bgl)| bgl)
                .expect("bgl just pushed");
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{} Pipeline Layout: {}", self.name, pass.name)),
                bind_group_layouts: &[Some(pass_bgl)],
                immediate_size: 0,
            });

            let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&format!("{} Pass Pipeline: {}", self.name, pass.name)),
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
                name: pass.name.clone(),
                pipeline: Some(pipeline),
                bind_group: None,
                output,
                inputs,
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
        // Lazy pixel upload for pack textures allocated in init(). The view
        // was already bound at init, so no bind-group churn is needed after
        // this — only real pixels appear.
        if !self.pending_assets.is_empty() {
            self.texture_registry.upload_pending(queue);
            for (channel, hash) in &self.pending_assets {
                if let Some(res) = self.texture_registry.resolution(hash) {
                    self.uniforms.i_channel_resolution[*channel] = res;
                }
            }
            self.pending_assets.clear();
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
        crate::vis::dynamic_effect::recreate_shadertoy_bind_groups(self, device, audio_view);
    }

    fn bind_textures(
        &mut self,
        device: &wgpu::Device,
        audio_view: &wgpu::TextureView,
        _audio_view_isf_fft: &wgpu::TextureView,
        _audio_view_isf_wave: &wgpu::TextureView,
        _feedback_view: &wgpu::TextureView,
        _intermediate_view: &wgpu::TextureView,
    ) {
        crate::vis::dynamic_effect::recreate_shadertoy_bind_groups(self, device, audio_view);
        self.bind_groups_dirty = false;
    }

    fn is_multi_pass(&self) -> bool {
        let pass_count = self
            .shadertoy_metadata
            .passes
            .iter()
            .filter(|p| p.type_ != "common")
            .count();
        pass_count > 1
    }

    fn render_graph(&self) -> Option<&RenderGraph> {
        Some(&self.render_graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::{ShaderToyInput, ShaderToyPass};

    fn input(channel: usize, type_: &str, filepath: Option<&str>, vflip: &str) -> ShaderToyInput {
        ShaderToyInput {
            channel,
            type_: type_.to_string(),
            id: None,
            filepath: filepath.map(str::to_string),
            sampler: Some(serde_json::json!({ "vflip": vflip })),
        }
    }

    fn pass(name: &str, type_: &str, inputs: Vec<ShaderToyInput>) -> ShaderToyPass {
        ShaderToyPass {
            name: name.to_string(),
            type_: type_.to_string(),
            code: String::new(),
            inputs,
            wgsl: None,
        }
    }

    #[test]
    fn classifies_channels_per_pass() {
        // Cross-pass conflicts keep each pass's own classes: Buffer A reads
        // ch0 as a cubemap while Image reads it as buffer feedback.
        let buffer_a = pass(
            "Buffer A",
            "buffer",
            vec![input(
                0,
                "cubemap",
                Some(
                    "/media/a/488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919.jpg",
                ),
                "false",
            )],
        );
        let image = pass(
            "Image",
            "image",
            vec![
                input(0, "buffer", Some("/media/previz/buffer00.png"), "true"),
                input(1, "musicstream", Some("https://soundcloud.com/x/y"), "true"),
                input(
                    2,
                    "volume",
                    Some(
                        "/media/a/aea6b99da1d53055107966b59ac5444fc8bc7b3ce2d0bbb6a4a3cbae1d97f3aa.bin",
                    ),
                    "false",
                ),
                input(
                    3,
                    "texture",
                    Some(
                        "/media/a/f735bee5b64ef98879dc618b016ecf7939a5756040c2cde21ccb15e69a6e1cfb.png",
                    ),
                    "true",
                ),
                input(4, "buffer", Some("/media/previz/buffer00.png"), "true"),
            ],
        );
        let a_classes = classify_pass_channels(&buffer_a);
        assert_eq!(a_classes[0], ChannelClass::Cubemap, "Buffer A ch0 is cube");
        let classes = classify_pass_channels(&image);
        assert_eq!(classes[0], ChannelClass::Buffer, "Image ch0 is feedback");
        assert_eq!(
            classes[1],
            ChannelClass::Audio,
            "musicstream pipes our audio"
        );
        assert_eq!(classes[2], ChannelClass::Volume);
        assert_eq!(classes[3], ChannelClass::Texture2D);
        assert_eq!(classes[4], ChannelClass::Buffer);
        assert_eq!(classes[5], ChannelClass::Unbound);
    }

    #[test]
    fn common_and_sound_passes_have_no_classes() {
        let metadata = ShaderToyMetadata {
            audio_channel: 0,
            passes: vec![
                pass(
                    "Common",
                    "common",
                    vec![input(
                        7,
                        "cubemap",
                        Some(
                            "/media/a/488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919.jpg",
                        ),
                        "false",
                    )],
                ),
                pass("Sound", "sound", vec![input(0, "music", None, "false")]),
            ],
        };
        for p in &metadata.passes {
            assert!(
                classify_pass_channels(p)
                    .iter()
                    .all(|c| *c == ChannelClass::Unbound)
            );
        }
    }

    #[test]
    fn view_dimensions_follow_class() {
        assert_eq!(
            ChannelClass::Cubemap.view_dimension(),
            wgpu::TextureViewDimension::Cube
        );
        assert_eq!(
            ChannelClass::Volume.view_dimension(),
            wgpu::TextureViewDimension::D3
        );
        assert_eq!(
            ChannelClass::Texture2D.view_dimension(),
            wgpu::TextureViewDimension::D2
        );
    }

    #[test]
    fn vflip_defaults_and_parses() {
        assert!(!input(0, "texture", None, "false").vflip());
        assert!(input(0, "texture", None, "true").vflip());
        let no_sampler = ShaderToyInput {
            channel: 0,
            type_: "texture".into(),
            id: None,
            filepath: None,
            sampler: None,
        };
        assert!(
            !no_sampler.vflip(),
            "missing sampler block defaults to false"
        );
    }
}
