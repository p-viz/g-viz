use crate::shaders::GeometryVertex;
use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use wgpu;

type SharedGeomCache = (
    wgpu::Device,
    wgpu::TextureFormat,
    Arc<GeometryPipelines>,
    wgpu::BindGroupLayout,
);

static SHARED_GEOM_PIPELINES: Mutex<Option<SharedGeomCache>> = Mutex::new(None);

/// MilkDrop geometry pipeline collection for custom shape/wave rendering.
///
/// Contains 10 render pipelines: shape_fill (+ textured variant), line,
/// point and border primitives, each in standard and additive blend modes.
/// Border uses TriangleStrip so the outline has actual width (project-m
/// parity) instead of a 1px GPU line. All pipelines share one bind group
/// layout carrying the feedback texture (@3) + sampler (@24) — untextured
/// shaders simply ignore it — so draws can interleave without rebinding.
pub struct GeometryPipelines {
    pub shape_fill_pipeline: wgpu::RenderPipeline,
    pub shape_fill_additive_pipeline: wgpu::RenderPipeline,
    pub shape_fill_textured_pipeline: wgpu::RenderPipeline,
    pub shape_fill_textured_additive_pipeline: wgpu::RenderPipeline,
    pub line_pipeline: wgpu::RenderPipeline,
    pub line_additive_pipeline: wgpu::RenderPipeline,
    pub point_pipeline: wgpu::RenderPipeline,
    pub point_additive_pipeline: wgpu::RenderPipeline,
    pub border_pipeline: wgpu::RenderPipeline,
    pub border_additive_pipeline: wgpu::RenderPipeline,
}

impl GeometryPipelines {
    /// Drop cached geometry pipelines and bind-group layout (see `MilkDropPipelines::clear_static_caches`).
    pub fn clear_static_cache() {
        *SHARED_GEOM_PIPELINES
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Returns cached geometry pipelines and bind group layout for `(device, texture_format)`,
    /// compiling them once per device/format instead of on every MilkDrop preset init.
    pub fn get_or_create(
        device: &wgpu::Device,
        texture_format: wgpu::TextureFormat,
    ) -> (Arc<Self>, wgpu::BindGroupLayout) {
        let mut guard = SHARED_GEOM_PIPELINES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((cached_dev, cached_fmt, pipes, bgl)) = guard.as_ref()
            && cached_dev == device
            && *cached_fmt == texture_format
        {
            return (Arc::clone(pipes), bgl.clone());
        }
        let (pipes, bgl) = Self::new(device, texture_format);
        let pipes = Arc::new(pipes);
        *guard = Some((
            device.clone(),
            texture_format,
            Arc::clone(&pipes),
            bgl.clone(),
        ));
        (pipes, bgl)
    }

    /// Creates all geometry pipelines with the given device and texture
    /// format. Returns them together with the texture bind group layout
    /// (feedback @3 + sampler @24) used by every geometry pipeline.
    ///
    /// - VS/FS shader modules are compiled from inline WGSL.
    /// - Vertex buffer layout matches GeometryVertex struct layout
    ///   ([x,y] position, [r,g,b,a] color, [u,v] tex coords).
    /// - Standard blend: src_alpha / one_minus_src_alpha
    /// - Additive blend: src_alpha / one
    pub fn new(
        device: &wgpu::Device,
        texture_format: wgpu::TextureFormat,
    ) -> (Self, wgpu::BindGroupLayout) {
        // Compile pass-through VS/FS shader modules for geometry
        let geom_vs_src = r#"
            struct VertexInput {
                @location(0) position: vec2<f32>,
                @location(1) color: vec4<f32>,
                @location(2) uv: vec2<f32>,
            };
            struct VertexOutput {
                @builtin(position) position: vec4<f32>,
                @location(0) color: vec4<f32>,
                @location(1) uv: vec2<f32>,
            };
            @vertex
            fn vs_main(in: VertexInput) -> VertexOutput {
                var out: VertexOutput;
                // Nudge vertices lying exactly on the NDC ±1.0 clip edge inward
                // by 0.0005 so Vulkan's diamond-exit line/point rasterizer hits
                // the edge pixel center (fixes x=0 / y=0 edge-seeded waves).
                var pos = in.position;
                if (abs(abs(pos.x) - 1.0) < 0.0005) {
                    pos.x = sign(pos.x) * 0.9995;
                }
                if (abs(abs(pos.y) - 1.0) < 0.0005) {
                    pos.y = sign(pos.y) * 0.9995;
                }
                out.position = vec4<f32>(pos, 0.0, 1.0);
                out.color = in.color;
                out.uv = in.uv;
                return out;
            }
        "#;
        let geom_fs_src = r#"
            struct VertexOutput {
                @builtin(position) position: vec4<f32>,
                @location(0) color: vec4<f32>,
                @location(1) uv: vec2<f32>,
            };
            @group(0) @binding(3) var feedback_tex: texture_2d<f32>;
            @group(0) @binding(24) var feedback_sampler: sampler;
            @fragment
            fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
                return in.color;
            }
        "#;
        let textured_fs_src = r#"
            struct VertexOutput {
                @builtin(position) position: vec4<f32>,
                @location(0) color: vec4<f32>,
                @location(1) uv: vec2<f32>,
            };
            @group(0) @binding(3) var feedback_tex: texture_2d<f32>;
            @group(0) @binding(24) var feedback_sampler: sampler;
            @fragment
            fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
                let texel = textureSample(feedback_tex, feedback_sampler, in.uv);
                return in.color * texel;
            }
        "#;
        let geom_vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Geom VS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(geom_vs_src)),
        });
        let geom_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Geom FS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(geom_fs_src)),
        });
        let textured_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Geom Textured FS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(textured_fs_src)),
        });

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Geom Tex BGL"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 24,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let geom_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Geom Pipeline Layout"),
            bind_group_layouts: &[Some(&tex_bgl)],
            immediate_size: 0,
        });

        let geom_vertex_layouts = vec![Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GeometryVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        })];

        let standard_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::SrcAlpha,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let create_geom_pipeline = |topology: wgpu::PrimitiveTopology,
                                    blend: wgpu::BlendState,
                                    fragment: &wgpu::ShaderModule|
         -> wgpu::RenderPipeline {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(&format!("Geom Pipeline {:?}", topology)),
                layout: Some(&geom_layout),
                vertex: wgpu::VertexState {
                    module: &geom_vs,
                    entry_point: Some("vs_main"),
                    buffers: &geom_vertex_layouts,
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: fragment,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: texture_format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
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

        let pipelines = Self {
            shape_fill_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                standard_blend,
                &geom_fs,
            ),
            shape_fill_additive_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                additive_blend,
                &geom_fs,
            ),
            shape_fill_textured_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                standard_blend,
                &textured_fs,
            ),
            shape_fill_textured_additive_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                additive_blend,
                &textured_fs,
            ),
            line_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::LineStrip,
                standard_blend,
                &geom_fs,
            ),
            line_additive_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::LineStrip,
                additive_blend,
                &geom_fs,
            ),
            point_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::PointList,
                standard_blend,
                &geom_fs,
            ),
            point_additive_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::PointList,
                additive_blend,
                &geom_fs,
            ),
            border_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::TriangleStrip,
                standard_blend,
                &geom_fs,
            ),
            border_additive_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::TriangleStrip,
                additive_blend,
                &geom_fs,
            ),
        };

        (pipelines, tex_bgl)
    }
}
