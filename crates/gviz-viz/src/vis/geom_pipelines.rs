use crate::shaders::GeometryVertex;
use std::borrow::Cow;
use wgpu;

/// MilkDrop geometry pipeline collection for custom shape/wave rendering.
///
/// Contains 8 render pipelines for shape_fill, line, point and border primitives
/// in both standard and additive blend modes. Border uses TriangleStrip so the
/// outline has actual width (project-m parity) instead of a 1px GPU line.
pub struct GeometryPipelines {
    pub shape_fill_pipeline: wgpu::RenderPipeline,
    pub shape_fill_additive_pipeline: wgpu::RenderPipeline,
    pub line_pipeline: wgpu::RenderPipeline,
    pub line_additive_pipeline: wgpu::RenderPipeline,
    pub point_pipeline: wgpu::RenderPipeline,
    pub point_additive_pipeline: wgpu::RenderPipeline,
    pub border_pipeline: wgpu::RenderPipeline,
    pub border_additive_pipeline: wgpu::RenderPipeline,
}

impl GeometryPipelines {
    /// Creates all 6 geometry pipelines with the given device and texture format.
    ///
    /// - VS/FS shader modules are compiled from inline WGSL.
    /// - Vertex buffer layout matches GeometryVertex struct layout.
    /// - Standard blend: src_alpha / one_minus_src_alpha
    /// - Additive blend: src_alpha / one
    pub fn new(device: &wgpu::Device, texture_format: wgpu::TextureFormat) -> Self {
        // Compile pass-through VS/FS shader modules for geometry
        let geom_vs_src = r#"
            struct VertexInput {
                @location(0) position: vec2<f32>,
                @location(1) color: vec4<f32>,
            };
            struct VertexOutput {
                @builtin(position) position: vec4<f32>,
                @location(0) color: vec4<f32>,
            };
            @vertex
            fn vs_main(in: VertexInput) -> VertexOutput {
                var out: VertexOutput;
                out.position = vec4<f32>(in.position, 0.0, 1.0);
                out.color = in.color;
                return out;
            }
        "#;
        let geom_fs_src = r#"
            struct VertexOutput {
                @builtin(position) position: vec4<f32>,
                @location(0) color: vec4<f32>,
            };
            @fragment
            fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
                return in.color;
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

        let geom_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Geom Pipeline Layout"),
            bind_group_layouts: &[],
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
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let create_geom_pipeline =
            |topology: wgpu::PrimitiveTopology, blend: wgpu::BlendState| -> wgpu::RenderPipeline {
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
                        module: &geom_fs,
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

        Self {
            shape_fill_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                standard_blend,
            ),
            shape_fill_additive_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::TriangleList,
                additive_blend,
            ),
            line_pipeline: create_geom_pipeline(wgpu::PrimitiveTopology::LineStrip, standard_blend),
            line_additive_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::LineStrip,
                additive_blend,
            ),
            point_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::PointList,
                standard_blend,
            ),
            point_additive_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::PointList,
                additive_blend,
            ),
            border_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::TriangleStrip,
                standard_blend,
            ),
            border_additive_pipeline: create_geom_pipeline(
                wgpu::PrimitiveTopology::TriangleStrip,
                additive_blend,
            ),
        }
    }
}
