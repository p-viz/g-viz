use crate::shaders::WarpVertex;
use std::borrow::Cow;
use std::sync::Mutex;
use wgpu;

type SharedLayoutCache = (wgpu::Device, wgpu::BindGroupLayout, wgpu::PipelineLayout);

static SHARED_MILKDROP_LAYOUT: Mutex<Option<SharedLayoutCache>> = Mutex::new(None);

#[derive(Clone)]
struct StaticMilkDropPipelines {
    decay_pipeline: wgpu::RenderPipeline,
    border_pipeline: wgpu::RenderPipeline,
    video_echo_pipeline: wgpu::RenderPipeline,
    blur_pipeline: wgpu::RenderPipeline,
    warp_vs: wgpu::ShaderModule,
    comp_vs: wgpu::ShaderModule,
}

type SharedStaticCache = (
    wgpu::Device,
    wgpu::TextureFormat,
    wgpu::PipelineLayout,
    StaticMilkDropPipelines,
);

static SHARED_STATIC_PIPELINES: Mutex<Option<SharedStaticCache>> = Mutex::new(None);

/// MilkDrop multi-pass rendering pipelines.
///
/// Contains render pipelines for the Decay, Warp, Composite, and Border
/// passes used in MilkDrop preset rendering, plus an optional Per-Pixel
/// pass for presets that declare per_pixel_* equations. Bind groups for
/// warp and composite are managed separately (recreated at runtime via
/// bind_group module).
pub struct MilkDropPipelines {
    pub decay_pipeline: wgpu::RenderPipeline,
    pub warp_pipeline: wgpu::RenderPipeline,
    pub composite_pipeline: wgpu::RenderPipeline,
    /// D-02: Per-pixel fragment shader pipeline. None for presets that have
    /// no per_pixel_* equations. When Some, runs as the first pass (writes
    /// only to q_vars storage buffer; output color is discarded).
    pub per_pixel_pipeline: Option<wgpu::RenderPipeline>,
    /// Border pipeline: fullscreen quad + flat-color fragment shader with
    /// alpha blending. Renders outer (ob_*) and inner (ib_*) border
    /// rectangles when their respective alpha > 0.
    pub border_pipeline: wgpu::RenderPipeline,
    /// Video echo pipeline: blends a zoomed, oriented version of the previous
    /// frame on top of the decayed frame.
    pub video_echo_pipeline: wgpu::RenderPipeline,
}

impl MilkDropPipelines {
    /// Drop cached bind-group/pipeline layouts and static pipelines.
    ///
    /// Must be called when creating or tearing down a `VizStage` (`wgpu::Instance`),
    /// because `wgpu 30`'s `Device::eq` compares `DeviceId` without comparing the
    /// owning `Instance`/`Global`, so a new `Instance`'s `DeviceId(0, 1)` would
    /// otherwise collide with a previous `Instance`'s cached handles.
    pub fn clear_static_caches() {
        *SHARED_MILKDROP_LAYOUT
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        *SHARED_STATIC_PIPELINES
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Returns the shared MilkDrop bind group layout and pipeline layout for `device`.
    /// Every MilkDrop preset uses the identical binding layout, so creating it once per
    /// device allows `video_echo_pipeline` and `blur_pipeline` to be shared across presets.
    pub fn shared_layout(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::PipelineLayout) {
        let mut guard = SHARED_MILKDROP_LAYOUT
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((cached_dev, bgl, pl)) = guard.as_ref()
            && cached_dev == device
        {
            return (bgl.clone(), pl.clone());
        }
        let layout_entries =
            crate::vis::dynamic_effect::create_base_layout_entries(true, false, true);
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MilkDrop Shared BGL"),
            entries: &layout_entries,
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MilkDrop Shared Pipeline Layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        *guard = Some((device.clone(), bgl.clone(), pl.clone()));
        (bgl, pl)
    }

    /// Returns the cached MilkDrop Gaussian blur render pipeline for `(device, texture_format, pipeline_layout)`.
    pub fn shared_blur_pipeline(
        device: &wgpu::Device,
        texture_format: wgpu::TextureFormat,
        pipeline_layout: &wgpu::PipelineLayout,
    ) -> wgpu::RenderPipeline {
        Self::get_or_create_static(device, texture_format, pipeline_layout).blur_pipeline
    }

    fn get_or_create_static(
        device: &wgpu::Device,
        texture_format: wgpu::TextureFormat,
        pipeline_layout: &wgpu::PipelineLayout,
    ) -> StaticMilkDropPipelines {
        let mut guard = SHARED_STATIC_PIPELINES
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((cached_dev, cached_fmt, cached_pl, statics)) = guard.as_ref()
            && cached_dev == device
            && *cached_fmt == texture_format
            && cached_pl == pipeline_layout
        {
            return statics.clone();
        }

        // ── Decay pass pipeline ──────────────────────────────────────────
        let decay_vs_src = r#"
            struct VertexOutput {
                @builtin(position) position: vec4<f32>,
            };
            @vertex
            fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOutput {
                let x = f32(i32(idx) & 1) * 4.0 - 1.0;
                let y = f32(i32(idx) & 2) * 2.0 - 1.0;
                return VertexOutput(vec4<f32>(x, y, 0.0, 1.0));
            }
        "#;
        let decay_fs_src = r#"
            @fragment
            fn fs_main() -> @location(0) vec4<f32> {
                return vec4<f32>(0.0);
            }
        "#;
        let decay_vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Decay VS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(decay_vs_src)),
        });
        let decay_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Decay FS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(decay_fs_src)),
        });
        let decay_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Decay Pipeline Layout"),
                bind_group_layouts: &[],
                immediate_size: 0,
            });
        let decay_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::Constant,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::Constant,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let decay_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Decay Pipeline"),
            layout: Some(&decay_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &decay_vs,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &decay_fs,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format,
                    blend: Some(decay_blend),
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

        // ── Static Warp & Composite vertex shaders ───────────────────────
        let warp_vs_src = r#"
            struct VertexInput {
                @location(0) position: vec2<f32>,
                @location(1) uv: vec2<f32>,
            };
            struct VertexOutput {
                @builtin(position) position: vec4<f32>,
                @location(0) uv: vec2<f32>,
                @location(1) uv_orig: vec2<f32>,
            };
            @vertex
            fn vs_main(in: VertexInput) -> VertexOutput {
                var out: VertexOutput;
                out.position = vec4<f32>(in.position, 0.0, 1.0);
                out.uv = in.uv;
                out.uv_orig = in.position * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
                return out;
            }
        "#;
        let warp_vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Warp VS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(warp_vs_src)),
        });

        // Grid-based vertex shader for composite pass with rad/ang attributes.
        // Hue is read from a uniform buffer (binding 26) instead of vertex
        // attributes to reduce per-frame GPU upload from ~30KB to 16 bytes.
        let comp_vs_src = r#"
            @group(0) @binding(26) var<uniform> hue_color: vec4<f32>;

            struct VertexInput {
                @location(0) position: vec2<f32>,
                @location(1) uv: vec2<f32>,
                @location(2) rad_ang: vec2<f32>,
            };
            struct VertexOutput {
                @builtin(position) position: vec4<f32>,
                @location(0) uv: vec2<f32>,
                @location(1) uv_orig: vec2<f32>,
                @location(2) rad_ang: vec2<f32>,
                @location(3) color: vec4<f32>,
            };
            @vertex
            fn vs_main(in: VertexInput) -> VertexOutput {
                return VertexOutput(
                    vec4<f32>(in.position, 0.0, 1.0),
                    in.uv,
                    in.uv,
                    in.rad_ang,
                    hue_color,
                );
            }
        "#;
        let comp_vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Composite VS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(comp_vs_src)),
        });

        // ── Border pipeline ──────────────────────────────────────────────
        let border_vs_src = r#"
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
                return VertexOutput(
                    vec4<f32>(in.position, 0.0, 1.0),
                    in.color,
                );
            }
        "#;
        let border_fs_src = r#"
            struct FragmentInput {
                @location(0) color: vec4<f32>,
            };
            @fragment
            fn fs_main(in: FragmentInput) -> @location(0) vec4<f32> {
                return in.color;
            }
        "#;
        let border_vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Border VS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(border_vs_src)),
        });
        let border_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Border FS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(border_fs_src)),
        });
        let border_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Border Pipeline"),
            layout: Some(&decay_pipeline_layout), // no bind groups needed
            vertex: wgpu::VertexState {
                module: &border_vs,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 24, // pos(8) + color(16)
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 8,
                            shader_location: 1,
                        },
                    ],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &border_fs,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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

        // ── Video echo + blur shared fullscreen UV vertex shader ─────────
        let uv_vs_src = r#"
            struct VertexOutput {
                @builtin(position) position: vec4<f32>,
                @location(0) uv: vec2<f32>,
            };
            @vertex
            fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOutput {
                let x = f32(i32(idx) & 1) * 4.0 - 1.0;
                let y = f32(i32(idx) & 2) * 2.0 - 1.0;
                let uv = vec2<f32>(x * 0.5 + 0.5, -y * 0.5 + 0.5);
                return VertexOutput(vec4<f32>(x, y, 0.0, 1.0), uv);
            }
        "#;
        let uv_vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("MilkDrop Fullscreen UV VS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(uv_vs_src)),
        });

        let echo_fs_src = r#"
            struct MilkDropUniforms {
                q: array<f32, 32>,
                dx: f32, dy: f32, cx: f32, cy: f32, sx: f32, sy: f32, warp: f32, zoom: f32, rot: f32,
                echo_zoom: f32,
                echo_alpha: f32,
                echo_orient: f32,
            };
            @group(0) @binding(3) var texture_main: texture_2d<f32>;
            @group(0) @binding(24) var sampler_main: sampler;
            @group(0) @binding(25) var<storage, read_write> q_vars: MilkDropUniforms;

            @fragment
            fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
                let centered = uv - vec2<f32>(0.5, 0.5);
                var zoom = q_vars.echo_zoom;
                if (zoom <= 0.0) {
                    zoom = 1.0;
                }
                var zoomed = centered / zoom;
                let orient = q_vars.echo_orient;
                if (orient == 1.0) {
                    zoomed.x = -zoomed.x;
                } else if (orient == 2.0) {
                    zoomed.y = -zoomed.y;
                } else if (orient == 3.0) {
                    zoomed = -zoomed;
                }
                let sample_uv = zoomed + vec2<f32>(0.5, 0.5);
                // Explicit LOD 0.0 avoids implicit gradients over UAV-derived UVs
                // (q_vars is a storage buffer; DX12 FXC ps_5_1 rejects Sample() with X3662).
                let color = textureSampleLevel(texture_main, sampler_main, sample_uv, 0.0);
                return vec4<f32>(color.rgb, q_vars.echo_alpha);
            }
        "#;
        let echo_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Video Echo FS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(echo_fs_src)),
        });
        let video_echo_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Video Echo Pipeline"),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: &uv_vs,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &echo_fs,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::SrcAlpha,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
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

        let blur_fs_src = r#"
            @group(0) @binding(3) var blur_src: texture_2d<f32>;
            @group(0) @binding(24) var blur_smp: sampler;

            @fragment
            fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
                var offsets: array<vec2<f32>, 25> = array<vec2<f32>, 25>(
                    vec2<f32>(-2.0, -2.0), vec2<f32>(-1.0, -2.0), vec2<f32>(0.0, -2.0), vec2<f32>(1.0, -2.0), vec2<f32>(2.0, -2.0),
                    vec2<f32>(-2.0, -1.0), vec2<f32>(-1.0, -1.0), vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(2.0, -1.0),
                    vec2<f32>(-2.0,  0.0), vec2<f32>(-1.0,  0.0), vec2<f32>(0.0,  0.0), vec2<f32>(1.0,  0.0), vec2<f32>(2.0,  0.0),
                    vec2<f32>(-2.0,  1.0), vec2<f32>(-1.0,  1.0), vec2<f32>(0.0,  1.0), vec2<f32>(1.0,  1.0), vec2<f32>(2.0,  1.0),
                    vec2<f32>(-2.0,  2.0), vec2<f32>(-1.0,  2.0), vec2<f32>(0.0,  2.0), vec2<f32>(1.0,  2.0), vec2<f32>(2.0,  2.0)
                );
                var weights: array<f32, 25> = array<f32, 25>(
                    0.003765, 0.015019, 0.023792, 0.015019, 0.003765,
                    0.015019, 0.059912, 0.094907, 0.059912, 0.015019,
                    0.023792, 0.094907, 0.150342, 0.094907, 0.023792,
                    0.015019, 0.059912, 0.094907, 0.059912, 0.015019,
                    0.003765, 0.015019, 0.023792, 0.015019, 0.003765
                );
                let tex_size = vec2<f32>(textureDimensions(blur_src, 0));
                var color: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                for (var i: u32 = 0u; i < 25u; i = i + 1u) {
                    let offset = offsets[i] / tex_size;
                    color = color + textureSampleLevel(blur_src, blur_smp, uv + offset, 0.0) * weights[i];
                }
                return color;
            }
        "#;
        let blur_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Blur FS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(blur_fs_src)),
        });
        let blur_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Blur Pipeline"),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: &uv_vs,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blur_fs,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format,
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

        let statics = StaticMilkDropPipelines {
            decay_pipeline,
            border_pipeline,
            video_echo_pipeline,
            blur_pipeline,
            warp_vs,
            comp_vs,
        };
        *guard = Some((
            device.clone(),
            texture_format,
            pipeline_layout.clone(),
            statics.clone(),
        ));
        statics
    }

    /// Creates all multi-pass render pipelines, reusing cached static pipelines
    /// (decay, border, video echo) and vertex shaders per `(device, texture_format, pipeline_layout)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        texture_format: wgpu::TextureFormat,
        pipeline_layout: &wgpu::PipelineLayout,
        warp_wgsl_source: &str,
        composite_wgsl_source: &str,
        per_pixel_wgsl_source: Option<&str>,
    ) -> Self {
        let statics = Self::get_or_create_static(device, texture_format, pipeline_layout);

        // ── Warp pass pipeline ──────────────────────────────────────────
        let warp_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Warp FS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(warp_wgsl_source.to_string())),
        });

        let vertex_buffers = vec![Some(wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<WarpVertex>() as wgpu::BufferAddress,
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
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        })];

        let warp_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Warp Pipeline"),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: &statics.warp_vs,
                entry_point: Some("vs_main"),
                buffers: &vertex_buffers,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &warp_fs,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format,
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

        // ── Composite pass pipeline ─────────────────────────────────────
        let comp_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Composite FS"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(composite_wgsl_source.to_string())),
        });

        let composite_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Composite Pipeline"),
            layout: Some(pipeline_layout),
            vertex: wgpu::VertexState {
                module: &statics.comp_vs,
                entry_point: Some("vs_main"),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 24, // pos(8) + uv(8) + rad_ang(8)
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 8,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 16,
                            shader_location: 2,
                        },
                    ],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &comp_fs,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: texture_format,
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

        // ── Per-pixel pass pipeline (D-02, optional) ───────────────────
        let per_pixel_pipeline = per_pixel_wgsl_source.map(|wgsl_src| {
            let fullscreen_vs_src = r#"
                struct VertexOutput {
                    @builtin(position) position: vec4<f32>,
                    @location(0) uv: vec2<f32>,
                    @location(1) uv_orig: vec2<f32>,
                };
                @vertex
                fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOutput {
                    let x = f32(i32(idx) & 1) * 4.0 - 1.0;
                    let y = f32(i32(idx) & 2) * 2.0 - 1.0;
                    let uv = vec2<f32>(x * 0.5 + 0.5, -y * 0.5 + 0.5);
                    return VertexOutput(vec4<f32>(x, y, 0.0, 1.0), uv, uv);
                }
            "#;
            let pp_vs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Per-Pixel VS"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(fullscreen_vs_src)),
            });
            let pp_fs = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Per-Pixel FS"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(wgsl_src.to_string())),
            });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Per-Pixel Pipeline"),
                layout: Some(pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &pp_vs,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &pp_fs,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: texture_format,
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
        });

        Self {
            decay_pipeline: statics.decay_pipeline,
            warp_pipeline,
            composite_pipeline,
            per_pixel_pipeline,
            border_pipeline: statics.border_pipeline,
            video_echo_pipeline: statics.video_echo_pipeline,
        }
    }
}
