use super::GeometryPipelines;
use super::VisualEffect;
use super::isf_effect::IsfEffect;
use super::milkdrop_effect::MilkDropEffect;
use super::shadertoy_effect::{ChannelClass, ShaderToyEffect};
use super::wgsl_effect::WgslEffect;
use crate::fft::features::AudioFeatures;
use crate::renderer::{NodeInput, RenderConfig, RenderGraph, RenderGraphDraw, RenderGraphNode};
use crate::shaders::DynamicDrawCall;
use crate::shaders::MathEngine;
use crate::shaders::ShaderToyMetadata;
use crate::shaders::isf::IsfMetadata;
use std::sync::{Arc, Mutex};

/// Holds MilkDrop noise texture resources.
#[derive(Clone)]
pub struct NoiseTextures {
    pub lq: (wgpu::Texture, wgpu::TextureView),
    pub mq: (wgpu::Texture, wgpu::TextureView),
    pub hq: (wgpu::Texture, wgpu::TextureView),
    pub vol_hq: (wgpu::Texture, wgpu::TextureView),
}

pub struct MilkDropDecayDraw {
    pub decay_factor: Arc<std::sync::atomic::AtomicU32>,
}

impl RenderGraphDraw for MilkDropDecayDraw {
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, _features: &AudioFeatures) {
        let decay = f32::from_bits(self.decay_factor.load(std::sync::atomic::Ordering::Relaxed));
        pass.set_blend_constant(wgpu::Color {
            r: decay as f64,
            g: decay as f64,
            b: decay as f64,
            a: decay as f64,
        });
        pass.draw(0..3, 0..1);
    }
}

pub struct MilkDropVideoEchoDraw;

impl RenderGraphDraw for MilkDropVideoEchoDraw {
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, _features: &AudioFeatures) {
        pass.draw(0..3, 0..1);
    }
}

pub struct MilkDropGeometryDraw {
    pub geom_draw_calls: Arc<Mutex<Vec<DynamicDrawCall>>>,
    pub geom_pipelines: Arc<GeometryPipelines>,
    pub geom_vertex_buffer: Arc<wgpu::Buffer>,
    /// Feedback texture+sampler group for (textured) shape fills; shared
    /// with the effect so rebinds refresh it in place.
    pub geom_tex_bind_group: Arc<Mutex<Option<wgpu::BindGroup>>>,
}

impl RenderGraphDraw for MilkDropGeometryDraw {
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, _features: &AudioFeatures) {
        let draw_calls = self
            .geom_draw_calls
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if draw_calls.is_empty() {
            return;
        }
        let tex_group = self
            .geom_tex_bind_group
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        pass.set_vertex_buffer(0, self.geom_vertex_buffer.slice(..));

        for draw in &*draw_calls {
            if draw.vertex_count == 0 {
                continue;
            }
            let pipeline = match draw.pipeline_type.as_str() {
                "shape_fill" => Some(&self.geom_pipelines.shape_fill_pipeline),
                "shape_fill_additive" => Some(&self.geom_pipelines.shape_fill_additive_pipeline),
                "shape_fill_textured" => Some(&self.geom_pipelines.shape_fill_textured_pipeline),
                "shape_fill_textured_additive" => {
                    Some(&self.geom_pipelines.shape_fill_textured_additive_pipeline)
                }
                "line" => Some(&self.geom_pipelines.line_pipeline),
                "line_additive" => Some(&self.geom_pipelines.line_additive_pipeline),
                "point" => Some(&self.geom_pipelines.point_pipeline),
                "point_additive" => Some(&self.geom_pipelines.point_additive_pipeline),
                "border" => Some(&self.geom_pipelines.border_pipeline),
                "border_additive" => Some(&self.geom_pipelines.border_additive_pipeline),
                _ => None,
            };
            if let Some(pipe) = pipeline {
                // Every geometry pipeline shares the feedback-texture layout.
                if let Some(bg) = tex_group.as_ref() {
                    pass.set_bind_group(0, bg, &[]);
                }
                pass.set_pipeline(pipe);
                pass.draw(
                    draw.vertex_offset..(draw.vertex_offset + draw.vertex_count),
                    0..1,
                );
            }
        }
    }
}

pub struct MilkDropWarpDraw {
    pub vertex_buffer: Arc<wgpu::Buffer>,
    pub vertex_count: Arc<std::sync::atomic::AtomicU32>,
}

impl RenderGraphDraw for MilkDropWarpDraw {
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, _features: &AudioFeatures) {
        let count = self.vertex_count.load(std::sync::atomic::Ordering::Relaxed);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..count, 0..1);
    }
}

pub struct MilkDropBorderDraw {
    pub vertex_buffer: Arc<wgpu::Buffer>,
}

impl RenderGraphDraw for MilkDropBorderDraw {
    fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>, _features: &AudioFeatures) {
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        // 24 vertices for outer border (ob_*) + 24 vertices for inner border (ib_*).
        pass.draw(0..48, 0..1);
    }
}

/// Build the shared bind group layout entries for all effect types.
/// Returns a Vec of BindGroupLayoutEntry with bindings 0, 1, 3, 24
/// plus optional bindings 2 (ISF) and 25 (MilkDrop) and iChannels 4-23.
pub fn create_base_layout_entries(
    include_milkdrop_ichannels: bool,
    has_isf: bool,
    has_milkdrop: bool,
) -> Vec<wgpu::BindGroupLayoutEntry> {
    use crate::renderer::bindings::{
        BINDING_FEEDBACK, BINDING_HUE, BINDING_ISF_UNIFORM, BINDING_MILKDROP_Q, BINDING_SAMPLER,
        BINDING_STORAGE, BINDING_UNIFORM, ichannel_sampler, ichannel_texture,
    };

    let mut entries = vec![
        wgpu::BindGroupLayoutEntry {
            binding: BINDING_UNIFORM,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: BINDING_STORAGE,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
    ];

    if has_isf {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: BINDING_ISF_UNIFORM,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
    }

    entries.push(wgpu::BindGroupLayoutEntry {
        binding: BINDING_FEEDBACK,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    });
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: BINDING_SAMPLER,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    });

    if has_milkdrop {
        // Geometry consts buffer (binding 31, 1600 floats) — shared with
        // the per-frame warp-field alias at 35; readable by fragment warp
        // for D-02(A) mesh-equivalent sampling.
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: crate::renderer::bindings::BINDING_GEOM_CONSTS,
            visibility: wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: BINDING_MILKDROP_Q,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(176),
            },
            count: None,
        });
        // Megabuf bindings (contract 27/28): fragment-stage read-only view
        // of the compute passes' buffers, so the per-pixel pass observes
        // post-per-frame values. Declared here so every MilkDrop fragment
        // pipeline (warp, per-pixel, composite) shares one layout; shaders
        // that don't reference them simply ignore the bindings.
        for binding in [
            crate::renderer::bindings::BINDING_MEGABUF,
            crate::renderer::bindings::BINDING_GMEGABUF,
        ] {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: BINDING_HUE,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: wgpu::BufferSize::new(16),
            },
            count: None,
        });
        // Phase 5: Texture pack bindings 22-23 are now handled by the
        // iChannel9 slot when `include_milkdrop_ichannels` is true
        // (which it is for milkdrop effects). The shader preamble's
        // `sampler_<texpack_name>` macros all expand to
        // `sampler2D(texpack_texture, texpack_sampler)` which is bound at
        // iChannel9 (binding 22). The host side binds the loaded
        // texture-pack texture there (see recreate_milkdrop_bind_groups
        // and bind_group::recreate_bind_groups_milkdrop).
    }

    if include_milkdrop_ichannels {
        for n in 0..10 {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: ichannel_texture(n),
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: ichannel_sampler(n),
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
        }
    }

    entries
}

/// Build bind group layout entries for ShaderToy effects: the base contract
/// bindings (uniform 0, FFT storage 1, feedback 3, sampler 24) plus ten
/// iChannel texture/sampler pairs whose view dimensions follow each
/// channel's JSON input kind (`texture` → D2, `cubemap` → Cube,
/// `volume` → D3).
pub fn create_shadertoy_layout_entries(
    channel_dims: &[wgpu::TextureViewDimension; 10],
) -> Vec<wgpu::BindGroupLayoutEntry> {
    use crate::renderer::bindings::{
        BINDING_FEEDBACK, BINDING_SAMPLER, BINDING_STORAGE, BINDING_UNIFORM, ichannel_sampler,
        ichannel_texture,
    };

    let mut entries = vec![
        wgpu::BindGroupLayoutEntry {
            binding: BINDING_UNIFORM,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: BINDING_STORAGE,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: BINDING_FEEDBACK,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        },
        wgpu::BindGroupLayoutEntry {
            binding: BINDING_SAMPLER,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        },
    ];

    for (n, dim) in channel_dims.iter().enumerate() {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: ichannel_texture(n as u32),
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: *dim,
                multisampled: false,
            },
            count: None,
        });
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: ichannel_sampler(n as u32),
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
    }

    entries
}

/// Recreate bind groups for ShaderToy render graph nodes. Each node binds
/// against its own pass layout (pass WGSL may declare cube/3D dimensions for
/// a channel a sibling pass reads as plain 2D), and unbound slots get a
/// dimension-matched dummy view.
pub fn recreate_shadertoy_bind_groups(
    effect: &mut ShaderToyEffect,
    device: &wgpu::Device,
    audio_view: &wgpu::TextureView,
) {
    let dummy_d2 = effect
        .dummy_texture()
        .as_ref()
        .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
    let dummy_d2 = dummy_d2
        .as_ref()
        .expect("dummy texture view derived from init");
    let dummy_cube = effect
        .dummy_cube_texture()
        .as_ref()
        .map(|t| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::Cube),
                ..Default::default()
            })
        })
        .expect("dummy cubemap texture created in init()");
    let dummy_volume = effect
        .dummy_volume_texture()
        .as_ref()
        .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()))
        .expect("dummy volume texture created in init()");
    let sampler = effect.sampler().expect("sampler set in init()");
    let uniform_buffer = effect
        .uniform_buffer()
        .expect("uniform_buffer set in init()");
    let storage_buffer = effect
        .storage_buffer()
        .expect("storage_buffer set in init()");
    let pass_metadata = effect.shadertoy_metadata.passes.clone();

    // Create bind groups in an immutable-borrow scope
    let new_bgs: Vec<(usize, wgpu::BindGroup)> = {
        let rg = effect.render_graph();
        let swapped: std::collections::HashMap<String, bool> = rg.feedback_swapped.borrow().clone();
        let mut bgs = Vec::new();

        for (i, node) in rg.nodes.iter().enumerate() {
            if let Some(pass) = pass_metadata.iter().find(|p| p.name == node.name) {
                // This pass's own layout + channel classes decide which view
                // dimension each slot expects.
                let bgl = effect
                    .pass_bind_group_layout(&pass.name)
                    .unwrap_or_else(|| {
                        panic!("per-pass bind group layout missing for {}", pass.name)
                    });
                let classes = crate::vis::shadertoy_effect::classify_pass_channels(pass);
                let dummy_for = |n: usize| -> &wgpu::TextureView {
                    match classes[n] {
                        ChannelClass::Cubemap => &dummy_cube,
                        ChannelClass::Volume => &dummy_volume,
                        _ => dummy_d2,
                    }
                };
                let mut entries = vec![
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: storage_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(dummy_d2),
                    },
                    wgpu::BindGroupEntry {
                        binding: 24,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ];

                let mut channel_views: std::collections::HashMap<u32, &wgpu::TextureView> =
                    std::collections::HashMap::new();
                for input in &pass.inputs {
                    let view: &wgpu::TextureView = if input.type_ == "music"
                        || input.type_ == "musicstream"
                        || input.type_ == "mic"
                    {
                        audio_view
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
                            let is_feedback = dest_idx >= src_idx;
                            if let Some((v0, v1)) = rg.feedback_texture_views.get(dest_name) {
                                let sw = *swapped.get(dest_name).unwrap_or(&false);
                                if is_feedback {
                                    if sw { v0 } else { v1 }
                                } else {
                                    if sw { v1 } else { v0 }
                                }
                            } else if let Some(v) = rg.texture_views.get(dest_name) {
                                v
                            } else {
                                dummy_for(input.channel)
                            }
                        } else {
                            dummy_for(input.channel)
                        }
                    } else if matches!(input.type_.as_str(), "texture" | "cubemap" | "volume") {
                        // Built-in Shadertoy media: bind the embedded pack
                        // texture allocated in init() (dummy until uploaded).
                        // If the asset is missing, fall back to a
                        // dimension-matched dummy for this channel slot.
                        input
                            .filepath
                            .as_deref()
                            .and_then(crate::vis::shadertoy_textures::resolve_asset)
                            .and_then(|asset| effect.pack_view(&asset.hash))
                            .unwrap_or_else(|| dummy_for(input.channel))
                    } else {
                        dummy_for(input.channel)
                    };
                    channel_views.insert(input.channel as u32, view);
                }

                for n in 0..10 {
                    let view = channel_views
                        .get(&n)
                        .copied()
                        .unwrap_or_else(|| dummy_for(n as usize));
                    entries.push(wgpu::BindGroupEntry {
                        binding: (4 + n * 2),
                        resource: wgpu::BindingResource::TextureView(view),
                    });
                    entries.push(wgpu::BindGroupEntry {
                        binding: (4 + n * 2 + 1),
                        resource: wgpu::BindingResource::Sampler(sampler),
                    });
                }

                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("{} Graph Bind Group", pass.name)),
                    layout: bgl,
                    entries: &entries,
                });
                bgs.push((i, bg));
            }
        }
        bgs
    };

    // Apply bind groups in a mutable-borrow scope
    let rg = effect.render_graph_mut();
    for (i, bg) in new_bgs {
        rg.nodes[i].bind_group = Some(bg);
    }
}

/// Recreate bind groups for ISF render graph nodes.
pub fn recreate_isf_bind_groups(
    effect: &mut IsfEffect,
    device: &wgpu::Device,
    audio_view: &wgpu::TextureView,
    audio_view_isf_fft: &wgpu::TextureView,
    audio_view_isf_wave: &wgpu::TextureView,
    feedback_view: Option<&wgpu::TextureView>,
) {
    let wants_image = effect
        .isf_metadata
        .inputs
        .iter()
        .any(|p| matches!(p.type_.as_str(), "image" | "texture"));
    let pviz_view: Option<wgpu::TextureView> = if wants_image {
        effect.isf_image_view().cloned()
    } else {
        None
    };

    if effect.isf_metadata.passes.is_empty() {
        let dummy_view = effect
            .dummy_texture()
            .as_ref()
            .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
        let dummy_ref = dummy_view
            .as_ref()
            .expect("dummy texture view derived from init");
        let feed_view = feedback_view.unwrap_or(dummy_ref);
        let channel0_view: &wgpu::TextureView = pviz_view.as_ref().unwrap_or(audio_view);

        let bg = crate::vis::bind_group::recreate_bind_group(
            device,
            effect
                .bind_group_layout()
                .expect("bind_group_layout set in init()"),
            effect
                .uniform_buffer()
                .expect("uniform_buffer set in init()"),
            effect
                .storage_buffer()
                .expect("storage_buffer set in init()"),
            effect.isf_uniform_buffer(),
            None,
            effect.sampler().expect("sampler set in init()"),
            effect.dummy_texture(),
            channel0_view,
            feed_view,
            effect.name(),
        );

        let rg = effect.render_graph_mut();
        if !rg.nodes.is_empty() {
            rg.nodes[0].bind_group = Some(bg);
        }
        return;
    }

    let dummy_view = effect
        .dummy_texture()
        .as_ref()
        .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
    let dummy_ref = dummy_view
        .as_ref()
        .expect("dummy texture view derived from init");
    let sampler = effect.sampler().expect("sampler set in init()");
    let bgl = effect
        .bind_group_layout()
        .expect("bind_group_layout set in init()");
    let uniform_buffer = effect
        .uniform_buffer()
        .expect("uniform_buffer set in init()");
    let storage_buffer = effect
        .storage_buffer()
        .expect("storage_buffer set in init()");
    let isf_buf = effect.isf_uniform_buffer();
    let isf_inputs = effect.isf_metadata.inputs.clone();
    let isf_passes = effect.isf_metadata.passes.clone();

    // Create bind groups in an immutable-borrow scope
    let new_bgs: Vec<(usize, wgpu::BindGroup)> = {
        let rg = effect.render_graph();
        let swapped: std::collections::HashMap<String, bool> = rg.feedback_swapped.borrow().clone();
        let mut bgs = Vec::new();

        for (i, node) in rg.nodes.iter().enumerate() {
            if node.name == "__screen_blit" {
                let is_fb = matches!(&node.inputs[0], NodeInput::Feedback(_));
                let tex_name = match &node.inputs[0] {
                    NodeInput::Texture(name) | NodeInput::Feedback(name) => name.clone(),
                    _ => String::new(),
                };
                let view = if let Some((v0, v1)) = rg.feedback_texture_views.get(&tex_name) {
                    let sw = *swapped.get(&tex_name).unwrap_or(&false);
                    if is_fb {
                        if sw { v0 } else { v1 }
                    } else {
                        if sw { v1 } else { v0 }
                    }
                } else if !is_fb {
                    rg.texture_views.get(&tex_name).unwrap_or(dummy_ref)
                } else {
                    dummy_ref
                };

                let mut entries = vec![
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: storage_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(dummy_ref),
                    },
                    wgpu::BindGroupEntry {
                        binding: 24,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    },
                ];
                if let Some(buf) = isf_buf {
                    entries.push(wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buf.as_entire_binding(),
                    });
                }
                entries.push(wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(view),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(sampler),
                });
                for n in 1..10 {
                    entries.push(wgpu::BindGroupEntry {
                        binding: (4 + n * 2) as u32,
                        resource: wgpu::BindingResource::TextureView(dummy_ref),
                    });
                    entries.push(wgpu::BindGroupEntry {
                        binding: (4 + n * 2 + 1) as u32,
                        resource: wgpu::BindingResource::Sampler(sampler),
                    });
                }

                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("__screen_blit Bind Group"),
                    layout: bgl,
                    entries: &entries,
                });
                bgs.push((i, bg));
                continue;
            }

            if node.name.starts_with("Pass ") {
                let pass_idx: usize = node.name["Pass ".len()..].parse().unwrap_or(0);
                let pass_uniform_buf = effect
                    .pass_uniform_buffer(pass_idx)
                    .unwrap_or(uniform_buffer);
                let mut entries = vec![
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: pass_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: storage_buffer.as_entire_binding(),
                    },
                ];
                if let Some(buf) = isf_buf {
                    entries.push(wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buf.as_entire_binding(),
                    });
                }
                entries.push(wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(dummy_ref),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: 24,
                    resource: wgpu::BindingResource::Sampler(sampler),
                });

                let mut channel_views: Vec<(u32, &wgpu::TextureView)> = Vec::new();
                let has_audio_input = isf_inputs
                    .iter()
                    .any(|p| p.type_ == "audio" || p.type_ == "audioFFT");
                // Must match `l-viz/crates/isf-to-wgsl/src/codegen.rs`:
                // audio -> 0, audioFFT -> 1, then image/texture inputs and
                // PASSES targets sequentially starting at 2 (or 0 without audio).
                let mut next_channel = if has_audio_input { 2u32 } else { 0u32 };
                let image_fallback: &wgpu::TextureView = pviz_view.as_ref().unwrap_or(audio_view);

                for param in &isf_inputs {
                    match param.type_.as_str() {
                        "audio" => {
                            channel_views.push((0, audio_view_isf_wave));
                        }
                        "audioFFT" => {
                            channel_views.push((1, audio_view_isf_fft));
                        }
                        "image" | "texture" => {
                            let ch = next_channel.min(9);
                            next_channel += 1;
                            channel_views.push((ch, image_fallback));
                        }
                        _ => {}
                    }
                }

                for (other_pass_idx, other_pass) in isf_passes.iter().enumerate() {
                    if let Some(ref target) = other_pass.target {
                        let ch = next_channel.min(9);
                        next_channel += 1;
                        let is_fb = other_pass_idx >= pass_idx;
                        let view = if let Some((v0, v1)) = rg.feedback_texture_views.get(target) {
                            let sw = *swapped.get(target).unwrap_or(&false);
                            if is_fb {
                                if sw { v0 } else { v1 }
                            } else {
                                if sw { v1 } else { v0 }
                            }
                        } else if !is_fb {
                            rg.texture_views.get(target).unwrap_or(dummy_ref)
                        } else {
                            dummy_ref
                        };
                        channel_views.push((ch, view));
                    }
                }

                for n in 0..10 {
                    let view = channel_views
                        .iter()
                        .find(|(ch, _)| *ch == n)
                        .map(|(_, v)| *v)
                        .unwrap_or(dummy_ref);
                    entries.push(wgpu::BindGroupEntry {
                        binding: (4 + n * 2),
                        resource: wgpu::BindingResource::TextureView(view),
                    });
                    entries.push(wgpu::BindGroupEntry {
                        binding: (4 + n * 2 + 1),
                        resource: wgpu::BindingResource::Sampler(sampler),
                    });
                }

                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("{} Graph Bind Group", node.name)),
                    layout: bgl,
                    entries: &entries,
                });
                bgs.push((i, bg));
            }
        }
        bgs
    };

    let rg = effect.render_graph_mut();
    for (i, bg) in new_bgs {
        rg.nodes[i].bind_group = Some(bg);
    }
}

/// Recreate bind groups for MilkDrop render graph nodes. `feedback_view`
/// refreshes the geometry pipelines' texture group when provided.
/// Cached dual-phase bind group for one render-graph node. `variants[s]`
/// holds the bind group built while the graph's feedback phase equalled `s`
/// — i.e. exactly what a per-frame rebuild would have produced for that
/// phase — so a rebind only selects the matching variant (an Arc clone)
/// instead of rebuilding ~28 entries and reallocating descriptors.
pub struct NodeBgVariantCache {
    pub node_name: String,
    pub variants: [Option<wgpu::BindGroup>; 2],
}

/// True for graph nodes that receive a bind group from the rebind path
/// (Decay/Geometry drive their own bindings or none).
fn node_needs_bind_group(node: &RenderGraphNode) -> bool {
    node.name != "Decay Pass" && node.name != "Geometry Pass"
}

/// Phase (swap-state bit) a node's input view depends on.
fn node_input_phase(
    node: &RenderGraphNode,
    phases: &std::collections::HashMap<String, bool>,
) -> bool {
    match node.inputs.first() {
        Some(NodeInput::Texture(name)) | Some(NodeInput::Feedback(name)) => {
            *phases.get(name).unwrap_or(&false)
        }
        _ => false,
    }
}

pub fn recreate_milkdrop_bind_groups(
    effect: &mut MilkDropEffect,
    device: &wgpu::Device,
    audio_view: &wgpu::TextureView,
    _feedback_view: Option<&wgpu::TextureView>,
) {
    let dummy_view = effect
        .dummy_texture()
        .as_ref()
        .map(|t| t.create_view(&wgpu::TextureViewDescriptor::default()));
    let dummy_ref = dummy_view
        .as_ref()
        .expect("dummy texture view derived from init");
    let sampler = effect.sampler().expect("sampler set in init()");
    let repeat_sampler = effect.repeat_sampler().unwrap_or(sampler);
    let main_sampler = if effect.tex_wrap() {
        repeat_sampler
    } else {
        sampler
    };
    let bgl = effect
        .bind_group_layout()
        .expect("bind_group_layout set in init()");
    let uniform_buffer = effect
        .uniform_buffer()
        .expect("uniform_buffer set in init()");
    let storage_buffer = effect
        .storage_buffer()
        .expect("storage_buffer set in init()");
    let md_buf = effect.milkdrop_uniform_buffer();

    let noise_lq = effect.noise_textures().as_ref().map(|nt| &nt.lq.1);
    let noise_mq = effect.noise_textures().as_ref().map(|nt| &nt.mq.1);
    let noise_hq = effect.noise_textures().as_ref().map(|nt| &nt.hq.1);
    let noise_vol = effect.noise_textures().as_ref().map(|nt| &nt.vol_hq.1);
    let blur_views: Vec<_> = (0..3)
        .map(|i| {
            effect
                .blur_textures()
                .get(i)
                .and_then(|o| o.as_ref().map(|(_, v)| v))
        })
        .collect();
    let rand_view = effect
        .rand_textures()
        .first()
        .and_then(|o| o.as_ref().map(|(_, v)| v));

    // Dual-phase cache. `phases` is the current swap snapshot; `inverted`
    // flips every entry so the two builds cover both phase states.
    let rg = effect.render_graph();
    let needs_bg: Vec<usize> = rg
        .nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| node_needs_bind_group(n))
        .map(|(i, _)| i)
        .collect();
    let phases: std::collections::HashMap<String, bool> = rg.feedback_swapped.borrow().clone();
    let inverted: std::collections::HashMap<String, bool> =
        phases.iter().map(|(k, v)| (k.clone(), !v)).collect();
    let geom_tex_ready = effect.geom_tex_bgl().is_none()
        || effect.geom_tex_bg_variants().iter().all(|v| v.is_some());

    let cache_hit = !effect.bind_group_cache_dirty()
        && effect.node_bg_cache().len() == needs_bg.len()
        && needs_bg
            .iter()
            .zip(effect.node_bg_cache().iter())
            .all(|(i, c)| rg.nodes[*i].name == c.node_name)
        && effect
            .node_bg_cache()
            .iter()
            .all(|c| c.variants.iter().all(|v| v.is_some()))
        && effect.blur_bg_variants().iter().all(|v| v.is_some())
        && effect.blur_fixed_bgs().iter().all(|v| v.is_some())
        && geom_tex_ready;

    if !cache_hit {
        let build_node_bg = |node: &RenderGraphNode,
                             phase: &std::collections::HashMap<String, bool>|
         -> wgpu::BindGroup {
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: storage_buffer.as_entire_binding(),
                },
            ];

            let input_view: &wgpu::TextureView = if !node.inputs.is_empty() {
                let is_fb = matches!(&node.inputs[0], NodeInput::Feedback(_));
                let tex_name = match &node.inputs[0] {
                    NodeInput::Texture(name) | NodeInput::Feedback(name) => name.clone(),
                    _ => String::new(),
                };
                if let Some((v0, v1)) = rg.feedback_texture_views.get(&tex_name) {
                    let sw = *phase.get(&tex_name).unwrap_or(&false);
                    if is_fb {
                        if sw { v0 } else { v1 }
                    } else {
                        if sw { v1 } else { v0 }
                    }
                } else {
                    dummy_ref
                }
            } else {
                dummy_ref
            };

            entries.push(wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(input_view),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 24,
                resource: wgpu::BindingResource::Sampler(main_sampler),
            });

            if let Some(buf) = md_buf {
                entries.push(wgpu::BindGroupEntry {
                    binding: 25,
                    resource: buf.as_entire_binding(),
                });
            }

            if let Some(hue_buf) = effect.hue_buffer() {
                entries.push(wgpu::BindGroupEntry {
                    binding: 26,
                    resource: hue_buf.as_entire_binding(),
                });
            }

            if let Some(consts_buf) = effect.geom_consts_buffer() {
                entries.push(wgpu::BindGroupEntry {
                    binding: 31,
                    resource: consts_buf.as_entire_binding(),
                });
            }

            // Megabuf bindings (contract 27/28): the compute passes'
            // buffers, read-only in this stage. Required by the shared
            // layout — the per-pixel pass reads post-per-frame values
            // through them.
            if let Some((mb_buf, gm_buf)) = effect.megabuf_buffers() {
                entries.push(wgpu::BindGroupEntry {
                    binding: crate::renderer::bindings::BINDING_MEGABUF,
                    resource: mb_buf.as_entire_binding(),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: crate::renderer::bindings::BINDING_GMEGABUF,
                    resource: gm_buf.as_entire_binding(),
                });
            }

            entries.push(wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(audio_view),
            });
            entries.push(wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::Sampler(sampler),
            });

            for n in 1..10 {
                // Phase 5: iChannel9 (bindings 22-23) is the texpack slot.
                let view: &wgpu::TextureView = match n {
                    1 => noise_lq.unwrap_or(dummy_ref),
                    2 => noise_mq.unwrap_or(dummy_ref),
                    3 => noise_hq.unwrap_or(dummy_ref),
                    4 => noise_vol.unwrap_or(dummy_ref),
                    5..=7 => {
                        let bi = (n - 5) as usize;
                        blur_views[bi].unwrap_or(dummy_ref)
                    }
                    8 => rand_view.unwrap_or(dummy_ref),
                    9 => effect.texpack_texture_view().unwrap_or(dummy_ref),
                    _ => dummy_ref,
                };
                let chan_sampler = if (5..=7).contains(&n) {
                    sampler
                } else {
                    repeat_sampler
                };
                entries.push(wgpu::BindGroupEntry {
                    binding: (4 + n * 2) as u32,
                    resource: wgpu::BindingResource::TextureView(view),
                });
                entries.push(wgpu::BindGroupEntry {
                    binding: (4 + n * 2 + 1) as u32,
                    resource: wgpu::BindingResource::Sampler(chan_sampler),
                });
            }

            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("{} Bind Group", node.name)),
                layout: bgl,
                entries: &entries,
            })
        };

        let mut cache = Vec::with_capacity(needs_bg.len());
        for &i in &needs_bg {
            let node = &rg.nodes[i];
            let cur = node_input_phase(node, &phases);
            let mut variants: [Option<wgpu::BindGroup>; 2] = [None, None];
            variants[cur as usize] = Some(build_node_bg(node, &phases));
            variants[!cur as usize] = Some(build_node_bg(node, &inverted));
            cache.push(NodeBgVariantCache {
                node_name: node.name.clone(),
                variants,
            });
        }

        // Blur chain: blur1 runs right before Composite Pass and blurs the
        // CURRENT frame written by Warp + Geometry + Border (swapped → v1,
        // !swapped → v0); blur2/blur3 sample fixed blur-chain textures.
        let mut blur_variants: [Option<wgpu::BindGroup>; 2] = [None, None];
        if let Some((v0, v1)) = rg.feedback_texture_views.get("feedback") {
            blur_variants[true as usize] = Some(effect.build_blur_bind_group(device, v1));
            blur_variants[false as usize] = Some(effect.build_blur_bind_group(device, v0));
        }
        let blur_fixed: [Option<wgpu::BindGroup>; 2] = [
            blur_views[0].map(|v| effect.build_blur_bind_group(device, v)),
            blur_views[1].map(|v| effect.build_blur_bind_group(device, v)),
        ];

        // Textured custom shapes (Geometry Pass) sample MilkDrop's own
        // PREVIOUS-frame internal feedback texture (`swapped ? v0 : v1`),
        // matching MilkDrop2 and avoiding any read/write hazard with the
        // current write target (`swapped ? v1 : v0`) or bleed from the host
        // stage's stale single-pass feedback target (e.g. Equaliser Bars).
        let mut geom_tex_variants: [Option<wgpu::BindGroup>; 2] = [None, None];
        if let (Some(tex_bgl), Some((v0, v1))) = (
            effect.geom_tex_bgl(),
            rg.feedback_texture_views.get("feedback"),
        ) {
            let build_geom_tex = |view: &wgpu::TextureView| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Geom Tex BG (MilkDrop feedback)"),
                    layout: tex_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 24,
                            resource: wgpu::BindingResource::Sampler(main_sampler),
                        },
                    ],
                })
            };
            geom_tex_variants[true as usize] = Some(build_geom_tex(v0));
            geom_tex_variants[false as usize] = Some(build_geom_tex(v1));
        }

        effect.set_node_bg_cache(cache);
        effect.set_blur_bg_cache(blur_variants, blur_fixed);
        effect.set_geom_tex_bg_variants(geom_tex_variants);
        effect.record_bg_cache_rebuild();
        effect.set_bind_group_cache_dirty(false);
    }

    // Select the current-phase textured-shape bind group (Arc clone — zero GPU
    // allocation per frame).
    let fb_swapped = *phases.get("feedback").unwrap_or(&false) as usize;
    if let Some(geom_bg) = effect.geom_tex_bg_variants()[fb_swapped].clone() {
        *effect
            .geom_tex_bind_group_handle()
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(geom_bg);
    }

    // Assign the current-phase variant to each bind-group-needing node
    // (Arc clones — no GPU object creation on this path).
    let assignments: Vec<(usize, Option<wgpu::BindGroup>)> = {
        let rg = effect.render_graph();
        let mut out = Vec::with_capacity(effect.node_bg_cache().len());
        for c in effect.node_bg_cache() {
            let Some((idx, node)) = rg
                .nodes
                .iter()
                .enumerate()
                .find(|(_, n)| n.name == c.node_name)
            else {
                continue;
            };
            let sw = node_input_phase(node, &phases) as usize;
            out.push((idx, c.variants[sw].clone()));
        }
        out
    };
    let rg_mut = effect.render_graph_mut();
    for (i, bg) in assignments {
        rg_mut.nodes[i].bind_group = bg;
    }
}

/// DynamicEffect dispatches to format-specific implementations.
#[allow(clippy::large_enum_variant)]
pub enum DynamicEffect {
    Wgsl(WgslEffect),
    ShaderToy(ShaderToyEffect),
    Isf(IsfEffect),
    MilkDrop(MilkDropEffect),
}

impl DynamicEffect {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        _wgsl_source: String,
        isf_metadata: Option<IsfMetadata>,
        shadertoy_metadata: Option<ShaderToyMetadata>,
        math_engine: Option<MathEngine>,
        warp_wgsl_source: Option<String>,
        composite_wgsl_source: Option<String>,
        per_pixel_wgsl_source: Option<String>,
        has_custom_warp: bool,
    ) -> Self {
        let name = name.into();
        if let Some(engine) = math_engine {
            DynamicEffect::MilkDrop(MilkDropEffect::new(
                name,
                engine,
                warp_wgsl_source,
                composite_wgsl_source,
                per_pixel_wgsl_source,
                has_custom_warp,
            ))
        } else if let Some(metadata) = isf_metadata {
            DynamicEffect::Isf(IsfEffect::new(name, metadata, _wgsl_source))
        } else if let Some(metadata) = shadertoy_metadata {
            DynamicEffect::ShaderToy(ShaderToyEffect::new(name, metadata))
        } else {
            let source = if _wgsl_source.is_empty() {
                String::new()
            } else {
                _wgsl_source
            };
            DynamicEffect::Wgsl(WgslEffect::new(name, source))
        }
    }
}

macro_rules! delegate_visual_effect {
    ($self:ident, $method:ident $(, $arg:expr )*) => {
        match $self {
            DynamicEffect::Wgsl(e) => e.$method($($arg),*),
            DynamicEffect::ShaderToy(e) => e.$method($($arg),*),
            DynamicEffect::Isf(e) => e.$method($($arg),*),
            DynamicEffect::MilkDrop(e) => e.$method($($arg),*),
        }
    };
}

impl VisualEffect for DynamicEffect {
    fn name(&self) -> &str {
        delegate_visual_effect!(self, name)
    }

    fn shader_type(&self) -> &'static str {
        delegate_visual_effect!(self, shader_type)
    }

    fn init(&mut self, device: &wgpu::Device, config: &RenderConfig) {
        delegate_visual_effect!(self, init, device, config)
    }

    fn update(
        &mut self,
        queue: &wgpu::Queue,
        features: &AudioFeatures,
        time: f32,
        dt: f32,
        resolution: (u32, u32),
    ) {
        delegate_visual_effect!(self, update, queue, features, time, dt, resolution)
    }

    fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        intermediate_view: Option<&wgpu::TextureView>,
        feedback_view: Option<&wgpu::TextureView>,
    ) {
        delegate_visual_effect!(
            self,
            render,
            encoder,
            target_view,
            intermediate_view,
            feedback_view
        )
    }

    fn bind_audio_texture(
        &mut self,
        device: &wgpu::Device,
        audio_view: &wgpu::TextureView,
        audio_view_isf_fft: &wgpu::TextureView,
        audio_view_isf_wave: &wgpu::TextureView,
    ) {
        delegate_visual_effect!(
            self,
            bind_audio_texture,
            device,
            audio_view,
            audio_view_isf_fft,
            audio_view_isf_wave
        )
    }

    fn bind_feedback_texture(&mut self, _device: &wgpu::Device, _view: &wgpu::TextureView) {}

    fn bind_textures(
        &mut self,
        device: &wgpu::Device,
        audio_view: &wgpu::TextureView,
        audio_view_isf_fft: &wgpu::TextureView,
        audio_view_isf_wave: &wgpu::TextureView,
        feedback_view: &wgpu::TextureView,
        intermediate_view: &wgpu::TextureView,
    ) {
        delegate_visual_effect!(
            self,
            bind_textures,
            device,
            audio_view,
            audio_view_isf_fft,
            audio_view_isf_wave,
            feedback_view,
            intermediate_view
        )
    }

    fn is_multi_pass(&self) -> bool {
        delegate_visual_effect!(self, is_multi_pass)
    }

    fn is_milkdrop(&self) -> bool {
        matches!(self, DynamicEffect::MilkDrop(_))
    }

    fn get_fft_attack_decay(&self) -> (f32, f32) {
        delegate_visual_effect!(self, get_fft_attack_decay)
    }

    fn render_graph(&self) -> Option<&RenderGraph> {
        match self {
            DynamicEffect::Wgsl(e) => Some(e.render_graph()),
            DynamicEffect::ShaderToy(e) => Some(e.render_graph()),
            DynamicEffect::Isf(e) => Some(e.render_graph()),
            DynamicEffect::MilkDrop(e) => Some(e.render_graph()),
        }
    }

    fn render_blurs(&self, encoder: &mut wgpu::CommandEncoder, device: &wgpu::Device) {
        if let DynamicEffect::MilkDrop(e) = self {
            e.render_blurs(encoder, device);
        }
    }

    fn seed_feedback_from(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        device: &wgpu::Device,
        source: &wgpu::Texture,
    ) {
        if let DynamicEffect::MilkDrop(e) = self {
            e.seed_feedback_from(encoder, device, source);
        }
    }
}

impl From<WgslEffect> for DynamicEffect {
    fn from(e: WgslEffect) -> Self {
        DynamicEffect::Wgsl(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dynamic_effect_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<DynamicEffect>();
    }

    #[test]
    fn test_base_layout_entries_binding_0_is_uniform() {
        let entries = create_base_layout_entries(false, false, false);
        let entry = &entries[0];
        assert_eq!(entry.binding, 0);
        assert_eq!(entry.visibility, wgpu::ShaderStages::FRAGMENT);
        assert!(matches!(
            entry.ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                ..
            }
        ));
    }

    #[test]
    fn test_base_layout_entries_binding_3_is_texture() {
        let entries = create_base_layout_entries(false, false, false);
        let entry = &entries[2];
        assert_eq!(entry.binding, 3);
        assert!(matches!(
            entry.ty,
            wgpu::BindingType::Texture {
                multisampled: false,
                ..
            }
        ));
    }

    #[test]
    fn test_base_layout_entries_binding_24_is_sampler() {
        let entries = create_base_layout_entries(false, false, false);
        let entry = &entries[3];
        assert_eq!(entry.binding, 24);
        assert!(matches!(
            entry.ty,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
        ));
    }

    #[test]
    fn test_base_layout_entries_includes_isf_binding_2() {
        let entries = create_base_layout_entries(false, true, false);
        let entry = entries.iter().find(|e| e.binding == 2);
        assert!(entry.is_some());
        assert!(matches!(
            entry.expect("entry verified present by assert").ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                ..
            }
        ));
    }

    #[test]
    fn test_base_layout_entries_includes_milkdrop_binding_25() {
        let entries = create_base_layout_entries(false, false, true);
        let entry = entries.iter().find(|e| e.binding == 25);
        assert!(entry.is_some());
        assert!(matches!(
            entry.expect("entry verified present by assert").ty,
            wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                ..
            }
        ));
    }

    #[test]
    fn test_base_layout_entries_no_isf_binding_when_false() {
        let entries = create_base_layout_entries(false, false, false);
        let entry = entries.iter().find(|e| e.binding == 2);
        assert!(entry.is_none());
    }

    #[test]
    fn test_base_layout_entries_includes_milkdrop_ichannels() {
        let entries = create_base_layout_entries(true, false, false);
        let tex_entry = entries.iter().find(|e| e.binding == 4);
        let samp_entry = entries.iter().find(|e| e.binding == 5);
        assert!(tex_entry.is_some());
        assert!(samp_entry.is_some());
        assert!(matches!(
            tex_entry.expect("entry verified present by assert").ty,
            wgpu::BindingType::Texture { .. }
        ));
        assert!(matches!(
            samp_entry.expect("entry verified present by assert").ty,
            wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
        ));
    }

    #[test]
    fn test_base_layout_entries_ichannels_binding_spacing() {
        let entries = create_base_layout_entries(true, false, false);
        for n in 0..10 {
            let tex_binding = 4 + n * 2;
            let samp_binding = 4 + n * 2 + 1;
            assert!(
                entries.iter().any(|e| e.binding == tex_binding),
                "missing tex binding {tex_binding}"
            );
            assert!(
                entries.iter().any(|e| e.binding == samp_binding),
                "missing samp binding {samp_binding}"
            );
        }
    }
}
