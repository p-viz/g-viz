use crate::renderer::bindings::{
    BINDING_FEEDBACK, BINDING_HUE, BINDING_ISF_UNIFORM, BINDING_MILKDROP_Q, BINDING_SAMPLER,
    BINDING_STORAGE, BINDING_UNIFORM, ichannel_sampler, ichannel_texture,
};
use wgpu;

/// Create a texture view from a dummy texture.
pub fn dummy_view_helper(tex: &Option<wgpu::Texture>) -> wgpu::TextureView {
    tex.as_ref()
        .expect("dummy_texture: created in DynamicEffect::init() or equivalent")
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// 1×1 Rgba16Float texture used to fill any unused iChannel slots
/// in bind groups. Labeled "Dummy iChannel Texture" for debugging.
pub fn create_dummy_ichannel_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Dummy iChannel Texture"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

/// Create the standard bind group for a DynamicEffect.
#[allow(clippy::too_many_arguments)]
pub fn recreate_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    storage_buffer: &wgpu::Buffer,
    isf_uniform_buffer: Option<&wgpu::Buffer>,
    milkdrop_uniform_buffer: Option<&wgpu::Buffer>,
    sampler: &wgpu::Sampler,
    dummy_texture: &Option<wgpu::Texture>,
    audio_view: &wgpu::TextureView,
    feedback_view: &wgpu::TextureView,
    name: &str,
) -> wgpu::BindGroup {
    let dummy_view = dummy_view_helper(dummy_texture);

    let mut entries = vec![
        wgpu::BindGroupEntry {
            binding: BINDING_UNIFORM,
            resource: uniform_buffer.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: BINDING_STORAGE,
            resource: storage_buffer.as_entire_binding(),
        },
    ];

    if let Some(isf_buf) = isf_uniform_buffer {
        entries.push(wgpu::BindGroupEntry {
            binding: BINDING_ISF_UNIFORM,
            resource: isf_buf.as_entire_binding(),
        });
    }

    entries.push(wgpu::BindGroupEntry {
        binding: BINDING_FEEDBACK,
        resource: wgpu::BindingResource::TextureView(feedback_view),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: BINDING_SAMPLER,
        resource: wgpu::BindingResource::Sampler(sampler),
    });

    if let Some(milkdrop_buf) = milkdrop_uniform_buffer {
        entries.push(wgpu::BindGroupEntry {
            binding: BINDING_MILKDROP_Q,
            resource: milkdrop_buf.as_entire_binding(),
        });
    }

    // iChannel0 binds the audio texture
    entries.push(wgpu::BindGroupEntry {
        binding: ichannel_texture(0),
        resource: wgpu::BindingResource::TextureView(audio_view),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: ichannel_sampler(0),
        resource: wgpu::BindingResource::Sampler(sampler),
    });

    for n in 1..10 {
        entries.push(wgpu::BindGroupEntry {
            binding: ichannel_texture(n),
            resource: wgpu::BindingResource::TextureView(&dummy_view),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: ichannel_sampler(n),
            resource: wgpu::BindingResource::Sampler(sampler),
        });
    }

    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{} Bind Group", name)),
        layout,
        entries: &entries,
    })
}

/// Create warp and composite bind groups for MilkDrop multi-pass effects.
///
/// `texpack_view`: Phase 5 — the loaded texpack texture view (from
/// `MilkDropEffect::texpack_texture_view`), or `None` if the preset
/// doesn't reference any texpack texture. When `None`, the dummy view
/// is bound at BINDING_TEXPACK_TEXTURE so the layout still validates.
#[allow(clippy::too_many_arguments)]
pub fn recreate_bind_groups_milkdrop(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buffer: &wgpu::Buffer,
    storage_buffer: &wgpu::Buffer,
    isf_uniform_buffer: Option<&wgpu::Buffer>,
    milkdrop_uniform_buffer: Option<&wgpu::Buffer>,
    hue_buffer: Option<&wgpu::Buffer>,
    geom_consts_buffer: Option<&wgpu::Buffer>,
    megabuf_buffers: Option<(&wgpu::Buffer, &wgpu::Buffer)>,
    sampler: &wgpu::Sampler,
    dummy_texture: &Option<wgpu::Texture>,
    blur_textures: &[Option<(wgpu::Texture, wgpu::TextureView)>],
    rand_textures: &[Option<(wgpu::Texture, wgpu::TextureView)>],
    audio_view: &wgpu::TextureView,
    feedback_view: &wgpu::TextureView,
    intermediate_view: &wgpu::TextureView,
    texpack_view: Option<&wgpu::TextureView>,
    name: &str,
) -> (wgpu::BindGroup, wgpu::BindGroup) {
    let dummy_view = dummy_view_helper(dummy_texture);
    let texpack_view = texpack_view.unwrap_or(&dummy_view);

    // 1. Warp bind group entries (reads from feedback_view)
    let mut warp_entries = vec![
        wgpu::BindGroupEntry {
            binding: BINDING_UNIFORM,
            resource: uniform_buffer.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: BINDING_STORAGE,
            resource: storage_buffer.as_entire_binding(),
        },
    ];
    if let Some(isf_buf) = isf_uniform_buffer {
        warp_entries.push(wgpu::BindGroupEntry {
            binding: BINDING_ISF_UNIFORM,
            resource: isf_buf.as_entire_binding(),
        });
    }
    warp_entries.push(wgpu::BindGroupEntry {
        binding: BINDING_FEEDBACK,
        resource: wgpu::BindingResource::TextureView(feedback_view),
    });
    warp_entries.push(wgpu::BindGroupEntry {
        binding: BINDING_SAMPLER,
        resource: wgpu::BindingResource::Sampler(sampler),
    });
    if let Some(milkdrop_buf) = milkdrop_uniform_buffer {
        warp_entries.push(wgpu::BindGroupEntry {
            binding: BINDING_MILKDROP_Q,
            resource: milkdrop_buf.as_entire_binding(),
        });
    }
    if let Some(hue_buf) = hue_buffer {
        warp_entries.push(wgpu::BindGroupEntry {
            binding: BINDING_HUE,
            resource: hue_buf.as_entire_binding(),
        });
    }
    if let Some(consts_buf) = geom_consts_buffer {
        warp_entries.push(wgpu::BindGroupEntry {
            binding: crate::renderer::bindings::BINDING_GEOM_CONSTS,
            resource: consts_buf.as_entire_binding(),
        });
    }
    // Megabuf bindings (contract 27/28, fragment read-only). Required by
    // the shared MilkDrop layout; the per-pixel pass reads through them.
    if let Some((mb_buf, gm_buf)) = megabuf_buffers {
        warp_entries.push(wgpu::BindGroupEntry {
            binding: crate::renderer::bindings::BINDING_MEGABUF,
            resource: mb_buf.as_entire_binding(),
        });
        warp_entries.push(wgpu::BindGroupEntry {
            binding: crate::renderer::bindings::BINDING_GMEGABUF,
            resource: gm_buf.as_entire_binding(),
        });
    }

    warp_entries.push(wgpu::BindGroupEntry {
        binding: ichannel_texture(0),
        resource: wgpu::BindingResource::TextureView(audio_view),
    });
    warp_entries.push(wgpu::BindGroupEntry {
        binding: ichannel_sampler(0),
        resource: wgpu::BindingResource::Sampler(sampler),
    });
    for n in 1..10 {
        // Phase 5: iChannel9 (bindings 22-23) is the texpack slot in
        // original MilkDrop. The shader preamble's `sampler_<texpack_name>`
        // macros all expand to `sampler2D(texpack_texture, texpack_sampler)`
        // which is bound at this slot. We bind the loaded texpack view
        // here if available; otherwise we fall back to the dummy view.
        let tex_view = if n == 9 {
            texpack_view
        } else if (5..=7).contains(&n) {
            let blur_idx = (n - 5) as usize;
            if let Some((_, ref view)) = blur_textures[blur_idx] {
                view
            } else {
                &dummy_view
            }
        } else if n == 8 {
            if let Some((_, ref view)) = rand_textures[0] {
                view
            } else {
                &dummy_view
            }
        } else {
            &dummy_view
        };
        warp_entries.push(wgpu::BindGroupEntry {
            binding: ichannel_texture(n),
            resource: wgpu::BindingResource::TextureView(tex_view),
        });
        warp_entries.push(wgpu::BindGroupEntry {
            binding: ichannel_sampler(n),
            resource: wgpu::BindingResource::Sampler(sampler),
        });
    }
    let warp_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{} Warp Bind Group", name)),
        layout,
        entries: &warp_entries,
    });

    // 2. Composite bind group entries (reads from intermediate_view)
    let mut comp_entries = vec![
        wgpu::BindGroupEntry {
            binding: BINDING_UNIFORM,
            resource: uniform_buffer.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: BINDING_STORAGE,
            resource: storage_buffer.as_entire_binding(),
        },
    ];
    if let Some(isf_buf) = isf_uniform_buffer {
        comp_entries.push(wgpu::BindGroupEntry {
            binding: BINDING_ISF_UNIFORM,
            resource: isf_buf.as_entire_binding(),
        });
    }
    comp_entries.push(wgpu::BindGroupEntry {
        binding: BINDING_FEEDBACK,
        resource: wgpu::BindingResource::TextureView(intermediate_view),
    });
    comp_entries.push(wgpu::BindGroupEntry {
        binding: BINDING_SAMPLER,
        resource: wgpu::BindingResource::Sampler(sampler),
    });
    if let Some(milkdrop_buf) = milkdrop_uniform_buffer {
        comp_entries.push(wgpu::BindGroupEntry {
            binding: BINDING_MILKDROP_Q,
            resource: milkdrop_buf.as_entire_binding(),
        });
    }
    if let Some(hue_buf) = hue_buffer {
        comp_entries.push(wgpu::BindGroupEntry {
            binding: BINDING_HUE,
            resource: hue_buf.as_entire_binding(),
        });
    }
    if let Some(consts_buf) = geom_consts_buffer {
        comp_entries.push(wgpu::BindGroupEntry {
            binding: crate::renderer::bindings::BINDING_GEOM_CONSTS,
            resource: consts_buf.as_entire_binding(),
        });
    }
    // Megabuf bindings (contract 27/28, fragment read-only) — same as warp.
    if let Some((mb_buf, gm_buf)) = megabuf_buffers {
        comp_entries.push(wgpu::BindGroupEntry {
            binding: crate::renderer::bindings::BINDING_MEGABUF,
            resource: mb_buf.as_entire_binding(),
        });
        comp_entries.push(wgpu::BindGroupEntry {
            binding: crate::renderer::bindings::BINDING_GMEGABUF,
            resource: gm_buf.as_entire_binding(),
        });
    }

    comp_entries.push(wgpu::BindGroupEntry {
        binding: ichannel_texture(0),
        resource: wgpu::BindingResource::TextureView(audio_view),
    });
    comp_entries.push(wgpu::BindGroupEntry {
        binding: ichannel_sampler(0),
        resource: wgpu::BindingResource::Sampler(sampler),
    });
    for n in 1..10 {
        // Phase 5: iChannel9 (bindings 22-23) is the texpack slot. See
        // the warp-side comment above for details.
        let tex_view = if n == 9 {
            texpack_view
        } else if (5..=7).contains(&n) {
            let blur_idx = (n - 5) as usize;
            if let Some((_, ref view)) = blur_textures[blur_idx] {
                view
            } else {
                &dummy_view
            }
        } else if n == 8 {
            if let Some((_, ref view)) = rand_textures[0] {
                view
            } else {
                &dummy_view
            }
        } else {
            &dummy_view
        };
        comp_entries.push(wgpu::BindGroupEntry {
            binding: ichannel_texture(n),
            resource: wgpu::BindingResource::TextureView(tex_view),
        });
        comp_entries.push(wgpu::BindGroupEntry {
            binding: ichannel_sampler(n),
            resource: wgpu::BindingResource::Sampler(sampler),
        });
    }
    let composite_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{} Composite Bind Group", name)),
        layout,
        entries: &comp_entries,
    });

    (warp_bind_group, composite_bind_group)
}
