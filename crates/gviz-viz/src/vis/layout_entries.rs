//! Shared bind group layout entries for contract-bound effects.
//!
//! Extracted verbatim from t-viz `vis/dynamic_effect.rs` so built-in
//! effects can share the exact layout the dynamic effects use.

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
        // Texture pack bindings 22-23 are handled by the iChannel9 slot when
        // `include_milkdrop_ichannels` is true (which it is for milkdrop
        // effects). The shader preamble's `sampler_<texpack_name>` macros all
        // expand to `sampler2D(texpack_texture, texpack_sampler)` which is
        // bound at iChannel9 (binding 22).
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
