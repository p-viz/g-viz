use super::VisualEffect;
use crate::fft::features::AudioFeatures;
use crate::renderer::pipeline::create_fullscreen_pipeline;
use crate::renderer::{
    FullscreenQuadDraw, PassLoadOp, RenderConfig, RenderGraph, RenderGraphNode, ShaderUniforms,
};
use bytemuck::Zeroable;
use bytemuck::cast_slice;
use wgpu::util::DeviceExt;

pub struct SpectrogramEffect {
    name: String,
    render_graph: RenderGraph,
    uniform_buffer: Option<wgpu::Buffer>,
    uniforms: ShaderUniforms,
    // Ring buffer state
    texture: Option<wgpu::Texture>,
    texture_view: Option<wgpu::TextureView>,
    sampler: Option<wgpu::Sampler>,
    write_offset: u32,
    dummy_texture: Option<wgpu::Texture>,
}

impl Default for SpectrogramEffect {
    fn default() -> Self {
        Self::new()
    }
}

impl SpectrogramEffect {
    pub fn new() -> Self {
        Self {
            name: "Spectrogram".to_string(),
            render_graph: RenderGraph::new(),
            uniform_buffer: None,
            uniforms: ShaderUniforms::zeroed(),
            texture: None,
            texture_view: None,
            sampler: None,
            write_offset: 0,
            dummy_texture: None,
        }
    }
}

impl VisualEffect for SpectrogramEffect {
    fn name(&self) -> &str {
        &self.name
    }

    fn init(&mut self, device: &wgpu::Device, config: &RenderConfig) {
        let shader = device.create_shader_module(wgpu::include_wgsl!("shaders/spectrogram.wgsl"));

        // Create 16x256 texture for spectrogram ring buffer (16 RGBA16Float pixels = 64 f16 slots)
        let tex_size = wgpu::Extent3d {
            width: 16,
            height: 256,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Spectrogram Texture"),
            size: tex_size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        self.texture = Some(texture);

        let view = self
            .texture
            .as_ref()
            .expect("texture: set in init()")
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.texture_view = Some(view);

        // Create sampler: clamp X (frequency bands), repeat Y (ring-buffer wrap seam)
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Spectrogram Ring Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        self.sampler = Some(sampler);

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Spectrogram Bind Group Layout"),
            entries: &crate::vis::dynamic_effect::create_base_layout_entries(
                /* include_milkdrop_ichannels= */ true, /* has_isf= */ false,
                /* has_milkdrop= */ false,
            ),
        });

        self.uniform_buffer = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Spectrogram Uniforms"),
                contents: cast_slice(&[self.uniforms]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }),
        );

        // Create a dummy storage buffer since the base layout expects one at binding 1
        let dummy_storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Spectrogram Dummy Storage"),
            contents: bytemuck::cast_slice(&[0.0f32; 1]),
            usage: wgpu::BufferUsages::STORAGE,
        });

        self.dummy_texture = Some(crate::vis::bind_group::create_dummy_ichannel_texture(
            device,
        ));
        let dummy_view = crate::vis::bind_group::dummy_view_helper(&self.dummy_texture);

        let bind_group = crate::vis::bind_group::recreate_bind_group(
            device,
            &bind_group_layout,
            self.uniform_buffer
                .as_ref()
                .expect("uniform_buffer: set in init()"),
            &dummy_storage,
            None,
            None,
            self.sampler.as_ref().expect("sampler: set in init()"),
            &self.dummy_texture,
            &dummy_view,
            self.texture_view
                .as_ref()
                .expect("texture_view: set in init()"),
            &self.name,
        );

        let pipeline =
            create_fullscreen_pipeline(device, &shader, config.texture_format, &bind_group_layout);

        let mut graph = RenderGraph::new();
        graph.add_node(RenderGraphNode {
            name: "Spectrogram Pass".to_string(),
            pipeline: Some(pipeline),
            bind_group: Some(bind_group),
            output: None,
            inputs: vec![],
            load_op: PassLoadOp::Clear(wgpu::Color::BLACK),
            draw_call: Box::new(FullscreenQuadDraw),
        });

        let _ = graph.compile(device, config);
        self.render_graph = graph;
    }

    fn update(
        &mut self,
        queue: &wgpu::Queue,
        features: &AudioFeatures,
        time: f32,
        dt: f32,
        resolution: (u32, u32),
    ) {
        self.uniforms.update(features, time, dt, resolution);
        // Set write_offset in uniform padding slot before writing uniform buffer
        self.uniforms._pad[0] = self.write_offset as f32;
        queue.write_buffer(
            self.uniform_buffer
                .as_ref()
                .expect("uniform_buffer: set in init()"),
            0,
            cast_slice(&[self.uniforms]),
        );

        // Write one column to texture ring buffer at current write_offset
        // Pack all 512 bins into 16 RGBA16Float pixels (64 f16 slots).
        // Each slot represents 8 adjacent log-spaced bins, covering 20Hz-16kHz.
        // Pixel layout: R=slot 0, G=slot 1, B=slot 2, A=slot 3 (per pixel).
        // D3D12 requires bytes_per_row to be a multiple of 256 (COPY_BYTES_PER_ROW_ALIGNMENT)
        // 16 pixels * 4 channels * 2 bytes (f16) = 128 bytes data, padded to 256
        let mut packed = [0u8; 256];
        for slot in 0..64u32 {
            let bin_start = (slot * 8) as usize;
            let bin_end = bin_start + 8;
            let sum: f32 = features.bins[bin_start..bin_end].iter().sum();
            let avg = (sum / 8.0).clamp(0.0, 1.0);
            let f16_val = crate::renderer::texture::f32_to_f16_bits(avg);
            let pixel = (slot / 4) as usize;
            let ch = (slot % 4) as usize;
            let offset = pixel * 8 + ch * 2;
            packed[offset] = f16_val as u8;
            packed[offset + 1] = (f16_val >> 8) as u8;
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: self.texture.as_ref().expect("texture: set in init()"),
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: self.write_offset,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            &packed,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 16,
                height: 1,
                depth_or_array_layers: 1,
            },
        );

        self.write_offset = (self.write_offset + 1) % 256;
    }

    fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        _intermediate_view: Option<&wgpu::TextureView>,
        _feedback_view: Option<&wgpu::TextureView>,
    ) {
        let external_textures: [(String, &wgpu::TextureView); 0] = [];
        self.render_graph.execute(
            encoder,
            target_view,
            &external_textures,
            &AudioFeatures::default(),
        );
    }

    fn render_graph(&self) -> Option<&RenderGraph> {
        Some(&self.render_graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::RenderConfig;

    #[test]
    fn test_spectrogram_name() {
        let effect = SpectrogramEffect::new();
        assert_eq!(effect.name(), "Spectrogram");
    }

    #[test]
    fn test_spectrogram_gpu_init() {
        let has_gpu = pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                backend_options: wgpu::BackendOptions::default(),
                display: None,
            });
            instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .is_ok()
        });

        if !has_gpu {
            return;
        }

        let (device, _queue) = pollster::block_on(async {
            let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::all(),
                flags: wgpu::InstanceFlags::default(),
                memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
                backend_options: wgpu::BackendOptions::default(),
                display: None,
            });
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions::default())
                .await
                .unwrap();
            adapter
                .request_device(&wgpu::DeviceDescriptor::default())
                .await
                .unwrap()
        });

        let config = RenderConfig {
            width: 80,
            height: 80,
            grid_width: 10,
            grid_height: 10,
            texture_format: wgpu::TextureFormat::Rgba8UnormSrgb,
            transition_speed: crate::renderer::TransitionSpeed::Standard,
            grid_refresh_rate: 60,
            enable_profiling: false,
        };

        let mut effect = SpectrogramEffect::new();
        effect.init(&device, &config);
        assert!(effect.uniform_buffer.is_some());
        assert!(effect.texture.is_some());
        assert!(effect.texture_view.is_some());
    }
}
