use crate::renderer::RenderConfig;

pub struct RenderTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub format: wgpu::TextureFormat,
    pub width: u32,
    pub height: u32,
}

pub fn create_render_texture(device: &wgpu::Device, config: &RenderConfig) -> RenderTexture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Render Texture"),
        size: wgpu::Extent3d {
            width: config.width,
            height: config.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: config.texture_format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

    RenderTexture {
        view,
        texture,
        format: config.texture_format,
        width: config.width,
        height: config.height,
    }
}

pub fn padded_bytes_per_row(width: u32, bytes_per_pixel: u32) -> (u32, u32) {
    let unpadded = width * bytes_per_pixel;
    let padding = (wgpu::COPY_BYTES_PER_ROW_ALIGNMENT
        - unpadded % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded = unpadded + padding;
    (unpadded, padded)
}

/// MilkDrop/projectM blur-chain texture sizes for a main render target of
/// `(width, height)`: the user-visible levels blur1/2/3.
///
/// Faithful port of projectM `BlurTexture::AllocateTextures` (lifted from
/// t-viz; keep the two in sync): a 6-pass ladder where each pass halves
/// (min 16) on even passes and passes < 2, then rounds up to 16×4 texel
/// blocks; user levels are the odd passes (1, 3, 5).
pub fn projectm_blur_sizes(width: u32, height: u32) -> [(u32, u32); 3] {
    let mut sizes = [(1, 1); 3];
    let (mut cw, mut ch) = (width, height);
    for i in 0..6u32 {
        if i % 2 == 0 || i < 2 {
            cw = (cw / 2).max(16);
            ch = (ch / 2).max(16);
        }
        // Integer block rounding, kept byte-for-byte identical to projectM's
        // `((width + 3) / 16) * 16` form (this is NOT div_ceil semantics).
        #[allow(clippy::manual_div_ceil)]
        let (w2, h2) = {
            let w2 = ((cw + 3) / 16) * 16;
            let h2 = ((ch + 3) / 4) * 4;
            (w2, h2)
        };
        if i % 2 == 1 {
            sizes[(i / 2) as usize] = (w2.max(1), h2.max(1));
        }
    }
    sizes
}

pub fn create_readback_buffer(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Buffer, u32) {
    let bytes_per_pixel = 4;
    let (_, padded_bytes_per_row) = padded_bytes_per_row(width, bytes_per_pixel);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Readback Buffer"),
        size: padded_bytes_per_row as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    (buffer, padded_bytes_per_row)
}

pub struct AudioTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
}

pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = (((bits >> 23) & 0xFF) as i32) - 127 + 15;
    let mantissa = (bits >> 13) & 0x3FF;
    if exp <= 0 {
        sign as u16
    } else if exp >= 31 {
        // Inf or NaN
        0x7C00 | sign as u16 | if mantissa != 0 { 0x200 } else { 0 }
    } else if exp >= 128 {
        // Overflow -> inf
        0x7C00 | sign as u16
    } else {
        (sign as u16) | ((exp as u16) << 10) | (mantissa as u16)
    }
}

pub fn create_audio_texture(device: &wgpu::Device) -> AudioTexture {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Audio Texture"),
        size: wgpu::Extent3d {
            width: 512,
            height: 2,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    AudioTexture {
        texture,
        view,
        width: 512,
        height: 2,
    }
}

impl AudioTexture {
    pub fn write_combined_data(
        &self,
        queue: &wgpu::Queue,
        linear_bins_l: &[f32; 512],
        linear_bins_r: &[f32; 512],
        waveform: &[f32; 512],
    ) {
        let mut data = [0u8; 8192];
        for i in 0..512 {
            let avg_bin = (linear_bins_l[i] + linear_bins_r[i]) * 0.5;
            let fft_f16 = f32_to_f16_bits(avg_bin);
            for ch in 0..4 {
                let base = (i * 4 + ch) * 2;
                data[base] = fft_f16 as u8;
                data[base + 1] = (fft_f16 >> 8) as u8;
            }
            let wave_val = waveform[i] * 0.5 + 0.5;
            let wave_f16 = f32_to_f16_bits(wave_val);
            for ch in 0..4 {
                let base = ((512 + i) * 4 + ch) * 2;
                data[base] = wave_f16 as u8;
                data[base + 1] = (wave_f16 >> 8) as u8;
            }
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(512 * 8),
                rows_per_image: Some(2),
            },
            wgpu::Extent3d {
                width: 512,
                height: 2,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn write_isf_fft_data(
        &self,
        queue: &wgpu::Queue,
        linear_bins_l: &[f32; 512],
        linear_bins_r: &[f32; 512],
    ) {
        let mut data = [0u8; 8192];
        for i in 0..512 {
            let fft_l_f16 = f32_to_f16_bits(linear_bins_l[i]);
            for ch in 0..4 {
                let base = (i * 4 + ch) * 2;
                data[base] = fft_l_f16 as u8;
                data[base + 1] = (fft_l_f16 >> 8) as u8;
            }
            let fft_r_f16 = f32_to_f16_bits(linear_bins_r[i]);
            for ch in 0..4 {
                let base = ((512 + i) * 4 + ch) * 2;
                data[base] = fft_r_f16 as u8;
                data[base + 1] = (fft_r_f16 >> 8) as u8;
            }
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(512 * 8),
                rows_per_image: Some(2),
            },
            wgpu::Extent3d {
                width: 512,
                height: 2,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn write_isf_wave_data(
        &self,
        queue: &wgpu::Queue,
        waveform_l: &[f32; 512],
        waveform_r: &[f32; 512],
    ) {
        let mut data = [0u8; 8192];
        for i in 0..512 {
            let wave_l_val = waveform_l[i] * 0.5 + 0.5;
            let wave_l_f16 = f32_to_f16_bits(wave_l_val);
            for ch in 0..4 {
                let base = (i * 4 + ch) * 2;
                data[base] = wave_l_f16 as u8;
                data[base + 1] = (wave_l_f16 >> 8) as u8;
            }
            let wave_r_val = waveform_r[i] * 0.5 + 0.5;
            let wave_r_f16 = f32_to_f16_bits(wave_r_val);
            for ch in 0..4 {
                let base = ((512 + i) * 4 + ch) * 2;
                data[base] = wave_r_f16 as u8;
                data[base + 1] = (wave_r_f16 >> 8) as u8;
            }
        }

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(512 * 8),
                rows_per_image: Some(2),
            },
            wgpu::Extent3d {
                width: 512,
                height: 2,
                depth_or_array_layers: 1,
            },
        );
    }
}

pub fn copy_texture_to_readback_buffer(
    encoder: &mut wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    buffer: &wgpu::Buffer,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
) {
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_waveform_mapping() {
        // Silence (0.0) -> mapped to 0.5
        let silence = 0.0f32;
        let mapped_silence = silence * 0.5 + 0.5;
        assert_eq!(mapped_silence, 0.5);

        // Max peak (1.0) -> mapped to 1.0
        let max_peak = 1.0f32;
        let mapped_max = max_peak * 0.5 + 0.5;
        assert_eq!(mapped_max, 1.0);

        // Min peak (-1.0) -> mapped to 0.0
        let min_peak = -1.0f32;
        let mapped_min = min_peak * 0.5 + 0.5;
        assert_eq!(mapped_min, 0.0);

        // Verify conversion bits for mapped values
        let bits_half = f32_to_f16_bits(0.5);
        assert_eq!(bits_half, 0x3800);

        let bits_one = f32_to_f16_bits(1.0);
        assert_eq!(bits_one, 0x3C00);

        let bits_zero = f32_to_f16_bits(0.0);
        assert_eq!(bits_zero, 0);
    }
}
