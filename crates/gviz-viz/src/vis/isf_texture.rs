static PVIZ_JPG: &[u8] = include_bytes!("../../assets/textures/pviz.jpg");

use crate::vis::shadertoy_textures::flip_rows_rgba;

/// Embedded p-viz placeholder image allocated as a GPU texture.
///
/// Allocated on the device during effect init; pixel upload is deferred to
/// the first update that owns a queue.
pub struct IsfImageTexture {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    uploaded: bool,
}

impl IsfImageTexture {
    fn allocate(device: &wgpu::Device) -> Option<Self> {
        let img = image::load_from_memory(PVIZ_JPG).ok()?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pviz ISF Image Texture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Some(Self {
            texture,
            view,
            uploaded: false,
        })
    }

    pub fn upload(&mut self, queue: &wgpu::Queue) -> bool {
        if self.uploaded {
            return true;
        }
        let img = match image::load_from_memory(PVIZ_JPG) {
            Ok(i) => i,
            Err(_) => return false,
        };
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();

        // ISF samples image inputs with GL semantics (UV origin bottom-left),
        // so flip rows at upload — WebGL UNPACK_FLIP_Y_WEBGL parity, same as
        // the Shadertoy vflip path. The asset itself stays upright.
        let data = flip_rows_rgba(rgba.as_raw(), w, h, 4);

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
                bytes_per_row: Some(4 * w),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        self.uploaded = true;
        true
    }
}

pub fn create_pviz_texture(device: &wgpu::Device) -> Option<IsfImageTexture> {
    IsfImageTexture::allocate(device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::GenericImageView;

    #[test]
    fn test_pviz_asset_decodes() {
        let img = image::load_from_memory(PVIZ_JPG).expect("embedded pviz.jpg decodes");
        assert!(img.dimensions().0 > 0 && img.dimensions().1 > 0);
    }
}
