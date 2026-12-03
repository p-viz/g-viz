use image::GenericImageView;
use std::collections::HashMap;
use std::sync::LazyLock;
use wgpu::util::DeviceExt;

static TEXTURE_DATA: LazyLock<HashMap<String, &'static [u8]>> = LazyLock::new(|| {
    let mut m = HashMap::new();
    macro_rules! tex {
        ($name:expr, $path:expr) => {
            let bytes = include_bytes!(concat!("../../assets/milkdrop/", $path)) as &[u8];
            m.insert($name.to_lowercase(), bytes);
            if let Some(stem) = $name
                .strip_suffix(".jpg")
                .or_else(|| $name.strip_suffix(".jpeg"))
                .or_else(|| $name.strip_suffix(".png"))
            {
                m.insert(stem.trim_end_matches('.').to_lowercase(), bytes);
            }
        };
    }
    tex!("AbalonyStosich.jpg", "AbalonyStosich.jpg");
    tex!("Image415.jpg", "Image415.jpg");
    tex!("OIbeans1.jpg", "OIbeans1.jpg");
    tex!("OIcafewall.jpg", "OIcafewall.jpg");
    tex!("OIchess1..jpg", "OIchess1..jpg");
    tex!("OIcurved1.jpg", "OIcurved1.jpg");
    tex!("OIcurved2.jpg", "OIcurved2.jpg");
    tex!("OIcurved3.jpg", "OIcurved3.jpg");
    tex!("OIcurved4.jpg", "OIcurved4.jpg");
    tex!("OIkametanjo.jpg", "OIkametanjo.jpg");
    tex!("OIparallel1.jpg", "OIparallel1.jpg");
    tex!("OIpoggendo.jpg", "OIpoggendo.jpg");
    tex!("OctagonalRoach.jpg", "OctagonalRoach.jpg");
    tex!("PEcubes1.jpg", "PEcubes1.jpg");
    tex!("PEcubesBW.jpg", "PEcubesBW.jpg");
    tex!("PElosang1.jpg", "PElosang1.jpg");
    tex!("PEpyramid1.jpg", "PEpyramid1.jpg");
    tex!("PEsticks1.jpg", "PEsticks1.jpg");
    tex!("PEsticks2.jpg", "PEsticks2.jpg");
    tex!("Suff5.jpg", "Suff5.jpg");
    tex!("VITRIOL.jpg", "VITRIOL.jpg");
    tex!("bw3.jpg", "bw3.jpg");
    tex!("cartunemask1.jpg", "cartunemask1.jpg");
    tex!("cells.jpg", "cells.jpg");
    tex!("chloemall.png", "chloemall.png");
    tex!("chloemallCornerMask.png", "chloemallCornerMask.png");
    tex!("clouds.jpg", "clouds.jpg");
    tex!("clouds2.jpg", "clouds2.jpg");
    tex!("colors.jpg", "colors.jpg");
    tex!("colors3.jpg", "colors3.jpg");
    tex!("colors7.jpg", "colors7.jpg");
    tex!("devboxb.jpg", "devboxb.jpg");
    tex!("eyeball.jpg", "eyeball.jpg");
    tex!("facade01.jpg", "facade01.jpg");
    tex!("fire_alpha.jpg", "fire_alpha.jpg");
    tex!("fire_alpha3.jpg", "fire_alpha3.jpg");
    tex!("fire_alpha4.jpg", "fire_alpha4.jpg");
    tex!("fire_alpha5.jpg", "fire_alpha5.jpg");
    tex!("fire_alpha8.jpg", "fire_alpha8.jpg");
    tex!("fire_base.jpg", "fire_base.jpg");
    tex!("fire_dis4.jpg", "fire_dis4.jpg");
    tex!("fire_dis5.jpg", "fire_dis5.jpg");
    tex!("font1l.jpg", "font1l.jpg");
    tex!("grad.jpg", "grad.jpg");
    tex!("grad16.jpg", "grad16.jpg");
    tex!("grad2.jpg", "grad2.jpg");
    tex!("grad3.jpg", "grad3.jpg");
    tex!("heart.jpg", "heart.jpg");
    tex!("kaite.jpg", "kaite.jpg");
    tex!("lichen.jpg", "lichen.jpg");
    tex!("manyfish.jpg", "manyfish.jpg");
    tex!("moss1.jpg", "moss1.jpg");
    tex!("noise64.png", "noise64.png");
    tex!("onefish.jpg", "onefish.jpg");
    tex!("pano_earth.jpg", "pano_earth.jpg");
    tex!("pano_earth_clouds.jpg", "pano_earth_clouds.jpg");
    tex!("pano_earth_night.jpg", "pano_earth_night.jpg");
    tex!("pano_earth_spec.jpg", "pano_earth_spec.jpg");
    tex!("pano_starsmap.jpg", "pano_starsmap.jpg");
    tex!("paper.jpg", "paper.jpg");
    tex!("pic.jpg", "pic.jpg");
    tex!("plane.png", "plane.png");
    tex!("portal1.jpg", "portal1.jpg");
    tex!("portal2.jpg", "portal2.jpg");
    tex!("prayerwheel.jpg", "prayerwheel.jpg");
    tex!("rose.jpg", "rose.jpg");
    tex!("ruin.jpg", "ruin.jpg");
    tex!("seaweed.jpg", "seaweed.jpg");
    tex!("seaweed_ORIGINAL.jpg", "seaweed_ORIGINAL.jpg");
    tex!("shub1.jpg", "shub1.jpg");
    tex!("sin_lookup.jpg", "sin_lookup.jpg");
    tex!("sinl.jpg", "sinl.jpg");
    tex!("skull.jpg", "skull.jpg");
    tex!("sky.jpg", "sky.jpg");
    tex!("smalltiled_colors3.jpg", "smalltiled_colors3.jpg");
    tex!(
        "smalltiled_electric_nebula.jpg",
        "smalltiled_electric_nebula.jpg"
    );
    tex!("smalltiled_ensign_meat.jpg", "smalltiled_ensign_meat.jpg");
    tex!(
        "smalltiled_lizard_scales.jpg",
        "smalltiled_lizard_scales.jpg"
    );
    tex!("sunrise.jpg", "sunrise.jpg");
    tex!("test.jpg", "test.jpg");
    tex!("videoalpha.jpg", "videoalpha.jpg");
    tex!("winamp_woofer.jpg", "winamp_woofer.jpg");
    tex!("wrenches.jpg", "wrenches.jpg");
    m
});

fn normalize_key(name: &str) -> String {
    name.to_lowercase()
        .trim_end_matches(".jpg")
        .trim_end_matches(".jpeg")
        .trim_end_matches(".png")
        .trim_end_matches('.')
        .to_string()
}

/// Registry of built-in MilkDrop textures loaded as GPU textures.
pub struct TextureRegistry {
    textures: HashMap<String, (wgpu::Texture, wgpu::TextureView)>,
    uploaded: std::collections::HashSet<String>,
}

impl Default for TextureRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureRegistry {
    pub fn new() -> Self {
        Self {
            textures: HashMap::new(),
            uploaded: std::collections::HashSet::new(),
        }
    }

    /// Ensure a texture is loaded. Returns the view if available.
    ///
    /// Requires a `&wgpu::Queue` because wgpu 29's `create_texture_with_data`
    /// uses `queue.write_texture` internally.
    pub fn ensure_loaded(
        &mut self,
        name: &str,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<wgpu::TextureView> {
        let key = normalize_key(name);

        if self.textures.contains_key(&key) {
            return Some(self.textures[&key].1.clone());
        }

        let data = TEXTURE_DATA.get(&key)?;

        let img = image::load_from_memory(data).ok()?;
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();

        let texture = device.create_texture_with_data(
            queue,
            &wgpu::TextureDescriptor {
                label: Some(name),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::default(),
            rgba.as_raw(),
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let result = view.clone();
        self.textures.insert(key.clone(), (texture, view));
        self.uploaded.insert(key);
        Some(result)
    }

    /// Returns the view of an already-loaded texture, if it exists.
    /// Use this from contexts (like `init()`) that have a `device` but no
    /// `queue`, when the texture is already cached from a previous load.
    pub fn ensure_loaded_view_only(&self, name: &str) -> Option<wgpu::TextureView> {
        let key = normalize_key(name);
        self.textures.get(&key).map(|(_, v)| v.clone())
    }

    /// Phase 5: Allocate a GPU texture for the given texpack name without
    /// uploading the data. The texture is created with the correct dimensions
    /// (decoded from the embedded JPEG header) and stored in the registry.
    /// The caller must call [`Self::upload_pending_texpack_texture`] with a
    /// `queue` later to fill in the actual pixels.
    ///
    /// Returns the view immediately so the bind group can reference the
    /// texture at binding 22-23 even before the data is uploaded.
    pub fn create_empty_texpack_texture(
        &mut self,
        name: &str,
        device: &wgpu::Device,
    ) -> Option<wgpu::TextureView> {
        let key = normalize_key(name);

        if self.textures.contains_key(&key) {
            return Some(self.textures[&key].1.clone());
        }

        let data = TEXTURE_DATA.get(&key)?;

        // Decode just the header to get dimensions; we don't keep the
        // pixels (the upload will re-decode).
        let img = image::load_from_memory(data).ok()?;
        let (w, h) = img.dimensions();

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(name),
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
        let result = view.clone();
        self.textures.insert(key, (texture, view));
        Some(result)
    }

    /// Phase 5: Upload the JPEG data into a previously-created empty texpack
    /// texture. Call this from a context that has a `queue` (typically the
    /// first `update()` call) after `create_empty_texpack_texture()`.
    pub fn upload_pending_texpack_texture(&mut self, name: &str, queue: &wgpu::Queue) -> bool {
        let key = normalize_key(name);
        if self.uploaded.contains(&key) {
            return true;
        }
        let data = match TEXTURE_DATA.get(&key) {
            Some(d) => d,
            None => return false,
        };
        let texture = match self.textures.get(&key) {
            Some((t, _)) => t,
            None => return false,
        };

        let img = match image::load_from_memory(data) {
            Ok(i) => i,
            Err(_) => return false,
        };
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba.as_raw(),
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
        self.uploaded.insert(key);
        true
    }

    pub fn contains(&self, name: &str) -> bool {
        TEXTURE_DATA.contains_key(&normalize_key(name))
    }

    pub fn list_names() -> Vec<&'static str> {
        TEXTURE_DATA.keys().map(|s| s.as_str()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_texture_registry_contains_stem_and_extension() {
        let registry = TextureRegistry::new();
        assert!(registry.contains("clouds"));
        assert!(registry.contains("clouds.jpg"));
        assert!(registry.contains("cells"));
        assert!(registry.contains("cells.jpg"));
        assert!(!registry.contains("nonexistent_texture"));
    }

    #[test]
    fn test_texture_registry_normalize_key() {
        assert_eq!(normalize_key("Clouds"), "clouds");
        assert_eq!(normalize_key("clouds.jpg"), "clouds");
        assert_eq!(normalize_key("CLOUDS.JPEG"), "clouds");
        assert_eq!(normalize_key("Image415.jpg"), "image415");
        assert_eq!(normalize_key("plane.png"), "plane");
        assert_eq!(normalize_key("OIchess1..jpg"), "oichess1");
        assert!(TextureRegistry::new().contains("OIchess1"));
    }
}
