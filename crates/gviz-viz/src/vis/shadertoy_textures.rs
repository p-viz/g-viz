//! Registry for the built-in Shadertoy media pack (`assets/shadertoy/`).
//!
//! Shadertoy JSON presets reference shared media by hash:
//! `"filepath": "/media/a/<hash>[_<face>].<ext>"`. This module embeds the
//! pack at compile time (mirroring the MilkDrop [`crate::vis::texture_registry`]
//! treatment: assets are pre-downscaled offline via
//! `cargo run --example downscale_shadertoy_assets`) and exposes a two-phase
//! GPU loader following the MilkDrop texpack pattern — textures are allocated
//! in `init()` (device-only) and filled on the first `update()` that owns a
//! queue.
//!
//! Three asset kinds are supported, matching Shadertoy input types:
//! - `texture`  → 2D image (`texture_2d<f32>` binding)
//! - `cubemap`  → six square faces, base file = face 0 (+X) and `_1.._5` the
//!   remaining WebGL faces (-X, +Y, -Y, +Z, -Z), uploaded as one 6-layer
//!   texture viewed as a cube
//! - `volume`   → raw `.bin` volume (`BIN\0` header + w/h/d + bytes-per-texel,
//!   then texel data; 1 byte = R8 luminance, 4 bytes = RGBA8)

use image::GenericImageView;
use std::collections::HashMap;
use std::sync::LazyLock;

// ---------------------------------------------------------------------------
// Embedded pack data
// ---------------------------------------------------------------------------

static PACK_TEXTURES: LazyLock<HashMap<&'static str, &'static [u8]>> = LazyLock::new(|| {
    let mut m = HashMap::new();
    macro_rules! tex {
        ($file:expr) => {
            m.insert(
                $file.split('.').next().unwrap(),
                include_bytes!(concat!("../../assets/shadertoy/textures/", $file)) as &[u8],
            );
        };
    }
    tex!("08b42b43ae9d3c0605da11d0eac86618ea888e62cdd9518ee8b9097488b31560.png");
    tex!("0a40562379b63dfb89227e6d172f39fdce9022cba76623f1054a2c83d6c0ba5d.png");
    tex!("0c7bf5fe9462d5bffbd11126e82908e39be3ce56220d900f633d58fb432e56f5.png");
    tex!("10eb4fe0ac8a7dc348a2cc282ca5df1759ab8bf680117e4047728100969e7b43.jpg");
    tex!("1f7dca9c22f324751f2a5a59c9b181dfe3b5564a04b724c657732d0bf09c99db.jpg");
    tex!("3083c722c0c738cad0f468383167a0d246f91af2bfa373e9c5c094fb8c8413e0.png");
    tex!("3871e838723dd6b166e490664eead8ec60aedd6b8d95bc8e2fe3f882f0fd90f0.jpg");
    tex!("52d2a8f514c4fd2d9866587f4d7b2a5bfa1a11a0e772077d7682deb8b3b517e5.jpg");
    tex!("79520a3d3a0f4d3caa440802ef4362e99d54e12b1392973e4ea321840970a88a.jpg");
    tex!("85a6d68622b36995ccb98a89bbb119edf167c914660e4450d313de049320005c.png");
    tex!("8979352a182bde7c3c651ba2b2f4e0615de819585cc37b7175bcefbca15a6683.jpg");
    tex!("8de3a3924cb95bd0e95a443fff0326c869f9d4979cd1d5b6e94e2a01f5be53e9.jpg");
    tex!("92d7758c402f0927011ca8d0a7e40251439fba3a1dac26f5b8b62026323501aa.jpg");
    tex!("95b90082f799f48677b4f206d856ad572f1d178c676269eac6347631d4447258.jpg");
    tex!("ad56fba948dfba9ae698198c109e71f118a54d209c0ea50d77ea546abad89c57.png");
    tex!("bd6464771e47eed832c5eb2cd85cdc0bfc697786b903bfd30f890f9d4fc36657.jpg");
    tex!("cb49c003b454385aa9975733aff4571c62182ccdda480aaba9a8d250014f00ec.png");
    tex!("cbcbb5a6cfb55c36f8f021fbb0e3f69ac96339a39fa85cd96f2017a2192821b5.png");
    tex!("cd4c518bc6ef165c39d4405b347b51ba40f8d7a065ab0e8d2e4f422cbc1e8a43.jpg");
    tex!("e6e5631ce1237ae4c05b3563eda686400a401df4548d0f9fad40ecac1659c46c.jpg");
    tex!("f735bee5b64ef98879dc618b016ecf7939a5756040c2cde21ccb15e69a6e1cfb.png");
    tex!("fb918796edc3d2221218db0811e240e72e340350008338b0c07a52bd353666a6.jpg");
    m
});

/// Cubemap face order is WebGL/Shadertoy order: base file (+X), `_1` (-X),
/// `_2` (+Y), `_3` (-Y), `_4` (+Z), `_5` (-Z).
static PACK_CUBEMAPS: LazyLock<HashMap<&'static str, [&'static [u8]; 6]>> = LazyLock::new(|| {
    let mut m = HashMap::new();
    macro_rules! cube {
        ($hash:expr, $f0:expr, $f1:expr, $f2:expr, $f3:expr, $f4:expr, $f5:expr) => {
            m.insert(
                $hash,
                [
                    include_bytes!(concat!("../../assets/shadertoy/cubemaps/", $f0)) as &[u8],
                    include_bytes!(concat!("../../assets/shadertoy/cubemaps/", $f1)) as &[u8],
                    include_bytes!(concat!("../../assets/shadertoy/cubemaps/", $f2)) as &[u8],
                    include_bytes!(concat!("../../assets/shadertoy/cubemaps/", $f3)) as &[u8],
                    include_bytes!(concat!("../../assets/shadertoy/cubemaps/", $f4)) as &[u8],
                    include_bytes!(concat!("../../assets/shadertoy/cubemaps/", $f5)) as &[u8],
                ],
            );
        };
    }
    cube!(
        "0681c014f6c88c356cf9c0394ffe015acc94ec1474924855f45d22c3e70b5785",
        "0681c014f6c88c356cf9c0394ffe015acc94ec1474924855f45d22c3e70b5785.png",
        "0681c014f6c88c356cf9c0394ffe015acc94ec1474924855f45d22c3e70b5785_1.png",
        "0681c014f6c88c356cf9c0394ffe015acc94ec1474924855f45d22c3e70b5785_2.png",
        "0681c014f6c88c356cf9c0394ffe015acc94ec1474924855f45d22c3e70b5785_3.png",
        "0681c014f6c88c356cf9c0394ffe015acc94ec1474924855f45d22c3e70b5785_4.png",
        "0681c014f6c88c356cf9c0394ffe015acc94ec1474924855f45d22c3e70b5785_5.png"
    );
    cube!(
        "488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919",
        "488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919.jpg",
        "488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919_1.jpg",
        "488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919_2.jpg",
        "488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919_3.jpg",
        "488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919_4.jpg",
        "488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919_5.jpg"
    );
    cube!(
        "550a8cce1bf403869fde66dddf6028dd171f1852f4a704a465e1b80d23955663",
        "550a8cce1bf403869fde66dddf6028dd171f1852f4a704a465e1b80d23955663.png",
        "550a8cce1bf403869fde66dddf6028dd171f1852f4a704a465e1b80d23955663_1.png",
        "550a8cce1bf403869fde66dddf6028dd171f1852f4a704a465e1b80d23955663_2.png",
        "550a8cce1bf403869fde66dddf6028dd171f1852f4a704a465e1b80d23955663_3.png",
        "550a8cce1bf403869fde66dddf6028dd171f1852f4a704a465e1b80d23955663_4.png",
        "550a8cce1bf403869fde66dddf6028dd171f1852f4a704a465e1b80d23955663_5.png"
    );
    cube!(
        "585f9546c092f53ded45332b343144396c0b2d70d9965f585ebc172080d8aa58",
        "585f9546c092f53ded45332b343144396c0b2d70d9965f585ebc172080d8aa58.jpg",
        "585f9546c092f53ded45332b343144396c0b2d70d9965f585ebc172080d8aa58_1.jpg",
        "585f9546c092f53ded45332b343144396c0b2d70d9965f585ebc172080d8aa58_2.jpg",
        "585f9546c092f53ded45332b343144396c0b2d70d9965f585ebc172080d8aa58_3.jpg",
        "585f9546c092f53ded45332b343144396c0b2d70d9965f585ebc172080d8aa58_4.jpg",
        "585f9546c092f53ded45332b343144396c0b2d70d9965f585ebc172080d8aa58_5.jpg"
    );
    cube!(
        "793a105653fbdadabdc1325ca08675e1ce48ae5f12e37973829c87bea4be3232",
        "793a105653fbdadabdc1325ca08675e1ce48ae5f12e37973829c87bea4be3232.png",
        "793a105653fbdadabdc1325ca08675e1ce48ae5f12e37973829c87bea4be3232_1.png",
        "793a105653fbdadabdc1325ca08675e1ce48ae5f12e37973829c87bea4be3232_2.png",
        "793a105653fbdadabdc1325ca08675e1ce48ae5f12e37973829c87bea4be3232_3.png",
        "793a105653fbdadabdc1325ca08675e1ce48ae5f12e37973829c87bea4be3232_4.png",
        "793a105653fbdadabdc1325ca08675e1ce48ae5f12e37973829c87bea4be3232_5.png"
    );
    cube!(
        "94284d43be78f00eb6b298e6d78656a1b34e2b91b34940d02f1ca8b22310e8a0",
        "94284d43be78f00eb6b298e6d78656a1b34e2b91b34940d02f1ca8b22310e8a0.png",
        "94284d43be78f00eb6b298e6d78656a1b34e2b91b34940d02f1ca8b22310e8a0_1.png",
        "94284d43be78f00eb6b298e6d78656a1b34e2b91b34940d02f1ca8b22310e8a0_2.png",
        "94284d43be78f00eb6b298e6d78656a1b34e2b91b34940d02f1ca8b22310e8a0_3.png",
        "94284d43be78f00eb6b298e6d78656a1b34e2b91b34940d02f1ca8b22310e8a0_4.png",
        "94284d43be78f00eb6b298e6d78656a1b34e2b91b34940d02f1ca8b22310e8a0_5.png"
    );
    m
});

static PACK_VOLUMES: LazyLock<HashMap<&'static str, &'static [u8]>> = LazyLock::new(|| {
    let mut m = HashMap::new();
    macro_rules! vol {
        ($file:expr) => {
            m.insert(
                $file.split('.').next().unwrap(),
                include_bytes!(concat!("../../assets/shadertoy/volumes/", $file)) as &[u8],
            );
        };
    }
    vol!("27012b4eadd0c3ce12498b867058e4f717ce79e10a99568cca461682d84a4b04.bin");
    vol!("aea6b99da1d53055107966b59ac5444fc8bc7b3ce2d0bbb6a4a3cbae1d97f3aa.bin");
    m
});

// ---------------------------------------------------------------------------
// Asset resolution
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShadertoyAssetKind {
    Texture2D,
    Cubemap,
    Volume,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShadertoyAsset {
    pub kind: ShadertoyAssetKind,
    pub hash: String,
}

/// Split a media filepath into `(stem, lowercase_ext)`, accepting both full
/// Shadertoy paths (`/media/a/<hash>.jpg`) and bare filenames. Cubemap face
/// suffixes (`_<digit>`) are stripped from the stem.
fn split_media_file(filepath: &str) -> Option<(String, String)> {
    let name = filepath.rsplit('/').next()?;
    if name.is_empty() {
        return None;
    }
    let dot = name.rfind('.')?;
    if dot == 0 || dot + 1 >= name.len() {
        return None;
    }
    let mut stem = name[..dot].to_string();
    let ext = name[dot + 1..].to_ascii_lowercase();
    // Strip cubemap face suffix `_N`.
    if stem.len() > 2 && stem.as_bytes()[stem.len() - 2] == b'_' {
        let last = stem.as_bytes()[stem.len() - 1];
        if last.is_ascii_digit() {
            stem.truncate(stem.len() - 2);
        }
    }
    Some((stem, ext))
}

/// Resolve a Shadertoy `filepath` against the embedded pack.
///
/// Classification prefers the embedded pack membership over the extension:
/// hashes present in the cubemap set resolve to [`ShadertoyAssetKind::Cubemap`]
/// even when referenced without a face suffix; `.bin` files resolve to
/// volumes; everything else falls back to the 2D texture set. Returns `None`
/// when the hash is not part of the pack (the host keeps its dummy binding).
pub fn resolve_asset(filepath: &str) -> Option<ShadertoyAsset> {
    let (stem, ext) = split_media_file(filepath)?;
    let hash = stem.to_ascii_lowercase();
    if ext == "bin" || PACK_VOLUMES.contains_key(hash.as_str()) {
        return PACK_VOLUMES
            .contains_key(hash.as_str())
            .then_some(ShadertoyAsset {
                kind: ShadertoyAssetKind::Volume,
                hash,
            });
    }
    if PACK_CUBEMAPS.contains_key(hash.as_str()) {
        return Some(ShadertoyAsset {
            kind: ShadertoyAssetKind::Cubemap,
            hash,
        });
    }
    PACK_TEXTURES
        .contains_key(hash.as_str())
        .then_some(ShadertoyAsset {
            kind: ShadertoyAssetKind::Texture2D,
            hash,
        })
}

/// True when the hash exists in the embedded pack (any kind).
pub fn pack_contains(hash: &str) -> bool {
    PACK_TEXTURES.contains_key(hash)
        || PACK_CUBEMAPS.contains_key(hash)
        || PACK_VOLUMES.contains_key(hash)
}

/// Number of embedded assets per kind (for coverage tests / diagnostics).
pub fn pack_stats() -> (usize, usize, usize) {
    (PACK_TEXTURES.len(), PACK_CUBEMAPS.len(), PACK_VOLUMES.len())
}

// ---------------------------------------------------------------------------
// Volume .bin container
// ---------------------------------------------------------------------------

/// Parsed `BIN\0` volume header: magic(4) + w/h/d (u32 LE each) +
/// bytes-per-texel (u32 LE), followed by raw texel data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolumeHeader {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub bytes_per_texel: u32,
}

pub const VOLUME_MAGIC: [u8; 4] = *b"BIN\0";
pub const VOLUME_HEADER_LEN: usize = 20;

pub fn parse_volume_header(bytes: &[u8]) -> Option<VolumeHeader> {
    if bytes.len() < VOLUME_HEADER_LEN || bytes[..4] != VOLUME_MAGIC {
        return None;
    }
    let u32_at = |off: usize| {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    Some(VolumeHeader {
        width: u32_at(4),
        height: u32_at(8),
        depth: u32_at(12),
        bytes_per_texel: u32_at(16),
    })
}

/// Map the header's bytes-per-texel field to a WGSL format (Shadertoy stores
/// 1-byte luminance or 4-byte RGBA volumes).
pub fn volume_format(bytes_per_texel: u32) -> Option<wgpu::TextureFormat> {
    match bytes_per_texel {
        1 => Some(wgpu::TextureFormat::R8Unorm),
        4 => Some(wgpu::TextureFormat::Rgba8Unorm),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Pixel helpers
// ---------------------------------------------------------------------------

/// Flip an image's rows vertically (WebGL `UNPACK_FLIP_Y_WEBGL` parity for
/// Shadertoy sampler blocks with `"vflip": "true"`).
pub fn flip_rows_rgba(data: &[u8], width: u32, height: u32, bpp: usize) -> Vec<u8> {
    let stride = width as usize * bpp;
    let mut out = vec![0u8; data.len()];
    for row in 0..height as usize {
        let src = row * stride;
        let dst = (height as usize - 1 - row) * stride;
        out[dst..dst + stride].copy_from_slice(&data[src..src + stride]);
    }
    out
}

// ---------------------------------------------------------------------------
// GPU registry
// ---------------------------------------------------------------------------

enum Loaded {
    Ready {
        view: wgpu::TextureView,
        resolution: [f32; 4],
    },
    Pending {
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        resolution: [f32; 4],
        asset: ShadertoyAsset,
        flip_y: bool,
    },
}

/// Two-phase registry of embedded Shadertoy media textures, keyed by hash.
/// Mirrors the MilkDrop texpack flow: allocate without a queue during effect
/// init, upload pixels on the first queued update.
#[derive(Default)]
pub struct ShadertoyTextureRegistry {
    loaded: HashMap<String, Loaded>,
}

impl ShadertoyTextureRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate the GPU texture for `asset` (no pixel data yet). The returned
    /// view can be bound immediately; pixels arrive with
    /// [`Self::upload_pending`].
    ///
    /// `flip_y` mirrors the JSON sampler block's `vflip` flag (applied per
    /// face/row at upload time). Returns `None` for unknown hashes.
    pub fn create_empty(
        &mut self,
        asset: &ShadertoyAsset,
        device: &wgpu::Device,
    ) -> Option<wgpu::TextureView> {
        let key = asset.hash.clone();
        if let Some(entry) = self.loaded.get(&key) {
            return match entry {
                Loaded::Ready { view, .. } | Loaded::Pending { view, .. } => Some(view.clone()),
            };
        }

        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let entry = match asset.kind {
            ShadertoyAssetKind::Texture2D => {
                let bytes = *PACK_TEXTURES.get(asset.hash.as_str())?;
                let img = image::load_from_memory(bytes).ok()?;
                let (w, h) = img.dimensions();
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Shadertoy Pack Texture"),
                    size: wgpu::Extent3d {
                        width: w,
                        height: h,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                Loaded::Pending {
                    texture,
                    view,
                    resolution: [w as f32, h as f32, 1.0, 0.0],
                    asset: asset.clone(),
                    flip_y: false,
                }
            }
            ShadertoyAssetKind::Cubemap => {
                let faces = *PACK_CUBEMAPS.get(asset.hash.as_str())?;
                let img = image::load_from_memory(faces[0]).ok()?;
                let (face, _) = img.dimensions();
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Shadertoy Pack Cubemap"),
                    size: wgpu::Extent3d {
                        width: face,
                        height: face,
                        depth_or_array_layers: 6,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor {
                    label: Some("Shadertoy Pack Cubemap View"),
                    dimension: Some(wgpu::TextureViewDimension::Cube),
                    ..Default::default()
                });
                Loaded::Pending {
                    texture,
                    view,
                    resolution: [face as f32, face as f32, 6.0, 0.0],
                    asset: asset.clone(),
                    flip_y: false,
                }
            }
            ShadertoyAssetKind::Volume => {
                let bytes = *PACK_VOLUMES.get(asset.hash.as_str())?;
                let header = parse_volume_header(bytes)?;
                let format = volume_format(header.bytes_per_texel)?;
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("Shadertoy Pack Volume"),
                    size: wgpu::Extent3d {
                        width: header.width,
                        height: header.height,
                        depth_or_array_layers: header.depth,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format,
                    usage,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                Loaded::Pending {
                    texture,
                    view,
                    resolution: [
                        header.width as f32,
                        header.height as f32,
                        header.depth as f32,
                        0.0,
                    ],
                    asset: asset.clone(),
                    flip_y: false,
                }
            }
        };

        let view = match &entry {
            Loaded::Pending { view, .. } => view.clone(),
            Loaded::Ready { view, .. } => view.clone(),
        };
        self.loaded.insert(key, entry);
        Some(view)
    }

    /// Record the sampler block's `vflip` preference for a pending asset so
    /// the upload applies WebGL-parity row flipping. No-op for ready entries.
    pub fn set_flip_y(&mut self, hash: &str, flip_y: bool) {
        if let Some(Loaded::Pending { flip_y: f, .. }) = self.loaded.get_mut(hash) {
            *f = flip_y;
        }
    }

    /// Upload pixel data for every pending allocation. Call from a context
    /// holding the queue (first `update()` after init).
    pub fn upload_pending(&mut self, queue: &wgpu::Queue) {
        let pending: Vec<(String, ShadertoyAsset, bool)> = self
            .loaded
            .iter()
            .filter_map(|(k, v)| match v {
                Loaded::Pending { asset, flip_y, .. } => Some((k.clone(), asset.clone(), *flip_y)),
                Loaded::Ready { .. } => None,
            })
            .collect();

        for (key, asset, flip_y) in pending {
            match asset.kind {
                ShadertoyAssetKind::Texture2D => {
                    let bytes = match PACK_TEXTURES.get(asset.hash.as_str()) {
                        Some(b) => *b,
                        None => continue,
                    };
                    let Ok(img) = image::load_from_memory(bytes) else {
                        continue;
                    };
                    let rgba = img.to_rgba8();
                    let (w, h) = rgba.dimensions();
                    let data = if flip_y {
                        flip_rows_rgba(rgba.as_raw(), w, h, 4)
                    } else {
                        rgba.as_raw().clone()
                    };
                    let Some(Loaded::Pending { texture, .. }) = self.loaded.get(&key) else {
                        continue;
                    };
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        &data,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(w * 4),
                            rows_per_image: Some(h),
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: h,
                            depth_or_array_layers: 1,
                        },
                    );
                }
                ShadertoyAssetKind::Cubemap => {
                    let faces = match PACK_CUBEMAPS.get(asset.hash.as_str()) {
                        Some(f) => *f,
                        None => continue,
                    };
                    for (layer, face_bytes) in faces.iter().enumerate() {
                        let Ok(img) = image::load_from_memory(face_bytes) else {
                            continue;
                        };
                        let rgba = img.to_rgba8();
                        let (face, _) = rgba.dimensions();
                        let data = if flip_y {
                            flip_rows_rgba(rgba.as_raw(), face, face, 4)
                        } else {
                            rgba.as_raw().clone()
                        };
                        let Some(Loaded::Pending { texture, .. }) = self.loaded.get(&key) else {
                            break;
                        };
                        queue.write_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture,
                                mip_level: 0,
                                origin: wgpu::Origin3d {
                                    x: 0,
                                    y: 0,
                                    z: layer as u32,
                                },
                                aspect: wgpu::TextureAspect::All,
                            },
                            &data,
                            wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(face * 4),
                                rows_per_image: Some(face),
                            },
                            wgpu::Extent3d {
                                width: face,
                                height: face,
                                depth_or_array_layers: 1,
                            },
                        );
                    }
                }
                ShadertoyAssetKind::Volume => {
                    let bytes = match PACK_VOLUMES.get(asset.hash.as_str()) {
                        Some(b) => *b,
                        None => continue,
                    };
                    let Some(header) = parse_volume_header(bytes) else {
                        continue;
                    };
                    let texels = &bytes[VOLUME_HEADER_LEN..];
                    // Flip each depth slice's rows independently so the 3D
                    // structure stays coherent under WebGL-parity vflip.
                    let mut data = texels.to_vec();
                    if flip_y && header.bytes_per_texel == 4 {
                        let slice_len = header.width as usize * header.height as usize * 4;
                        for z in 0..header.depth as usize {
                            let off = z * slice_len;
                            let flipped = flip_rows_rgba(
                                &texels[off..off + slice_len],
                                header.width,
                                header.height,
                                4,
                            );
                            data[off..off + slice_len].copy_from_slice(&flipped);
                        }
                    }
                    let Some(Loaded::Pending { texture, .. }) = self.loaded.get(&key) else {
                        continue;
                    };
                    let bpp = format_bytes_per_pixel(texture.format());
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        &data,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(header.width * bpp),
                            rows_per_image: Some(header.height),
                        },
                        wgpu::Extent3d {
                            width: header.width,
                            height: header.height,
                            depth_or_array_layers: header.depth,
                        },
                    );
                }
            }

            // Promote to Ready, keeping the view alive.
            if let Some(Loaded::Pending {
                view, resolution, ..
            }) = self.loaded.remove(&key)
            {
                self.loaded.insert(key, Loaded::Ready { view, resolution });
            }
        }
    }

    /// The bound view for an already-created asset.
    pub fn view(&self, hash: &str) -> Option<&wgpu::TextureView> {
        match self.loaded.get(hash) {
            Some(Loaded::Ready { view, .. }) | Some(Loaded::Pending { view, .. }) => Some(view),
            None => None,
        }
    }

    /// `[width, height, depth, 0]` of an already-created asset, suitable for
    /// the contract's `i_channel_resolution[n]` uniform slot.
    pub fn resolution(&self, hash: &str) -> Option<[f32; 4]> {
        match self.loaded.get(hash) {
            Some(Loaded::Ready { resolution, .. }) | Some(Loaded::Pending { resolution, .. }) => {
                Some(*resolution)
            }
            None => None,
        }
    }
}

fn format_bytes_per_pixel(format: wgpu::TextureFormat) -> u32 {
    match format {
        wgpu::TextureFormat::R8Unorm => 1,
        _ => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_media_paths_and_strips_face_suffixes() {
        let (stem, ext) = split_media_file(
            "/media/a/488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919.jpg",
        )
        .expect("shadertoy path parses");
        assert_eq!(
            stem,
            "488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919"
        );
        assert_eq!(ext, "jpg");

        let (stem, ext) = split_media_file("/media/a/deadbeef_3.PNG").expect("face path parses");
        assert_eq!(stem, "deadbeef", "face suffix stripped");
        assert_eq!(ext, "png");

        let (stem, ext) = split_media_file("plainname.bin").expect("bare name parses");
        assert_eq!(stem, "plainname");
        assert_eq!(ext, "bin");

        assert!(split_media_file("").is_none(), "empty path rejected");
        assert!(
            split_media_file("/media/a/noext").is_none(),
            "no extension rejected"
        );
        assert!(split_media_file(".hidden").is_none(), "dotfile rejected");
    }

    #[test]
    fn resolves_corpus_assets_to_expected_kinds() {
        let cube = resolve_asset(
            "/media/a/488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919.jpg",
        )
        .expect("river styx cubemap resolves");
        assert_eq!(cube.kind, ShadertoyAssetKind::Cubemap);

        let cube_face = resolve_asset(
            "/media/a/488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919_2.jpg",
        )
        .expect("face-suffixed path resolves to same cubemap");
        assert_eq!(cube_face.kind, ShadertoyAssetKind::Cubemap);
        assert_eq!(cube_face.hash, cube.hash);

        let tex = resolve_asset(
            "/media/a/f735bee5b64ef98879dc618b016ecf7939a5756040c2cde21ccb15e69a6e1cfb.png",
        )
        .expect("gargantua texture resolves");
        assert_eq!(tex.kind, ShadertoyAssetKind::Texture2D);

        let vol = resolve_asset(
            "/media/a/27012b4eadd0c3ce12498b867058e4f717ce79e10a99568cca461682d84a4b04.bin",
        )
        .expect("volume bin resolves");
        assert_eq!(vol.kind, ShadertoyAssetKind::Volume);

        assert!(
            resolve_asset(
                "/media/a/0000000000000000000000000000000000000000000000000000000000000000.png"
            )
            .is_none(),
            "unknown hash must not resolve"
        );
        assert!(
            resolve_asset("https://soundcloud.com/example/some-track").is_none(),
            "non-media URLs must not resolve"
        );
    }

    #[test]
    fn pack_covers_all_corpus_hashes() {
        let (tex, cube, vol) = pack_stats();
        assert_eq!(tex, 22, "embedded 2D texture count");
        assert_eq!(cube, 6, "embedded cubemap count");
        assert_eq!(vol, 2, "embedded volume count");
        // Every hash referenced by the preset corpus (see plan notes).
        let needed_textures = [
            "08b42b43ae9d3c0605da11d0eac86618ea888e62cdd9518ee8b9097488b31560",
            "0a40562379b63dfb89227e6d172f39fdce9022cba76623f1054a2c83d6c0ba5d",
            "0c7bf5fe9462d5bffbd11126e82908e39be3ce56220d900f633d58fb432e56f5",
            "1f7dca9c22f324751f2a5a59c9b181dfe3b5564a04b724c657732d0bf09c99db",
            "3083c722c0c738cad0f468383167a0d246f91af2bfa373e9c5c094fb8c8413e0",
            "3871e838723dd6b166e490664eead8ec60aedd6b8d95bc8e2fe3f882f0fd90f0",
            "52d2a8f514c4fd2d9866587f4d7b2a5bfa1a11a0e772077d7682deb8b3b517e5",
            "79520a3d3a0f4d3caa440802ef4362e99d54e12b1392973e4ea321840970a88a",
            "8979352a182bde7c3c651ba2b2f4e0615de819585cc37b7175bcefbca15a6683",
            "8de3a3924cb95bd0e95a443fff0326c869f9d4979cd1d5b6e94e2a01f5be53e9",
            "92d7758c402f0927011ca8d0a7e40251439fba3a1dac26f5b8b62026323501aa",
            "95b90082f799f48677b4f206d856ad572f1d178c676269eac6347631d4447258",
            "ad56fba948dfba9ae698198c109e71f118a54d209c0ea50d77ea546abad89c57",
            "cb49c003b454385aa9975733aff4571c62182ccdda480aaba9a8d250014f00ec",
            "cbcbb5a6cfb55c36f8f021fbb0e3f69ac96339a39fa85cd96f2017a2192821b5",
            "e6e5631ce1237ae4c05b3563eda686400a401df4548d0f9fad40ecac1659c46c",
            "f735bee5b64ef98879dc618b016ecf7939a5756040c2cde21ccb15e69a6e1cfb",
            "fb918796edc3d2221218db0811e240e72e340350008338b0c07a52bd353666a6",
        ];
        for h in needed_textures {
            assert!(
                pack_contains(h),
                "corpus-referenced texture missing from pack: {h}"
            );
        }
        for h in [
            "488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919",
            "550a8cce1bf403869fde66dddf6028dd171f1852f4a704a465e1b80d23955663",
            "585f9546c092f53ded45332b343144396c0b2d70d9965f585ebc172080d8aa58",
            "94284d43be78f00eb6b298e6d78656a1b34e2b91b34940d02f1ca8b22310e8a0",
        ] {
            assert!(pack_contains(h), "corpus-referenced cubemap missing: {h}");
        }
    }

    #[test]
    fn volume_headers_parse() {
        // Real pack volumes are 32^3 with 1- and 4-byte texels.
        let lum = *PACK_VOLUMES
            .get("27012b4eadd0c3ce12498b867058e4f717ce79e10a99568cca461682d84a4b04")
            .expect("luminance volume embedded");
        let hdr = parse_volume_header(lum).expect("header parses");
        assert_eq!(hdr.width.max(hdr.height), hdr.width.min(hdr.height));
        assert_eq!(hdr.width, 32);
        assert_eq!(hdr.depth, 32);
        assert_eq!(hdr.bytes_per_texel, 1);
        assert_eq!(
            lum.len(),
            VOLUME_HEADER_LEN + (hdr.width * hdr.height * hdr.depth * hdr.bytes_per_texel) as usize,
            "payload size matches declared dims"
        );

        let rgba = *PACK_VOLUMES
            .get("aea6b99da1d53055107966b59ac5444fc8bc7b3ce2d0bbb6a4a3cbae1d97f3aa")
            .expect("rgba volume embedded");
        let hdr = parse_volume_header(rgba).expect("header parses");
        assert_eq!(hdr.bytes_per_texel, 4);
        assert_eq!(volume_format(4), Some(wgpu::TextureFormat::Rgba8Unorm));
        assert_eq!(volume_format(1), Some(wgpu::TextureFormat::R8Unorm));
        assert_eq!(volume_format(3), None);

        assert!(parse_volume_header(b"NOPE").is_none(), "bad magic rejected");
        let mut truncated = Vec::new();
        truncated.extend_from_slice(&VOLUME_MAGIC);
        assert!(
            parse_volume_header(&truncated).is_none(),
            "truncated header rejected"
        );
    }

    #[test]
    fn flips_rows_vertically() {
        // 2x2 RGBA: top row red/green, bottom row blue/white.
        let data: Vec<u8> = vec![
            255, 0, 0, 255, 0, 255, 0, 255, //
            0, 0, 255, 255, 255, 255, 255, 255,
        ];
        let flipped = flip_rows_rgba(&data, 2, 2, 4);
        assert_eq!(&flipped[0..8], &data[8..16], "bottom row moved to top");
        assert_eq!(&flipped[8..16], &data[0..8], "top row moved to bottom");

        // R8 (bpp=1) variant.
        let gray: Vec<u8> = vec![1, 2, 3, 4];
        let flipped = flip_rows_rgba(&gray, 2, 2, 1);
        assert_eq!(flipped, vec![3, 4, 1, 2]);
    }
}
