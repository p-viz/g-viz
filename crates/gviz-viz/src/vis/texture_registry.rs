use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use wgpu::util::DeviceExt;

/// Maximum edge length (pixels) for external MilkDrop textures loaded from disk
/// before GPU upload in g-viz. Keeps VRAM and decode cost bounded even for
/// multi-megabyte community pack PNGs while preserving visual sharpness.
pub const MAX_EXTERNAL_TEXTURE_DIM: u32 = 512;

/// Maximum number of GPU textures retained in the shared LRU cache.
pub const MAX_CACHED_TEXTURES: usize = 32;

/// Cache key for the embedded `pviz.jpg` placeholder bound when a preset
/// references a custom texture that exists neither in the built-in pack nor on
/// disk.
pub const FALLBACK_PVIZ_KEY: &str = "__pviz_fallback__";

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

type DirIndex = HashMap<String, (u8, PathBuf)>;
static EXTERNAL_DIR_INDEX: LazyLock<Mutex<HashMap<PathBuf, DirIndex>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

type SharedTexpackCache = (wgpu::Device, TextureRegistry);
static SHARED_TEXPACK_REGISTRY: Mutex<Option<SharedTexpackCache>> = Mutex::new(None);

fn normalize_key(name: &str) -> String {
    let lower = name.to_lowercase();
    let stripped = lower
        .strip_suffix(".jpg")
        .or_else(|| lower.strip_suffix(".jpeg"))
        .or_else(|| lower.strip_suffix(".jfif"))
        .or_else(|| lower.strip_suffix(".png"))
        .or_else(|| lower.strip_suffix(".bmp"))
        .or_else(|| lower.strip_suffix(".tga"))
        .or_else(|| lower.strip_suffix(".gif"))
        .unwrap_or(&lower);
    stripped.trim_end_matches('.').to_string()
}

/// Extension preference for external texture directories (lower is preferred).
/// Returns `None` for unsupported/non-image files (e.g. `.dds`, `.db`, `.milk`).
fn extension_priority(ext_lower: &str) -> Option<u8> {
    match ext_lower {
        "png" => Some(0),
        "jpg" | "jpeg" | "jfif" => Some(1),
        "bmp" => Some(2),
        "tga" => Some(3),
        "gif" => Some(4),
        _ => None,
    }
}

fn index_directory(dir: &Path) -> DirIndex {
    let mut index: DirIndex = HashMap::new();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return index;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            continue;
        };
        let Some(prio) = extension_priority(&ext.to_lowercase()) else {
            continue;
        };
        let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let key = normalize_key(fname);
        if key.is_empty() {
            continue;
        }
        match index.get(&key) {
            Some((existing_prio, _)) if *existing_prio <= prio => {}
            _ => {
                index.insert(key, (prio, path));
            }
        }
    }
    index
}

fn lookup_in_dir(dir: &Path, norm_key: &str) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    let mut cache = EXTERNAL_DIR_INDEX.lock().unwrap_or_else(|e| e.into_inner());
    let idx = cache
        .entry(dir.to_path_buf())
        .or_insert_with(|| index_directory(dir));
    idx.get(norm_key).map(|(_, p)| p.clone())
}

/// Resolve an external MilkDrop texture file on disk for `name`, searching in
/// standard MilkDrop2/projectM order:
/// 1. `<preset_dir>` (next to the `.milk` file)
/// 2. `<preset_dir>/textures`
/// 3. `<preset_dir>/../textures`
/// 4. `<preset_dir>/../../textures` (covers nested subfolders like `presets/Subfolder/*.milk`)
pub fn resolve_external_texture_path(name: &str, preset_dir: &Path) -> Option<PathBuf> {
    let key = normalize_key(name);
    if key.is_empty() {
        return None;
    }
    let mut candidates = Vec::with_capacity(4);
    candidates.push(preset_dir.to_path_buf());
    candidates.push(preset_dir.join("textures"));
    if let Some(parent) = preset_dir.parent() {
        candidates.push(parent.join("textures"));
        if let Some(grandparent) = parent.parent() {
            candidates.push(grandparent.join("textures"));
        }
    }
    for dir in candidates {
        if let Some(path) = lookup_in_dir(&dir, &key) {
            return Some(path);
        }
    }
    None
}

fn decode_and_cap_rgba(img: image::DynamicImage, max_dim: Option<u32>) -> (u32, u32, Vec<u8>) {
    let img = match max_dim {
        Some(limit) if img.width() > limit || img.height() > limit => {
            img.resize(limit, limit, image::imageops::FilterType::Triangle)
        }
        _ => img,
    };
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    (w, h, rgba.into_raw())
}

fn decode_external_file(path: &Path, max_dim: u32) -> Option<(u32, u32, Vec<u8>)> {
    let bytes = std::fs::read(path).ok()?;
    // Try magic-byte detection first (handles `.jfif` and misnamed files),
    // falling back to extension-based `image::open` (required for headerless `.tga`).
    let img = image::load_from_memory(&bytes)
        .or_else(|_| image::open(path))
        .ok()?;
    Some(decode_and_cap_rgba(img, Some(max_dim)))
}

enum ResolvedSource {
    Builtin { key: String, bytes: &'static [u8] },
    External { key: String, path: PathBuf },
    FallbackPviz,
}

fn resolve_source(name: &str, preset_dir: Option<&Path>) -> ResolvedSource {
    let norm = normalize_key(name);
    if let Some(&bytes) = TEXTURE_DATA.get(&norm) {
        return ResolvedSource::Builtin {
            key: format!("builtin:{norm}"),
            bytes,
        };
    }
    if let Some(dir) = preset_dir
        && let Some(path) = resolve_external_texture_path(name, dir)
    {
        return ResolvedSource::External {
            key: format!("ext:{}", path.display()),
            path,
        };
    }
    ResolvedSource::FallbackPviz
}

/// Bounded-LRU registry of MilkDrop textures loaded as GPU textures (built-in
/// embedded pack first, then external disk textures, then embedded `pviz.jpg`
/// fallback).
pub struct TextureRegistry {
    textures: HashMap<String, (wgpu::Texture, wgpu::TextureView)>,
    lru_order: VecDeque<String>,
    pending_uploads: HashMap<String, (u32, u32, Vec<u8>)>,
    uploaded: HashSet<String>,
    max_entries: usize,
    max_external_dim: u32,
}

impl Default for TextureRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl TextureRegistry {
    pub fn new() -> Self {
        Self::with_limits(MAX_CACHED_TEXTURES, MAX_EXTERNAL_TEXTURE_DIM)
    }

    pub fn with_limits(max_entries: usize, max_external_dim: u32) -> Self {
        Self {
            textures: HashMap::new(),
            lru_order: VecDeque::new(),
            pending_uploads: HashMap::new(),
            uploaded: HashSet::new(),
            max_entries: max_entries.max(1),
            max_external_dim: max_external_dim.max(1),
        }
    }

    fn touch_lru(&mut self, key: &str) {
        if let Some(pos) = self.lru_order.iter().position(|k| k == key) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_back(key.to_string());
    }

    fn insert_allocated(
        &mut self,
        key: String,
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        pending: Option<(u32, u32, Vec<u8>)>,
    ) {
        self.textures.insert(key.clone(), (texture, view));
        if let Some(pixels) = pending {
            self.pending_uploads.insert(key.clone(), pixels);
        } else {
            self.uploaded.insert(key.clone());
        }
        self.touch_lru(&key);
        while self.textures.len() > self.max_entries {
            if let Some(evicted) = self.lru_order.pop_front() {
                self.textures.remove(&evicted);
                self.pending_uploads.remove(&evicted);
                self.uploaded.remove(&evicted);
            } else {
                break;
            }
        }
    }

    fn allocate_from_rgba(
        &mut self,
        cache_key: String,
        label: &str,
        w: u32,
        h: u32,
        rgba: Vec<u8>,
        device: &wgpu::Device,
    ) -> (String, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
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
        self.insert_allocated(cache_key.clone(), texture, view, Some((w, h, rgba)));
        (cache_key, result)
    }

    /// Resolve `name` (built-in → external disk → embedded `pviz.jpg` fallback),
    /// allocate its GPU texture on cache miss (decoding + resizing once), and
    /// return `(cache_key, view)`. Call [`Self::upload_pending_by_key`] on the
    /// first `update()` that owns a `wgpu::Queue` to upload the pixels.
    pub fn allocate_or_get(
        &mut self,
        name: &str,
        preset_dir: Option<&Path>,
        device: &wgpu::Device,
    ) -> Option<(String, wgpu::TextureView)> {
        let resolved = resolve_source(name, preset_dir);
        match resolved {
            ResolvedSource::Builtin { key, bytes } => {
                if let Some((_, view)) = self.textures.get(&key) {
                    let v = view.clone();
                    self.touch_lru(&key);
                    return Some((key, v));
                }
                let img = image::load_from_memory(bytes).ok()?;
                let (w, h, rgba) = decode_and_cap_rgba(img, None);
                Some(self.allocate_from_rgba(key, name, w, h, rgba, device))
            }
            ResolvedSource::External { key, path } => {
                if let Some((_, view)) = self.textures.get(&key) {
                    let v = view.clone();
                    self.touch_lru(&key);
                    return Some((key, v));
                }
                if let Some((w, h, rgba)) = decode_external_file(&path, self.max_external_dim) {
                    return Some(self.allocate_from_rgba(key, name, w, h, rgba, device));
                }
                tracing::warn!(
                    "Failed to decode external MilkDrop texture '{}' from {}; falling back to pviz placeholder",
                    name,
                    path.display()
                );
                self.allocate_or_get_pviz_fallback(device)
            }
            ResolvedSource::FallbackPviz => {
                tracing::debug!(
                    "MilkDrop texture '{}' not found in built-in pack or disk; using pviz placeholder",
                    name
                );
                self.allocate_or_get_pviz_fallback(device)
            }
        }
    }

    fn allocate_or_get_pviz_fallback(
        &mut self,
        device: &wgpu::Device,
    ) -> Option<(String, wgpu::TextureView)> {
        if let Some((_, view)) = self.textures.get(FALLBACK_PVIZ_KEY) {
            let v = view.clone();
            self.touch_lru(FALLBACK_PVIZ_KEY);
            return Some((FALLBACK_PVIZ_KEY.to_string(), v));
        }
        let img = image::load_from_memory(crate::vis::isf_texture::PVIZ_JPG).ok()?;
        let (w, h, rgba) = decode_and_cap_rgba(img, Some(self.max_external_dim));
        Some(self.allocate_from_rgba(
            FALLBACK_PVIZ_KEY.to_string(),
            "pviz MilkDrop Fallback Texture",
            w,
            h,
            rgba,
            device,
        ))
    }

    /// Upload pending decoded pixels for `cache_key` into its GPU texture.
    pub fn upload_pending_by_key(&mut self, cache_key: &str, queue: &wgpu::Queue) -> bool {
        if self.uploaded.contains(cache_key) {
            return true;
        }
        let Some((w, h, rgba)) = self.pending_uploads.remove(cache_key) else {
            return false;
        };
        let Some((texture, _)) = self.textures.get(cache_key) else {
            return false;
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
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
        self.uploaded.insert(cache_key.to_string());
        true
    }

    /// Process-global device-keyed shared allocation (used by `MilkDropEffect`).
    pub fn allocate_or_get_shared(
        device: &wgpu::Device,
        name: &str,
        preset_dir: Option<&Path>,
    ) -> Option<(String, wgpu::TextureView)> {
        let mut guard = SHARED_TEXPACK_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let needs_reset = !matches!(guard.as_ref(), Some((dev, _)) if dev == device);
        if needs_reset {
            *guard = Some((device.clone(), TextureRegistry::new()));
        }
        guard
            .as_mut()
            .and_then(|(_, reg)| reg.allocate_or_get(name, preset_dir, device))
    }

    /// Upload pending pixels from the process-global shared cache.
    pub fn upload_pending_shared(cache_key: &str, queue: &wgpu::Queue) -> bool {
        let mut guard = SHARED_TEXPACK_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard
            .as_mut()
            .map(|(_, reg)| reg.upload_pending_by_key(cache_key, queue))
            .unwrap_or(false)
    }

    /// Clear process-global GPU texture cache and external directory indexes.
    pub fn clear_static_cache() {
        *SHARED_TEXPACK_REGISTRY
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        EXTERNAL_DIR_INDEX
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Number of currently cached GPU textures in this registry instance.
    pub fn cached_len(&self) -> usize {
        self.textures.len()
    }

    /// Ensure a built-in texture is loaded immediately. Returns the view if available.
    pub fn ensure_loaded(
        &mut self,
        name: &str,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Option<wgpu::TextureView> {
        let key = normalize_key(name);

        if let Some((_, view)) = self.textures.get(&key) {
            let v = view.clone();
            self.touch_lru(&key);
            return Some(v);
        }

        let data = TEXTURE_DATA.get(&key)?;

        let img = image::load_from_memory(data).ok()?;
        let (w, h, rgba) = decode_and_cap_rgba(img, None);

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
            &rgba,
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let result = view.clone();
        self.insert_allocated(key, texture, view, None);
        Some(result)
    }

    /// Returns the view of an already-loaded texture, if it exists.
    pub fn ensure_loaded_view_only(&self, name: &str) -> Option<wgpu::TextureView> {
        let key = normalize_key(name);
        self.textures.get(&key).map(|(_, v)| v.clone())
    }

    /// Allocate a GPU texture for a built-in texpack name without uploading pixels yet.
    pub fn create_empty_texpack_texture(
        &mut self,
        name: &str,
        device: &wgpu::Device,
    ) -> Option<wgpu::TextureView> {
        let key = normalize_key(name);

        if let Some((_, view)) = self.textures.get(&key) {
            let v = view.clone();
            self.touch_lru(&key);
            return Some(v);
        }

        let data = TEXTURE_DATA.get(&key)?;
        let img = image::load_from_memory(data).ok()?;
        let (w, h, rgba) = decode_and_cap_rgba(img, None);
        let (_, view) = self.allocate_from_rgba(key, name, w, h, rgba, device);
        Some(view)
    }

    /// Upload pending pixels for a built-in texpack texture created via
    /// [`Self::create_empty_texpack_texture`].
    pub fn upload_pending_texpack_texture(&mut self, name: &str, queue: &wgpu::Queue) -> bool {
        let key = normalize_key(name);
        self.upload_pending_by_key(&key, queue)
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

    fn unique_temp_dir(label: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "gviz_texreg_{label}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&base).unwrap();
        base
    }

    fn write_tiny_image(path: &Path, w: u32, h: u32) {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jpg") || e.eq_ignore_ascii_case("jpeg"))
        {
            let img = image::RgbImage::from_pixel(w, h, image::Rgb([200, 100, 50]));
            img.save(path).unwrap();
        } else {
            let img = image::RgbaImage::from_pixel(w, h, image::Rgba([200, 100, 50, 255]));
            img.save(path).unwrap();
        }
    }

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
        assert_eq!(normalize_key("retro.tga"), "retro");
        assert_eq!(normalize_key("tile.BMP"), "tile");
        assert_eq!(normalize_key("anim.gif"), "anim");
        assert!(TextureRegistry::new().contains("OIchess1"));
    }

    #[test]
    fn test_external_lookup_order_case_insensitive_and_nested() {
        TextureRegistry::clear_static_cache();
        let root = unique_temp_dir("lookup");
        let presets = root.join("presets");
        let nested = presets.join("Subfolder");
        let textures = root.join("textures");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::create_dir_all(&textures).unwrap();

        // Next to shader wins over ../textures
        let local_tex = presets.join("NextToShader.PNG");
        let parent_tex_same = textures.join("nexttoshader.jpg");
        let parent_only = textures.join("Coalpano.png");
        let parent_dds = textures.join("Coalpano.dds");
        write_tiny_image(&local_tex, 4, 4);
        write_tiny_image(&parent_tex_same, 4, 4);
        write_tiny_image(&parent_only, 4, 4);
        std::fs::write(&parent_dds, b"DDS ").unwrap();

        // Next to shader wins
        assert_eq!(
            resolve_external_texture_path("nexttoshader", &presets),
            Some(local_tex.clone())
        );
        // ../textures resolves case-insensitively and prefers .png over .dds
        assert_eq!(
            resolve_external_texture_path("coalpano", &presets),
            Some(parent_only.clone())
        );
        // ../../textures resolves for nested subfolders like presets/NoWavesNoShapes/
        assert_eq!(
            resolve_external_texture_path("COALPANO", &nested),
            Some(parent_only.clone())
        );
        // Missing returns None
        assert_eq!(
            resolve_external_texture_path("does_not_exist_xyz", &presets),
            None
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_builtin_checked_before_external() {
        TextureRegistry::clear_static_cache();
        let root = unique_temp_dir("builtin_first");
        let fake_clouds = root.join("clouds.png");
        write_tiny_image(&fake_clouds, 4, 4);

        match resolve_source("clouds", Some(&root)) {
            ResolvedSource::Builtin { key, .. } => assert_eq!(key, "builtin:clouds"),
            _ => panic!("Built-in texture must take precedence over external disk file"),
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_missing_texture_resolves_to_pviz_fallback() {
        TextureRegistry::clear_static_cache();
        let root = unique_temp_dir("fallback");
        assert!(matches!(
            resolve_source("totally_missing_tex_999", Some(&root)),
            ResolvedSource::FallbackPviz
        ));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_external_downscale_preserves_aspect_and_caps_dimension() {
        let img = image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            1024,
            512,
            image::Rgba([10, 20, 30, 255]),
        ));
        let (w, h, raw) = decode_and_cap_rgba(img, Some(MAX_EXTERNAL_TEXTURE_DIM));
        assert_eq!(w, 512);
        assert_eq!(h, 256);
        assert_eq!(raw.len(), (w * h * 4) as usize);
    }

    #[test]
    fn test_decode_bmp_tga_gif_formats() {
        let root = unique_temp_dir("formats");
        let img = image::RgbaImage::from_pixel(8, 8, image::Rgba([12, 34, 56, 255]));
        for ext in ["bmp", "tga", "gif"] {
            let p = root.join(format!("sample.{ext}"));
            img.save(&p).unwrap();
            let decoded = decode_external_file(&p, MAX_EXTERNAL_TEXTURE_DIM);
            assert!(decoded.is_some(), "should decode .{ext}");
            let (w, h, _) = decoded.unwrap();
            assert_eq!((w, h), (8, 8));
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_lru_eviction_and_hybrid_gpu_upload() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: wgpu::MemoryBudgetThresholds::default(),
            backend_options: wgpu::BackendOptions::default(),
            display: None,
        });
        let Ok(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        else {
            return;
        };
        let Ok((device, queue)) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };

        TextureRegistry::clear_static_cache();
        let root = unique_temp_dir("gpu_lru");
        let ext_tex = root.join("custom_ext.png");
        write_tiny_image(&ext_tex, 64, 32);

        let mut reg = TextureRegistry::with_limits(2, MAX_EXTERNAL_TEXTURE_DIM);

        // 1. Built-in texture allocates + uploads
        let (k1, _) = reg
            .allocate_or_get("clouds", Some(&root), &device)
            .expect("built-in clouds");
        assert_eq!(k1, "builtin:clouds");
        assert!(reg.upload_pending_by_key(&k1, &queue));
        assert_eq!(reg.cached_len(), 1);

        // 2. External texture on disk allocates + uploads
        let (k2, _) = reg
            .allocate_or_get("custom_ext", Some(&root), &device)
            .expect("external custom_ext");
        assert!(k2.starts_with("ext:"));
        assert!(reg.upload_pending_by_key(&k2, &queue));
        assert_eq!(reg.cached_len(), 2);

        // 3. Missing texture falls back to pviz.jpg and triggers LRU eviction (cap = 2)
        let (k3, _) = reg
            .allocate_or_get("missing_anywhere_xyz", Some(&root), &device)
            .expect("fallback pviz");
        assert_eq!(k3, FALLBACK_PVIZ_KEY);
        assert!(reg.upload_pending_by_key(&k3, &queue));
        assert_eq!(reg.cached_len(), 2, "LRU cache must stay bounded at cap 2");
        assert!(
            !reg.textures.contains_key(&k1),
            "oldest entry (clouds) must be evicted"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
