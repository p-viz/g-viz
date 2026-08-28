use super::effect_trait::VisualEffect;
use crate::engine::state::TransientState;
use crate::renderer::RenderConfig;
use crate::shaders::{
    Diagnostic, ShaderFormat, ShaderSource, load_shader_as_effect, read_shader_source,
};
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

fn lock_safe<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Upper bound on the number of compiled effects cached in the LRU, chosen so
/// their total GPU footprint stays well within typical VRAM. Keeping 5 cached
/// effects (-1 previous, 0 current, +1..+3 upcoming prefetch) provides smooth
/// transitions and fast manual navigation while minimizing GPU memory footprint.
const MAX_CACHED_EFFECTS: usize = 5;

#[derive(Clone, Debug, PartialEq)]
pub enum PresetSource {
    BuiltInEqualiser,
    BuiltInSpectrogram,
    BuiltInGlitch,
    File(PathBuf, ShaderFormat),
}

#[derive(Clone, Debug)]
pub struct PresetMetadata {
    pub name: String,
    pub source: PresetSource,
    pub diagnostic: Option<Diagnostic>,
    pub shader_source: Option<ShaderSource>,
}

pub struct EffectRegistry {
    pub presets: Vec<PresetMetadata>,
    pub cache: VecDeque<(String, Box<dyn VisualEffect>)>,
    pub active: usize,
    pub in_flight: Arc<Mutex<HashSet<String>>>,
    dev_mode: bool,
    last_preset_skipped_reason: Option<String>,
    /// g-viz divergence (upstream-worthy): warn once per distinct skip
    /// reason — `get_or_compile_effect` is probed several times per frame.
    warned_skip_keys: HashSet<String>,
}

impl Default for EffectRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl EffectRegistry {
    pub fn new() -> Self {
        Self {
            presets: Vec::new(),
            cache: VecDeque::new(),
            active: 0,
            in_flight: Arc::new(Mutex::new(HashSet::new())),
            dev_mode: false,
            last_preset_skipped_reason: None,
            warned_skip_keys: HashSet::new(),
        }
    }

    pub fn register_builtin(&mut self, name: &str, source: PresetSource) {
        self.presets.push(PresetMetadata {
            name: name.to_string(),
            source,
            diagnostic: None,
            shader_source: None,
        });
    }

    pub fn register_external(
        &mut self,
        name: String,
        path: PathBuf,
        format: ShaderFormat,
        diagnostic: Option<Diagnostic>,
    ) {
        self.presets.push(PresetMetadata {
            name,
            source: PresetSource::File(path, format),
            diagnostic,
            shader_source: None,
        });
    }

    // Maintained for backward compatibility in tests or manual registration
    pub fn register(&mut self, effect: Box<dyn VisualEffect>) {
        let name = effect.name().to_string();
        // Since we are registering a pre-compiled effect, we add it to presets as a built-in placeholder
        // and insert it directly into the cache.
        let source = if name == "Equaliser Bars" {
            PresetSource::BuiltInEqualiser
        } else if name == "Spectrogram" {
            PresetSource::BuiltInSpectrogram
        } else if name == "decrunching" {
            PresetSource::BuiltInGlitch
        } else {
            PresetSource::BuiltInEqualiser // fallback
        };
        self.presets.push(PresetMetadata {
            name: name.clone(),
            source,
            diagnostic: None,
            shader_source: None,
        });
        self.cache.push_back((name, effect));
        if self.cache.len() > self.cache_capacity() {
            self.cache.pop_front();
        }
    }

    pub fn len(&self) -> usize {
        self.presets.len()
    }

    pub fn active_index(&self) -> usize {
        self.active
    }

    pub fn active_name(&self) -> &str {
        if self.presets.is_empty() {
            ""
        } else {
            &self.presets[self.active % self.presets.len()].name
        }
    }

    pub fn active_shader_type(&self) -> &str {
        if self.presets.is_empty() {
            "Preset"
        } else {
            self.shader_type_at(self.active)
        }
    }

    pub fn shader_type_at(&self, index: usize) -> &str {
        if self.presets.is_empty() {
            return "Preset";
        }
        let idx = index % self.presets.len();
        let preset = &self.presets[idx];

        if let Some((_, effect)) = self.cache.iter().find(|(n, _)| n == &preset.name) {
            let t = effect.shader_type();
            if !t.is_empty() && t != "Preset" {
                return t;
            }
        }

        match &preset.source {
            PresetSource::BuiltInEqualiser
            | PresetSource::BuiltInSpectrogram
            | PresetSource::BuiltInGlitch => "Preset",
            PresetSource::File(path, format) => {
                if let Some(ref ss) = preset.shader_source {
                    if ss.isf_metadata.is_some() {
                        return "ISF";
                    }
                    if ss.shadertoy_metadata.is_some() {
                        return "ShaderToy";
                    }
                    match ss.format {
                        ShaderFormat::MilkDrop => return "MilkDrop",
                        ShaderFormat::Wgsl => return "WGSL",
                        ShaderFormat::GlslShaderToy => return "ShaderToy",
                        ShaderFormat::GlslGeneric => return "ISF",
                        _ => {}
                    }
                }

                match format {
                    ShaderFormat::MilkDrop => "MilkDrop",
                    ShaderFormat::Wgsl => "WGSL",
                    ShaderFormat::GlslGeneric => "ISF",
                    ShaderFormat::GlslShaderToy => "ShaderToy",
                    _ => {
                        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                        match ext {
                            "milk" => "MilkDrop",
                            "wgsl" => "WGSL",
                            "json" => "ShaderToy",
                            "fs" => "ISF",
                            _ => "Preset",
                        }
                    }
                }
            }
        }
    }

    pub fn activate(&mut self, index: usize) {
        if !self.presets.is_empty() {
            self.active = index % self.presets.len();
        }
    }

    pub fn get_or_compile_effect(
        &mut self,
        index: usize,
        device: &wgpu::Device,
        config: &RenderConfig,
    ) -> Result<&mut Box<dyn VisualEffect>, String> {
        if self.presets.is_empty() {
            return Err("No presets registered".to_string());
        }
        let idx = index % self.presets.len();

        // Check cache
        if let Some(pos) = self
            .cache
            .iter()
            .position(|(n, _)| n == &self.presets[idx].name)
        {
            // Move to end (MRU)
            let item = self
                .cache
                .remove(pos)
                .expect("cache item should exist at position");
            self.cache.push_back(item);
            return Ok(&mut self
                .cache
                .back_mut()
                .expect("cache: non-empty — just inserted")
                .1);
        }

        let name = self.presets[idx].name.clone();

        // Compile on-demand
        let source = self.presets[idx].source.clone();
        let effect: Box<dyn VisualEffect> = match &source {
            PresetSource::BuiltInEqualiser => {
                let mut eq = crate::vis::equaliser_bars::EqualiserBarsEffect::new();
                eq.init(device, config);
                Box::new(eq)
            }
            PresetSource::BuiltInSpectrogram => {
                let mut spec = crate::vis::spectrogram::SpectrogramEffect::new();
                spec.init(device, config);
                Box::new(spec)
            }
            PresetSource::BuiltInGlitch => {
                let mut glitch = crate::vis::glitch::GlitchCutEffect::new();
                glitch.init(device, config);
                Box::new(glitch)
            }
            PresetSource::File(path, _format) => {
                // Ensure shader_source is loaded and update name from it
                if self.presets[idx].shader_source.is_none() {
                    let src = read_shader_source(path)
                        .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
                    self.presets[idx].shader_source = Some(src);
                }
                if let Some(ref src) = self.presets[idx].shader_source
                    && !src.name.is_empty()
                    && src.name != name
                {
                    self.presets[idx].name = src.name.clone();
                }
                let effect_name = self.presets[idx].name.clone();
                // Drop the shared borrow to self.presets[idx].shader_source
                let shader_source = self.presets[idx]
                    .shader_source
                    .as_mut()
                    .expect("shader_source present after ensuring it");
                match load_shader_as_effect(shader_source, device, config) {
                    Ok(effect) => Box::new(effect),
                    Err(e) => {
                        let msg =
                            format!("Failed to compile dynamic effect '{}': {}", effect_name, e);
                        self.report_preset_skipped(format!("{}: {}", effect_name, e));
                        return Err(msg);
                    }
                }
            }
        };

        let final_name = self.presets[idx].name.clone();

        // Successful compile: allow a future failure of the same preset to
        // warn again.
        self.warned_skip_keys
            .retain(|k| !k.starts_with(&format!("{final_name}: ")));

        // Insert into cache
        self.cache.push_back((final_name.clone(), effect));
        if self.cache.len() > self.cache_capacity() {
            self.cache.pop_front();
        }

        Ok(&mut self
            .cache
            .back_mut()
            .expect("cache: non-empty — just inserted")
            .1)
    }

    pub fn trigger_prefetch(
        self_arc: Arc<Mutex<Option<Self>>>,
        target_index: usize,
        device: Arc<wgpu::Device>,
        config: RenderConfig,
        state: Option<Arc<Mutex<TransientState>>>,
    ) {
        // 1. Lock registry to check cache, in-flight status, and get cached shader_source
        let (name, source, shader_source) = {
            let mut guard = lock_safe(&self_arc);
            if let Some(registry) = guard.as_mut() {
                if registry.presets.is_empty() {
                    return;
                }
                let idx = target_index % registry.presets.len();
                let name = registry.presets[idx].name.clone();

                // Check cache
                if registry.cache.iter().any(|(n, _)| n == &name) {
                    return;
                }

                // Check in-flight
                let mut in_flight_guard = lock_safe(&registry.in_flight);
                if in_flight_guard.contains(&name) {
                    return;
                }

                // Mark as in-flight
                in_flight_guard.insert(name.clone());
                (
                    name,
                    registry.presets[idx].source.clone(),
                    registry.presets[idx].shader_source.clone(),
                )
            } else {
                return;
            }
        };

        // 2. Spawn thread to compile the preset in background
        let self_arc_clone = Arc::clone(&self_arc);
        std::thread::Builder::new()
            .name(format!("prefetch-{}", name))
            .stack_size(4 * 1024 * 1024)
            .spawn(move || {
                let prefetch_path = if let PresetSource::File(p, _) = &source {
                    Some(p.clone())
                } else {
                    None
                };
                let effect_res: Result<(Box<dyn VisualEffect>, Option<ShaderSource>), String> =
                    match &source {
                        PresetSource::BuiltInEqualiser => {
                            let mut eq = crate::vis::equaliser_bars::EqualiserBarsEffect::new();
                            eq.init(&device, &config);
                            Ok((Box::new(eq), None))
                        }
                        PresetSource::BuiltInSpectrogram => {
                            let mut spec = crate::vis::spectrogram::SpectrogramEffect::new();
                            spec.init(&device, &config);
                            Ok((Box::new(spec), None))
                        }
                        PresetSource::BuiltInGlitch => {
                            let mut glitch = crate::vis::glitch::GlitchCutEffect::new();
                            glitch.init(&device, &config);
                            Ok((Box::new(glitch), None))
                        }
                        PresetSource::File(path, _format) => {
                            let read_res = match shader_source {
                                Some(s) => Ok(s),
                                None => read_shader_source(path)
                                    .map_err(|e| format!("Prefetch read error: {}", e)),
                            };
                            match read_res {
                                Ok(mut src) => {
                                    match load_shader_as_effect(&mut src, &device, &config) {
                                        Ok(dynamic_effect) => {
                                            Ok((Box::new(dynamic_effect), Some(src)))
                                        }
                                        Err(e) => Err(format!("Prefetch compile error: {}", e)),
                                    }
                                }
                                Err(e) => Err(e),
                            }
                        }
                    };

                // Insert into cache and remove from in-flight
                let mut guard = lock_safe(&self_arc_clone);
                if let Some(registry) = guard.as_mut() {
                    lock_safe(&registry.in_flight).remove(&name);

                    if let Ok((effect, updated_src)) = effect_res {
                        // Store the loaded/transpiled shader source back in the metadata
                        if let Some(idx) = registry.find_by_name(&name) {
                            if let Some(ref new_src) = updated_src {
                                let should_update = match registry.presets[idx].shader_source {
                                    None => true,
                                    Some(ref old_src) => old_src.hash == new_src.hash,
                                };
                                if should_update {
                                    // Update preset name from shader source (JSON name field may differ from file stem)
                                    if !new_src.name.is_empty() && new_src.name != name {
                                        let old_name = registry.presets[idx].name.clone();
                                        registry.presets[idx].name = new_src.name.clone();
                                        tracing::info!(
                                            "Prefetch: renamed preset from '{}' to '{}'",
                                            old_name,
                                            new_src.name
                                        );
                                    }
                                    registry.presets[idx].shader_source = updated_src;
                                }
                            }

                            let cache_name = registry.presets[idx].name.clone();

                            // Ensure it wasn't compiled by another thread/path in the meantime
                            if !registry.cache.iter().any(|(n, _)| n == &cache_name) {
                                registry.cache.push_back((cache_name.clone(), effect));
                                if registry.cache.len() > registry.cache_capacity() {
                                    registry.cache.pop_front();
                                }
                                tracing::info!("Prefetched and cached preset: {}", cache_name);
                            }
                        }
                    } else if let Err(e) = effect_res {
                        tracing::debug!("Prefetch compilation failed for '{}': {}", name, e);
                        let ctx = if let Some(p) = prefetch_path.as_ref() {
                            crate::shaders::ShaderErrorContext::for_file(
                                crate::shaders::ShaderStage::Registry,
                                p.display().to_string(),
                            )
                        } else {
                            crate::shaders::ShaderErrorContext::stage(
                                crate::shaders::ShaderStage::Registry,
                            )
                        };
                        crate::shaders::log_shader_error_with(&name, &e, Some(&ctx));
                        if let Some(ref state_arc) = state
                            && let Ok(mut s) = state_arc.lock()
                        {
                            s.last_hot_reload_error = Some(e.clone());
                            s.hot_reload_error_frames_remaining = 120;
                        }
                    }
                }
            })
            .unwrap();
    }

    pub fn init_all(&mut self, _device: &wgpu::Device, _config: &RenderConfig) {
        // Clearing the cache forces on-demand recompilation under the new configuration/resolution
        self.cache.clear();
    }

    pub fn find_by_name(&self, name: &str) -> Option<usize> {
        self.presets.iter().position(|p| p.name == name)
    }

    pub fn is_cached(&self, index: usize) -> bool {
        if self.presets.is_empty() {
            return false;
        }
        let idx = index % self.presets.len();
        let name = &self.presets[idx].name;
        self.cache.iter().any(|(n, _)| n == name)
    }

    pub fn is_in_flight(&self, index: usize) -> bool {
        if self.presets.is_empty() {
            return false;
        }
        let idx = index % self.presets.len();
        let name = &self.presets[idx].name;
        lock_safe(&self.in_flight).contains(name)
    }

    pub fn cache_capacity(&self) -> usize {
        // Bound VRAM: every cached effect owns GPU pipelines, blur/feedback
        // textures and buffers. Keeping up to 5 cached effects (-1 previous,
        // 0 current, +1..+3 upcoming prefetch) provides smooth transitions
        // while minimizing GPU memory footprint.
        self.presets.len().clamp(1, MAX_CACHED_EFFECTS)
    }

    pub fn replace_at(&mut self, index: usize, effect: Box<dyn VisualEffect>) {
        if index < self.presets.len() {
            let name = self.presets[index].name.clone();
            if let Some(pos) = self.cache.iter().position(|(n, _)| n == &name) {
                self.cache.remove(pos).expect("cache: position from iter");
            }
            self.cache.push_back((name, effect));
            if self.cache.len() > self.cache_capacity() {
                self.cache.pop_front();
            }
        }
    }

    pub fn remove_effect(&mut self, name: &str) -> Result<usize, String> {
        let idx = self
            .find_by_name(name)
            .ok_or_else(|| format!("Effect '{}' not found in registry for removal", name))?;

        self.presets.remove(idx);

        if let Some(pos) = self.cache.iter().position(|(n, _)| n == name) {
            self.cache.remove(pos).expect("cache: position from iter");
        }

        if !self.presets.is_empty() {
            self.active %= self.presets.len();
        } else {
            self.active = 0;
        }

        Ok(idx)
    }

    pub fn is_empty(&self) -> bool {
        self.presets.is_empty()
    }

    pub fn set_dev_mode(&mut self, dev_mode: bool) {
        self.dev_mode = dev_mode;
    }

    pub fn report_preset_skipped(&mut self, reason: String) {
        if self.warned_skip_keys.insert(reason.clone()) {
            tracing::warn!("preset skipped: {}", reason);
        }
        if self.dev_mode {
            self.last_preset_skipped_reason = Some(reason);
        }
    }

    pub fn take_preset_skipped_reason(&mut self) -> Option<String> {
        self.last_preset_skipped_reason.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyEffect {
        name: String,
    }

    impl VisualEffect for DummyEffect {
        fn name(&self) -> &str {
            &self.name
        }
        fn init(&mut self, _device: &wgpu::Device, _config: &RenderConfig) {}
        fn update(
            &mut self,
            _queue: &wgpu::Queue,
            _features: &crate::fft::features::AudioFeatures,
            _time: f32,
            _dt: f32,
            _resolution: (u32, u32),
        ) {
        }
        fn render(
            &self,
            _encoder: &mut wgpu::CommandEncoder,
            _target_view: &wgpu::TextureView,
            _intermediate_view: Option<&wgpu::TextureView>,
            _feedback_view: Option<&wgpu::TextureView>,
        ) {
        }
    }

    #[test]
    fn test_registry_lru_eviction() {
        let mut registry = EffectRegistry::new();
        assert_eq!(registry.cache.len(), 0);

        // Register 5 effects
        for i in 1..=5 {
            let name = format!("effect_{}", i);
            registry.register(Box::new(DummyEffect { name }));
        }
        assert_eq!(registry.cache.len(), 5);
        assert_eq!(registry.cache[0].0, "effect_1");

        // Register the 6th effect - should evict the first one
        registry.register(Box::new(DummyEffect {
            name: "effect_6".to_string(),
        }));
        assert_eq!(registry.cache.len(), 5);
        assert_eq!(registry.cache[0].0, "effect_2");
        assert_eq!(registry.cache[4].0, "effect_6");
        assert!(!registry.cache.iter().any(|(name, _)| name == "effect_1"));
    }

    #[test]
    fn test_replace_at_updates_mru() {
        let mut registry = EffectRegistry::new();
        // Register 5 effects
        for i in 1..=5 {
            let name = format!("effect_{}", i);
            registry.register(Box::new(DummyEffect { name }));
        }
        assert_eq!(registry.cache.len(), 5);
        assert_eq!(registry.cache[0].0, "effect_1");

        // Replacing effect_2 should bring it to the MRU position (tail)
        registry.replace_at(
            1,
            Box::new(DummyEffect {
                name: "effect_2".to_string(),
            }),
        );
        assert_eq!(registry.cache.len(), 5);
        assert_eq!(registry.cache[4].0, "effect_2");

        // Now evicting one should evict effect_1, leaving effect_2 alive
        registry.register(Box::new(DummyEffect {
            name: "effect_6".to_string(),
        }));
        assert_eq!(registry.cache.len(), 5);
        assert_eq!(registry.cache[0].0, "effect_3");
        assert!(registry.cache.iter().any(|(name, _)| name == "effect_2"));
        assert!(!registry.cache.iter().any(|(name, _)| name == "effect_1"));
    }

    #[test]
    fn test_remove_effect() {
        let mut registry = EffectRegistry::new();
        registry.register(Box::new(DummyEffect {
            name: "test_effect".to_string(),
        }));
        assert_eq!(registry.cache.len(), 1);
        assert!(registry.cache.iter().any(|(name, _)| name == "test_effect"));

        let remove_res = registry.remove_effect("test_effect");
        assert!(remove_res.is_ok());
        assert_eq!(registry.cache.len(), 0);
        assert!(!registry.cache.iter().any(|(name, _)| name == "test_effect"));
    }

    #[test]
    fn test_dynamic_cache_capacity() {
        let mut registry = EffectRegistry::new();
        // Dynamic capacity scales with presets up to MAX_CACHED_EFFECTS (5)
        for i in 1..=3 {
            registry.register(Box::new(DummyEffect {
                name: format!("effect_{}", i),
            }));
        }
        assert_eq!(registry.cache_capacity(), 3);

        // With 40 presets, capacity is capped at MAX_CACHED_EFFECTS (5)
        for i in 4..=40 {
            registry.register(Box::new(DummyEffect {
                name: format!("effect_{}", i),
            }));
        }
        assert_eq!(registry.cache_capacity(), MAX_CACHED_EFFECTS);

        // Large corpora must be capped so VRAM stays bounded
        for i in 41..=1500 {
            registry.register(Box::new(DummyEffect {
                name: format!("effect_{}", i),
            }));
        }
        assert_eq!(registry.cache_capacity(), MAX_CACHED_EFFECTS);
    }
}
