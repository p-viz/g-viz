use super::effect_trait::VisualEffect;
use crate::engine::state::TransientState;
use crate::renderer::RenderConfig;
use crate::shaders::{
    Diagnostic, ShaderFormat, ShaderSource, load_shader_as_effect, prepare_shader_source,
    read_shader_source,
};
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, mpsc};

struct PrefetchJob {
    registry: Arc<Mutex<Option<EffectRegistry>>>,
    name: String,
    path: PathBuf,
    shader_source: Option<ShaderSource>,
    device: Arc<wgpu::Device>,
    config: RenderConfig,
    generation: u64,
    gpu_compile: bool,
    state: Option<Arc<Mutex<TransientState>>>,
}

fn prefetch_worker() -> &'static mpsc::Sender<PrefetchJob> {
    static TX: OnceLock<mpsc::Sender<PrefetchJob>> = OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<PrefetchJob>();
        std::thread::Builder::new()
            .name("preset-prefetch".to_string())
            .stack_size(4 * 1024 * 1024)
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    // Skip stale pre-resize jobs or presets already compiled/prepared.
                    let should_skip = {
                        let guard = lock_safe(&job.registry);
                        match guard.as_ref() {
                            Some(registry) => {
                                let already_done = if job.gpu_compile {
                                    registry.cache.iter().any(|(n, _)| n == &job.name)
                                } else {
                                    registry
                                        .find_by_name(&job.name)
                                        .is_some_and(|idx| registry.is_ready_for_switch(idx))
                                };
                                if registry.cache_generation != job.generation || already_done {
                                    lock_safe(&registry.in_flight).remove(&job.name);
                                    true
                                } else {
                                    false
                                }
                            }
                            None => true,
                        }
                    };
                    if should_skip {
                        continue;
                    }

                    // On Vulkan/DX12/Metal (`gpu_compile == true`), run full CPU transpile +
                    // GPU pipeline compile on this background worker so transitions never stall
                    // the render thread. On OpenGL/GLES (`gpu_compile == false`), wgpu-hal guards
                    // a single EGL context with a global mutex (6s timeout) — touching `Device`
                    // from a background thread hitches active frames and can panic on heavy
                    // shaders, so keep background work strictly CPU-only (read + transpile).
                    let compile_res: Result<(Option<Box<dyn VisualEffect>>, ShaderSource), String> =
                        if job.gpu_compile {
                            match job.shader_source {
                                Some(mut src) => {
                                    load_shader_as_effect(&mut src, &job.device, &job.config).map(
                                        |eff| (Some(Box::new(eff) as Box<dyn VisualEffect>), src),
                                    )
                                }
                                None => read_shader_source(&job.path)
                                    .map_err(|e| format!("Prefetch read error: {e}"))
                                    .and_then(|mut src| {
                                        load_shader_as_effect(&mut src, &job.device, &job.config)
                                            .map(|eff| {
                                                (Some(Box::new(eff) as Box<dyn VisualEffect>), src)
                                            })
                                            .map_err(|e| format!("Prefetch compile error: {e}"))
                                    }),
                            }
                        } else {
                            match job.shader_source {
                                Some(mut src) => {
                                    prepare_shader_source(&mut src).map(|()| (None, src))
                                }
                                None => read_shader_source(&job.path)
                                    .map_err(|e| format!("Prefetch read error: {e}"))
                                    .and_then(|mut src| {
                                        prepare_shader_source(&mut src)
                                            .map(|()| (None, src))
                                            .map_err(|e| format!("Prefetch prepare error: {e}"))
                                    }),
                            }
                        };

                    let mut guard = lock_safe(&job.registry);
                    if let Some(registry) = guard.as_mut() {
                        lock_safe(&registry.in_flight).remove(&job.name);
                        match compile_res {
                            Ok((maybe_effect, new_src)) => {
                                if let Some(idx) = registry.find_by_name(&job.name) {
                                    let should_update = match registry.presets[idx].shader_source {
                                        None => true,
                                        Some(ref old_src) => old_src.hash == new_src.hash,
                                    };
                                    if should_update {
                                        if !new_src.name.is_empty() && new_src.name != job.name {
                                            let old_name = registry.presets[idx].name.clone();
                                            registry.presets[idx].name = new_src.name.clone();
                                            tracing::info!(
                                                "Prefetch: renamed preset from '{}' to '{}'",
                                                old_name,
                                                new_src.name
                                            );
                                        }
                                        registry.presets[idx].shader_source = Some(new_src);
                                    }
                                    let cache_name = registry.presets[idx].name.clone();
                                    // Only insert the GPU-compiled effect if no resize invalidated it.
                                    if let Some(effect) = maybe_effect {
                                        if registry.cache_generation == job.generation
                                            && !registry.cache.iter().any(|(n, _)| n == &cache_name)
                                        {
                                            registry.cache.push_back((cache_name.clone(), effect));
                                            registry.evict_lru_preserving_active();
                                            tracing::info!(
                                                "Prefetched and cached preset: {}",
                                                cache_name
                                            );
                                        }
                                    } else {
                                        tracing::info!(
                                            "Prefetched (CPU-only) preset: {}",
                                            cache_name
                                        );
                                    }
                                }
                            }
                            Err(e) => {
                                tracing::debug!(
                                    "Prefetch compilation failed for '{}': {}",
                                    job.name,
                                    e
                                );
                                let ctx = crate::shaders::ShaderErrorContext::for_file(
                                    crate::shaders::ShaderStage::Registry,
                                    job.path.display().to_string(),
                                );
                                crate::shaders::log_shader_error_with(&job.name, &e, Some(&ctx));
                                if let Some(ref state_arc) = job.state
                                    && let Ok(mut s) = state_arc.lock()
                                {
                                    s.last_hot_reload_error = Some(e);
                                    s.hot_reload_error_frames_remaining = 120;
                                }
                            }
                        }
                    }
                }
            })
            .expect("spawn preset-prefetch worker");
        tx
    })
}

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
    BuiltInOscilloscope,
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
    cache_generation: u64,
    background_gpu_compile: bool,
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
            cache_generation: 0,
            background_gpu_compile: true,
            dev_mode: false,
            last_preset_skipped_reason: None,
            warned_skip_keys: HashSet::new(),
        }
    }

    /// Control whether background prefetch compiles GPU pipelines (`true` on
    /// Vulkan/DX12/Metal) or stays CPU-only (`false` on OpenGL/GLES where a
    /// single EGL context mutex is shared across threads).
    pub fn set_background_gpu_compile(&mut self, enabled: bool) {
        self.background_gpu_compile = enabled;
    }

    pub fn background_gpu_compile(&self) -> bool {
        self.background_gpu_compile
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
        } else if name == "Oscilloscope" {
            PresetSource::BuiltInOscilloscope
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
            | PresetSource::BuiltInOscilloscope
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
            PresetSource::BuiltInOscilloscope => {
                let mut scope = crate::vis::oscilloscope::OscilloscopeEffect::new();
                scope.init(device, config);
                Box::new(scope)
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
        // 1. Lock registry to check cache/in-flight status and snapshot job inputs.
        let job = {
            let mut guard = lock_safe(&self_arc);
            if let Some(registry) = guard.as_mut() {
                if registry.presets.is_empty() {
                    return;
                }
                let idx = target_index % registry.presets.len();
                if registry.is_ready_for_switch(idx) {
                    return;
                }
                let PresetSource::File(path, _) = &registry.presets[idx].source else {
                    return;
                };
                let name = registry.presets[idx].name.clone();
                let mut in_flight_guard = lock_safe(&registry.in_flight);
                if in_flight_guard.contains(&name) {
                    return;
                }
                in_flight_guard.insert(name.clone());
                PrefetchJob {
                    registry: Arc::clone(&self_arc),
                    name,
                    path: path.clone(),
                    shader_source: registry.presets[idx].shader_source.clone(),
                    device,
                    config,
                    generation: registry.cache_generation,
                    gpu_compile: registry.background_gpu_compile,
                    state,
                }
            } else {
                return;
            }
        };

        // 2. Enqueue onto the single serialized prefetch worker (CPU + GPU compile).
        let _ = prefetch_worker().send(job);
    }

    /// Evict oldest cached entries beyond capacity while preserving the active preset.
    fn evict_lru_preserving_active(&mut self) {
        let cap = self.cache_capacity();
        let active_name = self.active_name().to_string();
        while self.cache.len() > cap {
            if let Some(pos) = self.cache.iter().position(|(n, _)| n != &active_name) {
                self.cache.remove(pos);
            } else {
                self.cache.pop_front();
            }
        }
    }

    pub fn init_all(&mut self, _device: &wgpu::Device, _config: &RenderConfig) {
        // Clearing the cache forces on-demand recompilation under the new configuration/resolution
        self.cache_generation = self.cache_generation.wrapping_add(1);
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
        let preset = &self.presets[idx];
        self.cache.iter().any(|(n, _)| n == &preset.name)
            || !matches!(preset.source, PresetSource::File(_, _))
    }

    /// True when the background prefetch stage for `index` has completed:
    /// full GPU cache presence on Vulkan/DX12/Metal, or CPU-transpiled WGSL
    /// (or GPU cache) on OpenGL/GLES where GPU pipelines compile on the main thread.
    pub fn is_ready_for_switch(&self, index: usize) -> bool {
        if self.is_cached(index) {
            return true;
        }
        if self.background_gpu_compile || self.presets.is_empty() {
            return false;
        }
        let idx = index % self.presets.len();
        self.presets[idx]
            .shader_source
            .as_ref()
            .is_some_and(|src| src.cached_wgsl.is_some())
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

    #[test]
    fn test_is_ready_for_switch_respects_background_gpu_compile_mode() {
        let mut registry = EffectRegistry::new();
        registry.register_external(
            "file_preset".to_string(),
            PathBuf::from("dummy.glsl"),
            ShaderFormat::GlslShaderToy,
            None,
        );

        assert!(!registry.is_ready_for_switch(0));

        registry.presets[0].shader_source = Some(ShaderSource {
            path: PathBuf::from("dummy.glsl"),
            name: "file_preset".to_string(),
            source: String::new(),
            format: ShaderFormat::GlslShaderToy,
            isf_metadata: None,
            shadertoy_metadata: None,
            hash: 1,
            cached_wgsl: Some("wgsl".to_string()),
            cached_warp_wgsl: None,
            cached_comp_wgsl: None,
            cached_per_pixel_wgsl: None,
            cached_geometry_wgsl: None,
            cached_geometry_state_slots: 0,
            cached_geometry_state_init: Vec::new(),
            cached_geometry_structure_static: true,
            cached_geometry_custom_covered: true,
            cached_per_frame_wgsl: None,
            cached_per_frame_state: Vec::new(),
        });

        assert!(registry.background_gpu_compile());
        assert!(!registry.is_ready_for_switch(0));

        registry.set_background_gpu_compile(false);
        assert!(registry.is_ready_for_switch(0));
    }
}
