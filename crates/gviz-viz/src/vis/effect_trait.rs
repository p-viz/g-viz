use crate::fft::features::AudioFeatures;
pub use crate::renderer::RenderConfig;

pub trait VisualEffect: Send {
    fn name(&self) -> &str;
    fn init(&mut self, device: &wgpu::Device, config: &RenderConfig);
    fn update(
        &mut self,
        queue: &wgpu::Queue,
        features: &AudioFeatures,
        time: f32,
        dt: f32,
        resolution: (u32, u32),
    );
    fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        intermediate_view: Option<&wgpu::TextureView>,
        feedback_view: Option<&wgpu::TextureView>,
    );

    /// Bind the audio texture as iChannel0. Default no-op (other effects use dummy textures).
    /// DynamicEffect overrides this to recreate its bind group with the actual audio textures.
    fn bind_audio_texture(
        &mut self,
        _device: &wgpu::Device,
        _audio_view: &wgpu::TextureView,
        _audio_view_isf_fft: &wgpu::TextureView,
        _audio_view_isf_wave: &wgpu::TextureView,
    ) {
    }

    /// Bind the feedback texture (previous frame). Default no-op.
    /// DynamicEffect overrides this to recreate its bind group with the previous frame.
    fn bind_feedback_texture(&mut self, _device: &wgpu::Device, _view: &wgpu::TextureView) {}

    /// Bind audio and feedback textures. Default no-op.
    fn bind_textures(
        &mut self,
        _device: &wgpu::Device,
        _audio_view: &wgpu::TextureView,
        _audio_view_isf_fft: &wgpu::TextureView,
        _audio_view_isf_wave: &wgpu::TextureView,
        _feedback_view: &wgpu::TextureView,
        _intermediate_view: &wgpu::TextureView,
    ) {
    }

    /// Query whether this effect uses a multi-pass pipeline. Default false.
    fn is_multi_pass(&self) -> bool {
        false
    }

    /// Query whether this effect is a MilkDrop effect. Default false.
    fn is_milkdrop(&self) -> bool {
        false
    }

    /// Retrieve the temporal FFT attack and decay coefficients for this effect.
    /// Defaults to `(0.15, 0.15)` for compatibility with MilkDrop's default spec.
    fn get_fft_attack_decay(&self) -> (f32, f32) {
        (0.15, 0.15)
    }

    /// Return the render graph of this effect. Default None.
    fn render_graph(&self) -> Option<&crate::renderer::RenderGraph> {
        None
    }

    /// Render blur chain for MilkDrop effects (blur1/2/3). Default no-op.
    fn render_blurs(&self, _encoder: &mut wgpu::CommandEncoder, _device: &wgpu::Device) {}

    /// One-shot seed of this effect's internal feedback buffer from the
    /// outgoing preset's rendered frame (MilkDrop2/projectM parity on preset
    /// entry without sharing a mutable global framebuffer across crossfades).
    fn seed_feedback_from(
        &self,
        _encoder: &mut wgpu::CommandEncoder,
        _device: &wgpu::Device,
        _source: &wgpu::Texture,
    ) {
    }

    /// Query the shader type label for this effect (e.g. "ISF", "MilkDrop", "ShaderToy", "WGSL", "Preset").
    fn shader_type(&self) -> &'static str {
        "Preset"
    }
}
