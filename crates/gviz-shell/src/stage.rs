//! Seam between the shell frame loop and the visualization stage.
//!
//! The shell owns the window/surface/ImGui lifecycle; the active visualizer
//! is plugged in as a [`Stage`] and receives per-frame update/render/resize
//! calls. Scene rendering happens before the ImGui overlay pass so the
//! visualizer can paint fullscreen content underneath the UI.

/// The visualization stage driving fullscreen scene content.
pub trait Stage {
    /// Advance simulation/analysis state by `delta` seconds.
    fn update(&mut self, delta: f32);

    /// Record scene render passes into `encoder`. `target` is the frame's
    /// swapchain texture (COPY_DST-enabled): stages that composite offscreen
    /// copy their result here. Sizes already match when `resize` was honored.
    ///
    /// Returns `true` when the scene fully covers the target, letting the
    /// overlay pass load instead of clearing to the background color.
    /// Implementations must be infallible here: failures are logged and
    /// reported as "not painted" for this frame.
    fn render_scene(&mut self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::Texture) -> bool;

    /// The surface was resized to `(width, height)` physical pixels.
    fn resize(&mut self, width: u32, height: u32);
}
