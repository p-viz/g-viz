//! Dear ImGui integration helpers: context/theme, SDL3 platform backend,
//! wgpu renderer (port of VSIUI `src/core/imgui_wrapper.*`).
//!
//! The three pieces are kept as separate values (rather than one wrapper
//! struct) because `PendingFrame<'_>` borrows the [`Context`] while the
//! wgpu renderer records draw commands — exactly the split the upstream
//! example uses.

use dear_imgui_rs::{ConfigFlags, Context};
use dear_imgui_sdl3::Sdl3PlatformBackend;
use dear_imgui_wgpu::{FramebufferExtent, WgpuInitInfo, WgpuRenderer};
use sdl3::video::Window;
use thiserror::Error;

/// Errors from UI subsystem setup/teardown.
#[derive(Debug, Error)]
pub enum UiError {
    #[error("imgui sdl3 platform backend: {0}")]
    Platform(String),
    #[error("imgui wgpu renderer: {0}")]
    Renderer(#[from] dear_imgui_wgpu::RendererError),
}

/// Create the ImGui context with the foundation theme and HiDPI scaling
/// applied (parity with `ImGuiContext::Initialize` up to backends).
pub fn create_context(content_scale: f32) -> Context {
    let mut imgui = Context::create();

    // Gamepad navigation (keyboard navigation is disabled so global shortcuts remain responsive).
    {
        let io = imgui.io_mut();
        let mut flags = io.config_flags();
        flags.insert(ConfigFlags::NAV_ENABLE_GAMEPAD);
        io.set_config_flags(flags);
    }

    apply_foundation_theme(&mut imgui, content_scale);
    imgui
}

/// Initialize the SDL3 platform backend.
///
/// # Safety
/// Mirrors the upstream contract: the SDL3 window must outlive the backend
/// (guaranteed by the application's field drop order).
pub unsafe fn init_platform(
    imgui: &mut Context,
    window: &Window,
) -> Result<Sdl3PlatformBackend, UiError> {
    #[allow(unsafe_op_in_unsafe_fn)]
    Sdl3PlatformBackend::init_for_other(imgui, window).map_err(|e| UiError::Platform(e.to_string()))
}

/// Initialize the wgpu renderer backend against an existing context.
pub fn init_renderer(
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    imgui: &mut Context,
) -> Result<WgpuRenderer, UiError> {
    WgpuRenderer::new(WgpuInitInfo::new(device, queue, format), imgui).map_err(Into::into)
}

/// Feed an SDL event into ImGui.
pub fn process_event(
    platform: &mut Sdl3PlatformBackend,
    imgui: &mut Context,
    event: &sdl3::event::Event,
) -> Result<(), UiError> {
    platform
        .process_event(imgui, event)
        .map(|_consumed| ())
        .map_err(|e| UiError::Platform(e.to_string()))
}

/// Begin the ImGui frame and return the UI builder.
pub fn begin_frame<'a>(
    platform: &mut Sdl3PlatformBackend,
    imgui: &'a mut Context,
    delta_secs: f32,
) -> Result<&'a dear_imgui_rs::Ui, UiError> {
    imgui.io_mut().set_delta_time(delta_secs);
    platform
        .new_frame(imgui)
        .map_err(|e| UiError::Platform(e.to_string()))?;
    Ok(imgui.frame())
}

/// Finish the frame and hand draw data to the renderer consumer.
///
/// The returned [`PendingFrame`] borrows only the `Context`; the renderer
/// reference ends here so it can be re-borrowed mutably for recording.
pub fn finish_frame<'c>(
    imgui: &'c mut Context,
    renderer: &WgpuRenderer,
) -> Result<dear_imgui_rs::render::PendingFrame<'c>, UiError> {
    let consumer = renderer.renderer_consumer()?;
    Ok(imgui.render(consumer))
}

/// Record ImGui draw data into an active render pass.
pub fn record_pass(
    renderer: &mut WgpuRenderer,
    pending: dear_imgui_rs::render::PendingFrame<'_>,
    pass: &mut wgpu::RenderPass<'_>,
    extent: FramebufferExtent,
) -> Result<(), UiError> {
    renderer.render(pending, pass, extent)?;
    Ok(())
}

/// Explicit ordered teardown: renderer first, then platform (parity with the
/// C++ reverse-order shutdown); the context drops last in the caller.
pub fn shutdown(
    mut renderer: WgpuRenderer,
    mut platform: Sdl3PlatformBackend,
    imgui: &mut Context,
) -> Result<(), UiError> {
    if let Err(e) = renderer.shutdown(imgui) {
        // Still attempt platform teardown before reporting.
        let _ = platform.shutdown(imgui);
        return Err(e.into());
    }
    platform
        .shutdown(imgui)
        .map_err(|e| UiError::Platform(e.to_string()))
}

/// Port of the C++ "premium visual design" style block:
/// soft geometry, curated dark palette, HiDPI scaling.
fn apply_foundation_theme(imgui: &mut Context, content_scale: f32) {
    let style = imgui.style_mut();

    style.set_window_rounding(8.0);
    style.set_frame_rounding(6.0);
    style.set_popup_rounding(6.0);
    style.set_grab_rounding(6.0);
    style.set_tab_rounding(6.0);
    style.set_window_border_size(1.0);
    style.set_frame_border_size(0.0);
    style.set_window_title_align([0.5, 0.5]);
    style.set_button_text_align([0.5, 0.5]);

    use dear_imgui_rs::StyleColor;
    style.set_color(StyleColor::WindowBg, [0.10, 0.11, 0.13, 0.95]);
    style.set_color(StyleColor::FrameBg, [0.16, 0.18, 0.21, 1.00]);
    style.set_color(StyleColor::FrameBgHovered, [0.23, 0.26, 0.31, 1.00]);
    style.set_color(StyleColor::FrameBgActive, [0.28, 0.32, 0.39, 1.00]);
    style.set_color(StyleColor::TitleBg, [0.13, 0.15, 0.18, 1.00]);
    style.set_color(StyleColor::TitleBgActive, [0.16, 0.18, 0.21, 1.00]);
    // Neon-sunset theme: hot pink / magenta buttons & headers with warm yellow accents
    style.set_color(StyleColor::Button, [0.85, 0.20, 0.52, 1.00]);
    style.set_color(StyleColor::ButtonHovered, [0.95, 0.28, 0.62, 1.00]);
    style.set_color(StyleColor::ButtonActive, [0.75, 0.15, 0.45, 1.00]);
    style.set_color(StyleColor::Header, [0.85, 0.20, 0.52, 0.55]);
    style.set_color(StyleColor::HeaderHovered, [0.85, 0.20, 0.52, 0.80]);
    style.set_color(StyleColor::HeaderActive, [0.85, 0.20, 0.52, 1.00]);
    style.set_color(StyleColor::CheckMark, [1.00, 0.82, 0.20, 1.00]);
    style.set_color(StyleColor::SliderGrab, [0.88, 0.22, 0.55, 1.00]);
    style.set_color(StyleColor::SliderGrabActive, [0.98, 0.32, 0.66, 1.00]);
    style.set_color(StyleColor::PlotHistogram, [1.00, 0.82, 0.20, 1.00]);
    style.set_color(StyleColor::PlotHistogramHovered, [1.00, 0.88, 0.28, 1.00]);

    style.scale_all_sizes(content_scale);
    style.set_font_scale_dpi(content_scale);
}
