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

/// Tri-color ImGui theme palette.
#[derive(Debug, Clone, Copy)]
pub struct ThemePalette {
    pub id: &'static str,
    pub label: &'static str,
    pub window_bg: [f32; 4],
    pub frame_bg: [f32; 4],
    pub frame_bg_hovered: [f32; 4],
    pub frame_bg_active: [f32; 4],
    pub title_bg: [f32; 4],
    pub title_bg_active: [f32; 4],
    /// Primary accent: buttons, active headers, slider grabs.
    pub primary: [f32; 4],
    pub primary_hovered: [f32; 4],
    pub primary_active: [f32; 4],
    /// Secondary accent: checkmarks, progress bars, value readouts.
    pub secondary: [f32; 4],
    pub secondary_hovered: [f32; 4],
    /// Tertiary accent: subtle panel borders, separators, outlines.
    pub tertiary: [f32; 4],
}

/// Curated tri-color ImGui themes selectable in Settings.
pub const THEMES: &[ThemePalette] = &[
    ThemePalette {
        id: "p-viz",
        label: "p-viz",
        window_bg: [0.10, 0.11, 0.13, 0.95],
        frame_bg: [0.16, 0.18, 0.21, 1.00],
        frame_bg_hovered: [0.23, 0.26, 0.31, 1.00],
        frame_bg_active: [0.28, 0.32, 0.39, 1.00],
        title_bg: [0.13, 0.15, 0.18, 1.00],
        title_bg_active: [0.16, 0.18, 0.21, 1.00],
        // Neon Sunset tri-color: #f746d0 (primary), #f7f529 (secondary), #6721ff (tertiary)
        primary: [0.86, 0.22, 0.72, 1.00],
        primary_hovered: [0.969, 0.275, 0.816, 1.00],
        primary_active: [0.70, 0.16, 0.58, 1.00],
        secondary: [0.969, 0.961, 0.161, 1.00],
        secondary_hovered: [1.00, 0.98, 0.35, 1.00],
        tertiary: [0.404, 0.129, 1.000, 0.75],
    },
    ThemePalette {
        id: "catppuccin",
        label: "Catppuccin Mocha",
        window_bg: [0.12, 0.12, 0.18, 0.95],
        frame_bg: [0.19, 0.20, 0.27, 1.00],
        frame_bg_hovered: [0.27, 0.28, 0.35, 1.00],
        frame_bg_active: [0.35, 0.36, 0.44, 1.00],
        title_bg: [0.09, 0.09, 0.15, 1.00],
        title_bg_active: [0.16, 0.16, 0.24, 1.00],
        primary: [0.79, 0.65, 0.97, 1.00],
        primary_hovered: [0.86, 0.74, 1.00, 1.00],
        primary_active: [0.68, 0.53, 0.88, 1.00],
        secondary: [0.98, 0.70, 0.53, 1.00],
        secondary_hovered: [1.00, 0.78, 0.63, 1.00],
        tertiary: [0.58, 0.89, 0.84, 0.55],
    },
    ThemePalette {
        id: "tokyo_night",
        label: "Tokyo Night",
        window_bg: [0.10, 0.11, 0.15, 0.95],
        frame_bg: [0.15, 0.17, 0.24, 1.00],
        frame_bg_hovered: [0.21, 0.24, 0.33, 1.00],
        frame_bg_active: [0.26, 0.30, 0.41, 1.00],
        title_bg: [0.08, 0.09, 0.13, 1.00],
        title_bg_active: [0.13, 0.15, 0.21, 1.00],
        primary: [0.48, 0.64, 0.97, 1.00],
        primary_hovered: [0.58, 0.72, 1.00, 1.00],
        primary_active: [0.38, 0.53, 0.87, 1.00],
        secondary: [0.73, 0.60, 0.97, 1.00],
        secondary_hovered: [0.81, 0.70, 1.00, 1.00],
        tertiary: [0.49, 0.81, 1.00, 0.55],
    },
    ThemePalette {
        id: "nord",
        label: "Nord",
        window_bg: [0.18, 0.20, 0.25, 0.95],
        frame_bg: [0.23, 0.26, 0.32, 1.00],
        frame_bg_hovered: [0.26, 0.30, 0.37, 1.00],
        frame_bg_active: [0.30, 0.34, 0.42, 1.00],
        title_bg: [0.15, 0.17, 0.22, 1.00],
        title_bg_active: [0.21, 0.24, 0.30, 1.00],
        primary: [0.37, 0.51, 0.67, 1.00],
        primary_hovered: [0.45, 0.60, 0.76, 1.00],
        primary_active: [0.30, 0.43, 0.58, 1.00],
        secondary: [0.92, 0.80, 0.55, 1.00],
        secondary_hovered: [0.96, 0.86, 0.64, 1.00],
        tertiary: [0.53, 0.75, 0.82, 0.55],
    },
    ThemePalette {
        id: "gruvbox",
        label: "Gruvbox Dark",
        window_bg: [0.16, 0.16, 0.16, 0.95],
        frame_bg: [0.24, 0.22, 0.21, 1.00],
        frame_bg_hovered: [0.31, 0.29, 0.27, 1.00],
        frame_bg_active: [0.40, 0.36, 0.33, 1.00],
        title_bg: [0.12, 0.12, 0.12, 1.00],
        title_bg_active: [0.20, 0.19, 0.18, 1.00],
        primary: [0.84, 0.36, 0.05, 1.00],
        primary_hovered: [0.94, 0.45, 0.12, 1.00],
        primary_active: [0.72, 0.30, 0.04, 1.00],
        secondary: [0.98, 0.74, 0.18, 1.00],
        secondary_hovered: [1.00, 0.82, 0.30, 1.00],
        tertiary: [0.56, 0.75, 0.49, 0.55],
    },
    ThemePalette {
        id: "amber_crt",
        label: "Amber CRT",
        window_bg: [0.08, 0.06, 0.04, 0.95],
        frame_bg: [0.16, 0.12, 0.07, 1.00],
        frame_bg_hovered: [0.23, 0.17, 0.10, 1.00],
        frame_bg_active: [0.30, 0.22, 0.12, 1.00],
        title_bg: [0.06, 0.05, 0.03, 1.00],
        title_bg_active: [0.13, 0.10, 0.05, 1.00],
        primary: [0.85, 0.51, 0.09, 1.00],
        primary_hovered: [0.95, 0.60, 0.15, 1.00],
        primary_active: [0.72, 0.42, 0.06, 1.00],
        secondary: [1.00, 0.80, 0.28, 1.00],
        secondary_hovered: [1.00, 0.87, 0.42, 1.00],
        tertiary: [0.68, 0.44, 0.14, 0.60],
    },
];

/// Look up a theme palette by ID, falling back to `"p-viz"`.
pub fn theme_by_id(id: &str) -> &'static ThemePalette {
    THEMES
        .iter()
        .find(|t| t.id.eq_ignore_ascii_case(id))
        .unwrap_or(&THEMES[0])
}

/// Apply color palette values from `palette` onto an existing ImGui context
/// (safe to call live at any frame without re-scaling geometry).
pub fn apply_theme_colors(imgui: &mut Context, palette: &ThemePalette) {
    let style = imgui.style_mut();
    use dear_imgui_rs::StyleColor;
    style.set_color(StyleColor::WindowBg, palette.window_bg);
    style.set_color(StyleColor::FrameBg, palette.frame_bg);
    style.set_color(StyleColor::FrameBgHovered, palette.frame_bg_hovered);
    style.set_color(StyleColor::FrameBgActive, palette.frame_bg_active);
    style.set_color(StyleColor::TitleBg, palette.title_bg);
    style.set_color(StyleColor::TitleBgActive, palette.title_bg_active);
    style.set_color(StyleColor::Border, palette.tertiary);
    style.set_color(StyleColor::Separator, palette.tertiary);
    style.set_color(StyleColor::Button, palette.primary);
    style.set_color(StyleColor::ButtonHovered, palette.primary_hovered);
    style.set_color(StyleColor::ButtonActive, palette.primary_active);
    style.set_color(
        StyleColor::Header,
        [
            palette.primary[0],
            palette.primary[1],
            palette.primary[2],
            0.55,
        ],
    );
    style.set_color(
        StyleColor::HeaderHovered,
        [
            palette.primary[0],
            palette.primary[1],
            palette.primary[2],
            0.80,
        ],
    );
    style.set_color(StyleColor::HeaderActive, palette.primary);
    style.set_color(StyleColor::CheckMark, palette.secondary);
    style.set_color(StyleColor::SliderGrab, palette.primary);
    style.set_color(StyleColor::SliderGrabActive, palette.primary_hovered);
    style.set_color(StyleColor::PlotHistogram, palette.secondary);
    style.set_color(StyleColor::PlotHistogramHovered, palette.secondary_hovered);
}

/// Create the ImGui context with the foundation theme and HiDPI scaling
/// applied (parity with `ImGuiContext::Initialize` up to backends).
pub fn create_context(content_scale: f32) -> Context {
    create_context_with_theme(content_scale, "p-viz")
}

/// Create the ImGui context with the named theme and HiDPI scaling applied.
pub fn create_context_with_theme(content_scale: f32, theme_id: &str) -> Context {
    let mut imgui = Context::create();

    // Gamepad navigation (keyboard navigation is disabled so global shortcuts remain responsive).
    {
        let io = imgui.io_mut();
        let mut flags = io.config_flags();
        flags.insert(ConfigFlags::NAV_ENABLE_GAMEPAD);
        io.set_config_flags(flags);
    }

    apply_foundation_theme(&mut imgui, content_scale, theme_by_id(theme_id));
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
fn apply_foundation_theme(imgui: &mut Context, content_scale: f32, palette: &ThemePalette) {
    {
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
    }

    apply_theme_colors(imgui, palette);

    let style = imgui.style_mut();
    style.scale_all_sizes(content_scale);
    style.set_font_scale_dpi(content_scale);
}
