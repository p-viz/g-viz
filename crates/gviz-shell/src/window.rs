//! SDL3 window creation (port of VSIUI `Application::CreateWindow`).

use sdl3::VideoSubsystem;
use sdl3::video::{Window, WindowBuildError};

/// Logical window dimensions before display-scale adjustment.
pub const BASE_WIDTH: u32 = 1280;
pub const BASE_HEIGHT: u32 = 720;

/// Content scale of the primary display, with the C++ fallback of 1.0 when
/// the query fails.
pub fn primary_content_scale(video: &VideoSubsystem) -> f32 {
    match video.get_primary_display() {
        Ok(display) => display.get_content_scale().unwrap_or(1.0),
        Err(_) => 1.0,
    }
}

/// Create a hidden, resizable, HiDPI-aware, centered window.
///
/// The window stays hidden until all rendering is initialized — callers
/// must [`Window::show()`] explicitly (anti-flash pattern from VSIUI).
pub fn create_window(
    video: &VideoSubsystem,
    title: &str,
    content_scale: f32,
) -> Result<Window, WindowBuildError> {
    let width = (BASE_WIDTH as f32 * content_scale) as u32;
    let height = (BASE_HEIGHT as f32 * content_scale) as u32;

    video
        .window(title, width, height)
        .position_centered()
        .resizable()
        .hidden()
        .high_pixel_density()
        .build()
}

/// Set the SDL3 window icon from packed 8-bit RGBA pixel data (`width * height * 4` bytes).
pub fn set_window_icon_rgba(window: &mut Window, rgba: &[u8], width: u32, height: u32) {
    let expected = (width as usize)
        .saturating_mul(height as usize)
        .saturating_mul(4);
    if width == 0 || height == 0 || rgba.len() < expected {
        return;
    }
    let mut owned = rgba[..expected].to_vec();
    if let Ok(surface) = sdl3::surface::Surface::from_data(
        &mut owned,
        width,
        height,
        width * 4,
        sdl3::pixels::PixelFormat::RGBA32,
    ) {
        window.set_icon(surface);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_dimensions_are_cxx_parity() {
        assert_eq!(BASE_WIDTH, 1280);
        assert_eq!(BASE_HEIGHT, 720);
    }
}
