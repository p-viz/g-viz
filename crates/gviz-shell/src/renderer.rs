//! wgpu-based renderer (adapted from rWSIUI, which replaces VSIUI
//! `src/core/vulkan.*`).
//!
//! wgpu owns the surface/swapchain lifecycle; resize handling is surface
//! reconfiguration and VSync modes map 1:1 onto present modes.
//!
//! g-viz frame composition differs from the plain-UI foundation: each frame
//! runs a *scene* stage first (the fullscreen visualizer records its own
//! render passes against the swapchain view), then the ImGui *overlay* pass
//! draws on top. When the scene fully covers the target, the overlay pass
//! loads instead of clearing.

use crate::vsync::PresentMode;
use thiserror::Error;

/// Errors surfaced by the renderer.
#[derive(Debug, Error)]
pub enum RenderError {
    #[error("no suitable GPU adapter found")]
    NoAdapter,
    #[error("failed to create device: {0}")]
    Device(#[from] wgpu::RequestDeviceError),
    #[error("window handle unavailable: {0}")]
    WindowHandle(#[from] wgpu::rwh::HandleError),
    #[error("surface creation failed: {0}")]
    Surface(String),
}

/// Outcome of acquiring and rendering one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameOutcome {
    /// Frame rendered and queued for presentation.
    Presented,
    /// Window minimized/occluded or transient timeout — skip without error.
    Skipped,
    /// Surface needs reconfiguration; retry next frame.
    Reconfigured,
}

/// Owned copy of a window's raw display handle so `wgpu::Instance` can bind to
/// the real Wayland/X11 display on EGL/GLES backends instead of falling back
/// to `EGL_PLATFORM_SURFACELESS_MESA`.
///
/// # Safety
/// Valid only while the originating `sdl3::video::Window` remains alive;
/// `Application` drops `Renderer` before `window` per [`Renderer::new`]'s
/// safety contract.
#[derive(Debug)]
struct OwnedRawDisplayHandle(wgpu::rwh::RawDisplayHandle);

// SAFETY: The raw display handle is only consumed on the main thread during
// `wgpu::Instance::new`, and the underlying SDL3 display outlives `Renderer`.
unsafe impl Send for OwnedRawDisplayHandle {}
unsafe impl Sync for OwnedRawDisplayHandle {}

impl wgpu::rwh::HasDisplayHandle for OwnedRawDisplayHandle {
    fn display_handle(&self) -> Result<wgpu::rwh::DisplayHandle<'_>, wgpu::rwh::HandleError> {
        // SAFETY: Valid for the lifetime of `Renderer` per `Renderer::new`'s
        // drop-order contract.
        Ok(unsafe { wgpu::rwh::DisplayHandle::borrow_raw(self.0) })
    }
}

pub struct Renderer {
    // Drop surface before device/queue/instance so swapchain teardown runs
    // while the underlying device and EGL/Vulkan display are still alive.
    surface: wgpu::Surface<'static>,
    queue: wgpu::Queue,
    device: wgpu::Device,
    /// Retained for future surface-recreation-on-loss handling and EGL display lifetime.
    #[allow(dead_code)]
    instance: wgpu::Instance,
    config: wgpu::SurfaceConfiguration,
    supported_present_modes: Vec<wgpu::PresentMode>,
    backend: wgpu::Backend,
    clear_color: wgpu::Color,
}

impl Renderer {
    /// Initialize instance/adapter/device and configure the surface.
    ///
    /// # Safety contract on drop order
    /// The returned renderer holds a `'static` instance display handle and
    /// surface created from raw window handles copied out of `window`. The
    /// caller must ensure the window outlives the renderer (enforced by
    /// explicit shutdown ordering in `app::Application`).
    pub fn new(window: &sdl3::video::Window) -> Result<Self, RenderError> {
        use wgpu::rwh::HasDisplayHandle as _;

        let raw_display = window.display_handle()?.as_raw();
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_with_display_handle_from_env(
                Box::new(OwnedRawDisplayHandle(raw_display)),
            ));

        // SAFETY: `window` outlives the renderer per the documented contract;
        // the target copies plain handle data.
        let surface = unsafe {
            instance.create_surface_unsafe(
                wgpu::SurfaceTargetUnsafe::from_display_and_window(window, window)
                    .map_err(|e| RenderError::Surface(e.to_string()))?,
            )
        }
        .map_err(|e| RenderError::Surface(e.to_string()))?;

        let adapter = crate::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        }))
        .map_err(|_| RenderError::NoAdapter)?;

        let info = adapter.get_info();
        crate::logger::info(format!(
            "Using GPU adapter: {} ({:?}) on backend {:?}",
            info.name, info.device_type, info.backend
        ));

        // Limit sub-allocated block sizes to 16 MB..64 MB to prevent wgpu/wgpu-hal
        // from over-allocating 2 GB–4 GB heap buffers for ~48 MB shader workloads.
        let memory_hints = wgpu::MemoryHints::Manual {
            suballocated_device_memory_block_size: (16 * 1024 * 1024)..(64 * 1024 * 1024),
        };

        let mut required_features = wgpu::Features::empty();
        if adapter
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE)
        {
            required_features |= wgpu::Features::FLOAT32_FILTERABLE;
        }

        let required_limits = if info.backend == wgpu::Backend::Gl {
            adapter.limits()
        } else {
            wgpu::Limits::default()
        };

        let (device, queue) = crate::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("gviz-device"),
            required_features,
            required_limits,
            memory_hints,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            trace: wgpu::Trace::Off,
        }))?;
        device.on_uncaptured_error(std::sync::Arc::new(|err| {
            crate::logger::error(format!("wgpu uncaptured error: {err}"));
        }));

        let caps = surface.get_capabilities(&adapter);
        let format = select_surface_format(&caps.formats);
        let present_mode = select_present_mode(wgpu::PresentMode::Mailbox, &caps.present_modes);
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if caps.usages.contains(wgpu::TextureUsages::COPY_DST) {
            usage |= wgpu::TextureUsages::COPY_DST;
        }
        let (width, height) = window.size_in_pixels();

        let config = wgpu::SurfaceConfiguration {
            // COPY_DST when supported: the viz stage composites into an offscreen
            // scene target and copies it here at native size (or falls back to a
            // fullscreen blit pass when COPY_DST isn't supported, e.g. GLES).
            usage,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            desired_maximum_frame_latency: 2,
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        Ok(Self {
            surface,
            queue,
            device,
            instance,
            config,
            supported_present_modes: caps.present_modes,
            backend: info.backend,
            clear_color: CLEAR_COLOR,
        })
    }

    pub fn backend(&self) -> wgpu::Backend {
        self.backend
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// Cloned device handle for subsystems that need GPU resources
    /// (e.g. the ImGui wgpu renderer or the visualization stage).
    pub fn device_clone(&self) -> wgpu::Device {
        self.device.clone()
    }

    pub fn queue_clone(&self) -> wgpu::Queue {
        self.queue.clone()
    }

    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    pub fn set_clear_color(&mut self, color: wgpu::Color) {
        self.clear_color = color;
    }

    /// Apply a new present mode if it differs from the current one.
    ///
    /// Reconfiguration waits for GPU idle internally before swapping the
    /// swapchain configuration.
    pub fn set_present_mode(&mut self, requested: PresentMode) {
        let mode = select_present_mode(
            to_wgpu_present_mode(requested),
            &self.supported_present_modes,
        );
        if self.config.present_mode != mode {
            self.config.present_mode = mode;
            self.surface.configure(&self.device, &self.config);
        }
    }

    pub fn present_mode(&self) -> PresentMode {
        from_wgpu_present_mode(self.config.present_mode)
    }

    /// Reconfigure the surface to `size` (resize parity).
    pub fn resize(&mut self, width: u32, height: u32) {
        self.config.width = width.max(1);
        self.config.height = height.max(1);
        self.surface.configure(&self.device, &self.config);
    }

    /// Acquire a frame, compose scene then overlay, and present.
    ///
    /// `scene` records the visualizer's render passes (typically compositing
    /// into `texture` via a copy from an offscreen target) and reports
    /// whether it fully covered the target. When it did, the overlay pass
    /// loads; otherwise it clears to the background color first. Errors from
    /// `overlay` abort the frame and propagate.
    pub fn render_frame<E>(
        &mut self,
        scene: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Texture) -> bool,
        overlay: impl FnOnce(&wgpu::Texture, &mut wgpu::RenderPass<'_>) -> Result<(), E>,
    ) -> Result<FrameOutcome, E> {
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Still usable this frame; flag reconfigure for next time.
                self.render_into_and_present(frame, scene, overlay)?;
                self.reconfigure_surface();
                return Ok(FrameOutcome::Presented);
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(FrameOutcome::Skipped);
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.reconfigure_surface();
                return Ok(FrameOutcome::Reconfigured);
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                crate::logger::warning("Renderer: validation error while acquiring frame");
                return Ok(FrameOutcome::Skipped);
            }
        };

        self.render_into_and_present(frame, scene, overlay)?;
        Ok(FrameOutcome::Presented)
    }

    fn render_into_and_present<E>(
        &mut self,
        frame: wgpu::SurfaceTexture,
        scene: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Texture) -> bool,
        overlay: impl FnOnce(&wgpu::Texture, &mut wgpu::RenderPass<'_>) -> Result<(), E>,
    ) -> Result<(), E> {
        let texture = &frame.texture;
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gviz-frame-encoder"),
            });

        // Scene first: the visualizer owns its passes (clears/feedback).
        let scene_covered = scene(&mut encoder, texture);

        // Overlay second: ImGui draws over the scene output.
        {
            let load = if scene_covered {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(self.clear_color)
            };
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gviz-overlay-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            overlay(texture, &mut rpass)?;
        }

        self.queue.submit(Some(encoder.finish()));
        self.queue.present(frame);
        // Pump the device once per frame: wgpu only releases staging buffers
        // from queue writes and deferred-destroyed resources (expired effect
        // bindings, per-frame bind group churn) during a poll. Without this,
        // VRAM grows monotonically to the driver's watermark (~2-3 GB).
        self.device.poll(wgpu::PollType::Poll).ok();
        Ok(())
    }

    /// Reconfigure using the last known size (used after Suboptimal).
    fn reconfigure_surface(&mut self) {
        self.surface.configure(&self.device, &self.config);
    }

    /// Explicit teardown hook mirroring C++ `VulkanContext::Shutdown`.
    ///
    /// wgpu releases everything on Drop; this exists so shutdown ordering is
    /// visible at the orchestrator level.
    pub fn shutdown(self) {
        let Self { device, .. } = self;
        device.poll(wgpu::PollType::wait_indefinitely()).ok();
        // Remaining fields drop here in declaration order (surface first).
    }
}

/// Background clear used when the scene does not cover the target.
pub const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.02,
    g: 0.02,
    b: 0.03,
    a: 1.0,
};

/// Prefer sRGB-capable BGRA8/RGBA8 formats.
pub fn select_surface_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat {
    const PREFERRED: [wgpu::TextureFormat; 4] = [
        wgpu::TextureFormat::Bgra8UnormSrgb,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        wgpu::TextureFormat::Bgra8Unorm,
        wgpu::TextureFormat::Rgba8Unorm,
    ];
    for candidate in PREFERRED {
        if formats.contains(&candidate) {
            return candidate;
        }
    }
    formats
        .first()
        .copied()
        .unwrap_or(wgpu::TextureFormat::Bgra8Unorm)
}

/// Pick `requested` when supported by the surface, otherwise fall back to `Fifo`.
pub fn select_present_mode(
    requested: wgpu::PresentMode,
    supported: &[wgpu::PresentMode],
) -> wgpu::PresentMode {
    if supported.contains(&requested) {
        requested
    } else if supported.contains(&wgpu::PresentMode::Fifo) {
        wgpu::PresentMode::Fifo
    } else {
        supported
            .first()
            .copied()
            .unwrap_or(wgpu::PresentMode::Fifo)
    }
}

pub fn to_wgpu_present_mode(mode: PresentMode) -> wgpu::PresentMode {
    match mode {
        PresentMode::Fifo => wgpu::PresentMode::Fifo,
        PresentMode::Mailbox => wgpu::PresentMode::Mailbox,
        PresentMode::Immediate => wgpu::PresentMode::Immediate,
    }
}

pub fn from_wgpu_present_mode(mode: wgpu::PresentMode) -> PresentMode {
    match mode {
        wgpu::PresentMode::Immediate => PresentMode::Immediate,
        wgpu::PresentMode::Mailbox => PresentMode::Mailbox,
        _ => PresentMode::Fifo,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_present_mode_uses_requested_when_supported() {
        let supported = [wgpu::PresentMode::Fifo, wgpu::PresentMode::Mailbox];
        assert_eq!(
            select_present_mode(wgpu::PresentMode::Mailbox, &supported),
            wgpu::PresentMode::Mailbox
        );
    }

    #[test]
    fn select_present_mode_falls_back_to_fifo_when_unsupported() {
        let supported = [wgpu::PresentMode::Fifo];
        assert_eq!(
            select_present_mode(wgpu::PresentMode::Mailbox, &supported),
            wgpu::PresentMode::Fifo
        );
        assert_eq!(
            select_present_mode(wgpu::PresentMode::Immediate, &supported),
            wgpu::PresentMode::Fifo
        );
    }

    #[test]
    fn select_present_mode_handles_empty_list() {
        assert_eq!(
            select_present_mode(wgpu::PresentMode::Mailbox, &[]),
            wgpu::PresentMode::Fifo
        );
    }
}
