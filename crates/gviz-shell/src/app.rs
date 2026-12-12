//! Application orchestrator (adapted from rWSIUI's port of VSIUI
//! `src/core/application.*`).
//!
//! Owns every subsystem and enforces strict init/shutdown ordering.
//! Field declaration order equals drop order — graphics/UI objects are
//! listed before the SDL window they reference.
//!
//! g-viz differences from the foundation app: no tray/audio-chime/gamepad
//! demo subsystems, a pluggable [`Stage`] painting fullscreen scene content,
//! and per-frame UI delegated to an application-provided closure that
//! reports [`UiActions`].

use crate::config::Config;
use crate::dialog::{self, DialogRequest};
use crate::logger;
use crate::renderer::Renderer;
use crate::stage::Stage;
use crate::task_queue::TaskQueue;
use crate::ui;
use crate::vsync::{PresentMode, pace_plan};
use crate::window as win;
use dear_imgui_rs::{Context, Ui};
use dear_imgui_sdl3::Sdl3PlatformBackend;
use dear_imgui_wgpu::WgpuRenderer;
use sdl3::event::{Event, WindowEvent};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const WINDOW_TITLE: &str = "g-viz";

/// Actions the UI layer requests back from the shell each frame.
#[derive(Debug, Default)]
pub struct UiActions {
    /// Exit the main loop.
    pub quit: bool,
    /// Switch VSync mode (`0: FIFO, 1: Mailbox, 2: Immediate`).
    pub vsync_mode: Option<i32>,
    /// Change the target FPS cap (0 = unlimited).
    pub target_fps: Option<i32>,
    /// Change FFT analysis sensitivity.
    pub sensitivity: Option<f32>,
    /// Preset auto-advance interval in seconds (0 = disabled).
    pub preset_interval: Option<u64>,
    /// Crossfade speed (slow|standard|fast|random|<ms>).
    pub transition_speed: Option<String>,
    /// Preset root directory to persist.
    pub preset_dir: Option<String>,
    /// Persist dev-mode state.
    pub dev_mode: Option<bool>,
    /// Persist beat-cut toggles.
    pub hard_cuts: Option<bool>,
    pub glitch_cuts: Option<bool>,
    /// Maximum internal render height in pixels (0 = Native).
    pub max_render_height: Option<u32>,
    /// ImGui color theme ID.
    pub theme: Option<String>,
    /// Request the shell to open a non-blocking native file/folder dialog.
    pub dialog: Option<DialogRequest>,
}

/// UI drawing callback: receives the ImGui frame UI, delta seconds, the
/// display refresh rate (best-effort), the persisted config snapshot, and
/// returns requested actions.
pub type DrawUiFn = Box<dyn FnMut(&Ui, f32, f32, &Config) -> UiActions>;

/// Factory creating the visualization stage once GPU resources exist.
///
/// Receives cloned device/queue handles, the active GPU backend, the swapchain
/// format, the initial surface size in physical pixels, and the loaded config
/// (for initial tuning values).
pub type StageFactory<S> = Box<
    dyn FnOnce(
        wgpu::Device,
        wgpu::Queue,
        wgpu::Backend,
        wgpu::TextureFormat,
        (u32, u32),
        &Config,
    ) -> anyhow::Result<S>,
>;

/// Callback invoked for files dropped onto the window.
pub type OnFileDropFn = Box<dyn FnMut(&str)>;

/// Shell-level actions requested by the keyboard hook.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyActions {
    /// Exit the main loop.
    pub quit: bool,
    /// Toggle borderless fullscreen on the SDL window.
    pub toggle_fullscreen: bool,
}

/// Keyboard hook: invoked for key presses (including held-key repeats) while
/// ImGui is not capturing keyboard input (e.g. no text field focused). Receives
/// the SDL keycode, modifier mask, and repeat flag; returns requested shell
/// actions. All application-level shortcuts live in the hook, mirroring how
/// all widget handling lives in [`DrawUiFn`].
pub type OnKeyFn = Box<dyn FnMut(sdl3::keyboard::Keycode, sdl3::keyboard::Mod, bool) -> KeyActions>;

pub struct Application<S: Stage> {
    // --- dropped first (reference the window via raw handles) ---
    renderer: Option<Renderer>,
    imgui: Option<Context>,
    platform: Option<Sdl3PlatformBackend>,
    wgpu_renderer: Option<WgpuRenderer>,

    // --- pure-Rust subsystems ---
    stage: S,
    task_queue: Option<TaskQueue>,
    config: Config,
    config_path: PathBuf,

    // loop bookkeeping
    last_frame: Instant,
    pixel_size: (u32, u32),

    // application-provided hooks
    draw_ui: DrawUiFn,
    on_file_drop: Option<OnFileDropFn>,
    on_key: Option<OnKeyFn>,

    // --- dropped last ---
    window: Option<sdl3::video::Window>,
    _video: sdl3::VideoSubsystem,
    _sdl: sdl3::Sdl,
}

impl<S: Stage> Application<S> {
    /// Ordered initialization: Config → SDL → Window → Renderer → Stage →
    /// UI → Show.
    ///
    /// The window stays hidden until rendering is ready (anti-flash).
    pub fn new(stage_factory: StageFactory<S>, draw_ui: DrawUiFn) -> Result<Self, anyhow::Error> {
        logger::init();
        logger::info("Application: Bootstrapping shell infrastructure");

        let task_queue = TaskQueue::new();

        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|d| d.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."));
        let data_dir = crate::config::app_data_dir(&exe_dir);
        let config_path = data_dir.join("gviz.json");
        let config = Config::load(&config_path).unwrap_or_else(|e| {
            logger::warning(format!("Config load failed ({e}); using defaults"));
            Config::default()
        });

        let sdl = sdl3::init()?;
        let video = sdl.video()?;

        // HiDPI-aware hidden window (anti-flash pattern).
        let scale = win::primary_content_scale(&video);
        let mut window = win::create_window(&video, WINDOW_TITLE, scale)?;
        window.set_position(
            sdl3::video::WindowPos::Centered,
            sdl3::video::WindowPos::Centered,
        );

        // Renderer + surface configuration from persisted VSync preference.
        let mut renderer = Renderer::new(&window)?;
        renderer.set_present_mode(PresentMode::from_config(config.vsync_mode));
        let format = renderer.format();
        let size = renderer.size();

        // Visualization stage gets GPU resources before first frame.
        let stage = stage_factory(
            renderer.device_clone(),
            renderer.queue_clone(),
            renderer.backend(),
            format,
            size,
            &config,
        )?;

        // Dear ImGui (platform + wgpu renderer backends).
        // SAFETY: `window` outlives the platform backend by field drop order.
        #[allow(unsafe_op_in_unsafe_fn)]
        let imgui_ctx = || -> Result<(Context, Sdl3PlatformBackend, WgpuRenderer), ui::UiError> {
            let mut ctx = ui::create_context_with_theme(scale, &config.theme);
            let platform = unsafe { ui::init_platform(&mut ctx, &window) }?;
            let wgpu_renderer = ui::init_renderer(
                renderer.device_clone(),
                renderer.queue_clone(),
                format,
                &mut ctx,
            )?;
            Ok((ctx, platform, wgpu_renderer))
        }();
        let (imgui, platform, wgpu_renderer) = imgui_ctx?;

        // Show only after rendering is ready (no flash).
        window.show();

        logger::info("Application: Shell initialized");

        Ok(Self {
            renderer: Some(renderer),
            imgui: Some(imgui),
            platform: Some(platform),
            wgpu_renderer: Some(wgpu_renderer),
            stage,
            task_queue: Some(task_queue),
            config,
            config_path,
            last_frame: Instant::now(),
            pixel_size: size,
            draw_ui,
            on_file_drop: None,
            on_key: None,
            window: Some(window),
            _video: video,
            _sdl: sdl,
        })
    }

    /// Register a callback for files dropped onto the window.
    pub fn set_on_file_drop(&mut self, f: OnFileDropFn) {
        self.on_file_drop = Some(f);
    }

    /// Register the keyboard shortcut hook (see [`OnKeyFn`]).
    pub fn set_on_key(&mut self, f: OnKeyFn) {
        self.on_key = Some(f);
    }

    /// Apply an RGBA8 window/taskbar icon to the SDL3 window.
    pub fn set_window_icon_rgba(&mut self, rgba: &[u8], width: u32, height: u32) {
        if let Some(window) = self.window.as_mut() {
            win::set_window_icon_rgba(window, rgba, width, height);
        }
    }

    /// Main loop: poll events → skip when occluded → resize → update →
    /// render → pace.
    pub fn run(&mut self) -> Result<(), anyhow::Error> {
        self.last_frame = Instant::now();
        let mut pump = self._sdl.event_pump()?;

        loop {
            // ---- Events -------------------------------------------------
            for event in pump.poll_iter() {
                if let (Some(platform), Some(imgui)) = (self.platform.as_mut(), self.imgui.as_mut())
                {
                    ui::process_event(platform, imgui, &event)?;
                }

                if let Event::Quit { .. } = event {
                    return Ok(());
                }
                if let Event::Window {
                    win_event: WindowEvent::CloseRequested,
                    ..
                } = event
                {
                    return Ok(());
                }
                // Keyboard shortcuts: non-repeat presses only, skipped while
                // ImGui wants the keyboard (text fields / widget nav).
                // Matched before DropFile, which partially moves `event`.
                if let Event::KeyDown {
                    keycode: Some(code),
                    keymod,
                    repeat,
                    ..
                } = event
                    && !self
                        .imgui
                        .as_ref()
                        .is_some_and(|ctx| ctx.io().want_capture_keyboard())
                    && let Some(hook) = self.on_key.as_mut()
                {
                    let ka = hook(code, keymod, repeat);
                    if ka.quit {
                        return Ok(());
                    }
                    if ka.toggle_fullscreen
                        && let Some(window) = self.window.as_mut()
                    {
                        let is_fs = (window.window_flags().0
                            & sdl3::sys::video::SDL_WINDOW_FULLSCREEN.0)
                            != 0;
                        if let Err(e) = window.set_fullscreen(!is_fs) {
                            logger::warning(format!("Fullscreen toggle failed: {e}"));
                        }
                    }
                }
                if let Event::DropFile { filename, .. } = event
                    && let Some(cb) = self.on_file_drop.as_mut()
                {
                    cb(&filename);
                }
            }

            // ---- Skip rendering while minimized/hidden ------------------
            {
                let window = self.window.as_ref().expect("window alive during run");
                if window.is_minimized() || Self::hidden(window) {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
            }

            // ---- Resize handling ----------------------------------------
            {
                let size = self
                    .window
                    .as_ref()
                    .expect("window alive during run")
                    .size_in_pixels();
                if size != self.pixel_size && size.0 > 0 && size.1 > 0 {
                    if let Some(renderer) = self.renderer.as_mut() {
                        renderer.resize(size.0, size.1);
                    }
                    self.stage.resize(size.0, size.1);
                    self.pixel_size = size;
                }
            }

            // ---- Frame ---------------------------------------------------
            // Measure the FULL previous frame (render + present + pacing),
            // then open the new frame window immediately: resetting at the
            // loop tail would exclude all real work from `delta`, freezing
            // shader time.
            let delta = self.last_frame.elapsed();
            self.last_frame = Instant::now();
            self.stage.update(delta.as_secs_f32());
            self.render_frame(delta)?;

            // ---- VRR/target-FPS pacing ------------------------------------
            if self.config.target_fps > 0 {
                let target_ns = 1_000_000_000u64 / self.config.target_fps as u64;
                let spent_ns = self.last_frame.elapsed().as_nanos() as u64;
                if let Some(remaining) = target_ns.checked_sub(spent_ns) {
                    match pace_plan(remaining, target_ns) {
                        crate::vsync::Pace::Sleep(ns) => {
                            std::thread::sleep(Duration::from_nanos(ns));
                        }
                        crate::vsync::Pace::Spin(_) => {
                            while (self.last_frame.elapsed().as_nanos() as u64) < target_ns {
                                std::thread::yield_now();
                            }
                        }
                        crate::vsync::Pace::Done => {}
                    }
                }
            }
        }
    }

    fn render_frame(&mut self, delta: Duration) -> Result<(), anyhow::Error> {
        // Refresh rate for UI display (best-effort).
        let refresh_hz = self
            ._video
            .get_primary_display()
            .and_then(|d| d.get_mode())
            .map(|m| m.refresh_rate)
            .unwrap_or(0.0);

        // Split field borrows once: `pending` ties to `imgui` only; the
        // frame closure needs `wgpu_renderer` and `stage`.
        let this = &mut *self;
        let Application {
            renderer,
            imgui,
            platform,
            wgpu_renderer,
            stage,
            task_queue,
            config,
            config_path,
            draw_ui,
            window,
            ..
        } = this;

        let renderer = renderer.as_mut().expect("renderer alive during run");

        let mut pending = None;
        let mut pending_dialog = None;
        if let (Some(platform), Some(imgui), Some(wr)) =
            (platform.as_mut(), imgui.as_mut(), wgpu_renderer.as_ref())
        {
            let frame_ui = ui::begin_frame(platform, imgui, delta.as_secs_f32())?;
            let mut actions = draw_ui(frame_ui, delta.as_secs_f32(), refresh_hz, config);

            if actions.quit {
                return Ok(());
            }

            pending_dialog = actions.dialog.take();

            // Live setting switches + persist off the render thread.
            let config_dirty = actions.vsync_mode.is_some()
                || actions.target_fps.is_some()
                || actions.sensitivity.is_some()
                || actions.preset_interval.is_some()
                || actions.transition_speed.is_some()
                || actions.preset_dir.is_some()
                || actions.dev_mode.is_some()
                || actions.hard_cuts.is_some()
                || actions.glitch_cuts.is_some()
                || actions.max_render_height.is_some()
                || actions.theme.is_some();
            if let Some(mode) = actions.vsync_mode {
                config.vsync_mode = mode;
                renderer.set_present_mode(PresentMode::from_config(mode));
            }
            if let Some(fps) = actions.target_fps {
                config.target_fps = fps;
            }
            if let Some(s) = actions.sensitivity {
                config.sensitivity = s;
            }
            if let Some(secs) = actions.preset_interval {
                config.preset_interval = crate::config::clamp_preset_interval(secs);
            }
            if let Some(ts) = actions.transition_speed {
                config.transition_speed = ts;
            }
            if let Some(dir) = actions.preset_dir {
                config.preset_dir = dir;
            }
            if let Some(v) = actions.dev_mode {
                config.dev_mode = v;
            }
            if let Some(v) = actions.hard_cuts {
                config.hard_cuts = v;
            }
            if let Some(v) = actions.glitch_cuts {
                config.glitch_cuts = v;
            }
            if let Some(h) = actions.max_render_height {
                config.max_render_height = h;
            }
            if let Some(ref theme_id) = actions.theme {
                config.theme = theme_id.clone();
                ui::apply_theme_colors(imgui, ui::theme_by_id(theme_id));
            }
            if config_dirty && let Some(queue) = task_queue.as_ref() {
                let snapshot = config.clone();
                let path = config_path.clone();
                let _ = queue.spawn(move || {
                    if let Err(e) = snapshot.save(&path) {
                        logger::error(format!("Failed to save config: {e}"));
                    }
                });
            }

            pending = Some(ui::finish_frame(imgui, wr)?);
        }

        // Launch any requested native file/folder dialog on the main thread
        // outside the ImGui frame scope (non-blocking sheet on macOS, background
        // rfd thread on Windows/Linux).
        if let Some(request) = pending_dialog {
            dialog::show(window.as_ref(), request);
        }

        let wgpu_renderer_mut = wgpu_renderer.as_mut();
        let pending = pending.take();
        renderer.render_frame(
            |encoder, texture| stage.render_scene(encoder, texture),
            move |texture, pass| {
                if let (Some(wr), Some(pending)) = (wgpu_renderer_mut, pending) {
                    let extent = dear_imgui_wgpu::FramebufferExtent::from_texture(texture);
                    wr.render(pending, pass, extent)?;
                }
                Ok::<(), ui::UiError>(())
            },
        )?;
        Ok(())
    }

    fn hidden(window: &sdl3::video::Window) -> bool {
        let flags = window.window_flags();
        (flags.0 & sdl3::sys::video::SDL_WINDOW_HIDDEN.0) != 0
    }

    /// Explicit ordered teardown: workers → ImGui(renderer→platform→ctx) →
    /// renderer(stage dropped with it) → window → SDL.
    pub fn shutdown(mut self) {
        logger::info("Application: Tearing down shell sub-components");
        if let (Some(wgpu_renderer), Some(platform), Some(imgui)) = (
            self.wgpu_renderer.take(),
            self.platform.take(),
            self.imgui.as_mut(),
        ) && let Err(e) = ui::shutdown(wgpu_renderer, platform, imgui)
        {
            logger::error(format!("ImGui shutdown error: {e}"));
        }
        if let Some(renderer) = self.renderer.take() {
            renderer.shutdown();
        }
        if let Some(queue) = self.task_queue.as_mut() {
            queue.shutdown();
        }
        // stage drops with self after GPU teardown.
        drop(self.stage);
        // window/_video/_sdl drop here, in that order.
        drop(self.window.take());
    }
}
