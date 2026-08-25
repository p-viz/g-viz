//! g-viz application entry point.
//!
//! Wires the shell's window/ImGui loop to the visualization stage and draws
//! the overlay UI: a status window plus the ring-buffer log console.

use anyhow::Result;
use dear_imgui_rs::{Condition, Ui};
use gviz_shell::app::{Application, UiActions};
use gviz_shell::logger::{self, LogLevel};
use gviz_viz::stage::VizStage;
use std::sync::{Arc, Mutex};

/// Overlay UI state shared between frames.
#[derive(Default)]
struct OverlayState {
    show_log_console: bool,
}

const PRESET_NAME: &str = "Equaliser Bars";

fn main() -> Result<()> {
    let state = Arc::new(Mutex::new(OverlayState::default()));

    let draw_state = Arc::clone(&state);
    let draw_ui = Box::new(move |ui: &Ui, _delta: f32, refresh_hz: f32| -> UiActions {
        let mut state = draw_state.lock().expect("overlay state mutex poisoned");
        let mut actions = UiActions::default();

        ui.window("g-viz")
            .size([340.0, 0.0], Condition::FirstUseEver)
            .build(|| {
                ui.text(format!("Preset: {PRESET_NAME}"));
                ui.text("(spike: synthetic spectrum — audio lands in phase 1)");
                ui.separator();

                let framerate = ui.io().framerate();
                if framerate > 0.0 {
                    ui.text(format!(
                        "{:.3} ms/frame ({:.1} FPS)",
                        1000.0 / framerate,
                        framerate
                    ));
                } else {
                    ui.text("calculating FPS...");
                }
                if refresh_hz > 0.0 {
                    ui.text(format!("Display refresh: {refresh_hz:.1} Hz"));
                }

                ui.separator();
                const VSYNC_ITEMS: [&str; 3] = [
                    "Standard VSync (FIFO)",
                    "Fast VSync (Mailbox)",
                    "VSync Off (Immediate)",
                ];
                // Spike: vsync selection is reported back but not persisted
                // yet; config wiring joins with the settings panels.
                let mut selected = 1usize;
                if ui.combo("VSync Mode", &mut selected, &VSYNC_ITEMS, |item: &&str| {
                    std::borrow::Cow::from(*item)
                }) {
                    actions.vsync_mode = Some(selected as i32);
                }

                ui.separator();
                ui.checkbox("Debug Log Console", &mut state.show_log_console);
            });

        if state.show_log_console {
            draw_log_console(ui, &mut state.show_log_console);
        }

        actions
    });

    let stage_factory =
        Box::new(|device, queue, format, size| Ok(VizStage::new(device, queue, format, size)));

    logger::info("g-viz starting");
    let mut app = Application::new(stage_factory, draw_ui)?;
    let result = app.run();
    // Ordered teardown regardless of loop outcome.
    app.shutdown();
    result
}

// ---------------------------------------------------------------------------
// Debug log console (ported from rWSIUI windows.rs)
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ConsoleFilters {
    info: bool,
    warning: bool,
    error: bool,
    debug: bool,
    auto_scroll: bool,
}

impl ConsoleFilters {
    fn new() -> Self {
        Self {
            info: true,
            warning: true,
            error: true,
            debug: false,
            auto_scroll: true,
        }
    }

    fn allows(&self, level: LogLevel) -> bool {
        match level {
            LogLevel::Info => self.info,
            LogLevel::Warning => self.warning,
            LogLevel::Error => self.error,
            LogLevel::Debug => self.debug,
        }
    }
}

fn draw_log_console(ui: &Ui, show: &mut bool) {
    let filters_guard = CONSOLE_FILTERS.get_or_init(|| Mutex::new(ConsoleFilters::new()));
    let mut filters = filters_guard.lock().expect("console filter mutex poisoned");

    ui.window("Debug Console")
        .size([640.0, 480.0], Condition::FirstUseEver)
        .opened(show)
        .build(|| {
            if ui.button("Clear") {
                logger::clear();
            }
            ui.same_line();
            let copy = ui.button("Copy");
            ui.same_line();
            ui.dummy([12.0, 0.0]);
            ui.same_line();
            ui.checkbox("Info", &mut filters.info);
            ui.same_line();
            ui.checkbox("Warning", &mut filters.warning);
            ui.same_line();
            ui.checkbox("Error", &mut filters.error);
            ui.same_line();
            ui.checkbox("Debug", &mut filters.debug);
            ui.same_line();
            ui.dummy([12.0, 0.0]);
            ui.same_line();
            ui.checkbox("Auto-Scroll", &mut filters.auto_scroll);

            ui.separator();

            let messages = logger::messages();
            let visible = messages.len();

            if copy {
                ui.log_to_clipboard(0u32);
            }

            ui.child_window("ScrollingRegion")
                .size([0.0, -ui.frame_height_with_spacing()])
                .flags(dear_imgui_rs::WindowFlags::HORIZONTAL_SCROLLBAR)
                .build(ui, || {
                    for msg in &messages {
                        if !filters.allows(msg.level) {
                            continue;
                        }
                        let (color, prefix) = match msg.level {
                            LogLevel::Warning => ([1.0, 0.8, 0.2, 1.0], "[WARN] "),
                            LogLevel::Error => ([1.0, 0.3, 0.3, 1.0], "[ERR]  "),
                            LogLevel::Debug => ([0.6, 0.6, 0.6, 1.0], "[DBG]  "),
                            LogLevel::Info => ([1.0, 1.0, 1.0, 1.0], "[INFO] "),
                        };
                        ui.text_colored(color, prefix);
                        ui.same_line();
                        ui.text(&msg.text);
                    }
                });

            if copy {
                ui.log_finish();
            }

            if filters.auto_scroll && ui.scroll_y() >= ui.scroll_max_y() {
                ui.set_scroll_here_y(1.0);
            }

            ui.separator();
            ui.text(format!(
                "Total logged messages: {visible} / {}",
                logger::MAX_MESSAGES
            ));
        });
}

static CONSOLE_FILTERS: std::sync::OnceLock<Mutex<ConsoleFilters>> = std::sync::OnceLock::new();
