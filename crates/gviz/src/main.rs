#![cfg_attr(
    all(not(debug_assertions), target_os = "windows"),
    windows_subsystem = "windows"
)]

//! g-viz application entry point.
//!
//! Wires the shell's window/ImGui loop to the visualization stage and draws
//! the overlay UI: transport controls, preset browser, settings and the
//! ring-buffer log console. Media loads via the path field or by dropping
//! files onto the window.

use anyhow::Result;
use dear_imgui_rs::{Condition, Ui, WindowFlags};
use gviz_shell::app::{Application, KeyActions, UiActions};
use gviz_shell::config::Config;
use gviz_shell::dialog::{DialogFilter, DialogRequest};
use gviz_shell::logger::{self, LogLevel};
use gviz_viz::audio::{AudioEngine, scan};
use gviz_viz::stage::{PlaybackStatus, Source, StageCommands, StageLinks, StageSettings, VizStage};
use std::sync::{Arc, Mutex};
use std::time::Duration;

mod info_bar;
mod keys;

/// Seek step for `[` / `]` (t-viz AUDIO-04 parity).
const SEEK_STEP_SECS: f64 = 5.0;

/// UI layout visibility modes cycled with `i` / `I`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum UiMode {
    /// Default / startup: Info bar only
    #[default]
    InfoBarOnly,
    /// 1st cycle: Info bar & Media/Presets
    InfoBarAndMediaPresets,
    /// 2nd cycle: Info bar & Media/Presets & Settings
    All,
    /// 3rd cycle: No UI
    None,
}

impl UiMode {
    fn next(self) -> Self {
        match self {
            UiMode::InfoBarOnly => UiMode::InfoBarAndMediaPresets,
            UiMode::InfoBarAndMediaPresets => UiMode::All,
            UiMode::All => UiMode::None,
            UiMode::None => UiMode::InfoBarOnly,
        }
    }

    fn show_info_bar(self) -> bool {
        matches!(
            self,
            UiMode::InfoBarOnly | UiMode::InfoBarAndMediaPresets | UiMode::All
        )
    }

    fn show_media_presets(self) -> bool {
        matches!(self, UiMode::InfoBarAndMediaPresets | UiMode::All)
    }

    fn show_settings(self) -> bool {
        matches!(self, UiMode::All)
    }
}

/// Overlay UI state shared between frames.
struct OverlayState {
    show_log_console: bool,
    ui_mode: UiMode,
    /// Animation progress [0.0, 1.0] for each element.
    info_bar_anim: f32,
    media_presets_anim: f32,
    settings_anim: f32,
    /// Accumulated animation clock for field cycling + marquee.
    info_time: f32,
    /// Pending preset directory selected via async folder dialog.
    pending_preset_dir: Option<String>,
    /// Pending FFT sensitivity chosen via keyboard shortcut (`f`).
    pending_sensitivity: Option<f32>,
    /// Volume indicator popup state.
    last_volume: f32,
    volume_timer: f32,
    volume_anim: f32,
    /// FFT sensitivity popup state.
    sensitivity_timer: f32,
    sensitivity_anim: f32,
    sensitivity_label: String,
}

fn next_sensitivity_preset(current: f32) -> (f32, &'static str) {
    const PRESETS: [(f32, &str); 4] = [
        (0.1, "Very Low"),
        (0.5, "Low"),
        (1.0, "Default"),
        (2.0, "High"),
    ];
    for &(val, label) in &PRESETS {
        if val > current + 0.05 {
            return (val, label);
        }
    }
    PRESETS[0]
}

fn advance_anim(val: &mut f32, target: f32, step: f32) {
    if *val < target {
        *val = (*val + step).min(target);
    } else if *val > target {
        *val = (*val - step).max(target);
    }
}

fn ease_out_cubic(t: f32) -> f32 {
    1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(3)
}

/// Handles shared between the UI closure and the stage.
#[derive(Clone)]
struct Shared {
    audio: Arc<Mutex<AudioEngine>>,
    status: Arc<Mutex<PlaybackStatus>>,
    settings: Arc<Mutex<StageSettings>>,
    commands: Arc<Mutex<StageCommands>>,
}

impl Shared {
    fn links(&self) -> StageLinks {
        StageLinks {
            audio: Arc::clone(&self.audio),
            status: Arc::clone(&self.status),
            settings: Arc::clone(&self.settings),
            commands: Arc::clone(&self.commands),
        }
    }
}

/// Send a playlist (e.g. a scanned folder) to the stage and play `index`.
fn load_playlist(shared: &Shared, files: Vec<String>, index: usize) {
    if let Ok(mut commands) = shared.commands.lock() {
        commands.playlist_set = Some(files);
        commands.playlist_play = Some(index);
    }
}

/// Load `path` as a one-track queue and start playback (the stage performs
/// the actual engine work when it consumes the commands this frame).
fn load_and_play(shared: &Shared, path: &str) {
    let Ok(mut commands) = shared.commands.lock() else {
        return;
    };
    commands.playlist_set = Some(vec![path.to_string()]);
    commands.playlist_play = Some(0);
}

fn seek_to(shared: &Shared, seconds: f64) {
    if seconds < 0.0 {
        logger::warning("Seek failed: seek position before start of track");
        return;
    }
    let mut engine = shared.audio.lock().expect("audio engine mutex poisoned");
    match engine.seek(Duration::from_secs_f64(seconds)) {
        Ok(_) => {
            if let Ok(mut status) = shared.status.lock() {
                status.elapsed = seconds;
            }
        }
        Err(gviz_viz::audio::SeekError::UnsupportedSeek) => {
            logger::debug("Seek ignored: current audio format does not support seeking");
        }
        Err(e) => {
            logger::warning(format!("Seek failed: {e}"));
        }
    }
}

/// Execute a keyboard [`keys::Command`] exactly like its Transport /
/// Presets-window button counterpart. Returns shell-level actions (quit).
fn handle_key_command(
    shared: &Shared,
    overlay: &Mutex<OverlayState>,
    cmd: keys::Command,
) -> KeyActions {
    use keys::Command;
    match cmd {
        Command::Quit => KeyActions {
            quit: true,
            ..KeyActions::default()
        },
        Command::ToggleFullscreen => KeyActions {
            toggle_fullscreen: true,
            ..KeyActions::default()
        },
        Command::ToggleMute => {
            let mut engine = shared.audio.lock().expect("audio engine poisoned");
            let (muted, v) = engine.toggle_mute();
            if let Ok(mut status) = shared.status.lock() {
                status.volume = v;
            }
            logger::info(format!(
                "Audio {}: {:.0}%",
                if muted { "muted" } else { "unmuted" },
                v * 100.0
            ));
            KeyActions::default()
        }
        Command::PlayPause => {
            let playing = shared.status.lock().map(|s| s.playing).unwrap_or(false);
            let mut engine = shared.audio.lock().expect("audio engine poisoned");
            if playing {
                engine.pause();
            } else if let Err(e) = engine.play() {
                logger::warning(format!("Play failed: {e}"));
            }
            KeyActions::default()
        }
        Command::SeekForward => {
            let elapsed = shared.status.lock().map(|s| s.elapsed).unwrap_or(0.0);
            seek_to(shared, elapsed + SEEK_STEP_SECS);
            KeyActions::default()
        }
        Command::SeekBackward => {
            let elapsed = shared.status.lock().map(|s| s.elapsed).unwrap_or(0.0);
            seek_to(shared, elapsed - SEEK_STEP_SECS);
            KeyActions::default()
        }
        Command::VolumeUp => {
            let mut engine = shared.audio.lock().expect("audio engine poisoned");
            let v = engine.volume_up();
            if let Ok(mut status) = shared.status.lock() {
                status.volume = v;
            }
            logger::info(format!("Volume: {:.0}%", v * 100.0));
            KeyActions::default()
        }
        Command::VolumeDown => {
            let mut engine = shared.audio.lock().expect("audio engine poisoned");
            let v = engine.volume_down();
            if let Ok(mut status) = shared.status.lock() {
                status.volume = v;
            }
            logger::info(format!("Volume: {:.0}%", v * 100.0));
            KeyActions::default()
        }
        Command::ToggleInfo => {
            if let Ok(mut state) = overlay.lock() {
                state.ui_mode = state.ui_mode.next();
                logger::debug(format!("UI mode: {:?}", state.ui_mode));
            }
            KeyActions::default()
        }
        Command::CycleSensitivity => {
            let current = shared.settings.lock().map(|s| s.sensitivity).unwrap_or(1.0);
            let (next_val, label) = next_sensitivity_preset(current);
            if let Ok(mut settings) = shared.settings.lock() {
                settings.sensitivity = next_val;
            }
            if let Ok(mut state) = overlay.lock() {
                state.pending_sensitivity = Some(next_val);
                state.sensitivity_label = format!("FFT Sensitivity: {label} ({next_val:.1}x)");
                state.sensitivity_timer = 1.5;
                state.volume_timer = 0.0;
            }
            logger::info(format!("FFT Sensitivity set to {label} ({next_val:.1}x)"));
            KeyActions::default()
        }
        Command::NextTrack
        | Command::PreviousTrack
        | Command::ToggleShuffle
        | Command::ToggleRepeat
        | Command::PresetModeCycle
        | Command::PresetShuffle
        | Command::PresetPrev
        | Command::PresetNext => {
            if let Ok(mut c) = shared.commands.lock() {
                match cmd {
                    Command::NextTrack => c.next_track = true,
                    Command::PreviousTrack => c.prev_track = true,
                    Command::ToggleShuffle => c.toggle_shuffle = true,
                    Command::ToggleRepeat => c.cycle_repeat = true,
                    Command::PresetModeCycle => c.cycle_preset_repeat = true,
                    Command::PresetShuffle => c.toggle_preset_shuffle = true,
                    Command::PresetPrev => c.preset_dir -= 1,
                    Command::PresetNext => c.preset_dir += 1,
                    _ => unreachable!("matched above"),
                }
            }
            KeyActions::default()
        }
    }
}

fn main() -> Result<()> {
    let shared = Shared {
        audio: Arc::new(Mutex::new(AudioEngine::new())),
        status: Arc::new(Mutex::new(PlaybackStatus {
            volume: 1.0,
            ..PlaybackStatus::default()
        })),
        settings: Arc::new(Mutex::new(StageSettings::default())),
        commands: Arc::new(Mutex::new(StageCommands::default())),
    };

    let overlay = Arc::new(Mutex::new(OverlayState {
        show_log_console: false,
        ui_mode: UiMode::InfoBarOnly,
        info_bar_anim: 1.0,
        media_presets_anim: 0.0,
        settings_anim: 0.0,
        info_time: 0.0,
        pending_preset_dir: None,
        pending_sensitivity: None,
        last_volume: 1.0,
        volume_timer: 0.0,
        volume_anim: 0.0,
        sensitivity_timer: 0.0,
        sensitivity_anim: 0.0,
        sensitivity_label: String::new(),
    }));

    let draw_shared = shared.clone();
    let draw_overlay = Arc::clone(&overlay);
    let draw_ui = Box::new(
        move |ui: &Ui, delta: f32, refresh_hz: f32, config: &Config| -> UiActions {
            let mut actions = UiActions::default();
            let mut state = draw_overlay.lock().expect("overlay mutex poisoned");
            if let Some(dir) = state.pending_preset_dir.take() {
                actions.preset_dir = Some(dir);
            }
            if let Some(sens) = state.pending_sensitivity.take() {
                actions.sensitivity = Some(sens);
            }
            let status_snapshot = draw_shared
                .status
                .lock()
                .expect("status mutex poisoned")
                .clone();

            // Animation pacer (~280ms duration)
            const ANIM_SPEED: f32 = 1.0 / 0.28;
            let target_info = if state.ui_mode.show_info_bar() {
                1.0
            } else {
                0.0
            };
            let target_mp = if state.ui_mode.show_media_presets() {
                1.0
            } else {
                0.0
            };
            let target_set = if state.ui_mode.show_settings() {
                1.0
            } else {
                0.0
            };

            advance_anim(&mut state.info_bar_anim, target_info, delta * ANIM_SPEED);
            advance_anim(&mut state.media_presets_anim, target_mp, delta * ANIM_SPEED);
            advance_anim(&mut state.settings_anim, target_set, delta * ANIM_SPEED);

            let [disp_w, disp_h] = ui.io().display_size();
            let margin = 38.0;
            let inner_h = ui.frame_height_with_spacing();
            let panel_w = (disp_w * 0.20).clamp(240.0, (disp_w - margin * 3.0) * 0.5);
            let panel_top = margin;
            let info_bar_top = disp_h - margin - inner_h;
            let panel_h = (info_bar_top - panel_top - margin).max(120.0);

            // Volume indicator logic: track changes and trigger 1.5s pop-up
            let current_vol = status_snapshot.volume;
            if (current_vol - state.last_volume).abs() > 0.001 {
                state.last_volume = current_vol;
                state.volume_timer = 1.5;
                state.sensitivity_timer = 0.0;
            }
            if state.volume_timer > 0.0 {
                state.volume_timer = (state.volume_timer - delta).max(0.0);
            }
            let target_vol = if state.volume_timer > 0.0 { 1.0 } else { 0.0 };
            advance_anim(&mut state.volume_anim, target_vol, delta * 5.0);

            if state.sensitivity_timer > 0.0 {
                state.sensitivity_timer = (state.sensitivity_timer - delta).max(0.0);
            }
            let target_sens = if state.sensitivity_timer > 0.0 {
                1.0
            } else {
                0.0
            };
            advance_anim(&mut state.sensitivity_anim, target_sens, delta * 5.0);

            // Info bar animates from bottom edge
            if state.info_bar_anim > 0.001 {
                state.info_time += delta;
                info_bar::draw_info_bar(ui, &status_snapshot, state.info_time, state.info_bar_anim);
            }

            let palette = gviz_shell::ui::theme_by_id(&config.theme);

            // Volume / FFT Sensitivity indicator pop-up (placed centrally above info-bar)
            if state.volume_anim > 0.001 {
                let vol_w = disp_w * 0.25;
                let vol_x = (disp_w - vol_w) * 0.5;
                let vol_y = panel_top + panel_h - inner_h;
                draw_volume_indicator(
                    ui,
                    current_vol,
                    state.volume_anim,
                    palette,
                    [vol_x, vol_y],
                    [vol_w, inner_h],
                );
            } else if state.sensitivity_anim > 0.001 {
                let text_w = ui.calc_text_size(&state.sensitivity_label)[0];
                let max_w = (disp_w - margin * 2.0).max(260.0);
                let pill_w = (text_w + 40.0).max(disp_w * 0.28).clamp(260.0, max_w);
                let pill_x = (disp_w - pill_w) * 0.5;
                let pill_y = panel_top + panel_h - inner_h;
                draw_status_indicator(
                    ui,
                    &state.sensitivity_label,
                    state.sensitivity_anim,
                    palette,
                    [pill_x, pill_y],
                    [pill_w, inner_h],
                );
            }

            // Media & Presets element ("g-viz") animates from left edge
            let mut status_notice: Option<String> = None;
            if state.media_presets_anim > 0.001 {
                let eased = ease_out_cubic(state.media_presets_anim);
                let target_x = margin;
                let offscreen_x = -panel_w - 20.0;
                let pos_x = offscreen_x + (target_x - offscreen_x) * eased;
                draw_media_presets_window(
                    ui,
                    &draw_shared,
                    &draw_overlay,
                    &status_snapshot,
                    palette,
                    &mut actions,
                    &mut status_notice,
                    [pos_x, panel_top],
                    [panel_w, panel_h],
                );
            }
            if let Some(msg) = status_notice {
                state.sensitivity_label = msg;
                state.sensitivity_timer = 3.0;
                state.volume_timer = 0.0;
            }

            // Settings element animates from right edge
            if state.settings_anim > 0.001 {
                let eased = ease_out_cubic(state.settings_anim);
                let target_x = disp_w - margin - panel_w;
                let offscreen_x = disp_w + 20.0;
                let pos_x = offscreen_x + (target_x - offscreen_x) * eased;
                draw_settings_window(
                    ui,
                    &draw_shared,
                    &mut state,
                    config,
                    refresh_hz,
                    &status_snapshot,
                    &mut actions,
                    [pos_x, panel_top],
                    [panel_w, panel_h],
                );
            }

            if state.show_log_console {
                draw_log_console(ui, &mut state.show_log_console);
            }

            actions
        },
    );

    let stage_links = shared.links();
    let stage_factory = Box::new(
        move |device, queue, backend, format, size, config: &Config| {
            let preset_dir = PRESET_DIR_OVERRIDE
                .get()
                .cloned()
                .unwrap_or_else(|| config.preset_dir.clone());
            let interval = gviz_shell::config::clamp_preset_interval(
                INTERVAL_OVERRIDE
                    .get()
                    .copied()
                    .unwrap_or(config.preset_interval),
            );
            let transition_speed = parse_transition_speed(
                TRANSITION_OVERRIDE
                    .get()
                    .map(|s| s.as_str())
                    .unwrap_or(&config.transition_speed),
            );
            // Seed the live-tuning channel with the persisted defaults.
            if let Ok(mut settings) = stage_links.settings.lock() {
                settings.sensitivity = config.sensitivity;
                settings.preset_interval_secs = interval;
                settings.transition_speed = transition_speed.clone();
                settings.max_render_height = config.max_render_height;
            }
            Ok(VizStage::new(
                device,
                queue,
                backend,
                format,
                size,
                gviz_viz::stage::VizConfig {
                    sensitivity: config.sensitivity,
                    preset_dir: std::path::PathBuf::from(preset_dir),
                    dev_mode: config.dev_mode,
                    preset_interval_secs: interval,
                    transition_speed,
                    hard_cuts: *HARD_CUTS_OVERRIDE.get().unwrap_or(&config.hard_cuts),
                    max_render_height: config.max_render_height,
                },
                stage_links,
            ))
        },
    );

    // Files dropped onto the window load immediately (as a one-track queue).
    let drop_shared = shared.clone();
    let on_drop = Box::new(move |path: &str| {
        load_and_play(&drop_shared, path);
    });

    // Optional overrides: gviz [--media <path>|<folder>] [--preset <dir>] [--auto-switch <secs>]
    //   [--interval <secs>] [--transition <slow|standard|fast|random|ms>] [--hard-cuts]
    //   [--songlengths <HVSC Songlengths.txt>]
    let mut args = std::env::args().skip(1);
    let mut pending_media: Option<String> = None;
    let mut pending_presets: Option<String> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--media" => pending_media = args.next(),
            "--preset" | "--presets" => pending_presets = args.next(),
            "--auto-switch" => {
                if let Some(v) = args.next().and_then(|v| v.parse::<f32>().ok()) {
                    gviz_viz::stage::AUTO_SWITCH_SECS
                        .set(v)
                        .expect("auto-switch set once");
                }
            }
            "--interval" => {
                if let Some(v) = args.next().and_then(|v| v.parse::<u64>().ok()) {
                    INTERVAL_OVERRIDE.set(v).expect("interval set once");
                }
            }
            "--transition" => {
                if let Some(v) = args.next() {
                    TRANSITION_OVERRIDE.set(v).expect("transition set once");
                }
            }
            "--hard-cuts" => {
                HARD_CUTS_OVERRIDE.set(true).expect("hard cuts set once");
            }
            "--songlengths" => {
                if let Some(v) = args.next() {
                    gviz_viz::audio::set_custom_songlengths_path(std::path::PathBuf::from(v));
                }
            }
            "--test-commands" => {
                gviz_viz::stage::TEST_COMMANDS
                    .set(true)
                    .expect("test commands set once");
            }
            _ => {}
        }
    }
    if let Some(dir) = pending_presets {
        PRESET_DIR_OVERRIDE
            .set(dir)
            .expect("preset dir override set once");
    }
    if let Some(path) = pending_media {
        let p = std::path::PathBuf::from(&path);
        if p.is_dir() {
            // Folder media: scan into a playlist and start the first track.
            let files = scan::scan_audio_files(&p, true);
            if files.is_empty() {
                logger::warning(format!("No supported audio files in {}", p.display()));
            } else {
                logger::info(format!(
                    "Queueing {} file(s) from {}",
                    files.len(),
                    p.display()
                ));
                load_playlist(&shared, files, 0);
            }
        } else {
            logger::info("Loading media from command line");
            load_and_play(&shared, &path);
        }
    }

    logger::info("g-viz starting");
    let mut app = Application::new(stage_factory, draw_ui)?;
    if let Ok(img) = image::load_from_memory(gviz_viz::vis::isf_texture::PVIZ_JPG) {
        let icon = img.resize_exact(128, 128, image::imageops::FilterType::Lanczos3);
        let rgba = icon.to_rgba8();
        app.set_window_icon_rgba(rgba.as_raw(), rgba.width(), rgba.height());
    }
    app.set_on_file_drop(on_drop);

    // Keyboard shortcuts (t-viz keymap parity) drive the same command
    // channel as the UI buttons. Audio volume/seek inputs repeat when held.
    let key_shared = shared.clone();
    let key_overlay = Arc::clone(&overlay);
    app.set_on_key(Box::new(move |code, mods, repeat| {
        match keys::map_key(code, mods) {
            Some(cmd) if !repeat || cmd.allows_repeat() => {
                handle_key_command(&key_shared, &key_overlay, cmd)
            }
            _ => KeyActions::default(),
        }
    }));

    let result = app.run();
    // Ordered teardown regardless of loop outcome.
    app.shutdown();
    result
}

// ---------------------------------------------------------------------------
// Helpers for centered UI elements
// ---------------------------------------------------------------------------

fn centered_text(ui: &Ui, text: impl AsRef<str>) {
    let s = text.as_ref();
    let avail_w = ui.content_region_avail()[0];
    let text_w = ui.calc_text_size(s)[0];
    let offset = ((avail_w - text_w) * 0.5).max(0.0);
    if offset > 0.0 {
        let pos = ui.cursor_pos();
        ui.set_cursor_pos([pos[0] + offset, pos[1]]);
    }
    ui.text(s);
}

fn centered_section_header(ui: &Ui, title: &str) {
    centered_text(ui, title);
    ui.separator();
}

fn draw_input_button(
    ui: &Ui,
    label: &str,
    is_selected: bool,
    palette: &gviz_shell::ui::ThemePalette,
    size: [f32; 2],
) -> bool {
    if is_selected {
        let _c1 = ui.push_style_color(dear_imgui_rs::StyleColor::Button, palette.primary);
        let _c2 = ui.push_style_color(
            dear_imgui_rs::StyleColor::ButtonHovered,
            palette.primary_hovered,
        );
        let _c3 = ui.push_style_color(
            dear_imgui_rs::StyleColor::ButtonActive,
            palette.primary_active,
        );
        ui.button_with_size(label, size)
    } else {
        let _c1 = ui.push_style_color(dear_imgui_rs::StyleColor::Button, [0.12, 0.14, 0.17, 0.70]);
        let _c2 = ui.push_style_color(
            dear_imgui_rs::StyleColor::ButtonHovered,
            [0.18, 0.22, 0.28, 0.90],
        );
        let _c3 = ui.push_style_color(
            dear_imgui_rs::StyleColor::ButtonActive,
            [0.14, 0.17, 0.22, 1.00],
        );
        let _c4 = ui.push_style_color(dear_imgui_rs::StyleColor::Text, [0.60, 0.62, 0.68, 1.00]);
        ui.button_with_size(label, size)
    }
}

// ---------------------------------------------------------------------------
// Volume Indicator Pop-up (matching info-bar styling and height)
// ---------------------------------------------------------------------------

fn draw_volume_indicator(
    ui: &Ui,
    volume: f32,
    anim_progress: f32,
    palette: &gviz_shell::ui::ThemePalette,
    pos: [f32; 2],
    size: [f32; 2],
) {
    if anim_progress <= 0.001 {
        return;
    }
    let eased = ease_out_cubic(anim_progress);
    let accent = [
        palette.secondary[0],
        palette.secondary[1],
        palette.secondary[2],
        eased,
    ];

    ui.window("##volume_indicator")
        .flags(
            WindowFlags::NO_DECORATION
                | WindowFlags::NO_MOVE
                | WindowFlags::NO_SAVED_SETTINGS
                | WindowFlags::NO_FOCUS_ON_APPEARING
                | WindowFlags::NO_NAV
                | WindowFlags::NO_MOUSE_INPUTS,
        )
        .position(pos, Condition::Always)
        .size(size, Condition::Always)
        .bg_alpha(0.65 * eased)
        .build(|| {
            let [w, _h] = ui.content_region_avail();
            let start_pos = ui.cursor_start_pos();
            let y = start_pos[1];
            let sp_px = ui.calc_text_size(" ")[0];

            let left_label = "Volume:";
            let label_w = ui.calc_text_size(left_label)[0];

            let pct_text = format!("{:.0}%", (volume * 100.0).round());
            let pct_w = ui.calc_text_size(&pct_text)[0];

            let left_x = sp_px * 2.0;
            let right_x = (w - pct_w - sp_px).max(left_x + label_w + sp_px * 4.0);

            // Draw "Volume:"
            ui.set_cursor_pos([left_x, y]);
            ui.text_colored([0.70, 0.70, 0.72, eased], left_label);

            // Draw Percentage on the right in theme secondary accent
            ui.set_cursor_pos([right_x, y]);
            ui.text_colored(accent, &pct_text);

            // Draw horizontal progress bar in the middle with theme secondary fill
            let bar_left = left_x + label_w + sp_px * 2.0;
            let bar_right = right_x - sp_px * 2.0;
            let bar_w = (bar_right - bar_left).max(10.0);
            let bar_h = (ui.text_line_height() * 0.50).clamp(4.0, 8.0);
            let bar_y = y + (ui.text_line_height() - bar_h) * 0.5;

            ui.set_cursor_pos([bar_left, bar_y]);
            let _c1 = ui.push_style_color(dear_imgui_rs::StyleColor::PlotHistogram, accent);
            let _c2 = ui.push_style_color(
                dear_imgui_rs::StyleColor::FrameBg,
                [
                    palette.frame_bg[0],
                    palette.frame_bg[1],
                    palette.frame_bg[2],
                    0.85 * eased,
                ],
            );
            ui.progress_bar(volume.clamp(0.0, 1.0))
                .size([bar_w, bar_h])
                .overlay_text("")
                .build();
        });
}

fn draw_status_indicator(
    ui: &Ui,
    text: &str,
    anim_progress: f32,
    palette: &gviz_shell::ui::ThemePalette,
    pos: [f32; 2],
    size: [f32; 2],
) {
    if anim_progress <= 0.001 || text.is_empty() {
        return;
    }
    let eased = ease_out_cubic(anim_progress);
    let accent = [
        palette.secondary[0],
        palette.secondary[1],
        palette.secondary[2],
        eased,
    ];

    ui.window("##status_indicator")
        .flags(
            WindowFlags::NO_DECORATION
                | WindowFlags::NO_MOVE
                | WindowFlags::NO_SAVED_SETTINGS
                | WindowFlags::NO_FOCUS_ON_APPEARING
                | WindowFlags::NO_NAV
                | WindowFlags::NO_MOUSE_INPUTS,
        )
        .position(pos, Condition::Always)
        .size(size, Condition::Always)
        .bg_alpha(0.65 * eased)
        .build(|| {
            let [w, _h] = ui.content_region_avail();
            let text_w = ui.calc_text_size(text)[0];
            let start = ui.cursor_start_pos();
            let x = start[0] + ((w - text_w) * 0.5).max(0.0);
            ui.set_cursor_pos([x, start[1]]);
            ui.text_colored(accent, text);
        });
}

// ---------------------------------------------------------------------------
// Combined Media & Presets window ("g-viz")
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_media_presets_window(
    ui: &Ui,
    shared: &Shared,
    overlay: &Arc<Mutex<OverlayState>>,
    status: &PlaybackStatus,
    palette: &gviz_shell::ui::ThemePalette,
    actions: &mut UiActions,
    status_notice: &mut Option<String>,
    pos: [f32; 2],
    size: [f32; 2],
) {
    ui.window("g-viz")
        .flags(
            WindowFlags::NO_COLLAPSE
                | WindowFlags::NO_SAVED_SETTINGS
                | WindowFlags::NO_MOVE
                | WindowFlags::NO_RESIZE
                | WindowFlags::NO_NAV
                | WindowFlags::NO_FOCUS_ON_APPEARING,
        )
        .position(pos, Condition::Always)
        .size(size, Condition::Always)
        .bg_alpha(0.85)
        .build(|| {
            let avail_w = ui.content_region_avail()[0];
            let spacing = ui.clone_style().item_spacing()[0];

            // ---- Input section ----------------------------------------
            centered_section_header(ui, "Input");

            let is_loopback = status.source == Source::Loopback;
            let is_mic = status.source == Source::Mic;
            let is_media = !is_loopback && !is_mic;

            let btn_w3 = ((avail_w - spacing * 2.0) / 3.0).floor();

            if draw_input_button(ui, "Media##input", is_media, palette, [btn_w3, 0.0]) && !is_media
            {
                let mut engine = shared.audio.lock().expect("audio engine poisoned");
                engine.stop();
                if let Ok(mut status_lock) = shared.status.lock() {
                    status_lock.source = Source::File;
                    status_lock.playing = false;
                    status_lock.track = String::new();
                    status_lock.sample_rate = 0;
                    status_lock.channels = 0;
                    status_lock.codec = String::new();
                    status_lock.elapsed = 0.0;
                    status_lock.duration = None;
                }
                logger::info("Switched input to Media");
            }
            ui.same_line();
            if draw_input_button(ui, "Loopback##input", is_loopback, palette, [btn_w3, 0.0])
                && !is_loopback
            {
                let mut engine = shared.audio.lock().expect("audio engine poisoned");
                match engine.start_loopback() {
                    Ok(()) => {
                        logger::info("Loopback capture started");
                        if let Ok(mut status_lock) = shared.status.lock() {
                            *status_lock = PlaybackStatus {
                                playing: true,
                                source: Source::Loopback,
                                track: "System Audio".to_string(),
                                sample_rate: engine.sample_rate(),
                                preset_name: status.preset_name.clone(),
                                preset_type: status.preset_type.clone(),
                                preset_index: status.preset_index,
                                preset_count: status.preset_count,
                                preset_names: status.preset_names.clone(),
                                playlist: status.playlist.clone(),
                                playlist_index: status.playlist_index,
                                volume: status.volume,
                                preset_repeat: status.preset_repeat,
                                preset_shuffle: status.preset_shuffle,
                                beat_cuts: status.beat_cuts,
                                dev_mode_active: status.dev_mode_active,
                                preset_root: status.preset_root.clone(),
                                transition_speed: status.transition_speed,
                                ..PlaybackStatus::default()
                            };
                        }
                    }
                    Err(e) => {
                        logger::error(format!("Loopback failed: {e}"));
                        *status_notice = Some(loopback_error_notice(&e).to_string());
                    }
                }
            }
            ui.same_line();
            if draw_input_button(ui, "Mic##input", is_mic, palette, [btn_w3, 0.0]) && !is_mic {
                let mut engine = shared.audio.lock().expect("audio engine poisoned");
                match engine.start_mic_input() {
                    Ok(()) => {
                        logger::info("Microphone capture started");
                        if let Ok(mut status_lock) = shared.status.lock() {
                            *status_lock = PlaybackStatus {
                                playing: true,
                                source: Source::Mic,
                                track: "Microphone".to_string(),
                                sample_rate: engine.sample_rate(),
                                preset_name: status.preset_name.clone(),
                                preset_type: status.preset_type.clone(),
                                preset_index: status.preset_index,
                                preset_count: status.preset_count,
                                preset_names: status.preset_names.clone(),
                                playlist: status.playlist.clone(),
                                playlist_index: status.playlist_index,
                                volume: status.volume,
                                preset_repeat: status.preset_repeat,
                                preset_shuffle: status.preset_shuffle,
                                beat_cuts: status.beat_cuts,
                                dev_mode_active: status.dev_mode_active,
                                preset_root: status.preset_root.clone(),
                                transition_speed: status.transition_speed,
                                ..PlaybackStatus::default()
                            };
                        }
                    }
                    Err(e) => {
                        logger::error(format!("Mic input failed: {e}"));
                        *status_notice = Some(mic_error_notice(&e).to_string());
                    }
                }
            }

            ui.spacing();

            // ---- Media section ----------------------------------------
            centered_section_header(ui, "Media");

            ui.with_disabled_if(!is_media, || {
                let avail_w = ui.content_region_avail()[0];
                let spacing = ui.clone_style().item_spacing()[0];
                let btn_w2 = ((avail_w - spacing) * 0.5).floor();

                if ui.button_with_size("Load File##media", [btn_w2, 0.0]) {
                    let shared = shared.clone();
                    actions.dialog = Some(DialogRequest::open_file(
                        "Load media or playlist",
                        vec![DialogFilter::new(
                            "Media (audio / playlist)",
                            &[
                                "mp3", "flac", "wav", "ogg", "m4a", "mp4", "aac", "mod", "xm",
                                "s3m", "it", "sid", "m3u",
                            ],
                        )],
                        move |picked| match picked {
                            Some(path) => {
                                let path_str = path.to_string_lossy().to_string();
                                if path
                                    .extension()
                                    .is_some_and(|e| e.eq_ignore_ascii_case("m3u"))
                                {
                                    let files = scan::parse_m3u(&path);
                                    if files.is_empty() {
                                        logger::warning(format!(
                                            "Playlist {} contained no playable entries",
                                            path.display()
                                        ));
                                    } else {
                                        logger::info(format!(
                                            "Queueing {} entries from playlist",
                                            files.len()
                                        ));
                                        load_playlist(&shared, files, 0);
                                    }
                                } else {
                                    load_and_play(&shared, &path_str);
                                }
                            }
                            None => logger::debug("Load cancelled"),
                        },
                    ));
                }
                ui.same_line();
                if ui.button_with_size("Load Folder##media", [btn_w2, 0.0]) {
                    let shared = shared.clone();
                    actions.dialog = Some(DialogRequest::open_folder(
                        "Load folder of media",
                        move |picked| match picked {
                            Some(dir) => {
                                let files = scan::scan_audio_files(&dir, true);
                                if files.is_empty() {
                                    logger::warning(format!(
                                        "No supported audio files in {}",
                                        dir.display()
                                    ));
                                } else {
                                    logger::info(format!(
                                        "Queueing {} file(s) from folder",
                                        files.len()
                                    ));
                                    load_playlist(&shared, files, 0);
                                }
                            }
                            None => logger::debug("Load Folder cancelled"),
                        },
                    ));
                }

                // Transport row: Play/Pause, Stop, Prev, Next
                let btn_w4 = ((avail_w - spacing * 3.0) / 4.0).floor();
                let play_label = if status.playing {
                    "Pause##media"
                } else {
                    "Play##media"
                };
                if ui.button_with_size(play_label, [btn_w4, 0.0]) {
                    let mut engine = shared.audio.lock().expect("audio engine poisoned");
                    if status.playing {
                        engine.pause();
                    } else if let Err(e) = engine.play() {
                        logger::warning(format!("Play failed: {e}"));
                    }
                }
                ui.same_line();
                if ui.button_with_size("Stop##media", [btn_w4, 0.0]) {
                    let mut engine = shared.audio.lock().expect("audio engine poisoned");
                    engine.stop();
                }
                ui.same_line();
                if ui.button_with_size("|< Prev##media", [btn_w4, 0.0])
                    && let Ok(mut c) = shared.commands.lock()
                {
                    c.prev_track = true;
                }
                ui.same_line();
                if ui.button_with_size("Next >|##media", [btn_w4, 0.0])
                    && let Ok(mut c) = shared.commands.lock()
                {
                    c.next_track = true;
                }

                // Modes row: Shuffle, Repeat
                let shuf_label = if status.shuffle {
                    "Shuffle: On##media_shuffle"
                } else {
                    "Shuffle: Off##media_shuffle"
                };
                if ui.button_with_size(shuf_label, [btn_w2, 0.0])
                    && let Ok(mut c) = shared.commands.lock()
                {
                    c.toggle_shuffle = true;
                }
                ui.same_line();
                let repeat_label = match status.repeat_mode {
                    1 => "Repeat: All##media_repeat",
                    2 => "Repeat: One##media_repeat",
                    _ => "Repeat: Off##media_repeat",
                };
                if ui.button_with_size(repeat_label, [btn_w2, 0.0])
                    && let Ok(mut c) = shared.commands.lock()
                {
                    c.cycle_repeat = true;
                }

                // Volume slider with title above
                centered_text(ui, "Volume");
                ui.set_next_item_width(-1.0);
                let mut vol = (status.volume * 100.0).round();
                ui.slider_f32("##volume", &mut vol, 0.0, 100.0);
                if ui.is_item_edited() {
                    let mut engine = shared.audio.lock().expect("audio engine poisoned");
                    engine.set_volume(vol / 100.0);
                    if let Ok(mut status_lock) = shared.status.lock() {
                        status_lock.volume = vol / 100.0;
                    }
                }

                // Queue browser if non-empty — auto-expands with panel height
                // while reserving comfortable room for the Presets section below.
                if !status.playlist.is_empty() {
                    centered_text(ui, format!("Queue ({} tracks)", status.playlist.len()));
                    let avail_y = ui.content_region_avail()[1];
                    let frame_h = ui.frame_height_with_spacing();
                    let text_h = ui.text_line_height_with_spacing();
                    let err_h = if status.last_error.is_some() {
                        text_h * 3.0
                    } else {
                        0.0
                    };
                    // Fixed chrome of the Presets section below:
                    // spacing + header + Open row + Prev/Next + Advance/Shuffle + error.
                    let presets_chrome = frame_h * 4.5 + text_h * 2.0 + err_h;
                    let shared_list_h = (avail_y - presets_chrome).max(180.0);
                    let queue_h = (shared_list_h * 0.45).max(90.0);
                    ui.list_box_config("##queue")
                        .size([avail_w, queue_h])
                        .build(ui, || {
                            for (i, track) in status.playlist.iter().enumerate() {
                                let label = format!(
                                    "{}. {}",
                                    i + 1,
                                    std::path::Path::new(track)
                                        .file_stem()
                                        .map(|s| s.to_string_lossy().to_string())
                                        .unwrap_or_else(|| track.clone())
                                );
                                let clicked = ui
                                    .selectable_config(label.as_str())
                                    .selected(i == status.playlist_index)
                                    .build();
                                if clicked && let Ok(mut c) = shared.commands.lock() {
                                    c.playlist_play = Some(i);
                                }
                            }
                        });
                }
            });

            ui.spacing();

            // ---- Presets section --------------------------------------
            centered_section_header(ui, "Presets");

            let btn_w2 = ((avail_w - spacing) * 0.5).floor();

            if ui.button_with_size("Open File##presets", [btn_w2, 0.0]) {
                let shared = shared.clone();
                actions.dialog = Some(DialogRequest::open_file(
                    "Open preset file",
                    vec![DialogFilter::new(
                        "Presets",
                        &["wgsl", "fs", "json", "milk", "zip"],
                    )],
                    move |picked| match picked {
                        Some(path) => {
                            if let Ok(mut c) = shared.commands.lock() {
                                c.presets_add = Some(vec![path]);
                            }
                        }
                        None => logger::debug("Open Preset cancelled"),
                    },
                ));
            }
            ui.same_line();
            if ui.button_with_size("Open Folder##presets", [btn_w2, 0.0]) {
                let shared = shared.clone();
                let overlay = Arc::clone(overlay);
                actions.dialog = Some(DialogRequest::open_folder(
                    "Open preset folder",
                    move |picked| match picked {
                        Some(dir) => {
                            let dir_str = dir.to_string_lossy().to_string();
                            if let Ok(mut c) = shared.commands.lock() {
                                c.preset_root_set = Some(dir);
                            }
                            if let Ok(mut state) = overlay.lock() {
                                state.pending_preset_dir = Some(dir_str);
                            }
                        }
                        None => logger::debug("Open Folder cancelled"),
                    },
                ));
            }

            if ui.button_with_size("< Prev Preset##presets", [btn_w2, 0.0])
                && let Ok(mut commands) = shared.commands.lock()
            {
                commands.preset_dir -= 1;
            }
            ui.same_line();
            if ui.button_with_size("Next Preset >##presets", [btn_w2, 0.0])
                && let Ok(mut commands) = shared.commands.lock()
            {
                commands.preset_dir += 1;
            }

            // Preset browser list box — auto-expands to fill remaining panel height.
            let footer_h = ui.frame_height_with_spacing()
                + if status.last_error.is_some() {
                    ui.text_line_height_with_spacing() * 3.0
                } else {
                    0.0
                };
            let presets_h = (ui.content_region_avail()[1] - footer_h).max(90.0);
            ui.list_box_config("##presets")
                .size([avail_w, presets_h])
                .build(ui, || {
                    for (i, name) in status.preset_names.iter().enumerate() {
                        let clicked = ui
                            .selectable_config(name.as_str())
                            .selected(i == status.preset_index)
                            .build();
                        if clicked && let Ok(mut commands) = shared.commands.lock() {
                            commands.preset_set = Some(i);
                        }
                    }
                });

            if let Some(err) = &status.last_error {
                ui.text_colored([1.0, 0.35, 0.35, 1.0], "Last error:");
                ui.text_wrapped(err);
            }

            let adv_label = if status.preset_repeat == "Off" {
                "Advance: Off##preset_advance"
            } else {
                "Advance: On##preset_advance"
            };
            if ui.button_with_size(adv_label, [btn_w2, 0.0])
                && let Ok(mut c) = shared.commands.lock()
            {
                c.cycle_preset_repeat = true;
            }
            ui.same_line();
            let shuf_label = if status.preset_shuffle {
                "Shuffle: On##preset_shuffle"
            } else {
                "Shuffle: Off##preset_shuffle"
            };
            if ui.button_with_size(shuf_label, [btn_w2, 0.0])
                && let Ok(mut c) = shared.commands.lock()
            {
                c.toggle_preset_shuffle = true;
            }
        });
}

// ---------------------------------------------------------------------------
// Settings window
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_settings_window(
    ui: &Ui,
    shared: &Shared,
    state: &mut OverlayState,
    config: &Config,
    refresh_hz: f32,
    status: &PlaybackStatus,
    actions: &mut UiActions,
    pos: [f32; 2],
    size: [f32; 2],
) {
    ui.window("Settings")
        .flags(
            WindowFlags::NO_COLLAPSE
                | WindowFlags::NO_SAVED_SETTINGS
                | WindowFlags::NO_MOVE
                | WindowFlags::NO_RESIZE
                | WindowFlags::NO_NAV
                | WindowFlags::NO_FOCUS_ON_APPEARING,
        )
        .position(pos, Condition::Always)
        .size(size, Condition::Always)
        .bg_alpha(0.85)
        .build(|| {
            let avail_w = ui.content_region_avail()[0];
            let spacing = ui.clone_style().item_spacing()[0];
            let btn_w2 = ((avail_w - spacing) * 0.5).floor();

            // ---- Presets & Transitions --------------------------------
            centered_section_header(ui, "Presets & Transitions");

            centered_text(ui, "Transition Speed");
            const TS_ITEMS: [&str; 4] = ["Slow", "Standard", "Fast", "Random"];
            let ts_selected = TS_ITEMS
                .iter()
                .position(|s| *s == status.transition_speed)
                .unwrap_or(3);
            let mut ts = ts_selected;
            ui.set_next_item_width(-1.0);
            if ui.combo("##transition_speed", &mut ts, &TS_ITEMS, |item: &&str| {
                std::borrow::Cow::from(*item)
            }) {
                let value = TS_ITEMS[ts].to_lowercase();
                if let Ok(mut settings) = shared.settings.lock() {
                    settings.transition_speed = parse_transition_speed(&value);
                }
                actions.transition_speed = Some(value);
            }

            centered_text(ui, "Advance Interval");
            let mut interval = (config.preset_interval as i32).clamp(5, 120);
            ui.set_next_item_width(-1.0);
            if ui.slider_i32("##advance_interval", &mut interval, 5, 120) {
                actions.preset_interval = Some(interval as u64);
                if let Ok(mut settings) = shared.settings.lock() {
                    settings.preset_interval_secs = interval as u64;
                }
            }

            let hard_cuts_on = status.beat_cuts != "Off";
            let hard_label = if hard_cuts_on {
                "Hard Cuts: On"
            } else {
                "Hard Cuts: Off"
            };
            if ui.button_with_size(hard_label, [btn_w2, 0.0]) {
                let next_on = !hard_cuts_on;
                if let Ok(mut c) = shared.commands.lock() {
                    c.beat_mode_set = Some(if next_on {
                        gviz_viz::engine::BeatCutMode::HardCut
                    } else {
                        gviz_viz::engine::BeatCutMode::Off
                    });
                }
                actions.hard_cuts = Some(next_on);
            }
            ui.same_line();
            let dev_label = if status.dev_mode_active {
                "Hot Reload: On"
            } else {
                "Hot Reload: Off"
            };
            if ui.button_with_size(dev_label, [btn_w2, 0.0]) {
                if let Ok(mut c) = shared.commands.lock() {
                    c.toggle_dev_mode = true;
                }
                actions.dev_mode = Some(!status.dev_mode_active);
            }

            ui.spacing();
            // ---- Display & Graphics -----------------------------------
            centered_section_header(ui, "Display & Graphics");

            centered_text(ui, "VSync Mode");
            const VSYNC_ITEMS: [&str; 3] = [
                "Standard VSync (FIFO)",
                "Fast VSync (Mailbox)",
                "VSync Off (Immediate)",
            ];
            let mut selected = (config.vsync_mode.clamp(0, VSYNC_ITEMS.len() as i32 - 1)) as usize;
            ui.set_next_item_width(-1.0);
            if ui.combo(
                "##vsync_mode",
                &mut selected,
                &VSYNC_ITEMS,
                |item: &&str| std::borrow::Cow::from(*item),
            ) {
                actions.vsync_mode = Some(selected as i32);
            }

            centered_text(ui, "Target FPS");
            let max_fps = if refresh_hz > 0.0 {
                (refresh_hz.round() as i32).max(30)
            } else {
                240
            };
            const MIN_FPS: i32 = 30;
            let mut fps = if config.target_fps <= 0 {
                max_fps
            } else {
                config.target_fps.clamp(MIN_FPS, max_fps)
            };
            ui.set_next_item_width(-1.0);
            if ui.slider_i32("##target_fps", &mut fps, MIN_FPS, max_fps) {
                actions.target_fps = Some(fps);
            }

            if refresh_hz > 0.0 {
                centered_text(ui, format!("Display refresh: {refresh_hz:.1} Hz"));
            }

            centered_text(ui, "Render Resolution");
            const RES_ITEMS: [(&str, u32); 4] = [
                ("Native", 0),
                ("1440p", 1440),
                ("1080p", 1080),
                ("720p", 720),
            ];
            let mut res_selected = RES_ITEMS
                .iter()
                .position(|(_, h)| *h == config.max_render_height)
                .unwrap_or(0);
            ui.set_next_item_width(-1.0);
            if ui.combo(
                "##render_res",
                &mut res_selected,
                &RES_ITEMS,
                |item: &(&str, u32)| std::borrow::Cow::from(item.0),
            ) {
                let cap = RES_ITEMS[res_selected].1;
                actions.max_render_height = Some(cap);
                if let Ok(mut settings) = shared.settings.lock() {
                    settings.max_render_height = cap;
                }
                logger::info(format!(
                    "Render resolution cap set to {}",
                    RES_ITEMS[res_selected].0
                ));
            }

            centered_text(ui, "Theme");
            let themes = gviz_shell::ui::THEMES;
            let mut theme_selected = themes
                .iter()
                .position(|t| t.id.eq_ignore_ascii_case(&config.theme))
                .unwrap_or(0);
            ui.set_next_item_width(-1.0);
            if ui.combo(
                "##ui_theme",
                &mut theme_selected,
                themes,
                |item: &gviz_shell::ui::ThemePalette| std::borrow::Cow::from(item.label),
            ) {
                let picked = themes[theme_selected];
                actions.theme = Some(picked.id.to_string());
                logger::info(format!("UI theme set to {}", picked.label));
            }

            ui.spacing();
            // ---- Audio & Analysis -------------------------------------
            centered_section_header(ui, "Audio & Analysis");

            centered_text(ui, "FFT Sensitivity");
            let mut sensitivity = config.sensitivity.clamp(0.0, 2.0);
            ui.set_next_item_width(-1.0);
            if ui.slider_f32("##fft_sensitivity", &mut sensitivity, 0.0, 2.0) {
                actions.sensitivity = Some(sensitivity);
                if let Ok(mut settings) = shared.settings.lock() {
                    settings.sensitivity = sensitivity;
                }
            }
            if ui.is_item_deactivated_after_edit() {
                logger::info(format!("Sensitivity set to {sensitivity:.2}"));
            }

            if ui.button_with_size("SID Songlengths DB", [avail_w, 0.0]) {
                actions.dialog = Some(DialogRequest::open_file(
                    "HVSC Songlengths database",
                    vec![DialogFilter::new("Songlengths", &["txt", "dat"])],
                    move |picked| {
                        if let Some(path) = picked {
                            gviz_viz::audio::set_custom_songlengths_path(path);
                            logger::info("SID songlengths database path set");
                        }
                    },
                ));
            }

            ui.spacing();
            // ---- Diagnostics ------------------------------------------
            centered_section_header(ui, "Diagnostics");

            let chk_label = "Debug Log Console";
            let chk_w = ui.frame_height() + spacing + ui.calc_text_size(chk_label)[0];
            let offset = ((avail_w - chk_w) * 0.5).max(0.0);
            if offset > 0.0 {
                let pos = ui.cursor_pos();
                ui.set_cursor_pos([pos[0] + offset, pos[1]]);
            }
            ui.checkbox(chk_label, &mut state.show_log_console);
        });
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

/// Startup-only preset directory override (`--preset`, alias `--presets`), consulted by the
/// stage factory before persisted config defaults.
static PRESET_DIR_OVERRIDE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static INTERVAL_OVERRIDE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
static TRANSITION_OVERRIDE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static HARD_CUTS_OVERRIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Short ASCII toast message when loopback capture fails (Dear ImGui's default
/// font is ASCII-only, so avoid em-dashes which render as `?`).
fn loopback_error_notice(err: &gviz_viz::audio::PlayerError) -> &'static str {
    match err {
        gviz_viz::audio::PlayerError::LoopbackUnsupportedWsl => {
            "Loopback not supported on WSL - use Media or Mic"
        }
        gviz_viz::audio::PlayerError::NoDevice => "Loopback unavailable: no audio output device",
        _ => "Loopback unavailable - see Debug Log Console",
    }
}

/// Short ASCII toast message when microphone capture fails. The full OS/CoreAudio
/// error is logged to the Debug Log Console rather than overflowing the toast.
fn mic_error_notice(err: &gviz_viz::audio::PlayerError) -> &'static str {
    match err {
        gviz_viz::audio::PlayerError::NoInputDevice => "Mic unavailable: no audio input device",
        _ => "Mic unavailable - see Debug Log Console",
    }
}

fn parse_transition_speed(s: &str) -> gviz_viz::renderer::TransitionSpeed {
    use gviz_viz::renderer::TransitionSpeed;
    match s.to_lowercase().as_str() {
        "slow" => TransitionSpeed::Slow,
        "standard" => TransitionSpeed::Standard,
        "fast" => TransitionSpeed::Fast,
        "random" => TransitionSpeed::Random,
        other => other
            .parse::<f32>()
            .map(TransitionSpeed::Custom)
            .unwrap_or(TransitionSpeed::Random),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ui_mode_cycle_order() {
        let mut mode = UiMode::InfoBarOnly;
        assert!(mode.show_info_bar());
        assert!(!mode.show_media_presets());
        assert!(!mode.show_settings());

        mode = mode.next();
        assert_eq!(mode, UiMode::InfoBarAndMediaPresets);
        assert!(mode.show_info_bar());
        assert!(mode.show_media_presets());
        assert!(!mode.show_settings());

        mode = mode.next();
        assert_eq!(mode, UiMode::All);
        assert!(mode.show_info_bar());
        assert!(mode.show_media_presets());
        assert!(mode.show_settings());

        mode = mode.next();
        assert_eq!(mode, UiMode::None);
        assert!(!mode.show_info_bar());
        assert!(!mode.show_media_presets());
        assert!(!mode.show_settings());

        mode = mode.next();
        assert_eq!(mode, UiMode::InfoBarOnly);
    }

    #[test]
    fn animation_helpers() {
        let mut val = 0.0;
        advance_anim(&mut val, 1.0, 0.5);
        assert_eq!(val, 0.5);
        advance_anim(&mut val, 1.0, 0.6);
        assert_eq!(val, 1.0);

        advance_anim(&mut val, 0.0, 0.4);
        assert_eq!(val, 0.6);
        advance_anim(&mut val, 0.0, 0.8);
        assert_eq!(val, 0.0);

        assert_eq!(ease_out_cubic(0.0), 0.0);
        assert_eq!(ease_out_cubic(1.0), 1.0);
        assert!(ease_out_cubic(0.5) > 0.5);
    }

    #[test]
    fn audio_error_notices_are_concise_ascii() {
        use gviz_viz::audio::PlayerError;
        let notices = [
            loopback_error_notice(&PlayerError::LoopbackUnsupportedWsl),
            loopback_error_notice(&PlayerError::NoDevice),
            loopback_error_notice(&PlayerError::BuildStream("verbose".into())),
            mic_error_notice(&PlayerError::NoInputDevice),
            mic_error_notice(&PlayerError::BuildStream("verbose coreaudio err".into())),
        ];
        for msg in notices {
            assert!(msg.is_ascii(), "ImGui toast must be ASCII: {msg}");
            assert!(!msg.contains("verbose"), "toast should stay concise: {msg}");
        }
        assert_eq!(
            loopback_error_notice(&PlayerError::LoopbackUnsupportedWsl),
            "Loopback not supported on WSL - use Media or Mic"
        );
        assert_eq!(
            mic_error_notice(&PlayerError::NoInputDevice),
            "Mic unavailable: no audio input device"
        );
    }
}
