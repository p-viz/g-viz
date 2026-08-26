//! g-viz application entry point.
//!
//! Wires the shell's window/ImGui loop to the visualization stage and draws
//! the overlay UI: transport controls, preset browser, settings and the
//! ring-buffer log console. Media loads via the path field or by dropping
//! files onto the window.

use anyhow::Result;
use dear_imgui_rs::{Condition, Ui};
use gviz_shell::app::{Application, KeyActions, UiActions};
use gviz_shell::config::Config;
use gviz_shell::logger::{self, LogLevel};
use gviz_viz::audio::{AudioEngine, scan};
use gviz_viz::stage::{PlaybackStatus, Source, StageCommands, StageLinks, StageSettings, VizStage};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

mod info_bar;
mod keys;

/// Seek step for `[` / `]` (t-viz AUDIO-04 parity).
const SEEK_STEP_SECS: f64 = 5.0;

/// Guards against opening multiple native file dialogs simultaneously.
static DIALOG_ACTIVE: AtomicBool = AtomicBool::new(false);

struct DialogGuard;

impl Drop for DialogGuard {
    fn drop(&mut self) {
        DIALOG_ACTIVE.store(false, Ordering::SeqCst);
    }
}

/// Dispatches a native file dialog on a background worker thread so the main
/// SDL/render loop continues uninterrupted (preventing UI freezes and OS
/// non-responsive prompts).
fn spawn_dialog<F>(f: F)
where
    F: FnOnce() + Send + 'static,
{
    if DIALOG_ACTIVE
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        logger::debug("File dialog already active; ignoring request");
        return;
    }

    if let Err(e) = std::thread::Builder::new()
        .name("gviz-file-dialog".to_string())
        .spawn(move || {
            let _guard = DialogGuard;
            f();
        })
    {
        logger::error(format!("Failed to spawn file dialog thread: {e}"));
        DIALOG_ACTIVE.store(false, Ordering::SeqCst);
    }
}

/// Overlay UI state shared between frames.
struct OverlayState {
    show_log_console: bool,
    media_path: String,
    /// Bottom metadata info bar visibility (`i` toggles).
    show_info_bar: bool,
    /// Accumulated animation clock for field cycling + marquee.
    info_time: f32,
    /// Pending preset directory selected via async folder dialog.
    pending_preset_dir: Option<String>,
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
    let mut engine = shared.audio.lock().expect("audio engine mutex poisoned");
    if let Err(e) = engine.seek(Duration::from_secs_f64(seconds.max(0.0))) {
        logger::warning(format!("Seek failed: {e}"));
    } else if let Ok(mut status) = shared.status.lock() {
        status.elapsed = seconds.max(0.0);
    }
}

fn fmt_time(secs: f64) -> String {
    let total = secs.max(0.0).floor() as u64;
    format!("{:02}:{:02}", total / 60, total % 60)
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
        Command::Quit => KeyActions { quit: true },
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
        Command::ToggleInfo => {
            if let Ok(mut state) = overlay.lock() {
                state.show_info_bar = !state.show_info_bar;
                logger::debug(format!(
                    "Info bar {}",
                    if state.show_info_bar {
                        "shown"
                    } else {
                        "hidden"
                    }
                ));
            }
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
        status: Arc::new(Mutex::new(PlaybackStatus::default())),
        settings: Arc::new(Mutex::new(StageSettings::default())),
        commands: Arc::new(Mutex::new(StageCommands::default())),
    };

    let overlay = Arc::new(Mutex::new(OverlayState {
        show_log_console: false,
        media_path: String::new(),
        show_info_bar: true,
        info_time: 0.0,
        pending_preset_dir: None,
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
            let status_snapshot = draw_shared
                .status
                .lock()
                .expect("status mutex poisoned")
                .clone();

            // Info bar first so the movable windows layer above it.
            if state.show_info_bar {
                state.info_time += delta;
                info_bar::draw_info_bar(ui, &status_snapshot, state.info_time);
            }

            draw_transport_window(
                ui,
                &draw_shared,
                &draw_overlay,
                &mut state,
                &status_snapshot,
            );
            draw_settings_window(
                ui,
                &draw_shared,
                &draw_overlay,
                &mut state,
                config,
                refresh_hz,
                &status_snapshot,
                &mut actions,
            );
            if state.show_log_console {
                draw_log_console(ui, &mut state.show_log_console);
            }

            actions
        },
    );

    let stage_links = shared.links();
    let stage_factory = Box::new(move |device, queue, format, size, config: &Config| {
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
        }
        Ok(VizStage::new(
            device,
            queue,
            format,
            size,
            gviz_viz::stage::VizConfig {
                sensitivity: config.sensitivity,
                preset_dir: std::path::PathBuf::from(preset_dir),
                dev_mode: config.dev_mode,
                preset_interval_secs: interval,
                transition_speed,
                hard_cuts: *HARD_CUTS_OVERRIDE.get().unwrap_or(&config.hard_cuts),
                glitch_cuts: *GLITCH_CUTS_OVERRIDE.get().unwrap_or(&config.glitch_cuts),
            },
            stage_links,
        ))
    });

    // Files dropped onto the window load immediately (as a one-track queue).
    let drop_shared = shared.clone();
    let on_drop = Box::new(move |path: &str| {
        load_and_play(&drop_shared, path);
    });

    // Optional overrides: gviz [--media <path>|<folder>] [--presets <dir>] [--auto-switch <secs>]
    //   [--interval <secs>] [--transition <slow|standard|fast|random|ms>] [--hard-cuts] [--glitch-cuts]
    //   [--songlengths <HVSC Songlengths.txt>]
    let mut args = std::env::args().skip(1);
    let mut pending_media: Option<String> = None;
    let mut pending_presets: Option<String> = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--media" => pending_media = args.next(),
            "--presets" => pending_presets = args.next(),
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
            "--glitch-cuts" => {
                GLITCH_CUTS_OVERRIDE
                    .set(true)
                    .expect("glitch cuts set once");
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
    app.set_on_file_drop(on_drop);

    // Keyboard shortcuts (t-viz keymap parity) drive the same command
    // channel as the UI buttons.
    let key_shared = shared.clone();
    let key_overlay = Arc::clone(&overlay);
    app.set_on_key(Box::new(move |code, mods| {
        match keys::map_key(code, mods) {
            Some(cmd) => handle_key_command(&key_shared, &key_overlay, cmd),
            None => KeyActions::default(),
        }
    }));

    let result = app.run();
    // Ordered teardown regardless of loop outcome.
    app.shutdown();
    result
}

// ---------------------------------------------------------------------------
// Transport window
// ---------------------------------------------------------------------------

fn draw_transport_window(
    ui: &Ui,
    shared: &Shared,
    overlay: &Arc<Mutex<OverlayState>>,
    state: &mut OverlayState,
    status: &PlaybackStatus,
) {
    ui.window("Transport")
        .size([420.0, 0.0], Condition::FirstUseEver)
        .build(|| {
            let source_label = match status.source {
                Source::File => "File",
                Source::Loopback => "Loopback",
                Source::Mic => "Mic",
                Source::None => "Idle",
            };
            ui.text(format!("[{source_label}] {}", status.track));
            ui.text(format!(
                "{} / {}   {} Hz{}",
                fmt_time(status.elapsed),
                status
                    .duration
                    .map(fmt_time)
                    .unwrap_or_else(|| "--:--".to_string()),
                status.sample_rate,
                if status.playing { "  >" } else { "" }
            ));

            ui.separator();

            // Seek slider — commits on release (deactivated-after-edit).
            let max = status.duration.unwrap_or(0.0).max(1.0) as f32;
            let mut v = status.elapsed as f32;
            ui.slider_f32("Seek", &mut v, 0.0, max);
            if ui.is_item_deactivated_after_edit() {
                seek_to(shared, v as f64);
            }

            if ui.button(if status.playing { "Pause" } else { "Play" }) {
                let mut engine = shared.audio.lock().expect("audio engine poisoned");
                if status.playing {
                    engine.pause();
                } else if let Err(e) = engine.play() {
                    logger::warning(format!("Play failed: {e}"));
                }
            }
            ui.same_line();
            if ui.button("-5s") {
                let elapsed = shared.status.lock().map(|s| s.elapsed).unwrap_or(0.0);
                seek_to(shared, elapsed - SEEK_STEP_SECS);
            }
            ui.same_line();
            if ui.button("+5s") {
                let elapsed = shared.status.lock().map(|s| s.elapsed).unwrap_or(0.0);
                seek_to(shared, elapsed + SEEK_STEP_SECS);
            }
            ui.same_line();
            if ui.button("Stop") {
                let mut engine = shared.audio.lock().expect("audio engine poisoned");
                engine.stop();
            }

            // Playlist transport + modes.
            if ui.button("|< Prev")
                && let Ok(mut c) = shared.commands.lock()
            {
                c.prev_track = true;
            }
            ui.same_line();
            if ui.button("Next >|")
                && let Ok(mut c) = shared.commands.lock()
            {
                c.next_track = true;
            }
            ui.same_line();
            let shuf_label = if status.shuffle {
                "Shuffle: On"
            } else {
                "Shuffle: Off"
            };
            if ui.button(shuf_label)
                && let Ok(mut c) = shared.commands.lock()
            {
                c.toggle_shuffle = true;
            }
            ui.same_line();
            let repeat_label = match status.repeat_mode {
                1 => "Repeat: All",
                2 => "Repeat: One",
                _ => "Repeat: Off",
            };
            if ui.button(repeat_label)
                && let Ok(mut c) = shared.commands.lock()
            {
                c.cycle_repeat = true;
            }

            // Queue browser.
            if !status.playlist.is_empty() {
                ui.separator();
                ui.text(format!("Queue ({} tracks)", status.playlist.len()));
                ui.list_box_config("##queue")
                    .size([0.0, 140.0])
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

            ui.separator();

            const MEDIA_FILTER: &str = "Media (audio / playlist)";
            if ui.button("Load…") {
                let shared = shared.clone();
                let overlay = Arc::clone(overlay);
                spawn_dialog(move || {
                    let picked = rfd::FileDialog::new()
                        .add_filter(
                            MEDIA_FILTER,
                            &[
                                "mp3", "flac", "wav", "ogg", "m4a", "mp4", "aac", "mod", "xm",
                                "s3m", "it", "sid", "m3u",
                            ],
                        )
                        .set_title("Load media or playlist")
                        .pick_file();
                    match picked {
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
                            if let Ok(mut state) = overlay.lock() {
                                state.media_path = path_str;
                            }
                        }
                        None => logger::debug("Load cancelled"),
                    }
                });
            }
            ui.same_line();
            if ui.button("Load Folder…") {
                let shared = shared.clone();
                let overlay = Arc::clone(overlay);
                spawn_dialog(move || {
                    let picked = rfd::FileDialog::new()
                        .set_title("Load folder of media")
                        .pick_folder();
                    match picked {
                        Some(dir) => {
                            let dir_str = dir.to_string_lossy().to_string();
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
                            if let Ok(mut state) = overlay.lock() {
                                state.media_path = dir_str;
                            }
                        }
                        None => logger::debug("Load Folder cancelled"),
                    }
                });
            }

            // Manual path entry stays as a fallback for network shares etc.
            ui.set_next_item_width(-70.0);
            let mut path = state.media_path.clone();
            if ui.input_text("##media_path", &mut path).build() {
                state.media_path = path;
            }
            ui.same_line();
            if ui.button("Load Path") && !state.media_path.is_empty() {
                let p = std::path::PathBuf::from(&state.media_path);
                if p.is_dir() {
                    let files = scan::scan_audio_files(&p, true);
                    if files.is_empty() {
                        logger::warning(format!("No supported audio files in {}", p.display()));
                    } else {
                        load_playlist(shared, files, 0);
                    }
                } else {
                    load_and_play(shared, &state.media_path);
                }
            }

            if ui.button("Loopback") {
                let mut engine = shared.audio.lock().expect("audio engine poisoned");
                match engine.start_loopback() {
                    Ok(()) => {
                        logger::info("Loopback capture started");
                        if let Ok(mut status) = shared.status.lock() {
                            *status = PlaybackStatus {
                                playing: true,
                                source: Source::Loopback,
                                track: "System Audio".to_string(),
                                sample_rate: engine.sample_rate(),
                                ..PlaybackStatus::default()
                            };
                        }
                    }
                    Err(e) => logger::error(format!("Loopback failed: {e}")),
                }
            }
            ui.same_line();
            if ui.button("Mic") {
                let mut engine = shared.audio.lock().expect("audio engine poisoned");
                match engine.start_mic_input() {
                    Ok(()) => {
                        logger::info("Microphone capture started");
                        if let Ok(mut status) = shared.status.lock() {
                            *status = PlaybackStatus {
                                playing: true,
                                source: Source::Mic,
                                track: "Microphone".to_string(),
                                sample_rate: engine.sample_rate(),
                                ..PlaybackStatus::default()
                            };
                        }
                    }
                    Err(e) => logger::error(format!("Mic input failed: {e}")),
                }
            }

            ui.separator();
            ui.text("Drop an audio file onto the window to play it.");
            ui.text_wrapped(
                "Keys: p pause · s shuffle · r repeat · n/b track · [ ] seek \
                 · S/R preset · { } preset · i info bar · q quit",
            );
        });
}

// ---------------------------------------------------------------------------
// Preset browser + settings window
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn draw_settings_window(
    ui: &Ui,
    shared: &Shared,
    overlay: &Arc<Mutex<OverlayState>>,
    state: &mut OverlayState,
    config: &Config,
    refresh_hz: f32,
    status: &PlaybackStatus,
    actions: &mut UiActions,
) {
    ui.window("Presets && Settings")
        .size([420.0, 560.0], Condition::FirstUseEver)
        .build(|| {
            // ---- Preset loading (mirrors the media open-button pattern) --
            if ui.button("Open Preset…") {
                let shared = shared.clone();
                spawn_dialog(move || {
                    let picked = rfd::FileDialog::new()
                        .add_filter("Presets", &["wgsl", "fs", "json", "milk", "zip"])
                        .set_title("Open preset file")
                        .pick_file();
                    match picked {
                        Some(path) => {
                            if let Ok(mut c) = shared.commands.lock() {
                                c.presets_add = Some(vec![path]);
                            }
                        }
                        None => logger::debug("Open Preset cancelled"),
                    }
                });
            }
            ui.same_line();
            if ui.button("Open Folder…") {
                let shared = shared.clone();
                let overlay = Arc::clone(overlay);
                spawn_dialog(move || {
                    let picked = rfd::FileDialog::new()
                        .set_title("Open preset folder")
                        .pick_folder();
                    match picked {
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
                    }
                });
            }

            ui.text_wrapped(format!("Root: {}", status.preset_root));
            ui.text(format!(
                "Active ({} of {}): {}",
                status.preset_index + 1,
                status.preset_count.max(1),
                if status.preset_name.is_empty() {
                    "(loading)"
                } else {
                    &status.preset_name
                }
            ));

            if ui.button("< Prev Preset")
                && let Ok(mut commands) = shared.commands.lock()
            {
                commands.preset_dir -= 1;
            }
            ui.same_line();
            if ui.button("Next Preset >")
                && let Ok(mut commands) = shared.commands.lock()
            {
                commands.preset_dir += 1;
            }

            ui.separator();

            // Preset browser — click to activate.
            ui.list_box_config("##presets")
                .size([0.0, 220.0])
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

            ui.separator();

            // ---- Switching behaviour ------------------------------------
            ui.text(format!("Preset auto-advance: {}", status.preset_repeat));
            if ui.button("Cycle Advance Mode")
                && let Ok(mut c) = shared.commands.lock()
            {
                c.cycle_preset_repeat = true;
            }
            ui.same_line();
            if ui.button("Preset Shuffle")
                && let Ok(mut c) = shared.commands.lock()
            {
                c.toggle_preset_shuffle = true;
            }

            const TS_ITEMS: [&str; 4] = ["Slow", "Standard", "Fast", "Random"];
            let ts_selected = TS_ITEMS
                .iter()
                .position(|s| *s == status.transition_speed)
                .unwrap_or(3);
            let mut ts = ts_selected;
            if ui.combo("Transition Speed", &mut ts, &TS_ITEMS, |item: &&str| {
                std::borrow::Cow::from(*item)
            }) {
                let value = TS_ITEMS[ts].to_lowercase();
                if let Ok(mut settings) = shared.settings.lock() {
                    settings.transition_speed = parse_transition_speed(&value);
                }
                actions.transition_speed = Some(value);
            }

            let mut interval = config.preset_interval.min(120) as i32;
            if ui.slider_i32("Advance Interval", &mut interval, 0, 120) {
                let clamped = gviz_shell::config::clamp_preset_interval(interval as u64) as i32;
                // Snap UI to clamped value (2-4 snap to 5; 0/1 stay).
                if clamped != interval {
                    interval = clamped;
                }
                actions.preset_interval = Some(interval as u64);
                // Live: the stage re-reads settings each frame.
                if let Ok(mut settings) = shared.settings.lock() {
                    settings.preset_interval_secs = interval as u64;
                }
            }

            ui.separator();

            // ---- Beat cuts + hot reload ----------------------------------
            if ui.button(format!("Beat Cuts: {}", status.beat_cuts))
                && let Ok(mut c) = shared.commands.lock()
            {
                c.beat_mode_set = Some(match status.beat_cuts {
                    "Hard" => gviz_viz::engine::BeatCutMode::GlitchCut,
                    "Glitch" => gviz_viz::engine::BeatCutMode::Off,
                    _ => gviz_viz::engine::BeatCutMode::HardCut,
                });
            }
            ui.same_line();
            let dev_label = if status.dev_mode_active {
                "Hot Reload: On"
            } else {
                "Hot Reload: Off"
            };
            if ui.button(dev_label) {
                if let Ok(mut c) = shared.commands.lock() {
                    c.toggle_dev_mode = true;
                }
                actions.dev_mode = Some(!status.dev_mode_active);
            }

            ui.separator();

            // ---- Display / analysis --------------------------------------
            const VSYNC_ITEMS: [&str; 3] = [
                "Standard VSync (FIFO)",
                "Fast VSync (Mailbox)",
                "VSync Off (Immediate)",
            ];
            let mut selected = (config.vsync_mode.clamp(0, VSYNC_ITEMS.len() as i32 - 1)) as usize;
            if ui.combo("VSync Mode", &mut selected, &VSYNC_ITEMS, |item: &&str| {
                std::borrow::Cow::from(*item)
            }) {
                actions.vsync_mode = Some(selected as i32);
            }

            let mut fps = config.target_fps;
            // Plain slider + commit-on-change: applies live every drag frame
            // (the shell pacer picks it up immediately and persists).
            if ui.slider_i32("Target FPS Cap", &mut fps, 0, 360) {
                actions.target_fps = Some(fps);
            }

            let mut sensitivity = config.sensitivity;
            ui.slider_f32("FFT Sensitivity", &mut sensitivity, 0.1, 3.0);
            if ui.is_item_deactivated_after_edit() {
                actions.sensitivity = Some(sensitivity);
                if let Ok(mut settings) = shared.settings.lock() {
                    settings.sensitivity = sensitivity;
                }
                logger::info(format!("Sensitivity set to {sensitivity:.2}"));
            }

            ui.separator();

            // ---- SID songlengths database ---------------------------------
            if ui.button("SID Songlengths DB…") {
                spawn_dialog(move || {
                    let picked = rfd::FileDialog::new()
                        .add_filter("Songlengths", &["txt", "dat"])
                        .set_title("HVSC Songlengths database")
                        .pick_file();
                    if let Some(path) = picked {
                        gviz_viz::audio::set_custom_songlengths_path(path);
                        logger::info("SID songlengths database path set");
                    }
                });
            }

            ui.checkbox("Debug Log Console", &mut state.show_log_console);

            if refresh_hz > 0.0 {
                ui.text(format!("Display refresh: {refresh_hz:.1} Hz"));
            }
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

/// Startup-only preset directory override (`--presets`), consulted by the
/// stage factory before persisted config defaults.
static PRESET_DIR_OVERRIDE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static INTERVAL_OVERRIDE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
static TRANSITION_OVERRIDE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static HARD_CUTS_OVERRIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static GLITCH_CUTS_OVERRIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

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
