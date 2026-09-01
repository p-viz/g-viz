//! Bottom overlay info bar — unified t-viz/g-viz design.
//!
//! Mirrors t-viz's terminal info bar (`t-viz/src/transport/info_bar.rs`)
//! section-for-section on a single strip:
//!
//! ```text
//! Preset: ⟨scrolling name⟩      S R │ Audio: ⟨cycling tags⟩  [>] S ( ) 01:23 / 04:56  MP3  |  44100 Hz  |  Stereo
//! ```
//!
//! - Left 30 %: `Preset: ` prefix, marquee-scrolled preset name, right-aligned
//!   preset indicators (` S` shuffle, ` R` while auto-advance is Off).
//!   Registry errors replace this section (truncated, as in t-viz).
//! - Grey `│` separator, then the audio section: `Audio: ` prefix cycling the
//!   non-empty Track:/Album:/Artist: tags every [`FIELD_CYCLE_SECS`] with
//!   filename fallback ("No metadata" when idle), right-aligned playback
//!   indicator `[>]`/`[||]`, shuffle/repeat indicators, mm:ss / mm:ss, and
//!   the codec readout for file playback. Loopback/Mic collapse to
//!   `PASSTHROUGH` (no codec), matching t-viz. Progress bar is t-viz only;
//!   track time suffices for the GUI.
//!
//! Documented deviations: g-viz publishes no skipped-preset counter and has
//! no demo mode, so those t-viz message slots are absent; loading/quit states
//! are not published so the indicator is two-state. Progress bar omitted
//! (GUI track time suffices).
//!
//! Frame counts from t-viz (at 60 fps) become seconds/quantized frames so
//! behaviour is refresh-rate independent yet boundary-exact.

use dear_imgui_rs::{Condition, Ui, WindowFlags};
use gviz_viz::stage::{PlaybackStatus, Source};

/// Seconds each metadata field stays on screen (t-viz: 180 frames @ 60 fps).
pub const FIELD_CYCLE_SECS: f32 = 3.0;
/// Horizontal window padding assumed inside the strip (ImGui default ≈ 2×8 px).
const HPAD_TOTAL_PX: f32 = 16.0;

/// Glyph for the strip separator. Unicode when the font covers it, ASCII
/// fallback otherwise (missing glyphs render as '?' in ImGui, so width-
/// comparing against a literal '?' detects support).
pub struct BarGlyphs {
    pub separator: &'static str,
}

fn pick_glyphs(ui: &Ui) -> BarGlyphs {
    let supported = |ch: &str| ui.calc_text_size(ch)[0] - ui.calc_text_size("?")[0] > 0.01;
    if supported("│") {
        BarGlyphs { separator: "│" }
    } else {
        BarGlyphs { separator: "|" }
    }
}

const WHITE: [f32; 4] = [0.95, 0.95, 0.95, 1.0];
const GREY: [f32; 4] = [0.65, 0.65, 0.65, 1.0];

// ---------------------------------------------------------------------------
// Pure string builders — outputs byte-match t-viz's info bar compositions.
// ---------------------------------------------------------------------------

/// Non-empty metadata fields in t-viz display order: Track, Album, Artist.
pub fn labeled_fields(title: &str, artist: &str, album: &str) -> Vec<(&'static str, String)> {
    let mut f = Vec::new();
    if !title.is_empty() {
        f.push(("Track: ", title.to_string()));
    }
    if !album.is_empty() {
        f.push(("Album: ", album.to_string()));
    }
    if !artist.is_empty() {
        f.push(("Artist: ", artist.to_string()));
    }
    f
}

/// Index of the active field for `len` fields after `elapsed_secs`
/// (advances every [`FIELD_CYCLE_SECS`], wrapping).
pub fn cycle_index(len: usize, elapsed_secs: f32) -> usize {
    if len == 0 {
        return 0;
    }
    ((elapsed_secs.max(0.0) / FIELD_CYCLE_SECS) as usize) % len
}

/// Number of leading characters that fit `avail_px` given the pixel width of
/// the full string (linear scaling approximation used only for the marquee
/// budget; exact measurement decides fit vs. scroll).
pub fn visible_chars(char_count: usize, full_px: f32, avail_px: f32) -> usize {
    if full_px <= 0.0 || full_px <= avail_px {
        return char_count;
    }
    ((char_count as f32 * avail_px / full_px).floor() as usize).clamp(1, char_count)
}

/// Marquee-scroll `text` inside `max_chars`, using the exact t-viz timing
/// pattern: hold at the start (120 frames), scroll left one character every
/// 3 frames, hold again (120 frames), wrap. The animation clock is quantized
/// to t-viz's native 60 fps reference frames so boundary behavior matches
/// byte-for-byte while staying refresh-rate independent.
pub fn scroll_text(text: &str, max_chars: usize, elapsed_secs: f32) -> String {
    const FPS: f32 = 60.0;
    const PAUSE_FRAMES: u64 = 120;
    const FRAMES_PER_CHAR: u64 = 3;

    if max_chars == 0 {
        return String::new();
    }
    if max_chars < 4 {
        return text.chars().take(max_chars).collect();
    }
    let char_count = text.chars().count();
    if char_count <= max_chars {
        return text.to_string();
    }

    let frame = (elapsed_secs.max(0.0) * FPS).round() as u64;
    let scroll_distance = (char_count - max_chars) as u64;
    let scroll_frames = scroll_distance * FRAMES_PER_CHAR;
    let cycle_frames = PAUSE_FRAMES + scroll_frames + PAUSE_FRAMES;
    let phase = frame % cycle_frames;

    let offset = if phase < PAUSE_FRAMES {
        0
    } else if phase < PAUSE_FRAMES + scroll_frames {
        (phase - PAUSE_FRAMES) / FRAMES_PER_CHAR
    } else {
        0
    };

    let start = offset.min(scroll_distance) as usize;
    let end = start + max_chars;
    let start_byte = text.char_indices().nth(start).map(|(i, _)| i).unwrap_or(0);
    let end_byte = text
        .char_indices()
        .nth(end)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    text[start_byte..end_byte].to_string()
}

/// `[>]` while playing, `[||]` paused (t-viz play-state characters).
pub fn play_indicator(playing: bool) -> String {
    format!("[{}]", if playing { ">" } else { "||" })
}

/// Audio-mode indicators: `" S"` when shuffling plus `" ( )"` (repeat all)
/// or `" (1)"` (repeat one), exactly as t-viz composes them.
pub fn audio_indicators(shuffle: bool, repeat_mode: u8) -> String {
    let mut s = String::new();
    if shuffle {
        s.push_str(" S");
    }
    match repeat_mode {
        1 => s.push_str(" ( )"),
        2 => s.push_str(" (1)"),
        _ => {}
    }
    s
}

/// Preset indicators: `" S"` when preset-shuffling, `" R"` shown while the
/// auto-advance mode is Off (the current preset repeats indefinitely).
pub fn preset_suffix(preset_shuffle: bool, advance_off: bool) -> String {
    let mut s = String::with_capacity(4);
    if preset_shuffle {
        s.push_str(" S");
    }
    if advance_off {
        s.push_str(" R");
    }
    s
}

/// Prefix matching the active shader type: `"ISF: "`, `"MilkDrop: "`,
/// `"ShaderToy: "`, `"WGSL: "`, or fallback `"Preset: "`.
pub fn preset_prefix(shader_type: &str) -> &'static str {
    match shader_type {
        "ISF" => "ISF: ",
        "MilkDrop" => "MilkDrop: ",
        "ShaderToy" => "ShaderToy: ",
        "WGSL" => "WGSL: ",
        _ => "Preset: ",
    }
}

/// mm:ss clock, `--:--` when the duration is unknown.
pub fn format_duration(secs: Option<f64>) -> String {
    match secs {
        Some(s) => {
            let total = s.max(0.0).floor() as u64;
            format!("{:02}:{:02}", total / 60, total % 60)
        }
        None => "--:--".to_string(),
    }
}

/// Right-hand audio suffix: play state, mode indicators, clocks — or the
/// t-viz PASSTHROUGH form for loopback/mic sources. Progress bar is t-viz
/// only; GUI shows track time.
pub fn build_audio_suffix(
    playing: bool,
    shuffle: bool,
    repeat_mode: u8,
    elapsed: f64,
    total: Option<f64>,
    passthrough: bool,
) -> String {
    let play = play_indicator(playing);
    if passthrough {
        return format!(" {}  PASSTHROUGH", play);
    }
    let inds = audio_indicators(shuffle, repeat_mode);
    match total {
        Some(total) => {
            format!(
                " {}{}  {} / {}",
                play,
                inds,
                format_duration(Some(elapsed)),
                format_duration(Some(total)),
            )
        }
        None => format!(
            " {}{}  {} / --:--",
            play,
            inds,
            format_duration(Some(elapsed))
        ),
    }
}

/// Codec readout appended at the far right for file playback.
pub fn codec_suffix(codec: &str, sample_rate: u32, channels: u16) -> String {
    format!(
        "  {}  |  {} Hz  |  {} ",
        codec,
        sample_rate,
        format_channels(channels)
    )
}

fn format_channels(channels: u16) -> &'static str {
    match channels {
        1 => "Mono",
        2 => "Stereo",
        6 => "5.1",
        8 => "7.1",
        _ => "Channels",
    }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------
/// Draw the unified bottom info bar (non-interactive translucent strip).
/// `info_time` is the accumulated animation clock driving field cycling and
/// both marquee sections (single clock, mirroring t-viz's scroll_frame).
/// `anim_progress` is in `[0.0, 1.0]`, animating in from the bottom edge.
pub fn draw_info_bar(ui: &Ui, status: &PlaybackStatus, info_time: f32, anim_progress: f32) {
    if anim_progress <= 0.001 {
        return;
    }
    let [disp_w, disp_h] = ui.io().display_size();
    if disp_w <= 1.0 || disp_h <= 1.0 {
        return;
    }

    let margin = 38.0;
    let inner_h = ui.frame_height_with_spacing();
    let bar_w = disp_w - margin * 2.0;
    let target_y = disp_h - margin - inner_h;
    let offscreen_y = disp_h + 10.0;
    let eased = 1.0 - (1.0 - anim_progress.clamp(0.0, 1.0)).powi(3);
    let pos_y = offscreen_y + (target_y - offscreen_y) * eased;

    ui.window("##info_bar")
        .flags(
            WindowFlags::NO_DECORATION
                | WindowFlags::NO_MOVE
                | WindowFlags::NO_SAVED_SETTINGS
                | WindowFlags::NO_FOCUS_ON_APPEARING
                | WindowFlags::NO_NAV
                | WindowFlags::NO_MOUSE_INPUTS,
        )
        .position([margin, pos_y], Condition::Always)
        .size([bar_w, inner_h], Condition::Always)
        .bg_alpha(0.55 * eased)
        .build(|| {
            let glyphs = pick_glyphs(ui);
            let w = ui.content_region_avail_width();
            let y = ui.cursor_start_pos()[1];
            let sp_px = ui.calc_text_size(" ")[0];

            let put = |ui: &Ui, x: f32, text: &str, color: [f32; 4]| {
                ui.set_cursor_pos([x, y]);
                ui.text_colored(color, text);
            };

            // Narrow guard: single truncated line (t-viz min-width path).
            if w < 240.0 {
                let text = if status.track.is_empty() {
                    "No metadata".to_string()
                } else {
                    status.track.clone()
                };
                let px = ui.calc_text_size(&text)[0];
                let max = visible_chars(text.chars().count(), px, (w - sp_px * 2.0).max(sp_px));
                put(ui, sp_px, &scroll_text(&text, max, info_time), WHITE);
                return;
            }

            let preset_left = sp_px * 2.0;
            let preset_w = w * 30.0 / 100.0;
            let sep_x = preset_w;
            let audio_x = sep_x + sp_px * 2.0;

            // ---- Preset section (left 30 %) --------------------------
            let preset_right = sep_x - sp_px * 2.0;
            if let Some(err) = &status.last_error {
                // Special-message slot: registry/hot-reload error, truncated.
                let msg = format!("[ERROR] {err}");
                let px = ui.calc_text_size(&msg)[0];
                let max = visible_chars(
                    msg.chars().count(),
                    px,
                    (preset_right - preset_left).max(sp_px),
                );
                put(ui, preset_left, &text_take(&msg, max), WHITE);
            } else if !status.preset_name.is_empty() {
                let prefix = preset_prefix(&status.preset_type);
                put(ui, preset_left, prefix, WHITE);
                let prefix_end = preset_left + ui.calc_text_size(prefix)[0];

                let suffix = preset_suffix(status.preset_shuffle, status.preset_repeat == "Off");
                let suffix_px = ui.calc_text_size(&suffix)[0];
                let suffix_x = (preset_right - suffix_px).max(prefix_end);

                let middle_px = (suffix_x - prefix_end).max(sp_px);
                let name_px = ui.calc_text_size(&status.preset_name)[0];
                let shown = if name_px > middle_px {
                    let max = visible_chars(status.preset_name.chars().count(), name_px, middle_px);
                    scroll_text(&status.preset_name, max, info_time)
                } else {
                    status.preset_name.clone()
                };
                put(ui, prefix_end, &shown, WHITE);
                if !suffix.is_empty() {
                    put(ui, suffix_x, &suffix, WHITE);
                }
            }

            // Separator with one blank cell padding each side.
            put(ui, sep_x, glyphs.separator, GREY);

            // ---- Audio section (remaining width) ---------------------
            let passthrough = !matches!(status.source, Source::File | Source::None);
            let mut suffix = build_audio_suffix(
                status.playing,
                status.shuffle,
                status.repeat_mode,
                status.elapsed,
                status.duration,
                passthrough,
            );
            if status.source == Source::File && !passthrough {
                suffix.push_str(&codec_suffix(
                    &status.codec,
                    status.sample_rate,
                    status.channels,
                ));
            }
            let suffix_px = ui.calc_text_size(&suffix)[0];
            let suffix_x = (w - HPAD_TOTAL_PX - suffix_px).max(audio_x);

            let fields = labeled_fields(
                &status.track_title,
                &status.track_artist,
                &status.track_album,
            );
            let (prefix, value) = if fields.is_empty() {
                // Filename fallback; "No metadata" when idle (t-viz parity).
                let fallback = if status.track.is_empty() {
                    "No metadata".to_string()
                } else {
                    status.track.clone()
                };
                ("Audio: ", fallback)
            } else {
                let idx = cycle_index(fields.len(), info_time);
                let (p, ref v) = fields[idx];
                (p, v.clone())
            };

            put(ui, audio_x, prefix, WHITE);
            let prefix_end = audio_x + ui.calc_text_size(prefix)[0];

            let middle_px = (suffix_x - prefix_end).max(sp_px);
            let value_px = ui.calc_text_size(&value)[0];
            let shown = if value_px > middle_px {
                let max = visible_chars(value.chars().count(), value_px, middle_px);
                scroll_text(&value, max, info_time)
            } else {
                value
            };
            put(ui, prefix_end, &shown, WHITE);
            put(ui, suffix_x, &suffix, WHITE);
        });
}

/// Take the first `max` characters without allocating a scrolled copy.
fn text_take(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labeled_fields_skip_empty_and_keep_t_viz_order() {
        let f = labeled_fields("Song", "", "LP");
        assert_eq!(
            f,
            vec![
                ("Track: ", "Song".to_string()),
                ("Album: ", "LP".to_string())
            ]
        );

        let f = labeled_fields("", "Arist", "");
        assert_eq!(f, vec![("Artist: ", "Arist".to_string())]);
    }

    #[test]
    fn labeled_fields_all_empty_is_empty_vec() {
        assert!(labeled_fields("", "", "").is_empty());
    }

    #[test]
    fn cycle_advances_every_three_seconds_and_wraps() {
        assert_eq!(cycle_index(3, 0.0), 0);
        assert_eq!(cycle_index(3, 2.999), 0);
        assert_eq!(cycle_index(3, 3.0), 1);
        assert_eq!(cycle_index(3, 5.999), 1);
        assert_eq!(cycle_index(3, 9.0), 0);
        assert_eq!(cycle_index(0, 99.0), 0);
    }

    #[test]
    fn scroll_truncates_long_text_at_start_pause() {
        // t-viz parity: "Hello World" (11 chars) in 10 → first 10 chars.
        assert_eq!(scroll_text("Hello World", 10, 0.0), "Hello Worl");
        assert_eq!(scroll_text("Hello World", 10, 1.983_333_4), "Hello Worl");
    }

    #[test]
    fn scroll_returns_full_when_short() {
        assert_eq!(scroll_text("Short", 10, 0.0), "Short");
    }

    #[test]
    fn scroll_marquee_timing_matches_t_viz_frames() {
        // 26 chars in max 10 → distance 16 chars, scroll 1 char per 3 frames,
        // cycle = 120 + 48 + 120 = 288 frames.
        let text = "VeryLongTextThatExceedsMax";

        assert_eq!(scroll_text(text, 10, 0.0), "VeryLongTe");
        assert_eq!(scroll_text(text, 10, 119.0 / 60.0), "VeryLongTe");
        assert_eq!(scroll_text(text, 10, 123.0 / 60.0), "eryLongTex");
        assert_eq!(scroll_text(text, 10, 287.0 / 60.0), "VeryLongTe");
        assert_eq!(scroll_text(text, 10, 288.0 / 60.0), "VeryLongTe");
    }

    #[test]
    fn scroll_handles_tiny_windows() {
        assert_eq!(scroll_text("abc", 0, 0.0), "");
        assert_eq!(scroll_text("abc", 2, 0.0), "ab");
    }

    #[test]
    fn visible_chars_full_when_fitting_or_unknown_width() {
        assert_eq!(visible_chars(7, 40.0, 100.0), 7);
        assert_eq!(visible_chars(7, 0.0, 100.0), 7);
        assert_eq!(visible_chars(7, 200.0, 100.0), 3);
        assert_eq!(visible_chars(7, 700.0, 50.0), 1);
    }

    #[test]
    fn play_and_audio_indicators_match_t_viz_strings() {
        assert_eq!(play_indicator(true), "[>]");
        assert_eq!(play_indicator(false), "[||]");
        assert_eq!(audio_indicators(false, 0), "");
        assert_eq!(audio_indicators(true, 0), " S");
        assert_eq!(audio_indicators(false, 1), " ( )");
        assert_eq!(audio_indicators(true, 2), " S (1)");
    }

    #[test]
    fn preset_suffix_matches_t_viz_strings() {
        assert_eq!(preset_suffix(false, false), "");
        assert_eq!(preset_suffix(true, false), " S");
        assert_eq!(preset_suffix(false, true), " R");
        assert_eq!(preset_suffix(true, true), " S R");
    }

    #[test]
    fn durations() {
        assert_eq!(format_duration(Some(0.0)), "00:00");
        assert_eq!(format_duration(Some(83.0)), "01:23");
        // Minutes are not capped at 60 (t-viz format_duration parity).
        assert_eq!(format_duration(Some(3725.0)), "62:05");
        assert_eq!(format_duration(None), "--:--");
    }

    #[test]
    fn audio_suffix_file_variants() {
        // Playing, no modes, start of track: track time without progress bar.
        let s = build_audio_suffix(true, false, 0, 0.0, Some(600.0), false);
        assert_eq!(s, " [>]  00:00 / 10:00");

        let s = build_audio_suffix(true, true, 2, 30.0, Some(60.0), false);
        assert_eq!(s, " [>] S (1)  00:30 / 01:00");

        let s = build_audio_suffix(false, false, 0, 12.0, None, false);
        assert_eq!(s, " [||]  00:12 / --:--");
    }

    #[test]
    fn audio_suffix_passthrough() {
        assert_eq!(
            build_audio_suffix(true, true, 1, 9.0, Some(9.0), true),
            " [>]  PASSTHROUGH"
        );
    }

    #[test]
    fn codec_readout_formatting() {
        assert_eq!(
            codec_suffix("MP3", 44100, 2),
            "  MP3  |  44100 Hz  |  Stereo "
        );
        assert_eq!(
            codec_suffix("FLAC", 48000, 1),
            "  FLAC  |  48000 Hz  |  Mono "
        );
        assert_eq!(codec_suffix("WAV", 44100, 6), "  WAV  |  44100 Hz  |  5.1 ");
        assert_eq!(
            codec_suffix("SID", 44100, 0),
            "  SID  |  44100 Hz  |  Channels "
        );
    }

    #[test]
    fn test_preset_prefix_mapping() {
        assert_eq!(preset_prefix("ISF"), "ISF: ");
        assert_eq!(preset_prefix("MilkDrop"), "MilkDrop: ");
        assert_eq!(preset_prefix("ShaderToy"), "ShaderToy: ");
        assert_eq!(preset_prefix("WGSL"), "WGSL: ");
        assert_eq!(preset_prefix("Preset"), "Preset: ");
        assert_eq!(preset_prefix(""), "Preset: ");
        assert_eq!(preset_prefix("Unknown"), "Preset: ");
    }
}
