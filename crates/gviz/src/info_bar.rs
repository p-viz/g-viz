//! Bottom overlay info bar — cycling track metadata element.
//!
//! Follows the same principle as t-viz's audio metadata info-bar cycling
//! (`t-viz/src/transport/info_bar.rs`): the bar cycles through the non-empty
//! Artist:/Track:/Album: fields of the playing track, marquee-scrolls values
//! that do not fit, and falls back to the filename-derived label when no
//! metadata is available. Frame counts from t-viz (at 60 fps) are converted
//! to seconds so behaviour is frame-rate independent.

use dear_imgui_rs::{Condition, Ui, WindowFlags};
use gviz_viz::stage::PlaybackStatus;

/// Seconds each metadata field stays on screen (t-viz: 180 frames @ 60 fps).
pub const FIELD_CYCLE_SECS: f32 = 3.0;
/// Horizontal window padding assumed inside the strip (ImGui default ≈ 2×8 px).
const HPAD_TOTAL_PX: f32 = 16.0;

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

/// Draw the bottom overlay strip: `<label><value>` cycling through metadata
/// (or the fallback track label), pinned above the bottom edge, translucent,
/// non-interactive. `info_time` is the accumulated animation clock.
pub fn draw_info_bar(ui: &Ui, status: &PlaybackStatus, info_time: f32) {
    let [disp_w, disp_h] = ui.io().display_size();
    if disp_w <= 1.0 || disp_h <= 1.0 {
        return;
    }

    let margin = 8.0;
    let inner_h = ui.frame_height_with_spacing();
    let bar_w = disp_w - margin * 2.0;
    let pos_y = disp_h - margin - inner_h;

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
        .bg_alpha(0.55)
        .build(|| {
            let fields = labeled_fields(
                &status.track_title,
                &status.track_artist,
                &status.track_album,
            );
            // No tags → filename-derived label; nothing loaded at all → the
            // t-viz "No metadata" placeholder.
            let (label, value) = if fields.is_empty() {
                let v = if status.track.is_empty() {
                    "No metadata".to_string()
                } else {
                    status.track.clone()
                };
                ("Audio: ".to_string(), v)
            } else {
                let idx = cycle_index(fields.len(), info_time);
                let (l, v) = fields[idx].clone();
                (l.to_string(), v)
            };

            let label_px = ui.calc_text_size(&label)[0];
            let avail = (bar_w - HPAD_TOTAL_PX - label_px).max(1.0);
            let value_px = ui.calc_text_size(&value)[0];
            let shown = if value_px > avail {
                let max_chars = visible_chars(value.chars().count(), value_px, avail);
                scroll_text(&value, max_chars, info_time)
            } else {
                value.clone()
            };

            ui.text_colored([0.75, 0.75, 0.75, 1.0], &label);
            ui.same_line();
            ui.text_colored([0.95, 0.95, 0.95, 1.0], &shown);
        });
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
        // 26 chars in max 10 → distance 16 chars @ 20 c/s = 0.8 s scroll,
        // cycle = 2.0 + 0.8 + 2.0 = 4.8 s (t-viz: 288 frames).
        let text = "VeryLongTextThatExceedsMax";

        // Frame 0 and frame 119 — start pause.
        assert_eq!(scroll_text(text, 10, 0.0), "VeryLongTe");
        assert_eq!(scroll_text(text, 10, 119.0 / 60.0), "VeryLongTe");

        // Frame 123 — one character scrolled (offset = 1).
        assert_eq!(scroll_text(text, 10, 123.0 / 60.0), "eryLongTex");

        // Frame 287 — end pause snaps back to the start.
        assert_eq!(scroll_text(text, 10, 287.0 / 60.0), "VeryLongTe");

        // Frame 288 — wrapped to the cycle start.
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
}
