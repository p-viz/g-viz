use std::time::{Duration, Instant};

use rand::seq::SliceRandom;

use crate::audio::AudioFormat;
use crate::engine::beat_cuts::{BeatCutController, BeatCutMode};

/// Application state machine states.
///
/// State transitions:
/// - Loading → Playing: file loaded, play initiated
/// - Playing → Paused: pause requested
/// - Paused → Playing: resume requested
/// - Any → Quitting: quit requested
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AppState {
    Loading,
    Playing,
    Paused,
    Quitting,
}

/// Info bar display modes cycled by i/I key.
/// Single-height bar only (codec info lives on main bar, extended second row removed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum InfoBarMode {
    Minimal,
    Hidden,
}

/// Playback repeat modes.
///
/// Controls how the playlist behaves when a track ends:
/// - `Off` — stop after current track (auto-advance returns None)
/// - `RepeatAll` — loop the entire playlist
/// - `RepeatOne` — replay the current track indefinitely
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RepeatMode {
    Off,
    RepeatAll,
    RepeatOne,
}

/// Preset repeat modes.
///
/// Controls how presets auto-advance:
/// - `Off` — auto-advance disabled (manual switching only)
/// - `Sequential` — cycle through presets in order
/// - `Shuffle` — cycle through presets in random order
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PresetRepeatMode {
    Off,
    Sequential,
    Shuffle,
}

/// Playlist state: current file, track metadata, playlist order, and repeat/shuffle mode.
#[derive(Clone)]
pub struct PlaylistState {
    pub current_file: Option<String>,
    pub track_duration: Option<Duration>,
    pub track_format: Option<AudioFormat>,
    pub track_meta: Option<crate::audio::TrackMeta>,
    pub playlist: Vec<String>,
    pub current_track_index: usize,
    pub last_prev_tap: Option<Instant>,
    pub shuffle: bool,
    pub repeat_mode: RepeatMode,
    pub shuffle_order: Vec<usize>,
}

impl Default for PlaylistState {
    fn default() -> Self {
        Self {
            current_file: None,
            track_duration: None,
            track_format: None,
            track_meta: None,
            playlist: Vec::new(),
            current_track_index: 0,
            last_prev_tap: None,
            shuffle: false,
            repeat_mode: RepeatMode::Off,
            shuffle_order: Vec::new(),
        }
    }
}

impl PlaylistState {
    pub fn set_playlist(&mut self, files: Vec<String>) {
        self.playlist = files;
        self.current_track_index = 0;
    }

    pub fn has_playlist(&self) -> bool {
        !self.playlist.is_empty()
    }

    fn actual_track_index(&self) -> usize {
        if self.shuffle
            && !self.shuffle_order.is_empty()
            && self.current_track_index < self.shuffle_order.len()
        {
            self.shuffle_order[self.current_track_index]
        } else {
            self.current_track_index
        }
    }

    pub fn toggle_shuffle(&mut self) {
        if self.shuffle {
            self.shuffle = false;
            self.shuffle_order.clear();
        } else {
            self.shuffle = true;
            let len = self.playlist.len();
            self.shuffle_order = (0..len).collect();
            if len > 0 {
                self.shuffle_order.shuffle(&mut rand::thread_rng());
            }
        }
    }

    pub fn cycle_repeat(&mut self) {
        self.repeat_mode = match self.repeat_mode {
            RepeatMode::Off => RepeatMode::RepeatAll,
            RepeatMode::RepeatAll => RepeatMode::RepeatOne,
            RepeatMode::RepeatOne => RepeatMode::Off,
        };
    }

    pub fn next_track(&mut self) -> Option<String> {
        if self.playlist.is_empty() {
            return None;
        }
        self.last_prev_tap = None;
        if self.repeat_mode == RepeatMode::RepeatOne {
            return Some(self.playlist[self.actual_track_index()].clone());
        }
        let is_last = self.current_track_index >= self.playlist.len() - 1;
        if is_last && self.repeat_mode == RepeatMode::Off {
            return None;
        }
        self.current_track_index = (self.current_track_index + 1) % self.playlist.len();
        Some(self.playlist[self.actual_track_index()].clone())
    }

    pub fn previous_track(&mut self) -> Option<String> {
        if self.playlist.is_empty() {
            return None;
        }
        let now = Instant::now();
        let is_double_tap = self
            .last_prev_tap
            .map(|t| now.duration_since(t).as_millis() < 500)
            .unwrap_or(false);
        self.last_prev_tap = Some(now);
        if is_double_tap && self.current_track_index > 0 {
            self.current_track_index -= 1;
        }
        Some(self.playlist[self.current_track_index].clone())
    }
}

/// Preset cycling state: current preset index, shuffle/repeat mode, auto-advance timing.
#[derive(Clone)]
pub struct PresetState {
    pub current_preset: usize,
    pub total_presets: usize,
    pub preset_shuffle: bool,
    pub preset_shuffle_order: Vec<usize>,
    pub preset_repeat_mode: PresetRepeatMode,
    pub preset_interval: Duration,
    pub last_preset_advance: Instant,
    pub skipped_presets_count: u32,
    pub skipped_message_frames_remaining: u32,
}

impl Default for PresetState {
    fn default() -> Self {
        Self {
            current_preset: 0,
            total_presets: 0,
            preset_shuffle: false,
            preset_shuffle_order: Vec::new(),
            preset_repeat_mode: PresetRepeatMode::Sequential,
            preset_interval: Duration::from_secs(15),
            last_preset_advance: Instant::now(),
            skipped_presets_count: 0,
            skipped_message_frames_remaining: 0,
        }
    }
}

impl PresetState {
    pub fn cycle_preset(&mut self) {
        if self.total_presets > 0 {
            self.current_preset = (self.current_preset + 1) % self.total_presets;
        }
    }

    pub fn cycle_preset_repeat(&mut self) {
        self.preset_repeat_mode = match self.preset_repeat_mode {
            PresetRepeatMode::Sequential => PresetRepeatMode::Off,
            PresetRepeatMode::Off => PresetRepeatMode::Sequential,
            PresetRepeatMode::Shuffle => PresetRepeatMode::Sequential,
        };
        tracing::info!("Preset repeat: {:?}", self.preset_repeat_mode);
    }

    pub fn toggle_preset_shuffle(&mut self) {
        if self.preset_shuffle {
            self.preset_shuffle = false;
            self.preset_shuffle_order.clear();
        } else {
            self.preset_shuffle = true;
            let count = self.total_presets;
            if count > 1 {
                self.preset_shuffle_order = (0..count).collect();
                self.preset_shuffle_order.shuffle(&mut rand::thread_rng());
            }
        }
        tracing::info!("Preset shuffle: {}", self.preset_shuffle);
    }

    pub fn cycle_preset_with_shuffle(&mut self) {
        if self.preset_shuffle && !self.preset_shuffle_order.is_empty() {
            let order = &self.preset_shuffle_order;
            let current_pos = order
                .iter()
                .position(|&idx| idx == self.current_preset)
                .unwrap_or(0);
            let next_pos = (current_pos + 1) % order.len();
            self.current_preset = order[next_pos];
        } else {
            self.cycle_preset();
        }
        self.last_preset_advance = Instant::now();
    }

    pub fn cycle_preset_prev_with_shuffle(&mut self) {
        if self.preset_shuffle && !self.preset_shuffle_order.is_empty() {
            let order = &self.preset_shuffle_order;
            let current_pos = order
                .iter()
                .position(|&idx| idx == self.current_preset)
                .unwrap_or(0);
            let prev_pos = (current_pos as i32 - 1 + order.len() as i32) as usize % order.len();
            self.current_preset = order[prev_pos];
        } else {
            if self.current_preset > 0 {
                self.current_preset -= 1;
            } else {
                self.current_preset = self.total_presets.saturating_sub(1);
            }
        }
        self.last_preset_advance = Instant::now();
    }

    pub fn peek_next_preset(&self) -> usize {
        if self.total_presets == 0 {
            return 0;
        }
        if self.preset_shuffle && !self.preset_shuffle_order.is_empty() {
            let order = &self.preset_shuffle_order;
            let current_pos = order
                .iter()
                .position(|&idx| idx == self.current_preset)
                .unwrap_or(0);
            order[(current_pos + 1) % order.len()]
        } else {
            (self.current_preset + 1) % self.total_presets
        }
    }

    pub fn peek_prev_preset(&self) -> usize {
        if self.total_presets == 0 {
            return 0;
        }
        if self.preset_shuffle && !self.preset_shuffle_order.is_empty() {
            let order = &self.preset_shuffle_order;
            let current_pos = order
                .iter()
                .position(|&idx| idx == self.current_preset)
                .unwrap_or(0);
            let prev_pos = (current_pos as i32 - 1 + order.len() as i32) as usize % order.len();
            order[prev_pos]
        } else if self.current_preset > 0 {
            self.current_preset - 1
        } else {
            self.total_presets.saturating_sub(1)
        }
    }
}

/// UI display state: info bar mode, scroll position, demo message timer.
#[derive(Clone)]
pub struct UIState {
    pub info_mode: InfoBarMode,
    pub info_scroll: u64,
    pub demo_message_frames_remaining: u32,
}

impl Default for UIState {
    fn default() -> Self {
        Self {
            info_mode: InfoBarMode::Minimal,
            info_scroll: 0,
            demo_message_frames_remaining: 0,
        }
    }
}

impl UIState {
    pub fn cycle_info_mode(&mut self) {
        self.info_mode = match self.info_mode {
            InfoBarMode::Minimal => InfoBarMode::Hidden,
            InfoBarMode::Hidden => InfoBarMode::Minimal,
        };
        tracing::info!("Info bar mode: {:?}", self.info_mode);
    }
}

/// Transient state shared between threads: hot-reload error display and effect registry dirty flag.
#[derive(Clone, Default)]
pub struct TransientState {
    pub last_hot_reload_error: Option<String>,
    pub hot_reload_error_frames_remaining: u32,
    pub effects_dirty: bool,
}

/// Core application state: state machine, elapsed time, and mode flags.
#[derive(Clone)]
pub struct AppStateInner {
    pub app_state: AppState,
    pub elapsed: Duration,
    pub last_frame_time: Instant,
    pub is_loopback: bool,
    pub is_mic: bool,
    pub is_demo: bool,
}

impl Default for AppStateInner {
    fn default() -> Self {
        Self {
            app_state: AppState::Loading,
            elapsed: Duration::ZERO,
            last_frame_time: Instant::now(),
            is_loopback: false,
            is_mic: false,
            is_demo: false,
        }
    }
}

/// Tracks the current engine state and metadata.
///
/// Manages application state, elapsed time tracking, and preset cycling.
/// Time is driven by frame deltas (not wall-clock) to avoid audio-visual drift.
#[derive(Clone)]
pub struct EngineState {
    pub playlist: PlaylistState,
    pub preset: PresetState,
    pub ui: UIState,
    pub transient: TransientState,
    pub core: AppStateInner,
    pub beat_cuts: BeatCutController,
}

impl EngineState {
    /// Create a new EngineState in the Loading state.
    pub fn new() -> Self {
        Self {
            playlist: PlaylistState::default(),
            preset: PresetState::default(),
            ui: UIState::default(),
            transient: TransientState::default(),
            core: AppStateInner::default(),
            beat_cuts: BeatCutController::new(BeatCutMode::Off),
        }
    }

    /// Transition to a new application state.
    pub fn transition(&mut self, next: AppState) {
        self.core.app_state = next;
    }

    /// Advance elapsed time by the given delta.
    pub fn advance_time(&mut self, delta: Duration) {
        self.core.elapsed += delta;
        self.core.last_frame_time = Instant::now();
        self.ui.info_scroll = self.ui.info_scroll.wrapping_add(1);
    }

    /// Cycle info bar mode: Minimal ↔ Hidden (single-height, extended row removed)
    pub fn cycle_info_mode(&mut self) {
        self.ui.cycle_info_mode();
    }

    /// Check if the application is in a visualizing state.
    pub fn is_visualizing(&self) -> bool {
        matches!(self.core.app_state, AppState::Playing | AppState::Paused) || self.core.is_demo
    }

    /// Delegates to playlist state.
    pub fn set_playlist(&mut self, files: Vec<String>) {
        self.playlist.set_playlist(files);
    }

    /// Delegates to playlist state.
    pub fn has_playlist(&self) -> bool {
        self.playlist.has_playlist()
    }

    /// Advance to the next track. Resets elapsed time.
    pub fn next_track(&mut self) -> Option<String> {
        let result = self.playlist.next_track();
        if result.is_some() {
            self.core.elapsed = Duration::ZERO;
        }
        result
    }

    /// Select previous track (double-tap to go back). Resets elapsed time.
    pub fn previous_track(&mut self) -> Option<String> {
        let result = self.playlist.previous_track();
        self.core.elapsed = Duration::ZERO;
        result
    }

    /// Delegates to preset state.
    pub fn cycle_preset(&mut self) {
        self.preset.cycle_preset();
    }

    /// Delegates to preset state.
    pub fn cycle_preset_repeat(&mut self) {
        self.preset.cycle_preset_repeat();
    }

    /// Delegates to preset state.
    pub fn toggle_preset_shuffle(&mut self) {
        self.preset.toggle_preset_shuffle();
    }

    /// Delegates to preset state.
    pub fn cycle_preset_with_shuffle(&mut self) {
        self.preset.cycle_preset_with_shuffle();
    }

    /// Delegates to preset state.
    pub fn cycle_preset_prev_with_shuffle(&mut self) {
        self.preset.cycle_preset_prev_with_shuffle();
    }

    /// Delegates to playlist state.
    pub fn toggle_shuffle(&mut self) {
        self.playlist.toggle_shuffle();
    }

    /// Delegates to playlist state.
    pub fn cycle_repeat(&mut self) {
        self.playlist.cycle_repeat();
    }
}

impl Default for EngineState {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_previous_track_navigation() {
        let mut state = EngineState::new();
        state.set_playlist(vec![
            "track1.mp3".to_string(),
            "track2.mp3".to_string(),
            "track3.mp3".to_string(),
        ]);

        // Start at track 0 (track1)
        assert_eq!(state.playlist.current_track_index, 0);

        // Single tap at index 0 returns current track
        let res = state.previous_track();
        assert_eq!(res, Some("track1.mp3".to_string()));
        assert_eq!(state.playlist.current_track_index, 0);

        // Double tap (simulate within 500ms by using the last_prev_tap we just set)
        // Since we are at index 0, it should stay at index 0 (no wrap-around)
        let res2 = state.previous_track();
        assert_eq!(res2, Some("track1.mp3".to_string()));
        assert_eq!(state.playlist.current_track_index, 0);

        // Move to index 1 (track2)
        state.playlist.current_track_index = 1;
        // Set last_prev_tap to None to simulate first tap
        state.playlist.last_prev_tap = None;

        // Single tap at index 1 returns track2
        let res3 = state.previous_track();
        assert_eq!(res3, Some("track2.mp3".to_string()));
        assert_eq!(state.playlist.current_track_index, 1);

        // Double tap at index 1 goes to index 0 (track1)
        let res4 = state.previous_track();
        assert_eq!(res4, Some("track1.mp3".to_string()));
        assert_eq!(state.playlist.current_track_index, 0);
    }

    #[test]
    fn test_state_transitions_and_visualization() {
        let mut state = EngineState::new();
        assert_eq!(state.core.app_state, AppState::Loading);
        assert!(!state.is_visualizing());

        state.transition(AppState::Playing);
        assert_eq!(state.core.app_state, AppState::Playing);
        assert!(state.is_visualizing());

        state.transition(AppState::Paused);
        assert_eq!(state.core.app_state, AppState::Paused);
        assert!(state.is_visualizing());

        state.transition(AppState::Quitting);
        assert_eq!(state.core.app_state, AppState::Quitting);
        assert!(!state.is_visualizing());

        // Demo mode overrides app_state visualization check
        state.core.is_demo = true;
        assert!(state.is_visualizing());
    }

    #[test]
    fn test_playlist_advancement_and_repeat_modes() {
        let mut state = EngineState::new();
        state.set_playlist(vec!["A.mp3".to_string(), "B.mp3".to_string()]);
        assert_eq!(state.playlist.repeat_mode, RepeatMode::Off);

        // Advance to next
        assert_eq!(state.next_track(), Some("B.mp3".to_string()));
        // Since we are at the end, next_track under RepeatMode::Off should be None
        assert_eq!(state.next_track(), None);

        // RepeatAll
        state.cycle_repeat();
        assert_eq!(state.playlist.repeat_mode, RepeatMode::RepeatAll);
        // Resets index wrapping
        assert_eq!(state.next_track(), Some("A.mp3".to_string()));
        assert_eq!(state.next_track(), Some("B.mp3".to_string()));
        assert_eq!(state.next_track(), Some("A.mp3".to_string()));

        // RepeatOne
        state.cycle_repeat();
        assert_eq!(state.playlist.repeat_mode, RepeatMode::RepeatOne);
        assert_eq!(state.next_track(), Some("A.mp3".to_string()));
        assert_eq!(state.next_track(), Some("A.mp3".to_string()));

        // Cycle back to Off
        state.cycle_repeat();
        assert_eq!(state.playlist.repeat_mode, RepeatMode::Off);
    }

    #[test]
    fn test_playlist_shuffle() {
        let mut state = EngineState::new();
        state.set_playlist(vec![
            "A.mp3".to_string(),
            "B.mp3".to_string(),
            "C.mp3".to_string(),
        ]);
        assert!(!state.playlist.shuffle);

        state.toggle_shuffle();
        assert!(state.playlist.shuffle);
        assert_eq!(state.playlist.shuffle_order.len(), 3);

        // Ensure shuffle_order contains exactly the indexes 0, 1, 2
        let mut sorted_order = state.playlist.shuffle_order.clone();
        sorted_order.sort();
        assert_eq!(sorted_order, vec![0, 1, 2]);

        state.toggle_shuffle();
        assert!(!state.playlist.shuffle);
        assert!(state.playlist.shuffle_order.is_empty());
    }

    #[test]
    fn test_preset_cycling_modes() {
        let mut state = EngineState::new();
        state.preset.total_presets = 3;
        state.preset.current_preset = 0;

        // Sequential cycling
        state.cycle_preset();
        assert_eq!(state.preset.current_preset, 1);
        state.cycle_preset();
        assert_eq!(state.preset.current_preset, 2);
        state.cycle_preset();
        assert_eq!(state.preset.current_preset, 0);

        // Preset shuffle cycling
        assert!(!state.preset.preset_shuffle);
        state.toggle_preset_shuffle();
        assert!(state.preset.preset_shuffle);
        assert_eq!(state.preset.preset_shuffle_order.len(), 3);

        // Test cycle with shuffle and cycling backward
        state.cycle_preset_with_shuffle();
        let current = state.preset.current_preset;
        assert!(current < 3);

        state.cycle_preset_prev_with_shuffle();
        assert!(state.preset.current_preset < 3);

        // Preset repeat mode cycle
        assert_eq!(
            state.preset.preset_repeat_mode,
            PresetRepeatMode::Sequential
        );
        state.cycle_preset_repeat();
        assert_eq!(state.preset.preset_repeat_mode, PresetRepeatMode::Off);
        state.cycle_preset_repeat();
        assert_eq!(
            state.preset.preset_repeat_mode,
            PresetRepeatMode::Sequential
        );
    }

    #[test]
    fn test_ui_info_bar_cycling() {
        let mut state = EngineState::new();
        assert_eq!(state.ui.info_mode, InfoBarMode::Minimal);

        state.cycle_info_mode();
        assert_eq!(state.ui.info_mode, InfoBarMode::Hidden);

        state.cycle_info_mode();
        assert_eq!(state.ui.info_mode, InfoBarMode::Minimal);

        state.cycle_info_mode();
        assert_eq!(state.ui.info_mode, InfoBarMode::Hidden);
    }

    #[test]
    fn test_peek_next_and_prev_match_shuffle_cycle() {
        let mut preset = PresetState {
            total_presets: 5,
            preset_shuffle: true,
            preset_shuffle_order: vec![3, 1, 4, 0, 2],
            current_preset: 3,
            ..Default::default()
        };

        // Forward peek must match cycle_preset_with_shuffle()
        let expected_next = preset.peek_next_preset();
        assert_eq!(expected_next, 1);
        preset.cycle_preset_with_shuffle();
        assert_eq!(preset.current_preset, expected_next);

        // Backward peek must return the preset index from the shuffle order, not the position
        preset.current_preset = 3;
        let expected_prev = preset.peek_prev_preset();
        assert_eq!(expected_prev, 2);
        preset.cycle_preset_prev_with_shuffle();
        assert_eq!(preset.current_preset, expected_prev);
    }
}
