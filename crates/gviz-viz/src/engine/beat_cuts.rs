use std::time::Duration;

use rand::Rng;

/// Mode for beat-detection-driven preset cuts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BeatCutMode {
    Off,
    HardCut,
    GlitchCut,
}

/// Controls timing for beat-triggered preset cuts.
///
/// After a cut triggers:
///   1. A 30-second cooldown begins (no cuts possible).
///   2. After cooldown, a new 120-second window opens.
///   3. The next cut can happen at any random point within that window,
///      but only when a beat is detected.
#[derive(Clone)]
pub struct BeatCutController {
    pub mode: BeatCutMode,
    cooldown_remaining: Duration,
    window_remaining: Duration,
    window_target: Duration,
    in_cooldown: bool,
    pub glitch_timer: Option<Duration>,
    pub pending_preset: Option<usize>,
}

const COOLDOWN_DURATION: Duration = Duration::from_secs(30);
const GLITCH_DURATION: Duration = Duration::from_millis(400);

impl BeatCutController {
    pub fn new(mode: BeatCutMode) -> Self {
        let mut controller = Self {
            mode,
            cooldown_remaining: Duration::ZERO,
            window_remaining: Duration::ZERO,
            window_target: Duration::ZERO,
            in_cooldown: false,
            glitch_timer: None,
            pending_preset: None,
        };
        if mode != BeatCutMode::Off {
            controller.open_new_window();
        }
        controller
    }

    fn open_new_window(&mut self) {
        self.in_cooldown = false;
        self.window_remaining = Duration::ZERO;
        let random_secs = rand::thread_rng().gen_range(0..=120);
        self.window_target = Duration::from_secs(random_secs);
    }

    /// Call each frame. Returns Some((preset_index, mode)) when a cut should trigger.
    pub fn tick(
        &mut self,
        dt: Duration,
        is_beat: bool,
        total_presets: usize,
    ) -> Option<(usize, BeatCutMode)> {
        if self.mode == BeatCutMode::Off || total_presets < 2 {
            return None;
        }

        // Glitch phase: count down the 250ms glitch display
        if let Some(ref mut glitch_remaining) = self.glitch_timer {
            *glitch_remaining = glitch_remaining.saturating_sub(dt);
            if *glitch_remaining == Duration::ZERO {
                let preset = self
                    .pending_preset
                    .take()
                    .unwrap_or_else(|| rand::thread_rng().gen_range(0..total_presets));
                self.glitch_timer = None;
                self.start_cooldown();
                return Some((preset, BeatCutMode::GlitchCut));
            }
            return None;
        }

        // Cooldown phase
        if self.in_cooldown {
            self.cooldown_remaining = self.cooldown_remaining.saturating_sub(dt);
            if self.cooldown_remaining == Duration::ZERO {
                self.open_new_window();
            }
            return None;
        }

        // Window phase: wait for the random target time, then check for beats
        self.window_remaining = self.window_remaining.saturating_add(dt);
        if self.window_remaining >= self.window_target && is_beat {
            let preset = rand::thread_rng().gen_range(0..total_presets);
            match self.mode {
                BeatCutMode::HardCut => {
                    self.start_cooldown();
                    return Some((preset, BeatCutMode::HardCut));
                }
                BeatCutMode::GlitchCut => {
                    self.glitch_timer = Some(GLITCH_DURATION);
                    self.pending_preset = Some(preset);
                    return None;
                }
                BeatCutMode::Off => unreachable!(),
            }
        }

        None
    }

    fn start_cooldown(&mut self) {
        self.in_cooldown = true;
        self.cooldown_remaining = COOLDOWN_DURATION;
    }

    /// Reset state (e.g., when effects are reloaded).
    pub fn reset(&mut self) {
        self.cooldown_remaining = Duration::ZERO;
        self.window_remaining = Duration::ZERO;
        self.in_cooldown = false;
        self.glitch_timer = None;
        self.pending_preset = None;
        if self.mode != BeatCutMode::Off {
            self.open_new_window();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_beat_cut_controller_off_mode() {
        let mut ctrl = BeatCutController::new(BeatCutMode::Off);
        let result = ctrl.tick(Duration::from_secs(1), true, 10);
        assert!(result.is_none());
    }

    #[test]
    fn test_cooldown_prevents_cuts() {
        let mut ctrl = BeatCutController::new(BeatCutMode::HardCut);
        ctrl.window_remaining = Duration::from_secs(200);
        ctrl.window_target = Duration::from_secs(60);
        let result = ctrl.tick(Duration::ZERO, true, 10);
        assert!(result.is_some());
        let (_, mode) = result.unwrap();
        assert_eq!(mode, BeatCutMode::HardCut);

        let result = ctrl.tick(Duration::from_secs(1), true, 10);
        assert!(result.is_none());
        assert!(ctrl.in_cooldown);
    }

    #[test]
    fn test_window_opens_after_cooldown() {
        let mut ctrl = BeatCutController::new(BeatCutMode::HardCut);
        ctrl.window_remaining = Duration::from_secs(200);
        ctrl.window_target = Duration::from_secs(60);
        ctrl.tick(Duration::ZERO, true, 10);

        for _ in 0..30 {
            ctrl.tick(Duration::from_secs(1), false, 10);
        }
        assert!(!ctrl.in_cooldown);
    }

    #[test]
    fn test_glitch_cut_sets_timer() {
        let mut ctrl = BeatCutController::new(BeatCutMode::GlitchCut);
        ctrl.window_remaining = Duration::from_secs(200);
        ctrl.window_target = Duration::from_secs(60);
        let result = ctrl.tick(Duration::ZERO, true, 10);
        assert!(result.is_none());
        assert!(ctrl.glitch_timer.is_some());
        assert!(ctrl.pending_preset.is_some());
    }

    #[test]
    fn test_too_few_presets_no_cut() {
        let mut ctrl = BeatCutController::new(BeatCutMode::HardCut);
        ctrl.window_remaining = Duration::from_secs(200);
        ctrl.window_target = Duration::from_secs(60);
        let result = ctrl.tick(Duration::ZERO, true, 1);
        assert!(result.is_none());
    }
}
