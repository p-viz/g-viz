//! VSync/present-mode mapping and frame-pacing math
//! (port of VSIUI `VulkanContext::VSyncModeToPresentMode` + `Application::Run` pacing).

/// Presentation strategy, decoupled from any graphics backend.
///
/// The renderer crate maps these onto `wgpu::PresentMode` 1:1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresentMode {
    /// Standard VSync — locks to refresh rate.
    Fifo,
    /// Fast VSync — unthrottled, zero tearing (VRR friendly).
    Mailbox,
    /// VSync off — minimum latency, may tear.
    Immediate,
}

impl PresentMode {
    /// Map the persisted config integer (`0: FIFO, 1: Mailbox, 2: Immediate`)
    /// exactly like the C++ `VSyncModeToPresentMode`.
    pub fn from_config(mode: i32) -> Self {
        match mode {
            0 => PresentMode::Fifo,
            2 => PresentMode::Immediate,
            _ => PresentMode::Mailbox,
        }
    }
}

/// Choose a present mode the surface supports; FIFO is always supported,
/// mirroring the C++ `{requested, FIFO}` candidate list behavior.
pub fn select_present_mode(requested: PresentMode, supported: &[PresentMode]) -> PresentMode {
    if supported.contains(&requested) {
        requested
    } else {
        PresentMode::Fifo
    }
}

/// VRR-optimal FPS cap: `max(30, refresh - 3)`, only when refresh > 30 Hz
/// (port of the C++ "Set VRR Optimal Cap" computation).
pub fn vrr_optimal_fps(refresh_hz: f32) -> Option<u32> {
    if refresh_hz > 30.0 {
        Some((refresh_hz - 3.0).max(30.0) as u32)
    } else {
        None
    }
}

/// Wait decision for hitting a frame-time budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pace {
    /// Sleep for this many nanoseconds, then re-check.
    Sleep(u64),
    /// Final stretch: busy-yield for this many nanoseconds.
    Spin(u64),
    /// Budget already elapsed — render immediately.
    Done,
}

const SPIN_THRESHOLD_NS: u64 = 2_000_000;
const SLEEP_RESERVE_NS: u64 = 1_000_000;

/// Decide how to wait given time already elapsed within `target_ns`
/// (ports the C++ sleep-then-spin frame pacing).
pub fn pace_plan(elapsed_ns: u64, target_ns: u64) -> Pace {
    if elapsed_ns >= target_ns {
        return Pace::Done;
    }
    let remaining = target_ns - elapsed_ns;
    if remaining > SPIN_THRESHOLD_NS {
        Pace::Sleep(remaining - SLEEP_RESERVE_NS)
    } else {
        Pace::Spin(remaining)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_mode_maps_to_present_mode() {
        assert_eq!(PresentMode::from_config(0), PresentMode::Fifo);
        assert_eq!(PresentMode::from_config(1), PresentMode::Mailbox);
        assert_eq!(PresentMode::from_config(2), PresentMode::Immediate);
        // C++ `default:` branch keeps Mailbox for anything unexpected.
        assert_eq!(PresentMode::from_config(-3), PresentMode::Mailbox);
        assert_eq!(PresentMode::from_config(99), PresentMode::Mailbox);
    }

    #[test]
    fn selection_prefers_requested_when_supported() {
        let supported = [PresentMode::Fifo, PresentMode::Mailbox];
        assert_eq!(
            select_present_mode(PresentMode::Mailbox, &supported),
            PresentMode::Mailbox
        );
    }

    #[test]
    fn selection_falls_back_to_fifo_when_unsupported() {
        // FIFO is guaranteed by the Vulkan spec; Mailbox/Immediate are not.
        let supported = [PresentMode::Fifo];
        assert_eq!(
            select_present_mode(PresentMode::Mailbox, &supported),
            PresentMode::Fifo
        );
        assert_eq!(
            select_present_mode(PresentMode::Immediate, &supported),
            PresentMode::Fifo
        );
        // Empty support list still yields the guaranteed fallback.
        let none: [PresentMode; 0] = [];
        assert_eq!(
            select_present_mode(PresentMode::Immediate, &none),
            PresentMode::Fifo
        );
    }

    #[test]
    fn vrr_optimal_cap_is_refresh_minus_three_clamped_to_thirty() {
        assert_eq!(vrr_optimal_fps(144.0), Some(141));
        assert_eq!(vrr_optimal_fps(60.0), Some(57));
        assert_eq!(vrr_optimal_fps(34.0), Some(31));
        assert_eq!(vrr_optimal_fps(31.9), Some(30), "clamped at 30");
        assert_eq!(vrr_optimal_fps(30.0), None, "C++ guards `refreshRate > 30`");
        assert_eq!(vrr_optimal_fps(24.0), None);
        assert_eq!(vrr_optimal_fps(0.0), None, "no mode reported");
    }

    #[test]
    fn pacing_sleeps_most_of_the_gap_then_spins() {
        // 5 ms left of a 16 ms budget: sleep all but the final millisecond.
        assert_eq!(pace_plan(11_000_000, 16_666_667), Pace::Sleep(4_666_667));
    }

    #[test]
    fn pacing_spins_only_in_the_final_two_milliseconds() {
        assert_eq!(pace_plan(15_800_000, 16_666_667), Pace::Spin(866_667));
        assert_eq!(pace_plan(16_000_000, 16_666_667), Pace::Spin(666_667));
    }

    #[test]
    fn pacing_skips_when_budget_already_elapsed() {
        assert_eq!(pace_plan(16_700_000, 16_666_667), Pace::Done);
        assert_eq!(pace_plan(16_666_667, 16_666_667), Pace::Done);
    }
}
