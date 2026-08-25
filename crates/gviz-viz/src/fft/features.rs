use crate::fft::bands::BandEnergy;

/// Audio features extracted from FFT analysis.
#[derive(Clone, Copy, Debug)]
pub struct AudioFeatures {
    pub bass: f32,
    pub mid: f32,
    pub treble: f32,
    pub total_energy: f32,
    pub bass_rel: f32,
    pub mid_rel: f32,
    pub treble_rel: f32,
    pub total_energy_rel: f32,
    pub bass_att: f32,
    pub mid_att: f32,
    pub treble_att: f32,
    pub total_energy_att: f32,
    pub spectral_flux: f32,
    pub beat: bool,
    pub i_audio_level: [f32; 2],
    pub i_date: [f32; 4],
    pub bins: [f32; 512],
    pub linear_bins_l: [f32; 512],
    pub linear_bins_r: [f32; 512],
    pub milkdrop_bins_l: [f32; 512],
    pub milkdrop_bins_r: [f32; 512],
    pub waveform: [f32; 512],
    pub waveform_l: [f32; 512],
    pub waveform_r: [f32; 512],
}

impl Default for AudioFeatures {
    fn default() -> Self {
        Self {
            bass: 0.0,
            mid: 0.0,
            treble: 0.0,
            total_energy: 0.0,
            bass_rel: 0.0,
            mid_rel: 0.0,
            treble_rel: 0.0,
            total_energy_rel: 0.0,
            bass_att: 0.0,
            mid_att: 0.0,
            treble_att: 0.0,
            total_energy_att: 0.0,
            spectral_flux: 0.0,
            beat: false,
            i_audio_level: [0.0, 0.0],
            i_date: [0.0, 0.0, 0.0, 0.0],
            bins: [0.0f32; 512],
            linear_bins_l: [0.0f32; 512],
            linear_bins_r: [0.0f32; 512],
            milkdrop_bins_l: [0.0f32; 512],
            milkdrop_bins_r: [0.0f32; 512],
            waveform: [0.0f32; 512],
            waveform_l: [0.0f32; 512],
            waveform_r: [0.0f32; 512],
        }
    }
}

impl AudioFeatures {
    /// Construct AudioFeatures from BandEnergy.
    ///
    /// Sets spectral_flux and beat to defaults (0.0 and false).
    /// These are updated by BeatDetector::detect().
    pub fn from_band_energy(bands: &BandEnergy) -> Self {
        let total_energy = bands.bass + bands.mid + bands.treble;
        let total_energy_rel = bands.bass_rel + bands.mid_rel + bands.treble_rel;
        Self {
            bass: bands.bass,
            mid: bands.mid,
            treble: bands.treble,
            total_energy,
            bass_rel: bands.bass_rel,
            mid_rel: bands.mid_rel,
            treble_rel: bands.treble_rel,
            total_energy_rel,
            bass_att: bands.bass,
            mid_att: bands.mid,
            treble_att: bands.treble,
            total_energy_att: total_energy,
            spectral_flux: 0.0,
            beat: false,
            i_audio_level: [0.0, 0.0],
            i_date: [0.0, 0.0, 0.0, 0.0],
            bins: [0.0f32; 512],
            linear_bins_l: [0.0f32; 512],
            linear_bins_r: [0.0f32; 512],
            milkdrop_bins_l: [0.0f32; 512],
            milkdrop_bins_r: [0.0f32; 512],
            waveform: [0.0f32; 512],
            waveform_l: [0.0f32; 512],
            waveform_r: [0.0f32; 512],
        }
    }

    /// Set the spectral flux.
    pub fn set_flux(&mut self, flux: f32) {
        self.spectral_flux = flux;
    }

    /// Set the beat flag.
    pub fn set_beat(&mut self, beat: bool) {
        self.beat = beat;
    }

    /// Set FFT bins.
    pub fn set_bins(&mut self, bins: [f32; 512]) {
        self.bins = bins;
    }

    /// Set linear bins (left/right).
    pub fn set_linear_bins(&mut self, left: [f32; 512], right: [f32; 512]) {
        self.linear_bins_l = left;
        self.linear_bins_r = right;
    }

    /// Set MilkDrop bins (left/right).
    pub fn set_milkdrop_bins(&mut self, left: [f32; 512], right: [f32; 512]) {
        self.milkdrop_bins_l = left;
        self.milkdrop_bins_r = right;
    }

    /// Set MilkDrop temporal attenuation values.
    pub fn set_milkdrop_attenuation(
        &mut self,
        bass_att: f32,
        mid_att: f32,
        treble_att: f32,
        total_energy_att: f32,
    ) {
        self.bass_att = bass_att;
        self.mid_att = mid_att;
        self.treble_att = treble_att;
        self.total_energy_att = total_energy_att;
    }

    /// Set mono waveform.
    pub fn set_waveform(&mut self, waveform: [f32; 512]) {
        self.waveform = waveform;
    }

    /// Set stereo waveforms.
    pub fn set_waveforms(&mut self, mono: [f32; 512], left: [f32; 512], right: [f32; 512]) {
        self.waveform = mono;
        self.waveform_l = left;
        self.waveform_r = right;
    }

    /// Set iAudioLevel (left/right RMS).
    pub fn set_i_audio_level(&mut self, l: f32, r: f32) {
        self.i_audio_level = [l, r];
    }

    /// Set iDate (year, month, day, seconds).
    pub fn set_i_date(&mut self, date: [f32; 4]) {
        self.i_date = date;
    }

    /// Set bins data and return self (builder pattern).
    pub fn with_flux(mut self, flux: f32) -> Self {
        self.set_flux(flux);
        self
    }

    /// Set beat flag and return self (builder pattern).
    pub fn with_beat(mut self, beat: bool) -> Self {
        self.set_beat(beat);
        self
    }

    /// Set bins data and return self (builder pattern).
    pub fn with_bins(mut self, bins: [f32; 512]) -> Self {
        self.set_bins(bins);
        self
    }

    /// Set linear bins data and return self (builder pattern).
    pub fn with_linear_bins(mut self, left: [f32; 512], right: [f32; 512]) -> Self {
        self.set_linear_bins(left, right);
        self
    }

    /// Set milkdrop bins data and return self (builder pattern).
    pub fn with_milkdrop_bins(mut self, left: [f32; 512], right: [f32; 512]) -> Self {
        self.set_milkdrop_bins(left, right);
        self
    }

    /// Set MilkDrop temporal attenuation values and return self (builder pattern).
    pub fn with_milkdrop_attenuation(
        mut self,
        bass_att: f32,
        mid_att: f32,
        treble_att: f32,
        total_energy_att: f32,
    ) -> Self {
        self.set_milkdrop_attenuation(bass_att, mid_att, treble_att, total_energy_att);
        self
    }

    /// Set waveform data and return self (builder pattern).
    pub fn with_waveform(mut self, waveform: [f32; 512]) -> Self {
        self.set_waveform(waveform);
        self
    }

    /// Set stereo waveforms data and return self (builder pattern).
    pub fn with_waveforms(mut self, mono: [f32; 512], left: [f32; 512], right: [f32; 512]) -> Self {
        self.set_waveforms(mono, left, right);
        self
    }

    /// Set iAudioLevel (left/right RMS) and return self (builder pattern).
    pub fn with_i_audio_level(mut self, l: f32, r: f32) -> Self {
        self.set_i_audio_level(l, r);
        self
    }

    /// Set iDate (year, month, day, seconds) and return self (builder pattern).
    pub fn with_i_date(mut self, date: [f32; 4]) -> Self {
        self.set_i_date(date);
        self
    }
}

/// Beat detector using energy-based onset detection.
///
/// Tracks rolling energy history and detects beats when spectral flux
/// (energy change from previous frame) exceeds a threshold.
pub struct BeatDetector {
    energy_history: Vec<f32>,
    threshold: f32,
    min_beat_interval: usize,
    last_beat_index: usize,
    frame_index: usize,
    /// Energy from the immediately previous frame, used for per-frame spectral flux.
    previous_energy: f32,
}

impl BeatDetector {
    /// Create a new BeatDetector.
    ///
    /// # Arguments
    /// * `threshold` — flux must exceed `threshold * avg_energy` to trigger a beat
    /// * `history_len` — number of frames of energy history to keep (~2s at 60fps = 120)
    pub fn new(threshold: f32, history_len: usize) -> Self {
        Self {
            energy_history: vec![0.0; history_len],
            threshold,
            min_beat_interval: 15, // ~250ms at 60fps
            last_beat_index: 0,
            frame_index: 0,
            previous_energy: 0.0,
        }
    }

    /// Detect a beat in the given audio features.
    ///
    /// Computes spectral flux from the rolling energy history, compares against
    /// threshold * average energy. Respects minimum beat interval.
    /// Updates internal energy history state.
    pub fn detect(&mut self, features: &AudioFeatures) -> bool {
        let energy = features.total_energy;

        // WR-03: Suppress false beat on first frame.
        // previous_energy is initialized to 0.0; comparing against it would
        // produce flux = abs(first_real_energy - 0.0) which always exceeds
        // threshold * 0.0 (avg_energy is also 0), causing a false beat.
        if self.frame_index == 0 {
            self.previous_energy = energy;
            let len = self.energy_history.len();
            self.energy_history.rotate_left(1);
            self.energy_history[len - 1] = energy;
            self.frame_index += 1;
            return false;
        }

        // Calculate spectral flux against immediately previous frame's energy
        // FIX CR-01: Was comparing against energy_history[0] (120 frames old),
        // causing false positives when old energy spikes rotated through.
        let flux = (energy - self.previous_energy).abs();

        // Calculate rolling average energy
        let avg_energy: f32 =
            self.energy_history.iter().sum::<f32>() / self.energy_history.len() as f32;

        // Detect beat: flux exceeds threshold * average energy
        let is_beat = flux > self.threshold * avg_energy;

        // Check minimum beat interval — use frame_index for monotonic comparison
        let current_index = self.frame_index;
        let beat_detected =
            is_beat && (current_index - self.last_beat_index >= self.min_beat_interval);

        // Update last beat index
        if beat_detected {
            self.last_beat_index = current_index;
        }

        // Store current energy as previous for next frame's flux computation
        self.previous_energy = energy;

        // Update energy history (shift left, push new)
        // energy_history is still maintained for avg_energy calculation
        let len = self.energy_history.len();
        self.energy_history.rotate_left(1);
        self.energy_history[len - 1] = energy;

        self.frame_index += 1;

        beat_detected
    }

    /// Returns the threshold used by this detector.
    pub fn threshold(&self) -> f32 {
        self.threshold
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_features(energy: f32) -> AudioFeatures {
        AudioFeatures {
            total_energy: energy,
            bass: energy * 0.5,
            mid: energy * 0.3,
            treble: energy * 0.2,
            ..Default::default()
        }
    }

    #[test]
    fn test_beat_detector_no_beat_on_first_frame() {
        let mut detector = BeatDetector::new(0.3, 120);
        let features = make_features(100.0);
        assert!(!detector.detect(&features));
    }

    #[test]
    fn test_beat_detector_detects_energy_spike() {
        let mut detector = BeatDetector::new(0.3, 120);
        for _ in 0..20 {
            detector.detect(&make_features(10.0));
        }
        assert!(detector.detect(&make_features(100.0)));
    }

    #[test]
    fn test_beat_detector_respects_min_interval() {
        let mut detector = BeatDetector::new(0.3, 120);
        for _ in 0..20 {
            detector.detect(&make_features(10.0));
        }
        assert!(detector.detect(&make_features(100.0)));
        // Immediate second spike should NOT trigger (within 15-frame min interval)
        assert!(!detector.detect(&make_features(100.0)));
    }

    #[test]
    fn test_beat_detector_no_beat_on_sustained_energy() {
        let mut detector = BeatDetector::new(0.3, 120);
        for _ in 0..20 {
            detector.detect(&make_features(10.0));
        }
        let mut beat_count = 0;
        for _ in 0..30 {
            if detector.detect(&make_features(50.0)) {
                beat_count += 1;
            }
        }
        // Sustained energy should produce very few beats (threshold adapts)
        assert!(
            beat_count <= 2,
            "expected ≤2 beats on sustained energy, got {}",
            beat_count
        );
    }

    #[test]
    fn test_from_band_energy_populates_fields() {
        let bands = BandEnergy {
            bass: 10.0,
            mid: 20.0,
            treble: 30.0,
            bass_rel: 0.5,
            mid_rel: 0.6,
            treble_rel: 0.7,
        };
        let features = AudioFeatures::from_band_energy(&bands);
        assert_eq!(features.bass, 10.0);
        assert_eq!(features.mid, 20.0);
        assert_eq!(features.treble, 30.0);
        assert_eq!(features.total_energy, 60.0);
        assert_eq!(features.bass_rel, 0.5);
        assert_eq!(features.mid_rel, 0.6);
        assert_eq!(features.treble_rel, 0.7);
        assert_eq!(features.total_energy_rel, 1.8);
        // Attenuation fields default to absolute values
        assert_eq!(features.bass_att, 10.0);
        assert_eq!(features.mid_att, 20.0);
        assert_eq!(features.treble_att, 30.0);
    }

    #[test]
    fn test_milkdrop_setters_override_abs_values() {
        let bands = BandEnergy {
            bass: 10.0,
            mid: 20.0,
            treble: 30.0,
            ..Default::default()
        };
        let mut features = AudioFeatures::from_band_energy(&bands);
        // Simulate MilkDrop path: override attenuation with relative values
        features.bass_rel = 0.8;
        features.mid_rel = 0.9;
        features.treble_rel = 1.0;
        features.total_energy_rel = 2.7;
        features.set_milkdrop_attenuation(5.0, 6.0, 7.0, 18.0);
        assert_eq!(features.bass_att, 5.0);
        assert_eq!(features.mid_att, 6.0);
        assert_eq!(features.treble_att, 7.0);
        assert_eq!(features.total_energy_att, 18.0);
        // Original absolute values unchanged
        assert_eq!(features.bass, 10.0);
        assert_eq!(features.mid, 20.0);
        assert_eq!(features.treble, 30.0);
    }
}
