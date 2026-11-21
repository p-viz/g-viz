use rustfft::num_complex::Complex;
use std::sync::LazyLock;

/// Pre-computed Gaussian weights for offset in -3..=3: exp(-k^2 / 4.0)
static GAUSSIAN_WEIGHTS: LazyLock<[f32; 7]> = LazyLock::new(|| {
    [
        (-9.0_f32 / 4.0).exp(),
        (-4.0_f32 / 4.0).exp(),
        (-1.0_f32 / 4.0).exp(),
        1.0,
        (-1.0_f32 / 4.0).exp(),
        (-4.0_f32 / 4.0).exp(),
        (-9.0_f32 / 4.0).exp(),
    ]
});

/// Fixed FFT size used throughout the application.
pub const FFT_SIZE: usize = 4096;

/// Number of output EQ bins for shader audio data.
pub const NUM_EQ_BINS: usize = 512;

/// Logarithmic frequency range for EQ bins (human hearing range).
const EQ_BIN_MIN_FREQ: f32 = 20.0;
const EQ_BIN_MAX_FREQ: f32 = 16000.0;

/// Pre-computed logarithmically-spaced EQ-style bin center frequencies
/// covering ~20 Hz to 16 kHz (roll off above 16 kHz per recommended practice).
pub struct EqBinCenters {
    pub centers: [f32; NUM_EQ_BINS],
}

impl Default for EqBinCenters {
    fn default() -> Self {
        Self::new()
    }
}

impl EqBinCenters {
    /// Compute 512 logarithmically-spaced center frequencies from ~20 Hz to ~16 kHz.
    pub fn new() -> Self {
        let mut centers = [0.0f32; NUM_EQ_BINS];
        let log_min = EQ_BIN_MIN_FREQ.ln();
        let log_max = EQ_BIN_MAX_FREQ.ln();
        for (i, center) in centers.iter_mut().enumerate() {
            let t = i as f32 / (NUM_EQ_BINS - 1) as f32;
            *center = (log_min + t * (log_max - log_min)).exp();
        }
        Self { centers }
    }

    /// Map raw FFT complex spectrum to 512 EQ-style bins.
    ///
    /// For each EQ center frequency:
    /// 1. Locate the corresponding raw FFT bin position
    /// 2. Apply Gaussian-weighted averaging of ±3 adjacent raw bins
    /// 3. Exponential smoothing using `smooth_factor`
    /// 4. Normalize by a global rolling maximum (fast attack, slow decay)
    ///
    /// # Arguments
    /// * `spectrum` — Raw complex FFT spectrum (fft_size/2 + 1 bins)
    /// * `sample_rate` — Audio sample rate in Hz
    /// * `prev_bins` — Previous frame's smoothed bins (in-out, updated in place)
    /// * `smooth_factor` — EMA smoothing factor (0.0 = no update, 1.0 = no smoothing)
    /// * `rolling_max` — Global rolling maximum tracker (in-out)
    /// * `max_decay` — Per-frame decay factor for rolling max (e.g. 0.9995)
    /// * `gain` — Post-normalization gain multiplier
    #[allow(clippy::too_many_arguments)]
    pub fn process(
        &self,
        spectrum: &[Complex<f32>],
        sample_rate: f32,
        prev_bins: &mut [f32; NUM_EQ_BINS],
        smooth_attack: f32,
        smooth_decay: f32,
        rolling_max: &mut f32,
        max_decay: f32,
        gain: f32,
        use_db: bool,
        clamp_val: f32,
    ) -> [f32; NUM_EQ_BINS] {
        let nyquist = sample_rate / 2.0;
        let num_raw = spectrum.len();
        let mut bins = [0.0f32; NUM_EQ_BINS];
        let half_width = 3;

        for (i, &center_freq) in self.centers.iter().enumerate() {
            let raw_value = if center_freq >= nyquist || num_raw == 0 {
                0.0
            } else {
                // Map center frequency to raw FFT bin index
                // Bin i corresponds to frequency: i * sample_rate / fft_size
                let center_bin = center_freq * FFT_SIZE as f32 / sample_rate;

                // Gaussian-weighted average of ±half_width raw bins
                let mut sum = 0.0f32;
                let mut weight_sum = 0.0f32;
                for offset in -half_width..=half_width {
                    let raw_idx = (center_bin + offset as f32).round() as i32;
                    if raw_idx >= 0 && (raw_idx as usize) < num_raw {
                        let gaussian = GAUSSIAN_WEIGHTS[(offset + 3) as usize];
                        let c = &spectrum[raw_idx as usize];
                        let mag = (c.re * c.re + c.im * c.im).sqrt();
                        sum += mag * gaussian;
                        weight_sum += gaussian;
                    }
                }
                if weight_sum > 0.0 {
                    sum / weight_sum
                } else {
                    0.0
                }
            };

            // Exponential smoothing with attack and decay
            let factor = if raw_value > prev_bins[i] {
                smooth_attack
            } else {
                smooth_decay
            };
            let smoothed = prev_bins[i] * (1.0 - factor) + raw_value * factor;
            prev_bins[i] = smoothed;
            bins[i] = smoothed;
        }

        // Update global rolling maximum (fast attack, slow decay)
        let frame_max = bins.iter().copied().fold(0.0f32, f32::max);
        if frame_max > *rolling_max {
            *rolling_max = frame_max;
        } else {
            *rolling_max = (*rolling_max * max_decay).max(1e-3); // Floor rolling max to prevent noise floor amplification
        }

        // Normalize, apply decibel scaling if requested, and apply gain
        let inv_max = if *rolling_max > 1e-8 {
            1.0 / *rolling_max
        } else {
            1.0
        };
        for b in bins.iter_mut() {
            let norm_val = *b * inv_max;

            let val = if use_db {
                // Convert to dB scale (compress dynamic range)
                let db = 20.0 * (norm_val + 1e-8).log10();
                let min_db = -60.0;
                ((db - min_db) / (-min_db)).clamp(0.0, clamp_val)
            } else {
                norm_val
            };

            *b = (val * gain).min(clamp_val);
        }

        bins
    }
}

/// Pre-computed linearly-spaced bin center frequencies.
pub struct LinearBinCenters {
    pub centers: [f32; NUM_EQ_BINS],
}

impl LinearBinCenters {
    /// Compute 512 linearly-spaced center frequencies from 0 Hz to max_freq.
    pub fn new(_sample_rate: f32, max_freq: f32) -> Self {
        let mut centers = [0.0f32; NUM_EQ_BINS];
        for (i, center) in centers.iter_mut().enumerate() {
            let t = i as f32 / (NUM_EQ_BINS - 1) as f32;
            *center = t * max_freq;
        }
        Self { centers }
    }

    /// Compute raw Gaussian-weighted magnitudes without equalization, smoothing, or normalization.
    ///
    /// This is the expensive part of bin processing. Call this once per spectrum,
    /// then use [`smooth_and_process`] for each output that needs different smoothing params.
    pub fn compute_raw_magnitudes(
        &self,
        spectrum: &[Complex<f32>],
        sample_rate: f32,
    ) -> [f32; NUM_EQ_BINS] {
        let nyquist = sample_rate / 2.0;
        let num_raw = spectrum.len();
        let mut bins = [0.0f32; NUM_EQ_BINS];
        let half_width = 3;

        for (i, &center_freq) in self.centers.iter().enumerate() {
            bins[i] = if center_freq >= nyquist || num_raw == 0 {
                0.0
            } else {
                let center_bin = center_freq * FFT_SIZE as f32 / sample_rate;

                let mut sum = 0.0f32;
                let mut weight_sum = 0.0f32;
                for offset in -half_width..=half_width {
                    let raw_idx = (center_bin + offset as f32).round() as i32;
                    if raw_idx >= 0 && (raw_idx as usize) < num_raw {
                        let gaussian = GAUSSIAN_WEIGHTS[(offset + 3) as usize];
                        let c = &spectrum[raw_idx as usize];
                        let mag = (c.re * c.re + c.im * c.im).sqrt();
                        sum += mag * gaussian;
                        weight_sum += gaussian;
                    }
                }
                if weight_sum > 0.0 {
                    sum / weight_sum
                } else {
                    0.0
                }
            };
        }
        bins
    }

    /// Apply equalization, smoothing, normalization, and gain to pre-computed magnitudes.
    ///
    /// Pair with [`compute_raw_magnitudes`] to share the Gaussian computation across
    /// multiple outputs that use the same spectrum but different smoothing params.
    #[allow(clippy::too_many_arguments)]
    pub fn smooth_and_process(
        magnitudes: &[f32; NUM_EQ_BINS],
        prev_bins: &mut [f32; NUM_EQ_BINS],
        smooth_attack: f32,
        smooth_decay: f32,
        rolling_max: &mut f32,
        max_decay: f32,
        gain: f32,
        use_db: bool,
        clamp_val: f32,
        use_equalization: bool,
        normalize: bool,
    ) -> [f32; NUM_EQ_BINS] {
        let mut bins = [0.0f32; NUM_EQ_BINS];

        for (i, &mag) in magnitudes.iter().enumerate() {
            let raw_value = if use_equalization {
                let num_bins_f = NUM_EQ_BINS as f32;
                let numer = (NUM_EQ_BINS - i).max(1) as f32;
                let eq = -0.02 * (numer / num_bins_f).ln();
                mag * eq
            } else {
                mag
            };

            let factor = if raw_value > prev_bins[i] {
                smooth_attack
            } else {
                smooth_decay
            };
            let smoothed = prev_bins[i] * (1.0 - factor) + raw_value * factor;
            prev_bins[i] = smoothed;
            bins[i] = smoothed;
        }

        if normalize {
            let frame_max = bins.iter().copied().fold(0.0f32, f32::max);
            if frame_max > *rolling_max {
                *rolling_max = frame_max;
            } else {
                *rolling_max = (*rolling_max * max_decay).max(1e-3);
            }

            let inv_max = if *rolling_max > 1e-8 {
                1.0 / *rolling_max
            } else {
                1.0
            };
            for b in bins.iter_mut() {
                let norm_val = *b * inv_max;

                let val = if use_db {
                    let db = 20.0 * (norm_val + 1e-8).log10();
                    let min_db = -60.0;
                    ((db - min_db) / (-min_db)).clamp(0.0, clamp_val)
                } else {
                    norm_val
                };

                *b = (val * gain).min(clamp_val);
            }
        } else {
            for b in bins.iter_mut() {
                let val = if use_db {
                    let db = 20.0 * (*b + 1e-8).log10();
                    let min_db = -60.0;
                    ((db - min_db) / (-min_db)).clamp(0.0, clamp_val)
                } else {
                    *b
                };
                *b = (val * gain).min(clamp_val);
            }
        }

        bins
    }

    /// Map raw FFT complex spectrum to 512 linear bins.
    #[allow(clippy::too_many_arguments)]
    pub fn process(
        &self,
        spectrum: &[Complex<f32>],
        sample_rate: f32,
        prev_bins: &mut [f32; NUM_EQ_BINS],
        smooth_attack: f32,
        smooth_decay: f32,
        rolling_max: &mut f32,
        max_decay: f32,
        gain: f32,
        use_db: bool,
        clamp_val: f32,
        use_equalization: bool,
        normalize: bool,
    ) -> [f32; NUM_EQ_BINS] {
        let magnitudes = self.compute_raw_magnitudes(spectrum, sample_rate);
        Self::smooth_and_process(
            &magnitudes,
            prev_bins,
            smooth_attack,
            smooth_decay,
            rolling_max,
            max_decay,
            gain,
            use_db,
            clamp_val,
            use_equalization,
            normalize,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustfft::num_complex::Complex;

    #[test]
    fn test_eq_bin_centers_are_logarithmic() {
        let centers = EqBinCenters::new();
        // First bin should be near 20Hz
        assert!(
            centers.centers[0] >= 15.0 && centers.centers[0] <= 25.0,
            "first bin {:?} not near 20Hz",
            centers.centers[0]
        );
        // Last bin should be near 16kHz
        assert!(
            centers.centers[511] >= 15000.0 && centers.centers[511] <= 20000.0,
            "last bin {:?} not near 16kHz",
            centers.centers[511]
        );
        // Bins should be monotonically increasing
        for w in centers.centers.windows(2) {
            assert!(
                w[0] < w[1],
                "bins not monotonically increasing: {} >= {}",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn test_eq_bin_centers_count() {
        let centers = EqBinCenters::new();
        assert_eq!(centers.centers.len(), NUM_EQ_BINS);
    }

    #[test]
    fn test_linear_bin_centers_spacing() {
        let sample_rate = 44100.0;
        let max_freq = sample_rate / 4.0;
        let bin_centers = LinearBinCenters::new(sample_rate, max_freq);

        assert!((bin_centers.centers[0] - 0.0).abs() < 1e-4);
        assert!((bin_centers.centers[NUM_EQ_BINS - 1] - max_freq).abs() < 1e-4);

        for (i, &center) in bin_centers.centers.iter().enumerate().take(NUM_EQ_BINS) {
            let expected = (i as f32 / (NUM_EQ_BINS - 1) as f32) * max_freq;
            assert!((center - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn test_linear_bin_centers_process() {
        let sample_rate = 44100.0;
        let max_freq = sample_rate / 4.0;
        let bin_centers = LinearBinCenters::new(sample_rate, max_freq);

        let mut spectrum = vec![Complex::new(0.0f32, 0.0f32); FFT_SIZE / 2 + 1];
        let target_idx = FFT_SIZE / 8; //lands in the middle of the new range (0..sample_rate/4)
        spectrum[target_idx] = Complex::new(10.0f32, 0.0f32);

        let mut prev_bins = [0.0f32; NUM_EQ_BINS];
        let mut rolling_max = 0.0f32;

        let processed = bin_centers.process(
            &spectrum,
            sample_rate,
            &mut prev_bins,
            1.0,
            1.0,
            &mut rolling_max,
            0.99,
            1.0,
            true,
            1.0,
            false, // use_equalization
            true,  // normalize
        );

        let max_idx = processed
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0;
        assert!((max_idx as i32 - (NUM_EQ_BINS / 2) as i32).abs() <= 5);
        assert!(processed[max_idx] > 0.5);
    }
}
