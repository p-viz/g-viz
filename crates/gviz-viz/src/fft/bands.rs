use rustfft::num_complex::Complex;

/// Frequency band categories.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Band {
    Bass,
    Mid,
    Treble,
}

/// Configuration for frequency band ranges.
#[derive(Debug)]
pub struct BandConfig {
    pub bass_range: (usize, usize), // (start_bin, end_bin)
    pub mid_range: (usize, usize),
    pub treble_range: (usize, usize),
}

/// Computed energy for each frequency band.
#[derive(Clone, Copy, Debug, Default)]
pub struct BandEnergy {
    pub bass: f32,
    pub mid: f32,
    pub treble: f32,
    pub bass_rel: f32,
    pub mid_rel: f32,
    pub treble_rel: f32,
}

/// History of band energies for exponential moving average calculation.
#[derive(Debug, Clone)]
pub struct BandHistory {
    pub bass_avg: f32,
    pub mid_avg: f32,
    pub treble_avg: f32,
    pub smoothing: f32,
}

impl Default for BandHistory {
    fn default() -> Self {
        Self {
            bass_avg: 1.0,
            mid_avg: 1.0,
            treble_avg: 1.0,
            smoothing: 0.95, // MilkDrop typically uses a slow decay like 0.95 or 0.98 for averages
        }
    }
}

/// Compute band energies from the FFT spectrum and normalize using both max-normalization
/// and exponential moving average relative normalization.
pub fn compute_band_energy(
    spectrum: &[Complex<f32>],
    config: &BandConfig,
    history: &mut BandHistory,
) -> BandEnergy {
    let bass = energy_range(spectrum, config.bass_range.0, config.bass_range.1);
    let mid = energy_range(spectrum, config.mid_range.0, config.mid_range.1);
    let treble = energy_range(spectrum, config.treble_range.0, config.treble_range.1);

    // Update EMA
    history.bass_avg = history.bass_avg * history.smoothing + bass * (1.0 - history.smoothing);
    history.mid_avg = history.mid_avg * history.smoothing + mid * (1.0 - history.smoothing);
    history.treble_avg =
        history.treble_avg * history.smoothing + treble * (1.0 - history.smoothing);

    // Relative normalization relative to history average. Floor average at 1e-4 to avoid division by zero.
    let bass_rel = bass / history.bass_avg.max(1e-4);
    let mid_rel = mid / history.mid_avg.max(1e-4);
    let treble_rel = treble / history.treble_avg.max(1e-4);

    // Max normalization relative to max energy in this frame
    let max_energy = bass.max(mid).max(treble);
    let divisor = max_energy.max(1e-4);
    let (bass_max, mid_max, treble_max) = if divisor > 0.0 {
        (bass / divisor, mid / divisor, treble / divisor)
    } else {
        (0.0, 0.0, 0.0)
    };

    BandEnergy {
        bass: bass_max,
        mid: mid_max,
        treble: treble_max,
        bass_rel,
        mid_rel,
        treble_rel,
    }
}

/// Helper: sum of |re² + im²| for bins in [start, end).
pub fn energy_range(spectrum: &[Complex<f32>], start: usize, end: usize) -> f32 {
    if spectrum.is_empty() || start >= spectrum.len() {
        return 0.0;
    }
    let end = end.min(spectrum.len());
    spectrum[start..end]
        .iter()
        .map(|c| c.re * c.re + c.im * c.im)
        .sum()
}

/// Create a default band config based on FFT size and sample rate.
///
/// Calculates traditional MilkDrop frequency ranges:
/// - Bass: 20 Hz to 320 Hz
/// - Mid: 320 Hz to 2800 Hz
/// - Treble: 2800 Hz to Nyquist
pub fn default_band_config(fft_size: usize, sample_rate: f32) -> BandConfig {
    let freq_to_bin = |f: f32| -> usize { (f * fft_size as f32 / sample_rate).round() as usize };

    let bass_start = freq_to_bin(20.0).max(1);
    let bass_end = freq_to_bin(320.0);
    let mid_end = freq_to_bin(2800.0);
    let num_bins = fft_size / 2 + 1;

    BandConfig {
        bass_range: (bass_start, bass_end),
        mid_range: (bass_end, mid_end),
        treble_range: (mid_end, num_bins),
    }
}

/// Sum all band energies.
pub fn total_energy(bands: &BandEnergy) -> f32 {
    bands.bass + bands.mid + bands.treble
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustfft::num_complex::Complex;

    #[test]
    fn test_compute_band_energy_decoupled() {
        let config = BandConfig {
            bass_range: (0, 2),
            mid_range: (2, 4),
            treble_range: (4, 6),
        };
        let mut history = BandHistory {
            bass_avg: 1.0,
            mid_avg: 1.0,
            treble_avg: 1.0,
            smoothing: 0.5,
        };

        // Create spectrum: bass total energy = 4.0, mid = 0.0, treble = 0.0
        let mut spectrum = vec![Complex::new(0.0, 0.0); 6];
        spectrum[0] = Complex::new(2.0, 0.0); // energy = 2.0^2 + 0.0^2 = 4.0

        let energies = compute_band_energy(&spectrum, &config, &mut history);

        // Max energy is 4.0. Bass max-normalized should be 1.0, others 0.0
        assert_eq!(energies.bass, 1.0);
        assert_eq!(energies.mid, 0.0);
        assert_eq!(energies.treble, 0.0);

        // Relative normalization: energy / history_avg
        // bass history_avg updated = 1.0 * 0.5 + 4.0 * 0.5 = 2.5
        // mid history_avg updated = 1.0 * 0.5 + 0.0 * 0.5 = 0.5
        // treble history_avg updated = 1.0 * 0.5 + 0.0 * 0.5 = 0.5
        // bass_rel = 4.0 / 2.5 = 1.6
        assert!((energies.bass_rel - 1.6).abs() < 1e-5);
        assert_eq!(energies.mid_rel, 0.0);
        assert_eq!(energies.treble_rel, 0.0);
    }
}
