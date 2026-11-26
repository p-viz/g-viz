//! Per-frame audio → AudioFeatures analysis (extracted from t-viz
//! `engine/frame.rs::process_audio_frame` + `engine/audio_analysis.rs`).
//!
//! Owns all rolling history/state; each frame pops samples from the
//! [`AudioEngine`] FFT ring, runs stereo FFT, band energies, EQ/linear/
//! MilkDrop bin shaping, beat detection and MilkDrop temporal averages,
//! then produces one [`AudioFeatures`] for the effect layer.

use crate::audio::AudioEngine;
use crate::fft::bands;
use crate::fft::eq_bins::{EqBinCenters, FFT_SIZE, LinearBinCenters, NUM_EQ_BINS};
use crate::fft::features::{AudioFeatures, BeatDetector};
use crate::fft::processor::FFTProcessor;
use rustfft::num_complex::Complex;

/// Engine gain scale applied to the sensitivity setting.
///
/// Reclassified after user testing (2026-08): the response previously
/// delivered by the "low" preset (0.5) is now the "default" (1.0).
/// Effective gain = setting × 0.5, so the tested-good response sits at
/// the default dial position and saved values keep their dial meaning.
/// Mirrors t-viz `engine/frame.rs::SENSITIVITY_SCALE`.
const SENSITIVITY_SCALE: f32 = 0.5;

/// UTC date decomposition from Unix seconds (Howard Hinnant's algorithm;
/// ported from t-viz `engine/app.rs`).
fn unix_epoch_to_utc_date(secs: i64) -> (i64, u32, u32) {
    const SECS_PER_DAY: i64 = 86_400;
    let days = secs.div_euclid(SECS_PER_DAY);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    (y, m as u32, d as u32)
}

struct AnalysisState {
    fft_processor: FFTProcessor,
    spectrum_copy: Vec<Complex<f32>>,
    left_spectrum: Vec<Complex<f32>>,
    right_spectrum: Vec<Complex<f32>>,
    current_sample_rate: f32,
    band_config: bands::BandConfig,
    beat_detector: BeatDetector,
    eq_centers: EqBinCenters,
    linear_centers: LinearBinCenters,
    prev_eq_bins: [f32; NUM_EQ_BINS],
    eq_rolling_max: f32,
    prev_linear_bins_l: [f32; NUM_EQ_BINS],
    prev_linear_bins_r: [f32; NUM_EQ_BINS],
    linear_rolling_max_l: f32,
    linear_rolling_max_r: f32,
    prev_milkdrop_bins_l: [f32; NUM_EQ_BINS],
    prev_milkdrop_bins_r: [f32; NUM_EQ_BINS],
    milkdrop_rolling_max_l: f32,
    milkdrop_rolling_max_r: f32,
    milkdrop_bass_avg: f32,
    milkdrop_mid_avg: f32,
    milkdrop_treble_avg: f32,
    milkdrop_bass_long_avg: f32,
    milkdrop_mid_long_avg: f32,
    milkdrop_treble_long_avg: f32,
    milkdrop_frame_count: usize,
    is_milkdrop: bool,
    fft_attack: f32,
    fft_decay: f32,
    read_buf: Vec<f32>,
    last_beat: bool,
    left_history: Vec<f32>,
    right_history: Vec<f32>,
}

impl AnalysisState {
    fn new(sample_rate: f32) -> Self {
        let fft_processor = FFTProcessor::new(FFT_SIZE);
        let spectrum_copy = vec![Complex::default(); FFT_SIZE / 2 + 1];
        let left_spectrum = vec![Complex::default(); FFT_SIZE / 2 + 1];
        let right_spectrum = vec![Complex::default(); FFT_SIZE / 2 + 1];
        let band_config = bands::default_band_config(FFT_SIZE, sample_rate);
        let beat_detector = BeatDetector::new(0.3, 120);
        let eq_centers = EqBinCenters::new();
        let linear_centers = LinearBinCenters::new(sample_rate, sample_rate / 4.0);

        Self {
            fft_processor,
            spectrum_copy,
            left_spectrum,
            right_spectrum,
            current_sample_rate: sample_rate,
            band_config,
            beat_detector,
            eq_centers,
            linear_centers,
            prev_eq_bins: [0.0; NUM_EQ_BINS],
            eq_rolling_max: 0.0,
            prev_linear_bins_l: [0.0; NUM_EQ_BINS],
            prev_linear_bins_r: [0.0; NUM_EQ_BINS],
            linear_rolling_max_l: 0.0,
            linear_rolling_max_r: 0.0,
            prev_milkdrop_bins_l: [0.0; NUM_EQ_BINS],
            prev_milkdrop_bins_r: [0.0; NUM_EQ_BINS],
            milkdrop_rolling_max_l: 0.0,
            milkdrop_rolling_max_r: 0.0,
            milkdrop_bass_avg: 1.0,
            milkdrop_mid_avg: 1.0,
            milkdrop_treble_avg: 1.0,
            milkdrop_bass_long_avg: 1.0,
            milkdrop_mid_long_avg: 1.0,
            milkdrop_treble_long_avg: 1.0,
            milkdrop_frame_count: 0,
            is_milkdrop: false,
            fft_attack: 0.15,
            fft_decay: 0.15,
            read_buf: vec![0.0f32; FFT_SIZE * 2],
            last_beat: false,
            left_history: vec![0.0f32; FFT_SIZE],
            right_history: vec![0.0f32; FFT_SIZE],
        }
    }
}

/// Frame-pulled analyzer producing one [`AudioFeatures`] per frame.
pub struct AudioAnalyzer {
    state: AnalysisState,
    /// FFT sensitivity multiplier (t-viz CLI `--sensitivity`; default 1.0).
    pub sensitivity: f32,
}

impl AudioAnalyzer {
    pub fn new(sensitivity: f32) -> Self {
        Self {
            state: AnalysisState::new(44100.0),
            sensitivity,
        }
    }

    /// Set the temporal FFT attack/decay coefficients advertised by the
    /// active effect (MilkDrop presets override the 0.15 defaults).
    pub fn set_fft_attack_decay(&mut self, attack: f32, decay: f32) {
        self.state.fft_attack = attack;
        self.state.fft_decay = decay;
    }

    /// Set whether the active effect is a MilkDrop preset. Gates the
    /// MilkDrop-style relative/attenuation values on [`AudioFeatures`]
    /// (t-viz parity: non-MilkDrop effects keep band-EMA relatives).
    pub fn set_is_milkdrop(&mut self, is_milkdrop: bool) {
        self.state.is_milkdrop = is_milkdrop;
    }

    pub fn last_beat(&self) -> bool {
        self.state.last_beat
    }

    /// Re-enter fast MilkDrop long-average adaptation on track changes so a
    /// quiet track following a loud track doesn't suppress `bass_rel`/`mid_rel`
    /// for several seconds.
    pub fn reset_milkdrop_averages(&mut self) {
        self.state.milkdrop_frame_count = 0;
    }

    /// Pull samples from `audio`, run the full pipeline, and produce this
    /// frame's features. Returns `None` when nothing new is available.
    pub fn analyze(&mut self, audio: &mut AudioEngine, dt: f32) -> Option<AudioFeatures> {
        let sample_rate = audio.sample_rate() as f32;
        if (sample_rate - self.state.current_sample_rate).abs() > 1.0 {
            self.state.current_sample_rate = sample_rate;
            self.state.band_config = bands::default_band_config(FFT_SIZE, sample_rate);
            self.state.linear_centers = LinearBinCenters::new(sample_rate, sample_rate / 4.0);
        }

        // Drain the FFT ring buffer if the decode thread requested a clear (EOF/error)
        if audio.take_fft_clear_flag() {
            audio.fft_consumer_drain();
            self.state.left_history.fill(0.0);
            self.state.right_history.fill(0.0);
        }

        let available = audio.fft_consumer_len();
        if available == 0 && !audio.is_playing() {
            return None;
        }

        let (left_samples, right_samples, waveform, left_waveform, right_waveform, rms_l, rms_r) = {
            let channels = audio.channels() as usize;

            if available > 0 {
                let read_len = available.min(FFT_SIZE * 2);
                self.state.read_buf[..read_len].fill(0.0);
                let n = audio.fft_consumer_pop(&mut self.state.read_buf[..read_len]);
                let read_buf = &self.state.read_buf[..n];

                if channels == 2 {
                    let pairs = n / 2;
                    if pairs > 0 {
                        let to_slide = pairs.min(FFT_SIZE);
                        self.state.left_history.rotate_left(to_slide);
                        self.state.right_history.rotate_left(to_slide);

                        let start_idx = pairs - to_slide;
                        for i in 0..to_slide {
                            self.state.left_history[FFT_SIZE - to_slide + i] =
                                read_buf[(start_idx + i) * 2];
                            self.state.right_history[FFT_SIZE - to_slide + i] =
                                read_buf[(start_idx + i) * 2 + 1];
                        }
                    }
                } else {
                    let to_slide = n.min(FFT_SIZE);
                    if to_slide > 0 {
                        self.state.left_history.rotate_left(to_slide);
                        self.state.right_history.rotate_left(to_slide);

                        let start_idx = n - to_slide;
                        self.state.left_history[FFT_SIZE - to_slide..]
                            .copy_from_slice(&read_buf[start_idx..]);
                        self.state.right_history[FFT_SIZE - to_slide..]
                            .copy_from_slice(&read_buf[start_idx..]);
                    }
                }
            }

            let mut left_samples = [0.0f32; FFT_SIZE];
            let mut right_samples = [0.0f32; FFT_SIZE];
            left_samples.copy_from_slice(&self.state.left_history);
            right_samples.copy_from_slice(&self.state.right_history);

            let mut left_waveform = [0.0f32; 512];
            let mut right_waveform = [0.0f32; 512];
            let mut waveform = [0.0f32; 512];

            left_waveform.copy_from_slice(&self.state.left_history[FFT_SIZE - 512..]);
            right_waveform.copy_from_slice(&self.state.right_history[FFT_SIZE - 512..]);
            for i in 0..512 {
                waveform[i] = (left_waveform[i] + right_waveform[i]) * 0.5;
            }

            let mut sum_l = 0.0f32;
            let mut sum_r = 0.0f32;
            for i in (FFT_SIZE - 512)..FFT_SIZE {
                sum_l += self.state.left_history[i] * self.state.left_history[i];
                sum_r += self.state.right_history[i] * self.state.right_history[i];
            }
            let rms_l = (sum_l / 512.0).sqrt();
            let rms_r = (sum_r / 512.0).sqrt();

            (
                left_samples,
                right_samples,
                waveform,
                left_waveform,
                right_waveform,
                rms_l,
                rms_r,
            )
        };

        let left_spectrum_ref = self.state.fft_processor.process(&left_samples);
        let copy_len_l = left_spectrum_ref.len().min(self.state.left_spectrum.len());
        self.state.left_spectrum[..copy_len_l].copy_from_slice(&left_spectrum_ref[..copy_len_l]);

        let right_spectrum_ref = self.state.fft_processor.process(&right_samples);
        let copy_len_r = right_spectrum_ref
            .len()
            .min(self.state.right_spectrum.len());
        self.state.right_spectrum[..copy_len_r].copy_from_slice(&right_spectrum_ref[..copy_len_r]);

        for i in 0..self.state.spectrum_copy.len() {
            self.state.spectrum_copy[i] = Complex::new(
                (self.state.left_spectrum[i].re + self.state.right_spectrum[i].re) * 0.5,
                (self.state.left_spectrum[i].im + self.state.right_spectrum[i].im) * 0.5,
            );
        }

        let bands_energy = bands::compute_band_energy(
            &self.state.spectrum_copy,
            &self.state.band_config,
            self.state.fft_processor.band_history_mut(),
        );

        let fft_attack = self.state.fft_attack;
        let fft_decay = self.state.fft_decay;
        let sensitivity = self.sensitivity * SENSITIVITY_SCALE;

        let attack_coeff = if fft_attack > 0.0 {
            1.0 - (-dt / fft_attack).exp()
        } else {
            1.0
        };
        let decay_coeff = if fft_decay > 0.0 {
            1.0 - (-dt / fft_decay).exp()
        } else {
            1.0
        };

        let bins = self.state.eq_centers.process(
            &self.state.spectrum_copy,
            sample_rate,
            &mut self.state.prev_eq_bins,
            0.35,
            0.35,
            &mut self.state.eq_rolling_max,
            0.99,
            sensitivity,
            false,
            1.0,
        );

        let left_raw = self
            .state
            .linear_centers
            .compute_raw_magnitudes(&self.state.left_spectrum, sample_rate);
        let right_raw = self
            .state
            .linear_centers
            .compute_raw_magnitudes(&self.state.right_spectrum, sample_rate);

        let left_linear_bins = LinearBinCenters::smooth_and_process(
            &left_raw,
            &mut self.state.prev_linear_bins_l,
            0.35,
            0.35,
            &mut self.state.linear_rolling_max_l,
            0.99,
            sensitivity,
            true,
            1.0,
            false,
            true,
        );
        let right_linear_bins = LinearBinCenters::smooth_and_process(
            &right_raw,
            &mut self.state.prev_linear_bins_r,
            0.35,
            0.35,
            &mut self.state.linear_rolling_max_r,
            0.99,
            sensitivity,
            true,
            1.0,
            false,
            true,
        );

        let left_milkdrop_bins = LinearBinCenters::smooth_and_process(
            &left_raw,
            &mut self.state.prev_milkdrop_bins_l,
            attack_coeff,
            decay_coeff,
            &mut self.state.milkdrop_rolling_max_l,
            0.99,
            sensitivity * 3.2,
            false,
            10.0,
            true,
            false,
        );
        let right_milkdrop_bins = LinearBinCenters::smooth_and_process(
            &right_raw,
            &mut self.state.prev_milkdrop_bins_r,
            attack_coeff,
            decay_coeff,
            &mut self.state.milkdrop_rolling_max_r,
            0.99,
            sensitivity * 3.2,
            false,
            10.0,
            true,
            false,
        );

        self.state.milkdrop_frame_count += 1;

        let mut mono_milkdrop_bins = [0.0f32; 512];
        for i in 0..512 {
            mono_milkdrop_bins[i] = (left_milkdrop_bins[i] + right_milkdrop_bins[i]) * 0.5;
        }

        let imm_bass: f32 = mono_milkdrop_bins[0..85].iter().sum();
        let imm_mid: f32 = mono_milkdrop_bins[85..170].iter().sum();
        let imm_treble: f32 = mono_milkdrop_bins[170..256].iter().sum();

        let rate_bass = (if imm_bass > self.state.milkdrop_bass_avg {
            0.2f32
        } else {
            0.5f32
        })
        .powf(30.0 * dt);
        let rate_mid = (if imm_mid > self.state.milkdrop_mid_avg {
            0.2f32
        } else {
            0.5f32
        })
        .powf(30.0 * dt);
        let rate_treble = (if imm_treble > self.state.milkdrop_treble_avg {
            0.2f32
        } else {
            0.5f32
        })
        .powf(30.0 * dt);

        let rate_long = (if self.state.milkdrop_frame_count < 50 {
            0.9f32
        } else {
            0.992f32
        })
        .powf(30.0 * dt);

        self.state.milkdrop_bass_avg =
            self.state.milkdrop_bass_avg * rate_bass + imm_bass * (1.0 - rate_bass);
        self.state.milkdrop_mid_avg =
            self.state.milkdrop_mid_avg * rate_mid + imm_mid * (1.0 - rate_mid);
        self.state.milkdrop_treble_avg =
            self.state.milkdrop_treble_avg * rate_treble + imm_treble * (1.0 - rate_treble);

        self.state.milkdrop_bass_long_avg =
            self.state.milkdrop_bass_long_avg * rate_long + imm_bass * (1.0 - rate_long);
        self.state.milkdrop_mid_long_avg =
            self.state.milkdrop_mid_long_avg * rate_long + imm_mid * (1.0 - rate_long);
        self.state.milkdrop_treble_long_avg =
            self.state.milkdrop_treble_long_avg * rate_long + imm_treble * (1.0 - rate_long);

        let bass_rel = if self.state.milkdrop_bass_long_avg.abs() < 0.001 {
            1.0f32
        } else {
            imm_bass / self.state.milkdrop_bass_long_avg
        };
        let mid_rel = if self.state.milkdrop_mid_long_avg.abs() < 0.001 {
            1.0f32
        } else {
            imm_mid / self.state.milkdrop_mid_long_avg
        };
        let treble_rel = if self.state.milkdrop_treble_long_avg.abs() < 0.001 {
            1.0f32
        } else {
            imm_treble / self.state.milkdrop_treble_long_avg
        };

        let bass_att = if self.state.milkdrop_bass_long_avg.abs() < 0.001 {
            1.0f32
        } else {
            self.state.milkdrop_bass_avg / self.state.milkdrop_bass_long_avg
        };
        let mid_att = if self.state.milkdrop_mid_long_avg.abs() < 0.001 {
            1.0f32
        } else {
            self.state.milkdrop_mid_avg / self.state.milkdrop_mid_long_avg
        };
        let treble_att = if self.state.milkdrop_treble_long_avg.abs() < 0.001 {
            1.0f32
        } else {
            self.state.milkdrop_treble_avg / self.state.milkdrop_treble_long_avg
        };

        let total_energy_rel = bass_rel + mid_rel + treble_rel;
        let total_energy_att = bass_att + mid_att + treble_att;

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        let secs = now.as_secs();
        let nanos = now.subsec_nanos() as f32 / 1_000_000_000.0;
        let (year, month, day) = unix_epoch_to_utc_date(secs as i64);
        let seconds_since_midnight = (secs % 86400) as f32 + nanos;
        let i_date = [
            year as f32,
            month as f32,
            day as f32,
            seconds_since_midnight,
        ];

        let mut features = AudioFeatures::from_band_energy(&bands_energy);
        features.set_bins(bins);
        features.set_linear_bins(left_linear_bins, right_linear_bins);
        features.set_milkdrop_bins(left_milkdrop_bins, right_milkdrop_bins);
        features.set_waveforms(waveform, left_waveform, right_waveform);
        features.set_i_audio_level(rms_l, rms_r);
        features.set_i_date(i_date);

        if self.state.is_milkdrop {
            features.bass_rel = bass_rel;
            features.mid_rel = mid_rel;
            features.treble_rel = treble_rel;
            features.total_energy_rel = total_energy_rel;
            features.set_milkdrop_attenuation(bass_att, mid_att, treble_att, total_energy_att);
        } else {
            features.set_milkdrop_attenuation(
                features.bass,
                features.mid,
                features.treble,
                features.total_energy,
            );
        }

        let is_beat = self.state.beat_detector.detect(&features);
        features.set_beat(is_beat);
        self.state.last_beat = is_beat;

        Some(features)
    }
}
