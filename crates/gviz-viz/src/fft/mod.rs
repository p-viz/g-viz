//! FFT analysis layer: processors, frequency bands and audio features.

pub mod bands;
pub mod eq_bins;
pub mod features;
pub mod processor;

pub use bands::{
    Band, BandConfig, BandEnergy, BandHistory, compute_band_energy, default_band_config,
};
pub use eq_bins::{EqBinCenters, LinearBinCenters, NUM_EQ_BINS};
pub use features::{AudioFeatures, BeatDetector};
pub use processor::FFTProcessor;

/// FFT window size shared across the analysis pipeline (t-viz parity).
pub use eq_bins::FFT_SIZE;
