//! FFT analysis layer: frequency bands and audio features.

pub mod bands;
pub mod features;

pub use bands::{
    Band, BandConfig, BandEnergy, BandHistory, compute_band_energy, default_band_config,
};
pub use features::{AudioFeatures, BeatDetector};
