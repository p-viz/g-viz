//! Visual effects layer (lifted from t-viz): effect trait, bind group
//! helpers, layout entries and built-in effects.
//!
//! `layout_entries` is extracted verbatim from t-viz's
//! `vis/dynamic_effect.rs::create_base_layout_entries`; the dynamic-effect
//! machinery itself lands with the shader-ecosystem phase.

pub mod bind_group;
pub mod effect_trait;
pub mod equaliser_bars;
pub mod glitch;
pub mod layout_entries;
pub mod spectrogram;

pub use effect_trait::VisualEffect;
pub use equaliser_bars::EqualiserBarsEffect;
pub use glitch::GlitchCutEffect;
pub use spectrogram::SpectrogramEffect;
