//! Configuration defaults (extracted from t-viz `config/defaults.rs`).
//!
//! g-viz keeps only the MilkDrop parameter-defaults table consumed by the
//! lifted effect layer; CLI/settings parsing is replaced by the shell's
//! config + UI.

pub mod defaults;

pub use defaults::{MILKDROP_DEFAULTS, get_milkdrop_default};
