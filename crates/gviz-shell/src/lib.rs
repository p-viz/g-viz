//! gviz-shell — application shell for g-viz.
//!
//! Ported from rWSIUI (itself a port of VSIUI): windowing, wgpu surface
//! rendering with a scene-then-overlay frame composition, Dear ImGui
//! integration, JSON config persistence, ring-buffer logging and a
//! background task queue.

mod executor;

pub use executor::block_on;

pub mod app;
pub mod config;
pub mod dialog;
pub mod error;
pub mod logger;
pub mod oneshot;
pub mod renderer;
pub mod stage;
pub mod task_queue;
pub mod ui;
pub mod vsync;
pub mod window;
