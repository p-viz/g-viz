# Porting Map (Origin → `g-viz`)

Record of where each `g-viz` subsystem originated and any deliberate divergences from its upstream source. Keep this table current when lifting code from `t-viz` — the lift rules live in [`AGENTS.md`](../AGENTS.md) ("Lift & adapt from `t-viz`").

## Subsystem Map

| Origin | `g-viz` | Notes |
|---|---|---|
| `rWSIUI` `app.rs` | `gviz-shell/src/app.rs` | Generic over `Stage`; tray/chime/gamepad demo removed; file-drop, keyboard, and native dialog hooks added |
| `rWSIUI` `renderer.rs` | `gviz-shell/src/renderer.rs` | `render_frame` split into scene + overlay closures |
| `rWSIUI` `ui.rs` / `window.rs` / `logger.rs` / `vsync.rs` | `gviz-shell/src/` | Adapted: 6 tri-color ImGui themes (`p-viz` Neon Sunset default), HiDPI scaling, embedded RGBA window icon |
| `rWSIUI` `config.rs` | `gviz-shell/src/config.rs` | Tray fields removed; viz settings, render-height cap, theme, and macOS `.app` bundle `app_data_dir` added |
| `rWSIUI` `task_queue.rs` | `gviz-shell/src/task_queue.rs` | 4 MB worker stack added for shader compilation & async callbacks |
| `g-viz` original | `gviz-shell/src/dialog.rs` | Non-blocking cross-platform file/folder dialogs via SDL3 (`SDL_ShowFileDialogWithProperties`) |
| `rWSIUI` `windows.rs` | `gviz/src/main.rs`, `info_bar.rs`, `keys.rs` | Replaced demo windows with Info Bar (`t-viz` parity), Media/Presets panel, Settings panel, HUD pills, `t-viz` keymap, and Debug Log Console |
| `t-viz` `fft/*.rs` | `gviz-viz/src/fft/` | Verbatim (all four modules) |
| `t-viz` `renderer/{bindings,pipeline,render_graph,uniform}.rs` | `gviz-viz/src/renderer/` | Verbatim (`f32_to_f16_bits` extracted to `renderer/f16.rs`; `gpu.rs`/`texture.rs` replaced by `gviz-shell`) |
| `t-viz` `vis/{effect_trait,bind_group}.rs` | `gviz-viz/src/vis/` | Verbatim |
| `t-viz` `vis/{equaliser_bars,spectrogram,oscilloscope,glitch}.rs` | `gviz-viz/src/vis/` | Verbatim |
| `t-viz` `vis/effect_registry.rs` | `gviz-viz/src/vis/effect_registry.rs` | Verbatim + one-shot `report_preset_skipped` logging and GL-safe CPU-only prefetch toggle |
| `t-viz` `vis/{dynamic_effect,wgsl_effect,shadertoy_effect,isf_effect,isf_uniform,milkdrop_effect,milkdrop_pipelines,geom_pipelines,texture_registry,shadertoy_textures}.rs` | `gviz-viz/src/vis/` | Verbatim; kept in lock-step with `t-viz` |
| `t-viz` `shaders/*.rs` | `gviz-viz/src/shaders/` | Verbatim; transpilation delegates to `l-viz` (`transpile_contract`, `transpile_isf`, `transpile_shadertoy`) |
| `t-viz` `assets/{milkdrop,shadertoy,textures}` | `gviz-viz/assets/` | Embedded via `include_bytes!` (MilkDrop textures, Shadertoy media pack, `pviz.jpg` icon/fallback) |
| `t-viz` `engine/state.rs` (`TransientState`, playlist/preset state) | `gviz-viz/src/engine/` | Extracted; full TUI `EngineState` replaced by `VizStage` seam + UI links |
| `t-viz` `config/defaults.rs` | `gviz-viz/src/config/defaults.rs` | Extracted; CLI/TOML settings replaced by `gviz-shell::Config` + Settings UI |
| `t-viz` `audio/**` (`mod`, `loader`, `player`, `macos_loopback`, `seek`, `scan`, `tracker`, `sid/*`) | `gviz-viz/src/audio/` | Verbatim full set (retro MOD/XM/S3M/IT + C64 SID + macOS CoreAudio Process Tap + WSL loopback guard); doctest crate paths `t_viz` → `gviz_viz` |
| `t-viz` `engine/{frame,audio_analysis}.rs` | `gviz-viz/src/analysis.rs` + `stage.rs` | Standalone `AudioAnalyzer` + `VizStage` implementing `gviz_shell::Stage` |
