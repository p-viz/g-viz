# AGENTS.md — g-viz

Agentic coding guidelines. For project context see README.md; sibling
references live in `../rWSIUI` (shell origin) and `../t-viz` (viz-core
origin).

## Toolchain

- **rustc 1.98** (pinned in `rust-toolchain.toml`), edition 2024
- **wgpu 30.0.1** — must stay aligned with t-viz and l-viz's naga 30 target;
  never bump unilaterally
- **Dear ImGui via dear-imgui-rs 0.17** (multi-viewport features enabled on
  the rs + sdl3 crates; `ConfigFlags::VIEWPORTS_ENABLE` stays unset)
- Build system: plain Cargo workspace; SDL3/cimgui compile from source
  (requires cmake, ninja, C compiler)

## Workflow (red/green TDD)

1. Write failing tests for new behavior (`#[cfg(test)]` module, bottom of file).
2. Confirm red (`cargo test -p <crate> <module>`).
3. Implement minimally; confirm green.
4. Gates before commit: `cargo fmt --all`, `cargo clippy --workspace
   --all-targets` (zero warnings), full `cargo test --workspace`.

## Conventions

- Modules: snake_case files, one subsystem per file; tests live at the bottom.
- Types/traits: PascalCase; functions: snake_case; constants: SCREAMING_SNAKE.
- Errors: `thiserror` enums per subsystem in `error.rs` or module-local;
  `anyhow::Result` only at the `Application`/`main` boundary.
- Logging: use the `log` facade or `gviz_shell::logger::{info,warning,error,debug}`;
  never `println!` outside tests.
- Unsafe: confined and documented — `renderer.rs::new` (surface from raw
  window handles), `ui::init_platform` (upstream contract). Every `unsafe fn`
  body needs explicit `unsafe {}` blocks (edition 2024).
- Threading: all rendering on the main thread; background work only through
  `TaskQueue` (worker has a 4 MB stack — required for shader compilation).
- Config saves are dispatched off the render thread via TaskQueue.

## Architecture rules

- **Shell/viz boundary:** `gviz-shell` depends only on wgpu/sdl3/imgui. It
  drives a generic `Stage` trait (`stage.rs`) — no shader or audio types may
  leak into it. `gviz-viz` implements `Stage` via `VizStage`.
- **Frame composition:** the stage renders effects into an offscreen scene
  target, then same-format-copies it into the swapchain texture (surface is
  configured with `COPY_DST`). The overlay pass loads when the scene reports
  coverage. Effects must fully cover the target or report `false`.
- **Delta timing:** `last_frame` resets immediately AFTER measuring delta at
  the top of the loop — never at the loop tail. Resetting late excludes all
  render work from delta and freezes shader time (this shipped once; don't
  regress it). Effects receive dt via `Stage::update`, and update+bind+render
  run inside `render_scene` in t-viz's exact order.
- **Dynamic-effect plumbing:** per frame the stage uploads three audio
  textures (combined/ISF-FFT/ISF-wave; bins choice depends on
  `effect.is_milkdrop()`), calls `bind_textures(...)` with feedback +
  intermediate views, then renders via `render_graph()` (with MilkDrop blur
  callback on "Composite Pass") or direct `render(...)`. Feedback ping-pong:
  swap scene↔feedback pre-render for single-pass; swap feedback↔intermediate
  post-render for multi-pass (t-viz GpuRenderer parity).
- **Lift & adapt from t-viz:** keep lifted files' module paths identical to
  t-viz (`crate::fft::features`, `crate::renderer::*`, `crate::vis::*`) so
  future re-lifts are diff-friendly. Note any divergence in the module doc.
- **wgpu version alignment:** t-viz pins wgpu 30; l-viz validates against
  naga 30. Contract shaders compiled here must remain byte-compatible.

## Subsystem map (origin → g-viz)

| Origin | g-viz | Notes |
|---|---|---|
| rWSIUI app.rs | gviz-shell app.rs | Generic over Stage; tray/chime/gamepad demo removed; drop-file hook added |
| rWSIUI renderer.rs | gviz-shell renderer.rs | render_frame split into scene + overlay closures |
| rWSIUI ui.rs/window.rs/logger.rs/vsync.rs | verbatim | crate renames only |
| rWSIUI config.rs | gviz-shell config.rs | Tray fields removed; sensitivity field added |
| rWSIUI task_queue.rs | gviz-shell task_queue.rs | 4 MB worker stack added |
| rwsui windows.rs | gviz bin main.rs | Demo windows → transport/preset/settings windows + log console port |
| t-viz fft/*.rs | gviz-viz fft/ | verbatim (all four modules) |
| t-viz renderer/{bindings,pipeline,render_graph,uniform}.rs | gviz-viz renderer/ | verbatim (gpu.rs/texture.rs deferred; f32_to_f16_bits extracted to renderer/f16.rs) |
| t-viz vis/{effect_trait,bind_group}.rs | gviz-viz vis/ | verbatim |
| t-viz vis/{equaliser_bars,spectrogram,glitch}.rs | gviz-viz vis/ | verbatim |
| t-viz vis/effect_registry.rs | gviz-viz vis/ | verbatim + one divergence: `report_preset_skipped` warns once per distinct reason (hosts probe `get_or_compile_effect` several times per frame) |
| t-viz vis/dynamic_effect.rs + {wgsl_effect,shadertoy_effect,isf_effect,isf_uniform,milkdrop_effect,milkdrop_pipelines,geom_pipelines,texture_registry,shadertoy_textures}.rs | gviz-viz vis/ | verbatim; two cosmetic clippy fixes applied upstream-worthy (unused mut, needless borrow) |
| t-viz shaders/*.rs | gviz-viz shaders/ | verbatim; transpilation delegates to l-viz (contract MilkDrop, WGSL-IN Shadertoy/ISF) |
| t-viz assets/{shadertoy,textures} | gviz-viz assets/ | embedded via include_bytes (3.25 MiB total) |
| t-viz engine/state.rs TransientState | gviz-viz engine/state.rs | extracted; full EngineState replaced by Stage seam + UI links |
| t-viz config/defaults.rs | gviz-viz config/defaults.rs | extracted; CLI/settings replaced by shell Config + UI |
| t-viz audio/** (mod,loader,player,seek,scan,tracker,sid/*) | gviz-viz audio/ | verbatim full set (retro included); doctest crate paths t_viz→gviz_viz |
| t-viz engine/frame.rs process_audio_frame + audio_analysis.rs | gviz-viz analysis.rs | extracted standalone AudioAnalyzer |

## Stage/registry integration notes

- `VizStage` owns `Arc<Mutex<Option<EffectRegistry>>>` (Option-shaped for
  hot-reload handler compatibility with t-viz's sharing pattern).
- Never return effect references out of a registry lock — do update/render
  work inside explicit lock scopes; owned reads go through
  `registry_owned(...)`.
- Preset activation compiles eagerly and **reverts to the previous preset on
  failure**; steady-state failures fall back to an always-initialized
  Equaliser Bars instance so the screen never blanks.
- `PlaybackStatus.preset_names` refreshes lazily (count change or ~5 s) —
  the corpus is 10k+ entries; cloning per frame is a real cost.
- decrunching is registered as infrastructure only, never as a preset
  (t-viz parity).

## Environment quirks (this machine)

- Windows: sdl3 build script places `SDL3.dll` next to the binary under
  `target/debug`; no PATH edits needed for `cargo run`.
- Linux/macOS: `.cargo/config.toml` sets `-Wl,-rpath,$ORIGIN` and `$ORIGIN/..`
  (or `@executable_path` on macOS) so binaries and test harnesses resolve
  `libSDL3.so.0` placed next to the binary without requiring `LD_LIBRARY_PATH`.

## Known phase-1 placeholders

- Playlist management (multi-file queues, auto-advance, shuffle/repeat),
  transitions/beat-cuts and the ISF/MilkDrop UI parameter panels land next.
- `dev_mode` is read at startup only; live watcher toggle deferred.
- Seek slider commits on release; drag-scrubbing refinement deferred.

## Test hooks

- `--auto-switch <secs>` (bin arg): cycles presets every N seconds for
  headless verification of the whole preset set. Logs
  `Auto-switch: preset N 'name' -> M` per hop.
- `--test-commands` (bin arg): runs a scripted sequence (~frames 120–360)
  exercising the UI-command channel end-to-end: beat-mode set, dev-mode
  toggle on/off, preset-root swap, preset-file registration. Each step logs
  a `SMOKE:` line plus the stage's own reaction log.
- Frame heartbeat at Debug level every ~300 frames (`dt=` / `t=`) — enable
  the Debug filter in the log console when diagnosing timing.

## UI ↔ shell contract notes

- All persisted settings flow UI → `UiActions` (shell persists + applies
  display-side) **or** UI → `StageCommands`/`StageSettings` (stage applies
  immediately); sliders that affect both use both paths in one commit.
- Live-tuned values (sensitivity, interval, transition speed) live in
  `StageSettings` and are re-read every frame in `sync_settings` — never
  snapshot them into construction-time config.
- Native dialogs use `rfd` dispatched on background worker threads;
  rendering and UI event polling continue uninterrupted without freezing or
  triggering OS non-responsive popups.
