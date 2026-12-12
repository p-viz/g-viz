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
- **wgpu version alignment:** `t-viz` pins `wgpu 30`; `l-viz` validates against
  `naga 30`. Contract shaders compiled here must remain byte-compatible with
  `../l-viz/docs/RENDER-CONTRACT.md`.
- **ImGui ASCII font constraint:** Dear ImGui's default bitmap font only covers
  printable ASCII (`0x20`–`0x7F`); avoid em-dashes (`—`) or non-ASCII glyphs in
  toasts/log strings rendered in ImGui (they display as `?`). `info_bar.rs`
  checks glyph widths dynamically before using `│`.

## Subsystem map (origin → g-viz)

The subsystem origin map lives in [docs/PORTING.md](docs/PORTING.md) — keep
it current when lifting new code.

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

## Current Scope & Known Deferrals

- Playlists (multi-file queues, folder/M3U scan, auto-advance, shuffle/repeat),
  8-mode crossfade transitions, beat-triggered Hard Cuts, live Hot Reload
  toggle, render resolution cap, 6 UI themes, macOS CoreAudio Process Tap
  loopback + `.app` bundle, and WSL2/WSL3 (WSLg) support are all shipped.
- Glitch beat-cuts are intentionally exclusive to `t-viz --retro` (not exposed
  in `g-viz` CLI or UI).
- Interactive ISF/MilkDrop parameter-override panels remain deferred.
- CLI `--preset <dir>` (alias `--presets`) overrides persisted `preset_dir` for
  the session.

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
- Native dialogs live in `gviz-shell::dialog` using SDL3's non-blocking
  `SDL_ShowFileDialogWithProperties` on the main thread across all platforms
  (parented to the SDL3 window), with result callbacks dispatched onto a
  background worker thread. Rendering and UI event polling continue
  uninterrupted without freezing or triggering OS non-responsive popups.
