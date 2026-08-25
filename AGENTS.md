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
- **Frame composition:** scene passes record first against the swapchain view;
  the overlay pass loads when the scene reports coverage. Effects must fully
  cover the target or report `false`.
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
| t-vis vis/{effect_trait,bind_group}.rs | gviz-viz vis/ | verbatim |
| t-vis vis/{equaliser_bars,spectrogram,glitch}.rs | gviz-viz vis/ | layout_entries import redirected |
| t-viz dynamic_effect.rs | gviz-viz vis/layout_entries.rs | create_base_layout_entries extracted; rest lands with shader ecosystem |
| t-viz audio/{mod,loader,player,seek,scan}.rs | gviz-viz audio/ | retro backends (tracker/SID) stripped until the retro phase |
| t-viz engine/frame.rs process_audio_frame + audio_analysis.rs | gviz-viz analysis.rs | extracted standalone AudioAnalyzer |

## Environment quirks (this machine)

- Windows: sdl3 build script places `SDL3.dll` next to the binary under
  `target/debug`; no PATH edits needed for `cargo run`.

## Known phase-1 placeholders

- External preset loading (WGSL/GLSL/ShaderToy/MilkDrop), hot-reload dev
  mode, transitions, playlist management and beat cuts land with the shader
  ecosystem phase.
- Retro formats (MOD/XM/S3M/IT/SID) land with the retro phase.
- Seek slider commits on release; drag-scrubbing refinement deferred.
