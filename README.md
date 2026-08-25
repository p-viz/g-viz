# g-viz

Desktop GUI audio visualizer — the **G**UI member of the **p-viz** ecosystem,
sitting on [`l-viz`](../l-viz) (shader transpilation core) alongside
[`t-viz`](../t-viz) (terminal visualizer).

```
                  ┌──────────────────────────────────────────────┐
                  │                 p-viz ecosystem              │
                  └──────────────────────┬───────────────────────┘
                  ┌──────────────────────┴───────────────────────┐
                  ▼                                              ▼
      ┌───────────────────────┐                      ┌───────────────────────┐
      │         t-viz         │                      │         g-viz         │
      │     (Terminal TUI)    │                      │   this crate (GUI)    │
      └───────────────────────┘                      └───────────────────────┘
```

## Status: Phase 0 spike ✅

Fullscreen visualizer rendering under a Dear ImGui overlay, proven end-to-end:

- SDL3 window + wgpu 30 surface/swapchain lifecycle with resize handling
- Scene-then-overlay frame composition (`gviz-shell::renderer`)
- Contract-bound render graph executing directly against the swapchain view
- Built-in **Equaliser Bars** preset driven by a synthetic spectrum
  (real audio/FFT pipeline lands in Phase 1)
- Ring-buffer log console, JSON config persistence, background task queue
  (4 MB-stack worker, pre-sized for MilkDrop shader compilation)

## Layout

```
crates/
├── gviz-shell/          # Application shell (adapted from rWSIUI)
│   └── src/
│       ├── app.rs       # Orchestrator: events → update → scene → overlay → pace
│       ├── renderer.rs  # Surface/swapchain + scene|overlay pass composition
│       ├── stage.rs     # Stage trait: the shell ↔ visualizer seam
│       ├── ui.rs        # dear-imgui context/platform/renderer wiring + theme
│       ├── window.rs    # HiDPI SDL3 window creation
│       ├── config.rs    # serde JSON config (snake_case out, camelCase in)
│       ├── logger.rs    # Ring buffer + log facade implementation
│       ├── task_queue.rs# Single worker, oneshot futures, panic isolation
│       ├── oneshot.rs   # std-only oneshot channel
│       ├── vsync.rs     # Present-mode mapping + pacing math (pure fns)
│       └── executor.rs  # Tiny block_on for adapter requests/tests
├── gviz-viz/            # Visualization core (lifted from t-viz)
│   └── src/
│       ├── fft/         # Band energies + AudioFeatures (+ BeatDetector)
│       ├── renderer/    # Contract bindings, pipelines, RenderGraph, uniforms
│       ├── vis/         # VisualEffect trait, built-ins, layout entries
│       └── stage.rs     # VizStage: implements gviz-shell Stage
└── gviz/                # Binary entry point + overlay UI windows
```

## Build & run

Prerequisites: rustup (1.98 pinned via `rust-toolchain.toml`), a C toolchain
+ CMake + Ninja (SDL3 and cimgui build from source).

```bash
cargo run            # debug build + launch
cargo test           # unit tests (pure logic + GPU adapter-gated)
cargo clippy --workspace --all-targets   # zero warnings expected
cargo fmt --all --check
```

On Windows the cargo-built `SDL3.dll` is placed next to the binary by the
sdl3 crate build script automatically.

## Design notes

- **Shell is app-agnostic.** `gviz-shell` knows nothing about shaders; it
  drives a generic `Stage` (update / render_scene / resize) and delegates UI
  drawing to an application-provided closure returning `UiActions`.
- **Scene paints first.** The visualizer records its own render passes
  against the swapchain view; the ImGui overlay pass then *loads* instead of
  clearing, so effects cover fullscreen without an extra blit. When no scene
  paints, the overlay clears to the background color.
- **Contract-conformant output.** Effects target whatever view they are
  given ("Final Output (Target View / Screen)" per l-viz RENDER-CONTRACT);
  multi-pass feedback textures are sized by the graph at compile time.
- **Lift & adapt strategy.** gviz-viz mirrors t-viz module paths so lifted
  files keep working unmodified; divergences (e.g. `layout_entries` extracted
  from `dynamic_effect`) are noted in module docs. Converge into shared
  ecosystem crates later.

MIT licensed, like the rest of p-viz.
