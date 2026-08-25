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

## Status: Phase 2 — retro audio formats ✅

Full t-viz audio parity:

- **Tracker modules** — Amiga MOD, XM, S3M, IT via `xmrs`/`xmrsplayer`
  (extension fast-path + symphonia-failure fallback)
- **C64 SID** — PSID/RSID via `sidera` + the built-in 6502 emulator,
  HVSC Songlengths database support (`--songlengths <file>` for durations)
- Verified by the lifted synthetic-SID suite (loader→engine round-trip) and
  retro extension dispatch through scan/loader

## Status: Phase 1c — playlist, transitions, beat-cuts ✅

Core playback/preset orchestration now at t-viz parity:

- **Playlist** — folder scan / m3u-style queues, queue browser (click to
  play), prev/next with double-tap-restart, shuffle + repeat off/all/one,
  track-end auto-advance with pause-at-end; native **file/folder explorer**
  dialogs for loading (media extensions + `.m3u`)
- **Transitions** — crossfaded preset switching through the 8-mode
  transition shader (fade/wipe/iris/dissolve/swirl/zoom/pixelate), speed
  from config (`slow|standard|fast|random|<ms>`)
- **Beat cuts** — hard-cuts and glitch-cuts (400ms decrunching overlay) on
  the 30s-cooldown / random-window controller; `--hard-cuts` `--glitch-cuts`
- **Preset auto-advance** — interval slider (persisted) + Sequential/Shuffle/
  Off cycling modes

## Status: Phase 1b — full shader preset ecosystem ✅

Everything in 1a, plus the complete t-viz preset ecosystem (verified against
the 10,433-preset community corpus, 0 skipped):

- **Preset formats** — WGSL, Shadertoy GLSL (+ JSON multi-pass), ISF,
  MilkDrop `.milk` and shader-pack ZIPs; all transpilation via **l-viz**
  (contract path for MilkDrop, WGSL-IN emitters for Shadertoy/ISF), naga-
  validated
- **EffectRegistry** — on-demand compilation with a bounded MRU cache,
  background neighbor prefetch (4 MB-stack threads), per-preset diagnostics
- **Hot reload** — dev-mode file watcher recompiles presets on save; errors
  surface in the log console and the Presets window
- **UI** — clickable preset browser (prev/next + list), last-error display;
  `--presets <dir>` CLI override; persisted `preset_dir` / `dev_mode`

## Status: Phase 1a — real audio pipeline ✅

Fullscreen visualizer under a Dear ImGui overlay with live audio:

- **Audio** — symphonia file playback (MP3/FLAC/WAV/OGG/M4A/AAC), WASAPI
  loopback capture, mic input, seek; decode thread → ring buffer → cpal out
- **Analysis** — 4096-pt stereo FFT, perceptual bands, beat detection,
  EQ/linear/MilkDrop bin shaping (extracted from t-viz as `AudioAnalyzer`)
- **Presets** — Equaliser Bars / Spectrogram / decrunching built-ins with
  prev/next cycling
- **UI** — transport window (play/pause/seek/volume-less transport, path
  loader, loopback/mic), preset browser, settings (vsync, FPS cap,
  sensitivity — persisted to `gviz.json`), log console
- Drag-and-drop media onto the window; `--media <path>` CLI arg

Phase 0 spike (shell + scene/overlay composition) and Phase 1a (audio
pipeline) are complete and documented above. Next: playlist management,
transitions/beat-cuts, retro audio formats, GUI-native extras
(mouse-reactive uniforms, drag-drop presets).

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
│       ├── task_queue.rs# Single worker (4 MB stack), oneshot futures
│       ├── oneshot.rs   # std-only oneshot channel
│       ├── vsync.rs     # Present-mode mapping + pacing math (pure fns)
│       └── executor.rs  # Tiny block_on for adapter requests/tests
├── gviz-viz/            # Visualization core (lifted from t-viz)
│   └── src/
│       ├── analysis.rs  # Per-frame AudioFeatures pipeline (from engine/frame.rs)
│       ├── audio/       # AudioEngine: symphonia decode, cpal out, loopback/mic, seek
│       ├── config/      # MilkDrop parameter defaults (extracted)
│       ├── engine/      # TransientState (extracted; hot-reload + registry shared)
│       ├── fft/         # FFT processor, EQ bins, band energies, features
│       ├── renderer/    # Contract bindings, pipelines, RenderGraph, uniforms
│       ├── shaders/     # Loader/discovery, hot-reload watcher, error log,
│       │                #   zip packs (transpilation delegated to l-viz)
│       ├── vis/         # VisualEffect trait, built-ins, DynamicEffect,
│       │                #   EffectRegistry, MilkDrop/Shadertoy/ISF effects
│       └── stage.rs     # VizStage: implements gviz-shell Stage; shared UI links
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
