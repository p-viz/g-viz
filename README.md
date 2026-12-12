# g-viz

Desktop GUI audio visualizer — the **G**UI member of the **p-viz** ecosystem, built on SDL3, `wgpu 30`, Dear ImGui, and [`l-viz`](https://crates.io/crates/l-viz) alongside [`t-viz`](https://github.com/p-viz/t-viz) (terminal visualizer).

![g-viz desktop visualizer with full overlay panels and info bar](docs/images/g-viz-full-menu-1.png)

```
                  ┌──────────────────────────────────────────────┐
                  │                 p-viz ecosystem              │
                  └──────────────────────┬───────────────────────┘
                  ┌──────────────────────┴───────────────────────┐
                  ▼                                              ▼
      ┌───────────────────────┐                      ┌───────────────────────┐
      │         t-viz         │                      │         g-viz         │
      │     (Terminal TUI)    │                      │   (Desktop GUI/wgpu)  │
      └───────────┬───────────┘                      └───────────┬───────────┘
                  └──────────────────────┬───────────────────────┘
                                         ▼
                             ┌───────────────────────┐
                             │         l-viz         │
                             │  (lib-viz Core Engine)│
                             └───────────────────────┘
```

## Screenshots

| Media & Presets Panel | Minimal Info Bar |
| :---: | :---: |
| ![g-viz media and presets overlay panel over MilkDrop shader](docs/images/g-viz-media-preset-menu.png) | ![g-viz minimal info bar mode over MilkDrop shader](docs/images/g-viz-info-bar-2.png) |

## Features

- **Audio Playback & Capture** — Play MP3, FLAC, WAV, OGG, M4A, and AAC via `symphonia`, or capture system-wide loopback audio and live microphone input. Drag-and-drop files or folders directly onto the window, or browse with native file/folder dialogs (including `.m3u` playlists).
- **Retro Audio Formats** — Play Amiga tracker modules (MOD, XM, S3M, IT via `xmrs`/`xmrsplayer` with seek support) and C64 SID (PSID/RSID via `sidera` 6502 emulation with HVSC `Songlengths` database support).
- **Real-Time Audio Analysis** — 4096-pt stereo FFT, perceptual frequency bands (bass/mid/treble), beat detection, and live FFT sensitivity adjustment (`0.00–2.00` slider or `f` hotkey cycling).
- **Full Shader Ecosystem via `l-viz`** — Native WGSL (`.wgsl`), MilkDrop (`.milk`), ShaderToy JSON (`.json`, `.zip`), ISF 2.0 (`.fs`, `.zip`), plus built-in Equaliser Bars, Spectrogram, and Oscilloscope presets.
- **Multi-Pass GPU Pipeline** — Linear float ShaderToy Buffers A–D and full multi-pass ISF 2.0 (`PASSES`, persistent float ping-pong buffers, custom pass dimensions) via the RenderGraph pipeline, with on-demand LRU compilation and background neighbor prefetch.
- **Transitions & Beat Cuts** — 8-mode crossfade transition shader (fade, wipe, iris, dissolve, swirl, zoom, pixelate) with configurable speed, beat-triggered Hard Cuts (disabled when presets are locked), and dev-mode hot reload.
- **Polished Overlay UI** — Collapsible Dear ImGui interface (`i` cycles Info Bar → Media/Presets → All → Hidden) with auto-expanding Queue and Preset lists, 6 tri-color themes led by `p-viz` (Neon Sunset), render resolution cap (`Native` / `1440p` / `1080p` / `720p`, defaulting to `720p`), VSync & FPS cap controls, transient Volume and FFT Sensitivity HUD pills, Debug Console, and persisted `gviz.json` settings.

## Controls

Keyboard shortcuts mirror `t-viz` (lowercase = audio/UI/quit, uppercase = presets):

| Key | Action |
|-----|--------|
| `Space` / `p` | Play / Pause |
| `b` / `n` | Previous / Next track |
| `[` / `]` | Seek backward / forward 5s (non-SID formats) |
| `-` | Volume down (5% step) |
| `=` / `+` | Volume up (5% step) |
| `m` | Mute / Unmute |
| `f` | Cycle live FFT sensitivity (`Very Low` / `Low` / `Default` / `High`) |
| `r` | Music repeat (`Off` / `All` / `One`) |
| `s` | Music shuffle |
| `{` / `}` | Previous / Next preset |
| `R` | Preset auto-advance cycle (`Off` / `Sequential` / `Shuffle`) |
| `S` | Preset shuffle |
| `i` / `I` | Cycle UI visibility (`Info Bar` → `Info + Media/Presets` → `All` → `Hidden`) |
| `F` / `F11` | Toggle fullscreen |
| `q` / `Ctrl+C` | Quit |

## CLI Options

| Arg | Type | Description |
|-----|------|-------------|
| `--media <path>` | Path | Audio file, folder, or `.m3u` playlist to load on startup |
| `--preset <dir>` | Path | Override preset directory on startup (alias `--presets`) |
| `--interval <secs>` | u64 | Preset auto-advance interval in seconds (`0` = disabled) |
| `--transition <speed>` | string | Crossfade speed: `slow`, `standard`, `fast`, `random`, or custom ms value |
| `--hard-cuts` | flag | Enable beat-triggered instant preset switches |
| `--songlengths <file>` | Path | Path to HVSC `Songlengths.md5` / `Songlengths.txt` for C64 SID durations |

## Build & Run

Prerequisites: `rustup` (toolchain pinned via `rust-toolchain.toml`), a C/C++ toolchain, CMake, and Ninja (SDL3 and cimgui build from source).

```bash
cargo build --release                     # produces target/release/g-viz
cargo run --release -- --preset ./presets # launch with a preset pack
cargo test --workspace -- --test-threads=1 # unit & GPU tests
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all -- --check
```

On Windows, the cargo-built `SDL3.dll` is placed next to the `g-viz.exe` binary by the `sdl3` build script automatically.

### macOS Support

- **Launching without a Terminal window:** `cargo build --release` generates a ready-to-launch `target/release/g-viz.app` bundle next to `target/release/g-viz` (matching `g-viz.desktop` on Linux). Double-click `g-viz.app` in Finder — or build a self-contained bundle for `/Applications` via `./scripts/bundle-macos.sh` (`dist/g-viz.app`) — to launch directly as a GUI app without opening Terminal.
- **System audio loopback:** Uses native CoreAudio Process Tap (`AudioHardwareCreateProcessTap`) on macOS 14.2+. Grant **System Settings → Privacy & Security → Screen & System Audio Recording** when prompted (and restart `g-viz` if audio stays silent). On older macOS releases or if permission is denied, `g-viz` automatically falls back to a virtual loopback input driver such as BlackHole if installed.

### WSL2 / WSL3 (WSLg) Support

`g-viz` runs on WSL2/WSL3 (WSLg) with native dialogs, audio playback/mic capture, and hardware GPU acceleration via Mesa's `d3d12` OpenGL driver:

- **File/folder dialogs:** SDL3 uses XDG Desktop Portal with a `zenity` fallback on Linux. Minimal Ubuntu WSL images ship neither — install `zenity` (lightest) or `xdg-desktop-portal` + `xdg-desktop-portal-gtk`:
  ```bash
  sudo apt install zenity
  ```
  (`--media` and `--preset` CLI flags also work without a dialog backend.)
- **GPU acceleration:** Stock Ubuntu `mesa-vulkan-drivers` does not include a hardware Vulkan ICD for WSL (so Vulkan falls back to `llvmpipe`). Launch with Mesa's D3D12 driver to use your host GPU via OpenGL/GLES:
  ```bash
  GALLIUM_DRIVER=d3d12 ./target/release/g-viz --preset ../p-viz-preset-pack
  ```
  (You can also pass `WGPU_BACKEND=gl` explicitly.) Add your user to `video` and `render` (`sudo usermod -aG video,render $USER`, then `wsl --shutdown` from Windows) to silence `/dev/dri` permission warnings. Because OpenGL shares a single context lock across threads, background prefetch runs CPU-only on `Backend::Gl` and GL pipeline compilation runs on the main thread — heavy MilkDrop presets may show a brief micro-pause right before a transition.
- **Audio playback & mic capture:** `cpal` uses ALSA on Linux. Route ALSA `default` to WSLg's PulseAudio server (`PULSE_SERVER=unix:/mnt/wslg/PulseServer`) rather than a local PipeWire `Dummy Output`:
  ```bash
  sudo apt remove pipewire-alsa   # if installed — prevents ALSA routing to PipeWire Dummy Output
  sudo apt install libasound2-plugins pulseaudio-utils
  ```
  Create `~/.asoundrc` if ALSA has no `default` PCM:
  ```alsa
  pcm.!default {
      type pulse
      hint {
          show on
          description "Default ALSA Output (currently PulseAudio Sound Server)"
      }
  }
  ctl.!default {
      type pulse
  }
  ```
- **Loopback audio:** Windows host system audio loopback is not bridged into WSLg. Use file playback or `Mic` input in WSL, or run `g-viz` natively on Windows/Linux for system loopback.

## Presets

The community preset corpus lives in the separate [p-viz-preset-pack](https://github.com/p-viz/p-viz-preset-pack) repository — clone it and point `g-viz` at it via `--preset` or the Presets folder browser:

```bash
git clone https://github.com/p-viz/p-viz-preset-pack
cargo run --release -- --media ~/music/track.mp3 --preset p-viz-preset-pack
```

Built-in visualizations (Equaliser Bars, Spectrogram, Oscilloscope) are always available. See `l-viz`'s [Compatibility Guide](https://github.com/p-viz/l-viz/blob/main/docs/COMPATIBILITY.md) for supported shader formats and the [Shader Development Guide](https://github.com/p-viz/l-viz/blob/main/docs/SHADER-DEVELOPMENT.md) for authoring native WGSL, ISF, Shadertoy, or MilkDrop presets.

**Custom MilkDrop Packs & Textures:** The built-in texture pack covers all presets in `p-viz-preset-pack`. When loading third-party `.milk` packs, any additional referenced textures (`.png`, `.jpg`, `.bmp`, `.tga`, `.gif`) are resolved automatically from next to the preset file or a nearby `textures/` folder (`./textures`, `../textures`, `../../textures`).

## Workspace Layout

```
crates/
├── gviz-shell/          # App-agnostic SDL3 + wgpu + Dear ImGui application shell
│   └── src/
│       ├── app.rs       # Event loop: input → update → scene → overlay → pacing
│       ├── renderer.rs  # Surface/swapchain + scene/overlay pass composition
│       ├── stage.rs     # Stage trait: the shell ↔ visualizer boundary
│       ├── ui.rs        # Dear ImGui context, renderer wiring, and 6 UI themes
│       ├── window.rs    # HiDPI SDL3 window creation & embedded window icon
│       ├── config.rs    # Persisted gviz.json configuration
│       ├── logger.rs    # Async bounded ring-buffer logger + log facade
│       ├── task_queue.rs# Background worker queue & oneshot futures
│       └── vsync.rs     # Present-mode mapping & frame pacing
├── gviz-viz/            # Visualization core (l-viz contract host + audio engine)
│   ├── assets/          # Bundled MilkDrop textures (milkdrop/) & pviz.jpg icon
│   └── src/
│       ├── analysis.rs  # Per-frame AudioFeatures pipeline
│       ├── audio/       # AudioEngine: symphonia, tracker, SID, cpal, loopback/mic
│       ├── fft/         # 4096-pt stereo FFT, perceptual bands, beat detection
│       ├── renderer/    # Contract bindings, pipelines, RenderGraph, uniforms
│       ├── shaders/     # Discovery, zip packs, hot-reload watcher (l-viz transpilation)
│       ├── vis/         # EffectRegistry, built-ins, MilkDrop / ShaderToy / ISF effects
│       └── stage.rs     # VizStage implementing gviz-shell::Stage
└── gviz/                # Binary crate (`g-viz`) entry point, hotkeys & overlay UI
```

## Design Notes

- **Shell is app-agnostic.** `gviz-shell` knows nothing about shaders; it drives a generic `Stage` (`update` / `render_scene` / `resize`) and delegates UI drawing to an application-provided closure returning `UiActions`.
- **Scene paints first.** The visualizer renders directly into the swapchain view (or a capped resolution render target up-scaled to the swapchain); the ImGui overlay pass then loads without clearing so effects span the full window cleanly.
- **Contract-conformant rendering.** All MilkDrop, ShaderToy, and ISF shaders compile through `l-viz` against the frozen WebGPU render contract.

## Support

If you enjoy the **p-viz** ecosystem and would like to support ongoing development:

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/W8X72CBCCI)

## License

This project is licensed under the [MIT License](LICENSE).

Shader presets are distributed separately via the [p-viz-preset-pack](https://github.com/p-viz/p-viz-preset-pack) repository and remain subject to their original authors' license terms.

## Warning

**Photosensitive Seizure Warning:** This application renders rapidly flashing and high-contrast visual effects. It may trigger seizures in individuals with photosensitive epilepsy. Use at your own risk. If you have a history of seizures or epilepsy, consult a doctor before use.
