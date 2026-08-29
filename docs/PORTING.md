# Porting map (origin → g-viz)

Record of where each g-viz subsystem came from and any divergence from its
origin. Keep this table current when lifting new code from t-viz/rWSIUI —
the lift rules live in AGENTS.md ("Lift & adapt from t-viz").

## Subsystem map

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
