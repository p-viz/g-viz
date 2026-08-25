struct AudioUniforms {
    bass: f32, mid: f32, treble: f32, total_energy: f32,
    spectral_flux: f32, beat: u32, time: f32, delta_time: f32,
    resolution: vec2<f32>,
    bass_att: f32, mid_att: f32, treble_att: f32, total_energy_att: f32,
};

@group(0) @binding(0) var<uniform> audio: AudioUniforms;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn hash(n: f32) -> f32 { return fract(sin(n) * 43758.5453123); }

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let bar_idx = floor(uv.y * 40.0 + hash(audio.time * 0.1) * 10.0);
    let bar_offset = hash(bar_idx + audio.time * 2.0) * 0.3;
    let distorted_x = uv.x + bar_offset;
    let r = hash(bar_idx + audio.time);
    let g = hash(bar_idx + 100.0 + audio.mid * 5.0);
    let b = hash(bar_idx + 200.0 + audio.treble * 5.0);
    let scanline = sin(uv.y * 200.0) * 0.5 + 0.5;
    let beat_glow = select(1.0, 1.5, audio.beat == 1u);
    return vec4<f32>(r * beat_glow * scanline, g * beat_glow * (1.0 - scanline), b * beat_glow, 1.0);
}
