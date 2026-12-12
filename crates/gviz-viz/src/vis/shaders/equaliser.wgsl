// AudioBlock (binding 0) — matches the first fields of ShaderUniforms
struct AudioUniforms {
    bass: f32, mid: f32, treble: f32, total_energy: f32,
    spectral_flux: f32, beat: u32, time: f32, delta_time: f32,
    resolution: vec2<f32>,
    bass_att: f32, mid_att: f32, treble_att: f32, total_energy_att: f32,
};

@group(0) @binding(0) var<uniform> audio: AudioUniforms;
@group(0) @binding(1) var<storage, read_write> bins: array<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn palette(t: f32) -> vec3<f32> {
    let t4 = t * 4.0;
    let i = u32(t4);
    let f = t4 - f32(i);
    let c0 = vec3<f32>(0.549, 0.118, 1.0);
    let c1 = vec3<f32>(0.949, 0.133, 1.0);
    let c2 = vec3<f32>(1.0, 0.161, 0.459);
    let c3 = vec3<f32>(1.0, 0.565, 0.122);
    let c4 = vec3<f32>(1.0, 0.827, 0.098);
    if (i == 0u) { return mix(c0, c1, f); }
    if (i == 1u) { return mix(c1, c2, f); }
    if (i == 2u) { return mix(c2, c3, f); }
    if (i == 3u) { return mix(c3, c4, f); }
    return c4;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let BAR_COUNT = 32u;
    let BINS_PER_BAR = 16u;
    let GAP = 0.012;

    let bar_width = (1.0 - GAP * f32(BAR_COUNT + 1u)) / f32(BAR_COUNT);
    let pixel_bar = u32(in.uv.x / (bar_width + GAP));
    if (pixel_bar >= BAR_COUNT) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let local_x = in.uv.x - (f32(pixel_bar) * (bar_width + GAP) + GAP);

    // Average 16 adjacent bins per bar, spanning all 512 bins
    let bin_start = pixel_bar * BINS_PER_BAR;
    var energy = 0.0;
    for (var i = 0u; i < BINS_PER_BAR; i++) {
        energy += bins[bin_start + i];
    }
    energy = energy / f32(BINS_PER_BAR);

    let bar_top = 1.0 - energy;
    let in_bar = local_x > 0.0 && local_x < bar_width && in.uv.y > bar_top;

    let center = bar_top + energy * 0.5;
    let dist_y = max(abs(in.uv.y - center) - energy * 0.5, 0.0);
    let dist_x = max(max(-local_x, local_x - bar_width), 0.0);
    let dist_to_bar = length(vec2<f32>(dist_x, dist_y));
    let glow = exp(-dist_to_bar * 60.0) * energy * 0.55;

    let color = palette(f32(pixel_bar) / f32(BAR_COUNT - 1u));
    let intensity = clamp(f32(in_bar) + glow, 0.0, 1.0);
    let output = mix(vec3<f32>(0.0), color, intensity);
    return vec4<f32>(output, 1.0);
}
