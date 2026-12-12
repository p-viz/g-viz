// AudioBlock (binding 0) — matches the leading fields of ShaderUniforms
struct AudioUniforms {
    bass: f32,
    mid: f32,
    treble: f32,
    total_energy: f32,
    spectral_flux: f32,
    beat: u32,
    time: f32,
    delta_time: f32,
    resolution: vec2<f32>,
    bass_att: f32,
    mid_att: f32,
    treble_att: f32,
    total_energy_att: f32,
};

@group(0) @binding(0) var<uniform> audio: AudioUniforms;
// Trigger-stabilized stereo waveform: [0..256) = Left channel, [256..512) = Right channel.
@group(0) @binding(1) var<storage, read_write> samples: array<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

const TRACE_SAMPLES: u32 = 256u;

fn sd_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let denom = max(dot(ba, ba), 1e-8);
    let h = clamp(dot(pa, ba) / denom, 0.0, 1.0);
    return length(pa - ba * h);
}

fn sample_y(base: u32, idx: u32, center_y: f32, amp: f32) -> f32 {
    let clamped = min(idx, TRACE_SAMPLES - 1u);
    return center_y - clamp(samples[base + clamped], -1.0, 1.0) * amp;
}

// Minimum 2D distance from pixel `p` (aspect-scaled X, [0,1] Y) to the waveform polyline
// across a small neighborhood of segments so steep transients stay unbroken and crisp.
fn trace_distance(uv: vec2<f32>, aspect: f32, base: u32, center_y: f32, amp: f32) -> f32 {
    let p = vec2<f32>(uv.x * aspect, uv.y);
    let max_idx = f32(TRACE_SAMPLES - 1u);
    let center_i = i32(clamp(uv.x, 0.0, 1.0) * max_idx);
    let inv_max = aspect / max_idx;

    var min_d = 1e6;
    for (var offset = -2; offset <= 1; offset++) {
        let i0 = clamp(center_i + offset, 0, i32(TRACE_SAMPLES) - 2);
        let i1 = i0 + 1;
        let a = vec2<f32>(f32(i0) * inv_max, sample_y(base, u32(i0), center_y, amp));
        let b = vec2<f32>(f32(i1) * inv_max, sample_y(base, u32(i1), center_y, amp));
        min_d = min(min_d, sd_segment(p, a, b));
    }
    return min_d;
}

fn neon_left(x: f32) -> vec3<f32> {
    // Neon Sunset primary: violet-magenta -> hot pink (#8c1eff -> #f746d0 -> #ff2975)
    let c0 = vec3<f32>(0.549, 0.118, 1.0);
    let c1 = vec3<f32>(0.969, 0.275, 0.816);
    let c2 = vec3<f32>(1.0, 0.161, 0.459);
    if (x < 0.5) {
        return mix(c0, c1, x * 2.0);
    }
    return mix(c1, c2, (x - 0.5) * 2.0);
}

fn neon_right(x: f32) -> vec3<f32> {
    // Neon Sunset secondary: orange -> gold (#ff6b2b -> #ff901f -> #f7f529)
    let c0 = vec3<f32>(1.0, 0.42, 0.17);
    let c1 = vec3<f32>(1.0, 0.565, 0.122);
    let c2 = vec3<f32>(0.969, 0.961, 0.161);
    if (x < 0.5) {
        return mix(c0, c1, x * 2.0);
    }
    return mix(c1, c2, (x - 0.5) * 2.0);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let res = max(audio.resolution, vec2<f32>(1.0));
    let aspect = res.x / res.y;
    let uv = in.uv;

    // Subtle midnight-violet CRT backdrop with Neon Sunset tertiary graticule (#6721ff)
    let bg = vec3<f32>(0.022, 0.010, 0.045);
    let grid_x = abs(fract(uv.x * 8.0 + 0.5) - 0.5);
    let grid_y = abs(fract(uv.y * 4.0 + 0.5) - 0.5);
    let minor_grid = smoothstep(0.018, 0.0, min(grid_x, grid_y)) * 0.14;
    let center_axis = smoothstep(0.005, 0.0, abs(uv.y - 0.5)) * 0.28;
    let graticule_color = vec3<f32>(0.404, 0.129, 1.0);
    let grid_pulse = 0.75 + clamp(audio.bass, 0.0, 1.0) * 0.45;
    var color = bg + graticule_color * (minor_grid + center_axis) * grid_pulse;

    // Gentle edge vignette so traces enter/exit smoothly at screen borders
    let edge_fade = smoothstep(0.0, 0.04, uv.x) * smoothstep(1.0, 0.96, uv.x);

    // Stereo trace vertical centers slightly separated around mid-screen;
    // scale stroke widths slightly for low-res TUI grids vs HD GUI windows.
    let amp = 0.36;
    let beat_boost = select(1.0, 1.22, audio.beat > 0u);
    let core_w = clamp(2.2 / res.y, 0.004, 0.020);
    let glow_k = clamp(res.y * 0.075, 22.0, 58.0);

    // Left channel trace (offset slightly above center)
    let d_left = trace_distance(uv, aspect, 0u, 0.48, amp);
    let core_l = smoothstep(core_w * 1.4, core_w * 0.25, d_left);
    let glow_l = exp(-d_left * glow_k) * 0.65;
    let col_l = neon_left(uv.x);
    let beam_l = (col_l * (core_l * 1.15 + glow_l) + vec3<f32>(0.25) * core_l) * edge_fade * beat_boost;

    // Right channel trace (offset slightly below center)
    let d_right = trace_distance(uv, aspect, TRACE_SAMPLES, 0.52, amp);
    let core_r = smoothstep(core_w * 1.4, core_w * 0.25, d_right);
    let glow_r = exp(-d_right * glow_k) * 0.65;
    let col_r = neon_right(uv.x);
    let beam_r = (col_r * (core_r * 1.15 + glow_r) + vec3<f32>(0.25) * core_r) * edge_fade * beat_boost;

    // Additive dual-beam CRT phosphor blend
    color = clamp(color + beam_l + beam_r, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(color, 1.0);
}
