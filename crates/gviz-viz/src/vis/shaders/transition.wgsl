struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct TransitionUniforms {
    transition: f32,
    mode: u32,
    resolution: vec2<f32>,
};

@group(0) @binding(0) var old_tex: texture_2d<f32>;
@group(0) @binding(1) var new_tex: texture_2d<f32>;
@group(0) @binding(2) var sampler_: sampler;
@group(0) @binding(3) var<uniform> uniforms: TransitionUniforms;

fn hash(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let a = hash(i);
    let b = hash(i + vec2<f32>(1.0, 0.0));
    let c = hash(i + vec2<f32>(0.0, 1.0));
    let d = hash(i + vec2<f32>(1.0, 1.0));
    let u = f * f * (3.0 - 2.0 * f);
    return mix(a, b, u.x) + (c - a) * u.y * (1.0 - u.x) + (d - b) * u.x * u.y;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let old_color = textureSample(old_tex, sampler_, in.uv);
    let new_color = textureSample(new_tex, sampler_, in.uv);
    let t = uniforms.transition;
    let mode = uniforms.mode;
    let res = uniforms.resolution;

    // Mode 0: Fade (linear cross-dissolve)
    if (mode == 0u) {
        return mix(old_color, new_color, t);
    }

    // Mode 1: Wipe Left (hard edge sweeps left to right)
    if (mode == 1u) {
        let edge = smoothstep(t - 0.02, t + 0.02, in.uv.x);
        return mix(new_color, old_color, edge);
    }

    // Mode 2: Wipe Down (hard edge sweeps top to bottom)
    if (mode == 2u) {
        let edge = smoothstep(t - 0.02, t + 0.02, in.uv.y);
        return mix(new_color, old_color, edge);
    }

    // Mode 3: Iris (circular mask opens from center)
    if (mode == 3u) {
        let center = vec2<f32>(0.5, 0.5);
        let dist = distance(in.uv, center);
        let radius = t * 0.7071;
        let edge = smoothstep(radius - 0.02, radius + 0.02, dist);
        return mix(new_color, old_color, edge);
    }

    // Mode 4: Dissolve (noise-threshold dithered transition)
    if (mode == 4u) {
        let n = noise(in.uv * 8.0 + t * 3.0);
        let dissolve = smoothstep(t - 0.05, t + 0.05, n);
        return mix(new_color, old_color, dissolve);
    }

    // Mode 5: Swirl (twirl distortion at center during transition)
    if (mode == 5u) {
        let center = vec2<f32>(0.5, 0.5);
        let uv = in.uv - center;
        let dist = length(uv);
        let angle = atan2(uv.y, uv.x);
        let swirl_amount = t * (1.0 - t) * 4.0;
        let swirl = swirl_amount * exp(-dist * 4.0);
        let new_angle = angle + swirl;
        let distorted_uv = center + vec2<f32>(cos(new_angle), sin(new_angle)) * dist;
        let old_sample = textureSample(old_tex, sampler_, clamp(distorted_uv, vec2<f32>(0.0), vec2<f32>(1.0)));
        let new_sample = textureSample(new_tex, sampler_, clamp(distorted_uv, vec2<f32>(0.0), vec2<f32>(1.0)));
        return mix(old_sample, new_sample, t);
    }

    // Mode 6: Zoom (old zooms out while new zooms in)
    if (mode == 6u) {
        let center = vec2<f32>(0.5, 0.5);
        let old_scale = mix(1.0, 2.0, t);
        let new_scale = mix(2.0, 1.0, t);
        let old_uv = (in.uv - center) / old_scale + center;
        let new_uv = (in.uv - center) / new_scale + center;
        let old_sample = textureSample(old_tex, sampler_, clamp(old_uv, vec2<f32>(0.0), vec2<f32>(1.0)));
        let new_sample = textureSample(new_tex, sampler_, clamp(new_uv, vec2<f32>(0.0), vec2<f32>(1.0)));
        return mix(old_sample, new_sample, t);
    }

    // Mode 7: Pixelate (old pixelates then resolves into new)
    if (mode == 7u) {
        let max_pixels = 40.0;
        let pixel_size = mix(1.0, max_pixels, sin(t * 3.14159));
        let px = floor(in.uv * pixel_size) / pixel_size;
        let old_sample = textureSample(old_tex, sampler_, px);
        let new_sample = textureSample(new_tex, sampler_, px);
        return mix(old_sample, new_sample, t);
    }

    // Fallback: fade
    return mix(old_color, new_color, t);
}
