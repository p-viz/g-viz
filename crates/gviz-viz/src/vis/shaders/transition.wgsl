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
    let t = clamp(uniforms.transition, 0.0, 1.0);
    let mode = uniforms.mode;
    let res = max(uniforms.resolution, vec2<f32>(1.0));

    // Mode 0: Fade (linear cross-dissolve)
    if (mode == 0u) {
        let old_color = textureSample(old_tex, sampler_, in.uv);
        let new_color = textureSample(new_tex, sampler_, in.uv);
        return mix(old_color, new_color, t);
    }

    // Mode 1: Wipe Left (soft edge sweeps left to right, fully old at t=0, fully new at t=1)
    if (mode == 1u) {
        let old_color = textureSample(old_tex, sampler_, in.uv);
        let new_color = textureSample(new_tex, sampler_, in.uv);
        let pos = mix(-0.02, 1.02, t);
        let edge = smoothstep(pos - 0.02, pos + 0.02, in.uv.x);
        return mix(new_color, old_color, edge);
    }

    // Mode 2: Wipe Down (soft edge sweeps top to bottom, fully old at t=0, fully new at t=1)
    if (mode == 2u) {
        let old_color = textureSample(old_tex, sampler_, in.uv);
        let new_color = textureSample(new_tex, sampler_, in.uv);
        let pos = mix(-0.02, 1.02, t);
        let edge = smoothstep(pos - 0.02, pos + 0.02, in.uv.y);
        return mix(new_color, old_color, edge);
    }

    // Mode 3: Iris (circular mask opens from center past all corners)
    if (mode == 3u) {
        let old_color = textureSample(old_tex, sampler_, in.uv);
        let new_color = textureSample(new_tex, sampler_, in.uv);
        let center = vec2<f32>(0.5, 0.5);
        let dist = distance(in.uv, center);
        let radius = mix(-0.02, 0.73, t);
        let edge = smoothstep(radius - 0.02, radius + 0.02, dist);
        return mix(new_color, old_color, edge);
    }

    // Mode 4: Dissolve (noise-threshold dithered transition)
    if (mode == 4u) {
        let old_color = textureSample(old_tex, sampler_, in.uv);
        let new_color = textureSample(new_tex, sampler_, in.uv);
        let n = noise(in.uv * 8.0 + t * 3.0);
        let thresh = mix(-0.05, 1.05, t);
        let dissolve = smoothstep(thresh - 0.05, thresh + 0.05, n);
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
        let distorted_uv = clamp(
            center + vec2<f32>(cos(new_angle), sin(new_angle)) * dist,
            vec2<f32>(0.0),
            vec2<f32>(1.0),
        );
        let old_sample = textureSample(old_tex, sampler_, distorted_uv);
        let new_sample = textureSample(new_tex, sampler_, distorted_uv);
        return mix(old_sample, new_sample, t);
    }

    // Mode 6: Zoom (old zooms out while new zooms in)
    if (mode == 6u) {
        let center = vec2<f32>(0.5, 0.5);
        let old_scale = mix(1.0, 2.0, t);
        let new_scale = mix(2.0, 1.0, t);
        let old_uv = clamp((in.uv - center) / old_scale + center, vec2<f32>(0.0), vec2<f32>(1.0));
        let new_uv = clamp((in.uv - center) / new_scale + center, vec2<f32>(0.0), vec2<f32>(1.0));
        let old_sample = textureSample(old_tex, sampler_, old_uv);
        let new_sample = textureSample(new_tex, sampler_, new_uv);
        return mix(old_sample, new_sample, t);
    }

    // Mode 7: Pixelate (old pixelates down to coarse blocks at midpoint, then resolves into new)
    if (mode == 7u) {
        let peak = sin(t * 3.14159265);
        let coarse = vec2<f32>(32.0, max(18.0, 32.0 * (res.y / res.x)));
        let target_blocks = min(res, coarse);
        let blocks = max(res * pow(target_blocks / res, vec2<f32>(peak)), vec2<f32>(1.0));
        let px = clamp((floor(in.uv * blocks) + vec2<f32>(0.5)) / blocks, vec2<f32>(0.0), vec2<f32>(1.0));
        let old_sample = textureSample(old_tex, sampler_, px);
        let new_sample = textureSample(new_tex, sampler_, px);
        return mix(old_sample, new_sample, t);
    }

    // Fallback: fade
    let old_color = textureSample(old_tex, sampler_, in.uv);
    let new_color = textureSample(new_tex, sampler_, in.uv);
    return mix(old_color, new_color, t);
}
