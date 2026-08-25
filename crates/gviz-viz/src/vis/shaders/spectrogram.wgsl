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
    i_audio_level_l: f32,
    i_audio_level_r: f32,
    i_audio: f32,
    i_date_year: f32,
    i_date_month: f32,
    i_date_day: f32,
    i_date_seconds: f32,
    _ichan_pad_0: f32,
    _ichan_pad_1: f32,
    _ichan_pad_2: f32,
    i_channel_resolution: array<vec4<f32>, 10>,
    i_mouse: vec4<f32>,
    i_mouse_button: u32,
    i_sample_rate: f32,
    write_offset: f32,
    _padding: f32,
};

@group(0) @binding(0) var<uniform> audio: AudioUniforms;
@group(0) @binding(3) var spectrogram_tex: texture_2d<f32>;
@group(0) @binding(24) var tex_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn palette(t: f32) -> vec3<f32> {
    // Synthwave sunset: #8c1eff -> #f222ff -> #ff2975 -> #ff901f -> #ffd319
    let t4 = t * 4.0;
    let i = u32(t4);
    let f = t4 - f32(i);
    let c0 = vec3<f32>(0.549, 0.118, 1.0);   // purple
    let c1 = vec3<f32>(0.949, 0.133, 1.0);   // magenta
    let c2 = vec3<f32>(1.0, 0.161, 0.459);   // hot pink
    let c3 = vec3<f32>(1.0, 0.565, 0.122);   // orange
    let c4 = vec3<f32>(1.0, 0.827, 0.098);   // gold
    if (i == 0u) { return mix(c0, c1, f); }
    if (i == 1u) { return mix(c1, c2, f); }
    if (i == 2u) { return mix(c2, c3, f); }
    if (i == 3u) { return mix(c3, c4, f); }
    return c4;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // uv.x = scroll offset (0=recent, 1=oldest), uv.y = frequency (0=low, 1=high)
    // We unwrap the ring buffer using write_offset
    let history_y = fract((audio.write_offset - in.uv.x * 256.0) / 256.0);
    
    // Sample texture: frequency is x-axis (in.uv.y), history is y-axis (history_y)
    let rgba = textureSample(spectrogram_tex, tex_sampler, vec2<f32>(in.uv.y, history_y));
    
    // Average all 4 channels for energy (each channel = 8 bins averaged)
    let energy = (rgba.r + rgba.g + rgba.b + rgba.a) / 4.0;
    let color = palette(clamp(energy, 0.0, 1.0));
    return vec4<f32>(color, 1.0);
}
