struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOutput {
    let x = f32(i32(idx) & 1) * 4.0 - 1.0;
    let y = f32(i32(idx) & 2) * 2.0 - 1.0;
    return VertexOutput(
        vec4<f32>(x, y, 0.0, 1.0),
        vec2<f32>(x * 0.5 + 0.5, -y * 0.5 + 0.5),
    );
}
