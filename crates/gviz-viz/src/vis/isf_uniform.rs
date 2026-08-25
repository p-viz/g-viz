use crate::shaders::isf::IsfParam;

/// Std140 alignment helper.
pub fn align_to(offset: usize, alignment: usize) -> usize {
    (offset + alignment - 1) & !(alignment - 1)
}

/// Calculate the total byte size of ISF uniform data.
pub fn calculate_isf_buffer_size(params: &[IsfParam]) -> usize {
    let data = create_isf_uniform_data(params);
    data.len()
}

/// Create raw byte data for ISF uniform buffer from parameter defaults following Std140 alignment.
pub fn create_isf_uniform_data(params: &[IsfParam]) -> Vec<u8> {
    let mut data = Vec::new();
    for param in params {
        match param.type_.as_str() {
            "float" => {
                let val = param
                    .default
                    .as_ref()
                    .and_then(|v| {
                        v.as_f64()
                            .map(|f| f as f32)
                            .or_else(|| v.as_i64().map(|i| i as f32))
                            .or_else(|| v.as_bool().map(|b| if b { 1.0 } else { 0.0 }))
                    })
                    .unwrap_or(0.0);
                let current_len = data.len();
                let aligned = align_to(current_len, 4);
                data.resize(aligned, 0);
                data.extend_from_slice(&val.to_le_bytes());
            }
            "integer" | "long" => {
                let val = param
                    .default
                    .as_ref()
                    .and_then(|v| {
                        v.as_i64()
                            .map(|i| i as i32)
                            .or_else(|| v.as_f64().map(|f| f as i32))
                            .or_else(|| v.as_bool().map(|b| if b { 1 } else { 0 }))
                    })
                    .unwrap_or(0);
                let current_len = data.len();
                let aligned = align_to(current_len, 4);
                data.resize(aligned, 0);
                data.extend_from_slice(&val.to_le_bytes());
            }
            "color" => {
                let (r, g, b, a) = param
                    .default
                    .as_ref()
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        let r = arr.first().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        let g = arr.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        let b = arr.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        let a = arr.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
                        (r, g, b, a)
                    })
                    .unwrap_or((1.0, 1.0, 1.0, 1.0));
                let current_len = data.len();
                let aligned = align_to(current_len, 16);
                data.resize(aligned, 0);
                data.extend_from_slice(&r.to_le_bytes());
                data.extend_from_slice(&g.to_le_bytes());
                data.extend_from_slice(&b.to_le_bytes());
                data.extend_from_slice(&a.to_le_bytes());
            }
            "point2D" => {
                let (x, y) = param
                    .default
                    .as_ref()
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        let x = arr.first().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        let y = arr.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                        (x, y)
                    })
                    .unwrap_or((0.0, 0.0));
                let current_len = data.len();
                let aligned = align_to(current_len, 8);
                data.resize(aligned, 0);
                data.extend_from_slice(&x.to_le_bytes());
                data.extend_from_slice(&y.to_le_bytes());
            }
            "bool" => {
                let val = param
                    .default
                    .as_ref()
                    .and_then(|v| {
                        v.as_bool()
                            .map(|b| if b { 1u32 } else { 0 })
                            .or_else(|| v.as_i64().map(|i| if i != 0 { 1u32 } else { 0 }))
                            .or_else(|| v.as_f64().map(|f| if f != 0.0 { 1u32 } else { 0 }))
                    })
                    .unwrap_or(0);
                let current_len = data.len();
                let aligned = align_to(current_len, 4);
                data.resize(aligned, 0);
                data.extend_from_slice(&val.to_le_bytes());
            }
            "image" | "audio" | "audioFFT" | "texture" => {
                // Skip texture/image parameters from the uniform buffer
            }
            _ => {
                // Default to float size (4 bytes)
                let val = param
                    .default
                    .as_ref()
                    .and_then(|v| v.as_f64().map(|f| f as f32))
                    .unwrap_or(0.0);
                let current_len = data.len();
                let aligned = align_to(current_len, 4);
                data.resize(aligned, 0);
                data.extend_from_slice(&val.to_le_bytes());
            }
        }
    }
    // Pad to 16 bytes alignment for the entire buffer
    let current_len = data.len();
    if current_len > 0 {
        let aligned = align_to(current_len, 16);
        data.resize(aligned, 0);
    }
    data
}
