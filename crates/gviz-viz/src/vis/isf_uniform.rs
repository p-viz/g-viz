use crate::fft::features::AudioFeatures;
use crate::shaders::isf::IsfParam;
use std::collections::HashMap;

const TAU: f32 = std::f32::consts::TAU;

/// Base angular rate of the auto-LFO at silent audio (rad/s).
const AUTO_RATE_BASE: f32 = 0.8;
/// Depth floor so parameters still drift gently during quiet passages.
const AUTO_DEPTH_FLOOR: f32 = 0.3;
/// Overall excursion damping factor (0.5 = sweep up to ±50% of half-range
/// around the author's DEFAULT instead of slamming into min/max extremes).
const AUTO_DEPTH_SCALE: f32 = 0.5;
/// Mid-band relative energy folded into oscillation speed.
const AUTO_RATE_GAIN: f32 = 1.0 / 3.0;

/// A generated value replacing an input's static DEFAULT for this frame.
#[derive(Clone, Copy, Debug)]
pub enum IsfAutoValue {
    Scalar(f32),
    Integer(i32),
    Vector2([f32; 2]),
    Color([f32; 4]),
}

/// An override pairing a parameter index with its generated value.
#[derive(Clone, Copy, Debug)]
pub struct IsfOverride {
    pub index: usize,
    pub value: IsfAutoValue,
}

fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

fn stable_hash(name: &str) -> u32 {
    let mut h: u32 = 2166136261;
    for b in name.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

fn param_phase_seed(name: &str, index: usize) -> f32 {
    let name_component = (stable_hash(name) % 4096) as f32 / 4096.0 * TAU;
    let stagger = index as f32 * 0.618_034 * TAU;
    (name_component + stagger) % TAU
}

fn audio_rate(features: &AudioFeatures) -> f32 {
    let intensity = features.mid_rel.clamp(0.0, 3.0);
    AUTO_RATE_BASE * (AUTO_DEPTH_FLOOR + AUTO_RATE_GAIN * intensity)
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> [f32; 3] {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let s = if max <= 0.0 { 0.0 } else { d / max };
    let h = if d <= 0.0 {
        0.0
    } else if (max - r).abs() < f32::EPSILON {
        ((g - b) / d).rem_euclid(6.0)
    } else if (max - g).abs() < f32::EPSILON {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    } * (TAU / 6.0);
    [h % TAU, s, max]
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let hp = (h.rem_euclid(TAU)) / (TAU / 6.0);
    let i = hp.floor() as i32 % 6;
    let f = hp - hp.floor();
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match i {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

struct FloatRange {
    lo: f32,
    hi: f32,
    center: f32,
    half: f32,
}

impl FloatRange {
    fn new(param: &IsfParam) -> Self {
        let get = |v: &Option<serde_json::Value>| -> Option<f32> {
            v.as_ref().and_then(|x| {
                x.as_f64()
                    .map(|f| f as f32)
                    .or_else(|| x.as_i64().map(|i| i as f32))
            })
        };
        let lo = get(&param.min).unwrap_or(0.0);
        let hi = get(&param.max).unwrap_or(1.0);
        let def = get(&param.default).unwrap_or((lo + hi) * 0.5);
        let center = def.clamp(lo.min(hi), hi.max(lo));
        let half = ((hi.max(lo) - lo.min(hi)) * 0.5).max(0.0);
        Self {
            lo: lo.min(hi),
            hi: hi.max(lo),
            center,
            half,
        }
    }

    fn sweep(&self, depth: f32, sin_phase: f32) -> f32 {
        if self.half <= 0.0 {
            return self.center;
        }
        (self.center + self.half * depth * sin_phase).clamp(self.lo, self.hi)
    }
}

fn point_extent(param: &IsfParam, axis: usize, default_xy: &[serde_json::Value]) -> (f32, f32) {
    let extent = |side: usize| -> Option<f32> {
        match side {
            0 => param
                .min
                .as_ref()
                .and_then(|v| v.as_array())
                .and_then(|a| a.get(axis))
                .and_then(|x| x.as_f64().map(|f| f as f32)),
            _ => param
                .max
                .as_ref()
                .and_then(|v| v.as_array())
                .and_then(|a| a.get(axis))
                .and_then(|x| x.as_f64().map(|f| f as f32)),
        }
    };
    let lo = extent(0).unwrap_or(-0.25);
    let hi = extent(1).unwrap_or(1.25);
    let def = default_xy
        .get(axis)
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or((lo + hi) * 0.5);
    let center = def.clamp(lo.min(hi), hi.max(lo));
    let half = ((hi.max(lo) - lo.min(hi)) * 0.5).max(0.0);
    (center, half)
}

/// Std140 alignment helper.
pub fn align_to(offset: usize, alignment: usize) -> usize {
    (offset + alignment - 1) & !(alignment - 1)
}

/// Calculate the total byte size of ISF uniform data.
pub fn calculate_isf_buffer_size(params: &[IsfParam]) -> usize {
    let data = create_isf_uniform_data(params);
    data.len()
}

/// Generate per-input animation overrides driven by audio features.
///
/// Phase state accumulates per parameter across frames (`phases` is owned by
/// the calling effect instance); rate follows the mid band, depth follows bass.
pub fn generate_isf_auto_values(
    params: &[IsfParam],
    phases: &mut HashMap<String, f32>,
    features: &AudioFeatures,
    dt: f32,
) -> Vec<IsfOverride> {
    if dt <= 0.0 {
        return Vec::new();
    }
    let rate = audio_rate(features);
    let depth = AUTO_DEPTH_SCALE
        * (AUTO_DEPTH_FLOOR + (1.0 - AUTO_DEPTH_FLOOR) * clamp01(features.bass_rel / 2.0));

    let mut out = Vec::new();
    for (index, param) in params.iter().enumerate() {
        match param.type_.as_str() {
            "float" | "integer" | "long" | "color" | "point2D" => {}
            _ => continue,
        }
        let seed = param_phase_seed(&param.name, index);
        let phase = phases.entry(param.name.clone()).or_insert(seed);
        *phase = (*phase + rate * dt) % TAU;
        let sin_p = phase.sin();

        match param.type_.as_str() {
            "float" => {
                let range = FloatRange::new(param);
                out.push(IsfOverride {
                    index,
                    value: IsfAutoValue::Scalar(range.sweep(depth, sin_p)),
                });
            }
            "integer" | "long" => {
                let range = FloatRange::new(param);
                out.push(IsfOverride {
                    index,
                    value: IsfAutoValue::Integer(range.sweep(depth, sin_p).round() as i32),
                });
            }
            "color" => {
                let (r, g, b, a) = param
                    .default
                    .as_ref()
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        (
                            arr.first().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                            arr.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                            arr.get(2).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
                            arr.get(3).and_then(|v| v.as_f64()).unwrap_or(1.0) as f32,
                        )
                    })
                    .unwrap_or((1.0, 1.0, 1.0, 1.0));
                let [h, s, vv] = rgb_to_hsv(r, g, b);
                let hue_shift = depth * sin_p * TAU * 0.25;
                let rgb = hsv_to_rgb(h + hue_shift, s, vv);
                out.push(IsfOverride {
                    index,
                    value: IsfAutoValue::Color([rgb[0], rgb[1], rgb[2], a]),
                });
            }
            "point2D" => {
                let empty: Vec<serde_json::Value> = Vec::new();
                let def = param
                    .default
                    .as_ref()
                    .and_then(|v| v.as_array())
                    .unwrap_or(&empty);
                let (cx, hx) = point_extent(param, 0, def);
                let (cy, hy) = point_extent(param, 1, def);
                let cos_p = (*phase * 1.37 + std::f32::consts::FRAC_PI_3).sin();
                out.push(IsfOverride {
                    index,
                    value: IsfAutoValue::Vector2([
                        (cx + hx * depth * sin_p).clamp(cx - hx, cx + hx),
                        (cy + hy * depth * cos_p).clamp(cy - hy, cy + hy),
                    ]),
                });
            }
            _ => {}
        }
    }
    out
}

/// Create raw byte data for ISF uniform buffer from parameter defaults following Std140 alignment.
pub fn create_isf_uniform_data(params: &[IsfParam]) -> Vec<u8> {
    create_isf_uniform_data_with_overrides(params, &[])
}

/// Create raw byte data with generated values overriding select parameter defaults.
pub fn create_isf_uniform_data_with_overrides(
    params: &[IsfParam],
    overrides: &[IsfOverride],
) -> Vec<u8> {
    let mut data = Vec::new();
    for (idx, param) in params.iter().enumerate() {
        let ov = overrides.iter().find(|o| o.index == idx).map(|o| o.value);
        match param.type_.as_str() {
            "float" => {
                let val = ov.map_or_else(
                    || {
                        param
                            .default
                            .as_ref()
                            .and_then(|v| {
                                v.as_f64()
                                    .map(|f| f as f32)
                                    .or_else(|| v.as_i64().map(|i| i as f32))
                                    .or_else(|| v.as_bool().map(|b| if b { 1.0 } else { 0.0 }))
                            })
                            .unwrap_or(0.0)
                    },
                    |o| match o {
                        IsfAutoValue::Scalar(s) => s,
                        IsfAutoValue::Integer(i) => i as f32,
                        _ => 0.0,
                    },
                );
                let current_len = data.len();
                let aligned = align_to(current_len, 4);
                data.resize(aligned, 0);
                data.extend_from_slice(&val.to_le_bytes());
            }
            "integer" | "long" => {
                let val = ov.map_or_else(
                    || {
                        param
                            .default
                            .as_ref()
                            .and_then(|v| {
                                v.as_i64()
                                    .map(|i| i as i32)
                                    .or_else(|| v.as_f64().map(|f| f as i32))
                                    .or_else(|| v.as_bool().map(|b| if b { 1 } else { 0 }))
                            })
                            .unwrap_or(0)
                    },
                    |o| match o {
                        IsfAutoValue::Integer(i) => i,
                        IsfAutoValue::Scalar(s) => s.round() as i32,
                        _ => 0,
                    },
                );
                let current_len = data.len();
                let aligned = align_to(current_len, 4);
                data.resize(aligned, 0);
                data.extend_from_slice(&val.to_le_bytes());
            }
            "color" => {
                let (r, g, b, a) = ov.map_or_else(
                    || {
                        param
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
                            .unwrap_or((1.0, 1.0, 1.0, 1.0))
                    },
                    |o| match o {
                        IsfAutoValue::Color(c) => (c[0], c[1], c[2], c[3]),
                        _ => (1.0, 1.0, 1.0, 1.0),
                    },
                );
                let current_len = data.len();
                let aligned = align_to(current_len, 16);
                data.resize(aligned, 0);
                data.extend_from_slice(&r.to_le_bytes());
                data.extend_from_slice(&g.to_le_bytes());
                data.extend_from_slice(&b.to_le_bytes());
                data.extend_from_slice(&a.to_le_bytes());
            }
            "point2D" => {
                let (x, y) = ov.map_or_else(
                    || {
                        param
                            .default
                            .as_ref()
                            .and_then(|v| v.as_array())
                            .map(|arr| {
                                let x = arr.first().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                                let y = arr.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                                (x, y)
                            })
                            .unwrap_or((0.0, 0.0))
                    },
                    |o| match o {
                        IsfAutoValue::Vector2(p) => (p[0], p[1]),
                        _ => (0.0, 0.0),
                    },
                );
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

#[cfg(test)]
mod tests {
    use super::*;

    fn float_param(name: &str, min: f64, max: f64, default: f64) -> IsfParam {
        IsfParam {
            name: name.to_string(),
            type_: "float".to_string(),
            min: Some(serde_json::json!(min)),
            max: Some(serde_json::json!(max)),
            default: Some(serde_json::json!(default)),
        }
    }

    #[test]
    fn test_generate_overrides_respects_range() {
        let params = vec![float_param("spin", 0.0, 10.0, 5.0)];
        let mut phases = HashMap::new();
        let features = AudioFeatures {
            mid_rel: 3.0,
            bass_rel: 4.0,
            ..Default::default()
        };
        let mut saw_min = false;
        let mut saw_max = false;
        for _ in 0..4000 {
            let overrides = generate_isf_auto_values(&params, &mut phases, &features, 1.0 / 60.0);
            assert_eq!(overrides.len(), 1);
            if let IsfAutoValue::Scalar(v) = overrides[0].value {
                assert!(
                    (2.49..=7.51).contains(&v),
                    "value {v} outside damped ±50% range around default"
                );
                if v <= 2.65 {
                    saw_min = true;
                }
                if v >= 7.35 {
                    saw_max = true;
                }
            }
        }
        assert!(saw_min && saw_max, "LFO must traverse damped range");
    }

    #[test]
    fn test_generate_overrides_skips_bool_and_image() {
        let params = vec![
            IsfParam {
                name: "flag".to_string(),
                type_: "bool".to_string(),
                min: None,
                max: None,
                default: Some(serde_json::json!(true)),
            },
            IsfParam {
                name: "tex".to_string(),
                type_: "image".to_string(),
                min: None,
                max: None,
                default: None,
            },
        ];
        let mut phases = HashMap::new();
        let overrides =
            generate_isf_auto_values(&params, &mut phases, &AudioFeatures::default(), 1.0 / 60.0);
        assert!(overrides.is_empty());
    }

    #[test]
    fn test_integer_override_stays_integral() {
        let params = vec![IsfParam {
            name: "mode".to_string(),
            type_: "integer".to_string(),
            min: Some(serde_json::json!(0)),
            max: Some(serde_json::json!(7)),
            default: Some(serde_json::json!(3)),
        }];
        let mut phases = HashMap::new();
        let features = AudioFeatures {
            mid_rel: 2.0,
            bass_rel: 2.0,
            ..Default::default()
        };
        for _ in 0..200 {
            let overrides = generate_isf_auto_values(&params, &mut phases, &features, 1.0 / 60.0);
            if let IsfAutoValue::Integer(v) = overrides[0].value {
                assert!((0..=7).contains(&v));
            }
        }
    }

    #[test]
    fn test_override_packing_matches_layout() {
        let params = vec![
            float_param("speed", -1.0, 1.0, 0.0),
            IsfParam {
                name: "pos".to_string(),
                type_: "point2D".to_string(),
                min: None,
                max: None,
                default: Some(serde_json::json!([0.5, 0.5])),
            },
            IsfParam {
                name: "tint".to_string(),
                type_: "color".to_string(),
                min: None,
                max: None,
                default: Some(serde_json::json!([1.0, 0.0, 0.0, 1.0])),
            },
        ];
        let plain = create_isf_uniform_data(&params);
        let overrides = vec![
            IsfOverride {
                index: 0,
                value: IsfAutoValue::Scalar(0.75),
            },
            IsfOverride {
                index: 1,
                value: IsfAutoValue::Vector2([0.1, 0.9]),
            },
            IsfOverride {
                index: 2,
                value: IsfAutoValue::Color([0.0, 1.0, 0.0, 1.0]),
            },
        ];
        let animated = create_isf_uniform_data_with_overrides(&params, &overrides);
        assert_eq!(plain.len(), animated.len());

        let plain_float = f32::from_le_bytes(plain[0..4].try_into().expect("4 bytes"));
        let anim_float = f32::from_le_bytes(animated[0..4].try_into().expect("4 bytes"));
        assert_eq!(plain_float, 0.0);
        assert!((anim_float - 0.75).abs() < 1e-6);

        let px = f32::from_le_bytes(plain[8..12].try_into().expect("4 bytes"));
        let ax = f32::from_le_bytes(animated[8..12].try_into().expect("4 bytes"));
        assert!((px - 0.5).abs() < 1e-6);
        assert!((ax - 0.1).abs() < 1e-6);

        let py = f32::from_le_bytes(plain[12..16].try_into().expect("4 bytes"));
        let ay = f32::from_le_bytes(animated[12..16].try_into().expect("4 bytes"));
        assert!((py - 0.5).abs() < 1e-6);
        assert!((ay - 0.9).abs() < 1e-6);

        let base = 16usize;
        let tint = [
            f32::from_le_bytes(animated[base..base + 4].try_into().expect("4 bytes")),
            f32::from_le_bytes(animated[base + 4..base + 8].try_into().expect("4 bytes")),
        ];
        assert_eq!(tint[0], 0.0);
        assert_eq!(tint[1], 1.0);
    }

    #[test]
    fn test_color_hue_rotation_preserves_alpha() {
        let params = vec![IsfParam {
            name: "tint".to_string(),
            type_: "color".to_string(),
            min: None,
            max: None,
            default: Some(serde_json::json!([1.0, 0.2, 0.1, 0.37])),
        }];
        let mut phases = HashMap::new();
        let features = AudioFeatures {
            bass_rel: 10.0,
            ..Default::default()
        };
        let overrides = generate_isf_auto_values(&params, &mut phases, &features, 1.0 / 60.0);
        match overrides[0].value {
            IsfAutoValue::Color(c) => {
                assert!((c[3] - 0.37).abs() < 1e-5, "alpha preserved");
                assert!(c[0] + c[1] + c[2] > 0.05, "channels not zeroed");
            }
            other => panic!("expected color override, got {other:?}"),
        }
    }
}
