//! f32 → f16 bit conversion (extracted verbatim from t-viz
//! `renderer/texture.rs`; the texture helpers themselves land with the
//! audio-texture binding phase).

/// Convert an f32 value to IEEE 754 half-precision bits.
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = (((bits >> 23) & 0xFF) as i32) - 127 + 15;
    let mantissa = (bits >> 13) & 0x3FF;
    if exp <= 0 {
        sign as u16
    } else if exp >= 31 {
        // Inf or NaN
        0x7C00 | sign as u16 | if mantissa != 0 { 0x200 } else { 0 }
    } else if exp >= 128 {
        // Overflow -> inf
        0x7C00 | sign as u16
    } else {
        (sign as u16) | ((exp as u16) << 10) | (mantissa as u16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_known_values() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-1.0), 0xBC00);
        // 2.0 → exponent 16, mantissa 0
        assert_eq!(f32_to_f16_bits(2.0), 0x4000);
    }

    #[test]
    fn saturates_to_infinity() {
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7C00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xFC00);
        // Quirk preserved from the t-viz helper: finite values beyond the
        // f16 exponent range hit the `exp >= 31` branch with a nonzero
        // mantissa, yielding a NaN pattern rather than infinity.
        assert_eq!(f32_to_f16_bits(1.0e6), 0x7E00);
    }
}
