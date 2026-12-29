//! Element decoders for the small floating-point weight formats some
//! checkpoints are published in: FP8 E4M3 (`float8_e4m3fn`), FP4 E2M1
//! (`float4_e2m1fn`), and E8M0 (`float8_e8m0fnu`) power-of-two block scales.
//!
//! # Element formats
//!
//! - E4M3 (`float8_e4m3fn`): sign, 4 exponent bits with bias 7, 3 mantissa
//!   bits. No infinities; `S.1111.111` is NaN. The largest value is 448, the
//!   smallest subnormal 2^-9.
//! - E2M1 (`float4_e2m1fn`): sign, 2 exponent bits with bias 1, 1 mantissa
//!   bit: the magnitudes 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Two values share a
//!   byte (`float4_e2m1fn_x2`), the element with the even index in the low
//!   nibble.
//! - E8M0 (`float8_e8m0fnu`), the block scale: 8 exponent bits with bias 127,
//!   no sign and no mantissa, so a scale is 2^(e - 127). `0xFF` is NaN.

/// The magnitudes of the eight E2M1 codes without the sign bit.
const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decodes one E4M3 (`float8_e4m3fn`) byte.
#[must_use]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = i32::from((b >> 3) & 0x0F);
    let man = f32::from(b & 0x07);
    if exp == 0x0F && b & 0x07 == 0x07 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * man * 2f32.powi(-9)
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    }
}

/// Decodes one E2M1 code (the low 4 bits of `nibble`).
#[must_use]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    let m = E2M1_MAGNITUDES[usize::from(nibble & 0x07)];
    if nibble & 0x08 != 0 {
        -m
    } else {
        m
    }
}

/// Decodes one E8M0 (`float8_e8m0fnu`) scale: 2^(e - 127), NaN for `0xFF`.
/// Every other value is exact in f32 (2^-127 as a subnormal).
#[must_use]
pub fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0xFF {
        return f32::NAN;
    }
    // 2^(e - 127) by building the bits: a normal f32 for e >= 1, the
    // subnormal 2^-127 for e == 0.
    if e == 0 {
        f32::from_bits(1 << 22)
    } else {
        f32::from_bits(u32::from(e) << 23)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// E4M3 from its definition, written independently of `e4m3_to_f32`:
    /// the value as an f64 sum of powers of two.
    fn e4m3_reference(b: u8) -> f64 {
        let s = if b >> 7 == 1 { -1.0 } else { 1.0 };
        let e = (b >> 3) & 15;
        let m = b & 7;
        let mut v = 0.0;
        for bit in 0..3 {
            if m >> bit & 1 == 1 {
                v += 2f64.powi(bit - 3);
            }
        }
        if e == 0 {
            s * v * 2f64.powi(-6)
        } else {
            s * (1.0 + v) * 2f64.powi(i32::from(e) - 7)
        }
    }

    #[test]
    fn every_e4m3_code_decodes_to_its_definition() {
        for b in 0..=255u8 {
            let got = e4m3_to_f32(b);
            if b & 0x7F == 0x7F {
                assert!(got.is_nan(), "{b:#04x} is NaN");
                continue;
            }
            assert_eq!(f64::from(got), e4m3_reference(b), "code {b:#04x}");
        }
        assert_eq!(e4m3_to_f32(0x7E), 448.0);
        assert_eq!(e4m3_to_f32(0x38), 1.0);
        assert_eq!(e4m3_to_f32(0xB8), -1.0);
        assert_eq!(e4m3_to_f32(0x01), 2f32.powi(-9));
        assert_eq!(e4m3_to_f32(0x08), 2f32.powi(-6));
    }

    #[test]
    fn every_e2m1_code_decodes() {
        let want = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        for (c, w) in want.iter().enumerate() {
            assert_eq!(e2m1_to_f32(c as u8), *w, "code {c}");
            assert_eq!(
                e2m1_to_f32(c as u8).is_sign_negative(),
                c >= 8,
                "sign of code {c}"
            );
        }
    }

    #[test]
    fn e8m0_scales_are_exact_powers_of_two() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(120), 2f32.powi(-7));
        assert_eq!(e8m0_to_f32(254), 2f32.powi(127));
        assert_eq!(f64::from(e8m0_to_f32(1)), 2f64.powi(-126));
        assert_eq!(f64::from(e8m0_to_f32(0)), 2f64.powi(-127));
        assert!(e8m0_to_f32(255).is_nan());
        for e in 0..255u8 {
            assert_eq!(
                f64::from(e8m0_to_f32(e)),
                2f64.powi(i32::from(e) - 127),
                "e = {e}"
            );
        }
    }
}
