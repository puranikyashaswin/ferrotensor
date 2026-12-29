//! The small floating-point weight formats some checkpoints are published in,
//! decoded exactly: FP8 E4M3 values with power-of-two block scales, and
//! MXFP4 (FP4 E2M1 values with one power-of-two scale per 32 along the input
//! dimension).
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
//!
//! # Exact conversion to f16
//!
//! An E2M1 value has at most two significant bits and an E4M3 value at most
//! four, and a scale is a power of two, so every product has at most four
//! significant bits. f16 holds it exactly when the product lies within f16's
//! range: at most 65504, and not so small that its lowest bit falls below
//! f16's smallest subnormal, 2^-24. [`mxfp4_to_f16`] and
//! [`fp8_blocks_to_f16`] check every product by converting it to f16 and back
//! and refuse the whole tensor, with the first position that fails, when one
//! does not survive the trip. Nothing is rounded.

use half::f16;
use std::fmt;

/// Number of consecutive input elements that share one MXFP4 scale.
pub const MXFP4_BLOCK: usize = 32;

/// The magnitudes of the eight E2M1 codes without the sign bit.
const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Why a conversion refused a tensor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MxError {
    /// The buffers do not have the sizes the shape needs.
    Shape {
        /// What was expected, in elements or bytes as the message says.
        expected: usize,
        /// What was given.
        got: usize,
        /// Which buffer.
        what: &'static str,
    },
    /// A value or a scale is NaN.
    NaN {
        /// Row (output index).
        row: usize,
        /// Column (input index).
        col: usize,
    },
    /// A product does not survive the trip to f16 and back: it is above
    /// 65504 or its lowest bit is below 2^-24.
    NotExactInF16 {
        /// Row (output index).
        row: usize,
        /// Column (input index).
        col: usize,
        /// The exact value.
        value: f32,
    },
}

impl fmt::Display for MxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            MxError::Shape { expected, got, what } => {
                write!(f, "{what}: expected {expected}, got {got}")
            }
            MxError::NaN { row, col } => write!(f, "NaN at row {row}, column {col}"),
            MxError::NotExactInF16 { row, col, value } => write!(
                f,
                "the value {value:e} at row {row}, column {col} is not exact in f16 (range 2^-24 to 65504)"
            ),
        }
    }
}

impl std::error::Error for MxError {}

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

fn exact_f16(v: f32, row: usize, col: usize) -> Result<f16, MxError> {
    if v.is_nan() {
        return Err(MxError::NaN { row, col });
    }
    let h = f16::from_f32(v);
    if h.is_finite() && h.to_f32() == v {
        Ok(h)
    } else {
        Err(MxError::NotExactInF16 { row, col, value: v })
    }
}

/// An MXFP4 weight `[rows, cols]` (`rows` outputs, `cols` inputs, PyTorch's
/// `[out, in]` order) as f16, exactly.
///
/// `codes` holds `rows * cols / 2` bytes, two E2M1 values a byte with the
/// even column in the low nibble; `scales` holds `rows * cols / 32` E8M0
/// bytes, one per 32 consecutive columns of a row. `cols` must be a multiple
/// of 32.
///
/// # Errors
///
/// [`MxError::Shape`] when the sizes do not match, [`MxError::NaN`] for a NaN
/// scale, [`MxError::NotExactInF16`] for the first product f16 cannot hold.
pub fn mxfp4_to_f16(
    codes: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f16>, MxError> {
    if !cols.is_multiple_of(MXFP4_BLOCK) {
        return Err(MxError::Shape {
            expected: cols.next_multiple_of(MXFP4_BLOCK),
            got: cols,
            what: "columns (a multiple of 32)",
        });
    }
    let Some(n) = rows.checked_mul(cols) else {
        return Err(MxError::Shape {
            expected: usize::MAX,
            got: codes.len(),
            what: "code bytes (shape overflow)",
        });
    };
    if codes.len() != n / 2 {
        return Err(MxError::Shape {
            expected: n / 2,
            got: codes.len(),
            what: "code bytes",
        });
    }
    if scales.len() != n / MXFP4_BLOCK {
        return Err(MxError::Shape {
            expected: n / MXFP4_BLOCK,
            got: scales.len(),
            what: "scale bytes",
        });
    }
    let mut out = Vec::with_capacity(n);
    for r in 0..rows {
        for c in 0..cols {
            let s = r * cols + c;
            let byte = codes[s / 2];
            let nibble = if s.is_multiple_of(2) {
                byte & 0x0F
            } else {
                byte >> 4
            };
            let scale = e8m0_to_f32(scales[s / MXFP4_BLOCK]);
            out.push(exact_f16(e2m1_to_f32(nibble) * scale, r, c)?);
        }
    }
    Ok(out)
}

/// An FP8 E4M3 weight `[rows, cols]` with one E8M0 scale per `block x block`
/// tile, as f16, exactly. `scales` is `[ceil(rows / block), ceil(cols /
/// block)]`, row-major.
///
/// # Errors
///
/// As [`mxfp4_to_f16`].
pub fn fp8_blocks_to_f16(
    values: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
    block: usize,
) -> Result<Vec<f16>, MxError> {
    if block == 0 {
        return Err(MxError::Shape {
            expected: 1,
            got: 0,
            what: "block size (must be > 0)",
        });
    }
    let Some(n) = rows.checked_mul(cols) else {
        return Err(MxError::Shape {
            expected: usize::MAX,
            got: values.len(),
            what: "value bytes (shape overflow)",
        });
    };
    if values.len() != n {
        return Err(MxError::Shape {
            expected: n,
            got: values.len(),
            what: "value bytes",
        });
    }
    let (br, bc) = (rows.div_ceil(block), cols.div_ceil(block));
    let Some(need_scales) = br.checked_mul(bc) else {
        return Err(MxError::Shape {
            expected: usize::MAX,
            got: scales.len(),
            what: "scale bytes (shape overflow)",
        });
    };
    if scales.len() != need_scales {
        return Err(MxError::Shape {
            expected: need_scales,
            got: scales.len(),
            what: "scale bytes",
        });
    }
    let mut out = Vec::with_capacity(n);
    for r in 0..rows {
        for c in 0..cols {
            let v = e4m3_to_f32(values[r * cols + c]);
            if v.is_nan() {
                return Err(MxError::NaN { row: r, col: c });
            }
            let scale = e8m0_to_f32(scales[(r / block) * bc + c / block]);
            out.push(exact_f16(v * scale, r, c)?);
        }
    }
    Ok(out)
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

    #[test]
    fn mxfp4_decodes_nibbles_in_order_with_the_block_scale() {
        // One row of 64: block 0 scaled by 2^-3, block 1 by 2^2; codes 0..15
        // repeated, the even column in the low nibble.
        let (rows, cols) = (1, 64);
        let codes: Vec<u8> = (0..cols / 2)
            .map(|i| (((2 * i + 1) as u8 % 16) << 4) | ((2 * i) as u8 % 16))
            .collect();
        let scales = [127 - 3, 127 + 2];
        let w = mxfp4_to_f16(&codes, &scales, rows, cols).unwrap();
        for (c, wc) in w.iter().enumerate() {
            let scale = if c < 32 { 0.125 } else { 4.0 };
            assert_eq!(
                wc.to_f32(),
                e2m1_to_f32((c % 16) as u8) * scale,
                "column {c}"
            );
        }
    }

    #[test]
    fn mxfp4_refuses_what_f16_cannot_hold_and_bad_shapes() {
        let codes = vec![0x77u8; 16]; // 6.0 everywhere
                                      // 6 * 2^14 = 98304 > 65504
        let err = mxfp4_to_f16(&codes, &[127 + 14], 1, 32).unwrap_err();
        assert!(
            matches!(err, MxError::NotExactInF16 { row: 0, col: 0, .. }),
            "{err}"
        );
        // 6 * 2^13 = 49152 fits
        assert!(mxfp4_to_f16(&codes, &[127 + 13], 1, 32).is_ok());
        // 0.5 * 2^-24 = 2^-25 underflows; 0.5 * 2^-23 = 2^-24 is the smallest subnormal
        let half_codes = vec![0x11u8; 16];
        assert!(matches!(
            mxfp4_to_f16(&half_codes, &[127 - 24], 1, 32),
            Err(MxError::NotExactInF16 { .. })
        ));
        assert!(mxfp4_to_f16(&half_codes, &[127 - 23], 1, 32).is_ok());
        // 1.5 * 2^-23 = 3 * 2^-24 is still exact; 1.5 * 2^-24 is not
        let one_half = vec![0x33u8; 16];
        assert!(mxfp4_to_f16(&one_half, &[127 - 23], 1, 32).is_ok());
        assert!(mxfp4_to_f16(&one_half, &[127 - 24], 1, 32).is_err());
        assert!(matches!(
            mxfp4_to_f16(&codes, &[255], 1, 32),
            Err(MxError::NaN { .. })
        ));
        assert!(matches!(
            mxfp4_to_f16(&codes, &[127], 1, 31),
            Err(MxError::Shape { .. })
        ));
        assert!(matches!(
            mxfp4_to_f16(&codes[..15], &[127], 1, 32),
            Err(MxError::Shape { .. })
        ));
    }

    #[test]
    fn fp8_blocks_use_the_scale_of_their_tile() {
        // 3 x 5 weight, tiles of 2: scales [[2^0, 2^1, 2^2], [2^3, 2^4, 2^5]]
        let (rows, cols, block) = (3, 5, 2);
        let values: Vec<u8> = (0..rows * cols).map(|i| 0x30 + i as u8).collect();
        let scales: Vec<u8> = (0..6).map(|i| 127 + i as u8).collect();
        let w = fp8_blocks_to_f16(&values, &scales, rows, cols, block).unwrap();
        for r in 0..rows {
            for c in 0..cols {
                let s = 2f32.powi(((r / 2) * 3 + c / 2) as i32);
                assert_eq!(
                    w[r * cols + c].to_f32(),
                    e4m3_to_f32(values[r * cols + c]) * s,
                    "[{r}][{c}]"
                );
            }
        }
        // the largest E4M3 value fits up to scale 2^7 (448 * 128 = 57344) and not at 2^8
        assert!(fp8_blocks_to_f16(&[0x7E], &[127 + 7], 1, 1, 32).is_ok());
        assert!(fp8_blocks_to_f16(&[0x7E], &[127 + 8], 1, 1, 32).is_err());
        assert!(matches!(
            fp8_blocks_to_f16(&[0x7F], &[127], 1, 1, 32),
            Err(MxError::NaN { .. })
        ));
    }

    #[test]
    fn exact_f16_rejects_infinity_and_f16_overflow() {
        assert!(matches!(
            exact_f16(f32::INFINITY, 0, 0),
            Err(MxError::NotExactInF16 { .. })
        ));
        assert!(matches!(
            exact_f16(f32::NEG_INFINITY, 0, 0),
            Err(MxError::NotExactInF16 { .. })
        ));
        // 6.0 * 2^14 = 98304 exceeds f16::MAX (65504) and rounds to +inf.
        let sixes = vec![0x77u8; 16];
        assert!(matches!(
            mxfp4_to_f16(&sixes, &[127 + 14], 1, 32),
            Err(MxError::NotExactInF16 { .. })
        ));
        // 448.0 * 2^8 = 114688 exceeds f16::MAX and rounds to +inf.
        assert!(matches!(
            fp8_blocks_to_f16(&[0x7E], &[127 + 8], 1, 1, 32),
            Err(MxError::NotExactInF16 { .. })
        ));
    }
}
