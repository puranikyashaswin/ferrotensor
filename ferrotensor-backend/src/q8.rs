//! 8-bit symmetric weight format (the layout of llama.cpp's `Q8_0`): int8
//! codes in blocks of 32 consecutive storage elements, each block with one
//! f16 scale (`w = code * scale`).
//!
//! # Storage format
//!
//! A logical `[k, n]` weight (`k` inputs, `n` outputs, row-major as
//! `Tensor::matmul` expects it) is stored in `[n, kp]` order, where `kp` is
//! `k` rounded up to a multiple of 32 ([`padded_k`]): element `[i][j]` has
//! storage index `s = j * kp + i`, so a block runs along the input dimension
//! and never crosses an output column (PyTorch's `[out, in]` order). The
//! padding after the last real input of a column has code 0.
//!
//! With `blocks = n * kp / 32`, the buffer is [`packed_words`]`(k, n)` `u32`
//! words:
//!
//! - words `0 .. n * kp / 4`: the codes, 4 per word, element `s` in bits
//!   `8 * (s % 4) .. 8 * (s % 4) + 8` of word `s / 4` (lowest byte first),
//!   as a two's complement `i8`;
//! - the next `ceil(blocks / 2)` words: the scales, 2 per word, the f16 bit
//!   pattern of block `b` in the low half when `b` is even and in the high
//!   half when it is odd (so WGSL's `unpack2x16float` gives two scales);
//! - zero words up to a multiple of 4 words, so the buffer can be bound as
//!   `array<vec4<u32>>`.
//!
//! Block `b` covers storage indices `32 b ..= 32 b + 31`, and the codes of
//! block `b` are the 8 words from word `8 b`.
//!
//! Quantising a block: with `amax` the largest `|v|` of its real elements,
//! `scale = f16(amax / 127)` and each value gets
//! `code = clamp(round(v / scale), -127, 127)` (rounding ties away from
//! zero; `code = 0` when the scale is 0). Decoding is `w = code * scale`.
//! The clamp matters only when the f16 scale is subnormal, because for a
//! normal f16 the scale is within a factor `1 + 2^-11` of `amax / 127`, so
//! `|v / scale|` stays below 127.5.
//!
//! # Round-trip error
//!
//! [`max_round_trip_error`] bounds `|v - w|` for every element of a block
//! with largest magnitude `amax`: half a step, `scale / 2`, plus what the
//! f16 rounding of the scale can add (relative `2^-11` for a normal scale,
//! absolute `127 * 2^-25` for a subnormal one, where the clamp can also cut
//! the largest values), plus a little room for f32 arithmetic.

use std::fmt;

/// Number of consecutive storage elements that share one scale.
pub const BLOCK: usize = 32;

/// Largest finite f16 value; block scales must fit in f16.
const F16_MAX: f32 = 65504.0;

/// Why [`quantize`] refused a weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Q8Error {
    /// A value is NaN or infinite.
    NonFinite {
        /// Row of the logical `[k, n]` weight (input index).
        row: usize,
        /// Column of the logical `[k, n]` weight (output index).
        col: usize,
        /// The value.
        value: f32,
    },
    /// A block's scale does not fit in f16 (values beyond 127 * 65504).
    OutOfF16Range {
        /// Index of the block.
        block: usize,
        /// The block's largest magnitude.
        amax: f32,
    },
    /// The shape is not a 2-D `[k, n]` matrix.
    NotMatrix {
        /// Number of dimensions of the shape.
        rank: usize,
    },
    /// Packed words handed in for a shape they do not fit.
    WrongWords {
        /// Number of words given.
        got: usize,
        /// Number of words the shape takes ([`packed_words`]).
        want: usize,
    },
}

impl fmt::Display for Q8Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { row, col, value } => write!(
                f,
                "cannot quantise to 8 bits: element [{row}, {col}] is {value}"
            ),
            Self::OutOfF16Range { block, amax } => write!(
                f,
                "cannot quantise to 8 bits: block {block} has a value of magnitude {amax}, \
                 whose scale does not fit in f16"
            ),
            Self::NotMatrix { rank } => write!(
                f,
                "cannot quantise to 8 bits: expected a 2-D shape, got {rank} dimensions"
            ),
            Self::WrongWords { got, want } => write!(
                f,
                "8-bit weight has {got} packed words, its shape takes {want}"
            ),
        }
    }
}

impl std::error::Error for Q8Error {}

/// `k` rounded up to a multiple of [`BLOCK`]: the length of one stored
/// column.
pub fn padded_k(k: usize) -> usize {
    k.next_multiple_of(BLOCK)
}

/// Number of blocks of a `[k, n]` weight.
pub fn blocks(k: usize, n: usize) -> usize {
    padded_k(k) / BLOCK * n
}

/// Number of code words of a `[k, n]` weight (the scale words follow them).
pub fn code_words(k: usize, n: usize) -> usize {
    padded_k(k) * n / 4
}

/// Number of `u32` words [`quantize`] returns for a `[k, n]` weight: the
/// codes, the scales, then zeros up to a multiple of 4 (at least 4).
pub fn packed_words(k: usize, n: usize) -> usize {
    (code_words(k, n) + blocks(k, n).div_ceil(2))
        .next_multiple_of(4)
        .max(4)
}

/// The words of the outputs `order` of a `[k, n]` weight, whose codes and scales are bit for
/// bit those that `words` has for them.
///
/// # Errors
/// When `words` has another length than [`packed_words`].
///
/// # Panics
/// For an output that is not there.
pub fn pick_outputs(
    words: &[u32],
    (k, n): (usize, usize),
    order: &[usize],
) -> Result<Vec<u32>, Q8Error> {
    let (got, want) = (words.len(), packed_words(k, n));
    if got != want {
        return Err(Q8Error::WrongWords { got, want });
    }
    let (codes, scales) = words.split_at(code_words(k, n));
    let (each, blocks) = (padded_k(k) / 4, padded_k(k) / BLOCK);
    let output = |&i: &usize| codes[i * each..(i + 1) * each].iter().copied();
    let mut out: Vec<u32> = order.iter().flat_map(output).collect();
    out.resize(packed_words(k, order.len()), 0);
    let places = order.iter().flat_map(|i| i * blocks..(i + 1) * blocks);
    for (to, from) in places.enumerate() {
        let scale = scales[from / 2] >> (16 * (from % 2)) & 0xffff;
        out[order.len() * each + to / 2] |= scale << (16 * (to % 2));
    }
    Ok(out)
}

/// Bound on `|v - dequantize(quantize(v))|` for any element of a block whose
/// largest magnitude is `amax` (see the [module docs](self)).
pub fn max_round_trip_error(amax: f32) -> f32 {
    amax / 254.0 + amax / 1024.0 + 1e-5
}

/// Checks the shape and returns `padded_k(k) * n`.
#[expect(
    clippy::expect_used,
    reason = "shape precondition: the stored element count fits in usize"
)]
fn stored_elements(k: usize, n: usize) -> usize {
    let stored = padded_k(k).checked_mul(n).expect("q8: k * n overflows");
    assert!(
        stored < 1 << 31,
        "q8: {k} x {n} weights are too many for the shader's u32 indices"
    );
    stored
}

/// The f16 scale of a block whose largest magnitude is `amax`.
fn block_scale(block: usize, amax: f32) -> Result<half::f16, Q8Error> {
    let scale = half::f16::from_f32(amax / 127.0);
    if !scale.is_finite() || amax > F16_MAX * 127.0 {
        return Err(Q8Error::OutOfF16Range { block, amax });
    }
    Ok(scale)
}

/// The code of `v` in a block whose decoded scale is `scale`.
fn code(v: f32, scale: f32) -> i32 {
    if scale > 0.0 {
        (v / scale).round().clamp(-127.0, 127.0) as i32
    } else {
        0
    }
}

/// The first non-finite element of row-major `[k, n]` `data`, as an error.
fn check_finite(data: &[f32], n: usize) -> Result<(), Q8Error> {
    match data.iter().position(|v| !v.is_finite()) {
        Some(i) => Err(Q8Error::NonFinite {
            row: i / n,
            col: i % n,
            value: data[i],
        }),
        None => Ok(()),
    }
}

/// Quantise row-major `data` of logical shape `[k, n]` to the format in the
/// [module docs](self). Fails on NaN or infinite values and on blocks whose
/// scale does not fit in f16.
pub fn quantize(data: &[f32], k: usize, n: usize) -> Result<Vec<u32>, Q8Error> {
    let kp = padded_k(k);
    stored_elements(k, n);
    assert_eq!(data.len(), k * n, "q8::quantize: data is not {k} x {n}");
    check_finite(data, n)?;
    let mut words = vec![0u32; packed_words(k, n)];
    if k == 0 || n == 0 {
        return Ok(words);
    }
    let per_col = kp / BLOCK;
    let scale_base = code_words(k, n);
    let words_per_col = kp / 4;
    let mut scale_bits = vec![0u16; per_col * n];
    let cols_per_chunk = (CHUNK_ELEMENTS / k).max(1);
    let items: Vec<_> = (0..n)
        .step_by(cols_per_chunk)
        .zip(words[..scale_base].chunks_mut(cols_per_chunk * words_per_col))
        .zip(scale_bits.chunks_mut(cols_per_chunk * per_col))
        .map(|((col0, codes), scales)| (col0, (col0 + cols_per_chunk).min(n), codes, scales))
        .collect();
    let results = crate::par::map(items, |(col0, col1, codes, scales)| {
        quantize_transposed_cols(data, k, n, col0, col1, codes, scales)
    });
    for result in results {
        result?;
    }
    for (b, &bits) in scale_bits.iter().enumerate() {
        words[scale_base + b / 2] |= u32::from(bits) << (16 * (b % 2));
    }
    Ok(words)
}

/// Transposes columns `col0..col1` of row-major `[k, n]` `data` in 32-column
/// cache-local tiles and quantises their blocks without strided page writes.
fn quantize_transposed_cols(
    data: &[f32],
    k: usize,
    n: usize,
    col0: usize,
    col1: usize,
    codes: &mut [u32],
    scales: &mut [u16],
) -> Result<(), Q8Error> {
    const TILE: usize = 32;
    let kp = padded_k(k);
    let per_col = kp / BLOCK;
    let words_per_col = kp / 4;
    let mut band = vec![0.0f32; TILE.min(col1 - col0) * k];
    let mut c = col0;
    while c < col1 {
        let cols = TILE.min(col1 - c);
        let mut r0 = 0;
        while r0 < k {
            let rows = TILE.min(k - r0);
            for r in 0..rows {
                let src = &data[(r0 + r) * n + c..(r0 + r) * n + c + cols];
                for (dc, &v) in src.iter().enumerate() {
                    band[dc * k + r0 + r] = v;
                }
            }
            r0 += rows;
        }
        let rel = c - col0;
        let band_codes = &mut codes[rel * words_per_col..(rel + cols) * words_per_col];
        let band_scales = &mut scales[rel * per_col..(rel + cols) * per_col];
        quantize_storage_rows(&band[..cols * k], k, c, band_codes, band_scales)?;
        c += cols;
    }
    Ok(())
}

/// Quantises contiguous storage-order rows (`cols` inputs per row, starting at
/// row `first_row`) into `codes` and `scales`. Assumes `src` is already finite.
fn quantize_storage_rows(
    src: &[f32],
    cols: usize,
    first_row: usize,
    codes: &mut [u32],
    scales: &mut [u16],
) -> Result<(), Q8Error> {
    let per_row = padded_k(cols) / BLOCK;
    let words_per_row = padded_k(cols) / 4;
    for (r, ((row, row_codes), row_scales)) in src
        .chunks_exact(cols)
        .zip(codes.chunks_exact_mut(words_per_row))
        .zip(scales.chunks_exact_mut(per_row))
        .enumerate()
    {
        let (blocks_codes, _) = row_codes.as_chunks_mut::<{ BLOCK / 4 }>();
        for (blk, (values, (block_codes, scale_bits))) in row
            .chunks(BLOCK)
            .zip(blocks_codes.iter_mut().zip(row_scales))
            .enumerate()
        {
            let amax = values.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = block_scale((first_row + r) * per_row + blk, amax)?;
            *scale_bits = scale.to_bits();
            let scale = scale.to_f32();
            // The padding after the last input of a row keeps code 0.
            let mut bytes = [0u8; BLOCK];
            for (byte, &v) in bytes.iter_mut().zip(values) {
                *byte = (code(v, scale) & 0xff) as u8;
            }
            for (word, quad) in block_codes.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *word = u32::from_le_bytes(*quad);
            }
        }
    }
    Ok(())
}

/// Source elements one piece of [`quantize_rows`] work covers: enough to
/// hide the cost of handing it to a thread, small enough to stay in cache.
const CHUNK_ELEMENTS: usize = 1 << 16;

/// Quantise a PyTorch `[out, in]` weight, held row-major in `data` as `rows`
/// (outputs) x `cols` (inputs), to the format in the [module docs](self) for
/// the logical `[cols, rows]` weight. The result equals
/// `quantize(&transpose(data), cols, rows)` word for word.
///
/// Storage order is the order of `data`, so each source row is read once, in
/// order, for its block maxima and its codes together, and rows are split
/// across the cores. [`quantize`] on the transpose writes every code to a
/// different page, which on a 4096-wide layer takes minutes per weight.
///
/// Fails like [`quantize`]. With several bad values the error names the first
/// non-finite one in `data` order (not in logical row-major order), else the
/// first block whose scale does not fit in f16.
pub fn quantize_rows(data: &[f32], rows: usize, cols: usize) -> Result<Vec<u32>, Q8Error> {
    let kp = padded_k(cols);
    stored_elements(cols, rows);
    assert_eq!(
        data.len(),
        rows * cols,
        "q8::quantize_rows: data is not {rows} x {cols}"
    );
    let mut words = vec![0u32; packed_words(cols, rows)];
    if rows == 0 || cols == 0 {
        return Ok(words);
    }
    let per_row = kp / BLOCK;
    let scale_base = code_words(cols, rows);
    // The scale words are shared by neighbouring rows when a row has an odd
    // number of blocks, so the threads keep the scales apart and one pass
    // packs them afterwards.
    let mut scale_bits = vec![0u16; per_row * rows];
    let rows_per_chunk = (CHUNK_ELEMENTS / cols).max(1);
    let items: Vec<_> = data
        .chunks(rows_per_chunk * cols)
        .zip(words[..scale_base].chunks_mut(rows_per_chunk * kp / 4))
        .zip(scale_bits.chunks_mut(rows_per_chunk * per_row))
        .enumerate()
        .map(|(i, ((src, codes), scales))| (i * rows_per_chunk, src, codes, scales))
        .collect();
    let results = crate::par::map(items, |(first_row, src, codes, scales)| {
        quantize_chunk(src, cols, first_row, codes, scales)
    });
    let mut first_other = None;
    for result in results {
        match result {
            Ok(()) => {}
            Err(e @ Q8Error::NonFinite { .. }) => return Err(e),
            Err(e) => first_other = first_other.or(Some(e)),
        }
    }
    if let Some(e) = first_other {
        return Err(e);
    }
    for (b, &bits) in scale_bits.iter().enumerate() {
        words[scale_base + b / 2] |= u32::from(bits) << (16 * (b % 2));
    }
    Ok(words)
}

/// The codes and scale bits of the source rows `src` (`cols` inputs each,
/// the first being row `first_row` of the weight) for [`quantize_rows`]:
/// `codes` is the `kp / 4` words of each row, `scales` the f16 bits of its
/// blocks.
fn quantize_chunk(
    src: &[f32],
    cols: usize,
    first_row: usize,
    codes: &mut [u32],
    scales: &mut [u16],
) -> Result<(), Q8Error> {
    if let Some(i) = src.iter().position(|v| !v.is_finite()) {
        return Err(Q8Error::NonFinite {
            row: i % cols,
            col: first_row + i / cols,
            value: src[i],
        });
    }
    quantize_storage_rows(src, cols, first_row, codes, scales)
}

/// Decode the output of [`quantize`] back to row-major `[k, n]` f32.
pub fn dequantize(words: &[u32], k: usize, n: usize) -> Vec<f32> {
    stored_elements(k, n);
    assert_eq!(
        words.len(),
        packed_words(k, n),
        "q8::dequantize: wrong number of words for {k} x {n}"
    );
    let mut out = vec![0.0f32; k * n];
    if k == 0 || n == 0 {
        return out;
    }
    const TILE: usize = 32;
    let kp = padded_k(k);
    let per_col = kp / BLOCK;
    let words_per_col = kp / 4;
    let scale_base = code_words(k, n);
    let rows_per_chunk = (CHUNK_ELEMENTS / n.max(1))
        .max(BLOCK)
        .next_multiple_of(BLOCK);
    let items: Vec<_> = (0..k)
        .step_by(rows_per_chunk)
        .zip(out.chunks_mut(rows_per_chunk * n))
        .collect();
    crate::par::map(items, |(r0, out_chunk)| {
        let rows = out_chunk.len() / n;
        let mut tile = vec![0.0f32; TILE.min(n) * rows];
        let mut col0 = 0;
        while col0 < n {
            let cols = TILE.min(n - col0);
            for dc in 0..cols {
                let col = col0 + dc;
                let dst = &mut tile[dc * rows..(dc + 1) * rows];
                let mut r = 0usize;
                while r < rows {
                    let b = col * per_col + (r0 + r) / BLOCK;
                    let scale =
                        half::f16::from_bits((words[scale_base + b / 2] >> (16 * (b % 2))) as u16)
                            .to_f32();
                    let blk_end = (r + BLOCK).min(rows);
                    let mut idx = r;
                    while idx + 4 <= blk_end {
                        let w = words[col * words_per_col + (r0 + idx) / 4];
                        let [b0, b1, b2, b3] = w.to_le_bytes();
                        dst[idx] = f32::from(b0 as i8) * scale;
                        dst[idx + 1] = f32::from(b1 as i8) * scale;
                        dst[idx + 2] = f32::from(b2 as i8) * scale;
                        dst[idx + 3] = f32::from(b3 as i8) * scale;
                        idx += 4;
                    }
                    if idx < blk_end {
                        let w = words[col * words_per_col + (r0 + idx) / 4];
                        let bytes = w.to_le_bytes();
                        for (lane, &byte) in bytes[..(blk_end - idx)].iter().enumerate() {
                            dst[idx + lane] = f32::from(byte as i8) * scale;
                        }
                    }
                    r = blk_end;
                }
            }
            for r in 0..rows {
                let dst_row = &mut out_chunk[r * n + col0..r * n + col0 + cols];
                for (dc, slot) in dst_row.iter_mut().enumerate() {
                    *slot = tile[dc * rows + r];
                }
            }
            col0 += cols;
        }
    });
    out
}

/// How far the 8-bit round trip moves a weight ([`round_trip_error`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoundTripError {
    /// `‖w − ŵ‖ / ‖w‖` over the whole weight (Frobenius norms; 0 when `w`
    /// is all zero), with `ŵ = dequantize(quantize(w))`.
    pub relative: f64,
    /// Largest `|w − ŵ|`.
    pub max_abs: f32,
    /// Number of blocks.
    pub blocks: usize,
}

/// Measures [`quantize`] followed by [`dequantize`] on a weight given in
/// storage order (a PyTorch `[out, in]` weight read row by row, `k` inputs
/// per row), one block at a time and without building the packed buffer.
/// Fails where [`quantize`] fails.
pub fn round_trip_error(storage: &[f32], k: usize) -> Result<RoundTripError, Q8Error> {
    if let Some(s) = storage.iter().position(|v| !v.is_finite()) {
        return Err(Q8Error::NonFinite {
            row: s % k.max(1),
            col: s / k.max(1),
            value: storage[s],
        });
    }
    let (mut sum_sq_err, mut sum_sq) = (0.0f64, 0.0f64);
    let mut out = RoundTripError {
        relative: 0.0,
        max_abs: 0.0,
        blocks: 0,
    };
    // A row of `k` values ends its last block early; blocks never span rows.
    for row in storage.chunks(k.max(1)) {
        for chunk in row.chunks(BLOCK) {
            let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let scale = block_scale(out.blocks, amax)?.to_f32();
            for &v in chunk {
                let err = v - code(v, scale) as f32 * scale;
                out.max_abs = out.max_abs.max(err.abs());
                sum_sq_err += f64::from(err).powi(2);
                sum_sq += f64::from(v).powi(2);
            }
            out.blocks += 1;
        }
    }
    if sum_sq > 0.0 {
        out.relative = (sum_sq_err / sum_sq).sqrt();
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random values in [-1, 1) (as `tests/gpu_kernels.rs`).
    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// Deterministic standard normal values (Box-Muller on [`rand_vec`]).
    fn gaussian_vec(n: usize, seed: u64) -> Vec<f32> {
        let u = rand_vec(2 * n, seed);
        u.as_chunks::<2>()
            .0
            .iter()
            .map(|&[a, b]| {
                let r = (-2.0 * (1.0 - (a + 1.0) / 2.0).ln()).sqrt();
                r * (std::f32::consts::PI * b).cos()
            })
            .collect()
    }

    /// The byte of storage element `s`, read straight from the layout in the
    /// module docs.
    fn byte_at(words: &[u32], s: usize) -> u8 {
        words[s / 4].to_le_bytes()[s % 4]
    }

    /// The f16 scale of block `b`, read straight from the layout.
    fn scale_at(words: &[u32], k: usize, n: usize, b: usize) -> f64 {
        let word = words[code_words(k, n) + b / 2];
        let bits = if b.is_multiple_of(2) {
            word & 0xffff
        } else {
            word >> 16
        };
        half::f16::from_bits(bits as u16).to_f64()
    }

    /// An f64 reference quantiser: the decoded value of every element,
    /// worked out block by block in f64 from the definition in the module
    /// docs, with the stored scale taken from the buffer. Returns the
    /// decoded values and, per element, how far `v / scale` is from a
    /// rounding tie (in codes).
    fn reference_decode(data: &[f32], words: &[u32], k: usize, n: usize) -> Vec<(f64, f64)> {
        let kp = padded_k(k);
        let per_col = kp / BLOCK;
        let mut out = vec![(0.0, 0.0); k * n];
        for col in 0..n {
            for i in 0..k {
                let b = col * per_col + i / BLOCK;
                let scale = scale_at(words, k, n, b);
                let v = f64::from(data[i * n + col]);
                let (decoded, from_tie) = if scale > 0.0 {
                    let x = v / scale;
                    (
                        (x.round().clamp(-127.0, 127.0)) * scale,
                        (x.abs().fract() - 0.5).abs(),
                    )
                } else {
                    (0.0, 1.0)
                };
                out[i * n + col] = (decoded, from_tie);
            }
        }
        out
    }

    #[track_caller]
    fn check_against_reference(name: &str, data: &[f32], k: usize, n: usize) {
        let words = quantize(data, k, n).unwrap();
        assert_eq!(words.len(), packed_words(k, n), "{name}");
        assert_eq!(words.len() % 4, 0, "{name}: whole vec4 words");
        let got = dequantize(&words, k, n);
        let kp = padded_k(k);
        let per_col = kp / BLOCK;
        let reference = reference_decode(data, &words, k, n);
        for col in 0..n {
            for i in 0..k {
                let at = i * n + col;
                let b = col * per_col + i / BLOCK;
                let lo = b % per_col * BLOCK;
                let amax = (lo..(lo + BLOCK).min(k))
                    .map(|r| data[r * n + col].abs())
                    .fold(0.0f32, f32::max);
                let (want, from_tie) = reference[at];
                let err = (f64::from(data[at]) - f64::from(got[at])).abs();
                assert!(
                    err <= f64::from(max_round_trip_error(amax)),
                    "{name}: element [{i}, {col}] = {} decoded as {} (error {err}, \
                     bound {}, block amax {amax})",
                    data[at],
                    got[at],
                    max_round_trip_error(amax)
                );
                // Away from a rounding tie the codes agree exactly, and
                // code * scale is exact in f32 (7 bits times 11 bits).
                if from_tie > 1e-3 {
                    assert_eq!(f64::from(got[at]), want, "{name}: element [{i}, {col}]");
                } else {
                    let scale = scale_at(&words, k, n, b);
                    assert!(
                        (f64::from(got[at]) - want).abs() <= scale * 1.0001,
                        "{name}"
                    );
                }
            }
        }
    }

    #[test]
    fn sizes_and_layout_of_a_tiny_weight() {
        // k = 3 pads to 32: 2 columns of 32 codes = 16 words, 2 scales = 1 word,
        // 17 words padded to 20.
        assert_eq!(padded_k(3), 32);
        assert_eq!(blocks(3, 2), 2);
        assert_eq!(code_words(3, 2), 16);
        assert_eq!(packed_words(3, 2), 20);
        // k = 64, n = 3: 6 blocks, 48 code words, 3 scale words, 51 padded to 52.
        assert_eq!(packed_words(64, 3), 52);
        assert_eq!(packed_words(0, 0), 4);

        // Column 0 is [1, 0.5, -1], column 1 is [-2, 0, 2].
        let data = [1.0, -2.0, 0.5, 0.0, -1.0, 2.0];
        let words = quantize(&data, 3, 2).unwrap();
        assert_eq!(words.len(), 20);
        // Column 0 is block 0 (storage 0..32), column 1 is block 1 (32..64).
        let s0 = half::f16::from_f32(1.0 / 127.0);
        let s1 = half::f16::from_f32(2.0 / 127.0);
        assert_eq!(
            words[16],
            u32::from(s0.to_bits()) | (u32::from(s1.to_bits()) << 16)
        );
        let c0 = |v: f32| (v / s0.to_f32()).round() as i8 as u8;
        let c1 = |v: f32| (v / s1.to_f32()).round() as i8 as u8;
        assert_eq!(byte_at(&words, 0), c0(1.0));
        assert_eq!(byte_at(&words, 0), 127);
        assert_eq!(byte_at(&words, 1), c0(0.5));
        assert_eq!(byte_at(&words, 2), c0(-1.0));
        assert_eq!(byte_at(&words, 2), 0x81);
        assert_eq!(byte_at(&words, 32), c1(-2.0));
        assert_eq!(byte_at(&words, 32), 0x81);
        assert_eq!(byte_at(&words, 33), 0);
        assert_eq!(byte_at(&words, 34), 127);
        // Padding codes are 0 and the padding words are 0.
        for s in (3..32).chain(35..64) {
            assert_eq!(byte_at(&words, s), 0, "storage {s}");
        }
        assert_eq!(&words[17..], &[0, 0, 0]);
    }

    #[test]
    fn round_trip_matches_the_f64_reference_and_the_bound() {
        for (k, n, seed) in [
            (32, 1, 1),
            (64, 3, 2),
            (45, 7, 3),
            (100, 5, 4),
            (576, 24, 5),
        ] {
            let data = gaussian_vec(k * n, seed);
            check_against_reference(&format!("gaussian {k}x{n}"), &data, k, n);
        }
        // Blocks of very different scale in one weight.
        let mut data = rand_vec(96 * 4, 9);
        for (j, v) in data.iter_mut().enumerate() {
            *v *= [1e-3, 1.0, 40.0, 3e3][(j / 4 / 32) % 3 + (j % 4 == 3) as usize];
        }
        check_against_reference("mixed scales", &data, 96, 4);
    }

    #[test]
    fn no_code_is_minus_128() {
        let data = gaussian_vec(256 * 8, 11);
        let words = quantize(&data, 256, 8).unwrap();
        for s in 0..256 * 8 {
            assert_ne!(byte_at(&words, s), 0x80, "storage {s}");
        }
    }

    #[test]
    fn the_largest_value_of_a_block_takes_the_end_code() {
        // A normal f16 scale never needs the clamp: amax lands on 127.
        let mut data = vec![0.0f32; 32];
        data[5] = -3.7;
        data[9] = 3.7;
        let words = quantize(&data, 32, 1).unwrap();
        assert_eq!(byte_at(&words, 5) as i8, -127);
        assert_eq!(byte_at(&words, 9) as i8, 127);
    }

    #[test]
    fn a_subnormal_scale_clamps_to_127() {
        // amax / 127 = 7.9e-8 rounds to the f16 subnormal 5.96e-8, so
        // |v / scale| is about 168 and the clamp cuts it to 127.
        let mut data = vec![0.0f32; 32];
        data[0] = 1.0e-5;
        data[1] = -1.0e-5;
        data[2] = 3.0e-6;
        let words = quantize(&data, 32, 1).unwrap();
        let scale = scale_at(&words, 32, 1, 0);
        assert_eq!(scale, 2f64.powi(-24));
        assert_eq!(byte_at(&words, 0) as i8, 127);
        assert_eq!(byte_at(&words, 1) as i8, -127);
        assert_eq!(byte_at(&words, 2) as i8, 50);
        let got = dequantize(&words, 32, 1);
        assert_eq!(f64::from(got[0]), 127.0 * scale);
        for (v, w) in data.iter().zip(&got) {
            assert!((v - w).abs() <= max_round_trip_error(1.0e-5));
        }
    }

    #[test]
    fn an_all_zero_block_has_scale_zero_and_decodes_to_zero() {
        // Column 0 is zero (including a negative zero); column 1 is not.
        let mut data = vec![0.0f32; 40 * 2];
        data[0] = -0.0;
        for i in 0..40 {
            data[i * 2 + 1] = (i as f32 - 20.0) / 10.0;
        }
        let words = quantize(&data, 40, 2).unwrap();
        let per_col = padded_k(40) / BLOCK;
        for b in 0..per_col {
            assert_eq!(scale_at(&words, 40, 2, b), 0.0);
        }
        for s in 0..64 {
            assert_eq!(byte_at(&words, s), 0, "storage {s}");
        }
        let got = dequantize(&words, 40, 2);
        for i in 0..40 {
            assert_eq!(got[i * 2], 0.0);
        }
        check_against_reference("zero column next to a live one", &data, 40, 2);
        // The whole weight zero.
        let zeros = vec![0.0f32; 64 * 3];
        let words = quantize(&zeros, 64, 3).unwrap();
        assert!(words.iter().all(|&w| w == 0));
        assert!(dequantize(&words, 64, 3).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn an_empty_weight_is_four_zero_words() {
        assert_eq!(quantize(&[], 0, 0).unwrap(), vec![0; 4]);
        assert_eq!(quantize(&[], 32, 0).unwrap(), vec![0; 4]);
        assert_eq!(quantize(&[], 0, 5).unwrap(), vec![0; 4]);
    }

    #[test]
    fn non_finite_and_huge_values_are_refused() {
        let mut data = vec![0.5f32; 64];
        // Element 5 of a [32, 2] weight is row 2, column 1.
        data[5] = f32::NAN;
        assert!(matches!(
            quantize(&data, 32, 2),
            Err(Q8Error::NonFinite { row: 2, col: 1, value }) if value.is_nan()
        ));
        data[5] = f32::INFINITY;
        assert!(matches!(
            quantize(&data, 32, 2),
            Err(Q8Error::NonFinite { row: 2, col: 1, .. })
        ));
        // 127 * 65504 = 8_318_...: the largest magnitude that has an f16 scale.
        let mut big = vec![0.0f32; 32];
        big[0] = 8.0e6;
        assert!(quantize(&big, 32, 1).is_ok());
        big[0] = 9.0e6;
        assert!(matches!(
            quantize(&big, 32, 1),
            Err(Q8Error::OutOfF16Range { block: 0, .. })
        ));
        assert!(quantize(&[1e30; 32], 32, 1).is_err());
    }

    #[test]
    fn the_error_report_agrees_with_the_round_trip() {
        let (k, n) = (100, 6);
        let data = gaussian_vec(k * n, 21);
        let got = dequantize(&quantize(&data, k, n).unwrap(), k, n);
        // `round_trip_error` takes storage order: row j holds column j.
        let storage: Vec<f32> = (0..n)
            .flat_map(|j| (0..k).map(|i| data[i * n + j]).collect::<Vec<_>>())
            .collect();
        let report = round_trip_error(&storage, k).unwrap();
        let (mut err_sq, mut sq, mut max_abs) = (0.0f64, 0.0f64, 0.0f32);
        for (v, w) in data.iter().zip(&got) {
            err_sq += f64::from(v - w).powi(2);
            sq += f64::from(*v).powi(2);
            max_abs = max_abs.max((v - w).abs());
        }
        assert_eq!(report.blocks, n * 4);
        assert_eq!(report.max_abs, max_abs);
        assert!((report.relative - (err_sq / sq).sqrt()).abs() < 1e-12);
        // 8 bits keep a Gaussian weight to about half a percent relative error.
        assert!(report.relative < 0.01, "{}", report.relative);
        assert!(round_trip_error(&[f32::NAN], 1).is_err());
        assert_eq!(round_trip_error(&[0.0; 64], 32).unwrap().relative, 0.0);
    }

    #[test]
    fn exact_ties_round_away_from_zero() {
        // A block with amax 127 has the scale 127 / 127 = 1 exactly (f16
        // holds it), so each value below is its own quotient and the halves
        // are exact ties. Round half to even would give 2, -2, 0, 0 and 126.
        let mut data = vec![0.0f32; 32];
        let ties = [
            (1, 2.5, 3),
            (2, -2.5, -3),
            (3, 0.5, 1),
            (4, -0.5, -1),
            (5, 1.5, 2),
            (6, 126.5, 127),
            (7, -126.5, -127),
        ];
        data[0] = 127.0;
        for (i, v, _) in ties {
            data[i] = v;
        }
        let words = quantize(&data, 32, 1).unwrap();
        assert_eq!(scale_at(&words, 32, 1, 0), 1.0);
        assert_eq!(byte_at(&words, 0) as i8, 127);
        for (i, v, code) in ties {
            assert_eq!(byte_at(&words, i) as i8, code, "{v} at {i}");
        }
        assert_eq!(dequantize(&words, 32, 1)[1], 3.0);
    }

    /// The `[cols, rows]` transpose of row-major `rows` x `cols` `data`: the
    /// reference the weight loader used to build before [`quantize_rows`].
    fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut out = vec![0.0; data.len()];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = data[r * cols + c];
            }
        }
        out
    }

    #[test]
    fn quantize_rows_matches_quantize_of_the_transpose() {
        // 7 x 33 has a one-element tail block and 3 blocks per row of 64
        // (odd, so rows share scale words); 64 x 4096 spans four threads'
        // chunks; 1000 x 96 has 3 blocks per row across two chunks;
        // 5 x 1 and 1 x 5000 are the thin cases.
        for (seed, &(rows, cols)) in [(7, 33), (64, 4096), (1000, 96), (5, 1), (1, 5000), (3, 64)]
            .iter()
            .enumerate()
        {
            let seed = 900 + seed as u64;
            // Gaussian values with a few large outliers, so block scales differ.
            let mut data = gaussian_vec(rows * cols, seed);
            for i in (0..data.len()).step_by(97) {
                data[i] *= 40.0;
            }
            let want = quantize(&transpose(&data, rows, cols), cols, rows).unwrap();
            let got = quantize_rows(&data, rows, cols).unwrap();
            assert_eq!(got, want, "{rows} x {cols}");
            assert_eq!(got.len(), packed_words(cols, rows));
        }
    }

    #[test]
    fn quantize_rows_of_an_empty_weight_is_four_zero_words() {
        assert_eq!(quantize_rows(&[], 0, 5).unwrap(), vec![0; 4]);
        assert_eq!(quantize_rows(&[], 5, 0).unwrap(), vec![0; 4]);
    }

    #[test]
    fn quantize_rows_refuses_what_quantize_refuses() {
        // Row 1 (output) input 2 is NaN: the logical element is [2, 1].
        let mut data = vec![0.5f32; 3 * 40];
        data[40 + 2] = f32::NAN;
        let err = quantize_rows(&data, 3, 40).unwrap_err();
        assert!(
            matches!(err, Q8Error::NonFinite { row: 2, col: 1, value } if value.is_nan()),
            "{err:?}"
        );
        // A value beyond 127 * 65504 names the same block as `quantize`.
        let mut data = vec![1.0f32; 3 * 40];
        data[2 * 40 + 35] = 1e30;
        let want = quantize(&transpose(&data, 3, 40), 40, 3).unwrap_err();
        assert_eq!(quantize_rows(&data, 3, 40).unwrap_err(), want);
        assert!(matches!(want, Q8Error::OutOfF16Range { block: 5, .. }));
    }

    #[test]
    fn picked_outputs_are_those_of_the_whole_weight() {
        for k in [64usize, 96, 40] {
            let n = 5;
            let data: Vec<f32> = (0..k * n)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * (1 + i % n) as f32)
                .collect();
            let order = [4, 0, 0, 3, 1];
            let words = quantize(&data, k, n).unwrap();
            let got = pick_outputs(&words, (k, n), &order).unwrap();
            let (all, got) = (dequantize(&words, k, n), dequantize(&got, k, order.len()));
            for (at, &from) in order.iter().enumerate() {
                for row in 0..k {
                    let want = all[row * n + from];
                    assert_eq!(got[row * order.len() + at].to_bits(), want.to_bits());
                }
            }
        }
    }
}
