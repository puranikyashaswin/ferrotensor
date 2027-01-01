//! 4-bit affine weight format: codes `0..=15` in groups of `G`
//! ([`Q4Group`]: 16, 32, 64, 128 or 256; 64 unless chosen) consecutive storage
//! elements, each group with an f16 scale and minimum (`w = q * scale + min`).
//!
//! # Storage format
//!
//! A logical `[k, n]` weight (`k` inputs, `n` outputs, row-major as
//! `Tensor::matmul` expects it) is stored in `[n, k]` order: element
//! `[i][j]` has storage index `s = j * k + i`, so a group runs along the
//! input dimension (PyTorch's `[out, in]` order, as in QLoRA, GPTQ and MLX).
//!
//! With `numel = k * n`, `groups = numel.div_ceil(G)` and
//! `nib_words = groups * G / 8`, the buffer is [`packed_words`]`(k, n, G)`
//! `u32` words:
//!
//! - words `0 .. nib_words`: the codes, 8 per word, element `s` in bits
//!   `4 * (s % 8) .. 4 * (s % 8) + 4` of word `s / 8` (lowest nibble first);
//!   the padding after the last real element has code 0;
//! - words `nib_words .. nib_words + groups`: one word per group, the f16
//!   bit pattern of its scale in the low half and of its minimum in the
//!   high half (so WGSL's `unpack2x16float` gives `(scale, min)`).
//!
//! Group `g` covers storage indices `G g .. G g + G - 1`. When `k` is a
//! multiple of `G` a group never crosses an output column; otherwise it may,
//! which is valid but slightly less accurate. The buffer does not record
//! `G`: the tensor carries it, and the matmul passes it to the kernel.
//!
//! Quantising group `g`: with `mn`, `mx` the minimum and maximum of its real
//! elements, `scale = f16((mx - mn) / 15)`, `min = f16(mn)`, and each value
//! `v` gets `q = round((v - min) / scale)` clamped to `0..=15` (`q = 0` when
//! the scale is 0). Decoding is `w = q as f32 * scale + min`.
//!
//! # Round-trip error
//!
//! For every element `v` of a group with real minimum `mn` and maximum `mx`,
//! [`max_round_trip_error`]`(mn, mx)` bounds `|v - w|`. Rounding to the
//! nearest code costs at most half a step, `scale / 2 ≈ (mx - mn) / 30`; the
//! f16 rounding of the scale and the minimum (relative error at most
//! 2⁻¹¹ for normal f16 values, absolute at most 2⁻²⁵ for subnormal ones)
//! can push the largest values past the last code, which adds at most
//! `(mx - mn) · 2⁻¹¹ + |mn| · 2⁻¹¹ + 16 · 2⁻²⁵`; the f32 arithmetic adds a
//! few units in the last place of `max(|mn|, |mx|)`. A smaller group holds
//! a subset of the values of the larger group around it, so its bound is
//! never larger.

use std::fmt;

/// Number of consecutive storage elements that share one scale and minimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q4Group(usize);

impl Q4Group {
    /// The sizes the matmul kernel decodes: powers of two, so it divides by
    /// shifting, and multiples of 8, so a group fills whole code words.
    pub const SIZES: [usize; 5] = [16, 32, 64, 128, 256];

    /// 64 weights per group, the size used unless another is chosen.
    pub const DEFAULT: Self = Self(64);

    /// # Errors
    ///
    /// [`Q4Error::UnsupportedGroup`] unless `size` is one of [`Self::SIZES`].
    pub fn new(size: usize) -> Result<Self, Q4Error> {
        if Self::SIZES.contains(&size) {
            Ok(Self(size))
        } else {
            Err(Q4Error::UnsupportedGroup { size })
        }
    }

    /// Weights per group.
    pub fn size(self) -> usize {
        self.0
    }
}

/// Largest finite f16 value; group scales and minimums must fit in f16.
const F16_MAX: f32 = 65504.0;

/// Why [`quantize`] refused a weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Q4Error {
    /// A value is NaN or infinite.
    NonFinite {
        /// Row of the logical `[k, n]` weight (input index).
        row: usize,
        /// Column of the logical `[k, n]` weight (output index).
        col: usize,
        /// The value.
        value: f32,
    },
    /// A group's minimum or scale does not fit in f16 (values beyond
    /// ±65504, or a range wider than 15 × 65504).
    OutOfF16Range {
        /// Index of the group.
        group: usize,
        /// The group's smallest value.
        min: f32,
        /// The group's largest value.
        max: f32,
    },
    /// The shape is not a 2-D `[k, n]` matrix.
    NotMatrix {
        /// Number of dimensions of the shape.
        rank: usize,
    },
    /// A group size the kernel does not decode (see [`Q4Group::SIZES`]).
    UnsupportedGroup {
        /// The requested size.
        size: usize,
    },
    /// Words that already hold a weight do not have the length of its shape.
    WrongWords {
        /// Words given.
        got: usize,
        /// Words a weight of that shape and group needs.
        want: usize,
    },
    /// A published 4-bit weight given to [`pack_fractional`] does not have
    /// the sizes its shape and group need.
    WrongPacked {
        /// Which part: the code bytes, the scales, the offsets, or the inputs
        /// per row.
        what: &'static str,
        /// The size given.
        got: usize,
        /// The size needed.
        want: usize,
    },
}

impl fmt::Display for Q4Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { row, col, value } => write!(
                f,
                "cannot quantise to 4 bits: element [{row}, {col}] is {value}"
            ),
            Self::OutOfF16Range { group, min, max } => write!(
                f,
                "cannot quantise to 4 bits: group {group} spans {min} ..= {max}, \
                 whose minimum or scale does not fit in f16"
            ),
            Self::NotMatrix { rank } => write!(
                f,
                "cannot quantise to 4 bits: expected a 2-D shape, got {rank} dimensions"
            ),
            Self::UnsupportedGroup { size } => write!(
                f,
                "4-bit group size {size} is not supported; use one of {:?}",
                Q4Group::SIZES
            ),
            Self::WrongWords { got, want } => {
                write!(
                    f,
                    "4-bit weight has {got} words where its shape needs {want}"
                )
            }
            Self::WrongPacked { what, got, want } => {
                write!(
                    f,
                    "published 4-bit weight: {what} is {got}, the shape needs {want}"
                )
            }
        }
    }
}

impl std::error::Error for Q4Error {}

/// Number of groups of a `[k, n]` weight.
fn groups(k: usize, n: usize, group: Q4Group) -> usize {
    (k * n).div_ceil(group.0)
}

/// Number of code words of a `[k, n]` weight (the scale words follow them).
fn nib_words(k: usize, n: usize, group: Q4Group) -> usize {
    groups(k, n, group) * group.0 / 8
}

/// Packs a weight published as 4-bit codes with a scale and a fractional
/// zero point per group of `G` inputs (`w = (q + offset) * scale`) into this
/// format, as 4-bit checkpoints with per-group scale and fractional offset
/// ship: `codes` is `[n, k / 2]` bytes (output rows, the even input in the low
/// nibble) and `scales` and `offsets` are `[n, k / G]` f16. The codes are
/// copied as they are; a group's minimum is `offset * scale` rounded once to
/// f16, which moves each weight of the group by at most 2^-11 of
/// `|offset * scale|`, less than rounding the weight to bf16 does. `k` must be
/// a multiple of `G`.
///
/// # Errors
///
/// [`Q4Error::WrongPacked`] when `k` is not a multiple of the group size or
/// a slice has the wrong length, [`Q4Error::NonFinite`] for a scale or offset
/// that is not finite (at the group's first weight), and
/// [`Q4Error::OutOfF16Range`] when `offset * scale` or `(offset + 15) * scale`
/// is beyond f16.
pub fn pack_fractional(
    codes: &[u8],
    scales: &[half::f16],
    offsets: &[half::f16],
    k: usize,
    n: usize,
    group: Q4Group,
) -> Result<Vec<u32>, Q4Error> {
    let g = group.0;
    let wrong = |what, got, want| Err(Q4Error::WrongPacked { what, got, want });
    if !k.is_multiple_of(g) {
        return wrong(
            "inputs per row (a multiple of the group size)",
            k,
            k.next_multiple_of(g),
        );
    }
    let Some(elements) = k.checked_mul(n) else {
        return wrong("elements (k * n overflows usize)", codes.len(), usize::MAX);
    };
    let groups = elements / g;
    if codes.len() != elements / 2 {
        return wrong("code bytes", codes.len(), elements / 2);
    }
    if scales.len() != groups {
        return wrong("scales", scales.len(), groups);
    }
    if offsets.len() != groups {
        return wrong("offsets", offsets.len(), groups);
    }
    let mut words = Vec::with_capacity(elements / 8 + groups);
    let (quads, _) = codes.as_chunks::<4>();
    words.extend(quads.iter().map(|b| u32::from_le_bytes(*b)));
    for (i, (s, o)) in scales.iter().zip(offsets).enumerate() {
        let (sf, of) = (s.to_f32(), o.to_f32());
        let (row, col) = ((i * g) % k, (i * g) / k);
        for value in [sf, of] {
            if !value.is_finite() {
                return Err(Q4Error::NonFinite { row, col, value });
            }
        }
        let min = half::f16::from_f32(of * sf);
        let max = (of + 15.0) * sf;
        if !min.is_finite() || !half::f16::from_f32(max).is_finite() {
            return Err(Q4Error::OutOfF16Range {
                group: i,
                min: of * sf,
                max,
            });
        }
        words.push(u32::from(s.to_bits()) | (u32::from(min.to_bits()) << 16));
    }
    Ok(words)
}

/// [`pack_fractional`] from the bytes a safetensors file stores: `scales` and
/// `offsets` are little-endian f16, two bytes each.
///
/// # Errors
///
/// As [`pack_fractional`]; [`Q4Error::WrongPacked`] also when a byte slice
/// has an odd length.
pub fn pack_fractional_bytes(
    codes: &[u8],
    scales: &[u8],
    offsets: &[u8],
    k: usize,
    n: usize,
    group: Q4Group,
) -> Result<Vec<u32>, Q4Error> {
    let halves = |what, b: &[u8]| -> Result<Vec<half::f16>, Q4Error> {
        let (pairs, rest) = b.as_chunks::<2>();
        if !rest.is_empty() {
            return Err(Q4Error::WrongPacked {
                what,
                got: b.len(),
                want: b.len() + 1,
            });
        }
        Ok(pairs.iter().map(|p| half::f16::from_le_bytes(*p)).collect())
    };
    pack_fractional(
        codes,
        &halves("scale bytes", scales)?,
        &halves("offset bytes", offsets)?,
        k,
        n,
        group,
    )
}

/// Number of `u32` words [`quantize`] returns for a `[k, n]` weight (at least 1).
pub fn packed_words(k: usize, n: usize, group: Q4Group) -> usize {
    (nib_words(k, n, group) + groups(k, n, group)).max(1)
}

/// The words of the outputs `order` of a `[k, n]` weight, bit for bit those that `words`
/// has for them.
///
/// # Errors
/// When `words` has another length than [`packed_words`], and when an output does not have
/// groups of its own because `k` is not a multiple of the group.
///
/// # Panics
/// For an output that is not there.
pub fn pick_outputs(
    words: &[u32],
    (k, n): (usize, usize),
    group: Q4Group,
    order: &[usize],
) -> Result<Vec<u32>, Q4Error> {
    let (got, want) = (words.len(), packed_words(k, n, group));
    if got != want {
        return Err(Q4Error::WrongWords { got, want });
    }
    if !k.is_multiple_of(group.0) {
        return Err(Q4Error::UnsupportedGroup { size: group.0 });
    }
    let (codes, scales) = words.split_at(nib_words(k, n, group));
    let of = |part: &[u32], each: usize| -> Vec<u32> {
        let output = |&i: &usize| part[i * each..(i + 1) * each].iter().copied();
        order.iter().flat_map(output).collect()
    };
    let mut out = of(codes, k / 8);
    out.extend(of(scales, k / group.0));
    Ok(out)
}

/// Bound on `|v - dequantize(quantize(v))|` for any element of a group whose
/// real values span `mn ..= mx` (see the [module docs](self)).
pub fn max_round_trip_error(mn: f32, mx: f32) -> f32 {
    let range = mx - mn;
    range / 30.0 + range / 1024.0 + mn.abs().max(mx.abs()) / 1024.0 + 1e-6
}

/// Checks the shape and returns `k * n`.
#[expect(
    clippy::expect_used,
    reason = "shape precondition: k * n fits in usize"
)]
fn numel(k: usize, n: usize) -> usize {
    let numel = k.checked_mul(n).expect("q4: k * n overflows");
    assert!(
        numel < 1 << 31,
        "q4: {k} x {n} weights are too many for the shader's u32 indices"
    );
    numel
}

/// Smallest and largest of `values`.
fn min_max(values: impl Iterator<Item = f32>) -> (f32, f32) {
    values.fold((f32::INFINITY, f32::NEG_INFINITY), |(mn, mx), v| {
        (mn.min(v), mx.max(v))
    })
}

/// The f16 scale and minimum of group `g`, whose real values span `mn ..= mx`.
fn group_scale(g: usize, mn: f32, mx: f32) -> Result<(half::f16, half::f16), Q4Error> {
    let s16 = half::f16::from_f32((mx - mn) / 15.0);
    let m16 = half::f16::from_f32(mn);
    if !s16.is_finite() || !m16.is_finite() || mn.abs().max(mx.abs()) > F16_MAX {
        return Err(Q4Error::OutOfF16Range {
            group: g,
            min: mn,
            max: mx,
        });
    }
    Ok((s16, m16))
}

/// The code of `v` in a group whose decoded scale and minimum are `scale`
/// and `min`.
fn code(v: f32, scale: f32, min: f32) -> u32 {
    if scale > 0.0 {
        ((v - min) / scale).round().clamp(0.0, 15.0) as u32
    } else {
        0
    }
}

/// Quantise row-major `data` of logical shape `[k, n]` to the format in the
/// [module docs](self), `group` weights per scale. Fails on NaN or infinite
/// values and on groups whose minimum or scale does not fit in f16.
pub fn quantize(data: &[f32], k: usize, n: usize, group: Q4Group) -> Result<Vec<u32>, Q4Error> {
    let numel = numel(k, n);
    assert_eq!(data.len(), numel, "q4::quantize: data is not {k} x {n}");
    if let Some(i) = data.iter().position(|v| !v.is_finite()) {
        return Err(Q4Error::NonFinite {
            row: i / n,
            col: i % n,
            value: data[i],
        });
    }
    let mut words = vec![0u32; packed_words(k, n, group)];
    if numel == 0 {
        return Ok(words);
    }
    let nib = nib_words(k, n, group);
    // When `k` is a multiple of `group`, columns are independent: transpose
    // column bands in cache-local 32x32 tiles across threads to avoid reading
    // `data` twice at stride `n`.
    if k.is_multiple_of(group.0) {
        let (codes, scales) = words.split_at_mut(nib);
        let groups_per_col = k / group.0;
        let words_per_col = k / 8;
        let cols_per_chunk = (CHUNK_ELEMENTS / k).max(1);
        let items: Vec<_> = (0..n)
            .step_by(cols_per_chunk)
            .zip(codes.chunks_mut(cols_per_chunk * words_per_col))
            .zip(scales.chunks_mut(cols_per_chunk * groups_per_col))
            .map(|((col0, codes), scales)| (col0, (col0 + cols_per_chunk).min(n), codes, scales))
            .collect();
        let results = crate::par::map(items, |(col0, col1, codes, scales)| {
            quantize_transposed_cols(data, k, n, group, col0, col1, codes, scales)
        });
        for result in results {
            result?;
        }
        return Ok(words);
    }
    // Storage index `s` holds logical element [s % k][s / k].
    let at = |s: usize| data[(s % k) * n + s / k];
    let mut buf = [0.0f32; 256]; // the largest group
    for g in 0..groups(k, n, group) {
        let start = g * group.0;
        let end = (start + group.0).min(numel);
        let len = end - start;
        for (dst, s) in buf[..len].iter_mut().zip(start..end) {
            *dst = at(s);
        }
        let values = &buf[..len];
        let (mn, mx) = min_max(values.iter().copied());
        let (s16, m16) = group_scale(g, mn, mx)?;
        let (scale, min) = (s16.to_f32(), m16.to_f32());
        for (j, &v) in values.iter().enumerate() {
            let s = start + j;
            words[s / 8] |= code(v, scale, min) << (4 * (s % 8));
        }
        words[nib + g] = u32::from(s16.to_bits()) | (u32::from(m16.to_bits()) << 16);
    }
    Ok(words)
}

/// Transposes columns `col0..col1` of row-major `[k, n]` `data` in 32-column
/// cache-local tiles and quantises their contiguous groups.
#[expect(
    clippy::too_many_arguments,
    reason = "internal worker sharing slice partitions from quantize"
)]
fn quantize_transposed_cols(
    data: &[f32],
    k: usize,
    n: usize,
    group: Q4Group,
    col0: usize,
    col1: usize,
    codes: &mut [u32],
    scales: &mut [u32],
) -> Result<(), Q4Error> {
    const TILE: usize = 32;
    let groups_per_col = k / group.0;
    let words_per_col = k / 8;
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
        let band_scales = &mut scales[rel * groups_per_col..(rel + cols) * groups_per_col];
        quantize_storage_groups(
            &band[..cols * k],
            group,
            c * groups_per_col,
            band_codes,
            band_scales,
        )?;
        c += cols;
    }
    Ok(())
}

/// Quantises contiguous storage-order `src` into `codes` and `scales`,
/// starting at group index `first_group`. Assumes `src` is already finite.
fn quantize_storage_groups(
    src: &[f32],
    group: Q4Group,
    first_group: usize,
    codes: &mut [u32],
    scales: &mut [u32],
) -> Result<(), Q4Error> {
    for (g, ((values, group_codes), scale_word)) in src
        .chunks(group.0)
        .zip(codes.chunks_mut(group.0 / 8))
        .zip(scales)
        .enumerate()
    {
        let (mn, mx) = min_max(values.iter().copied());
        let (s16, m16) = group_scale(first_group + g, mn, mx)?;
        let (scale, min) = (s16.to_f32(), m16.to_f32());
        for (word_slot, eight) in group_codes.iter_mut().zip(values.chunks(8)) {
            let mut word = 0u32;
            for (lane, &v) in eight.iter().enumerate() {
                word |= code(v, scale, min) << (4 * lane);
            }
            *word_slot = word;
        }
        *scale_word = u32::from(s16.to_bits()) | (u32::from(m16.to_bits()) << 16);
    }
    Ok(())
}

/// Source elements one piece of [`quantize_rows`] work covers: enough to
/// hide the cost of handing it to a thread, small enough to stay in cache.
const CHUNK_ELEMENTS: usize = 1 << 16;

/// Quantise a PyTorch `[out, in]` weight, held row-major in `data` as `rows`
/// (outputs) x `cols` (inputs), to the format in the [module docs](self) for
/// the logical `[cols, rows]` weight. The result equals
/// `quantize(&transpose(data), cols, rows, group)` word for word.
///
/// Storage order is the order of `data`, so the groups are consecutive runs
/// of it, read once and in order, and runs of groups are split across the
/// cores. [`quantize`] on the transpose reads every element of a group from a
/// different page.
///
/// Fails like [`quantize`]. With several bad values the error names the first
/// non-finite one in `data` order (not in logical row-major order), else the
/// first group whose range does not fit in f16.
pub fn quantize_rows(
    data: &[f32],
    rows: usize,
    cols: usize,
    group: Q4Group,
) -> Result<Vec<u32>, Q4Error> {
    let numel = numel(cols, rows);
    assert_eq!(
        data.len(),
        numel,
        "q4::quantize_rows: data is not {rows} x {cols}"
    );
    let mut words = vec![0u32; packed_words(cols, rows, group)];
    if numel == 0 {
        return Ok(words);
    }
    let nib = nib_words(cols, rows, group);
    let (codes, scales) = words.split_at_mut(nib);
    let groups_per_chunk = (CHUNK_ELEMENTS / group.0).max(1);
    let items: Vec<_> = data
        .chunks(groups_per_chunk * group.0)
        .zip(codes.chunks_mut(groups_per_chunk * group.0 / 8))
        .zip(scales.chunks_mut(groups_per_chunk))
        .enumerate()
        .map(|(i, ((src, codes), scales))| (i * groups_per_chunk, src, codes, scales))
        .collect();
    let results = crate::par::map(items, |(first_group, src, codes, scales)| {
        quantize_chunk(src, cols, group, first_group, codes, scales)
    });
    let mut first_other = None;
    for result in results {
        match result {
            Ok(()) => {}
            Err(e @ Q4Error::NonFinite { .. }) => return Err(e),
            Err(e) => first_other = first_other.or(Some(e)),
        }
    }
    match first_other {
        Some(e) => Err(e),
        None => Ok(words),
    }
}

/// The code words and scale words of the groups `first_group ..` over the
/// source elements `src` (`cols` inputs per row of the weight) for
/// [`quantize_rows`].
fn quantize_chunk(
    src: &[f32],
    cols: usize,
    group: Q4Group,
    first_group: usize,
    codes: &mut [u32],
    scales: &mut [u32],
) -> Result<(), Q4Error> {
    if let Some(i) = src.iter().position(|v| !v.is_finite()) {
        let s = first_group * group.0 + i;
        return Err(Q4Error::NonFinite {
            row: s % cols,
            col: s / cols,
            value: src[i],
        });
    }
    quantize_storage_groups(src, group, first_group, codes, scales)
}

/// Decode the output of [`quantize`] back to row-major `[k, n]` f32.
pub fn dequantize(words: &[u32], k: usize, n: usize, group: Q4Group) -> Vec<f32> {
    let numel = numel(k, n);
    assert_eq!(
        words.len(),
        packed_words(k, n, group),
        "q4::dequantize: wrong number of words for {k} x {n}"
    );
    let mut out = vec![0.0f32; numel];
    if numel == 0 {
        return out;
    }
    let nib = nib_words(k, n, group);
    let scales = &words[nib..];
    // When `k` is a multiple of `group`, row bands aligned to `group` are
    // independent: decode each group's scale/min once and write row-major
    // output in cache-local 32-column tiles across threads.
    if k.is_multiple_of(group.0) {
        const TILE: usize = 32;
        let groups_per_col = k / group.0;
        let words_per_col = k / 8;
        let rows_per_chunk = (CHUNK_ELEMENTS / n.max(1))
            .max(group.0)
            .next_multiple_of(group.0);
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
                    let col_words = &words[col * words_per_col + r0 / 8..];
                    let col_scales = &scales[col * groups_per_col + r0 / group.0..];
                    let dst = &mut tile[dc * rows..(dc + 1) * rows];
                    let g_count = rows / group.0;
                    let words_per_group = group.0 / 8;
                    for g in 0..g_count {
                        let sm = col_scales[g];
                        let scale = half::f16::from_bits(sm as u16).to_f32();
                        let min = half::f16::from_bits((sm >> 16) as u16).to_f32();
                        let g_words = &col_words[g * words_per_group..(g + 1) * words_per_group];
                        let g_dst = &mut dst[g * group.0..(g + 1) * group.0];
                        for (&word, eight) in g_words.iter().zip(g_dst.as_chunks_mut::<8>().0) {
                            for (lane, slot) in eight.iter_mut().enumerate() {
                                let q = (word >> (4 * lane)) & 15;
                                *slot = (q as f32) * scale + min;
                            }
                        }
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
        return out;
    }
    let mut s = 0usize;
    for (g, &sm) in scales.iter().enumerate() {
        let scale = half::f16::from_bits(sm as u16).to_f32();
        let min = half::f16::from_bits((sm >> 16) as u16).to_f32();
        let end = ((g + 1) * group.0).min(numel);
        while s + 8 <= end {
            let word = words[s / 8];
            for lane in 0..8usize {
                let idx = s + lane;
                let q = (word >> (4 * lane)) & 15;
                out[(idx % k) * n + idx / k] = (q as f32) * scale + min;
            }
            s += 8;
        }
        if s < end {
            let word = words[s / 8];
            for lane in 0..(end - s) {
                let idx = s + lane;
                let q = (word >> (4 * lane)) & 15;
                out[(idx % k) * n + idx / k] = (q as f32) * scale + min;
            }
            s = end;
        }
    }
    out
}

/// How far the 4-bit round trip moves a weight ([`round_trip_error`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoundTripError {
    /// `‖w − ŵ‖ / ‖w‖` over the whole weight (Frobenius norms; 0 when `w`
    /// is all zero), with `ŵ = dequantize(quantize(w))`.
    pub relative: f64,
    /// Largest `|w − ŵ|`.
    pub max_abs: f32,
    /// Number of groups.
    pub groups: usize,
    /// Groups whose range at least halves when the one value farthest from
    /// the group mean is left out: a single outlier sets most of their step.
    pub outlier_groups: usize,
}

/// Measures [`quantize`] followed by [`dequantize`] on a weight given in
/// storage order (a PyTorch `[out, in]` weight read row by row, `k` inputs
/// per row), one group at a time and without building the packed buffer.
/// Fails where [`quantize`] fails.
pub fn round_trip_error(
    storage: &[f32],
    k: usize,
    group: Q4Group,
) -> Result<RoundTripError, Q4Error> {
    if let Some(s) = storage.iter().position(|v| !v.is_finite()) {
        return Err(Q4Error::NonFinite {
            row: s % k,
            col: s / k,
            value: storage[s],
        });
    }
    let (mut sum_sq_err, mut sum_sq) = (0.0f64, 0.0f64);
    let mut out = RoundTripError {
        relative: 0.0,
        max_abs: 0.0,
        groups: 0,
        outlier_groups: 0,
    };
    for (g, values) in storage.chunks(group.0).enumerate() {
        let (mn, mx) = min_max(values.iter().copied());
        let (s16, m16) = group_scale(g, mn, mx)?;
        let (scale, min) = (s16.to_f32(), m16.to_f32());
        for &v in values {
            let err = v - (code(v, scale, min) as f32 * scale + min);
            out.max_abs = out.max_abs.max(err.abs());
            sum_sq_err += f64::from(err).powi(2);
            sum_sq += f64::from(v).powi(2);
        }
        let mean = values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len() as f64;
        let distance = |v: f32| (f64::from(v) - mean).abs();
        let farthest = (0..values.len())
            .max_by(|&a, &b| distance(values[a]).total_cmp(&distance(values[b])))
            .unwrap_or(0);
        let (rest_mn, rest_mx) = min_max(
            values
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != farthest)
                .map(|(_, &v)| v),
        );
        if mx > mn && (rest_mx - rest_mn).max(0.0) * 2.0 <= mx - mn {
            out.outlier_groups += 1;
        }
        out.groups += 1;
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
    use std::io::Write as _;

    const D: Q4Group = Q4Group::DEFAULT;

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

    /// Printed past the test harness's capture, so CI logs show it.
    fn report(line: &str) {
        let _ = writeln!(std::io::stderr(), "{line}");
    }

    fn round_trip(data: &[f32], k: usize, n: usize, group: Q4Group) -> Vec<f32> {
        dequantize(&quantize(data, k, n, group).unwrap(), k, n, group)
    }

    /// Row-major `[k, n]` `data` in storage order (`[n, k]`).
    fn storage_order(data: &[f32], k: usize, n: usize) -> Vec<f32> {
        (0..k * n).map(|s| data[(s % k) * n + s / k]).collect()
    }

    /// Measured error of one round trip.
    #[derive(Default)]
    struct Errors {
        /// Largest `|v - w| / (step / 2)` over all elements.
        max_over_half_step: f32,
        /// Sum over elements of `((v - w) / step)²`, for groups with a step.
        sum_sq_over_step: f64,
        stepped: usize,
        max_abs: f32,
        sum_sq: f64,
        sum_sq_w: f64,
    }

    /// The real minimum and maximum of every group of a `[k, n]` weight,
    /// recomputed from the data and the storage order.
    fn group_ranges(data: &[f32], k: usize, n: usize, group: Q4Group) -> Vec<(f32, f32)> {
        storage_order(data, k, n)
            .chunks(group.0)
            .map(|c| min_max(c.iter().copied()))
            .collect()
    }

    /// Checks every element of `data` against [`max_round_trip_error`] of its
    /// own group and returns the measured errors.
    #[track_caller]
    fn check_bound(name: &str, data: &[f32], k: usize, n: usize, group: Q4Group) -> Errors {
        let words = quantize(data, k, n, group).unwrap();
        let got = dequantize(&words, k, n, group);
        let nib = nib_words(k, n, group);
        let mut e = Errors::default();
        for (g, (mn, mx)) in group_ranges(data, k, n, group).into_iter().enumerate() {
            let bound = max_round_trip_error(mn, mx);
            let step = half::f16::from_bits(words[nib + g] as u16).to_f32();
            for s in g * group.0..((g + 1) * group.0).min(k * n) {
                let i = (s % k) * n + s / k;
                let err = (data[i] - got[i]).abs();
                assert!(
                    err <= bound,
                    "{name}: element {i} = {} decoded as {} (error {err}, bound {bound}, group {g} spans {mn} ..= {mx})",
                    data[i],
                    got[i]
                );
                e.max_abs = e.max_abs.max(err);
                e.sum_sq += f64::from(err).powi(2);
                e.sum_sq_w += f64::from(data[i]).powi(2);
                if step > 0.0 {
                    e.max_over_half_step = e.max_over_half_step.max(err / (step / 2.0));
                    e.sum_sq_over_step += f64::from(err / step).powi(2);
                    e.stepped += 1;
                }
            }
        }
        e
    }

    #[test]
    fn layout_is_exact() {
        let data: Vec<f32> = (0..16).map(|v| v as f32).collect();
        assert_eq!(packed_words(16, 1, D), 9);
        let words = quantize(&data, 16, 1, D).unwrap();
        assert_eq!(words.len(), 9);
        assert_eq!(words[0], 0x7654_3210);
        assert_eq!(words[1], 0xFEDC_BA98);
        assert!(words[2..8].iter().all(|&w| w == 0), "padding codes are 0");
        // Scale 1.0 (f16 0x3C00) in the low half, minimum 0.0 in the high half.
        assert_eq!(words[8], 0x0000_3C00);
        assert_eq!(dequantize(&words, 16, 1, D), data);
    }

    #[test]
    fn storage_order_groups_along_k() {
        // Column 0 is all 0 and column 1 all 100: grouped along k, each
        // group is one constant column and decodes exactly; grouped along n
        // by mistake, every group would mix 0 and 100.
        let (k, n) = (64, 2);
        let data: Vec<f32> = (0..k * n)
            .map(|i| if i % n == 0 { 0.0 } else { 100.0 })
            .collect();
        assert_eq!(round_trip(&data, k, n, D), data);
    }

    #[test]
    fn round_trip_error_is_bounded() {
        let mut total = Errors::default();
        for (seed, &(k, n)) in [(1, 1), (3, 5), (64, 1), (33, 65), (128, 96)]
            .iter()
            .enumerate()
        {
            let data: Vec<f32> = rand_vec(k * n, 700 + seed as u64)
                .iter()
                .map(|v| v * 0.1)
                .collect();
            let e = check_bound(&format!("random {k}x{n}"), &data, k, n, D);
            total.max_over_half_step = total.max_over_half_step.max(e.max_over_half_step);
            total.sum_sq_over_step += e.sum_sq_over_step;
            total.stepped += e.stepped;
            total.max_abs = total.max_abs.max(e.max_abs);
            total.sum_sq += e.sum_sq;
            total.sum_sq_w += e.sum_sq_w;
        }
        let rms_over_step = (total.sum_sq_over_step / total.stepped as f64).sqrt();
        let rms_over_weight_rms = (total.sum_sq / total.sum_sq_w).sqrt();
        report(&format!(
            "q4 round trip, uniform weights in [-0.1, 0.1): max |error| {:.3e} = {:.4} x half a step; \
             RMS error = {:.4} x step (uniform rounding: 1/sqrt(12) = 0.2887); \
             RMS error / RMS weight = {:.4}",
            total.max_abs, total.max_over_half_step, rms_over_step, rms_over_weight_rms
        ));
        // Rounding to the nearest code: at most half a step (plus f16
        // rounding of the scale and minimum), and for spread-out values an
        // RMS error near step / sqrt(12).
        assert!(
            total.max_over_half_step <= 1.01,
            "{}",
            total.max_over_half_step
        );
        assert!(
            (0.2..0.35).contains(&rms_over_step),
            "RMS error is {rms_over_step} steps"
        );
    }

    #[test]
    fn edge_groups_stay_within_the_bound() {
        // One group each: constant, all zero, a single outlier, negative
        // only, and (k = 70) a group that crosses an output column.
        let constant = vec![0.37f32; 64];
        let rt = round_trip(&constant, 64, 1, D);
        check_bound("constant", &constant, 64, 1, D);
        assert!(rt.iter().all(|&w| w == half::f16::from_f32(0.37).to_f32()));

        let zeros = vec![0.0f32; 64];
        assert_eq!(round_trip(&zeros, 64, 1, D), zeros);
        assert_eq!(quantize(&zeros, 64, 1, D).unwrap(), vec![0; 9]);

        let mut outlier: Vec<f32> = rand_vec(64, 900).iter().map(|v| v * 0.01).collect();
        outlier[17] = 2.0;
        let e = check_bound("outlier", &outlier, 64, 1, D);
        report(&format!(
            "q4 round trip, 63 values in [-0.01, 0.01) and one 2.0: max |error| {:.3e} \
             (the outlier stretches the step to {:.3e})",
            e.max_abs,
            (2.0 - outlier.iter().cloned().fold(f32::INFINITY, f32::min)) / 15.0
        ));
        assert!(
            (round_trip(&outlier, 64, 1, D)[17] - 2.0).abs() <= max_round_trip_error(-0.01, 2.0)
        );

        let negative: Vec<f32> = rand_vec(64, 901).iter().map(|v| v - 2.0).collect();
        check_bound("negative", &negative, 64, 1, D);

        let crossing: Vec<f32> = rand_vec(70 * 3, 902).iter().map(|v| v * 0.1).collect();
        check_bound("70x3", &crossing, 70, 3, D);
    }

    #[test]
    fn group_minimum_and_maximum_decode_exactly() {
        // min -1 and max 0.875 give scale 0.125: both are exact in f16, so
        // the ends of the range decode exactly and so do values on the grid.
        let mut data: Vec<f32> = (0..64).map(|i| -1.0 + 0.125 * (i % 16) as f32).collect();
        data[5] = -1.0;
        data[40] = 0.875;
        assert_eq!(round_trip(&data, 64, 1, D), data);
        let words = quantize(&data, 64, 1, D).unwrap();
        let sm = words[8];
        assert_eq!(half::f16::from_bits(sm as u16).to_f32(), 0.125);
        assert_eq!(half::f16::from_bits((sm >> 16) as u16).to_f32(), -1.0);
        assert_eq!((words[0] >> 20) & 15, 0, "the minimum has code 0");
        assert_eq!(words[5] & 15, 15, "the maximum has code 15");
    }

    #[test]
    fn sizes_off_the_group_are_padded_with_zero_codes() {
        for &(k, n) in &[(1, 1), (3, 5), (33, 65), (5, 13)] {
            let numel = k * n;
            let data: Vec<f32> = rand_vec(numel, 903).iter().map(|v| v + 0.5).collect();
            let words = quantize(&data, k, n, D).unwrap();
            assert_eq!(words.len(), packed_words(k, n, D));
            assert_eq!(packed_words(k, n, D), numel.div_ceil(64) * 9);
            for s in numel..nib_words(k, n, D) * 8 {
                assert_eq!(
                    (words[s / 8] >> (4 * (s % 8))) & 15,
                    0,
                    "{k}x{n}: padding code {s}"
                );
            }
            check_bound(&format!("{k}x{n}"), &data, k, n, D);
        }
        assert_eq!(packed_words(0, 7, D), 1);
        assert_eq!(quantize(&[], 0, 7, D).unwrap(), vec![0]);
        assert!(dequantize(&[0], 0, 7, D).is_empty());
    }

    #[test]
    fn non_finite_and_out_of_range_values_are_rejected() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut data = vec![0.5f32; 6];
            data[4] = bad;
            let err = quantize(&data, 2, 3, D).unwrap_err();
            assert!(
                matches!(err, Q4Error::NonFinite { row: 1, col: 1, .. }),
                "{err:?}"
            );
            assert!(err.to_string().contains("[1, 1]"), "{err}");
        }
        let mut data = vec![0.0f32; 128];
        data[100] = 1.0e6;
        assert!(matches!(
            quantize(&data, 128, 1, D),
            Err(Q4Error::OutOfF16Range { group: 1, .. })
        ));
        data[100] = -7.0e4;
        assert!(matches!(
            quantize(&data, 128, 1, D),
            Err(Q4Error::OutOfF16Range { group: 1, .. })
        ));
    }

    #[test]
    fn only_the_kernel_group_sizes_are_accepted() {
        assert_eq!(Q4Group::new(64).unwrap(), Q4Group::DEFAULT);
        for size in Q4Group::SIZES {
            assert_eq!(Q4Group::new(size).unwrap().size(), size);
        }
        for size in [0, 8, 48, 96, 512] {
            let err = Q4Group::new(size).unwrap_err();
            assert_eq!(err, Q4Error::UnsupportedGroup { size });
            assert_eq!(
                err.to_string(),
                format!(
                    "4-bit group size {size} is not supported; use one of [16, 32, 64, 128, 256]"
                )
            );
        }
    }

    #[test]
    fn every_group_size_round_trips_within_its_bound() {
        // Codes then one scale word per group: 4 + 32 / G bits per weight.
        for size in Q4Group::SIZES {
            let group = Q4Group::new(size).unwrap();
            assert_eq!(packed_words(256, 256, group), 65536 / 8 + 65536 / size);
            for (seed, &(k, n)) in [(1, 1), (3, 5), (16, 2), (33, 65), (128, 96)]
                .iter()
                .enumerate()
            {
                let data: Vec<f32> = rand_vec(k * n, 1100 + seed as u64)
                    .iter()
                    .map(|v| v * 0.1)
                    .collect();
                let words = quantize(&data, k, n, group).unwrap();
                assert_eq!(words.len(), (k * n).div_ceil(size) * (size / 8 + 1));
                check_bound(&format!("G={size} {k}x{n}"), &data, k, n, group);
            }
        }
        // 16 values 0..=15 fill one group of 16 exactly; with G = 32 the
        // same codes leave 16 padding codes before the scale word.
        let data: Vec<f32> = (0..16).map(|v| v as f32).collect();
        let g16 = quantize(&data, 16, 1, Q4Group::new(16).unwrap()).unwrap();
        assert_eq!(g16, vec![0x7654_3210, 0xFEDC_BA98, 0x0000_3C00]);
        let g32 = quantize(&data, 16, 1, Q4Group::new(32).unwrap()).unwrap();
        assert_eq!(g32, vec![0x7654_3210, 0xFEDC_BA98, 0, 0, 0x0000_3C00]);
    }

    #[test]
    fn smaller_groups_never_give_a_larger_error() {
        // Gaussian weights with a few large values, as trained weights have.
        let (k, n) = (256, 256);
        let mut data: Vec<f32> = gaussian_vec(k * n, 1200).iter().map(|v| v * 0.02).collect();
        for v in data.iter_mut().step_by(997) {
            *v *= 8.0;
        }
        let mut relative = Vec::new();
        for (i, &size) in Q4Group::SIZES.iter().enumerate() {
            let group = Q4Group::new(size).unwrap();
            let e = check_bound(&format!("G={size}"), &data, k, n, group);
            relative.push((e.sum_sq / e.sum_sq_w).sqrt());
            // Each element's bound in this group size is at most its bound
            // in the next larger size, whose group contains this one.
            if let Some(&larger) = Q4Group::SIZES.get(i + 1) {
                let small = group_ranges(&data, k, n, group);
                let large = group_ranges(&data, k, n, Q4Group::new(larger).unwrap());
                for (g, &(mn, mx)) in small.iter().enumerate() {
                    let (lmn, lmx) = large[g * size / larger];
                    assert!(lmn <= mn && mx <= lmx, "G={size} group {g}");
                    assert!(max_round_trip_error(mn, mx) <= max_round_trip_error(lmn, lmx));
                }
            }
        }
        report(&format!(
            "q4 round trip, Gaussian weights (sd 0.02, every 997th x8): relative error \
             G=16 {:.4}, G=32 {:.4}, G=64 {:.4}, G=128 {:.4}",
            relative[0], relative[1], relative[2], relative[3]
        ));
        for pair in relative.windows(2) {
            assert!(pair[0] < pair[1], "{relative:?}");
        }
    }

    #[test]
    fn host_error_report_matches_the_round_trip() {
        for size in Q4Group::SIZES {
            let group = Q4Group::new(size).unwrap();
            for (seed, &(k, n)) in [(1, 1), (33, 65), (64, 2), (128, 96)].iter().enumerate() {
                let data: Vec<f32> = rand_vec(k * n, 1300 + seed as u64)
                    .iter()
                    .map(|v| v * 0.1)
                    .collect();
                let got = round_trip(&data, k, n, group);
                let (mut max_abs, mut sum_sq_err, mut sum_sq) = (0f32, 0f64, 0f64);
                for (v, w) in storage_order(&data, k, n)
                    .iter()
                    .zip(storage_order(&got, k, n))
                {
                    max_abs = max_abs.max((v - w).abs());
                    sum_sq_err += f64::from(v - w).powi(2);
                    sum_sq += f64::from(*v).powi(2);
                }
                let e = round_trip_error(&storage_order(&data, k, n), k, group).unwrap();
                assert_eq!(e.max_abs, max_abs, "G={size} {k}x{n}");
                assert_eq!(e.relative, (sum_sq_err / sum_sq).sqrt(), "G={size} {k}x{n}");
                assert_eq!(e.groups, (k * n).div_ceil(size));
            }
        }
        let zeros = round_trip_error(&[0.0; 64], 64, D).unwrap();
        assert_eq!((zeros.relative, zeros.max_abs, zeros.groups), (0.0, 0.0, 1));
        let mut data = vec![0.5f32; 6];
        data[4] = f32::NAN;
        // Storage index 4 of a weight with k = 3 inputs is input 1 of output 1.
        assert!(matches!(
            round_trip_error(&data, 3, D),
            Err(Q4Error::NonFinite { row: 1, col: 1, .. })
        ));
    }

    #[test]
    fn groups_set_by_one_outlier_are_counted() {
        let spread: Vec<f32> = rand_vec(64, 1400).iter().map(|v| v * 0.01).collect();
        let mut outlier = spread.clone();
        outlier[17] = 2.0;
        let count = |values: &[f32], size| {
            round_trip_error(values, 64, Q4Group::new(size).unwrap())
                .unwrap()
                .outlier_groups
        };
        assert_eq!(count(&spread, 64), 0);
        assert_eq!(count(&outlier, 64), 1);
        // With groups of 16 only the group holding element 17 has it.
        assert_eq!(count(&outlier, 16), 1);
        assert_eq!(
            round_trip_error(&outlier, 64, Q4Group::new(16).unwrap())
                .unwrap()
                .groups,
            4
        );
        assert_eq!(count(&[0.3; 64], 64), 0, "a constant group has no range");
        // Two values at each end: leaving one out keeps the full range.
        let mut two_ends = spread;
        two_ends[3] = 2.0;
        two_ends[9] = 2.0;
        assert_eq!(count(&two_ends, 64), 0);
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
        // 7 x 33 and 5 x 1 end in a short group; 64 x 4096 and 1000 x 96
        // span several chunks; groups cross row ends when `cols` is not a
        // multiple of the group size.
        for (seed, &(rows, cols)) in [(7, 33), (64, 4096), (1000, 96), (5, 1), (1, 5000)]
            .iter()
            .enumerate()
        {
            for group in Q4Group::SIZES.map(|size| Q4Group::new(size).unwrap()) {
                let seed = 950 + seed as u64;
                let mut data = gaussian_vec(rows * cols, seed);
                for i in (0..data.len()).step_by(97) {
                    data[i] *= 40.0;
                }
                let want = quantize(&transpose(&data, rows, cols), cols, rows, group).unwrap();
                let got = quantize_rows(&data, rows, cols, group).unwrap();
                assert_eq!(got, want, "{rows} x {cols}, group {}", group.size());
            }
        }
    }

    #[test]
    fn quantize_rows_refuses_what_quantize_refuses() {
        // Row 1 (output) input 2 is NaN: the logical element is [2, 1].
        let mut data = vec![0.5f32; 3 * 40];
        data[40 + 2] = f32::NAN;
        let err = quantize_rows(&data, 3, 40, D).unwrap_err();
        assert!(
            matches!(err, Q4Error::NonFinite { row: 2, col: 1, value } if value.is_nan()),
            "{err:?}"
        );
        // A value beyond f16 range names the same group as `quantize`.
        let mut data = vec![1.0f32; 3 * 40];
        data[100] = 1e30;
        let want = quantize(&transpose(&data, 3, 40), 40, 3, D).unwrap_err();
        assert_eq!(quantize_rows(&data, 3, 40, D).unwrap_err(), want);
        assert!(matches!(want, Q4Error::OutOfF16Range { group: 1, .. }));
    }

    #[test]
    fn a_fractional_zero_point_weight_packs_and_decodes() {
        use half::f16;
        // [k, n] = [512, 3] in groups of 256: codes 0..=15 by a fixed pattern,
        // scales and offsets as a trained INT4 build has them.
        let (k, n) = (512, 3);
        let group = Q4Group::new(256).unwrap();
        let codes: Vec<u8> = (0..k * n / 2).map(|b| ((b * 7 + 3) % 256) as u8).collect();
        let scales: Vec<f16> = (0..k * n / 256)
            .map(|i| f16::from_f32(0.003 + 0.001 * i as f32))
            .collect();
        let offsets: Vec<f16> = (0..k * n / 256)
            .map(|i| f16::from_f32(-7.25 - 0.5 * i as f32))
            .collect();
        let words = pack_fractional(&codes, &scales, &offsets, k, n, group).unwrap();
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|v| v.to_le_bytes()).collect();
        let offset_bytes: Vec<u8> = offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
        let from_bytes =
            pack_fractional_bytes(&codes, &scale_bytes, &offset_bytes, k, n, group).unwrap();
        assert_eq!(from_bytes, words);
        assert_eq!(words.len(), packed_words(k, n, group));
        let got = dequantize(&words, k, n, group);
        for j in 0..n {
            for i in 0..k {
                let s = j * k + i;
                let q = if s.is_multiple_of(2) {
                    codes[s / 2] & 15
                } else {
                    codes[s / 2] >> 4
                };
                let (sc, of) = (
                    f64::from(scales[s / 256].to_f32()),
                    f64::from(offsets[s / 256].to_f32()),
                );
                let want = (f64::from(q) + of) * sc;
                let err = (f64::from(got[i * n + j]) - want).abs();
                assert!(
                    err <= (of * sc).abs() * 2f64.powi(-11) + 1e-7,
                    "[{i}][{j}]: {} against {want}",
                    got[i * n + j]
                );
            }
        }
    }

    #[test]
    fn a_fractional_weight_with_wrong_sizes_or_values_is_refused() {
        use half::f16;
        let group = Q4Group::new(256).unwrap();
        let (one, z) = (f16::from_f32(1.0), f16::from_f32(0.0));
        let codes = vec![0u8; 256];
        assert!(pack_fractional(&codes, &[one, one], &[z, z], 256, 2, group).is_ok());
        let bad = |r: Result<Vec<u32>, Q4Error>| matches!(r, Err(Q4Error::WrongPacked { .. }));
        assert!(bad(pack_fractional(
            &codes,
            &[one, one],
            &[z, z],
            128,
            4,
            group
        )));
        assert!(bad(pack_fractional(
            &codes[..255],
            &[one, one],
            &[z, z],
            256,
            2,
            group
        )));
        assert!(bad(pack_fractional(&codes, &[one], &[z, z], 256, 2, group)));
        assert!(bad(pack_fractional(
            &codes,
            &[one, one],
            &[z],
            256,
            2,
            group
        )));
        let s_bytes: Vec<u8> = [one, one].iter().flat_map(|v| v.to_le_bytes()).collect();
        let o_bytes: Vec<u8> = [z, z].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert!(bad(pack_fractional_bytes(
            &codes,
            &s_bytes[..3],
            &o_bytes,
            256,
            2,
            group
        )));
        assert!(bad(pack_fractional_bytes(
            &codes,
            &s_bytes,
            &o_bytes[..3],
            256,
            2,
            group
        )));
        let nan = f16::from_f32(f32::NAN);
        assert!(matches!(
            pack_fractional(&codes, &[one, nan], &[z, z], 256, 2, group),
            Err(Q4Error::NonFinite { row: 0, col: 1, .. })
        ));
        let big = f16::from_f32(60000.0);
        assert!(matches!(
            pack_fractional(
                &codes,
                &[big, one],
                &[f16::from_f32(-8.0), z],
                256,
                2,
                group
            ),
            Err(Q4Error::OutOfF16Range { group: 0, .. })
        ));
        // Finite minimum (0.0) with scale 5000.0 makes code 15 equal 75000.0, past f16 range.
        let s5k = f16::from_f32(5000.0);
        assert!(matches!(
            pack_fractional(&codes, &[s5k, one], &[z, z], 256, 2, group),
            Err(Q4Error::OutOfF16Range { group: 0, max, .. }) if (max - 75000.0).abs() < 100.0
        ));
        // k * n overflow must return WrongPacked instead of wrapping to 0 or panicking.
        let huge = 1usize << 40;
        assert!(matches!(
            pack_fractional(&[], &[], &[], huge, huge, group),
            Err(Q4Error::WrongPacked { .. })
        ));
    }

    #[test]
    fn picked_outputs_are_those_of_the_whole_weight() {
        for (k, group) in [(64usize, 64usize), (96, 32), (80, 16)] {
            let n = 5;
            let data: Vec<f32> = (0..k * n)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * (1 + i % n) as f32)
                .collect();
            let order = [4, 0, 0, 3, 1];
            let group = Q4Group::new(group).unwrap();
            let words = quantize(&data, k, n, group).unwrap();
            let got = pick_outputs(&words, (k, n), group, &order).unwrap();
            let (all, got) = (
                dequantize(&words, k, n, group),
                dequantize(&got, k, order.len(), group),
            );
            for (at, &from) in order.iter().enumerate() {
                for row in 0..k {
                    let want = all[row * n + from];
                    assert_eq!(got[row * order.len() + at].to_bits(), want.to_bits());
                }
            }
        }
    }
}
