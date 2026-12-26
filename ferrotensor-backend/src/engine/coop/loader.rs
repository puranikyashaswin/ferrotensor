//! Staging `a` and `b` from global memory into workgroup memory.

use super::codes::Rows;
use super::{CoopKey, CoopTile};

/// How the weight matrix `b` is stored in global memory before staging into
/// workgroup `f16` tiles (`sb`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::engine) enum WeightKind {
    /// Packed f16 pairs in `u32` (or `vec4<u32>` when `b_vec8`).
    F16,
    /// 4-bit affine weights ([`crate::q4`]): 8 nibbles per `u32` followed by
    /// per-group `(scale, min)` packed as f16 pairs; `params[1].z` carries
    /// `log2(group_size)`. Logical `[K, N]` is stored in `[N, K]` order.
    Q4 {
        /// `u32` words of codes (1, 2 or 4) a thread loads at once, all under
        /// one `(scale, min)`: see [`q4_load_words`].
        words: u8,
    },
    /// A 4-bit weight whose codes are multiplied as they are and whose scales
    /// go to the sums (see `codes.rs`), in groups of `1 << lg` codes.
    Q4Codes {
        /// log2 of the group size.
        lg: u8,
        /// What the rows of `a` are rounded to.
        rows: Rows,
        /// Whether the codes stand in blocks ([`crate::q4::to_blocks`]).
        blocks: bool,
    },
    /// 8-bit symmetric weights ([`crate::q8`]): 4 signed `i8` codes per `u32`
    /// in blocks of 32 followed by packed f16 scales. Logical `[K, N]` is
    /// stored in `[N, kp]` order where `kp = (K + 31) & !31`.
    Q8,
}

/// How a kernel reads its `a` operand from global memory into the staging tiles.
///
/// A LoRA `A` matrix folded into an f16 weight is just more columns of `b`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::engine) enum LoaderKind {
    /// `a` as f32, converted to f16 with the overflow check, and `b` as f16,
    /// each read straight from its own buffer.
    Plain,
    /// `a` is `count` (2 to 4) f32 matrices side by side along K, each its
    /// own binding with its own row length: `[dQ | dK | dV | dU]` against the
    /// fused weight. Source `s` covers the columns from bound `s` to bound
    /// `s + 1`, the bounds being 0, `params[2].xyz` and K.
    Sources {
        /// How many matrices.
        count: u8,
    },
    /// `a` is `[M, 2K]` f32, a gate half then an up half, and the value
    /// staged for column `k` is `silu(a[r, k]) * a[r, K + k]`: the down
    /// projection reads the gate/up output with no product buffer between.
    SwiGlu,
    /// `a` is stored `[K, M]` as f32 and read as its transpose `[M, K]`: the weight gradient `x^T @
    /// dy` reads `x` as it is stored, with no transposed copy.
    // Converted to f16 with the overflow check, as for [`LoaderKind::Plain`]; always read one value
    // at a time, because the neighbours along K are `M` values apart.
    TransposedA,
}

/// The most `u32` words of 4-bit codes a thread can load at once: 4 or 2 when
/// every thread of the tile's staging loop gets a whole number of such loads and
/// each load lies in one group of `group` codes, else 1. `row` is the length of
/// a stored row, the dimension the codes run along.
pub(in crate::engine) fn q4_load_words(tile: CoopTile, row: u32, group: u32) -> u8 {
    let per_thread = tile.bn * tile.bk / tile.threads();
    let fits = |words: u8| {
        let codes = 8 * u32::from(words);
        row.is_multiple_of(codes) && group >= codes && per_thread.is_multiple_of(codes)
    };
    [4, 2].into_iter().find(|&words| fits(words)).unwrap_or(1)
}

/// The binding of the `(scale, min)` words of a 4-bit `b` whose codes are
/// loaded as vectors: the buffer of `b` again, as single words. Only the plain
/// loader reads such a `b`, so the slot of the first extra source is free.
pub(in crate::engine) const Q4_SCALES_BINDING: u32 = SOURCE_BINDING;

/// The declarations a 4-bit `b` adds to the kernel: the binding of its scales
/// when its codes are loaded as vectors, and the decoding of four codes.
pub(super) fn q4_helpers(key: CoopKey) -> String {
    let WeightKind::Q4 { words } = key.weight else {
        return String::new();
    };
    if !key.b_vec8 {
        return String::new();
    }
    let scales = if words > 1 {
        format!(
            "@group(0) @binding({Q4_SCALES_BINDING}) var<storage, read> b_scales: array<u32>;\n"
        )
    } else {
        String::new()
    };
    format!(
        "{scales}// The four low codes of `codes` under the scale and minimum `sm`, decoded in
// f32 before the f16 overflow check and rounding.
fn q4_f32s(codes: u32, sm: vec2<f32>) -> vec4<f32> {{
  let q = vec4<f32>(vec4<u32>(codes) & vec4<u32>(0xFu, 0xF0u, 0xF00u, 0xF000u));
  return q * (sm.x * vec4<f32>(1.0, 0.0625, 0.00390625, 0.000244140625)) + sm.y;
}}
"
    )
}

/// The type of one load of 4-bit codes.
pub(super) fn q4_type(words: u8) -> &'static str {
    match words {
        4 => "vec4<u32>",
        2 => "vec2<u32>",
        _ => "u32",
    }
}

/// The first scale word of a 4-bit `b`, as `q4_scales`, and the shift from a
/// storage index to its group, as `q4_lg`.
pub(super) const Q4_PREAMBLE: &str = "let q4_lg = params[1].z;
  let q4_groups = (k * n + (1u << q4_lg) - 1u) >> q4_lg;
  let q4_scales = q4_groups << (q4_lg - 3u);
";

/// Where load `idx` of a 4-bit staging step comes from and goes: `gn` and `gk`,
/// the storage index `s` of its first code and the offset `o` of that code in
/// the staged tile.
pub(super) fn q4_coords(key: CoopKey, words: u8) -> String {
    let codes = 8 * u32::from(words);
    if key.transposed_b {
        let per_row = key.tile.bk / codes;
        format!(
            "      let gn = n0 + idx / {per_row}u;
      let gk = k0 + (idx % {per_row}u) * {codes}u;
      let s = gn * k + gk;
      let o = (idx / {per_row}u) * AP + (idx % {per_row}u) * {codes}u;
"
        )
    } else {
        let per_row = key.tile.bn / codes;
        format!(
            "      let gk = k0 + idx / {per_row}u;
      let gn = n0 + (idx % {per_row}u) * {codes}u;
      let s = gk * n + gn;
      let o = (idx / {per_row}u) * BP + (idx % {per_row}u) * {codes}u;
"
        )
    }
}

/// Loads the codes at `s` into `codes` and their scale word into `scale` when
/// `(gk, gn)` is inside the matrix, and zeros otherwise, which decode to zeros.
pub(super) fn q4_load(words: u8, (codes, scale): (&str, &str)) -> String {
    let ty = q4_type(words);
    let shift = 3 + words.trailing_zeros();
    let scales = if words > 1 { "b_scales" } else { "b" };
    format!(
        "      {codes} = {ty}();
      {scale} = 0u;
      if (gn < n && gk < k) {{
        {codes} = b[s >> {shift}u];
        {scale} = {scales}[q4_scales + (s >> q4_lg)];
      }}
"
    )
}

/// Decodes the codes `codes` under the scale word `scale` into `sb` from offset
/// `o`, flagging and clamping values beyond the f16 range, in address order so
/// that the driver can merge the f16 stores.
pub(super) fn q4_store(words: u8, (codes, scale): (&str, &str), sb: &str) -> String {
    let mut out =
        format!("      let sm = unpack2x16float({scale});\n      let lim = vec4<f32>(F16_MAX);\n");
    for word in 0..usize::from(words) {
        let codes = if words == 1 {
            codes.to_string()
        } else {
            format!("{codes}.{}", ["x", "y", "z", "w"][word])
        };
        let base = 8 * word;
        let at = |i: usize| {
            let off = base + i;
            if off == 0 {
                "o".to_string()
            } else {
                format!("o + {off}u")
            }
        };
        out.push_str(&format!(
            "      let h0_{word} = q4_f32s({codes}, sm);
      let h1_{word} = q4_f32s({codes} >> 16u, sm);
      if (!(all(abs(h0_{word}) <= lim) && all(abs(h1_{word}) <= lim))) {{ overflow = true; }}
      let g0_{word} = vec4<f16>(clamp(h0_{word}, -lim, lim));
      let g1_{word} = vec4<f16>(clamp(h1_{word}, -lim, lim));
      {sb}[{}] = g0_{word}.x;
      {sb}[{}] = g0_{word}.y;
      {sb}[{}] = g0_{word}.z;
      {sb}[{}] = g0_{word}.w;
      {sb}[{}] = g1_{word}.x;
      {sb}[{}] = g1_{word}.y;
      {sb}[{}] = g1_{word}.z;
      {sb}[{}] = g1_{word}.w;
",
            at(0),
            at(1),
            at(2),
            at(3),
            at(4),
            at(5),
            at(6),
            at(7),
        ));
    }
    out
}

/// Most matrices a [`LoaderKind::Sources`] loader reads.
pub(in crate::engine) const MAX_SOURCES: usize = 4;

/// First binding of the extra sources `a1`, `a2` and `a3`.
pub(in crate::engine) const SOURCE_BINDING: u32 = 5;

/// Vec4s of `params` the loader reads: 2 for the sizes, 3 with the source bounds.
pub(in crate::engine) fn params_vec4s(kind: LoaderKind) -> u32 {
    match kind {
        LoaderKind::Sources { .. } => 3,
        LoaderKind::Plain | LoaderKind::SwiGlu | LoaderKind::TransposedA => 2,
    }
}

/// The binding declarations the loader adds to the kernel: the sources after
/// the first, typed as the first (`a_vec4`).
pub(in crate::engine) fn bindings(kind: LoaderKind, a_vec4: bool) -> String {
    let LoaderKind::Sources { count } = kind else {
        return String::new();
    };
    let ty = if a_vec4 { "vec4<f32>" } else { "f32" };
    (1..u32::from(count))
        .map(|s| {
            format!(
                "@group(0) @binding({}) var<storage, read> a{s}: array<{ty}>;\n",
                SOURCE_BINDING + s - 1
            )
        })
        .collect()
}

/// The WGSL function `a_load` that reads `a` at row `gr`, column `gk` (four
/// elements as a `vec4<f32>` with `a_vec4`) for every loader but
/// [`LoaderKind::Plain`], which indexes `a` itself in the staging loop.
pub(in crate::engine) fn helpers(kind: LoaderKind, a_vec4: bool) -> String {
    match kind {
        LoaderKind::Plain => String::new(),
        _ => element_fn(kind, a_vec4),
    }
}

/// `a_load` for every loader, `Plain` included: the reference kernel reads
/// `a` through it.
pub(in crate::engine) fn element_fn(kind: LoaderKind, a_vec4: bool) -> String {
    let (ty, div) = if a_vec4 {
        ("vec4<f32>", " / 4u")
    } else {
        ("f32", "")
    };
    let mut body = String::new();
    match kind {
        LoaderKind::Plain => {
            body.push_str(&format!("  return a[(gr * params[0].y + gk){div}];\n"));
        }
        LoaderKind::Sources { count } => {
            const NAMES: [&str; MAX_SOURCES] = ["a", "a1", "a2", "a3"];
            const LO: [&str; MAX_SOURCES] = ["0u", "params[2].x", "params[2].y", "params[2].z"];
            let count = usize::from(count).clamp(1, MAX_SOURCES);
            for (s, (name, lo)) in NAMES.iter().zip(LO).enumerate().take(count) {
                let hi = if s + 1 < count {
                    LO[s + 1]
                } else {
                    "params[0].y"
                };
                let read = format!("{name}[(gr * ({hi} - {lo}) + gk - {lo}){div}]");
                if s + 1 < count {
                    body.push_str(&format!("  if (gk < {hi}) {{ return {read}; }}\n"));
                } else {
                    body.push_str(&format!("  return {read};\n"));
                }
            }
        }
        LoaderKind::TransposedA => {
            body.push_str("  return a[gk * params[0].x + gr];\n");
        }
        LoaderKind::SwiGlu => {
            let one = if a_vec4 { "vec4<f32>(1.0)" } else { "1.0" };
            body.push_str(&format!(
                "  let row = gr * 2u * params[0].y + gk;
  let g = a[row{div}];
  let u = a[(row + params[0].y){div}];
  return g / ({one} + exp(-g)) * u;
"
            ));
        }
    }
    format!("fn a_load(gr: u32, gk: u32) -> {ty} {{\n{body}}}\n")
}

/// The expression that reads `a` at `(gr, gk)` in the staging loop.
fn read_a(key: CoopKey) -> &'static str {
    match (key.loader, key.a_vec4) {
        (LoaderKind::Plain, true) => "a[(gr * k + gk) / 4u]",
        (LoaderKind::Plain, false) => "a[gr * k + gk]",
        _ => "a_load(gr, gk)",
    }
}

/// Staging `a[m0.., k0..]` into `sa` as f16, flagging values f16 cannot hold.
fn load_a(key: CoopKey, sa: &str) -> String {
    let nt = key.tile.threads();
    let bk = key.tile.bk;
    if key.a_vec4 {
        let count = key.tile.bm * (bk / 4) / nt;
        format!(
            "    for (var i = 0u; i < {count}u; i++) {{
      let idx = li + i * {nt}u;
      let r = idx / {q}u;
      let q = idx % {q}u;
      let gr = m0 + r;
      let gk = k0 + q * 4u;
      var v = vec4<f32>(0.0);
      if (gr < m && gk < k) {{ v = {read}; }}
      if (any(!(abs(v) <= vec4<f32>(F16_MAX)))) {{ overflow = true; }}
      let h = vec4<f16>(clamp(v, vec4<f32>(-F16_MAX), vec4<f32>(F16_MAX)));
      let o = r * AP + q * 4u;
      {sa}[o] = h.x;
      {sa}[o + 1u] = h.y;
      {sa}[o + 2u] = h.z;
      {sa}[o + 3u] = h.w;
    }}
",
            q = bk / 4,
            read = read_a(key)
        )
    } else {
        let count = key.tile.bm * bk / nt;
        // Neighbouring threads walk the axis that is contiguous in global
        // memory: K for a row-major `a`, M for one stored `[K, M]`.
        let (r, q) = if key.loader == LoaderKind::TransposedA {
            (
                format!("idx % {}u", key.tile.bm),
                format!("idx / {}u", key.tile.bm),
            )
        } else {
            ("idx / BK".to_string(), "idx % BK".to_string())
        };
        format!(
            "    for (var i = 0u; i < {count}u; i++) {{
      let idx = li + i * {nt}u;
      let r = {r};
      let q = {q};
      let gr = m0 + r;
      let gk = k0 + q;
      var v = 0.0;
      if (gr < m && gk < k) {{ v = {read}; }}
      if (!(abs(v) <= F16_MAX)) {{ overflow = true; }}
      {sa}[r * AP + q] = f16(clamp(v, -F16_MAX, F16_MAX));
    }}
",
            read = read_a(key)
        )
    }
}

/// Staging `b` into `sb`: `[k][n]` rows of BP when `!key.transposed_b`,
/// `[n][k]` rows of AP when `key.transposed_b`.
fn load_b(key: CoopKey, sb: &str) -> String {
    match key.weight {
        WeightKind::F16 => load_b_f16(key, sb),
        WeightKind::Q4 { words } => load_b_q4(key, words, sb),
        // `codes.rs` writes the whole kernel for such a key.
        WeightKind::Q4Codes { .. } => String::new(),
        WeightKind::Q8 => load_b_q8(key, sb),
    }
}

/// Staging an f16 `b` tile into `sb`.
fn load_b_f16(key: CoopKey, sb: &str) -> String {
    let nt = key.tile.threads();
    let (bn, bk) = (key.tile.bn, key.tile.bk);
    if key.b_vec8 {
        // (rows of the tile, 8-half chunks per row), then the global row,
        // column of the chunk, word index and workgroup offset.
        let (rows_chunks, body) = if key.transposed_b {
            (
                (bn, bk / 8),
                "      let gn = n0 + r;\n      let gk = k0 + q * 8u;\n      if (gn < n && gk < k) { w = b[(gn * k + gk) / 8u]; }\n      let o = r * AP + q * 8u;\n",
            )
        } else {
            (
                (bk, bn / 8),
                "      let gk = k0 + r;\n      let gn = n0 + q * 8u;\n      if (gk < k && gn < n) { w = b[(gk * n + gn) / 8u]; }\n      let o = r * BP + q * 8u;\n",
            )
        };
        let (rows, chunks) = rows_chunks;
        let count = rows * chunks / nt;
        format!(
            "    for (var i = 0u; i < {count}u; i++) {{
      let idx = li + i * {nt}u;
      let r = idx / {chunks}u;
      let q = idx % {chunks}u;
      var w = vec4<u32>(0u);
{body}      let h0 = vec2<f16>(unpack2x16float(w.x));
      let h1 = vec2<f16>(unpack2x16float(w.y));
      let h2 = vec2<f16>(unpack2x16float(w.z));
      let h3 = vec2<f16>(unpack2x16float(w.w));
      {sb}[o] = h0.x;
      {sb}[o + 1u] = h0.y;
      {sb}[o + 2u] = h1.x;
      {sb}[o + 3u] = h1.y;
      {sb}[o + 4u] = h2.x;
      {sb}[o + 5u] = h2.y;
      {sb}[o + 6u] = h3.x;
      {sb}[o + 7u] = h3.y;
    }}
"
        )
    } else {
        let count = bk * bn / nt;
        let body = if key.transposed_b {
            "      let r = idx / BK;\n      let q = idx % BK;\n      let gn = n0 + r;\n      let gk = k0 + q;\n      let e = gn * k + gk;\n      let o = r * AP + q;\n"
        } else {
            "      let r = idx / BN;\n      let q = idx % BN;\n      let gk = k0 + r;\n      let gn = n0 + q;\n      let e = gk * n + gn;\n      let o = r * BP + q;\n"
        };
        format!(
            "    for (var i = 0u; i < {count}u; i++) {{
      let idx = li + i * {nt}u;
{body}      var v = 0.0;
      if (gk < k && gn < n) {{ v = unpack2x16float(b[e >> 1u])[e & 1u]; }}
      {sb}[o] = f16(v);
    }}
"
        )
    }
}

/// The end of an eight-wide weight load: `h0` and `h1` hold eight decoded
/// weights as f32. They are flagged and clamped as the one-value path does, so
/// that both report a weight beyond the f16 range, and written to `sb` at `o`.
fn store_eight(sb: &str) -> String {
    format!(
        "      let lim = vec4<f32>(F16_MAX);
      if (!(all(abs(h0) <= lim) && all(abs(h1) <= lim))) {{ overflow = true; }}
      let g0 = vec4<f16>(clamp(h0, -lim, lim));
      let g1 = vec4<f16>(clamp(h1, -lim, lim));
      {sb}[o] = g0.x;
      {sb}[o + 1u] = g0.y;
      {sb}[o + 2u] = g0.z;
      {sb}[o + 3u] = g0.w;
      {sb}[o + 4u] = g1.x;
      {sb}[o + 5u] = g1.y;
      {sb}[o + 6u] = g1.z;
      {sb}[o + 7u] = g1.w;
"
    )
}

/// Decodes the eight 8-bit codes of the words `w0` and `w1` with their block
/// scale `sc` and stages them.
pub(super) fn stage_q8_words(sb: &str) -> String {
    format!(
        "      let h0 = vec4<f32>(
        f32(extractBits(w0, 0u, 8u)),
        f32(extractBits(w0, 8u, 8u)),
        f32(extractBits(w0, 16u, 8u)),
        f32(extractBits(w0, 24u, 8u))
      ) * sc;
      let h1 = vec4<f32>(
        f32(extractBits(w1, 0u, 8u)),
        f32(extractBits(w1, 8u, 8u)),
        f32(extractBits(w1, 16u, 8u)),
        f32(extractBits(w1, 24u, 8u))
      ) * sc;
{}",
        store_eight(sb)
    )
}

/// Staging a 4-bit affine `b` tile into `sb`, each weight decoded in f32 and
/// rounded once to f16.
///
/// With `b_vec8` the contiguous storage dimension (`k` when `transposed_b`,
/// `n` otherwise) is a multiple of 8, so a thread loads `words` whole words of
/// codes that share one `(scale, min)`; without, one code at a time.
fn load_b_q4(key: CoopKey, words: u8, sb: &str) -> String {
    let nt = key.tile.threads();
    let staged = key.tile.bk * key.tile.bn;
    if key.b_vec8 {
        let count = staged / (8 * u32::from(words)) / nt;
        return format!(
            "    {Q4_PREAMBLE}    for (var i = 0u; i < {count}u; i++) {{
      let idx = li + i * {nt}u;
{coords}      var codes = {ty}();
      var scale = 0u;
{load}{store}    }}
",
            coords = q4_coords(key, words),
            ty = q4_type(words),
            load = q4_load(words, ("codes", "scale")),
            store = q4_store(words, ("codes", "scale"), sb),
        );
    }
    let count = staged / nt;
    let coords = if key.transposed_b {
        "      let r = idx / BK;\n      let q = idx % BK;\n      let gn = n0 + r;\n      let gk = k0 + q;\n      let s = gn * k + gk;\n      let o = r * AP + q;\n"
    } else {
        "      let r = idx / BN;\n      let q = idx % BN;\n      let gk = k0 + r;\n      let gn = n0 + q;\n      let s = gk * n + gn;\n      let o = r * BP + q;\n"
    };
    format!(
        "    {Q4_PREAMBLE}    for (var i = 0u; i < {count}u; i++) {{
      let idx = li + i * {nt}u;
{coords}      var v = 0.0;
      if (gn < n && gk < k) {{
        let code = (b[s >> 3u] >> ((s & 7u) * 4u)) & 15u;
        let sm = unpack2x16float(b[q4_scales + (s >> q4_lg)]);
        v = f32(code) * sm.x + sm.y;
      }}
      if (!(abs(v) <= F16_MAX)) {{ overflow = true; }}
      {sb}[o] = f16(clamp(v, -F16_MAX, F16_MAX));
    }}
"
    )
}

/// Staging an 8-bit symmetric `b` tile into `sb` as f16.
///
/// Each block holds 32 signed `i8` codes with one f16 scale, and rows are
/// padded to a multiple of 32. With `b_vec8` all 8 consecutive codes sit in
/// one block and share one scale load.
fn load_b_q8(key: CoopKey, sb: &str) -> String {
    let nt = key.tile.threads();
    let (bn, bk) = (key.tile.bn, key.tile.bk);
    let (row_dim, other_dim) = if key.transposed_b {
        ("k", "n")
    } else {
        ("n", "k")
    };
    let preamble = format!(
        "    let q8_kp = ({row_dim} + 31u) & ~31u;\n    let q8_scales = ({other_dim} * q8_kp) >> 2u;\n"
    );
    if key.b_vec8 {
        let ((rows, chunks), coords) = if key.transposed_b {
            (
                (bn, bk / 8),
                "      let gn = n0 + r;\n      let gk = k0 + q * 8u;\n      let s = gn * q8_kp + gk;\n      let o = r * AP + q * 8u;\n",
            )
        } else {
            (
                (bk, bn / 8),
                "      let gk = k0 + r;\n      let gn = n0 + q * 8u;\n      let s = gk * q8_kp + gn;\n      let o = r * BP + q * 8u;\n",
            )
        };
        let count = rows * chunks / nt;
        format!(
            "{preamble}    for (var i = 0u; i < {count}u; i++) {{
      let idx = li + i * {nt}u;
      let r = idx / {chunks}u;
      let q = idx % {chunks}u;
{coords}      var w0 = 0i;
      var w1 = 0i;
      var sc = 0.0;
      if (gn < n && gk < k) {{
        let wi = s >> 2u;
        w0 = bitcast<i32>(b[wi]);
        w1 = bitcast<i32>(b[wi + 1u]);
        let blk = s >> 5u;
        sc = unpack2x16float(b[q8_scales + (blk >> 1u)])[blk & 1u];
      }}
{}    }}
",
            stage_q8_words(sb)
        )
    } else {
        let count = bk * bn / nt;
        let coords = if key.transposed_b {
            "      let r = idx / BK;\n      let q = idx % BK;\n      let gn = n0 + r;\n      let gk = k0 + q;\n      let s = gn * q8_kp + gk;\n      let o = r * AP + q;\n"
        } else {
            "      let r = idx / BN;\n      let q = idx % BN;\n      let gk = k0 + r;\n      let gn = n0 + q;\n      let s = gk * q8_kp + gn;\n      let o = r * BP + q;\n"
        };
        format!(
            "{preamble}    for (var i = 0u; i < {count}u; i++) {{
      let idx = li + i * {nt}u;
{coords}      var v = 0.0;
      if (gn < n && gk < k) {{
        let code = extractBits(bitcast<i32>(b[s >> 2u]), (s & 3u) * 8u, 8u);
        let blk = s >> 5u;
        let sc = unpack2x16float(b[q8_scales + (blk >> 1u)])[blk & 1u];
        v = f32(code) * sc;
      }}
      if (!(abs(v) <= F16_MAX)) {{ overflow = true; }}
      {sb}[o] = f16(clamp(v, -F16_MAX, F16_MAX));
    }}
"
        )
    }
}

/// The loads of the K step that starts at `k0` into the staging pair
/// `(sa, sb)`.
pub(super) fn load_step(key: CoopKey, k0: &str, bufs: (&str, &str)) -> String {
    match key.loader {
        // The loaders differ in how `a` is read (`read_a`), not in the shape
        // of a step.
        LoaderKind::Plain
        | LoaderKind::Sources { .. }
        | LoaderKind::SwiGlu
        | LoaderKind::TransposedA => plain_step(key, k0, bufs),
    }
}

/// One K step's loads: `a` through the key's loader, then `b`.
fn plain_step(key: CoopKey, k0: &str, (sa, sb): (&str, &str)) -> String {
    format!(
        "    {{\n    let k0 = {k0};\n{}{}    }}\n",
        load_a(key, sa),
        load_b(key, sb)
    )
}
