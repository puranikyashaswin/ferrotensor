//! The kernel that multiplies the codes of a 4-bit weight.
//!
//! A weight is `code * scale + min` under the scale and minimum of its group. The
//! plain loader decodes every weight to f16 before the matrix multiply. Here the
//! codes themselves are multiplied, as f16 numbers made by bit operations, and
//! the scales are applied to the sums, once per group of K:
//!
//! - A code `q` in the four upper mantissa bits under the exponent of 2.0 is the
//!   f16 `2 + q / 8`, exactly, and less 3 it is `(q - 8) / 8`. With `p` the sum of
//!   `x * (q - 8) / 8` over a group and `s` the sum of `x`, the group adds
//!   `scale * sum(x * q) + min * s = 8 * scale * p + (min + 8 * scale) * s`.
//! - One shift and one mask put codes 0 and 4 of a word into the halves of a
//!   `u32`, another shift codes 1 and 5, and so on. So the codes stand in
//!   workgroup memory in an order of their own within a step. A step of 64 also
//!   interleaves its two loads of 32 codes vec4 by vec4, so that the threads of a
//!   subgroup write to different banks.
//!
//! The rows of `a` are rounded to f16 once, before the kernel, and put into the order
//! of the codes and of the tiles ([`rows_source`]), instead of once in every column of
//! tiles. That pass
//! also adds up `s`, and divides every group of a row by a power of two that leaves no
//! value above 1. So the sums `p` can be f16: 256 products of at most 1 stay in its
//! range, and the centered codes keep them small, which is what their rounding is
//! relative to. No value of `a` is too large for the kernel.
//!
//! The K loop is that of a tile with prefetch and one staging buffer: a step's
//! loads go to registers before the multiplies of an earlier step and to
//! workgroup memory after them. The codes come in bursts of one or more steps
//! ([`CoopTile::codes`]): a step of 64 is 32 bytes of each column, and columns are
//! kilobytes apart, so a longer burst asks global memory for longer runs. Slices
//! of K are whole groups and whole bursts.
// Measured on an RTX PRO 4500 Blackwell (22 December 2026), the products of the 52
// layers of Muse Glimmer 1.5: with `a` rounded in every tile and sums in f32 62.8 ms
// for 64 rows and 110.6 ms for 128, with `a` prepared 51.7 and 88.4, and with sums in
// f16 as well 48.4 and 76.6.

//!
//! # Rows in 8 bits
//!
//! With [`Rows::Eight`] the rows of `a` are whole numbers from -127 to 127, under a scale
//! for every group of a row that makes its largest value 127, and the matrices are of
//! 8-bit integers: a tensor core multiplies twice as many of those as of f16. The codes
//! need nothing but a mask to be bytes, the sums are exact, and all that is lost is the
//! rounding of `a`. WGSL has no such matrices, so `bytes.rs` changes the types in the
//! module that naga writes.

use super::loader::{LoaderKind, WeightKind, Q4_SCALES_BINDING};
use super::{CoopKey, CoopTile, EpilogueKind, COLUMN_TILE_MAP, GROUPED_TILE_MAP};
use std::fmt::Write as _;

/// The binding of the factors and sums of the rows, where the other kernels of a
/// product count overflows.
pub(super) const SUMS_BINDING: u32 = 4;

/// The numbers that the rows of `a` are rounded to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::engine) enum Rows {
    /// f16.
    Half,
    /// 8-bit whole numbers under a scale for each group of codes.
    Eight,
}

/// Codes a thread loads at once.
const LOAD: u32 = 32;

/// Values of `a` a thread stages at once.
const BLOCK: u32 = 16;

/// Vec4s of the 16x16 fragments in workgroup memory.
const FRAGMENT: u32 = 64;

/// The sizes the kernel of a tile is made of.
#[derive(Clone, Copy, Debug)]
struct Sizes {
    tile: CoopTile,
    /// The numbers of `a`, and so of the matrices.
    rows: Rows,
    /// Whether the codes of the weight stand in blocks.
    in_blocks: bool,
    /// 16x16 fragments of a subgroup's block, along M and along N.
    fragments: (u32, u32),
    /// Vec4s from one staged row to the next: 16 bytes more than a row holds, against
    /// bank conflicts. A cooperative load must be aligned to 16 bytes, its stride
    /// included.
    pitch: u32,
    /// Loads of codes a thread makes per step.
    loads: u32,
    /// Blocks of `a` in a step, and how many of them a thread stages at most.
    blocks: (u32, u32),
}

impl Sizes {
    fn of(tile: CoopTile, rows: Rows) -> Self {
        let threads = tile.threads();
        let blocks = tile.bm * (tile.bk / BLOCK);
        Self {
            tile,
            rows,
            in_blocks: false,
            fragments: (tile.wm / 16, tile.wn / 16),
            pitch: match rows {
                Rows::Half => tile.bk / 4 + 2,
                Rows::Eight => tile.bk / 16 + 1,
            },
            loads: tile.bn * (tile.bk / LOAD) / threads,
            blocks: (blocks, blocks.div_ceil(threads)),
        }
    }

    /// The bytes of a vec4 in workgroup memory: of f16, or of 32 bits, which hold 16
    /// staged values or four sums.
    fn vec4_bytes(self) -> u32 {
        match self.rows {
            Rows::Half => 8,
            Rows::Eight => 16,
        }
    }

    /// Vec4s of `cs`: every accumulator of the workgroup.
    fn accumulators(self) -> u32 {
        self.tile.warps() * self.fragments.0 * self.fragments.1 * FRAGMENT
    }
}

/// Workgroup memory in bytes: the staged `a` and codes, and the accumulators of a
/// group.
pub(super) fn workgroup_bytes(tile: CoopTile, rows: Rows) -> u32 {
    let sizes = Sizes::of(tile, rows);
    ((tile.bm + tile.bn) * sizes.pitch + sizes.accumulators()) * sizes.vec4_bytes()
}

/// What the pass that prepares rows writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::engine) enum Prepared {
    /// The rows as a kernel on matrices of these numbers takes them.
    For(Rows),
    /// The rows in 8 bits as the f32 that they stand for, each in its place, for any
    /// other kernel.
    InPlace,
}

/// The lines of `coop_rows.wgsl` that differ between what it writes.
fn rows_lines(prepared: Prepared) -> [(&'static str, &'static str); 4] {
    let in_127ths = "    let factor$q = max(most$q, vec4<f32>(1e-30)) / 127.0;
    let inverse$q = 127.0 / max(most$q, vec4<f32>(1e-30));";
    match prepared {
        // The scale is twice the power of two at or below the largest value. The bits of
        // a power of two and of its inverse add up to twice those of 1.
        Prepared::For(Rows::Half) => [
            ("%STORED%", "vec2<u32>"),
            (
                "%SCALE%",
                "    let bits$q = bitcast<vec4<u32>>(most$q);
    let exponent$q = clamp((bits$q >> vec4<u32>(23u)) + vec4<u32>(1u), vec4<u32>(27u), vec4<u32>(253u));
    let inverse$q = bitcast<vec4<f32>>((vec4<u32>(254u) - exponent$q) << vec4<u32>(23u));
    let factor$q = bitcast<vec4<f32>>(exponent$q << vec4<u32>(23u));",
            ),
            ("%ROUND%", "rw_rounded"),
            (
                "%STORE%",
                "        let at = li / 4u * 4u * RW_ROWS + $ru;
        let h = vec4<f32>(
            rw_part[at][li % 4u],
            rw_part[at + RW_ROWS][li % 4u],
            rw_part[at + 2u * RW_ROWS][li % 4u],
            rw_part[at + 3u * RW_ROWS][li % 4u],
        );
        let to = rw_place(row + $ru, first - first % 16u) / 4u + li % 4u;
        rw_rows[to] = vec2<u32>(pack2x16float(h.xy), pack2x16float(h.zw));",
            ),
        ],
        Prepared::InPlace => [
            ("%STORED%", "vec4<f32>"),
            ("%SCALE%", in_127ths),
            ("%ROUND%", "round"),
            (
                "%STORE%",
                "        rw_rows[((row + $ru) * k + first) / 4u] = v$r * factor$q[$c];",
            ),
        ],
        Prepared::For(Rows::Eight) => [
            ("%STORED%", "u32"),
            ("%SCALE%", in_127ths),
            ("%ROUND%", "round"),
            // A pair of threads has the 8 values of a word of codes. The first writes those
            // with an even place, the second the others, 4 words further on.
            (
                "%STORE%",
                "        let at = li / 2u * 2u * RW_ROWS + $ru;
        let odd = li % 2u;
        let h = vec2<f32>(rw_part[at][odd], rw_part[at][2u + odd]);
        let l = vec2<f32>(rw_part[at + RW_ROWS][odd], rw_part[at + RW_ROWS][2u + odd]);
        let to = rw_place(row + $ru, first - first % 32u) / 4u + li % 8u / 2u + 4u * odd;
        rw_rows[to] = pack4xI8(vec4<i32>(vec4<f32>(h, l)));",
            ),
        ],
    }
}

/// The WGSL of the pass that rounds the rows of `a` for a weight in groups of `group`
/// codes, 16 to 256, entry point `coop_rows`.
pub(in crate::engine) fn rows_source(group: u32, prepared: Prepared) -> String {
    let mut text = include_str!("../../shaders/coop_rows.wgsl").to_owned();
    for (name, line) in rows_lines(prepared) {
        text = text.replace(name, line);
    }
    // Only the two kernels on matrices read the values of the other threads.
    if matches!(prepared, Prepared::InPlace) {
        let kept: Vec<&str> = text.lines().filter(|l| !l.contains("rw_part")).collect();
        text = kept.join("\n");
    }
    let mut out = String::new();
    // The lines between `%FOR` and `%END` once for each row, or for each four of them.
    let mut lines = text.lines();
    while let Some(line) = lines.next() {
        let Some(what) = line.strip_prefix("%FOR ") else {
            out.push_str(line);
            out.push('\n');
            continue;
        };
        let block: Vec<&str> = lines.by_ref().take_while(|line| *line != "%END").collect();
        let block = block.join("\n") + "\n";
        let sets = ROWS_AT_ONCE / 4;
        for i in 0..if what == "ROW" { ROWS_AT_ONCE } else { sets } {
            let text = if what == "ROW" {
                let of = block.replace("$r", &i.to_string());
                let of = of.replace("$q", &(i / 4).to_string());
                of.replace("$c", &(i % 4).to_string())
            } else {
                (0..4).fold(block.replace("$q", &i.to_string()), |text, r| {
                    text.replace(&format!("${r}"), &(4 * i + r).to_string())
                })
            };
            out.push_str(&text);
        }
    }
    out.replace("%GROUP%", &group.to_string())
}

/// Rows that a workgroup of that pass takes.
pub(in crate::engine) const ROWS_AT_ONCE: u32 = 16;

/// The elements that the pass writes for `m` rows of `k` values in tiles of `tile` rows:
/// of the rounded rows, in words of 32 bits, and of their factors and sums.
pub(super) fn rows_len(
    (m, k): (usize, usize),
    tile: usize,
    group: usize,
    rows: Rows,
) -> (usize, usize) {
    let in_a_word = match rows {
        Rows::Half => 2,
        Rows::Eight => 4,
    };
    let sums = m.div_ceil(4) * (k / group) * 8;
    ((m.next_multiple_of(tile) * k).div_ceil(in_a_word), sums)
}

/// The codes along K that a slice of `tile` has a multiple of, against a weight in
/// groups of `group`: a whole group, or a burst when that is longer.
pub(super) fn slice_step(tile: CoopTile, group: u32) -> u32 {
    group.max(tile.bk * tile.codes)
}

/// Whether `tile` multiplies the codes of a weight in groups of `group` whose
/// rows along K hold `k` of them.
pub(super) fn runs(tile: CoopTile, group: u32, k: u32) -> bool {
    tile.codes > 0
        && group.is_multiple_of(tile.bk)
        && slice_step(tile, group).is_multiple_of(group)
        && k.is_multiple_of(slice_step(tile, group))
}

/// The loads of the codes of the step at `k0` into the registers of `set`.
fn load_codes(sizes: Sizes, set: u32, k0: &str) -> String {
    let (nt, per_row) = (sizes.tile.threads(), sizes.tile.bk / LOAD);
    // Column after column, or in blocks of 64 columns by 64 codes (`q4::to_blocks`).
    let place = if sizes.in_blocks {
        "gn / 64u * k * 64u + gk / 64u * 4096u + gn % 64u * 64u + gk % 64u"
    } else {
        "gn * k + gk"
    };
    let mut s = String::new();
    for i in 0..sizes.loads {
        let _ = write!(
            s,
            "      {{
        let idx = li + {off}u;
        let gn = n0 + idx / {per_row}u;
        let gk = {k0} + (idx % {per_row}u) * {LOAD}u;
        if (gn < n && gk < k) {{ q{set}_{i} = b[({place}) / {LOAD}u]; }}
      }}
",
            off = i * nt
        );
    }
    s
}

/// Writes the codes in the registers of `set` to the staged tile as f16, or as bytes:
/// those with an even place in their word, then the others.
fn store_codes(sizes: Sizes, set: u32) -> String {
    let (nt, per_row) = (sizes.tile.threads(), sizes.tile.bk / LOAD);
    let mut s = String::new();
    if sizes.rows == Rows::Eight {
        for i in 0..sizes.loads {
            let _ = write!(
                s,
                "      {{
        let idx = li + {off}u;
        let o = (idx / {per_row}u) * PITCH + (idx % {per_row}u) * 2u;
        sb[o] = q{set}_{i} & vec4<u32>(0x0F0F0F0Fu);
        sb[o + 1u] = (q{set}_{i} >> vec4<u32>(4u)) & vec4<u32>(0x0F0F0F0Fu);
      }}
",
                off = i * nt
            );
        }
        return s;
    }
    for i in 0..sizes.loads {
        let _ = write!(
            s,
            "      {{
        let idx = li + {off}u;
        let o = (idx / {per_row}u) * PITCH + idx % {per_row}u;
        let w = q{set}_{i};
",
            off = i * nt
        );
        for (j, shift) in [
            "<< vec4<u32>(6u)",
            "<< vec4<u32>(2u)",
            ">> vec4<u32>(2u)",
            ">> vec4<u32>(6u)",
        ]
        .iter()
        .enumerate()
        {
            let _ = write!(
                s,
                "        let w{j} = ((w {shift}) & vec4<u32>(0x03C003C0u)) | vec4<u32>(0x40004000u);
        sb[o + {}u] = halves(w{j}.xy) - vec4<f16>(3.0);
        sb[o + {}u] = halves(w{j}.zw) - vec4<f16>(3.0);
",
                2 * j as u32 * per_row,
                (2 * j as u32 + 1) * per_row
            );
        }
        s.push_str("      }\n");
    }
    s
}

/// The loads of the step of `a` at `k0`.
fn load_a(sizes: Sizes, k0: &str) -> String {
    let (nt, per_row) = (sizes.tile.threads(), sizes.tile.bk / BLOCK);
    let (blocks, most) = sizes.blocks;
    // The rows of a tile stand side by side for each step (see `coop_rows.wgsl`).
    let load = |i: u32| match sizes.rows {
        Rows::Half => format!(
            "let at = (m0 * k + ({k0}) * BM + idx * {BLOCK}u) / 8u;
          x{i}_0 = a[at];
          x{i}_1 = a[at + 1u];"
        ),
        Rows::Eight => format!("x{i}_0 = a[(m0 * k + ({k0}) * BM) / 16u + idx];"),
    };
    let mut s = String::new();
    for i in 0..most {
        let _ = write!(
            s,
            "      {{
        let idx = li + {off}u;
        let gr = m0 + idx / {per_row}u;
        let gk = {k0} + (idx % {per_row}u) * {BLOCK}u;
        if (idx < {blocks}u && gr < m && gk < k) {{
          {load}
        }}
      }}
",
            off = i * nt,
            load = load(i),
        );
    }
    s
}

/// Writes the registers of `a` to the staged tile, in the order of the codes.
fn store_a(sizes: Sizes) -> String {
    let (nt, per_row) = (sizes.tile.threads(), sizes.tile.bk / BLOCK);
    let (blocks, most) = sizes.blocks;
    let codes = sizes.tile.bk / LOAD;
    let mut s = String::new();
    if sizes.rows == Rows::Eight {
        for i in 0..most {
            let _ = write!(
                s,
                "      if (li + {off}u < {blocks}u) {{
        let idx = li + {off}u;
        sa[(idx / {per_row}u) * PITCH + idx % {per_row}u] = x{i}_0;
      }}
",
                off = i * nt,
            );
        }
        return s;
    }
    for i in 0..most {
        let _ = write!(
            s,
            "      if (li + {off}u < {blocks}u) {{
        let idx = li + {off}u;
        let q = idx % {per_row}u;
        let o = (idx / {per_row}u) * PITCH + (q % 2u) * {codes}u + q / 2u;
        sa[o] = halves(x{i}_0.xy);
        sa[o + {y}u] = halves(x{i}_0.zw);
        sa[o + {z}u] = halves(x{i}_1.xy);
        sa[o + {w}u] = halves(x{i}_1.zw);
      }}
",
            off = i * nt,
            y = 2 * codes,
            z = 4 * codes,
            w = 6 * codes,
        );
    }
    s
}

/// The multiplies of the staged step.
fn multiply(sizes: Sizes) -> String {
    let (ti, tj) = sizes.fragments;
    // Along K a matrix of f16 has 16 values, 4 vec4s, and one of bytes 32, 2 vec4s.
    let (wide, vec4s) = match sizes.rows {
        Rows::Half => (16, 4),
        Rows::Eight => (32, 2),
    };
    let mut s = String::new();
    for kk in 0..sizes.tile.bk / wide {
        s.push_str("    {\n");
        for i in 0..ti {
            let _ = writeln!(
                s,
                "      let fa{i} = coopLoadT<coop_mat16x16<f16, A>>(&sa[(wr + {}u) * PITCH + {}u], PITCH);",
                i * 16,
                kk * vec4s
            );
        }
        for j in 0..tj {
            let _ = writeln!(
                s,
                "      let fb{j} = coopLoad<coop_mat16x16<f16, B>>(&sb[(wc + {}u) * PITCH + {}u], PITCH);",
                j * 16,
                kk * vec4s
            );
        }
        for i in 0..ti {
            for j in 0..tj {
                let _ = writeln!(
                    s,
                    "      acc{i}_{j} = coopMultiplyAdd(fa{i}, fb{j}, acc{i}_{j});"
                );
            }
        }
        s.push_str("    }\n");
    }
    s
}

/// The end of a group before its barrier: the accumulators to `cs`, column after
/// column, and back to zero.
fn end_group(sizes: Sizes) -> String {
    let (ti, tj) = sizes.fragments;
    let mut s = String::new();
    for i in 0..ti {
        for j in 0..tj {
            let _ = write!(
                s,
                "    coopStore(acc{i}_{j}, &cs[warp * {}u + {}u], 4u);
    acc{i}_{j} = zero;
",
                ti * tj * FRAGMENT,
                (i * tj + j) * FRAGMENT
            );
        }
    }
    s
}

/// The end of a group after its barrier: each thread scales the sums of its half
/// columns.
fn scale_group(sizes: Sizes) -> String {
    let (ti, tj) = sizes.fragments;
    // The f16 matrices hold `(q - 8) / 8` for a code `q`, those of bytes `q` itself.
    let (by_code, by_sum) = match sizes.rows {
        Rows::Half => ("8.0 * sm.x", "sm.y + by_code"),
        Rows::Eight => ("sm.x", "sm.y"),
    };
    let sums = |at: String| match sizes.rows {
        Rows::Half => format!("vec4<f32>(cs[{at}])"),
        Rows::Eight => format!("vec4<f32>(bitcast<vec4<i32>>(cs[{at}]))"),
    };
    let mut s = String::new();
    for j in 0..tj {
        let _ = write!(
            s,
            "    {{
      let sm = unpack2x16float(scale{j});
      let by_code = {by_code};
      let by_sum = {by_sum};
"
        );
        for i in 0..ti {
            for h in 0..2 {
                let at = format!(
                    "warp * {}u + {}u + col * 4u + part * 2u",
                    ti * tj * FRAGMENT,
                    (i * tj + j) * FRAGMENT + h,
                );
                let _ = writeln!(
                    s,
                    "      o{i}_{j}_{h} += (by_code * f{i}_{h}) * {} + by_sum * s{i}_{h};",
                    sums(at)
                );
            }
        }
        s.push_str("    }\n");
    }
    s
}

/// The loads for the group at `kg + first`: the scale of each column of a thread, and
/// the factors and sums of its rows.
fn load_scales(sizes: Sizes, first: u32) -> String {
    let (ti, tj) = sizes.fragments;
    let mut s = format!("    let group{first} = (kg + {first}u) >> q4_lg;\n");
    for j in 0..tj {
        let _ = writeln!(
            s,
            "    if (gn{j} < n) {{ scale{j} = b_scales[q4_scales + gn{j} * q4_groups + group{first}]; }}"
        );
    }
    for i in 0..ti {
        for h in 0..2 {
            let _ = write!(
                s,
                "    {{
      let gr = m0 + wr + {}u + part * 8u;
      if (gr < m) {{
        let at = 2u * ((gr / 4u) * q4_groups + group{first});
        f{i}_{h} = a_sums[at];
        s{i}_{h} = a_sums[at + 1u];
      }}
    }}
",
                i * 16 + h * 4
            );
        }
    }
    s
}

/// The K loop over the slice in rounds of `round` steps, each of whole groups of
/// `steps` steps and whole bursts of codes.
fn group_loop(sizes: Sizes, steps: u32) -> String {
    let (bk, burst) = (sizes.tile.bk, sizes.tile.codes);
    let round = steps.max(burst);
    let codes_at = |k0: &str, first: u32| -> String {
        (0..burst)
            .map(|set| load_codes(sizes, set, &format!("{k0} + {}u", (first + set) * bk)))
            .collect()
    };
    let mut s = format!(
        "  if (steps > 0u) {{
    {{
{}{}    }}
    {{
{}{}    }}
  }}
  workgroupBarrier();
  for (var g = 0u; g < steps / {round}u; g++) {{
    let kg = kb + g * {}u;
    let done = g * {round}u;
",
        load_a(sizes, "kb"),
        codes_at("kb", 0),
        store_a(sizes),
        store_codes(sizes, 0),
        round * bk
    );
    for step in 0..round {
        let next = step + 1;
        let ends_group = next % steps == 0;
        if step % steps == 0 {
            s.push_str(&load_scales(sizes, step * bk));
        }
        let _ = writeln!(s, "    if (done + {next}u < steps) {{");
        // The registers of the codes are free once the last step of a burst is in
        // workgroup memory.
        if next % burst == 0 {
            s.push_str(&codes_at("kg", next));
        }
        s.push_str(&load_a(sizes, &format!("kg + {}u", next * bk)));
        s.push_str("    }\n");
        s.push_str(&multiply(sizes));
        if ends_group {
            s.push_str(&end_group(sizes));
        }
        s.push_str("    workgroupBarrier();\n");
        if ends_group {
            s.push_str(&scale_group(sizes));
        }
        let _ = write!(
            s,
            "    if (done + {next}u < steps) {{\n{a}{codes}    }}
    workgroupBarrier();
",
            a = store_a(sizes),
            codes = store_codes(sizes, next % burst),
        );
    }
    s.push_str("  }\n");
    s
}

/// The registers a thread keeps over the loop.
fn declarations(sizes: Sizes) -> String {
    let (ti, tj) = sizes.fragments;
    let mut s = String::new();
    for set in 0..sizes.tile.codes {
        for i in 0..sizes.loads {
            let _ = writeln!(s, "  var q{set}_{i} = vec4<u32>();");
        }
    }
    for i in 0..sizes.blocks.1 {
        let _ = writeln!(s, "  var x{i}_0 = vec4<u32>();");
        if sizes.rows == Rows::Half {
            let _ = writeln!(s, "  var x{i}_1 = vec4<u32>();");
        }
    }
    for i in 0..ti {
        for h in 0..2 {
            let _ = writeln!(
                s,
                "  var f{i}_{h} = vec4<f32>();\n  var s{i}_{h} = vec4<f32>();"
            );
        }
    }
    for j in 0..tj {
        let _ = write!(
            s,
            "  let gn{j} = n0 + wc + {}u + col;\n  var scale{j} = 0u;\n",
            j * 16
        );
        for i in 0..ti {
            for h in 0..2 {
                let _ = writeln!(s, "  var o{i}_{j}_{h} = vec4<f32>();");
            }
            let _ = writeln!(s, "  var acc{i}_{j} = zero;");
        }
    }
    s
}

/// `c = alpha * o + beta * c` for the elements of a thread that are inside the
/// matrix.
fn write_out(sizes: Sizes) -> String {
    let (ti, tj) = sizes.fragments;
    let mut s = String::new();
    for i in 0..ti {
        for j in 0..tj {
            for h in 0..2 {
                let _ = write!(
                    s,
                    "  for (var e = 0u; e < 4u; e++) {{
    let r = m0 + wr + {}u + part * 8u + e;
    if (r < m && gn{j} < n) {{
      let at = base + r * n + gn{j};
      var v = alpha * o{i}_{j}_{h}[e];
      if (beta != 0.0) {{ v += beta * c[at]; }}
      c[at] = v;
    }}
  }}
",
                    i * 16 + h * 4
                );
            }
        }
    }
    s
}

/// The WGSL of the kernel for `key`, whose weight is in groups of `1 << lg`
/// codes, entry point `matmul_coop`, with the parameters of the plain kernel. Its `a`
/// is what [`rows_source`] writes.
/// With `int16` the bits of the codes become f16 through 16-bit integers, else
/// through `unpack2x16float`, which gives the same values.
///
/// With [`Rows::Eight`] the text names f16 matrices and loads them from `u32`s:
/// `bytes.rs` gives them the types they stand for.
pub(super) fn source(key: CoopKey, (lg, rows): (u32, Rows), int16: bool) -> String {
    debug_assert!(key.transposed_b && key.a_vec4);
    debug_assert_eq!(key.loader, LoaderKind::Plain);
    debug_assert_eq!(key.epilogue, EpilogueKind::AlphaBeta);
    let t = key.tile;
    let sizes = Sizes {
        in_blocks: matches!(key.weight, WeightKind::Q4Codes { blocks: true, .. }),
        ..Sizes::of(t, rows)
    };
    let steps = (1 << lg) / t.bk;
    let raster = super::raster_group();
    let (group_const, tile_map) = if key.grouped && raster > 1 {
        (format!("const GROUP: u32 = {raster}u;\n"), GROUPED_TILE_MAP)
    } else {
        (String::new(), COLUMN_TILE_MAP)
    };
    let int16 = int16 && rows == Rows::Half;
    let enable = if int16 { "enable wgpu_int16;\n" } else { "" };
    let halves = match (rows, int16) {
        (Rows::Eight, _) => String::new(),
        (Rows::Half, true) => {
            halves("bitcast<vec4<f16>>(vec4<u16>(vec4<u32>(w.x, w.x >> 16u, w.y, w.y >> 16u)))")
        }
        (Rows::Half, false) => {
            halves("vec4<f16>(vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)))")
        }
    };
    let (staged, sums) = match rows {
        Rows::Half => ("f16", "f16"),
        Rows::Eight => ("u32", "f32"),
    };
    format!(
        "enable f16;
{enable}enable wgpu_cooperative_matrix;

@group(0) @binding(0) var<storage, read> a: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: array<vec4<u32>, 2>;
@group(0) @binding({SUMS_BINDING}) var<storage, read> a_sums: array<vec4<f32>>;
@group(0) @binding({Q4_SCALES_BINDING}) var<storage, read> b_scales: array<u32>;

const BM: u32 = {bm}u;
const BN: u32 = {bn}u;
const BK: u32 = {bk}u;
const PITCH: u32 = {pitch}u;
{group_const}
var<workgroup> sa: array<vec4<{staged}>, {sa_len}>;
var<workgroup> sb: array<vec4<{staged}>, {sb_len}>;
var<workgroup> cs: array<vec4<{sums}>, {cs_len}>;
{halves}
@compute @workgroup_size({nt})
fn matmul_coop(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
  let m = params[0].x;
  let k = params[0].y;
  let n = params[0].z;
  let alpha = bitcast<f32>(params[1].x);
  let beta = bitcast<f32>(params[1].y);
  let warp = li / 32u;
  let lane = li % 32u;
  let wr = (warp / {warps_n}u) * {wm}u;
  let wc = (warp % {warps_n}u) * {wn}u;
{tile_map}  // This workgroup's slice of K, [kb, ke), in whole groups of codes, and where
  // its sums go.
  let kb = wg.z * params[0].w;
  let ke = min(k, kb + params[0].w);
  let steps = select(0u, (ke - kb) / BK, kb < ke);
  let base = wg.z * m * n;
  let q4_lg = params[1].z;
  let q4_groups = k >> q4_lg;
  let q4_scales = ((k * n) >> q4_lg) << (q4_lg - 3u);
  // A thread scales and writes half a column, 8 rows, of each fragment.
  let col = lane % 16u;
  let part = lane / 16u;
  for (var i = li; i < {FRAGMENT}u; i += {nt}u) {{ cs[i] = vec4<{sums}>(); }}
  workgroupBarrier();
  let zero = coopLoad<coop_mat16x16<f16, C>>(&cs[0], 4u);
{declarations}{group_loop}{write_out}}}
",
        bm = t.bm,
        bn = t.bn,
        bk = t.bk,
        pitch = sizes.pitch,
        sa_len = t.bm * sizes.pitch,
        sb_len = t.bn * sizes.pitch,
        cs_len = sizes.accumulators(),
        nt = t.threads(),
        warps_n = t.bn / t.wn,
        wm = t.wm,
        wn = t.wn,
        declarations = declarations(sizes),
        group_loop = group_loop(sizes, steps),
        write_out = write_out(sizes),
    )
}

/// The function that makes four f16 of the bits in two `u32`s by `expression`.
fn halves(expression: &str) -> String {
    format!(
        "
// The four f16 whose bits are the halves of `w`.
fn halves(w: vec2<u32>) -> vec4<f16> {{
  return {expression};
}}
"
    )
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::super::{coop_key, immediate_source};
    use super::*;

    const ROWS: [Rows; 2] = [Rows::Half, Rows::Eight];

    fn key(tile: CoopTile, group: u32, n: u32) -> CoopKey {
        let q4 = (WeightKind::Q4 { words: 1 }, group, Rows::Half, n == 512);
        coop_key(tile, q4, (true, LoaderKind::Plain), (6656, n))
    }

    fn validate(src: &str, what: &str, more: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(module) => module,
            Err(e) => panic!("{what}: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let capabilities = naga::valid::Capabilities::COOPERATIVE_MATRIX
            | naga::valid::Capabilities::SHADER_FLOAT16
            | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
            | more;
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!("{what}: WGSL validation error:\n{}", e.emit_to_string(src));
        }
    }

    #[test]
    fn the_pass_that_prepares_the_rows_is_valid_for_every_group() {
        let every = [
            Prepared::For(Rows::Half),
            Prepared::For(Rows::Eight),
            Prepared::InPlace,
        ];
        for (group, prepared) in [16, 32, 64, 128, 256]
            .iter()
            .flat_map(|&group| every.map(|prepared| (group, prepared)))
        {
            let src = rows_source(group, prepared);
            for left in ["%FOR", "%END", "%S", "%R", "$"] {
                assert!(!src.contains(left), "{src}");
            }
            if group == 16 && matches!(prepared, Prepared::InPlace) {
                assert!(
                    src.contains("const EIGHT: u32 = min(THREADS, 8u);"),
                    "{src}"
                );
            }
            validate(&src, "rows", naga::valid::Capabilities::empty());
            validate(
                &crate::engine::immediate_params(&src),
                "rows with immediates",
                naga::valid::Capabilities::IMMEDIATES,
            );
        }
        let len = |rows| rows_len((5, 512), 16, 256, rows);
        assert_eq!(len(Rows::Half), (16 * 256, 2 * 2 * 8));
        assert_eq!(len(Rows::Eight), (16 * 128, 2 * 2 * 8));
    }

    #[test]
    fn every_code_tile_makes_a_valid_kernel() {
        let int16 = naga::valid::Capabilities::SHADER_INT16;
        for tile in CoopTile::CODES {
            assert!(runs(tile, 256, 6656), "{}", tile.name());
            // Few and many columns, for both walks of the grid.
            for n in [512, 202_048] {
                let key = key(tile, 256, n);
                let (rows, blocks) = (Rows::Half, n == 512);
                let kind = WeightKind::Q4Codes {
                    lg: 8,
                    rows,
                    blocks,
                };
                assert_eq!(key.weight, kind);
                let src = source(key, (8, rows), true);
                validate(&src, &tile.name(), int16);
                validate(
                    &immediate_source(&src),
                    &tile.name(),
                    int16 | naga::valid::Capabilities::IMMEDIATES,
                );
                for rows in ROWS {
                    let src = source(key, (8, rows), false);
                    validate(&src, &tile.name(), naga::valid::Capabilities::empty());
                }
            }
        }
    }

    /// A cooperative load or store from an address that is not a multiple of 16
    /// bytes reads or writes the one below it, and the driver packs the arrays of
    /// workgroup memory one after another.
    #[test]
    fn cooperative_loads_and_every_array_are_aligned_to_16_bytes() {
        for (tile, rows) in CoopTile::CODES
            .iter()
            .flat_map(|&tile| ROWS.map(|rows| (tile, rows)))
        {
            let sizes = Sizes::of(tile, rows);
            let pitch = sizes.pitch * sizes.vec4_bytes();
            assert!(pitch.is_multiple_of(16), "{}", tile.name());
            assert!(tile.bm.is_multiple_of(4), "{}", tile.name());
            // Threads have whole loads, and the blocks of `a` have a thread each.
            assert_eq!(
                sizes.loads * tile.threads() * LOAD,
                tile.bn * tile.bk,
                "{}",
                tile.name()
            );
            assert!(workgroup_bytes(tile, rows) <= 48 * 1024, "{}", tile.name());
            if rows == Rows::Eight {
                // Every vec4 is 16 bytes.
                continue;
            }
            assert!((sizes.blocks.0 * 4).is_multiple_of(16), "{}", tile.name());
            let src = source(key(tile, 256, 512), (8, rows), true);
            let vec4s = |line: &str| -> u32 {
                let at = line.rfind(" + ").map_or(0, |i| i + 3);
                line[at..]
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect::<String>()
                    .parse()
                    .unwrap_or_else(|_| panic!("{line}"))
            };
            for line in src.lines().filter(|l| l.contains("coopLoad")) {
                if let Some(at) = line.find("&s").map(|i| &line[i..]) {
                    let first = at.split(']').next().unwrap_or_default();
                    assert!(vec4s(first).is_multiple_of(2), "{line}");
                }
            }
        }
    }

    #[test]
    fn a_tile_runs_on_whole_groups_and_whole_bursts() {
        let tile = |name: &str| CoopTile::by_name(name).unwrap_or_else(|| panic!("{name}"));
        let (c1, c8) = (tile("16x64/w16x16/k64/c1"), tile("16x64/w16x16/k64/c8"));
        assert!([64, 128, 256].iter().all(|&g| runs(c1, g, 6656)));
        assert_eq!((slice_step(c1, 256), slice_step(c8, 256)), (256, 512));
        // K of Muse Glimmer 1.5's products: 13, 8 and 39 bursts of 512 codes.
        assert!([6656, 4096, 19_968].iter().all(|&k| runs(c8, 256, k)));
        assert!(!runs(c8, 256, 6656 + 256));
        // 32 codes under a scale are half a step, and K = 6720 is not whole groups.
        assert!(!runs(c1, 32, 6656));
        assert!(!runs(c1, 256, 6720));
        // The tiles that decode the weights are not for this kernel.
        assert!(!runs(tile("16x64/w16x16/k64/pf"), 256, 6656));
    }

    #[test]
    fn inputs_round_by_bits_as_a_conversion_to_f16_does() {
        // `rounded` of the kernel, on values with ties, carries and both signs.
        let mut bits = 0x3F80_0000u32;
        for _ in 0..4000 {
            bits = bits.wrapping_mul(0x0019_660D).wrapping_add(0x3C6E_F35F);
            // Exponents of the normal range of f16.
            let v = f32::from_bits((bits & 0x807F_FFFF) | ((113 + (bits >> 23) % 29) << 23));
            for v in [v, f32::from_bits((v.to_bits() & 0xFFFF_E000) | 0x1000)] {
                let v = v.clamp(-65504.0, 65504.0);
                let b = v.to_bits();
                let rounded = f32::from_bits((b + 0xFFF + ((b >> 13) & 1)) & 0xFFFF_E000);
                assert_eq!(rounded, half::f16::from_f32(v).to_f32(), "{v}");
            }
        }
    }

    #[test]
    fn a_code_becomes_an_exact_f16_by_bits_alone() {
        // What `store_codes` does to a word, and the values its halves stand for.
        for word in [0x7654_3210u32, 0xFEDC_BA98, 0x0F0F_F0F0] {
            for (j, shifted) in [word << 6, word << 2, word >> 2, word >> 6]
                .into_iter()
                .enumerate()
            {
                let bits = (shifted & 0x03C0_03C0) | 0x4000_4000;
                for (half, nibble) in [(bits & 0xFFFF, j), (bits >> 16, j + 4)] {
                    let code = (word >> (4 * nibble)) & 15;
                    let value = half::f16::from_bits(half as u16).to_f32();
                    assert_eq!(value, 2.0 + code as f32 / 8.0, "{word:x} code {nibble}");
                }
            }
        }
    }
}
