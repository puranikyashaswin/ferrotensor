//! The cooperative kernels on a device without cooperative matrices, for tests.
//!
//! [`emulated`] rewrites the text of a generated kernel: the 16x16 loads,
//! multiply-adds and stores become loops that the first thread of each group of
//! 32 runs over the same memory. Everything else is the kernel's own:
//! the loads from global memory, the decoding, the staging offsets, the K loop
//! with its barriers, the split of K and the epilogue. So a software adapter
//! checks all of it but the hardware's matrix instructions.

use super::{device_supports, Coop, Frag};
use crate::WgpuContext;
use std::collections::HashMap;

/// A fragment `coopLoad` or `coopStore` names: the array, whether it holds vec4s and
/// whether those are of bytes, the offset of its first element, the stride, and whether
/// rows (the names with a `T`) or columns follow each other in memory. Offset and
/// stride count the elements of the array, as in SPIR-V.
struct Fragment<'a> {
    array: &'a str,
    vec4s: bool,
    bytes: bool,
    first: &'a str,
    stride: &'a str,
    row_major: bool,
}

impl<'a> Fragment<'a> {
    /// The fragment at `array[first]` (`at`, without the closing bracket) in
    /// kernel `src`.
    fn at(src: &str, at: &'a str, stride: &'a str, row_major: bool) -> Self {
        let (array, first) = at.split_once('[').unwrap_or_else(|| panic!("{at}"));
        Self {
            array,
            bytes: src.contains(&format!("var<workgroup> {array}: array<vec4<u32>")),
            vec4s: ["workgroup", "storage, read"]
                .iter()
                .any(|space| src.contains(&format!("var<{space}> {array}: array<vec4<"))),
            first,
            stride,
            row_major,
        }
    }

    /// The element at `(row, column)`.
    fn element(&self, row: &str, column: &str) -> String {
        let (major, minor) = if self.row_major {
            (row, column)
        } else {
            (column, row)
        };
        let line = format!("{}[{} + {major} * {}", self.array, self.first, self.stride);
        if self.bytes {
            // The sign of a byte is the sign of the word whose highest byte it is.
            format!(
                "(bitcast<i32>({line} + {minor} / 16u][{minor} / 4u % 4u] << (24u - {minor} % 4u * 8u)) >> 24u)"
            )
        } else if self.vec4s {
            format!("{line} + {minor} / 4u][{minor} % 4u]")
        } else {
            format!("{line} + {minor}]")
        }
    }
}

/// The text between `open` and `close` in `line`.
fn between<'a>(line: &'a str, open: &str, close: &str) -> &'a str {
    let from = line
        .find(open)
        .unwrap_or_else(|| panic!("no {open:?} in {line:?}"))
        + open.len();
    let len = line[from..]
        .rfind(close)
        .unwrap_or_else(|| panic!("no {close:?} in {line:?}"));
    &line[from..from + len]
}

/// `src`, a kernel of [`Frag::Sixteen`], without cooperative matrices. One that loads
/// them from `u32`s stands for matrices of bytes, 32 wide along K, with sums in `i32`
/// (see `bytes.rs`).
pub(super) fn emulated(src: &str) -> String {
    let bytes = src.contains("var<workgroup> sa: array<vec4<u32>");
    let (number, wide) = if bytes { ("i32", 32) } else { ("f32", 16) };
    let mut fragments: HashMap<&str, Fragment<'_>> = HashMap::new();
    let mut out = String::with_capacity(src.len() * 2);
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed == "enable wgpu_cooperative_matrix;" {
            continue;
        }
        if trimmed.starts_with("var acc") && trimmed.contains("coopLoadT<") {
            // The accumulators start as the zeros of `cs`.
            let name = between(trimmed, "var ", " = coopLoadT");
            out.push_str(&format!("  var {name} = array<f32, 256>();\n"));
        } else if trimmed.starts_with("let zero = coopLoad<") {
            out.push_str(&format!("  var zero = array<{number}, 256>();\n"));
        } else if trimmed.starts_with("let fa") || trimmed.starts_with("let fb") {
            let name = between(trimmed, "let ", " = coopLoad");
            let fragment = Fragment::at(
                src,
                between(trimmed, "(&", "], "),
                between(trimmed, "], ", ");"),
                trimmed.contains("coopLoadT<"),
            );
            fragments.insert(name, fragment);
        } else if trimmed.contains("coopMultiplyAdd(") {
            let acc = trimmed.split(' ').next().unwrap_or_default();
            let mut names = between(trimmed, "coopMultiplyAdd(", ")").split(", ");
            let mut next = || &fragments[names.next().unwrap_or_default()];
            let (a, b) = (next(), next());
            out.push_str(&format!(
                "      if (li % 32u == 0u) {{
        for (var er = 0u; er < 16u; er++) {{
          for (var ec = 0u; ec < 16u; ec++) {{
            var sum = {acc}[er * 16u + ec];
            for (var ek = 0u; ek < {wide}u; ek++) {{ sum += {number}({}) * {number}({}); }}
            {acc}[er * 16u + ec] = sum;
          }}
        }}
      }}\n",
                a.element("er", "ek"),
                b.element("ek", "ec"),
            ));
        } else if trimmed.starts_with("coopStore(") || trimmed.starts_with("coopStoreT(") {
            let acc = between(trimmed, "(", ", &");
            let at = between(trimmed, "&", "], ");
            let rows = trimmed.starts_with("coopStoreT(");
            let to = Fragment::at(src, at, between(trimmed, "], ", ");"), rows);
            let sum = format!("{acc}[er * 16u + ec]");
            let sum = if bytes {
                format!("bitcast<f32>({sum})")
            } else {
                sum
            };
            out.push_str(&format!(
                "    if (li % 32u == 0u) {{
      for (var er = 0u; er < 16u; er++) {{
        for (var ec = 0u; ec < 16u; ec++) {{ {} = {sum}; }}
      }}
    }}\n",
                to.element("er", "ec"),
            ));
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    // Sums in f16 are the hardware's; here they stay as they are, so that nothing hides
    // what else a kernel rounds.
    let out = out
        .replace("cs: array<vec4<f16>,", "cs: array<vec4<f32>,")
        .replace("cs[i] = vec4<f16>();", "cs[i] = vec4<f32>();");
    // The entry point keeps its name, `matmul_coop`.
    for left in ["coop_mat", "coopLoad", "coopStore", "coopMultiplyAdd"] {
        assert!(!out.contains(left), "{left} is left in the kernel");
    }
    out
}

impl Coop {
    /// The kernels for `ctx` with emulated fragments, when it has f16 in
    /// shaders and no cooperative matrices of its own.
    #[cfg(test)]
    pub(in crate::engine) fn emulating(ctx: &WgpuContext) -> Option<Self> {
        Self::emulating_with(ctx, Frag::Sixteen, Some(true))
    }

    /// Like [`emulating`](Self::emulating), selecting the hardware fragment
    /// geometry and explicit `FERROTENSOR_COOP_QUANT` override (`None` = unset).
    pub(in crate::engine) fn emulating_with(
        ctx: &WgpuContext,
        frag: Frag,
        quant_env: Option<bool>,
    ) -> Option<Self> {
        if !ctx.profile().has_f16 || device_supports(ctx).is_some() {
            return None;
        }
        let mut coop = Self::with(ctx, 160, frag, false, None);
        coop.emulated = true;
        coop.quant_env = quant_env;
        coop.quant = std::sync::atomic::AtomicBool::new(quant_env.unwrap_or(false));
        // The attention kernels have no emulation.
        coop.flash = None;
        coop.f16_sums = frag == Frag::Sixteen;
        coop.bytes = frag == Frag::Sixteen;
        // The plans of a discrete GPU are the ones to check.
        coop.tuned = true;
        Some(coop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{ComputeEngine, CoopConfig, CoopTile, Epilogue};
    use crate::q4::{self, Q4Group};
    use crate::{UnifiedTensor, WgpuContext};

    /// Deterministic values in [-1, 1) from `seed`.
    fn values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6_364_136_223_846_793_005) | 1;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn half(v: f32) -> f64 {
        f64::from(half::f16::from_f32(v).to_f32())
    }

    /// The product of `a[m, k]` and `w[k, n]`, both rounded to f16, in f64: what
    /// the kernel computes up to the rounding of its f32 sums.
    fn reference(a: &[f32], w: &[f32], (m, k, n): (usize, usize, usize)) -> Vec<f64> {
        let a: Vec<f64> = a.iter().map(|&v| half(v)).collect();
        let w: Vec<f64> = w.iter().map(|&v| half(v)).collect();
        let mut out = vec![0.0; m * n];
        for (row, out) in a.chunks(k).zip(out.chunks_mut(n)) {
            for (x, w) in row.iter().zip(w.chunks(n)) {
                for (o, w) in out.iter_mut().zip(w) {
                    *o += x * w;
                }
            }
        }
        out
    }

    fn engine() -> Option<(WgpuContext, ComputeEngine)> {
        let ctx = pollster::block_on(WgpuContext::new());
        let mut engine = ComputeEngine::new(&ctx);
        let Some(coop) = Coop::emulating(&ctx) else {
            eprintln!(
                "skipped: {} has cooperative matrices, or no f16",
                ctx.adapter_info()
            );
            return None;
        };
        engine.coop = Some(coop);
        Some((ctx, engine))
    }

    /// The largest |got - want| over the largest |want|.
    fn error(got: &[f32], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        let peak = want.iter().fold(1e-12f64, |m, v| m.max(v.abs()));
        got.iter()
            .zip(want)
            .map(|(g, w)| (f64::from(*g) - w).abs())
            .fold(0.0, f64::max)
            / peak
    }

    fn values_of_a_weight(n: usize, seed: u64) -> Vec<f32> {
        values(n, seed).iter().map(|v| v * 0.1 + 0.02).collect()
    }

    /// A 4-bit weight `[k, n]` in groups of `size`: the tensor and its decoded
    /// values.
    fn weight(
        ctx: &WgpuContext,
        (k, n): (usize, usize),
        size: usize,
        seed: u64,
    ) -> (UnifiedTensor, Vec<f32>) {
        let group = Q4Group::new(size).expect("a group size");
        let w = values_of_a_weight(k * n, seed);
        let words = q4::quantize(&w, k, n, group).expect("finite weights");
        let decoded = q4::dequantize(&words, k, n, group);
        let tensor =
            UnifiedTensor::from_q4_words(ctx, &words, [k, n], group).expect("packed weights");
        (tensor, decoded)
    }

    /// The product of `a[m, k]` rounded to f16 and `w[k, n]` as it is, in f64:
    /// what the kernel that multiplies codes computes up to its f32 sums.
    fn reference_of_codes(a: &[f32], w: &[f32], (m, k, n): (usize, usize, usize)) -> Vec<f64> {
        let mut out = vec![0.0; m * n];
        for (row, out) in a.chunks(k).zip(out.chunks_mut(n)) {
            for (x, w) in row.iter().zip(w.chunks(n)) {
                for (o, w) in out.iter_mut().zip(w) {
                    *o += half(*x) * f64::from(*w);
                }
            }
        }
        out
    }

    /// Values `[m, k]` in [-1, 1) that no two ways to compute their 8-bit form in f32 round
    /// apart, and what they are rounded to in groups of `size`.
    fn values_for_8_bits((m, k): (usize, usize), size: usize, seed: u64) -> (Vec<f32>, Vec<f64>) {
        let mut a = values(m * k, seed);
        let mut rounded = vec![0.0; m * k];
        for (group, rounded) in a.chunks_mut(size).zip(rounded.chunks_mut(size)) {
            // Its largest magnitude, below 1, is that of the first value.
            group[0] = group[0].signum() * (0.5 + 0.49 * group[0].abs());
            let most = group[0].abs();
            for (x, r) in group.iter_mut().zip(rounded).skip(1) {
                let whole = (*x * 126.0).round();
                *r = f64::from(whole) * f64::from(most) / 127.0;
                *x = (whole + 0.4 * (*x * 9999.0).fract()) * most / 127.0;
            }
        }
        for (group, rounded) in a.chunks(size).zip(rounded.chunks_mut(size)) {
            rounded[0] = f64::from(group[0]);
        }
        (a, rounded)
    }

    /// The product of `a[m, k]` and `w[k, n]` as they are, in f64.
    fn exact(a: &[f64], w: &[f32], (m, k, n): (usize, usize, usize)) -> Vec<f64> {
        let mut out = vec![0.0; m * n];
        for (row, out) in a.chunks(k).zip(out.chunks_mut(n)) {
            for (x, w) in row.iter().zip(w.chunks(n)) {
                for (o, w) in out.iter_mut().zip(w) {
                    *o += x * f64::from(*w);
                }
            }
        }
        out
    }

    /// What the f32 sums may add to the f16-rounded product. A second rounding
    /// of a weight or of an input, or one towards zero, moves it by over 1e-4.
    const TOLERANCE: f64 = 1e-5;

    /// Runs `a @ w` on every tile that fits, with K whole and split, and returns
    /// how many configurations ran and the largest error.
    fn every_tile(
        (ctx, engine): (&WgpuContext, &ComputeEngine),
        transposed_b: bool,
        [a, w]: [&UnifiedTensor; 2],
        want: &[f64],
    ) -> (usize, f64) {
        let (m, n) = (a.shape[0], w.shape[usize::from(!transposed_b)]);
        let (mut ran, mut worst) = (0, 0f64);
        for tile in CoopTile::every() {
            for split in [1, 3] {
                let out = UnifiedTensor::zeros(ctx, &[m, n]);
                let config = engine.matmul_coop_config_into(
                    ctx,
                    transposed_b,
                    [a, w, &out],
                    Some(CoopConfig { tile, split }),
                    Epilogue::STORE,
                );
                // A tile past the device's workgroup memory.
                let Ok(config) = config else { continue };
                assert_eq!(config.split > 1, split > 1, "{config:?}");
                let got = pollster::block_on(out.to_vec(ctx)).expect("a readback");
                let err = error(&got, want);
                let name = tile.name();
                assert!(
                    err < TOLERANCE,
                    "{name} split {split}, {:?}: {err}",
                    w.shape
                );
                worst = worst.max(err);
                ran += 1;
            }
        }
        (ran, worst)
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn every_tile_that_fits_multiplies_a_4_bit_weight() {
        let Some((ctx, engine)) = engine() else {
            return;
        };
        // Rows, K and N off every tile, K off every step, and a K split that
        // leaves a short last slice.
        let (m, n) = (37, 150);
        let (mut configs, mut worst) = (0, 0f64);
        // A row of 352 codes is not whole groups of 64, nor one of 448 of 256.
        for (size, k) in [(32, 352), (64, 448), (256, 512)] {
            let a = values(m * k, 1);
            let a_t = UnifiedTensor::new(&ctx, &a, &[m, k]);
            let (w_t, w) = weight(&ctx, (k, n), size, 2);
            let want = reference(&a, &w, (m, k, n));
            let (ran, err) = every_tile((&ctx, &engine), false, [&a_t, &w_t], &want);
            (configs, worst) = (configs + ran, worst.max(err));
        }
        // `a @ w^T`, whose stored rows run along N, with a K off the vec4s of `a`.
        let (n, k) = (320, 150);
        let a = values(m * k, 3);
        let a_t = UnifiedTensor::new(&ctx, &a, &[m, k]);
        let (w_t, w) = weight(&ctx, (n, k), 64, 4);
        let mut turned = vec![0.0; k * n];
        for (i, v) in w.iter().enumerate() {
            turned[(i % k) * n + i / k] = *v;
        }
        let want = reference(&a, &turned, (m, k, n));
        let (ran, err) = every_tile((&ctx, &engine), true, [&a_t, &w_t], &want);
        (configs, worst) = (configs + ran, worst.max(err));
        assert!(configs > 80, "only {configs} configurations fit");
        let overflows = pollster::block_on(engine.coop_f16_overflows(&ctx)).expect("a readback");
        assert_eq!(overflows, 0);
        eprintln!("{configs} configurations: within {worst:.2e} of the f16-rounded product");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn every_tile_that_multiplies_codes_rounds_the_input_and_not_the_weight() {
        let (Some((ctx, engine)), Some((_, mut unpacking))) = (engine(), engine()) else {
            return;
        };
        // The other way from the bits of a code to an f16.
        if let Some(coop) = unpacking.coop.as_mut() {
            coop.int16 = false;
        }
        let mut worst = 0f64;
        let mut check = |engine: &ComputeEngine, tile: CoopTile, size: usize, splits: &[u32]| {
            // Rows off a 16-row tile, columns on and off every tile, and a K that
            // leaves the last of three slices short.
            let step = size.max((tile.bk * tile.codes) as usize);
            let (m, k, n) = (19, 5 * step, 192);
            let (a, rounded) = values_for_8_bits((m, k), size, 21);
            let a_t = UnifiedTensor::new(&ctx, &a, &[m, k]);
            let (w_t, w) = weight(&ctx, (k, n), size, 22);
            // Matrices of f16, then of bytes against the same weight in blocks.
            let group = Q4Group::new(size).expect("a group size");
            let words = q4::quantize(&values_of_a_weight(k * n, 22), k, n, group);
            let words = words.expect("finite weights");
            let of_bytes = UnifiedTensor::from_q4_words_in_blocks(&ctx, &words, [k, n], group)
                .expect("packed weights")
                .with_inputs_in_8_bits();
            let both = [
                (&w_t, reference_of_codes(&a, &w, (m, k, n))),
                (&of_bytes, exact(&rounded, &w, (m, k, n))),
            ];
            for (w_t, want) in both {
                for &split in splits {
                    let out = UnifiedTensor::zeros(&ctx, &[m, n]);
                    let config = Some(CoopConfig { tile, split });
                    let tensors = [&a_t, w_t, &out];
                    let ran = engine.matmul_coop_config_into(
                        &ctx,
                        false,
                        tensors,
                        config,
                        Epilogue::STORE,
                    );
                    assert_eq!(ran.as_ref().map(|c| c.split), Ok(split), "{ran:?}");
                    let got = pollster::block_on(out.to_vec(&ctx)).expect("a readback");
                    let err = error(&got, &want);
                    let (name, bytes) = (tile.name(), w_t.inputs_in_8_bits());
                    assert!(
                        err < TOLERANCE,
                        "{name} split {split}, groups of {size}, bytes {bytes}: {err}"
                    );
                    worst = worst.max(err);
                }
            }
        };
        let tile = |name: &str| CoopTile::by_name(name).expect("a tile of the list");
        // Bursts shorter than a group, as long and longer; steps of 32 and 64; one
        // to four fragments a subgroup along N and two along M; one to four
        // subgroups. The device compiles the loops that stand in for the matrices
        // slowly, so every tile is tried only on request.
        for (name, size, splits) in [
            ("16x64/w16x16/k64/c1", 64, &[1, 3][..]),
            ("16x64/w16x16/k64/c1", 256, &[3]),
            ("16x64/w16x16/k64/c2", 128, &[1]),
            ("16x64/w16x32/k64/c4", 128, &[3]),
            ("16x128/w16x32/k32/c2", 64, &[1]),
            ("16x128/w16x64/k32/c4", 64, &[1]),
            ("32x128/w32x32/k32/c4", 64, &[1]),
        ] {
            check(&engine, tile(name), size, splits);
        }
        check(&unpacking, tile("16x64/w16x16/k64/c1"), 64, &[1]);
        if std::env::var_os("FERROTENSOR_EVERY_CODE_TILE").is_some() {
            // The sums take twice their memory here.
            let sums = |t: &CoopTile| t.bm * t.bn * 2;
            let room = ctx.profile().max_workgroup_storage_bytes;
            let fits = |t: &CoopTile| t.workgroup_bytes(true) + sums(t) <= room;
            for tile in CoopTile::CODES.into_iter().filter(fits) {
                check(&engine, tile, 256, &[1, 3]);
            }
        }
        eprintln!("within {worst:.2e} of the product");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn products_that_share_an_input_prepare_it_once_and_give_the_same_bits() {
        let Some((ctx, engine)) = engine() else {
            return;
        };
        let k = 256;
        // Two widths in groups of 256, the same with rows in 8 bits, and groups of 64:
        // three forms of the input for four products.
        let (first, _) = weight(&ctx, (k, 256), 256, 31);
        let (second, _) = weight(&ctx, (k, 128), 256, 32);
        let in_8_bits = first.clone().with_inputs_in_8_bits();
        let (small_groups, _) = weight(&ctx, (k, 128), 64, 33);
        let weights = [&first, &second, &in_8_bits, &small_groups];
        let bits = |out: &UnifiedTensor| -> Vec<u32> {
            let out = pollster::block_on(out.to_vec(&ctx)).expect("a readback");
            out.into_iter().map(f32::to_bits).collect()
        };
        for m in [2, 8, 17] {
            let input = |seed| UnifiedTensor::new(&ctx, &values(m * k, seed), &[m, k]);
            let (a, other) = (input(34), input(35));
            let run = |a: &UnifiedTensor| {
                let before = ctx.gpu_counters().dispatches;
                let outs = weights.map(|w| {
                    let out = UnifiedTensor::zeros(&ctx, &[m, w.shape[1]]);
                    // Past the router, which gives a few rows to another kernel on some cards.
                    engine
                        .matmul_coop_into(&ctx, false, [a, w, &out], Epilogue::STORE)
                        .expect("the kernel runs");
                    out
                });
                (
                    outs.map(|out| bits(&out)),
                    ctx.gpu_counters().dispatches - before,
                )
            };
            let (alone, all) = run(&a);
            let shared = engine.share_input(&a).expect("cooperative matrices");
            let (together, fewer) = run(&a);
            assert_eq!(alone, together, "{m} rows");
            assert_eq!(all - fewer, 1, "{m} rows");
            // A second pass finds all three forms, another input none of them.
            let (again, fewest) = run(&a);
            assert_eq!(alone, again, "{m} rows");
            assert_eq!(all - fewest, 4, "{m} rows");
            let (of_other, dispatches) = run(&other);
            assert_eq!(dispatches, all, "{m} rows");
            assert_ne!(alone, of_other, "{m} rows");
            // Nothing is kept once the guard is gone.
            drop(shared);
            assert_eq!(run(&a), (alone, all), "{m} rows");
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_shared_input_past_f16_counts_an_overflow_in_every_decoding_product() {
        let Some((ctx, engine)) = engine() else {
            return;
        };
        let (m, k, n) = (7, 256, 128);
        let (w, _) = weight(&ctx, (k, n), 256, 36);
        let mut a = values(m * k, 37);
        a[5 * k + 5] = 70_000.0;
        let a = UnifiedTensor::new(&ctx, &a, &[m, k]);
        // Two products on a tile: the bits of the second, and the overflows of each.
        let run = |tile| {
            let config = CoopConfig {
                tile: CoopTile::by_name(tile).expect("a tile of the list"),
                split: 1,
            };
            let out = UnifiedTensor::zeros(&ctx, &[m, n]);
            let counts = [(); 2].map(|()| {
                let count = || pollster::block_on(engine.coop_f16_overflows(&ctx));
                let before = count().expect("a readback");
                let tensors = [&a, &w, &out];
                engine
                    .matmul_coop_config_into(&ctx, false, tensors, Some(config), Epilogue::STORE)
                    .expect("the kernel runs");
                count().expect("a readback") - before
            });
            let out = pollster::block_on(out.to_vec(&ctx)).expect("a readback");
            let bits: Vec<u32> = out.into_iter().map(f32::to_bits).collect();
            (bits, counts)
        };
        for (tile, counted) in [("32x32/w16x16/k32", true), ("16x64/w16x16/k64/c1", false)] {
            let alone = run(tile);
            let shared = engine.share_input(&a);
            assert_eq!(run(tile), alone, "{tile}");
            drop(shared);
            // One is enough for a caller to repeat its step in f32.
            assert_eq!(alone.1.map(|count| count > 0), [counted; 2], "{tile}");
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_router_gives_the_rounded_product_at_any_number_of_rows() {
        let Some((ctx, engine)) = engine() else {
            return;
        };
        let (k, n) = (256, 256);
        let (w_t, w) = weight(&ctx, (k, n), 256, 5);
        let of_bytes = w_t.clone().with_inputs_in_8_bits();
        for (m, w_t) in [2, 16, 17, 33, 300]
            .into_iter()
            .map(|m| (m, &w_t))
            .chain([1, 2, 17, 33, 300].map(|m| (m, &of_bytes)))
        {
            let (a, rounded) = values_for_8_bits((m, k), 256, 6 + m as u64);
            let old = values(m * n, 7);
            let a_t = UnifiedTensor::new(&ctx, &a, &[m, k]);
            // Every number of rows runs on a tile that multiplies the codes, which rounds
            // the input alone, but a single one against `of_bytes`, whose input is rounded
            // before the kernel for one row.
            let product = if w_t.inputs_in_8_bits() {
                exact(&rounded, &w, (m, k, n))
            } else {
                reference_of_codes(&a, &w, (m, k, n))
            };
            for ep in [
                Epilogue::STORE,
                Epilogue {
                    alpha: 0.5,
                    beta: 2.0,
                },
            ] {
                let out = UnifiedTensor::new(&ctx, &old, &[m, n]);
                engine.matmul_into(&ctx, &a_t, w_t, &out, ep);
                let want: Vec<f64> = product
                    .iter()
                    .zip(&old)
                    .map(|(p, o)| f64::from(ep.alpha) * p + f64::from(ep.beta) * f64::from(*o))
                    .collect();
                let got = pollster::block_on(out.to_vec(&ctx)).expect("a readback");
                let err = error(&got, &want);
                let bytes = w_t.inputs_in_8_bits();
                eprintln!("{m} rows, bytes {bytes}, {ep:?}: within {err:.2e}");
                assert!(err < TOLERANCE, "{m} rows, {ep:?}: {err}");
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn an_input_past_f16_poisons_a_decoding_tile_and_is_right_on_one_of_codes() {
        let Some((ctx, engine)) = engine() else {
            return;
        };
        let (m, k, n) = (7, 256, 200);
        let (w_t, w) = weight(&ctx, (k, n), 256, 8);
        let tile = |name: &str| CoopTile::by_name(name).expect("a tile of the list");
        let mut before = 0;
        for name in ["32x32/w16x16/k32", "16x64/w16x16/k64/c1"] {
            let codes = tile(name).codes > 0;
            for past in [70_000.0, 3e30, f32::NEG_INFINITY, f32::NAN] {
                // Value 5 of row 5.
                let mut a = values(m * k, 9);
                a[5 * k + 5] = past;
                let a_t = UnifiedTensor::new(&ctx, &a, &[m, k]);
                let out = UnifiedTensor::zeros(&ctx, &[m, n]);
                let config = Some(CoopConfig {
                    tile: tile(name),
                    split: 1,
                });
                let tensors = [&a_t, &w_t, &out];
                engine
                    .matmul_coop_config_into(&ctx, false, tensors, config, Epilogue::STORE)
                    .expect("the kernel runs");
                let got = pollster::block_on(out.to_vec(&ctx)).expect("a readback");
                let overflows = pollster::block_on(engine.coop_f16_overflows(&ctx));
                let overflows = overflows.expect("a readback");
                if !codes {
                    assert!(got[0].is_nan(), "{past}: {}", got[0]);
                    assert!(overflows > before, "{past} is counted");
                    before = overflows;
                    continue;
                }
                assert_eq!(overflows, before, "nothing is counted");
                let (row, rest) = (5 * n..6 * n, [&got[..5 * n], &got[6 * n..]].concat());
                a[5 * k..6 * k].fill(0.0);
                let mut want = reference_of_codes(&a, &w, (m, k, n));
                want.drain(row.clone());
                assert!(error(&rest, &want) < TOLERANCE, "the other rows");
                for (got, w) in got[row].iter().zip(&w[5 * n..6 * n]) {
                    // The rest of the row adds less than 40.
                    let want = f64::from(past) * f64::from(*w);
                    let near = (f64::from(*got) - want).abs() <= want.abs() / 1024.0 + 40.0;
                    assert!(
                        if past.is_finite() { near } else { got.is_nan() },
                        "{past}: {got}"
                    );
                }
            }
        }
    }

    /// Rows that share their pages, a part of a prompt and a block that sees itself
    /// whole, beside rows that share none, get what the kernel for single rows gives.
    #[test]
    #[ignore = "needs a GPU"]
    fn rows_that_share_pages_attend_as_they_would_one_by_one() {
        use crate::{DType, PagedRows, PagedSpan, PAGE};
        let Some((ctx, engine)) = engine() else {
            return;
        };
        for (heads, kv_heads, head_dim, window) in [
            (32, 2, 128, None),
            (32, 8, 128, Some(300)),
            (4, 4, 64, Some(140)),
        ] {
            let pages = 9;
            let shape = [pages, kv_heads, PAGE, head_dim];
            let cache = |seed| {
                let v = values(shape.iter().product(), seed);
                UnifiedTensor::from_f32_as_f16(&ctx, &v, &shape)
            };
            let (k, v) = (cache(31), cache(32));
            let span = |position, rows, first_page, pages, block| PagedSpan {
                position,
                rows,
                first_page,
                pages,
                block,
            };
            let spans = [
                span(250, 13, 0, &[5, 2, 7][..], false),
                span(40, 1, 0, &[1], false),
                span(380, 16, 0, &[3, 0, 8, 1], true),
                span(127, 2, 0, &[4, 6], false),
            ];
            let rows = PagedRows::new(&ctx, &spans, window, (heads, head_dim)).expect("rows");
            let shape = [rows.len(), heads * head_dim];
            let q = values(shape[0] * shape[1], 33);
            let q = UnifiedTensor::new(&ctx, &q, &shape);
            let run = |most: Option<u32>| {
                let out = UnifiedTensor::zeros(&ctx, &shape);
                match most {
                    None => engine.paged_attention_with_blocks(
                        &ctx,
                        &rows,
                        &q,
                        (&k, &v, kv_heads),
                        &out,
                    ),
                    Some(_) => engine.paged_attention_in_parts(
                        &ctx,
                        &rows,
                        &q,
                        (&k, &v, kv_heads),
                        &out,
                        most,
                    ),
                }
                .expect("the kernels run");
                pollster::block_on(out.to_vec(&ctx)).expect("a readback")
            };
            let one_by_one: Vec<f64> = run(Some(16)).iter().map(|v| f64::from(*v)).collect();
            let err = error(&run(None), &one_by_one);
            eprintln!("{heads} heads on {kv_heads} of {head_dim}: within {err:.2e}");
            // The queries and the weights are rounded to f16.
            assert!(err < 2e-3, "{err}");
            assert_eq!(k.dtype, DType::FP16);
        }
    }

    #[test]
    fn a_kernel_loses_its_cooperative_matrices_and_nothing_else() {
        use super::super::{coop_key, source, LoaderKind, WeightKind};
        let tile = CoopTile::FEW_ROWS[0];
        let q4 = (
            WeightKind::Q4 { words: 1 },
            256,
            super::super::Rows::Half,
            false,
        );
        let key = coop_key(tile, q4, (true, LoaderKind::Plain), (6656, 8704));
        let (src, out) = (source(key), emulated(&source(key)));
        let count = |text: &str, what: &str| text.matches(what).count();
        assert!(count(&src, "coopMultiplyAdd(") > 0);
        assert_eq!(
            count(&out, "sum += "),
            count(&src, "coopMultiplyAdd("),
            "one loop for each multiply-add"
        );
        for same in ["workgroupBarrier()", "q4_f32s(", "b_scales[", "sb0[o"] {
            assert!(count(&src, same) > 0, "expected {same} in source");
            assert_eq!(count(&out, same), count(&src, same), "{same}");
        }
    }
}
