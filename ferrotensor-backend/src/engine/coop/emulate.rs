//! The cooperative kernels on a device without cooperative matrices, for tests.
//!
//! [`emulated`] rewrites the text of a generated kernel: the 16x16 loads,
//! multiply-adds and stores become loops that the first thread of each group of
//! 32 runs over the same workgroup memory. Everything else is the kernel's own:
//! the loads from global memory, the decoding, the staging offsets, the K loop
//! with its barriers, the split of K and the epilogue. So a software adapter
//! checks all of it but the hardware's matrix instructions.

use super::{device_supports, Coop, Frag};
use crate::WgpuContext;
use std::collections::HashMap;

/// A fragment `coopLoad` names: the workgroup array, the offset of its first
/// element, the stride, and whether rows (`coopLoadT`) or columns follow each
/// other in memory.
struct Fragment<'a> {
    array: &'a str,
    first: &'a str,
    stride: &'a str,
    row_major: bool,
}

impl Fragment<'_> {
    /// The element at `(row, column)`.
    fn element(&self, row: &str, column: &str) -> String {
        let (major, minor) = if self.row_major {
            (row, column)
        } else {
            (column, row)
        };
        format!(
            "{}[{} + {major} * {} + {minor}]",
            self.array, self.first, self.stride
        )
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

/// `src`, a kernel of [`Frag::Sixteen`], without cooperative matrices.
pub(super) fn emulated(src: &str) -> String {
    let mut fragments: HashMap<&str, Fragment<'_>> = HashMap::new();
    let mut out = String::with_capacity(src.len() * 2);
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed == "enable wgpu_cooperative_matrix;" {
            continue;
        }
        if trimmed.starts_with("var acc") {
            // The accumulators start as the zeros of `cs`.
            let name = between(trimmed, "var ", " = coopLoadT");
            out.push_str(&format!("  var {name} = array<f32, 256>();\n"));
        } else if trimmed.starts_with("let fa") || trimmed.starts_with("let fb") {
            let name = between(trimmed, "let ", " = coopLoad");
            let at = between(trimmed, "(&", "], ");
            let (array, first) = at.split_once('[').unwrap_or_else(|| panic!("{line}"));
            let fragment = Fragment {
                array,
                first,
                stride: between(trimmed, "], ", ");"),
                row_major: trimmed.contains("coopLoadT<"),
            };
            fragments.insert(name, fragment);
        } else if trimmed.contains("coopMultiplyAdd(") {
            let acc = trimmed.split(' ').next().unwrap_or_default();
            let mut names = between(trimmed, "coopMultiplyAdd(", ")").split(", ");
            let mut next = || &fragments[names.next().unwrap_or_default()];
            let (a, b) = (next(), next());
            out.push_str(&format!(
                "      if (lane == 0u) {{
        for (var er = 0u; er < 16u; er++) {{
          for (var ec = 0u; ec < 16u; ec++) {{
            var sum = {acc}[er * 16u + ec];
            for (var ek = 0u; ek < 16u; ek++) {{ sum += f32({}) * f32({}); }}
            {acc}[er * 16u + ec] = sum;
          }}
        }}
      }}\n",
                a.element("er", "ek"),
                b.element("ek", "ec"),
            ));
        } else if trimmed.starts_with("coopStoreT(") {
            let (acc, to) = between(trimmed, "coopStoreT(", "], 16u);")
                .split_once(", &cs[")
                .unwrap_or_else(|| panic!("{line}"));
            out.push_str(&format!(
                "  if (lane == 0u) {{ for (var e = 0u; e < 256u; e++) {{ cs[{to} + e] = {acc}[e]; }} }}\n"
            ));
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    // The entry point keeps its name, `matmul_coop`.
    for left in ["coop_mat", "coopLoad", "coopStore", "coopMultiplyAdd"] {
        assert!(!out.contains(left), "{left} is left in the kernel");
    }
    out
}

impl Coop {
    /// The kernels for `ctx` with emulated fragments, when it has f16 in
    /// shaders and no cooperative matrices of its own.
    fn emulating(ctx: &WgpuContext) -> Option<Self> {
        if !ctx.profile().has_f16 || device_supports(ctx).is_some() {
            return None;
        }
        let mut coop = Self::with(ctx, 160, Frag::Sixteen, false);
        coop.emulated = true;
        // The attention kernels have no emulation.
        coop.flash = None;
        // The plans of a discrete GPU are the ones to check.
        coop.tuned = true;
        Some(coop)
    }
}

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

    /// A 4-bit weight `[k, n]` in groups of `size`: the tensor and its decoded
    /// values.
    fn weight(
        ctx: &WgpuContext,
        (k, n): (usize, usize),
        size: usize,
        seed: u64,
    ) -> (UnifiedTensor, Vec<f32>) {
        let group = Q4Group::new(size).expect("a group size");
        let w: Vec<f32> = values(k * n, seed).iter().map(|v| v * 0.1 + 0.02).collect();
        let words = q4::quantize(&w, k, n, group).expect("finite weights");
        let decoded = q4::dequantize(&words, k, n, group);
        let tensor =
            UnifiedTensor::from_q4_words(ctx, &words, [k, n], group).expect("packed weights");
        (tensor, decoded)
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
    fn the_router_gives_the_f16_rounded_product_at_any_number_of_rows() {
        let Some((ctx, engine)) = engine() else {
            return;
        };
        let (k, n) = (256, 256);
        let (w_t, w) = weight(&ctx, (k, n), 256, 5);
        for m in [2, 16, 17, 33, 300] {
            let a = values(m * k, 6 + m as u64);
            let old = values(m * n, 7);
            let a_t = UnifiedTensor::new(&ctx, &a, &[m, k]);
            let product = reference(&a, &w, (m, k, n));
            for ep in [
                Epilogue::STORE,
                Epilogue {
                    alpha: 0.5,
                    beta: 2.0,
                },
            ] {
                let out = UnifiedTensor::new(&ctx, &old, &[m, n]);
                engine.matmul_into(&ctx, &a_t, &w_t, &out, ep);
                let want: Vec<f64> = product
                    .iter()
                    .zip(&old)
                    .map(|(p, o)| f64::from(ep.alpha) * p + f64::from(ep.beta) * f64::from(*o))
                    .collect();
                let got = pollster::block_on(out.to_vec(&ctx)).expect("a readback");
                let err = error(&got, &want);
                eprintln!("{m} rows, {ep:?}: within {err:.2e}");
                assert!(err < TOLERANCE, "{m} rows, {ep:?}: {err}");
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn an_input_past_f16_poisons_its_tile_and_is_counted() {
        let Some((ctx, engine)) = engine() else {
            return;
        };
        let (m, k, n) = (3, 256, 200);
        let (w_t, _) = weight(&ctx, (k, n), 256, 8);
        let mut a = values(m * k, 9);
        a[k + 5] = 70_000.0;
        let out = UnifiedTensor::zeros(&ctx, &[m, n]);
        engine
            .matmul_coop_into(
                &ctx,
                false,
                [&UnifiedTensor::new(&ctx, &a, &[m, k]), &w_t, &out],
                Epilogue::STORE,
            )
            .expect("the kernel runs");
        let got = pollster::block_on(out.to_vec(&ctx)).expect("a readback");
        assert!(got[0].is_nan(), "{}", got[0]);
        let overflows = pollster::block_on(engine.coop_f16_overflows(&ctx)).expect("a readback");
        assert!(overflows > 0);
    }

    #[test]
    fn a_kernel_loses_its_cooperative_matrices_and_nothing_else() {
        use super::super::{coop_key, source, LoaderKind, WeightKind};
        let tile = CoopTile::FEW_ROWS[0];
        let q4 = (WeightKind::Q4 { words: 1 }, 256);
        let key = coop_key(tile, q4, (true, LoaderKind::Plain), (6656, 8704));
        let (src, out) = (source(key), emulated(&source(key)));
        let count = |text: &str, what: &str| text.matches(what).count();
        assert!(count(&src, "coopMultiplyAdd(") > 0);
        assert_eq!(
            count(&out, "sum += "),
            count(&src, "coopMultiplyAdd("),
            "one loop for each multiply-add"
        );
        for same in ["workgroupBarrier()", "q4_halves(", "b_scales[", "sb0[o"] {
            assert_eq!(count(&out, same), count(&src, same), "{same}");
        }
    }
}
