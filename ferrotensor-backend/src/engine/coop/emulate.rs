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

/// A fragment `coopLoad` or `coopStore` names: the array, whether it holds
/// vec4s, the offset of its first element, the stride, and whether rows (the
/// names with a `T`) or columns follow each other in memory. Offset and stride
/// count the elements of the array, as in SPIR-V.
struct Fragment<'a> {
    array: &'a str,
    vec4s: bool,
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
        if self.vec4s {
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

/// `src`, a kernel of [`Frag::Sixteen`], without cooperative matrices.
pub(in crate::engine) fn emulated(src: &str) -> String {
    let mut fragments: HashMap<&str, Fragment<'_>> = HashMap::new();
    let mut out = String::with_capacity(src.len() * 2);
    for line in src.lines() {
        let trimmed = line.trim();
        if trimmed == "enable wgpu_cooperative_matrix;" {
            continue;
        }
        if trimmed.starts_with("var ") && trimmed.contains(" = coopLoadT<") {
            // The accumulators start as zeros.
            let name = between(trimmed, "var ", " = coopLoadT");
            out.push_str(&format!("  var {name} = array<f32, 256>();\n"));
        } else if trimmed.starts_with("let zero = coopLoad<") {
            out.push_str("  var zero = array<f32, 256>();\n");
        } else if trimmed.starts_with("let fa") || trimmed.starts_with("let fb") {
            let name = between(trimmed, "let ", " = coopLoad");
            let fragment = Fragment::at(
                src,
                between(trimmed, "(&", "], "),
                between(trimmed, "], ", ");"),
                trimmed.contains("coopLoadT<"),
            );
            fragments.insert(name, fragment);
        } else if trimmed.starts_with("let f") && trimmed.contains(" = coopLoadT<") {
            // The attention kernels keep these while other values take their place in memory.
            let name = between(trimmed, "let ", " = coopLoadT");
            let at = between(trimmed, "(&", "], ");
            let fragment = Fragment::at(src, at, between(trimmed, "], ", ");"), true);
            out.push_str(&format!(
                "    var {name} = array<f32, 256>();
    if (li % 32u == 0u) {{
      for (var er = 0u; er < 16u; er++) {{
        for (var ec = 0u; ec < 16u; ec++) {{ {name}[er * 16u + ec] = f32({}); }}
      }}
    }}\n",
                fragment.element("er", "ec"),
            ));
            let kept = Fragment {
                array: name,
                vec4s: false,
                first: "0u",
                stride: "16u",
                row_major: true,
            };
            fragments.insert(name, kept);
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
            for (var ek = 0u; ek < 16u; ek++) {{ sum += f32({}) * f32({}); }}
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
        // Emulated test engines skip the on-disk self-check cache.
        coop.quant_checked = std::sync::atomic::AtomicBool::new(true);
        // A test of attention puts `FlashCoop::emulating` here.
        coop.flash = None;
        // The plans of a discrete GPU are the ones to check.
        coop.tuned = true;
        Some(coop)
    }
}

#[cfg(test)]
pub(in crate::engine) mod tests {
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

    /// How an f32 becomes an f16 in a shader. WGSL lets the device take either
    /// neighbour.
    #[derive(Clone, Copy, Debug)]
    pub(in crate::engine) enum Rounding {
        NearestEven,
        TowardZero,
        /// The conversion is compiled away.
        Unchanged,
    }

    pub(in crate::engine) fn half(v: f32, rounding: Rounding) -> f64 {
        let near = half::f16::from_f32(v);
        f64::from(match rounding {
            // One step back when the nearest is farther from zero.
            Rounding::TowardZero if near.to_f32().abs() > v.abs() => {
                half::f16::from_bits(near.to_bits() - 1).to_f32()
            }
            Rounding::NearestEven | Rounding::TowardZero => near.to_f32(),
            Rounding::Unchanged => v,
        })
    }

    /// The rounding of `ctx`, converted as the kernels stage their operands:
    /// `f16()` of a scalar and of a vec4, stored in workgroup memory.
    pub(in crate::engine) fn rounding_of(ctx: &WgpuContext) -> Rounding {
        // The step of f16 above 1. Halfway cases go down to even and up to even.
        const U: f32 = 1.0 / 1024.0;
        let x = [0.25, 0.5, 0.75, 1.5].map(|s| 1.0 + s * U);
        let x: Vec<f32> = x.into_iter().chain(x.map(|v| -v)).collect();
        let src = "enable f16;
@group(0) @binding(0) var<storage, read> x: array<vec4<f32>, 2>;
@group(0) @binding(1) var<storage, read_write> y: array<f32, 16>;
var<workgroup> s: array<f16, 16>;

@compute @workgroup_size(1)
fn main() {
  for (var i = 0u; i < 2u; i++) {
    let h = vec4<f16>(x[i]);
    s[i * 4u] = h.x;
    s[i * 4u + 1u] = h.y;
    s[i * 4u + 2u] = h.z;
    s[i * 4u + 3u] = h.w;
    for (var j = 0u; j < 4u; j++) { s[8u + i * 4u + j] = f16(x[i][j]); }
  }
  workgroupBarrier();
  for (var i = 0u; i < 16u; i++) { y[i] = f32(s[i]); }
}
";
        let module = ctx
            .shader_checks()
            .module(&ctx.device, "f16_rounding", src.to_string());
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("f16_rounding"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let input = UnifiedTensor::new(ctx, &x, &[x.len()]);
        let out = UnifiedTensor::zeros(ctx, &[2 * x.len()]);
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: input.buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out.buffer().as_entire_binding(),
                },
            ],
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.queue.submit([encoder.finish()]);
        let got = pollster::block_on(out.to_vec(ctx)).expect("a readback");
        let is = |r: &Rounding| {
            let want = x.iter().chain(&x).map(|&v| half(v, *r));
            got.iter().map(|&g| f64::from(g)).eq(want)
        };
        let rounding = [
            Rounding::NearestEven,
            Rounding::TowardZero,
            Rounding::Unchanged,
        ]
        .into_iter()
        .find(is)
        .unwrap_or_else(|| {
            panic!(
                "{}: unknown rounding to f16, {x:?} became {got:?}",
                ctx.adapter_info()
            )
        });
        eprintln!("f32 to f16 on {}: {rounding:?}", ctx.adapter_info());
        rounding
    }

    /// Whether `ctx` takes a kernel with `bytes` of workgroup memory: DX12
    /// refuses one past its limit, software Vulkan runs it all the same.
    pub(in crate::engine) fn device_takes(ctx: &WgpuContext, bytes: u32) -> bool {
        ctx.adapter.get_info().backend != wgpu::Backend::Dx12
            || bytes <= ctx.device.limits().max_compute_workgroup_storage_size
    }

    /// The product of `a[m, k]` and `w[k, n]`, both rounded to f16, in f64: what
    /// the kernel computes up to the rounding of its f32 sums.
    fn reference(
        a: &[f32],
        w: &[f32],
        (m, k, n): (usize, usize, usize),
        rounding: Rounding,
    ) -> Vec<f64> {
        let a: Vec<f64> = a.iter().map(|&v| half(v, rounding)).collect();
        let w: Vec<f64> = w.iter().map(|&v| half(v, rounding)).collect();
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

    /// The largest |got - want| over the largest |want|, returning NaN if any
    /// element is non-finite.
    fn error(got: &[f32], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        let mut max_abs = 0.0f64;
        let mut scale = 1e-12f64;
        for (&g, &w) in got.iter().zip(want) {
            let gf = f64::from(g);
            if !gf.is_finite() || !w.is_finite() {
                return f64::NAN;
            }
            max_abs = max_abs.max((gf - w).abs());
            scale = scale.max(w.abs());
        }
        max_abs / scale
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

    /// What the f32 sums may add to the f16-rounded product. A second rounding
    /// of a weight or of an input, or one other than the adapter's, moves it by
    /// over 1e-4.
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
        let rounding = rounding_of(&ctx);
        // Rows, K and N off every tile, K off every step, and a K split that
        // leaves a short last slice.
        let (m, n) = (37, 150);
        let (mut configs, mut worst) = (0, 0f64);
        // A row of 352 codes is not whole groups of 64, nor one of 448 of 256.
        for (size, k) in [(32, 352), (64, 448), (256, 512)] {
            let a = values(m * k, 1);
            let a_t = UnifiedTensor::new(&ctx, &a, &[m, k]);
            let (w_t, w) = weight(&ctx, (k, n), size, 2);
            let want = reference(&a, &w, (m, k, n), rounding);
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
        let want = reference(&a, &turned, (m, k, n), rounding);
        let (ran, err) = every_tile((&ctx, &engine), true, [&a_t, &w_t], &want);
        (configs, worst) = (configs + ran, worst.max(err));
        assert!(configs > 80, "only {configs} configurations fit");
        let overflows = pollster::block_on(engine.coop_f16_overflows(&ctx)).expect("a readback");
        assert_eq!(overflows, 0);
        eprintln!("{configs} configurations: within {worst:.2e} of the f16-rounded product");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn the_router_gives_the_rounded_product_at_any_number_of_rows() {
        let Some((ctx, engine)) = engine() else {
            return;
        };
        let rounding = rounding_of(&ctx);
        let (k, n) = (256, 256);
        let (w_t, w) = weight(&ctx, (k, n), 256, 5);
        for m in [2, 16, 17, 33, 300] {
            let a = values(m * k, 6 + m as u64);
            let old = values(m * n, 7);
            let a_t = UnifiedTensor::new(&ctx, &a, &[m, k]);
            let product = reference(&a, &w, (m, k, n), rounding);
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
    fn an_input_past_f16_is_counted_and_poisons_output() {
        let Some((ctx, engine)) = engine() else {
            return;
        };
        let (m, k, n) = (7, 256, 200);
        let (w_t, _) = weight(&ctx, (k, n), 256, 8);
        let tile = CoopTile::by_name("32x32/w16x16/k32").expect("a tile of the list");
        let mut before = 0;
        for past in [70_000.0, 3e30, f32::NEG_INFINITY, f32::NAN] {
            let mut a = values(m * k, 9);
            a[5 * k + 5] = past;
            let a_t = UnifiedTensor::new(&ctx, &a, &[m, k]);
            let out = UnifiedTensor::zeros(&ctx, &[m, n]);
            let config = Some(CoopConfig { tile, split: 1 });
            let tensors = [&a_t, &w_t, &out];
            engine
                .matmul_coop_config_into(&ctx, false, tensors, config, Epilogue::STORE)
                .expect("the kernel runs");
            let got = pollster::block_on(out.to_vec(&ctx)).expect("a readback");
            let overflows =
                pollster::block_on(engine.coop_f16_overflows(&ctx)).expect("a readback");
            assert!(
                overflows > before,
                "{past} must increment coop_f16_overflows (before {before}, after {overflows})"
            );
            before = overflows;
            assert!(got[5 * n].is_nan(), "{past}: row 5 got {}", got[5 * n]);
            assert!(got[0].is_finite(), "{past}: clean row 0 got {}", got[0]);
        }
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
        for same in ["workgroupBarrier()", "q4_f32s(", "b_scales[", "sb0[o"] {
            assert!(count(&src, same) > 0, "expected {same} in source");
            assert_eq!(count(&out, same), count(&src, same), "{same}");
        }
    }

    #[test]
    fn each_rounding_gives_its_neighbour_in_f16() {
        const U: f32 = 1.0 / 1024.0;
        // The value, to nearest even and toward zero.
        for (v, even, cut) in [
            (1.0, 1.0, 1.0),
            (1.0 + 0.5 * U, 1.0, 1.0),
            (1.0 + 0.75 * U, 1.0 + U, 1.0),
            (1.0 + 1.5 * U, 1.0 + 2.0 * U, 1.0 + U),
            (65519.0, 65504.0, 65504.0),
            (65520.0, f32::INFINITY, 65504.0),
        ] {
            for sign in [1.0f32, -1.0] {
                let got = |r| half(sign * v, r);
                assert_eq!(got(Rounding::NearestEven), f64::from(sign * even), "{v}");
                assert_eq!(got(Rounding::TowardZero), f64::from(sign * cut), "{v}");
                assert_eq!(got(Rounding::Unchanged), f64::from(sign * v), "{v}");
            }
        }
    }

    #[test]
    fn error_returns_nan_on_non_finite_values() {
        assert!(error(&[f32::NAN, 1.0], &[1.0, 1.0]).is_nan());
        assert!(error(&[1.0, f32::INFINITY], &[1.0, 1.0]).is_nan());
        assert!(error(&[1.0, 1.0], &[1.0, f64::NAN]).is_nan());
    }
}
