//! Attention of long spans against their pages on cooperative matrices (paged_coop.wgsl).

use super::{to_u32, uniform, Arg, ComputeEngine, Kernel, PagedRows};
use crate::{UnifiedTensor, WgpuContext};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, PoisonError};

/// Rows of a span from which on the cooperative kernel takes them.
pub(super) const MIN_ROWS: usize = 32;

/// Rows of a workgroup.
const BLOCK: u32 = 32;

/// Workgroup memory of the kernel. wgpu does not hold a kernel against the device's limit.
const WORKGROUP_BYTES: u32 = 2 * (64 * 136 + 4608) + 4 * (32 * 132 + 128 + 256);

/// The kernel for heads of `d` values, 64 or 128.
pub(super) fn source(d: usize) -> String {
    let lines = |n: usize, line: &dyn Fn(usize) -> String| -> String {
        (0..n).map(|c| line(c) + "\n").collect()
    };
    // The widths of a query and of an output with their padding, and matrices of a head's columns.
    let (query, output, wide) = (d + 8, d + 4, d / 16);
    let load = |name: String, from: &str, at: String, stride: usize| {
        format!("let {name} = coopLoadT<coop_mat16x16<f16, {from}[{at}], {stride}u);")
    };
    let loads = lines(wide, &|c| {
        let at = format!("tile + sg * {}u + {}u", 16 * d, 16 * c);
        format!("let fb{c} = coopLoad<coop_mat16x16<f16, B>>(&pc_k[{at}], {d}u);")
    }) + &lines(wide, &|c| {
        let (key, column) = (c % 4 * 16 * d, c / 4 * 16);
        let at = format!("tile + sg * {}u + {}u", d / 4, key + column);
        load(format!("fbv{c}"), "B>>(&pc_v", at, d)
    });
    let scores = lines(2 * wide, &|c| {
        let at = format!("b * {query}u + {}u", c / wide * 32 * query + c % wide * 16);
        load(format!("fa{c}"), "A>>(&pc_a", at, query)
    }) + &lines(2 * wide, &|c| {
        format!("acc0 = coopMultiplyAdd(fa{c}, fb{}, acc0);", c % wide)
    });
    let weights = lines(8, &|c| {
        let at = format!("b * 72u + {}u", c / 4 * 2304 + c % 4 * 16);
        load(format!("faw{c}"), "A>>(&pc_b", at, 72)
    });
    let outputs = lines(wide / 4, &|n| {
        let acc = format!("acc{}", n + 1);
        let at = format!("b * {output}u + sg * {}u + {}u", d / 4, 16 * n);
        format!("var {acc} = coopLoadT<coop_mat16x16<f32, C>>(&pc_zero[0], 16u);\n")
            + &lines(8, &|c| {
                let v = 4 * n + c % 4;
                format!("{acc} = coopMultiplyAdd(faw{c}, fbv{v}, {acc});")
            })
            + &format!("coopStoreT({acc}, &pc_c[{at}], {output}u);")
    });
    include_str!("../../shaders/paged_coop.wgsl")
        .replace("\r\n", "\n")
        .replace("%QLEN%", &(64 * query).to_string())
        .replace("%CLEN%", &(32 * output).to_string())
        .replace("%QS%", &query.to_string())
        .replace("%CS%", &output.to_string())
        .replace("%LOADS%\n", &loads)
        .replace("%SCORES%\n", &scores)
        .replace("%WEIGHTS%\n", &weights)
        .replace("%OUTPUTS%\n", &outputs)
        .replace("%D%", &d.to_string())
}

impl ComputeEngine {
    /// The kernel for the long spans of [`PagedRows`] with heads of `d` values against an f16
    /// cache. The environment variable, a calibration and the guard against overflow switch it
    /// together with the cooperative attention of a cache in one piece. Its first-use check is its
    /// own, [`coop_paged_check`](Self::coop_paged_check): a failure of the other leaves it on.
    pub(in crate::engine) fn paged_coop_kernel(
        &self,
        ctx: &WgpuContext,
        d: usize,
    ) -> Option<Arc<Kernel>> {
        let fits = WORKGROUP_BYTES <= self.small_m_max_bytes;
        let flash = self.coop.as_ref().and_then(|c| c.flash.as_ref());
        let allowed = flash.is_some_and(|flash| flash.allows_heads_of(d as u32));
        if !fits || !self.coop_sixteen() || !allowed {
            return None;
        }
        let build = || {
            let src = self.coop_text(source(d));
            let made = ctx.catch_errors(|| {
                let module = ctx.shader_checks().module(&ctx.device, "paged_coop", src);
                Arc::new(Kernel::new(ctx, &module, "paged_coop"))
            });
            let made = made.map_err(|e| log::warn!("no cooperative attention over pages: {e}"));
            made.ok()
        };
        let mut built = self
            .paged
            .coop
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        built.entry(d).or_insert_with(build).clone()
    }

    /// Attention of the long spans of `rows`.
    pub(super) fn paged_coop_attention(
        &self,
        ctx: &WgpuContext,
        kernel: &Kernel,
        rows: &PagedRows,
        [q, k, v, out]: [&UnifiedTensor; 4],
        kv_heads: u32,
    ) -> Result<(), String> {
        let (Some(coop), Some(pages)) = (&self.coop, &rows.long_pages) else {
            return Ok(());
        };
        let heads = to_u32(rows.heads)?;
        let scale = (1.0 / (rows.head_dim as f32).sqrt()).to_bits();
        let (mut row0, mut from) = (0, 0);
        for span in &rows.spans {
            let count = to_u32(span.rows)?;
            if span.rows >= MIN_ROWS {
                let page = to_u32(span.first_page)?;
                let params = [row0, count, heads, kv_heads, page, from, scale, 0];
                let params = uniform(ctx, bytemuck::cast_slice(&params));
                let entries: [(u32, &dyn Arg); 8] = [
                    (0, q.buffer()),
                    (1, k.buffer()),
                    (2, v.buffer()),
                    (3, rows.table.buffer()),
                    (4, pages.buffer()),
                    (5, out.buffer()),
                    (6, &params),
                    (7, coop.overflows.buffer()),
                ];
                coop.dispatches.fetch_add(1, Relaxed);
                self.run(ctx, kernel, &entries, (1, count.div_ceil(BLOCK), heads));
                from += to_u32(span.pages.len())?;
            }
            row0 += count;
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::{PagedSpan, PAGE};
    use super::WORKGROUP_BYTES;
    use crate::engine::coop::emulate::tests::device_takes;
    use crate::engine::{coop::Coop, coop::Frag, flash_coop::FlashCoop};
    use crate::{ComputeEngine, CoopGeometry, PagedRows, UnifiedTensor, WgpuContext};

    fn waves(n: usize, step: f32, spread: f32) -> Vec<f32> {
        (0..n).map(|i| spread * (i as f32 * step).sin()).collect()
    }

    /// An engine that runs the kernel, with loops for the matrices where the device has none.
    /// They take more workgroup memory than software Vulkan allows, and run there all the same.
    /// `None` on a GPU with 8x8 matrices, an Apple one, which has no such kernel.
    fn engine(ctx: &WgpuContext) -> Option<ComputeEngine> {
        let mut engine = ComputeEngine::new(ctx);
        if engine.coop.is_none() {
            engine.coop = Coop::emulating(ctx);
            let flash = FlashCoop::new_with_env(None, None, Frag::Sixteen, None);
            engine.coop.as_mut().unwrap().flash = Some(flash);
        }
        engine.small_m_max_bytes = 45_056;
        if matches!(ctx.profile.coop_geometry, CoopGeometry::Tile8x8) {
            assert!(engine.paged_coop_kernel(ctx, 128).is_none());
            return None;
        }
        Some(engine)
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn long_spans_get_what_the_kernel_of_a_page_and_a_row_gives() {
        let mut ctx = pollster::block_on(WgpuContext::new());
        let Some(mut engine) = engine(&ctx) else {
            return;
        };
        for (kv_heads, d, window) in [(2, 128, None), (4, 64, None), (1, 128, Some(200))] {
            if d == 128 && !device_takes(&ctx, WORKGROUP_BYTES) {
                assert!(engine.paged_coop_kernel(&ctx, 128).is_none());
                eprintln!(
                    "long_spans_get_what_the_kernel_of_a_page_and_a_row_gives: heads of 128 left out, the device refuses the kernel"
                );
                continue;
            }
            // Long spans, one of three workgroups, the last with 23 rows, between and beside short
            // ones.
            let sizes = [(5, 1, 1), (290, 87, 3), (130, 31, 2), (7, 2, 1), (0, 32, 1)];
            let places: Vec<u32> = (1..9).rev().collect();
            let mut left = &places[..];
            let spans = sizes.map(|(position, rows, count)| {
                let (pages, others) = left.split_at(count);
                left = others;
                // Behind a window the first pages of a sequence are gone.
                let first_page = window.filter(|_| rows == 87).map_or(0, |_| 2);
                PagedSpan {
                    position: position + first_page * PAGE,
                    rows,
                    first_page,
                    pages,
                    block: false,
                }
            });
            let mut table = |matrices| {
                ctx.profile.coop_geometry = matrices;
                PagedRows::in_passes(&ctx, &spans, window, (4, d), 150).unwrap()
            };
            let (others, rows) = (table(CoopGeometry::None), table(CoopGeometry::Tile16x16));
            assert!(others.long_pages.is_none() && others.passes.len() < rows.passes.len());
            let shape = [9, kv_heads, PAGE, d];
            let size = shape.iter().product();
            let half = |step| {
                let mut data = waves(size, step, 2.0);
                // What no row sees of the first and the last page of the 87 rows.
                let stale = |i: usize| match (i / (kv_heads * PAGE * d), i / d % PAGE) {
                    (7, at) => window.is_some() && at < 546 - 199 - 256,
                    (5, at) => at >= 377 - 256,
                    _ => false,
                };
                let left = data.iter_mut().enumerate().filter(|(i, _)| stale(*i));
                left.for_each(|(_, x)| *x = f32::NAN);
                UnifiedTensor::from_f32_as_f16(&ctx, &data, &shape)
            };
            let (k, v) = (half(1.7), half(2.3));
            let attend = |rows: &PagedRows, q: &[f32]| {
                let q = UnifiedTensor::new(&ctx, q, &[153, 4, d]);
                let out = UnifiedTensor::zeros(&ctx, &q.shape);
                let before = engine.coop_dispatches();
                let done = engine.paged_attention(&ctx, rows, &q, (&k, &v, kv_heads), &out);
                done.unwrap();
                let out = pollster::block_on(out.to_vec(&ctx)).unwrap();
                (out, engine.coop_dispatches() - before)
            };
            // Large scores, which a query rounded to f16 would move.
            let mut q = waves(153 * 4 * d, 0.9, 9.0);
            let (want, none) = attend(&others, &q);
            let before = ctx.gpu_counters().dispatches;
            let (got, ran) = attend(&rows, &q);
            assert_eq!((none, ran), (0, 2));
            // The long rows run once: two dispatches for each pass of the short ones.
            let short = rows.passes.iter().filter(|p| !p.long).count() as u64;
            assert_eq!(ctx.gpu_counters().dispatches - before, 2 * short + ran);
            assert!(want.iter().chain(&got).all(|x| x.is_finite()));
            let off = want.iter().zip(&got).map(|(a, b)| (a - b).abs());
            let worst = off.fold(0.0, f32::max);
            assert!(worst > 0.0 && worst < 1e-5, "{d} {window:?}: {worst}");

            // A query outside of f16, in the third of the 87 rows, is counted and leaves a mark.
            // The step again, without the cooperative kernels, gives what other cards get.
            q[3 * 4 * d + 9] = 70_000.0;
            let overflows = || pollster::block_on(engine.coop_f16_overflows(&ctx)).unwrap();
            let before = overflows();
            assert!(attend(&rows, &q).0[4 * d].is_nan() && overflows() == before + 1);
            engine.disable_coop();
            let (again, ran) = attend(&rows, &q);
            assert!(ran == 0 && again.iter().all(|x| x.is_finite()));
            assert_eq!(again, attend(&others, &q).0);
            engine.set_flash_coop(true);
        }
        engine.small_m_max_bytes = 45_055;
        assert!(engine.paged_coop_kernel(&ctx, 128).is_none());
    }

    /// One key with a score of 0 and 4,000 and more far below it, against f64: each of their
    /// weights is less than f16 can hold, and together they move the output.
    #[test]
    #[ignore = "needs a GPU"]
    fn thousands_of_small_weights_add_up() {
        let mut ctx = pollster::block_on(WgpuContext::new());
        let Some(engine) = engine(&ctx) else { return };
        ctx.profile.coop_geometry = CoopGeometry::Tile16x16;
        let (position, rows) = (4000, 40);
        let pages: Vec<u32> = (0..32).collect();
        for d in [64, 128] {
            if d == 128 && !device_takes(&ctx, WORKGROUP_BYTES) {
                assert!(engine.paged_coop_kernel(&ctx, 128).is_none());
                eprintln!(
                    "thousands_of_small_weights_add_up: heads of 128 left out, the device refuses the kernel"
                );
                continue;
            }
            for (score, size, limit) in [(-18.0_f64, 1.0, 4e-6), (-24.0, 1000.0, 1e-5)] {
                let (mut k, mut v) = (vec![0.0; 32 * PAGE * d], vec![0.5; 32 * PAGE * d]);
                for at in 1..32 * PAGE {
                    k[at * d] = -8.0;
                    let value = |c: usize| size * (1.0 + ((at * 7 + c * 3) % 64) as f32 / 64.0);
                    (0..d).for_each(|c| v[at * d + c] = value(c));
                }
                UnifiedTensor::round_through_f16(&mut v);
                let first = -score as f32 * (d as f32).sqrt() / 8.0;
                let q: Vec<f32> = (0..rows * 2 * d)
                    .map(|i| if i % d == 0 { first } else { 0.0 })
                    .collect();
                let span = PagedSpan {
                    position,
                    rows,
                    first_page: 0,
                    pages: &pages,
                    block: false,
                };
                let table = PagedRows::in_passes(&ctx, &[span], None, (2, d), 10_000).unwrap();
                let shape = [32, 1, PAGE, d];
                let half = |data: &[f32]| UnifiedTensor::from_f32_as_f16(&ctx, data, &shape);
                let out = UnifiedTensor::zeros(&ctx, &[rows, 2, d]);
                let q = UnifiedTensor::new(&ctx, &q, &out.shape);
                let (before, k, v16) = (engine.coop_dispatches(), half(&k), half(&v));
                let done = engine.paged_attention(&ctx, &table, &q, (&k, &v16, 1), &out);
                done.unwrap();
                assert_eq!(engine.coop_dispatches() - before, 1);
                let out = pollster::block_on(out.to_vec(&ctx)).unwrap();
                let weight = score.exp();
                let mut worst = 0.0_f64;
                for (i, got) in out.iter().enumerate() {
                    let (row, c) = (i / (2 * d), i % d);
                    let seen = 1..=position + row;
                    let sum: f64 = seen.clone().map(|at| f64::from(v[at * d + c])).sum();
                    let want = (0.5 + weight * sum) / (1.0 + weight * seen.count() as f64);
                    worst = worst.max((f64::from(*got) - want).abs());
                }
                eprintln!("heads of {d}, scores of {score}: within {worst:.1e}");
                assert!(worst < limit, "heads of {d}, scores of {score}: {worst}");
            }
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn a_refused_kernel_is_no_failed_check() {
        let mut ctx = pollster::block_on(WgpuContext::new());
        let Some(engine) = engine(&ctx) else { return };
        ctx.profile.coop_geometry = CoopGeometry::Tile16x16;
        let check = |d| pollster::block_on(engine.coop_paged_check(&ctx, d)).unwrap();
        for d in [64, 128] {
            if d == 128 && !device_takes(&ctx, WORKGROUP_BYTES) {
                assert!(engine.paged_coop_kernel(&ctx, 128).is_none());
                eprintln!(
                    "a_refused_kernel_is_no_failed_check: heads of 128 left out, the device refuses the kernel"
                );
                continue;
            }
            let got = check(d).unwrap();
            assert!(got.passed() && got.max_abs_err > 0.0, "{got:?}");
        }
        engine.paged.coop.lock().unwrap().insert(128, None);
        assert!(check(128).is_none() && check(64).is_some() && engine.flash_coop_active());
    }
}
