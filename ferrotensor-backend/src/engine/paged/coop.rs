//! Attention of long spans against their pages on cooperative matrices (paged_coop.wgsl).

use super::super::coop::immediate_source;
use super::{to_u32, uniform, Arg, ComputeEngine, Kernel, PagedRows};
use crate::{UnifiedTensor, WgpuContext};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, PoisonError};

/// Rows of a span from which on the cooperative kernel takes them.
pub(super) const MIN_ROWS: usize = 32;

/// Workgroup memory of the kernel. wgpu does not hold a kernel against the device's limit.
const WORKGROUP_BYTES: u32 = 4 * 4608 + 4 * (4352 + 128 + 256);

/// The kernel for heads of `d` values, 64 or 128.
pub(super) fn source(d: usize) -> String {
    let lines = |n: usize, line: &dyn Fn(usize) -> String| -> String {
        (0..n).map(|c| line(c) + "\n").collect()
    };
    let load_a = |name: &str, c: usize, from: &str| {
        let at = c % 4 * 16;
        format!("let {name}{c} = coopLoadT<coop_mat16x16<f16, A>>(&{from}[rb * 72u + {at}u], 72u);")
    };
    let queries = lines(d / 32, &|n| {
        let (col, low) = (n * 64 % d, n * 64 >= d);
        let stage = format!("pc_stage(li, rows, begin / 4u, stride / 4u, {col}u, {low})");
        let loads: String = (4 * n..4 * n + 4)
            .map(|c| load_a("fq", c, "pc_a") + "\n")
            .collect();
        format!("overflow = {stage} || overflow;\nworkgroupBarrier();\n{loads}workgroupBarrier();")
    });
    // All matrices of a product are asked for before its first multiplication.
    let scores = lines(d / 16, &|c| {
        let at = format!("tile + j * {d}u + {}u", c * 16);
        format!("let fb{c} = coopLoad<coop_mat16x16<f16, B>>(&pc_k[{at}], {d}u);")
    }) + &lines(d / 8, &|c| {
        format!("acc0 = coopMultiplyAdd(fq{c}, fb{}, acc0);", c % (d / 16))
    });
    let outputs = lines(4, &|c| {
        let at = format!("tile + {}u + col + n", c * 16 * d);
        format!("let fb{c} = coopLoadT<coop_mat16x16<f16, B>>(&pc_v[{at}], {d}u);")
    }) + &lines(8, &|c| {
        format!("acc0 = coopMultiplyAdd(fa{c}, fb{}, acc0);", c % 4)
    });
    let weights = lines(8, &|c| load_a("fa", c, ["pc_a", "pc_b"][c / 4]));
    include_str!("../../shaders/paged_coop.wgsl")
        .replace("\r\n", "\n")
        .replace("%QUERIES%\n", &queries)
        .replace("%SCORES%\n", &scores)
        .replace("%WEIGHTS%\n", &weights)
        .replace("%OUTPUTS%\n", &outputs)
        .replace("%D%", &d.to_string())
}

impl ComputeEngine {
    /// The kernel for long spans with heads of `d` values against an f16 cache. It is on where
    /// the cooperative attention of a cache in one piece is: the same environment variable,
    /// self-check and guard against overflow switch both.
    pub(super) fn paged_coop_kernel(&self, ctx: &WgpuContext, d: usize) -> Option<Arc<Kernel>> {
        let fits = WORKGROUP_BYTES <= self.small_m_max_bytes;
        if !fits || !matches!(d, 64 | 128) || !self.coop_sixteen() || !self.flash_coop_active() {
            return None;
        }
        let build = || {
            let mut src = source(d);
            if self.immediates {
                src = immediate_source(&src);
            }
            #[cfg(test)]
            if self.coop.as_ref()?.emulated {
                src = super::super::coop::emulate::emulated(&src);
            }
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
                self.run(ctx, kernel, &entries, (1, count.div_ceil(64), heads));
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
    use crate::engine::{coop::Coop, coop::Frag, flash_coop::FlashCoop};
    use crate::{ComputeEngine, PagedRows, UnifiedTensor, WgpuContext};

    fn waves(n: usize, step: f32, spread: f32) -> Vec<f32> {
        (0..n).map(|i| spread * (i as f32 * step).sin()).collect()
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn long_spans_get_what_the_kernel_of_a_page_and_a_row_gives() {
        let ctx = pollster::block_on(WgpuContext::new());
        let mut engine = ComputeEngine::new(&ctx);
        if engine.coop.is_none() {
            engine.coop = Coop::emulating(&ctx);
            let flash = FlashCoop::new_with_env(None, None, Frag::Sixteen, None);
            engine.coop.as_mut().unwrap().flash = Some(flash);
        }
        // More than software Vulkan allows, and it runs there all the same.
        engine.small_m_max_bytes = 48 << 10;
        for (kv_heads, d, window) in [(2, 128, None), (4, 64, None), (1, 128, Some(200))] {
            // Long spans, one of them past a workgroup, between and beside short ones.
            let sizes = [(5, 1, 1), (300, 70, 3), (130, 31, 2), (7, 2, 1), (0, 32, 1)];
            let places: Vec<u32> = (1..9).rev().collect();
            let spans = sizes.map(|(position, rows, pages)| {
                // Behind a window the first pages of a sequence are gone.
                let first_page = window.filter(|_| rows == 70).map_or(0, |_| 2);
                PagedSpan {
                    position: position + first_page * PAGE,
                    rows,
                    first_page,
                    pages: &places[position % 5..][..pages],
                    block: false,
                }
            });
            let rows = PagedRows::in_passes(&ctx, &spans, window, (4, d), 150).unwrap();
            let shape = [9, kv_heads, PAGE, d];
            let size = shape.iter().product();
            let half = |step| {
                let mut data = waves(size, step, 2.0);
                // What no row sees behind the span of 70 rows, in its last page.
                let stale = |i: usize| i / (kv_heads * PAGE * d) == 6 && i / d % PAGE >= 370 - 256;
                let left = data.iter_mut().enumerate().filter(|(i, _)| stale(*i));
                left.for_each(|(_, x)| *x = f32::NAN);
                UnifiedTensor::from_f32_as_f16(&ctx, &data, &shape)
            };
            let (k, v) = (half(1.7), half(2.3));
            // Large scores, which a query rounded to f16 would move.
            let q = UnifiedTensor::new(&ctx, &waves(136 * 4 * d, 0.9, 9.0), &[136, 4, d]);
            let attend = |on: bool| {
                engine.set_flash_coop(on);
                let out = UnifiedTensor::zeros(&ctx, &q.shape);
                let done = engine.paged_attention(&ctx, &rows, &q, (&k, &v, kv_heads), &out);
                done.unwrap();
                pollster::block_on(out.to_vec(&ctx)).unwrap()
            };
            let (want, before) = (attend(false), engine.coop_dispatches());
            let got = attend(true);
            assert_eq!(engine.coop_dispatches() - before, 2);
            let off = want.iter().zip(&got).map(|(a, b)| (a - b).abs());
            let worst = off.fold(0.0, f32::max);
            assert!(worst > 0.0 && worst < 1e-5, "{d} {window:?}: {worst}");
        }
        engine.small_m_max_bytes = 16 << 10;
        assert!(engine.paged_coop_kernel(&ctx, 128).is_none());
    }
}
