//! Experts for the rows of a step without the host: a layer whose experts are all in
//! slots picks them for every row, sorts the rows by expert and runs them, in one
//! recording (see moe_sort_rows.wgsl).

use super::{
    check_layout, kernel_without_zeroing, rows_params, ComputeEngine, ExpertEncoding, ExpertSlots,
    Kernel, NO_FP4_ROWS, ROWS, ROW_TILE,
};
use crate::engine::muse_layer::{holds, to_u32};
use crate::engine::{immediate_params, uniform};
use crate::{UnifiedTensor, WgpuContext};
use std::sync::OnceLock;

/// The most experts of a layer, and the most a row picks among them, fixed by the shader.
const MAX_EXPERTS: usize = 256;
const MAX_TOP_K: usize = 16;

/// The most rows that are sorted together: more would find few more of the same expert,
/// and the products of their experts take memory.
const ROWS_AT_ONCE: usize = 512;

/// How the rows of a layer choose their experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowPicks {
    /// The experts that a row chooses from, in the first slots, expert `e` in slot `e`.
    pub experts: usize,
    /// The experts of a row, those with the largest logits, with the softmax over these as
    /// their weights.
    pub top_k: usize,
    /// Whether the slot after them has an expert for every row, whose weight is the
    /// sigmoid of one more logit.
    pub shared: bool,
}

impl RowPicks {
    /// The logits of a row.
    fn logits(self) -> usize {
        self.experts + usize::from(self.shared)
    }

    /// The experts that a row runs.
    fn each(self) -> usize {
        self.top_k + usize::from(self.shared)
    }

    fn check(self, slots: &ExpertSlots) -> Result<(), String> {
        let fits = (1..=MAX_TOP_K).contains(&self.top_k) && self.top_k <= self.experts;
        if !fits || self.experts > MAX_EXPERTS || slots.slots < self.logits() {
            return Err(format!(
                "no kernels for {self:?} in {} slots: at most {MAX_TOP_K} of {MAX_EXPERTS} experts",
                slots.slots
            ));
        }
        if slots.encoding == ExpertEncoding::Fp4 {
            return Err(NO_FP4_ROWS.to_string());
        }
        check_layout(slots)
    }
}

/// The kernels of moe_sort_rows.wgsl.
pub(in crate::engine) struct PickKernels {
    pick: Kernel,
    sort: Kernel,
}

/// The engine's cell for them, or why this device refused them.
pub(in crate::engine) type PickCell = OnceLock<Result<PickKernels, String>>;

fn source() -> String {
    include_str!("../../shaders/moe_sort_rows.wgsl").to_string()
}

impl ComputeEngine {
    fn pick_kernels(&self, ctx: &WgpuContext) -> Result<&PickKernels, String> {
        let compile = || {
            let mut src = source();
            if self.immediates {
                src = immediate_params(&src);
            }
            let checks = ctx.shader_checks();
            let module = ctx.catch_errors(|| checks.module(&ctx.device, "moe_sort_rows", src))?;
            ctx.catch_errors(|| PickKernels {
                pick: kernel_without_zeroing(ctx, &module, "moe_pick_rows"),
                // It counts from the zeros that workgroup memory starts with.
                sort: Kernel::new(ctx, &module, "moe_sort_rows"),
            })
        };
        let built = self.moe_picks.get_or_init(compile).as_ref();
        built.map_err(|e| format!("this device cannot sort rows by their experts: {e}"))
    }

    /// Whether this device runs [`moe_routed_rows`](Self::moe_routed_rows) for `slots`.
    ///
    /// # Errors
    /// Why it does not.
    pub fn moe_routed_rows_ready(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        picks: RowPicks,
    ) -> Result<(), String> {
        picks.check(slots)?;
        self.moe_rows_kernels(ctx)?;
        self.pick_kernels(ctx).map(|_| ())
    }

    /// The experts of every row of `x` (`[rows, hidden]`): `out[row]` is the sum of what
    /// the experts that `picks` takes by the row's `logits` make of it, each times its
    /// weight. Rows that pick the same expert read its weights together. Nothing waits for
    /// the host.
    ///
    /// # Errors
    /// When a tensor has the wrong size, and as
    /// [`moe_routed_rows_ready`](Self::moe_routed_rows_ready). Nothing is recorded then.
    pub fn moe_routed_rows(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        picks: RowPicks,
        (logits, x): (&UnifiedTensor, &UnifiedTensor),
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        picks.check(slots)?;
        let rows = x.shape.iter().product::<usize>() / slots.hidden;
        holds("the rows", x, rows * slots.hidden)?;
        holds("the router logits", logits, rows * picks.logits())?;
        holds("the output", out, rows * slots.hidden)?;
        let used = (0..to_u32(picks.logits())?).collect();
        let _slots = slots.record(used)?;
        for first in (0..rows).step_by(ROWS_AT_ONCE) {
            let part = (first, ROWS_AT_ONCE.min(rows - first));
            self.routed_part(ctx, slots, picks, (logits, x), (part, out))?;
        }
        Ok(())
    }

    /// [`moe_routed_rows`](Self::moe_routed_rows) for `rows` rows from `first`.
    fn routed_part(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        picks: RowPicks,
        (logits, x): (&UnifiedTensor, &UnifiedTensor),
        ((first, rows), out): ((usize, usize), &UnifiedTensor),
    ) -> Result<(), String> {
        let (kernels, by_expert) = (self.pick_kernels(ctx)?, self.moe_rows_kernels(ctx)?);
        let (each, all) = (picks.each(), picks.logits());
        let entries = rows * each;
        // A tile of every slot may be left with fewer rows than it takes.
        let tiles = entries.min(entries.div_ceil(ROW_TILE) + all);
        let entry_rows = 3 * tiles;
        let row_offsets = entry_rows + entries;
        let row_entries = row_offsets + rows + 1;
        let empty = |shape: &[usize]| UnifiedTensor::empty(ctx, shape);
        let picked = empty(&[rows, each, 2]);
        let (table, weights) = (empty(&[row_entries + entries]), empty(&[entries]));
        let words = [
            to_u32(picks.experts)?,
            to_u32(picks.top_k)?,
            u32::from(picks.shared),
            to_u32(first)?,
        ];
        let params = uniform(ctx, bytemuck::cast_slice(&words));
        self.run(
            ctx,
            &kernels.pick,
            &[(0, logits.buffer()), (1, picked.buffer()), (2, &params)],
            (to_u32(rows)?, 1, 1),
        );
        let words = [
            rows,
            each,
            all,
            tiles,
            first,
            entry_rows,
            row_offsets,
            row_entries,
        ];
        let words = words
            .map(to_u32)
            .into_iter()
            .collect::<Result<Vec<u32>, _>>()?;
        let params = uniform(ctx, bytemuck::cast_slice(&words));
        self.run(
            ctx,
            &kernels.sort,
            &[
                (0, picked.buffer()),
                (1, table.buffer()),
                (2, weights.buffer()),
                (3, &params),
            ],
            (1, 1, 1),
        );
        let act = empty(&[entries, slots.inter]);
        let part = empty(&[entries, slots.hidden]);
        let params = rows_params(ctx, slots, entry_rows, 0, false)?;
        let (gate_up, down, binding) = match slots.encoding {
            ExpertEncoding::F16 => (&by_expert.gate_up, &by_expert.down, 2),
            _ => (&by_expert.gate_up_q4, &by_expert.down_q4, 10),
        };
        let held = slots.weights.buffer();
        let tiles = to_u32(tiles)?;
        self.run(
            ctx,
            gate_up,
            &[
                (0, &params),
                (1, x.buffer()),
                (binding, held),
                (4, act.buffer()),
                (11, table.buffer()),
            ],
            (to_u32(slots.inter.div_ceil(ROWS))?, tiles, 1),
        );
        self.run(
            ctx,
            down,
            &[
                (0, &params),
                (binding, held),
                (5, act.buffer()),
                (11, table.buffer()),
                (12, part.buffer()),
            ],
            (to_u32(slots.hidden.div_ceil(ROWS))?, tiles, 1),
        );
        let params = rows_params(ctx, slots, row_offsets, first, false)?;
        self.run(
            ctx,
            &by_expert.combine,
            &[
                (0, &params),
                (6, weights.buffer()),
                (9, out.buffer()),
                (11, table.buffer()),
                (12, part.buffer()),
            ],
            (to_u32(slots.hidden.div_ceil(256))?, to_u32(rows)?, 1),
        );
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn the_kernels_are_valid_with_and_without_immediates() {
        for src in [source(), immediate_params(&source())] {
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(module) => module,
                Err(e) => panic!("{}", e.emit_to_string(&src)),
            };
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::IMMEDIATES,
            );
            if let Err(e) = validator.validate(&module) {
                panic!("{}", e.emit_to_string(&src));
            }
        }
        assert!(source().contains(&format!("const MS_TILE: u32 = {ROW_TILE}u;")));
        assert!(source().contains(&format!("const MS_EXPERTS: u32 = {MAX_EXPERTS}u;")));
        assert!(source().contains(&format!("const MS_TOP_K: u32 = {MAX_TOP_K}u;")));
    }
}
