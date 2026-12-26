//! Experts for the rows of a step without the host: a layer whose experts are all in
//! slots picks them for every row, sorts the rows by expert and runs them, in one
//! recording (see moe_sort_rows.wgsl).

use super::{
    check_layout, check_shared_gate, kernel_params, kernel_without_zeroing, rows_params,
    ComputeEngine, ExpertEncoding, ExpertSlots, Kernel, MoeBlock, NO_FP4_ROWS, ROWS, ROW_TILE,
};
use crate::engine::muse_layer::{holds, to_u32};
use crate::engine::{immediate_params, uniform};
use crate::{DType, UnifiedTensor, WgpuContext};
use std::sync::OnceLock;

/// The most experts of a layer, and the most a row picks among them, fixed by the shader.
const MAX_EXPERTS: usize = 256;
const MAX_TOP_K: usize = 16;

/// The most rows that are sorted together: more would find few more of the same expert,
/// and the products of their experts take memory.
const ROWS_AT_ONCE: usize = 512;

/// Bit of `mp_params.z` that disables top-k renormalisation (`norm_topk_prob = false`).
const NO_NORM_TOPK_FLAG: u32 = 2;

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

    fn flags(self, norm_topk_prob: bool) -> u32 {
        u32::from(self.shared) | if norm_topk_prob { 0 } else { NO_NORM_TOPK_FLAG }
    }

    fn check(self, slots: &ExpertSlots) -> Result<(), String> {
        let fits = (1..=MAX_TOP_K).contains(&self.top_k) && self.top_k <= self.experts;
        if !fits || self.experts > MAX_EXPERTS || slots.slots < self.logits() {
            return Err(format!(
                "no kernels for {self:?} in {} slots: at most {MAX_TOP_K} of {MAX_EXPERTS} experts",
                slots.slots
            ));
        }
        if slots.hidden == 0 || slots.inter == 0 {
            return Err("expert slots must have positive hidden and inter sizes".to_string());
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
    pick_one: Kernel,
    sort: Kernel,
}

/// The engine's cell for them, or why this device refused them.
pub(in crate::engine) type PickCell = OnceLock<Result<PickKernels, String>>;

fn source() -> String {
    include_str!("../../shaders/moe_sort_rows.wgsl").to_string()
}

/// The most rows (up to [`ROWS_AT_ONCE`]) whose `act` (`[entries, inter]`) and
/// `part` (`[entries, hidden]`) scratch buffers fit within `max_binding_bytes`,
/// where each row produces `each` expert entries.
fn max_rows_for_limit(
    max_binding_bytes: usize,
    each: usize,
    hidden: usize,
    inter: usize,
) -> Result<usize, String> {
    let widest = hidden.max(inter);
    let bytes_per_row = each
        .checked_mul(widest)
        .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| {
            format!("expert scratch size overflows for {each} picks of {hidden} x {inter}")
        })?;
    if bytes_per_row == 0 {
        return Ok(ROWS_AT_ONCE);
    }
    let cap = (max_binding_bytes / bytes_per_row).min(ROWS_AT_ONCE);
    if cap == 0 {
        return Err(format!(
            "one row of {each} experts ({hidden} x {inter}) needs {bytes_per_row} B of scratch, above the {max_binding_bytes} B storage binding limit"
        ));
    }
    Ok(cap)
}

/// [`max_rows_for_limit`] for the storage-binding and buffer-size limits of `ctx`.
fn max_rows_per_chunk(
    ctx: &WgpuContext,
    each: usize,
    hidden: usize,
    inter: usize,
) -> Result<usize, String> {
    let limits = ctx.device.limits();
    let max_bytes = usize::try_from(
        limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size),
    )
    .unwrap_or(usize::MAX);
    max_rows_for_limit(max_bytes, each, hidden, inter)
}

/// The single-slot `RowBatch` table for `rows` consecutive rows starting at `first`
/// that all visit slot 0 once (used to batch the shared expert across a chunk).
fn shared_rows_table(first: usize, rows: usize) -> Result<(usize, usize, usize, Vec<u32>), String> {
    let tiles = rows.div_ceil(ROW_TILE);
    let entry_rows = 3 * tiles;
    let row_offsets = entry_rows + rows;
    let row_entries = row_offsets + rows + 1;
    let mut table = Vec::with_capacity(row_entries + rows);
    for t in 0..tiles {
        let start = t * ROW_TILE;
        let count = ROW_TILE.min(rows - start);
        table.extend([0, to_u32(start)?, to_u32(count)?]);
    }
    for r in 0..rows {
        table.push(to_u32(first + r)?);
    }
    for r in 0..=rows {
        table.push(to_u32(row_entries + r)?);
    }
    for r in 0..rows {
        table.push(to_u32(r)?);
    }
    Ok((tiles, entry_rows, row_offsets, table))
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
                pick_one: kernel_without_zeroing(ctx, &module, "moe_pick_one"),
                sort: kernel_without_zeroing(ctx, &module, "moe_sort_rows"),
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
        max_rows_per_chunk(ctx, picks.each(), slots.hidden, slots.inter)?;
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
        self.moe_routed_rows_with(ctx, slots, picks, (true, false), (logits, x), out)
    }

    /// [`moe_routed_rows`](Self::moe_routed_rows) with explicit `norm_topk_prob` (when
    /// `false`, picked weights are divided by the softmax sum over all `picks.experts`)
    /// and `accumulate` (when `true`, adds into `out` instead of overwriting it).
    ///
    /// # Errors
    /// As [`moe_routed_rows`](Self::moe_routed_rows).
    pub fn moe_routed_rows_with(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        picks: RowPicks,
        (norm_topk_prob, accumulate): (bool, bool),
        (logits, x): (&UnifiedTensor, &UnifiedTensor),
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        picks.check(slots)?;
        let rows = x.shape.iter().product::<usize>() / slots.hidden;
        holds("the rows", x, rows * slots.hidden)?;
        holds("the router logits", logits, rows * picks.logits())?;
        holds("the output", out, rows * slots.hidden)?;
        let step = max_rows_per_chunk(ctx, picks.each(), slots.hidden, slots.inter)?;
        let used = (0..to_u32(picks.logits())?).collect();
        let _slots = slots.record(used)?;
        for first in (0..rows).step_by(step) {
            let part = (first, step.min(rows - first));
            self.routed_part(
                ctx,
                slots,
                picks,
                (norm_topk_prob, accumulate),
                (logits, x),
                (part, out),
            )?;
        }
        Ok(())
    }

    /// Whether this device runs [`moe_block_routed_rows`](Self::moe_block_routed_rows)
    /// for `block` when all routed experts sit in `block.experts` in identity order.
    ///
    /// # Errors
    /// Why it does not.
    pub fn moe_block_routed_rows_ready(
        &self,
        ctx: &WgpuContext,
        block: &MoeBlock<'_>,
    ) -> Result<(), String> {
        if block.skip_beta != 0.0 {
            return Err(format!(
                "device routing does not skip experts (skip_beta {})",
                block.skip_beta
            ));
        }
        let h = block.experts.hidden;
        if h == 0 {
            return Err("the routed experts must have positive hidden size".to_string());
        }
        if block.shared.hidden != h {
            return Err(format!(
                "the shared expert has hidden {}, the routed ones {h}",
                block.shared.hidden
            ));
        }
        let &[experts, router_h] = &block.router.shape[..] else {
            return Err(format!(
                "the router must be [experts, hidden], not {:?}",
                block.router.shape
            ));
        };
        if router_h != h {
            return Err(format!(
                "a router [{experts}, {router_h}] does not fit hidden {h}"
            ));
        }
        if !matches!(block.router.dtype, DType::FP16 | DType::FP32) {
            return Err(format!("the router cannot be {:?}", block.router.dtype));
        }
        if block.shared.slots == 0 {
            return Err("the shared expert needs at least one slot".to_string());
        }
        check_shared_gate(block.shared, block.shared_gate)?;
        if block.shared.encoding == ExpertEncoding::Fp4 {
            return Err(NO_FP4_ROWS.to_string());
        }
        check_layout(block.shared)?;
        max_rows_per_chunk(ctx, 1, h, block.shared.inter)?;
        let picks = RowPicks {
            experts,
            top_k: block.top_k,
            shared: false,
        };
        self.moe_routed_rows_ready(ctx, block.experts, picks)?;
        self.moe_kernels_checked(ctx).map(|_| ())
    }

    /// Runs a full [`MoeBlock`] whose routed experts are all resident in identity slot
    /// order (`slot e == expert e`) across `[rows, hidden]` without any host readback:
    /// computes router logits, top-k softmax (`block.norm_topk_prob`), the gated shared
    /// expert (which may have its own intermediate size and encoding) and the routed
    /// experts on the device.
    ///
    /// # Errors
    /// When `x` or `out` does not hold `rows * hidden` `f32` values, when a slot is held
    /// by [`SlotMemory`](crate::SlotMemory), and as
    /// [`moe_block_routed_rows_ready`](Self::moe_block_routed_rows_ready).
    pub fn moe_block_routed_rows(
        &self,
        ctx: &WgpuContext,
        block: &MoeBlock<'_>,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        self.moe_block_routed_rows_ready(ctx, block)?;
        let h = block.experts.hidden;
        let &[experts, _] = &block.router.shape[..] else {
            return Err("the router must be [experts, hidden]".to_string());
        };
        let rows = x.shape.iter().product::<usize>() / h;
        holds("the rows", x, rows * h)?;
        holds("the output", out, rows * h)?;
        if rows == 0 {
            return Ok(());
        }
        let picks = RowPicks {
            experts,
            top_k: block.top_k,
            shared: false,
        };
        let x2 = x.reshaped(&[rows, h]);
        let logits = self.moe_router_logits(ctx, block.router, &x2)?;
        let _routed = block.experts.record((0..to_u32(experts)?).collect())?;
        if rows == 1 {
            return self.routed_one_row(ctx, block, picks, (&logits, &x2), out);
        }
        let step = max_rows_per_chunk(ctx, picks.each(), h, block.experts.inter)?
            .min(max_rows_per_chunk(ctx, 1, h, block.shared.inter)?);
        let _shared = block.shared.record(vec![0])?;
        for first in (0..rows).step_by(step) {
            let part = (first, step.min(rows - first));
            self.shared_rows_part(ctx, block.shared, block.shared_gate, &x2, (part, out))?;
            self.routed_part(
                ctx,
                block.experts,
                picks,
                (block.norm_topk_prob, true),
                (&logits, &x2),
                (part, out),
            )?;
        }
        Ok(())
    }

    /// Single-row (`rows == 1`) fast path for [`moe_block_routed_rows`](Self::moe_block_routed_rows):
    /// ranks router logits on the device with `moe_pick_one` and runs the one-row decode
    /// kernels without sorting or host readback.
    fn routed_one_row(
        &self,
        ctx: &WgpuContext,
        block: &MoeBlock<'_>,
        picks: RowPicks,
        (logits, x): (&UnifiedTensor, &UnifiedTensor),
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        let kernels = self.pick_kernels(ctx)?;
        let k = block.top_k;
        let ids = UnifiedTensor::empty(ctx, &[2 * k]);
        let weights = UnifiedTensor::empty(ctx, &[k]);
        let words = [
            to_u32(picks.experts)?,
            to_u32(k)?,
            picks.flags(block.norm_topk_prob),
            0,
        ];
        let params = uniform(ctx, bytemuck::cast_slice(&words));
        self.run(
            ctx,
            &kernels.pick_one,
            &[
                (0, logits.buffer()),
                (1, ids.buffer()),
                (2, &params),
                (4, weights.buffer()),
            ],
            (1, 1, 1),
        );
        let shared = (block.shared, block.shared_gate);
        if self.experts_and_shared_ids(ctx, block.experts, shared, x, 0, &ids, k, &weights, out)? {
            return Ok(());
        }
        self.shared_expert(ctx, block.shared, block.shared_gate, x, 0, out, false)?;
        let act = UnifiedTensor::empty(ctx, &[k * block.experts.inter]);
        self.gate_up_ids(ctx, block.experts, x, 0, &ids, k, &act)?;
        self.down_ids(ctx, block.experts, 0, &ids, k, &act, &weights, out, true)
    }

    /// Runs `shared` (1 slot, with its sigmoid `shared_gate`) across `[rows, hidden]`
    /// without host interaction, writing `out[0..rows]`.
    ///
    /// # Errors
    /// When `shared` has no slot, `shared_gate` is not `hidden` `f32` values, `x` or
    /// `out` does not hold `rows * hidden` `f32` values, or this device lacks the rows
    /// kernels.
    pub fn moe_shared_rows(
        &self,
        ctx: &WgpuContext,
        shared: &ExpertSlots,
        shared_gate: &UnifiedTensor,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        if shared.slots == 0 {
            return Err("the shared expert needs at least one slot".to_string());
        }
        check_shared_gate(shared, shared_gate)?;
        if shared.encoding == ExpertEncoding::Fp4 {
            return Err(NO_FP4_ROWS.to_string());
        }
        check_layout(shared)?;
        let h = shared.hidden;
        let rows = x.shape.iter().product::<usize>() / h;
        holds("the rows", x, rows * h)?;
        holds("the output", out, rows * h)?;
        if rows == 0 {
            return Ok(());
        }
        let step = max_rows_per_chunk(ctx, 1, h, shared.inter)?;
        let x2 = x.reshaped(&[rows, h]);
        let _shared = shared.record(vec![0])?;
        for first in (0..rows).step_by(step) {
            let part = (first, step.min(rows - first));
            self.shared_rows_part(ctx, shared, shared_gate, &x2, (part, out))?;
        }
        Ok(())
    }

    /// Runs `shared` (1 slot, with its sigmoid `shared_gate`) across `rows` rows from
    /// `first`, writing `out[first..first + rows]`.
    fn shared_rows_part(
        &self,
        ctx: &WgpuContext,
        shared: &ExpertSlots,
        shared_gate: &UnifiedTensor,
        x: &UnifiedTensor,
        ((first, rows), out): ((usize, usize), &UnifiedTensor),
    ) -> Result<(), String> {
        let (moe, by_expert) = (self.moe_kernels_checked(ctx)?, self.moe_rows_kernels(ctx)?);
        let h = shared.hidden;
        let gates = UnifiedTensor::empty(ctx, &[rows]);
        let mut words = [0u32; 16];
        [words[0], words[2], words[3]] = [to_u32(h)?, 1, to_u32(first * h)?];
        let gate_params = kernel_params(ctx, &words);
        self.run(
            ctx,
            &moe.scalar_gate,
            &[
                (0, &gate_params),
                (1, x.buffer()),
                (7, gates.buffer()),
                (8, shared_gate.buffer()),
            ],
            (1, to_u32(rows)?, 1),
        );
        let (tiles, entry_rows, row_offsets, table_words) = shared_rows_table(first, rows)?;
        let table = UnifiedTensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&table_words),
            &[table_words.len()],
        );
        let act = UnifiedTensor::empty(ctx, &[rows, shared.inter]);
        let part = UnifiedTensor::empty(ctx, &[rows, h]);
        let params = rows_params(ctx, shared, entry_rows, 0, false)?;
        let (gate_up, down, binding) = match shared.encoding {
            ExpertEncoding::F16 => (&by_expert.gate_up, &by_expert.down, 2),
            ExpertEncoding::Q4 { .. } => (&by_expert.gate_up_q4, &by_expert.down_q4, 10),
            ExpertEncoding::Fp4 => return Err(NO_FP4_ROWS.to_string()),
        };
        let held = shared.weights.buffer();
        let tiles_u32 = to_u32(tiles)?;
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
            (to_u32(shared.inter.div_ceil(ROWS))?, tiles_u32, 1),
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
            (to_u32(h.div_ceil(ROWS))?, tiles_u32, 1),
        );
        let combine_params = rows_params(ctx, shared, row_offsets, first, false)?;
        self.run(
            ctx,
            &by_expert.combine,
            &[
                (0, &combine_params),
                (6, gates.buffer()),
                (9, out.buffer()),
                (11, table.buffer()),
                (12, part.buffer()),
            ],
            (to_u32(h.div_ceil(256))?, to_u32(rows)?, 1),
        );
        Ok(())
    }

    /// [`moe_routed_rows_with`](Self::moe_routed_rows_with) for `rows` rows from `first`.
    fn routed_part(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        picks: RowPicks,
        (norm_topk_prob, accumulate): (bool, bool),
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
            picks.flags(norm_topk_prob),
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
            ExpertEncoding::Q4 { .. } => (&by_expert.gate_up_q4, &by_expert.down_q4, 10),
            ExpertEncoding::Fp4 => return Err(NO_FP4_ROWS.to_string()),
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
        let params = rows_params(ctx, slots, row_offsets, first, accumulate)?;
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

    #[test]
    fn row_chunks_stay_within_the_storage_binding_limit() {
        let mib_128 = 128 << 20;
        // Qwen4-35B (hidden = 2048, inter = 512, top_k = 8): 64 KiB/row -> full 512 rows.
        assert_eq!(max_rows_for_limit(mib_128, 8, 2048, 512), Ok(ROWS_AT_ONCE));
        // Wide shape (hidden = 8192, inter = 4096, top_k = 16): 512 KiB/row -> clamped to 256 rows.
        assert_eq!(max_rows_for_limit(mib_128, 16, 8192, 4096), Ok(256));
        // Asymmetric inter > hidden (hidden = 2048, inter = 16384, top_k = 16): 1 MiB/row -> 128 rows.
        assert_eq!(max_rows_for_limit(mib_128, 16, 2048, 16384), Ok(128));
        // Single row larger than the binding limit fails cleanly.
        assert!(max_rows_for_limit(32 * 1024, 8, 2048, 512).is_err());
    }
}
