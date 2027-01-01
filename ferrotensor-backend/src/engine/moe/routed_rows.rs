//! Experts for the rows of a step without the host: a layer whose experts are all in
//! slots picks them for every row, sorts the rows by expert and runs them, in one
//! recording (see moe_sort_rows.wgsl).

use super::{
    check_layout, check_shared_gate, kernel_params, kernel_without_zeroing, rows_params,
    ComputeEngine, CoopRowsKernels, ExpertEncoding, ExpertSlots, Kernel, MoeBlock, Params,
    RowsKernels, ROWS, ROW_TILE,
};
use crate::engine::{check_workgroups, holds, immediate_params, to_u32, uniform};
use crate::{DType, UnifiedTensor, WgpuContext};
use std::sync::OnceLock;

/// Rows per entry tile of the cooperative-matrix Q4 rows kernels (`moe_sort_rows_16`).
const ROW_TILE_COOP: usize = 16;

/// The most experts of a layer, and the most a row picks among them, fixed by the shader.
const MAX_EXPERTS: usize = 256;
const MAX_TOP_K: usize = 16;

/// The most rows that are sorted together in one pass; [`max_rows_for_limit`]
/// clamps further when device storage bindings are smaller (such as 16-row or
/// 256-row chunks).
const ROWS_AT_ONCE: usize = 1024;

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
        check_layout(slots)
    }
}

/// The kernels of moe_sort_rows.wgsl.
pub(in crate::engine) struct PickKernels {
    pick: Kernel,
    pick_one: Kernel,
    sort: Kernel,
    sort_16: Kernel,
}

/// The engine's cell for them, or why this device refused them.
pub(in crate::engine) type PickCell = OnceLock<Result<PickKernels, String>>;

fn source() -> String {
    format!(
        "{}\n{}",
        crate::engine::moe_route_gpu::ROUTE_FP64_COMMON,
        include_str!("../../shaders/moe_sort_rows.wgsl")
    )
    .replace("\r\n", "\n")
}

/// Compute dispatch grid `(x, y, z)`.
type Grid = (u32, u32, u32);

/// Validates and returns the `(gate_up, down)` dispatch grids for
/// [`ComputeEngine::run_expert_rows_pair`].
fn expert_rows_groups(
    slots: &ExpertSlots,
    tiles: u32,
    coop_q4: bool,
    max_wg: u32,
) -> Result<(Grid, Grid), String> {
    let (gu_div, dn_div) = if coop_q4 { (32, 64) } else { (ROWS, ROWS) };
    let gate_up = check_workgroups((to_u32(slots.inter.div_ceil(gu_div))?, tiles, 1), max_wg)?;
    let down = check_workgroups((to_u32(slots.hidden.div_ceil(dn_div))?, tiles, 1), max_wg)?;
    Ok((gate_up, down))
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
    let max_bytes = usize::try_from(ctx.max_storage_binding_bytes()).unwrap_or(usize::MAX);
    max_rows_for_limit(max_bytes, each, hidden, inter)
}

/// The single-slot `RowBatch` table for `rows` consecutive rows starting at `first`
/// that all visit slot 0 once, cut into tiles of `tile_rows` entries (used to batch
/// the shared expert across a chunk).
fn shared_rows_table(
    first: usize,
    rows: usize,
    tile_rows: usize,
) -> Result<(usize, usize, usize, Vec<u32>), String> {
    let tiles = rows.div_ceil(tile_rows);
    let entry_rows = 3 * tiles;
    let row_offsets = entry_rows + rows;
    let row_entries = row_offsets + rows + 1;
    let mut table = Vec::with_capacity(row_entries + rows);
    for t in 0..tiles {
        let start = t * tile_rows;
        let count = tile_rows.min(rows - start);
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
                sort_16: kernel_without_zeroing(ctx, &module, "moe_sort_rows_16"),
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
        // The kernels without cooperative matrices take the most workgroups for a width.
        let max_wg = ctx.device.limits().max_compute_workgroups_per_dimension;
        expert_rows_groups(slots, 1, false, max_wg)?;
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
        self.moe_routed_rows_with_coop_mode(
            ctx,
            slots,
            picks,
            (norm_topk_prob, accumulate, None),
            (logits, x),
            out,
        )
    }

    /// Internal entry point for self-check dispatch with an explicit
    /// `coop_override` (`Some(true)` forces cooperative Q4 rows kernels without
    /// touching shared engine atomics, `Some(false)` forces scalar kernels, and
    /// `None` uses the engine's live routing policy).
    pub(crate) fn moe_routed_rows_with_coop_mode(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        picks: RowPicks,
        (norm_topk_prob, accumulate, coop_override): (bool, bool, Option<bool>),
        (logits, x): (&UnifiedTensor, &UnifiedTensor),
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        picks.check(slots)?;
        let rows = x.shape.iter().product::<usize>() / slots.hidden;
        holds("the rows", x, rows * slots.hidden)?;
        holds("the router logits", logits, rows * picks.logits())?;
        holds("the output", out, rows * slots.hidden)?;
        ctx.check_storage_buffer(x.buffer(), "moe_routed_rows input x")?;
        ctx.check_storage_buffer(logits.buffer(), "moe_routed_rows router logits")?;
        ctx.check_storage_buffer(out.buffer(), "moe_routed_rows output")?;
        ctx.check_storage_buffer(slots.weights.buffer(), "moe_routed_rows expert slots")?;
        let step = max_rows_per_chunk(ctx, picks.each(), slots.hidden, slots.inter)?;
        let used = (0..to_u32(picks.logits())?).collect();
        let _slots = slots.record(used)?;
        for first in (0..rows).step_by(step) {
            let part = (first, step.min(rows - first));
            self.routed_part(
                ctx,
                slots,
                picks,
                (norm_topk_prob, accumulate, coop_override),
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
        if x.buffer() == out.buffer() {
            return Err("moe_block_routed_rows output cannot alias input x".to_string());
        }
        ctx.check_storage_buffer(x.buffer(), "moe_block_routed_rows input x")?;
        ctx.check_storage_buffer(out.buffer(), "moe_block_routed_rows output")?;
        ctx.check_storage_buffer(block.router.buffer(), "moe_block_routed_rows router")?;
        ctx.check_storage_buffer(
            block.shared_gate.buffer(),
            "moe_block_routed_rows shared_gate",
        )?;
        ctx.check_storage_buffer(
            block.experts.weights.buffer(),
            "moe_block_routed_rows expert slots",
        )?;
        ctx.check_storage_buffer(
            block.shared.weights.buffer(),
            "moe_block_routed_rows shared slots",
        )?;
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
                (block.norm_topk_prob, true, None),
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
        check_layout(shared)?;
        let h = shared.hidden;
        let rows = x.shape.iter().product::<usize>() / h;
        holds("the rows", x, rows * h)?;
        holds("the output", out, rows * h)?;
        ctx.check_storage_buffer(x.buffer(), "moe_shared_rows input x")?;
        ctx.check_storage_buffer(out.buffer(), "moe_shared_rows output")?;
        ctx.check_storage_buffer(shared_gate.buffer(), "moe_shared_rows shared_gate")?;
        ctx.check_storage_buffer(shared.weights.buffer(), "moe_shared_rows shared slots")?;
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
        let coop_q4 = matches!(shared.encoding, ExpertEncoding::Q4 { .. })
            .then(|| {
                self.moe_coop_rows_kernels(ctx)
                    .zip(self.coop_overflow_counter())
            })
            .flatten();
        let tile_rows = if coop_q4.is_some() {
            ROW_TILE_COOP
        } else {
            ROW_TILE
        };
        let max_wg = ctx.device.limits().max_compute_workgroups_per_dimension;
        let gate_groups = check_workgroups((1, to_u32(rows)?, 1), max_wg)?;
        let (tiles, entry_rows, row_offsets, table_words) =
            shared_rows_table(first, rows, tile_rows)?;
        let tiles_u32 = to_u32(tiles)?;
        let expert_groups = expert_rows_groups(shared, tiles_u32, coop_q4.is_some(), max_wg)?;
        let combine_groups =
            check_workgroups((to_u32(h.div_ceil(256))?, to_u32(rows)?, 1), max_wg)?;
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
            gate_groups,
        );
        let table = UnifiedTensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&table_words),
            &[table_words.len()],
        );
        let act = UnifiedTensor::empty(ctx, &[rows, shared.inter]);
        let part = UnifiedTensor::empty(ctx, &[rows, h]);
        let params = rows_params(ctx, shared, entry_rows, 0, false)?;
        self.run_expert_rows_pair(
            ctx,
            shared,
            by_expert,
            coop_q4,
            (&params, x, &act, &part, &table),
            expert_groups,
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
            combine_groups,
        );
        Ok(())
    }

    /// [`moe_routed_rows_with`](Self::moe_routed_rows_with) for `rows` rows from `first`.
    fn routed_part(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        picks: RowPicks,
        (norm_topk_prob, accumulate, coop_override): (bool, bool, Option<bool>),
        (logits, x): (&UnifiedTensor, &UnifiedTensor),
        ((first, rows), out): ((usize, usize), &UnifiedTensor),
    ) -> Result<(), String> {
        let (kernels, by_expert) = (self.pick_kernels(ctx)?, self.moe_rows_kernels(ctx)?);
        let coop_q4 = matches!(slots.encoding, ExpertEncoding::Q4 { .. })
            .then(|| match coop_override {
                Some(false) => None,
                Some(true) => self
                    .moe_coop_rows_kernels_unchecked(ctx)
                    .zip(self.coop_overflow_counter()),
                None => self
                    .moe_coop_rows_kernels(ctx)
                    .zip(self.coop_overflow_counter()),
            })
            .flatten();
        let tile_rows = if coop_q4.is_some() {
            ROW_TILE_COOP
        } else {
            ROW_TILE
        };
        let (each, all) = (picks.each(), picks.logits());
        let entries = rows * each;
        // A tile of every slot may be left with fewer rows than it takes.
        let tiles = entries.min(entries.div_ceil(tile_rows) + all);
        let entry_rows = 3 * tiles;
        let row_offsets = entry_rows + entries;
        let row_entries = row_offsets + rows + 1;
        let max_wg = ctx.device.limits().max_compute_workgroups_per_dimension;
        let pick_groups = check_workgroups((to_u32(rows)?, 1, 1), max_wg)?;
        let tiles_u32 = to_u32(tiles)?;
        let expert_groups = expert_rows_groups(slots, tiles_u32, coop_q4.is_some(), max_wg)?;
        let combine_groups = check_workgroups(
            (to_u32(slots.hidden.div_ceil(256))?, to_u32(rows)?, 1),
            max_wg,
        )?;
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
            pick_groups,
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
        let sort_kernel = if coop_q4.is_some() {
            &kernels.sort_16
        } else {
            &kernels.sort
        };
        self.run(
            ctx,
            sort_kernel,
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
        self.run_expert_rows_pair(
            ctx,
            slots,
            by_expert,
            coop_q4,
            (&params, x, &act, &part, &table),
            expert_groups,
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
            combine_groups,
        );
        Ok(())
    }

    /// Dispatches the gate-up and down rows kernels for `slots`, routing Q4 to
    /// the 16x16 cooperative-matrix rows pair when `coop_q4` is present.
    fn run_expert_rows_pair(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        by_expert: &RowsKernels,
        coop_q4: Option<(&CoopRowsKernels, &UnifiedTensor)>,
        (params, x, act, part, table): (
            &Params,
            &UnifiedTensor,
            &UnifiedTensor,
            &UnifiedTensor,
            &UnifiedTensor,
        ),
        (gate_up_groups, down_groups): (Grid, Grid),
    ) {
        let held = slots.weights.buffer();
        if let Some((coop_rows, ov)) = coop_q4 {
            self.run(
                ctx,
                &coop_rows.gate_up_q4,
                &[
                    (0, params),
                    (1, x.buffer()),
                    (4, act.buffer()),
                    (10, held),
                    (11, table.buffer()),
                    (13, ov.buffer()),
                ],
                gate_up_groups,
            );
            self.run(
                ctx,
                &coop_rows.down_q4,
                &[
                    (0, params),
                    (5, act.buffer()),
                    (10, held),
                    (11, table.buffer()),
                    (12, part.buffer()),
                    (13, ov.buffer()),
                ],
                down_groups,
            );
        } else {
            let (gate_up, down, binding) = match slots.encoding {
                ExpertEncoding::F16 => (&by_expert.gate_up, &by_expert.down, 2),
                ExpertEncoding::Q4 { .. } => (&by_expert.gate_up_q4, &by_expert.down_q4, 10),
            };
            self.run(
                ctx,
                gate_up,
                &[
                    (0, params),
                    (1, x.buffer()),
                    (binding, held),
                    (4, act.buffer()),
                    (11, table.buffer()),
                ],
                gate_up_groups,
            );
            self.run(
                ctx,
                down,
                &[
                    (0, params),
                    (binding, held),
                    (5, act.buffer()),
                    (11, table.buffer()),
                    (12, part.buffer()),
                ],
                down_groups,
            );
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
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
        // Qwen4-35B (hidden = 2048, inter = 512, top_k = 8): 64 KiB/row -> full 1024 rows.
        assert_eq!(max_rows_for_limit(mib_128, 8, 2048, 512), Ok(ROWS_AT_ONCE));
        // Wide shape (hidden = 8192, inter = 4096, top_k = 16): 512 KiB/row -> clamped to 256 rows.
        assert_eq!(max_rows_for_limit(mib_128, 16, 8192, 4096), Ok(256));
        // Asymmetric inter > hidden (hidden = 2048, inter = 16384, top_k = 16): 1 MiB/row -> 128 rows.
        assert_eq!(max_rows_for_limit(mib_128, 16, 2048, 16384), Ok(128));
        // Single row larger than the binding limit fails cleanly.
        assert!(max_rows_for_limit(32 * 1024, 8, 2048, 512).is_err());
    }

    #[test]
    fn coop_moe_kernels_validate_in_naga() {
        assert_eq!(super::super::COOP_ROWS_WORKGROUP_BYTES, 15_888);
        let raw = super::super::COOP_ROWS_SOURCE.replace("\r\n", "\n");
        let imm = crate::engine::coop::immediate_source(&raw);
        let base_caps = naga::valid::Capabilities::COOPERATIVE_MATRIX
            | naga::valid::Capabilities::SHADER_FLOAT16
            | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        for (src, caps) in [
            (raw, base_caps),
            (imm, base_caps | naga::valid::Capabilities::IMMEDIATES),
        ] {
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(module) => module,
                Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
            };
            let mut validator =
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
            if let Err(e) = validator.validate(&module) {
                panic!("WGSL validation error:\n{}", e.emit_to_string(&src));
            }
        }
    }

    fn det_values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(6_364_136_223_846_793_005) | 1;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// Decodes a packed Q4 section `[rows, cols]` (codes + per-group f16 (scale, min))
    /// to f32 weights matching `moe_experts.wgsl` / `moe_experts_coop.wgsl`.
    fn decode_q4_section(words: &[u32], rows: usize, cols: usize, group: usize) -> Vec<f32> {
        let row_words = cols / 8;
        let code_words = rows * row_words;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c8 in 0..row_words {
                let word = r * row_words + c8;
                let qw = words[word];
                let sm = words[code_words + (word * 8) / group];
                let scale = half::f16::from_bits((sm & 0xffff) as u16).to_f32();
                let min = half::f16::from_bits((sm >> 16) as u16).to_f32();
                for n in 0..8 {
                    let q = ((qw >> (4 * n)) & 0xf) as f32;
                    out[r * cols + c8 * 8 + n] = q * scale + min;
                }
            }
        }
        out
    }

    struct Q4ExpertData {
        bytes: Vec<u8>,
        gate: Vec<f32>,
        up: Vec<f32>,
        down: Vec<f32>,
    }

    fn pack_q4_expert(
        hidden: usize,
        inter: usize,
        group: crate::q4::Q4Group,
        seed: u64,
    ) -> Q4ExpertData {
        let g = group.size();
        let sec_bytes = ExpertEncoding::q4_section_bytes(hidden, inter, g);
        let mut buf = vec![0u8; 3 * sec_bytes];
        let gate_src = det_values(inter * hidden, seed, 0.08);
        let up_src = det_values(inter * hidden, seed + 17, 0.08);
        let down_src = det_values(hidden * inter, seed + 31, 0.08);
        let gate_w = crate::q4::quantize_rows(&gate_src, inter, hidden, group).expect("gate q4");
        let up_w = crate::q4::quantize_rows(&up_src, inter, hidden, group).expect("up q4");
        let down_w = crate::q4::quantize_rows(&down_src, hidden, inter, group).expect("down q4");
        let gate = decode_q4_section(&gate_w, inter, hidden, g);
        let up = decode_q4_section(&up_w, inter, hidden, g);
        let down = decode_q4_section(&down_w, hidden, inter, g);
        for (idx, words) in [&gate_w, &up_w, &down_w].iter().enumerate() {
            let bytes: &[u8] = bytemuck::cast_slice(words);
            buf[idx * sec_bytes..idx * sec_bytes + bytes.len()].copy_from_slice(bytes);
        }
        Q4ExpertData {
            bytes: buf,
            gate,
            up,
            down,
        }
    }

    /// Reference expert output in f64 on either f16-rounded inputs/weights/acts (`rounding = Some(_)`,
    /// matching cooperative-matrix staging) or exact f32 inputs/weights (`rounding = None`).
    fn expert_ref_f64(
        ex: &Q4ExpertData,
        x: &[f32],
        hidden: usize,
        inter: usize,
        swiglu_limit: f32,
        rounding: Option<crate::engine::coop::emulate::tests::Rounding>,
    ) -> Vec<f64> {
        let cvt = |v: f32| match rounding {
            Some(r) => crate::engine::coop::emulate::tests::half(v, r),
            None => f64::from(v),
        };
        let xv: Vec<f64> = x.iter().map(|&v| cvt(v)).collect();
        let mut act = vec![0.0f64; inter];
        for i in 0..inter {
            let mut g = 0.0f64;
            let mut u = 0.0f64;
            for k in 0..hidden {
                g += xv[k] * cvt(ex.gate[i * hidden + k]);
                u += xv[k] * cvt(ex.up[i * hidden + k]);
            }
            let act_f64 = if swiglu_limit > 0.0 {
                let lim = f64::from(swiglu_limit);
                let gc = g.min(lim);
                let silu = gc / (1.0 + (-gc.clamp(-40.0, 40.0)).exp());
                silu * u.clamp(-lim, lim)
            } else {
                let silu = g / (1.0 + (-g.clamp(-40.0, 40.0)).exp());
                silu * u
            };
            act[i] = match rounding {
                Some(r) => crate::engine::coop::emulate::tests::half(act_f64 as f32, r),
                None => act_f64,
            };
        }
        let mut out = vec![0.0f64; hidden];
        for o in 0..hidden {
            let mut sum = 0.0f64;
            for i in 0..inter {
                sum += act[i] * cvt(ex.down[o * inter + i]);
            }
            out[o] = sum;
        }
        out
    }

    fn routed_ref_f64(
        pool: &[Q4ExpertData],
        x: &[f32],
        logits: &[f32],
        (rows, hidden, inter, experts, top_k): (usize, usize, usize, usize, usize),
        (norm_topk, swiglu_limit, rounding): (
            bool,
            f32,
            Option<crate::engine::coop::emulate::tests::Rounding>,
        ),
    ) -> Vec<f64> {
        let mut out = vec![0.0f64; rows * hidden];
        for r in 0..rows {
            let route = crate::moe_route(&logits[r * experts..(r + 1) * experts], top_k, norm_topk)
                .expect("route");
            let xr = &x[r * hidden..(r + 1) * hidden];
            for (&e, &w) in route.experts.iter().zip(&route.weights) {
                let y =
                    expert_ref_f64(&pool[e as usize], xr, hidden, inter, swiglu_limit, rounding);
                for c in 0..hidden {
                    out[r * hidden + c] += f64::from(w) * y[c];
                }
            }
        }
        out
    }

    fn rel_err_f64(got: &[f32], want: &[f64]) -> f64 {
        if got.len() != want.len() {
            return f64::INFINITY;
        }
        let mut max_abs = 0.0f64;
        let mut scale = 1e-12f64;
        for (&g, &w) in got.iter().zip(want) {
            let gf = f64::from(g);
            if !gf.is_finite() || !w.is_finite() {
                return f64::INFINITY;
            }
            max_abs = max_abs.max((gf - w).abs());
            scale = scale.max(w.abs());
        }
        max_abs / scale
    }

    /// [`rel_err_f64`] of the worst row, each row of `hidden` values against its own size.
    fn worst_row_err_f64(got: &[f32], want: &[f64], hidden: usize) -> f64 {
        if got.len() != want.len() {
            return f64::INFINITY;
        }
        got.chunks(hidden)
            .zip(want.chunks(hidden))
            .map(|(g, w)| rel_err_f64(g, w))
            .max_by(f64::total_cmp)
            .unwrap_or(f64::INFINITY)
    }

    fn emulated_engine_with(
        ctx: &WgpuContext,
        frag: crate::engine::coop::Frag,
        quant_env: Option<bool>,
    ) -> Option<ComputeEngine> {
        let mut engine = ComputeEngine::build(ctx);
        if let Some(coop) = crate::engine::coop::Coop::emulating_with(ctx, frag, quant_env) {
            engine.coop = Some(coop);
            return Some(engine);
        }
        // On a hardware 16x16 adapter (where emulation is unused), run against
        // the real cooperative-matrix hardware instead of returning early.
        if frag == crate::engine::coop::Frag::Sixteen && engine.coop_sixteen() {
            if let Some(coop) = engine.coop.as_mut() {
                coop.set_quant_policy_for_test(quant_env);
            }
            return Some(engine);
        }
        None
    }

    /// Dispatches `moe_pick_rows` -> `moe_sort_rows_16` -> `moe_gate_up_q4_coop_rows` ->
    /// `moe_down_q4_coop_rows` directly and checks every active tile `(slot, start, count)`
    /// against the `f64` product of its own `f16`-rounded inputs at `<= 1e-5`.
    fn verify_coop_tiles_f64(
        (ctx, engine): (&WgpuContext, &ComputeEngine),
        (slots, pool): (&ExpertSlots, &[Q4ExpertData]),
        picks: RowPicks,
        (x_data, xt, lt): (&[f32], &UnifiedTensor, &UnifiedTensor),
        expected_tiles: &[(u32, u32)],
        rounding: crate::engine::coop::emulate::tests::Rounding,
    ) {
        let rows = x_data.len() / slots.hidden;
        let (each, all) = (picks.each(), picks.logits());
        let entries = rows * each;
        let tiles = entries.min(entries.div_ceil(ROW_TILE_COOP) + all);
        let entry_rows = 3 * tiles;
        let row_offsets = entry_rows + entries;
        let row_entries = row_offsets + rows + 1;
        let picked = UnifiedTensor::empty(ctx, &[rows, each, 2]);
        let table = UnifiedTensor::empty(ctx, &[row_entries + entries]);
        let weights = UnifiedTensor::empty(ctx, &[entries]);
        let act = UnifiedTensor::empty(ctx, &[entries, slots.inter]);
        let part = UnifiedTensor::empty(ctx, &[entries, slots.hidden]);

        let pk = engine.pick_kernels(ctx).expect("pick kernels");
        let coop_rows = engine
            .moe_coop_rows_kernels(ctx)
            .expect("coop rows kernels");
        let ov = engine
            .coop_overflow_counter()
            .expect("coop overflow counter");
        let pick_words = [
            picks.experts as u32,
            picks.top_k as u32,
            picks.flags(true),
            0u32,
        ];
        let pick_params = uniform(ctx, bytemuck::cast_slice(&pick_words));
        engine.run(
            ctx,
            &pk.pick,
            &[(0, lt.buffer()), (1, picked.buffer()), (2, &pick_params)],
            (rows as u32, 1, 1),
        );
        let sort_words = [
            rows as u32,
            each as u32,
            all as u32,
            tiles as u32,
            0u32,
            entry_rows as u32,
            row_offsets as u32,
            row_entries as u32,
        ];
        let sort_params = uniform(ctx, bytemuck::cast_slice(&sort_words));
        engine.run(
            ctx,
            &pk.sort_16,
            &[
                (0, picked.buffer()),
                (1, table.buffer()),
                (2, weights.buffer()),
                (3, &sort_params),
            ],
            (1, 1, 1),
        );
        let params = rows_params(ctx, slots, entry_rows, 0, false).expect("rows params");
        engine.run(
            ctx,
            &coop_rows.gate_up_q4,
            &[
                (0, &params),
                (1, xt.buffer()),
                (4, act.buffer()),
                (10, slots.weights.buffer()),
                (11, table.buffer()),
                (13, ov.buffer()),
            ],
            (slots.inter.div_ceil(32) as u32, tiles as u32, 1),
        );
        engine.run(
            ctx,
            &coop_rows.down_q4,
            &[
                (0, &params),
                (5, act.buffer()),
                (10, slots.weights.buffer()),
                (11, table.buffer()),
                (12, part.buffer()),
                (13, ov.buffer()),
            ],
            (slots.hidden.div_ceil(64) as u32, tiles as u32, 1),
        );

        let tab: Vec<u32> = pollster::block_on(table.to_vec(ctx))
            .expect("read table")
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let got_act = pollster::block_on(act.to_vec(ctx)).expect("read act");
        let got_part = pollster::block_on(part.to_vec(ctx)).expect("read part");

        let mut active_tiles = Vec::new();
        for t in 0..tiles {
            let slot = tab[3 * t];
            let start = tab[3 * t + 1] as usize;
            let count = tab[3 * t + 2];
            if count == 0 {
                continue;
            }
            active_tiles.push((slot, count));
            let ex = &pool[slot as usize];
            let (h, inter) = (slots.hidden, slots.inter);
            let mut want_act = vec![0.0f64; count as usize * inter];
            for r in 0..count as usize {
                let row_x = tab[entry_rows + start + r] as usize;
                let xr = &x_data[row_x * h..(row_x + 1) * h];
                for i in 0..inter {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    for k in 0..h {
                        let xh = crate::engine::coop::emulate::tests::half(xr[k], rounding);
                        g += xh
                            * crate::engine::coop::emulate::tests::half(
                                ex.gate[i * h + k],
                                rounding,
                            );
                        u += xh
                            * crate::engine::coop::emulate::tests::half(ex.up[i * h + k], rounding);
                    }
                    let silu = g / (1.0 + (-g.clamp(-40.0, 40.0)).exp());
                    want_act[r * inter + i] = silu * u;
                }
            }
            let act_slice = &got_act[start * inter..(start + count as usize) * inter];
            let err_gu = rel_err_f64(act_slice, &want_act);
            assert!(
                err_gu <= 1e-5,
                "gate_up tile (slot={slot}, count={count}): rel err {err_gu:e} > 1e-5"
            );

            let mut want_part = vec![0.0f64; count as usize * h];
            for r in 0..count as usize {
                let ar = &act_slice[r * inter..(r + 1) * inter];
                for o in 0..h {
                    let mut sum = 0.0f64;
                    for i in 0..inter {
                        sum += crate::engine::coop::emulate::tests::half(ar[i], rounding)
                            * crate::engine::coop::emulate::tests::half(
                                ex.down[o * inter + i],
                                rounding,
                            );
                    }
                    want_part[r * h + o] = sum;
                }
            }
            let part_slice = &got_part[start * h..(start + count as usize) * h];
            let err_dn = rel_err_f64(part_slice, &want_part);
            assert!(
                err_dn <= 1e-5,
                "down tile (slot={slot}, count={count}): rel err {err_dn:e} > 1e-5"
            );
        }
        assert_eq!(
            active_tiles, expected_tiles,
            "unexpected 16-row tile layout"
        );
    }

    /// Runs one expert on all `rows` of `xt` via develop's ordinary whole-pass
    /// cooperative f16-weight matmul path (`matmul_coop_into` for gate, up, and down,
    /// with f32 SwiGLU between them).
    fn ordinary_expert_coop_f32(
        ctx: &WgpuContext,
        coop_engine: &ComputeEngine,
        ex: &Q4ExpertData,
        xt: &UnifiedTensor,
        (rows, hidden, inter): (usize, usize, usize),
        (swiglu_limit, rounding): (f32, crate::engine::coop::emulate::tests::Rounding),
    ) -> Vec<f32> {
        // Pre-round on host with the adapter's measured f16 rounding so host-uploaded
        // f16 weights match the shader's Q4-dequant f16 staging (an exact no-op on
        // NearestEven adapters and exact truncation on TowardZero adapters like DX12 WARP).
        let to_f16 = |data: &[f32], shape: &[usize]| {
            let rounded: Vec<f32> = data
                .iter()
                .map(|&v| crate::engine::coop::emulate::tests::half(v, rounding) as f32)
                .collect();
            UnifiedTensor::from_f32_as_f16(ctx, &rounded, shape)
        };
        let w_gate = to_f16(&ex.gate, &[inter, hidden]);
        let w_up = to_f16(&ex.up, &[inter, hidden]);
        let w_down = to_f16(&ex.down, &[hidden, inter]);
        let g_out = UnifiedTensor::zeros(ctx, &[rows, inter]);
        let u_out = UnifiedTensor::zeros(ctx, &[rows, inter]);
        coop_engine
            .matmul_coop_into(ctx, true, [xt, &w_gate, &g_out], crate::Epilogue::STORE)
            .expect("ordinary coop gate");
        coop_engine
            .matmul_coop_into(ctx, true, [xt, &w_up, &u_out], crate::Epilogue::STORE)
            .expect("ordinary coop up");
        let g_vec = pollster::block_on(g_out.to_vec(ctx)).expect("read g");
        let u_vec = pollster::block_on(u_out.to_vec(ctx)).expect("read u");
        let act: Vec<f32> = g_vec
            .into_iter()
            .zip(u_vec)
            .map(|(g, u)| {
                if swiglu_limit > 0.0 {
                    let gc = g.min(swiglu_limit);
                    let silu = gc / (1.0 + (-gc.clamp(-40.0, 40.0)).exp());
                    silu * u.clamp(-swiglu_limit, swiglu_limit)
                } else {
                    let silu = g / (1.0 + (-g.clamp(-40.0, 40.0)).exp());
                    silu * u
                }
            })
            .collect();
        let act_t = UnifiedTensor::new(ctx, &act, &[rows, inter]);
        let y_out = UnifiedTensor::zeros(ctx, &[rows, hidden]);
        coop_engine
            .matmul_coop_into(ctx, true, [&act_t, &w_down, &y_out], crate::Epilogue::STORE)
            .expect("ordinary coop down");
        pollster::block_on(y_out.to_vec(ctx)).expect("read y")
    }

    /// Runs develop's ordinary whole-pass cooperative f16-weight FFN path across all
    /// experts picked by `moe_route`, combining per-row outputs with their routing weights.
    fn ordinary_coop_ffn_f32(
        ctx: &WgpuContext,
        coop_engine: &ComputeEngine,
        pool: &[Q4ExpertData],
        xt: &UnifiedTensor,
        logits: &[f32],
        (rows, hidden, inter, experts, top_k): (usize, usize, usize, usize, usize),
        (norm_topk, swiglu_limit, rounding): (
            bool,
            f32,
            crate::engine::coop::emulate::tests::Rounding,
        ),
    ) -> Vec<f32> {
        let per_expert: Vec<Vec<f32>> = pool
            .iter()
            .map(|ex| {
                ordinary_expert_coop_f32(
                    ctx,
                    coop_engine,
                    ex,
                    xt,
                    (rows, hidden, inter),
                    (swiglu_limit, rounding),
                )
            })
            .collect();
        let mut out = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            let route = crate::moe_route(&logits[r * experts..(r + 1) * experts], top_k, norm_topk)
                .expect("route");
            for (&e, &w) in route.experts.iter().zip(&route.weights) {
                let y = &per_expert[e as usize][r * hidden..(r + 1) * hidden];
                for c in 0..hidden {
                    out[r * hidden + c] += w * y[c];
                }
            }
        }
        out
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CoopCheckMode {
        Scalar,
        EmulatedCoop,
        HardwareCoop,
    }

    impl CoopCheckMode {
        fn of(engine: &ComputeEngine) -> Self {
            if engine.coop_hardware_active() {
                Self::HardwareCoop
            } else if engine.coop_matmul_active() {
                Self::EmulatedCoop
            } else {
                Self::Scalar
            }
        }

        fn rounded_ceiling(self) -> f64 {
            // Against the f16-rounded f64 reference, the ordinary cooperative
            // path measures 3.118e-5 on real hardware (NVIDIA H100 NVL), while
            // software-Vulkan emulation measures at most 1.681e-5 and keeps 3e-5.
            match self {
                Self::HardwareCoop => 1e-4,
                Self::EmulatedCoop | Self::Scalar => 3e-5,
            }
        }

        fn rounded_ceiling_for(
            self,
            rounding: crate::engine::coop::emulate::tests::Rounding,
        ) -> f64 {
            // In the 2-hop FFN, re-quantizing SwiGLU activations from f32 vs f64 to f16
            // can cross an f16 boundary on 1 element (~3.1e-5: 3.118e-5 measured on H100 NVL,
            // 3.069e-5 on DX12 WARP TowardZero), whereas NearestEven software Vulkan stays <= 1.681e-5.
            match (self, rounding) {
                (Self::HardwareCoop, _)
                | (Self::EmulatedCoop, crate::engine::coop::emulate::tests::Rounding::TowardZero) => {
                    1e-4
                }
                _ => self.rounded_ceiling(),
            }
        }

        fn exact_ceiling(self) -> f64 {
            // Against the unrounded f64 reference, scalar f32 stays within 3e-5,
            // while 2-hop f16 cooperative matmuls (hardware or emulated) incur
            // ~5e-4 f16 rounding (measured 4.745e-4..5.128e-4 on H100 NVL,
            // bounded at 1e-3) so a NaN or broken ordinary run cannot inflate
            // the 2x bound.
            match self {
                Self::HardwareCoop | Self::EmulatedCoop => 1e-3,
                Self::Scalar => 3e-5,
            }
        }

        fn exact_ceiling_for(self, rounding: crate::engine::coop::emulate::tests::Rounding) -> f64 {
            // Truncation toward zero incurs up to 1 ULP per f16 conversion instead of
            // 0.5 ULP, measuring 1.25e-3..1.88e-3 on DX12 WARP across 2 matmul hops against unrounded f64.
            match (self, rounding) {
                (
                    Self::HardwareCoop | Self::EmulatedCoop,
                    crate::engine::coop::emulate::tests::Rounding::TowardZero,
                ) => 2.8e-3,
                _ => self.exact_ceiling(),
            }
        }
    }

    fn assert_within_twice_ordinary(
        label: &str,
        got: &[f32],
        ordinary: &[f32],
        exact_f64: &[f64],
        rounded_f64: &[f64],
        mode: CoopCheckMode,
    ) {
        assert_within_twice_ordinary_for(
            label,
            got,
            ordinary,
            exact_f64,
            rounded_f64,
            mode,
            crate::engine::coop::emulate::tests::Rounding::NearestEven,
        );
    }

    fn assert_within_twice_ordinary_for(
        label: &str,
        got: &[f32],
        ordinary: &[f32],
        exact_f64: &[f64],
        rounded_f64: &[f64],
        mode: CoopCheckMode,
        rounding: crate::engine::coop::emulate::tests::Rounding,
    ) {
        let rounded_ceiling = mode.rounded_ceiling_for(rounding);
        let ordinary_ceiling = mode.exact_ceiling_for(rounding);

        let ordinary_rounded = rel_err_f64(ordinary, rounded_f64);
        let ours_rounded = rel_err_f64(got, rounded_f64);
        assert!(
            ordinary_rounded.is_finite() && ordinary_rounded <= rounded_ceiling,
            "{label}: ordinary_vs_f16_f64={ordinary_rounded:.3e} must be finite and <= {rounded_ceiling:.3e}"
        );
        assert!(
            ours_rounded.is_finite() && ours_rounded <= rounded_ceiling,
            "{label}: ours_vs_f16_f64={ours_rounded:.3e} must be finite and <= {rounded_ceiling:.3e}"
        );

        let ordinary_rel = rel_err_f64(ordinary, exact_f64);
        let ours_rel = rel_err_f64(got, exact_f64);
        assert!(
            ordinary_rel.is_finite() && ordinary_rel <= ordinary_ceiling,
            "{label}: ordinary_vs_f64={ordinary_rel:.3e} must be finite and <= {ordinary_ceiling:.3e}"
        );
        assert!(
            ours_rel.is_finite(),
            "{label}: ours_vs_f64={ours_rel:.3e} must be finite"
        );
        let limit = 2.0 * ordinary_rel;
        eprintln!(
            "{label}: ordinary_vs_f64={ordinary_rel:.3e} (f16_f64={ordinary_rounded:.3e}), ours_vs_f64={ours_rel:.3e} (f16_f64={ours_rounded:.3e}), limit={limit:.3e}"
        );
        assert!(
            ours_rel <= limit,
            "{label}: ours_vs_f64={ours_rel:.3e} > limit={limit:.3e} (2 * ordinary_vs_f64={ordinary_rel:.3e})"
        );
    }

    #[test]
    #[should_panic(expected = "ordinary_vs_f16_f64")]
    fn twice_ordinary_check_rejects_nan_ordinary_and_got() {
        assert_within_twice_ordinary(
            "nan-check",
            &[f32::NAN],
            &[f32::NAN],
            &[1.0],
            &[1.0],
            CoopCheckMode::HardwareCoop,
        );
    }

    #[test]
    #[should_panic(expected = "ordinary_vs_f16_f64")]
    fn twice_ordinary_check_rejects_ordinary_above_rounded_ceiling() {
        assert_within_twice_ordinary(
            "ceiling-check",
            &[1.0002],
            &[1.0002],
            &[1.0],
            &[1.0],
            CoopCheckMode::HardwareCoop,
        );
    }

    #[test]
    #[should_panic(expected = "ordinary_vs_f16_f64")]
    fn twice_ordinary_check_keeps_3e5_rounded_ceiling_under_emulation() {
        assert_within_twice_ordinary(
            "emulated-rounded-ceiling",
            &[1.00005],
            &[1.00005],
            &[1.00005],
            &[1.0],
            CoopCheckMode::EmulatedCoop,
        );
    }

    #[test]
    fn twice_ordinary_check_allows_1e4_rounded_ceiling_on_hardware_coop() {
        assert_within_twice_ordinary(
            "hardware-rounded-ceiling",
            &[1.00005],
            &[1.00005],
            &[1.00005],
            &[1.0],
            CoopCheckMode::HardwareCoop,
        );
    }

    #[test]
    #[should_panic(expected = "ordinary_vs_f16_f64")]
    fn twice_ordinary_check_rejects_scalar_rounded_above_3e5() {
        assert_within_twice_ordinary(
            "scalar-rounded-ceiling",
            &[1.00005],
            &[1.00005],
            &[1.00005],
            &[1.0],
            CoopCheckMode::Scalar,
        );
    }

    #[test]
    #[should_panic(expected = "ordinary_vs_f64")]
    fn twice_ordinary_check_rejects_ordinary_above_exact_ceiling() {
        assert_within_twice_ordinary(
            "exact-ceiling",
            &[1.002],
            &[1.002],
            &[1.0],
            &[1.002],
            CoopCheckMode::HardwareCoop,
        );
    }

    #[test]
    #[should_panic(expected = "ordinary_vs_f64")]
    fn twice_ordinary_check_rejects_scalar_ordinary_above_3e5() {
        assert_within_twice_ordinary(
            "scalar-ceiling",
            &[1.00005],
            &[1.00005],
            &[1.0],
            &[1.00005],
            CoopCheckMode::Scalar,
        );
    }

    #[test]
    #[should_panic(expected = "limit=0.000e0")]
    fn twice_ordinary_check_has_no_floor_when_ordinary_is_exact() {
        assert_within_twice_ordinary(
            "no-floor",
            &[1.0 + 5e-7],
            &[1.0],
            &[1.0],
            &[1.0],
            CoopCheckMode::Scalar,
        );
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn coop_moe_emulated_matches_f64_rounded_reference_for_all_tile_patterns() {
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(coop_engine) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, None)
        else {
            eprintln!(
                "coop_moe_emulated_matches_f64_rounded_reference_for_all_tile_patterns: skipped (adapter {} lacks shader_f16)",
                ctx.adapter_info()
            );
            return;
        };
        coop_engine.enable_inference_coop_quant();
        assert!(coop_engine.coop_quant_active());

        // Case 1 (Condition 1): exact per-expert row counts 1, 3, 15, 16, 17 AND 0 rows
        // (expert 5 has zero rows) in one dispatch, compared against f64 on f16-rounded inputs.
        let (hidden, inter, experts) = (128, 32, 6);
        let group = crate::q4::Q4Group::new(32).expect("g32");
        let enc = ExpertEncoding::Q4 {
            group: group.size() as u32,
        };
        let pool: Vec<Q4ExpertData> = (0..experts)
            .map(|e| pack_q4_expert(hidden, inter, group, 100 + e as u64))
            .collect();
        let slots = ExpertSlots::with_encoding(&ctx, experts, hidden, inter, enc).expect("slots");
        for (e, ex) in pool.iter().enumerate() {
            slots.write_slot_bytes(&ctx, e, &ex.bytes).expect("write");
        }

        let counts = [1usize, 3, 15, 16, 17, 0];
        let rows: usize = counts.iter().sum(); // 52 rows
        let mut logits_data = vec![-6.0f32; rows * experts];
        let mut cursor = 0usize;
        for (e, &cnt) in counts.iter().enumerate() {
            for _ in 0..cnt {
                logits_data[cursor * experts + e] = 4.0;
                cursor += 1;
            }
        }
        let x_data = det_values(rows * hidden, 42, 0.8);
        let xt = UnifiedTensor::new(&ctx, &x_data, &[rows, hidden]);
        let lt = UnifiedTensor::new(&ctx, &logits_data, &[rows, experts]);
        let picks1 = RowPicks {
            experts,
            top_k: 1,
            shared: false,
        };
        let rounding = crate::engine::coop::emulate::tests::rounding_of(&ctx);
        // Direct per-tile check at <= 1e-5 on every active tile of gate_up_q4 and down_q4
        // (1, 3, 15, 16, and 17=16+1 rows, with 0 tiles for expert 5).
        verify_coop_tiles_f64(
            (&ctx, &coop_engine),
            (&slots, &pool),
            picks1,
            (&x_data, &xt, &lt),
            &[(0, 1), (1, 3), (2, 15), (3, 16), (4, 16), (4, 1)],
            rounding,
        );

        // Chained end-to-end check against the exact unrounded f64 reference, bounded by
        // twice develop's ordinary whole-pass cooperative f16-weight matmul path on the
        // same inputs (each individual tile above is bounded at <= 1e-5).
        let check_mode = CoopCheckMode::of(&coop_engine);
        assert_eq!(
            check_mode,
            if coop_engine.coop_hardware_active() {
                CoopCheckMode::HardwareCoop
            } else {
                CoopCheckMode::EmulatedCoop
            }
        );
        for norm_topk in [true, false] {
            let out = UnifiedTensor::zeros(&ctx, &[rows, hidden]);
            coop_engine
                .moe_routed_rows_with(&ctx, &slots, picks1, (norm_topk, false), (&lt, &xt), &out)
                .expect("coop 1/3/15/16/17/0");
            let got = pollster::block_on(out.to_vec(&ctx)).expect("read");
            let exact_want = routed_ref_f64(
                &pool,
                &x_data,
                &logits_data,
                (rows, hidden, inter, experts, 1),
                (norm_topk, 0.0, None),
            );
            let rounded_want = routed_ref_f64(
                &pool,
                &x_data,
                &logits_data,
                (rows, hidden, inter, experts, 1),
                (norm_topk, 0.0, Some(rounding)),
            );
            let ordinary_got = ordinary_coop_ffn_f32(
                &ctx,
                &coop_engine,
                &pool,
                &xt,
                &logits_data,
                (rows, hidden, inter, experts, 1),
                (norm_topk, 0.0, rounding),
            );
            assert_within_twice_ordinary_for(
                &format!("1/3/15/16/17/0 norm_topk={norm_topk}"),
                &got,
                &ordinary_got,
                &exact_want,
                &rounded_want,
                check_mode,
                rounding,
            );
        }

        // Case 2 (Condition 1): all rows on one expert (33 rows -> 2 full 16-row tiles + 1-row tail,
        // all 5 other experts have 0 rows).
        let all_rows = 33usize;
        let mut one_logits = vec![-6.0f32; all_rows * experts];
        for r in 0..all_rows {
            one_logits[r * experts + 3] = 5.0;
        }
        let x_all = det_values(all_rows * hidden, 43, 0.8);
        let xt_all = UnifiedTensor::new(&ctx, &x_all, &[all_rows, hidden]);
        let lt_all = UnifiedTensor::new(&ctx, &one_logits, &[all_rows, experts]);
        verify_coop_tiles_f64(
            (&ctx, &coop_engine),
            (&slots, &pool),
            picks1,
            (&x_all, &xt_all, &lt_all),
            &[(3, 16), (3, 16), (3, 1)],
            rounding,
        );
        let out_all = UnifiedTensor::zeros(&ctx, &[all_rows, hidden]);
        coop_engine
            .moe_routed_rows(&ctx, &slots, picks1, (&lt_all, &xt_all), &out_all)
            .expect("coop all-on-one");
        let got_all = pollster::block_on(out_all.to_vec(&ctx)).expect("read all");
        let exact_all = routed_ref_f64(
            &pool,
            &x_all,
            &one_logits,
            (all_rows, hidden, inter, experts, 1),
            (true, 0.0, None),
        );
        let rounded_all = routed_ref_f64(
            &pool,
            &x_all,
            &one_logits,
            (all_rows, hidden, inter, experts, 1),
            (true, 0.0, Some(rounding)),
        );
        let ordinary_all = ordinary_coop_ffn_f32(
            &ctx,
            &coop_engine,
            &pool,
            &xt_all,
            &one_logits,
            (all_rows, hidden, inter, experts, 1),
            (true, 0.0, rounding),
        );
        assert_within_twice_ordinary_for(
            "all-on-one",
            &got_all,
            &ordinary_all,
            &exact_all,
            &rounded_all,
            check_mode,
            rounding,
        );

        // Case 3: top_k = 2 + shared_rows_part (moe_block_routed_rows) + non-64 inter=16 swiglu_limit.
        let shared_ex = pack_q4_expert(hidden, inter, group, 999);
        let shared = ExpertSlots::with_encoding(&ctx, 1, hidden, inter, enc).expect("shared");
        shared
            .write_slot_bytes(&ctx, 0, &shared_ex.bytes)
            .expect("write shared");
        let router_t = UnifiedTensor::new(
            &ctx,
            &det_values(experts * hidden, 55, 0.5),
            &[experts, hidden],
        );
        let shared_gate_w = det_values(hidden, 66, 0.4);
        let shared_gate_t = UnifiedTensor::new(&ctx, &shared_gate_w, &[hidden]);
        let block = MoeBlock {
            router: &router_t,
            experts: &slots,
            shared: &shared,
            shared_gate: &shared_gate_t,
            top_k: 2,
            norm_topk_prob: true,
            skip_beta: 0.0,
        };
        let out_blk = UnifiedTensor::zeros(&ctx, &[rows, hidden]);
        coop_engine
            .moe_block_routed_rows(&ctx, &block, &xt, &out_blk)
            .expect("coop block");
        let got_blk = pollster::block_on(out_blk.to_vec(&ctx)).expect("read block");
        let r_logits_t = coop_engine
            .moe_router_logits(&ctx, &router_t, &xt)
            .expect("router logits");
        let r_logits = pollster::block_on(r_logits_t.to_vec(&ctx)).expect("read logits");
        let mut exact_blk = routed_ref_f64(
            &pool,
            &x_data,
            &r_logits,
            (rows, hidden, inter, experts, 2),
            (true, 0.0, None),
        );
        let mut rounded_blk = routed_ref_f64(
            &pool,
            &x_data,
            &r_logits,
            (rows, hidden, inter, experts, 2),
            (true, 0.0, Some(rounding)),
        );
        let mut ordinary_blk = ordinary_coop_ffn_f32(
            &ctx,
            &coop_engine,
            &pool,
            &xt,
            &r_logits,
            (rows, hidden, inter, experts, 2),
            (true, 0.0, rounding),
        );
        let ordinary_shared = ordinary_expert_coop_f32(
            &ctx,
            &coop_engine,
            &shared_ex,
            &xt,
            (rows, hidden, inter),
            (0.0, rounding),
        );
        for r in 0..rows {
            let xr = &x_data[r * hidden..(r + 1) * hidden];
            let dot: f64 = xr
                .iter()
                .zip(&shared_gate_w)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let g = 1.0 / (1.0 + (-dot.clamp(-40.0, 40.0)).exp());
            let sy = expert_ref_f64(&shared_ex, xr, hidden, inter, 0.0, None);
            let sy_rounded = expert_ref_f64(&shared_ex, xr, hidden, inter, 0.0, Some(rounding));
            for c in 0..hidden {
                exact_blk[r * hidden + c] += g * sy[c];
                rounded_blk[r * hidden + c] += g * sy_rounded[c];
                ordinary_blk[r * hidden + c] += (g as f32) * ordinary_shared[r * hidden + c];
            }
        }
        assert_within_twice_ordinary_for(
            "moe_block",
            &got_blk,
            &ordinary_blk,
            &exact_blk,
            &rounded_blk,
            check_mode,
            rounding,
        );

        let (h2, i2, e2, k2, r2) = (64, 16, 4, 2, 20);
        let g2 = crate::q4::Q4Group::new(16).expect("g16");
        let pool2: Vec<Q4ExpertData> = (0..e2)
            .map(|e| pack_q4_expert(h2, i2, g2, 300 + e as u64))
            .collect();
        let slots2 = ExpertSlots::with_encoding(
            &ctx,
            e2,
            h2,
            i2,
            ExpertEncoding::Q4 {
                group: g2.size() as u32,
            },
        )
        .expect("slots2")
        .with_swiglu_limit(7.0)
        .expect("swiglu_limit");
        for (e, ex) in pool2.iter().enumerate() {
            slots2.write_slot_bytes(&ctx, e, &ex.bytes).expect("write2");
        }
        let x2 = det_values(r2 * h2, 77, 20.0);
        let l2 = det_values(r2 * e2, 88, 1.0);
        // Verify pre-activation linear products actually cross +7.0 and -7.0.
        let mut max_g = f64::NEG_INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_u = f64::INFINITY;
        for r in 0..r2 {
            let xr = &x2[r * h2..(r + 1) * h2];
            for ex in &pool2 {
                for j in 0..i2 {
                    let g: f64 = (0..h2)
                        .map(|c| f64::from(xr[c]) * f64::from(ex.gate[j * h2 + c]))
                        .sum();
                    let u: f64 = (0..h2)
                        .map(|c| f64::from(xr[c]) * f64::from(ex.up[j * h2 + c]))
                        .sum();
                    max_g = max_g.max(g);
                    max_u = max_u.max(u);
                    min_u = min_u.min(u);
                }
            }
        }
        assert!(
            max_g > 7.5 && max_u > 7.5 && min_u < -7.5,
            "swiglu_limit test inputs must exceed +-7.0 (got max_g={max_g:.2}, max_u={max_u:.2}, min_u={min_u:.2})"
        );
        let xt2 = UnifiedTensor::new(&ctx, &x2, &[r2, h2]);
        let lt2 = UnifiedTensor::new(&ctx, &l2, &[r2, e2]);
        let p2 = RowPicks {
            experts: e2,
            top_k: k2,
            shared: false,
        };
        let oc2 = UnifiedTensor::zeros(&ctx, &[r2, h2]);
        coop_engine
            .moe_routed_rows(&ctx, &slots2, p2, (&lt2, &xt2), &oc2)
            .expect("coop clamp");
        let gc2 = pollster::block_on(oc2.to_vec(&ctx)).expect("read c2");
        let exact2 = routed_ref_f64(&pool2, &x2, &l2, (r2, h2, i2, e2, k2), (true, 7.0, None));
        let rounded2 = routed_ref_f64(
            &pool2,
            &x2,
            &l2,
            (r2, h2, i2, e2, k2),
            (true, 7.0, Some(rounding)),
        );
        let unclamped2 = routed_ref_f64(&pool2, &x2, &l2, (r2, h2, i2, e2, k2), (true, 0.0, None));
        let clamp_delta = exact2
            .iter()
            .zip(&unclamped2)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            clamp_delta > 1.0,
            "swiglu_limit must materially clamp outputs (delta={clamp_delta})"
        );
        let ordinary2 = ordinary_coop_ffn_f32(
            &ctx,
            &coop_engine,
            &pool2,
            &xt2,
            &l2,
            (r2, h2, i2, e2, k2),
            (true, 7.0, rounding),
        );
        assert_within_twice_ordinary_for(
            "swiglu_limit",
            &gc2,
            &ordinary2,
            &exact2,
            &rounded2,
            check_mode,
            rounding,
        );
        let ov = pollster::block_on(coop_engine.coop_f16_overflows(&ctx)).expect("overflows");
        assert_eq!(ov, 0, "unexpected coop_f16_overflows={ov}");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn coop_moe_emulated_tiles_hold_when_the_last_output_tile_is_not_full() {
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(coop_engine) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, None)
        else {
            eprintln!(
                "coop_moe_emulated_tiles_hold_when_the_last_output_tile_is_not_full: skipped (adapter {} lacks shader_f16)",
                ctx.adapter_info()
            );
            return;
        };
        coop_engine.enable_inference_coop_quant();
        // 96 outputs are one full tile of 64 columns and one of 32.
        let (hidden, inter, experts) = (96, 32, 3);
        let group = crate::q4::Q4Group::new(32).expect("g32");
        let enc = ExpertEncoding::Q4 {
            group: group.size() as u32,
        };
        let pool: Vec<Q4ExpertData> = (0..experts)
            .map(|e| pack_q4_expert(hidden, inter, group, 900 + e as u64))
            .collect();
        let slots = ExpertSlots::with_encoding(&ctx, experts, hidden, inter, enc).expect("slots");
        for (e, ex) in pool.iter().enumerate() {
            slots.write_slot_bytes(&ctx, e, &ex.bytes).expect("write");
        }
        // 1, 16 and 17 rows for the three experts.
        let rows = 34;
        let mut logits = vec![-6.0f32; rows * experts];
        for r in 0..rows {
            logits[r * experts + usize::from(r >= 1) + usize::from(r >= 17)] = 4.0;
        }
        let x = det_values(rows * hidden, 44, 0.8);
        let xt = UnifiedTensor::new(&ctx, &x, &[rows, hidden]);
        let lt = UnifiedTensor::new(&ctx, &logits, &[rows, experts]);
        let picks = RowPicks {
            experts,
            top_k: 1,
            shared: false,
        };
        verify_coop_tiles_f64(
            (&ctx, &coop_engine),
            (&slots, &pool),
            picks,
            (&x, &xt, &lt),
            &[(0, 1), (1, 16), (2, 16), (2, 1)],
            crate::engine::coop::emulate::tests::rounding_of(&ctx),
        );
        let ov = pollster::block_on(coop_engine.coop_f16_overflows(&ctx)).expect("overflows");
        assert_eq!(ov, 0, "unexpected coop_f16_overflows={ov}");
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn coop_moe_emulated_provokes_overflow_and_repeats_in_f32() {
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(coop_engine) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, None)
        else {
            eprintln!(
                "coop_moe_emulated_provokes_overflow_and_repeats_in_f32: skipped (adapter {} lacks shader_f16)",
                ctx.adapter_info()
            );
            return;
        };
        coop_engine.enable_inference_coop_quant();
        let (hidden, inter, experts, top_k, rows) = (64, 32, 4, 1, 4);
        let group = crate::q4::Q4Group::new(32).expect("g32");
        let enc = ExpertEncoding::Q4 {
            group: group.size() as u32,
        };
        let pool: Vec<Q4ExpertData> = (0..experts)
            .map(|e| pack_q4_expert(hidden, inter, group, 500 + e as u64))
            .collect();
        let slots = ExpertSlots::with_encoding(&ctx, experts, hidden, inter, enc).expect("slots");
        for (e, ex) in pool.iter().enumerate() {
            slots.write_slot_bytes(&ctx, e, &ex.bytes).expect("write");
        }
        // Part A: provoke input x overflow (> 65504.0) on row 1, confirm overflow + NaN,
        // then disable coop, repeat the exact step in f32, and verify exact f64 answer.
        let mut x = det_values(rows * hidden, 91, 0.5);
        x[hidden + 5] = 70_000.0;
        let mut logits = vec![-10.0f32; rows * experts];
        for r in 0..rows {
            logits[r * experts + r] = 5.0;
        }
        let xt = UnifiedTensor::new(&ctx, &x, &[rows, hidden]);
        let lt = UnifiedTensor::new(&ctx, &logits, &[rows, experts]);
        let out = UnifiedTensor::zeros(&ctx, &[rows, hidden]);
        let picks = RowPicks {
            experts,
            top_k,
            shared: false,
        };
        let ov0 = pollster::block_on(coop_engine.coop_f16_overflows(&ctx)).expect("ov0");
        coop_engine
            .moe_routed_rows(&ctx, &slots, picks, (&lt, &xt), &out)
            .expect("coop x overflow");
        let ov1 = pollster::block_on(coop_engine.coop_f16_overflows(&ctx)).expect("ov1");
        let got = pollster::block_on(out.to_vec(&ctx)).expect("read out");
        assert!(
            ov1 > ov0,
            "expected input overflow increment: {ov0} -> {ov1}"
        );
        assert!(
            got[..hidden].iter().all(|v| v.is_finite()),
            "unaffected row 0 should stay finite"
        );
        assert!(
            got[hidden..2 * hidden].iter().any(|v| v.is_nan()),
            "overflowing row 1 should be poisoned with NaN"
        );

        // Repeat on f32 after disabling coop.
        coop_engine.disable_coop();
        assert!(!coop_engine.coop_quant_active());
        let out_retry = UnifiedTensor::zeros(&ctx, &[rows, hidden]);
        coop_engine
            .moe_routed_rows(&ctx, &slots, picks, (&lt, &xt), &out_retry)
            .expect("f32 repeat");
        let ov_after_retry =
            pollster::block_on(coop_engine.coop_f16_overflows(&ctx)).expect("ov_retry");
        assert_eq!(ov_after_retry, ov1, "f32 repeat must not add overflows");
        let got_retry = pollster::block_on(out_retry.to_vec(&ctx)).expect("read retry");
        assert!(
            got_retry.iter().all(|v| v.is_finite()),
            "f32 repeat answer must be finite"
        );
        let want_f32 = routed_ref_f64(
            &pool,
            &x,
            &logits,
            (rows, hidden, inter, experts, top_k),
            (true, 0.0, None),
        );
        let rel_retry = worst_row_err_f64(&got_retry, &want_f32, hidden);
        assert!(rel_retry <= 1e-5, "f32 repeat rel err {rel_retry:e} > 1e-5");

        // Part B: decoded Q4 weight overflow (code=15 * scale=5000.0 = 75000.0 > 65504.0).
        let Some(coop_w) = emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, None)
        else {
            eprintln!(
                "coop_moe_emulated_provokes_overflow_and_repeats_in_f32 (part B): skipped (adapter {} lacks shader_f16)",
                ctx.adapter_info()
            );
            return;
        };
        coop_w.enable_inference_coop_quant();
        let mut bad_slot = pool[2].bytes.clone();
        let row_words = hidden / 8;
        let code_words = inter * row_words;
        bad_slot[0..4].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        let scale_half = half::f16::from_f32(5000.0).to_bits();
        bad_slot[code_words * 4..code_words * 4 + 4]
            .copy_from_slice(&u32::from(scale_half).to_le_bytes());
        slots
            .write_slot_bytes(&ctx, 2, &bad_slot)
            .expect("write bad slot");

        let x_ok = UnifiedTensor::new(&ctx, &det_values(rows * hidden, 92, 0.5), &[rows, hidden]);
        let out_w = UnifiedTensor::zeros(&ctx, &[rows, hidden]);
        coop_w
            .moe_routed_rows(&ctx, &slots, picks, (&lt, &x_ok), &out_w)
            .expect("coop w overflow");
        let ov_w = pollster::block_on(coop_w.coop_f16_overflows(&ctx)).expect("ov_w");
        let got_w = pollster::block_on(out_w.to_vec(&ctx)).expect("read out_w");
        assert!(ov_w > 0, "expected weight overflow increment: {ov_w}");
        assert!(
            got_w[2 * hidden..3 * hidden].iter().any(|v| v.is_nan()),
            "row 2 routed to overflowing weight slot 2 should be poisoned with NaN"
        );
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn old_moe_rows_kernels_are_chosen_when_16x16_or_smem_or_quant_is_missing() {
        let ctx = pollster::block_on(WgpuContext::new());
        let (hidden, inter, experts, top_k, rows) = (64, 32, 4, 1, 4);
        let group = crate::q4::Q4Group::new(32).expect("g32");
        let enc = ExpertEncoding::Q4 {
            group: group.size() as u32,
        };
        let pool: Vec<Q4ExpertData> = (0..experts)
            .map(|e| pack_q4_expert(hidden, inter, group, 700 + e as u64))
            .collect();
        let slots = ExpertSlots::with_encoding(&ctx, experts, hidden, inter, enc).expect("slots");
        for (e, ex) in pool.iter().enumerate() {
            slots.write_slot_bytes(&ctx, e, &ex.bytes).expect("write");
        }
        // Include 70,000.0 (past f16 max): coop kernels would poison to NaN, whereas the old
        // f32 MO_R=4 kernels produce finite exact f32 results with 0 overflows.
        let mut x = det_values(rows * hidden, 99, 0.5);
        x[hidden + 3] = 70_000.0;
        let mut logits = vec![-10.0f32; rows * experts];
        for r in 0..rows {
            logits[r * experts + r] = 5.0;
        }
        let xt = UnifiedTensor::new(&ctx, &x, &[rows, hidden]);
        let lt = UnifiedTensor::new(&ctx, &logits, &[rows, experts]);
        let picks = RowPicks {
            experts,
            top_k,
            shared: false,
        };
        let want_f32 = routed_ref_f64(
            &pool,
            &x,
            &logits,
            (rows, hidden, inter, experts, top_k),
            (true, 0.0, None),
        );

        let no_coop = ComputeEngine::new(&ctx);
        no_coop.disable_coop();
        let mut cases: Vec<(&str, ComputeEngine)> = vec![("no_coop", no_coop)];
        if let Some(metal8) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Eight, Some(true))
        {
            cases.push(("frag_8x8_apple_metal", metal8));
        } else {
            eprintln!(
                "old_moe_rows_kernels: skipped frag_8x8_apple_metal (adapter {} lacks shader_f16 or runs native 16x16)",
                ctx.adapter_info()
            );
        }
        if let Some(metal8_default) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Eight, None)
        {
            metal8_default.enable_inference_coop_quant();
            assert!(
                !metal8_default.coop_quant_active(),
                "8x8 adapters must keep coop_quant off when FERROTENSOR_COOP_QUANT is unset"
            );
            cases.push(("frag_8x8_inference_default_off", metal8_default));
        } else {
            eprintln!(
                "old_moe_rows_kernels: skipped frag_8x8_inference_default_off (adapter {} lacks shader_f16 or runs native 16x16)",
                ctx.adapter_info()
            );
        }
        if let Some(mut low_smem) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, Some(true))
        {
            low_smem.small_m_max_bytes = super::super::COOP_ROWS_WORKGROUP_BYTES - 1;
            cases.push(("smem_below_15888", low_smem));
        } else {
            eprintln!(
                "old_moe_rows_kernels: skipped smem_below_15888 (adapter {} lacks shader_f16)",
                ctx.adapter_info()
            );
        }
        if let Some(train_default) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, None)
        {
            // Training default: FERROTENSOR_COOP_QUANT unset and enable_inference_coop_quant NOT called.
            cases.push(("training_default_quant_off", train_default));
        } else {
            eprintln!(
                "old_moe_rows_kernels: skipped training_default_quant_off (adapter {} lacks shader_f16)",
                ctx.adapter_info()
            );
        }
        if let Some(explicit_off) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, Some(false))
        {
            explicit_off.enable_inference_coop_quant();
            cases.push(("explicit_coop_quant_0", explicit_off));
        } else {
            eprintln!(
                "old_moe_rows_kernels: skipped explicit_coop_quant_0 (adapter {} lacks shader_f16)",
                ctx.adapter_info()
            );
        }

        for (label, engine) in cases {
            assert!(
                engine.moe_coop_rows_kernels(&ctx).is_none(),
                "{label}: expected old MO_R=4 kernels, not coop"
            );
            let out = UnifiedTensor::zeros(&ctx, &[rows, hidden]);
            engine
                .moe_routed_rows(&ctx, &slots, picks, (&lt, &xt), &out)
                .expect(label);
            let got = pollster::block_on(out.to_vec(&ctx)).expect("read");
            let ov = pollster::block_on(engine.coop_f16_overflows(&ctx)).expect("ov");
            assert_eq!(ov, 0, "{label}: old kernels must record 0 f16 overflows");
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{label}: old f32 kernels must stay finite on 70,000.0"
            );
            let rel = worst_row_err_f64(&got, &want_f32, hidden);
            assert!(
                rel.is_finite() && rel <= 1e-6,
                "{label}: rel err {rel:e} > 1e-6"
            );
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn coop_moe_shared_expert_overflow_poisons_only_second_row() {
        // 2 rows routed to the SAME expert in one tile; row 1 (second row in tile)
        // overflows f16 (> 65504). Row 0 must stay exact & finite while row 1 gets NaN
        // and the overflow counter increments.
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(coop_engine) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, None)
        else {
            eprintln!(
                "coop_moe_shared_expert_overflow_poisons_only_second_row: skipped (adapter {} lacks shader_f16)",
                ctx.adapter_info()
            );
            return;
        };
        coop_engine.enable_inference_coop_quant();
        let (hidden, inter, experts, top_k, rows) = (64, 32, 2, 1, 2);
        let group = crate::q4::Q4Group::new(32).expect("g32");
        let enc = ExpertEncoding::Q4 {
            group: group.size() as u32,
        };
        let pool: Vec<Q4ExpertData> = (0..experts)
            .map(|e| pack_q4_expert(hidden, inter, group, 810 + e as u64))
            .collect();
        let slots = ExpertSlots::with_encoding(&ctx, experts, hidden, inter, enc).expect("slots");
        for (e, ex) in pool.iter().enumerate() {
            slots.write_slot_bytes(&ctx, e, &ex.bytes).expect("write");
        }
        // Both rows pick expert 0 (sharing one 16-row tile); row 1 overflows f16.
        let mut x = det_values(rows * hidden, 820, 0.5);
        x[hidden + 9] = 70_000.0;
        let logits = vec![5.0f32, -10.0, 5.0, -10.0];
        let xt = UnifiedTensor::new(&ctx, &x, &[rows, hidden]);
        let lt = UnifiedTensor::new(&ctx, &logits, &[rows, experts]);
        let out = UnifiedTensor::zeros(&ctx, &[rows, hidden]);
        let picks = RowPicks {
            experts,
            top_k,
            shared: false,
        };

        let ov0 = pollster::block_on(coop_engine.coop_f16_overflows(&ctx)).expect("ov0");
        coop_engine
            .moe_routed_rows(&ctx, &slots, picks, (&lt, &xt), &out)
            .expect("coop shared tile overflow");
        let ov1 = pollster::block_on(coop_engine.coop_f16_overflows(&ctx)).expect("ov1");
        assert!(
            ov1 > ov0,
            "expected overflow counter increment: {ov0} -> {ov1}"
        );

        let got = pollster::block_on(out.to_vec(&ctx)).expect("read out");
        assert!(
            got[..hidden].iter().all(|v| v.is_finite()),
            "healthy row 0 in shared expert tile must stay finite"
        );
        assert!(
            got[hidden..2 * hidden].iter().any(|v| v.is_nan()),
            "overflowing row 1 in shared expert tile must be poisoned with NaN"
        );
        // Check row 0 against exact f16-rounded f64 reference using the adapter's rounding.
        let rounding = crate::engine::coop::emulate::tests::rounding_of(&ctx);
        let want_row0 = routed_ref_f64(
            &pool,
            &x[..hidden],
            &logits[..experts],
            (1, hidden, inter, experts, top_k),
            (true, 0.0, Some(rounding)),
        );
        let rel0 = rel_err_f64(&got[..hidden], &want_row0);
        assert!(
            rel0.is_finite() && rel0 <= 3e-5,
            "healthy row 0 accuracy degraded by sibling overflow: rel err {rel0:e}"
        );

        // Also confirm NaN and +inf inputs with swiglu_limit active are caught
        // by mc_bad4 before mc_clamp4 and poison row 1 while row 0 stays finite.
        let clamped_slots = slots.with_swiglu_limit(7.0).expect("swiglu_limit");
        for bad in [f32::NAN, f32::INFINITY] {
            let mut x_bad = det_values(rows * hidden, 820, 0.5);
            x_bad[hidden + 9] = bad;
            let xt_bad = UnifiedTensor::new(&ctx, &x_bad, &[rows, hidden]);
            let out_bad = UnifiedTensor::zeros(&ctx, &[rows, hidden]);
            let ov_before =
                pollster::block_on(coop_engine.coop_f16_overflows(&ctx)).expect("ov_before");
            coop_engine
                .moe_routed_rows(&ctx, &clamped_slots, picks, (&lt, &xt_bad), &out_bad)
                .expect("coop bad input");
            let ov_after =
                pollster::block_on(coop_engine.coop_f16_overflows(&ctx)).expect("ov_after");
            assert!(
                ov_after > ov_before,
                "expected overflow increment on {bad:?}: {ov_before} -> {ov_after}"
            );
            let got_bad = pollster::block_on(out_bad.to_vec(&ctx)).expect("read out_bad");
            assert!(
                got_bad[..hidden].iter().all(|v| v.is_finite()),
                "row 0 must stay finite when sibling row 1 has {bad:?}"
            );
            assert!(
                got_bad[hidden..2 * hidden].iter().any(|v| v.is_nan()),
                "row 1 must be poisoned with NaN on {bad:?} (mc_clamp4 must not hide it)"
            );
        }
    }
}
