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

/// Rows per entry tile of the cooperative-matrix Q4 rows kernels (`moe_sort_rows_16`).
const ROW_TILE_COOP: usize = 16;

/// The most experts of a layer, and the most a row picks among them, fixed by the shader.
const MAX_EXPERTS: usize = 256;
const MAX_TOP_K: usize = 16;

/// The most rows that are sorted together: matches `PROMPT_CHUNK` (1024) so a
/// 640-token prompt sorts all routed entries in one pass per layer while
/// [`max_rows_for_limit`] still clamps for smaller device storage bindings.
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
    sort_16: Kernel,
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
        let (tiles, entry_rows, row_offsets, table_words) =
            shared_rows_table(first, rows, tile_rows)?;
        let table = UnifiedTensor::from_bytes(
            ctx,
            bytemuck::cast_slice(&table_words),
            &[table_words.len()],
        );
        let act = UnifiedTensor::empty(ctx, &[rows, shared.inter]);
        let part = UnifiedTensor::empty(ctx, &[rows, h]);
        let params = rows_params(ctx, shared, entry_rows, 0, false)?;
        let held = shared.weights.buffer();
        let tiles_u32 = to_u32(tiles)?;
        if let Some((coop_rows, ov)) = coop_q4 {
            self.run(
                ctx,
                &coop_rows.gate_up_q4,
                &[
                    (0, &params),
                    (1, x.buffer()),
                    (4, act.buffer()),
                    (10, held),
                    (11, table.buffer()),
                    (13, ov.buffer()),
                ],
                (to_u32(shared.inter.div_ceil(32))?, tiles_u32, 1),
            );
            self.run(
                ctx,
                &coop_rows.down_q4,
                &[
                    (0, &params),
                    (5, act.buffer()),
                    (10, held),
                    (11, table.buffer()),
                    (12, part.buffer()),
                    (13, ov.buffer()),
                ],
                (to_u32(h.div_ceil(64))?, tiles_u32, 1),
            );
        } else {
            let (gate_up, down, binding) = match shared.encoding {
                ExpertEncoding::F16 => (&by_expert.gate_up, &by_expert.down, 2),
                ExpertEncoding::Q4 { .. } => (&by_expert.gate_up_q4, &by_expert.down_q4, 10),
                ExpertEncoding::Fp4 => return Err(NO_FP4_ROWS.to_string()),
            };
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
        }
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
        let coop_q4 = matches!(slots.encoding, ExpertEncoding::Q4 { .. })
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
        let (each, all) = (picks.each(), picks.logits());
        let entries = rows * each;
        // A tile of every slot may be left with fewer rows than it takes.
        let tiles = entries.min(entries.div_ceil(tile_rows) + all);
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
        let held = slots.weights.buffer();
        let tiles = to_u32(tiles)?;
        if let Some((coop_rows, ov)) = coop_q4 {
            self.run(
                ctx,
                &coop_rows.gate_up_q4,
                &[
                    (0, &params),
                    (1, x.buffer()),
                    (4, act.buffer()),
                    (10, held),
                    (11, table.buffer()),
                    (13, ov.buffer()),
                ],
                (to_u32(slots.inter.div_ceil(32))?, tiles, 1),
            );
            self.run(
                ctx,
                &coop_rows.down_q4,
                &[
                    (0, &params),
                    (5, act.buffer()),
                    (10, held),
                    (11, table.buffer()),
                    (12, part.buffer()),
                    (13, ov.buffer()),
                ],
                (to_u32(slots.hidden.div_ceil(64))?, tiles, 1),
            );
        } else {
            let (gate_up, down, binding) = match slots.encoding {
                ExpertEncoding::F16 => (&by_expert.gate_up, &by_expert.down, 2),
                ExpertEncoding::Q4 { .. } => (&by_expert.gate_up_q4, &by_expert.down_q4, 10),
                ExpertEncoding::Fp4 => return Err(NO_FP4_ROWS.to_string()),
            };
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
        }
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

    fn f16_f64(v: f32) -> f64 {
        f64::from(half::f16::from_f32(v).to_f32())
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

    /// Reference expert output in f64 on either f16-rounded inputs/weights/acts (`round_f16 = true`,
    /// matching cooperative-matrix staging) or exact f32 inputs/weights (`round_f16 = false`).
    fn expert_ref_f64(
        ex: &Q4ExpertData,
        x: &[f32],
        hidden: usize,
        inter: usize,
        swiglu_limit: f32,
        round_f16: bool,
    ) -> Vec<f64> {
        let cvt = |v: f32| if round_f16 { f16_f64(v) } else { f64::from(v) };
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
            act[i] = if round_f16 {
                f16_f64(act_f64 as f32)
            } else {
                act_f64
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
        (norm_topk, swiglu_limit, round_f16): (bool, f32, bool),
    ) -> Vec<f64> {
        let mut out = vec![0.0f64; rows * hidden];
        for r in 0..rows {
            let route = crate::moe_route(&logits[r * experts..(r + 1) * experts], top_k, norm_topk)
                .expect("route");
            let xr = &x[r * hidden..(r + 1) * hidden];
            for (&e, &w) in route.experts.iter().zip(&route.weights) {
                let y = expert_ref_f64(
                    &pool[e as usize],
                    xr,
                    hidden,
                    inter,
                    swiglu_limit,
                    round_f16,
                );
                for c in 0..hidden {
                    out[r * hidden + c] += f64::from(w) * y[c];
                }
            }
        }
        out
    }

    fn rel_err_f64(got: &[f32], want: &[f64]) -> f64 {
        assert_eq!(got.len(), want.len());
        let peak = want.iter().fold(1e-12f64, |m, &v| m.max(v.abs()));
        got.iter()
            .zip(want)
            .map(|(&g, &w)| (f64::from(g) - w).abs())
            .fold(0.0f64, f64::max)
            / peak
    }

    fn emulated_engine_with(
        ctx: &WgpuContext,
        frag: crate::engine::coop::Frag,
        quant_env: Option<bool>,
    ) -> Option<ComputeEngine> {
        let mut engine = ComputeEngine::new(ctx);
        engine.coop = Some(crate::engine::coop::Coop::emulating_with(
            ctx, frag, quant_env,
        )?);
        Some(engine)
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
                        let xh = f16_f64(xr[k]);
                        g += xh * f16_f64(ex.gate[i * h + k]);
                        u += xh * f16_f64(ex.up[i * h + k]);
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
                        sum += f16_f64(ar[i]) * f16_f64(ex.down[o * inter + i]);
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

    #[test]
    #[ignore = "needs a GPU"]
    fn coop_moe_emulated_matches_f64_rounded_reference_for_all_tile_patterns() {
        let ctx = pollster::block_on(WgpuContext::new());
        let Some(coop_engine) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, None)
        else {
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
        // Direct per-tile check at <= 1e-5 on every active tile of gate_up_q4 and down_q4
        // (1, 3, 15, 16, and 17=16+1 rows, with 0 tiles for expert 5).
        verify_coop_tiles_f64(
            (&ctx, &coop_engine),
            (&slots, &pool),
            picks1,
            (&x_data, &xt, &lt),
            &[(0, 1), (1, 3), (2, 15), (3, 16), (4, 16), (4, 1)],
        );

        // Chained end-to-end check (gate_up f32 SwiGLU -> down f16 staging): a ~1e-7 f32 vs f64
        // exp() difference straddling an f16 midpoint shifts one intermediate by 1 ULP(f16),
        // giving ~1.7e-5 max output delta; each individual tile above is bounded at <= 1e-5.
        for norm_topk in [true, false] {
            let out = UnifiedTensor::zeros(&ctx, &[rows, hidden]);
            coop_engine
                .moe_routed_rows_with(&ctx, &slots, picks1, (norm_topk, false), (&lt, &xt), &out)
                .expect("coop 1/3/15/16/17/0");
            let got = pollster::block_on(out.to_vec(&ctx)).expect("read");
            let want = routed_ref_f64(
                &pool,
                &x_data,
                &logits_data,
                (rows, hidden, inter, experts, 1),
                (norm_topk, 0.0, true),
            );
            let rel = rel_err_f64(&got, &want);
            assert!(
                rel <= 3e-5,
                "1/3/15/16/17/0 norm_topk={norm_topk}: rel err {rel:e} > 3e-5"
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
        );
        let out_all = UnifiedTensor::zeros(&ctx, &[all_rows, hidden]);
        coop_engine
            .moe_routed_rows(&ctx, &slots, picks1, (&lt_all, &xt_all), &out_all)
            .expect("coop all-on-one");
        let got_all = pollster::block_on(out_all.to_vec(&ctx)).expect("read all");
        let want_all = routed_ref_f64(
            &pool,
            &x_all,
            &one_logits,
            (all_rows, hidden, inter, experts, 1),
            (true, 0.0, true),
        );
        let rel_all = rel_err_f64(&got_all, &want_all);
        assert!(rel_all <= 3e-5, "all-on-one rel err {rel_all:e} > 3e-5");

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
        let mut want_blk = routed_ref_f64(
            &pool,
            &x_data,
            &r_logits,
            (rows, hidden, inter, experts, 2),
            (true, 0.0, true),
        );
        for r in 0..rows {
            let xr = &x_data[r * hidden..(r + 1) * hidden];
            let dot: f64 = xr
                .iter()
                .zip(&shared_gate_w)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let g = 1.0 / (1.0 + (-dot.clamp(-40.0, 40.0)).exp());
            let sy = expert_ref_f64(&shared_ex, xr, hidden, inter, 0.0, true);
            for c in 0..hidden {
                want_blk[r * hidden + c] += g * sy[c];
            }
        }
        let rel_blk = rel_err_f64(&got_blk, &want_blk);
        assert!(rel_blk <= 3e-5, "moe_block rel err {rel_blk:e} > 3e-5");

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
        let x2 = det_values(r2 * h2, 77, 1.5);
        let l2 = det_values(r2 * e2, 88, 1.0);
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
        let want2 = routed_ref_f64(&pool2, &x2, &l2, (r2, h2, i2, e2, k2), (true, 7.0, true));
        let rel2 = rel_err_f64(&gc2, &want2);
        assert!(rel2 <= 3e-5, "swiglu_limit rel err {rel2:e} > 3e-5");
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
            (true, 0.0, false),
        );
        let rel_retry = rel_err_f64(&got_retry, &want_f32);
        assert!(rel_retry <= 1e-5, "f32 repeat rel err {rel_retry:e} > 1e-5");

        // Part B: decoded Q4 weight overflow (code=15 * scale=5000.0 = 75000.0 > 65504.0).
        let Some(coop_w) = emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, None)
        else {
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
            (true, 0.0, false),
        );

        let mut cases: Vec<(&str, ComputeEngine)> = vec![("no_coop", ComputeEngine::new(&ctx))];
        if let Some(metal8) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Eight, Some(true))
        {
            cases.push(("frag_8x8_apple_metal", metal8));
        }
        if let Some(mut low_smem) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, Some(true))
        {
            low_smem.small_m_max_bytes = super::super::COOP_ROWS_WORKGROUP_BYTES - 1;
            cases.push(("smem_below_15888", low_smem));
        }
        if let Some(train_default) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, None)
        {
            // Training default: FERROTENSOR_COOP_QUANT unset and enable_inference_coop_quant NOT called.
            cases.push(("training_default_quant_off", train_default));
        }
        if let Some(explicit_off) =
            emulated_engine_with(&ctx, crate::engine::coop::Frag::Sixteen, Some(false))
        {
            explicit_off.enable_inference_coop_quant();
            cases.push(("explicit_coop_quant_0", explicit_off));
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
            let rel = rel_err_f64(&got, &want_f32);
            assert!(rel <= 1e-6, "{label}: rel err {rel:e} > 1e-6");
        }
    }
}
