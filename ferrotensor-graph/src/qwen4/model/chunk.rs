//! Chunked prefill: several prompt tokens go through a layer together. The
//! dense weights are read once per chunk, and the experts of a layer are run
//! expert by expert, so that each expert the chunk picks is read once however
//! many of its tokens pick it.

use super::super::read_ahead::buffer;
use super::resident::Resident;
use super::{
    attention_block, elapsed_ns, load_expert, row_of, vector, ExpertSlots, Key, Mixer, MoeLayer,
    Qwen4AttnShape, Qwen4Config, Qwen4Error, Qwen4Model, Qwen4Source, ReadAhead, SlotTable,
    StepTally, TokenEvent,
};
use ferrotensor_backend::{
    moe_route_skipping, ComputeEngine, MoeBlock, RowBatch, RowBuffers, RowEntry, UnifiedTensor,
    WgpuContext,
};
use std::collections::HashMap;
use std::time::Instant;

/// Recurrent state snapshot taken on-device before a multi-token chunked call
/// so an `f16` staging overflow can disable cooperative matrices and repeat cleanly.
enum RecurrentBackup {
    Empty,
    Saved {
        pos: usize,
        layer_tokens: u64,
        table_stats: Vec<(u64, u64, u64, Vec<u64>)>,
        ple_histories: Vec<Vec<u32>>,
        gdn_waiting: Vec<Option<usize>>,
        tensors: Vec<UnifiedTensor>,
        last_streams: Option<UnifiedTensor>,
    },
}

/// The experts of one token that a wave runs.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct WaveCall {
    /// Row of the token in the chunk.
    pub(super) token: usize,
    /// Which of the token's picks these are, in the order of the picks.
    pub(super) picks: Vec<usize>,
    /// The slot of each of them.
    pub(super) slots: Vec<u32>,
}

/// One pass over the expert slots of a layer: the experts to load into
/// slots, and the picks that the slots can then serve.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Wave {
    /// (slot, expert) pairs to read and write before the wave runs.
    pub(super) loads: Vec<(usize, u32)>,
    /// The picks of each token that the wave runs, in the order of the tokens.
    pub(super) calls: Vec<WaveCall>,
}

/// Rows of a chunk that one workgroup of the batched expert calls reads an
/// expert's weights for: 4, the better of the two tiles in the benchmark of
/// the kernels.
const ROW_TILE: usize = 4;

impl Wave {
    /// The picks of the wave as the entries of a [`RowBatch`]: one per
    /// (token, pick) of its calls, in the order of the calls.
    pub(super) fn entries(&self) -> Vec<RowEntry> {
        let mut entries = Vec::new();
        for call in &self.calls {
            for (&pick, &slot) in call.picks.iter().zip(&call.slots) {
                entries.push(RowEntry {
                    row: u32::try_from(call.token).unwrap_or(u32::MAX),
                    pick: u32::try_from(pick).unwrap_or(u32::MAX),
                    slot,
                });
            }
        }
        entries
    }
}

impl SlotTable {
    /// Plans the experts of a chunk in one layer, where `picks[t]` are the
    /// experts of token `t`. Every expert is in one wave, so it is loaded at
    /// most once; the first wave runs the picks whose experts are in a slot
    /// already. An expert that a later token of the chunk picks stays in its
    /// slot longer, so the pool ends with the experts of the last tokens. The
    /// table is left as the slots are after the last wave; a pick counts as a
    /// miss when it is the first of the chunk to need a load, else as a hit.
    pub(super) fn plan_chunk(&mut self, picks: &[Vec<u32>]) -> Result<Vec<Wave>, Qwen4Error> {
        let slots = self.expert_of.len();
        if slots == 0 {
            return Err(Qwen4Error("a layer has no expert slots".to_string()));
        }
        // Each expert of the chunk with its (token, pick) users, in the order
        // of the first use.
        let mut order: Vec<u32> = Vec::new();
        let mut users: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
        for (t, token_picks) in picks.iter().enumerate() {
            for (j, &expert) in token_picks.iter().enumerate() {
                let list = users.entry(expert).or_default();
                if list.is_empty() {
                    order.push(expert);
                }
                list.push((t, j));
            }
        }
        let last_use = |expert: u32| users.get(&expert).and_then(|u| u.last()).map(|u| u.0);
        let mut missing: Vec<u32> = order
            .iter()
            .copied()
            .filter(|e| !self.slot_of.contains_key(e))
            .collect();
        // The experts of the last tokens go in last, so they are the ones
        // the pool still holds for the tokens after the chunk.
        missing.sort_by_key(|&e| (last_use(e), e));
        let base = self.tick;
        // What a slot is worth keeping: an expert of this chunk by its last
        // use, any other by its age, and an empty slot nothing.
        let worth = |table: &Self, slot: usize| -> (u8, u64) {
            match table.expert_of[slot] {
                None => (0, 0),
                Some(e) => match last_use(e) {
                    Some(t) => (2, t as u64),
                    None => (1, table.used[slot]),
                },
            }
        };
        let mut waves = Vec::new();
        let mut next = 0;
        let mut first = true;
        while first || next < missing.len() {
            let mut wave = Wave::default();
            // In the first wave the experts of the chunk that are in a slot
            // have not run yet, so their slots stay.
            let mut victims: Vec<usize> = (0..slots)
                .filter(|&s| !first || self.expert_of[s].is_none_or(|e| !users.contains_key(&e)))
                .collect();
            victims.sort_by_key(|&s| (worth(self, s), s));
            let mut running: Vec<u32> = if first {
                order
                    .iter()
                    .copied()
                    .filter(|e| self.slot_of.contains_key(e))
                    .collect()
            } else {
                Vec::new()
            };
            for slot in victims {
                let Some(&expert) = missing.get(next) else {
                    break;
                };
                next += 1;
                if let Some(old) = self.expert_of[slot] {
                    self.slot_of.remove(&old);
                }
                self.expert_of[slot] = Some(expert);
                self.slot_of.insert(expert, slot);
                wave.loads.push((slot, expert));
                running.push(expert);
            }
            let mut calls: HashMap<usize, WaveCall> = HashMap::new();
            for expert in running {
                let Some(&slot) = self.slot_of.get(&expert) else {
                    continue;
                };
                for &(t, j) in users.get(&expert).map_or(&[][..], Vec::as_slice) {
                    let call = calls.entry(t).or_insert_with(|| WaveCall {
                        token: t,
                        picks: Vec::new(),
                        slots: Vec::new(),
                    });
                    call.picks.push(j);
                    call.slots.push(slot as u32);
                }
                self.used[slot] = base + 1 + last_use(expert).map_or(0, |t| t as u64);
            }
            wave.calls = calls.into_values().collect();
            wave.calls.sort_by_key(|c| c.token);
            for call in &mut wave.calls {
                // The picks of a token in their own order, as one call of
                // the one-token path has them.
                let mut pairs: Vec<(usize, u32)> = call
                    .picks
                    .iter()
                    .copied()
                    .zip(call.slots.iter().copied())
                    .collect();
                pairs.sort_unstable();
                call.picks = pairs.iter().map(|p| p.0).collect();
                call.slots = pairs.iter().map(|p| p.1).collect();
            }
            self.misses += wave.loads.len() as u64;
            if !wave.loads.is_empty() || !wave.calls.is_empty() {
                waves.push(wave);
            }
            first = false;
        }
        let total: usize = picks.iter().map(Vec::len).sum();
        let loads: usize = waves.iter().map(|w| w.loads.len()).sum();
        self.hits += (total - loads) as u64;
        self.tick = base + picks.len() as u64;
        Ok(waves)
    }
}

/// What the chunk code needs of the model to run the experts of one layer.
struct ChunkMoe<'a> {
    config: &'a Qwen4Config,
    source: &'a dyn Qwen4Source,
    pool: Option<&'a ReadAhead>,
    layer: usize,
    route_k: usize,
    skip_beta: f32,
    /// The buffers of the batched expert calls, shared by every layer.
    buffers: &'a RowBuffers,
}

impl ChunkMoe<'_> {
    /// Queues the reads of `wave` in the reader pool, when there is one.
    fn issue(&self, wave: Option<&Wave>) {
        if let (Some(pool), Some(wave)) = (self.pool, wave) {
            for &(_, expert) in &wave.loads {
                pool.issue((self.layer, expert));
            }
        }
    }

    /// Writes the experts of `loads` into their slots, from the reader pool
    /// or with one read after the other.
    fn load(
        &self,
        ctx: &WgpuContext,
        slots: &ExpertSlots,
        loads: &[(usize, u32)],
        tally: &mut StepTally,
    ) -> Result<(), Qwen4Error> {
        if loads.is_empty() {
            return Ok(());
        }
        // The kernels recorded so far read the slots as they are now: they
        // go to the GPU before a slot gets new bytes.
        ctx.flush();
        let Some(pool) = self.pool else {
            for &(slot, expert) in loads {
                let cost = load_expert(ctx, self.source, slots, self.layer, slot, expert as usize)?;
                tally.reads += 1;
                tally.bytes += cost.bytes;
                tally.read_ns += cost.ns;
                tally.read_max_ns = tally
                    .read_max_ns
                    .max(u32::try_from(cost.ns).unwrap_or(u32::MAX));
            }
            return Ok(());
        };
        let mut remaining: Vec<Key> = loads.iter().map(|l| (self.layer, l.1)).collect();
        while !remaining.is_empty() {
            let waited = Instant::now();
            let landed = pool.wait_any(&remaining)?;
            tally.read_ns += elapsed_ns(waited);
            remaining.retain(|k| *k != landed.key);
            let entry = buffer(landed.result)?;
            let slot = loads
                .iter()
                .find(|l| l.1 == landed.key.1)
                .map(|l| l.0)
                .ok_or_else(|| {
                    Qwen4Error("an expert landed that no slot was waiting for".to_string())
                })?;
            slots
                .write_slot_bytes(ctx, slot, entry.entry())
                .map_err(Qwen4Error)?;
            tally.reads += 1;
            tally.bytes += entry.entry_bytes() as u64;
            tally.read_max_ns = tally
                .read_max_ns
                .max(u32::try_from(landed.read_ns).unwrap_or(u32::MAX));
            pool.recycle(entry);
        }
        Ok(())
    }

    /// The expert block of one layer for the rows of `x` (`[rows, hidden]`):
    /// returns the block output `[rows, hidden]` and the picks of each row.
    fn forward(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        moe: &mut MoeLayer,
        x: &UnifiedTensor,
        tally: &mut StepTally,
        mut resident: Option<&mut Resident>,
    ) -> Result<(UnifiedTensor, Vec<Vec<u32>>), Qwen4Error> {
        let hidden = self.config.hidden;
        let experts = self.config.experts;
        let rows = x.shape.iter().product::<usize>() / hidden;
        let x = x.reshaped(&[rows, hidden]);
        let logits = engine
            .moe_router_logits(ctx, &moe.router, &x)
            .map_err(Qwen4Error)?;
        let logits =
            pollster::block_on(logits.to_vec(ctx)).map_err(|e| Qwen4Error(e.to_string()))?;
        let mut picks = Vec::with_capacity(rows);
        let mut weights = Vec::with_capacity(rows);
        for row in logits.chunks_exact(experts).take(rows) {
            let routing = moe_route_skipping(
                row,
                self.route_k,
                self.config.norm_topk_prob,
                self.skip_beta,
            )
            .map_err(Qwen4Error)?;
            if let Some(resident) = resident.as_deref_mut() {
                resident.observe(self.layer, &routing);
            }
            picks.push(routing.experts);
            weights.push(routing.weights);
        }
        let (hits, misses) = (moe.table.hits, moe.table.misses);
        let waves = moe.table.plan_chunk(&picks)?;
        tally.hits += u32::try_from(moe.table.hits - hits).unwrap_or(u32::MAX);
        tally.misses += u32::try_from(moe.table.misses - misses).unwrap_or(u32::MAX);
        // One batch for the layer: the table of every wave, written once.
        // The routed experts of all rows then take two dispatches a wave and
        // one combine after the last. A single row keeps the calls of the
        // one-token path, so that it has the bits of a step.
        let batch = if rows > 1 {
            let entries: Vec<Vec<RowEntry>> = waves.iter().map(Wave::entries).collect();
            let batch = RowBatch::from_entries(ROW_TILE, &weights, &entries).map_err(Qwen4Error)?;
            self.buffers.fill(ctx, &batch).map_err(Qwen4Error)?;
            Some(batch)
        } else {
            None
        };
        // The reads of the first wave start before the shared expert is
        // recorded, so the reader threads work from the first moment.
        self.issue(waves.first());
        let out = UnifiedTensor::zeros(ctx, &[rows, hidden]);
        if rows > 1 {
            engine
                .moe_shared_rows(ctx, &moe.shared, &moe.shared_gate, &x, &out)
                .map_err(Qwen4Error)?;
        } else {
            // The shared expert is added to zeros: `0 + shared` has the bits of
            // `shared`, which the one-token path writes first.
            for t in 0..rows {
                engine
                    .moe_shared_expert(ctx, &moe.shared, &moe.shared_gate, &x, t, &out)
                    .map_err(Qwen4Error)?;
            }
        }
        for (w, wave) in waves.iter().enumerate() {
            // The reads of the next wave land while this one runs. No more
            // than two waves are read at a time, so the entries that wait
            // on the host stay within two pools.
            self.issue(waves.get(w + 1));
            self.load(ctx, &moe.experts, &wave.loads, tally)?;
            if let Some(batch) = &batch {
                if !wave.calls.is_empty() {
                    engine
                        .moe_experts_rows(ctx, &moe.experts, &x, batch, self.buffers, w)
                        .map_err(Qwen4Error)?;
                }
            } else {
                for call in &wave.calls {
                    let part: Vec<f32> =
                        call.picks.iter().map(|&j| weights[call.token][j]).collect();
                    let part = UnifiedTensor::new(ctx, &part, &[part.len()]);
                    engine
                        .moe_experts(
                            ctx,
                            &moe.experts,
                            &x,
                            call.token,
                            &call.slots,
                            &part,
                            &out,
                            true,
                        )
                        .map_err(Qwen4Error)?;
                }
            }
        }
        if let Some(batch) = &batch {
            engine
                .moe_combine_rows(ctx, &moe.experts, batch, self.buffers, &out, true)
                .map_err(Qwen4Error)?;
        }
        if let Some(pool) = self.pool {
            // What a guess of an earlier token read for this layer and the
            // chunk did not take.
            pool.discard_layer(self.layer);
        }
        Ok((out, picks))
    }
}

/// What [`Qwen4Model::run_chunk`] computes from the final layer's streams.
enum ChunkHead<'a> {
    None,
    Last,
    Nll {
        targets: &'a [u32],
        out: &'a mut Vec<(f64, u32)>,
    },
}

/// Computes `f64` cross-entropy NLL and argmax token for `targets.len()` rows split
/// across head output chunks `parts` (`(flat_f32_rows, chunk_vocab_width)`).
pub(in crate::qwen4) fn score_chunked_logits_nll(
    parts: &[(Vec<f32>, usize)],
    targets: &[u32],
    out: &mut Vec<(f64, u32)>,
) -> Result<(), Qwen4Error> {
    for (r, &target_u32) in targets.iter().enumerate() {
        let target = target_u32 as usize;
        let mut max_v = f64::NEG_INFINITY;
        let mut best_id = 0u32;
        let mut target_v = f64::NEG_INFINITY;
        let mut col_base = 0usize;
        for (pv, w) in parts {
            let row = &pv[r * *w..(r + 1) * *w];
            for (j, &val) in row.iter().enumerate() {
                let vf = f64::from(val);
                if vf > max_v {
                    max_v = vf;
                    best_id = u32::try_from(col_base + j).unwrap_or(u32::MAX);
                }
            }
            if target >= col_base && target < col_base + *w {
                target_v = f64::from(row[target - col_base]);
            }
            col_base += *w;
        }
        let mut sum_exp = 0.0f64;
        for (pv, w) in parts {
            let row = &pv[r * *w..(r + 1) * *w];
            for &val in row {
                sum_exp += (f64::from(val) - max_v).exp();
            }
        }
        let nll = -(target_v - (max_v + sum_exp.ln()));
        if !nll.is_finite() {
            return Err(Qwen4Error(format!(
                "non-finite NLL ({nll}) at target token {target_u32}"
            )));
        }
        out.push((nll, best_id));
    }
    Ok(())
}

/// Notification passed to the per-chunk callback of chunked Qwen4 prefill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkEvent {
    /// `usize` prompt tokens just finished on the device.
    Ran(usize),
    /// A cooperative-matrix `f16` overflow was detected; device state has been
    /// restored to the start of the call and chunks will replay on `f32`.
    Rollback,
}

/// Whether chunked prefill should continue to the next chunk or stop early
/// (for example on a request timeout or disconnected client).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkStep {
    /// Run remaining chunks.
    Continue,
    /// Stop after the chunks already run.
    Stop,
}

impl Qwen4Model {
    /// Runs `tokens` in order, `chunk` of them at a time, and returns `(nll, top1_id)`
    /// in `f64` for every position `0..tokens.len() - 1` predicting `tokens[pos + 1]`.
    ///
    /// # Errors
    /// As [`prefill_chunked`](Self::prefill_chunked), or if any logit is non-finite.
    pub fn prefill_nll(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
        chunk: usize,
    ) -> Result<Vec<(f64, u32)>, Qwen4Error> {
        if tokens.len() < 2 {
            return Ok(Vec::new());
        }
        let step = chunk.max(1);
        let guard = tokens.len() > 1
            && (engine.coop_quant_active() || (self.f16_weights && engine.coop_matmul_active()));
        let ov_before = if guard {
            pollster::block_on(engine.coop_f16_overflows(ctx)).map_err(|e| {
                Qwen4Error(format!(
                    "cannot read cooperative-matrix overflow counter: {e}"
                ))
            })?
        } else {
            0
        };
        let backup = guard.then(|| self.capture_recurrent_backup(ctx, engine));
        let mut retried = false;
        loop {
            let mut out = Vec::with_capacity(tokens.len() - 1);
            let mut base = 0usize;
            let mut chunk_err = None;
            for part in tokens.chunks(step) {
                let end = (base + part.len() + 1).min(tokens.len());
                let targets = &tokens[base + 1..end];
                if let Err(e) = self.run_chunk(
                    ctx,
                    engine,
                    part,
                    ChunkHead::Nll {
                        targets,
                        out: &mut out,
                    },
                ) {
                    chunk_err = Some(e);
                    break;
                }
                base += part.len();
            }
            if guard && !retried && engine.coop_matmul_active() {
                let ov_after = pollster::block_on(engine.coop_f16_overflows(ctx)).map_err(|e| {
                    Qwen4Error(format!(
                        "cannot read cooperative-matrix overflow counter: {e}"
                    ))
                })?;
                if ov_after > ov_before {
                    self.last_coop_overflows += ov_after - ov_before;
                    engine.disable_coop();
                    if let Some(ref snap) = backup {
                        self.restore_recurrent_backup(ctx, engine, snap)?;
                    }
                    retried = true;
                    continue;
                }
            }
            if let Some(e) = chunk_err {
                return Err(e);
            }
            return Ok(out);
        }
    }

    /// Runs `tokens` in order, `chunk` of them at a time, and returns the
    /// logits after the last. The result is that of
    /// [`prefill`](Self::prefill) up to rounding: the sums of a chunk are
    /// taken in another order. A `chunk` of 0 or 1 is the loop of steps.
    ///
    /// # Errors
    /// As [`step`](Self::step), when `tokens` is empty, and when the draft
    /// head is on and [`mtp_fill`](Self::mtp_fill) did not follow the chunk
    /// before: with the head, a call takes one chunk at most.
    pub fn prefill_chunked(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
        chunk: usize,
    ) -> Result<Vec<f32>, Qwen4Error> {
        self.prefill_chunked_with(ctx, engine, tokens, chunk, |_, _| Ok(ChunkStep::Continue))
    }

    /// As [`prefill_chunked`](Self::prefill_chunked), calling `on_chunk` after
    /// each chunk of tokens (and on overflow rollback before replaying on `f32`)
    /// so callers can inspect memory, check deadlines, or stop early while
    /// keeping one overflow guard over the whole prompt.
    ///
    /// # Errors
    /// As [`prefill_chunked`](Self::prefill_chunked) or when `on_chunk` fails.
    pub fn prefill_chunked_with<F>(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
        chunk: usize,
        mut on_chunk: F,
    ) -> Result<Vec<f32>, Qwen4Error>
    where
        F: FnMut(&mut Self, ChunkEvent) -> Result<ChunkStep, Qwen4Error>,
    {
        if tokens.is_empty() {
            return Err(Qwen4Error("no tokens to run".to_string()));
        }
        if chunk <= 1 {
            let mut logits = Vec::new();
            let last = tokens.len() - 1;
            for (i, &token) in tokens.iter().enumerate() {
                if i == last {
                    logits = self.step(ctx, engine, token)?;
                } else {
                    self.advance(ctx, engine, token)?;
                }
                if matches!(on_chunk(self, ChunkEvent::Ran(1))?, ChunkStep::Stop) {
                    break;
                }
            }
            return Ok(logits);
        }
        self.run_chunked(ctx, engine, tokens, chunk, true, on_chunk)
    }

    /// Runs `tokens` in order, `chunk` of them at a time, for the state only,
    /// as a loop of [`advance`](Self::advance) does up to rounding.
    ///
    /// # Errors
    /// As [`prefill_chunked`](Self::prefill_chunked); no tokens are no error.
    pub fn advance_chunked(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
        chunk: usize,
    ) -> Result<(), Qwen4Error> {
        self.advance_chunked_with(ctx, engine, tokens, chunk, |_, _| Ok(ChunkStep::Continue))
    }

    /// As [`advance_chunked`](Self::advance_chunked), calling `on_chunk` after
    /// each chunk of tokens (and on overflow rollback before replaying on `f32`).
    ///
    /// # Errors
    /// As [`advance_chunked`](Self::advance_chunked) or when `on_chunk` fails.
    pub fn advance_chunked_with<F>(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
        chunk: usize,
        mut on_chunk: F,
    ) -> Result<(), Qwen4Error>
    where
        F: FnMut(&mut Self, ChunkEvent) -> Result<ChunkStep, Qwen4Error>,
    {
        if tokens.is_empty() {
            return Ok(());
        }
        if chunk <= 1 {
            for &token in tokens {
                self.advance(ctx, engine, token)?;
                if matches!(on_chunk(self, ChunkEvent::Ran(1))?, ChunkStep::Stop) {
                    break;
                }
            }
            return Ok(());
        }
        self.run_chunked(ctx, engine, tokens, chunk, false, on_chunk)?;
        Ok(())
    }

    fn run_chunked<F>(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
        chunk: usize,
        want_last_logits: bool,
        mut on_chunk: F,
    ) -> Result<Vec<f32>, Qwen4Error>
    where
        F: FnMut(&mut Self, ChunkEvent) -> Result<ChunkStep, Qwen4Error>,
    {
        let guard = tokens.len() > 1
            && (engine.coop_quant_active() || (self.f16_weights && engine.coop_matmul_active()));
        let ov_before = if guard {
            pollster::block_on(engine.coop_f16_overflows(ctx)).map_err(|e| {
                Qwen4Error(format!(
                    "cannot read cooperative-matrix overflow counter: {e}"
                ))
            })?
        } else {
            0
        };
        let backup = guard.then(|| self.capture_recurrent_backup(ctx, engine));
        let mut retried = false;
        let mut active = tokens;
        let mut need_logits = want_last_logits;
        loop {
            let mut logits = Vec::new();
            let mut chunk_err: Option<Qwen4Error> = None;
            let mut cb_err: Option<Qwen4Error> = None;
            let mut stopped_early = false;
            let mut ran_tokens = 0usize;
            let last = active.len().div_ceil(chunk) - 1;
            for (i, part) in active.chunks(chunk).enumerate() {
                let mode = if need_logits && i == last {
                    ChunkHead::Last
                } else {
                    ChunkHead::None
                };
                match self.run_chunk(ctx, engine, part, mode) {
                    Ok(v) => {
                        logits = v;
                        ran_tokens += part.len();
                        match on_chunk(self, ChunkEvent::Ran(part.len())) {
                            Ok(ChunkStep::Continue) => {}
                            Ok(ChunkStep::Stop) => {
                                stopped_early = true;
                                break;
                            }
                            Err(e) => {
                                cb_err = Some(e);
                                break;
                            }
                        }
                    }
                    Err(e) => {
                        chunk_err = Some(e);
                        break;
                    }
                }
            }
            if guard && !retried && engine.coop_matmul_active() {
                let ov_after = pollster::block_on(engine.coop_f16_overflows(ctx)).map_err(|e| {
                    Qwen4Error(format!(
                        "cannot read cooperative-matrix overflow counter: {e}"
                    ))
                })?;
                if ov_after > ov_before {
                    let grown = ov_after - ov_before;
                    self.last_coop_overflows += grown;
                    engine.disable_coop();
                    if let Some(ref snap) = backup {
                        self.restore_recurrent_backup(ctx, engine, snap)?;
                    }
                    let rollback_res = on_chunk(self, ChunkEvent::Rollback);
                    if let Some(e) = cb_err {
                        return Err(e);
                    }
                    if matches!(rollback_res?, ChunkStep::Stop) {
                        return Ok(Vec::new());
                    }
                    if stopped_early && ran_tokens < active.len() {
                        active = &active[..ran_tokens];
                        need_logits = false;
                    }
                    retried = true;
                    continue;
                }
            }
            if let Some(e) = chunk_err {
                return Err(e);
            }
            if let Some(e) = cb_err {
                return Err(e);
            }
            return Ok(logits);
        }
    }

    fn capture_recurrent_backup(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
    ) -> RecurrentBackup {
        if self.pos == 0 {
            return RecurrentBackup::Empty;
        }
        let mut ple_histories = Vec::new();
        let mut tensors = Vec::new();
        let mut gdn_waiting = Vec::new();
        let mut table_stats = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            table_stats.push((
                layer.moe.table.hits,
                layer.moe.table.misses,
                layer.moe.table.tick,
                layer.moe.table.used.clone(),
            ));
            if let Some(ple) = &layer.ple {
                ple_histories.push(ple.hasher().history().to_vec());
                let src = ple.conv_state();
                let copy = UnifiedTensor::empty_shared(ctx, &src.shape, src.dtype);
                engine.copy_tensor(ctx, src, &copy, 0);
                tensors.push(copy);
            }
            match &layer.mixer {
                Mixer::Linear(gdn) => {
                    for src in gdn.state_tensors() {
                        let copy = UnifiedTensor::empty_shared(ctx, &src.shape, src.dtype);
                        engine.copy_tensor(ctx, src, &copy, 0);
                        tensors.push(copy);
                    }
                    if let Some(list) = gdn.updates() {
                        let pending = list.pending();
                        gdn_waiting.push(Some(pending));
                        if pending > 0 {
                            let src = list.tensor();
                            let copy = UnifiedTensor::empty_shared(ctx, &src.shape, src.dtype);
                            engine.copy_tensor(ctx, src, &copy, 0);
                            tensors.push(copy);
                        }
                    } else {
                        gdn_waiting.push(None);
                    }
                }
                Mixer::Attention(a) => {
                    if let Some(ix) = &a.indexer {
                        let src = &ix.krows;
                        let copy = UnifiedTensor::empty_shared(ctx, &src.shape, src.dtype);
                        engine.copy_tensor(ctx, src, &copy, 0);
                        tensors.push(copy);
                    }
                }
            }
        }
        let last_streams = self.last_streams.as_ref().map(|src| {
            let copy = UnifiedTensor::empty_shared(ctx, &src.shape, src.dtype);
            engine.copy_tensor(ctx, src, &copy, 0);
            copy
        });
        RecurrentBackup::Saved {
            pos: self.pos,
            layer_tokens: self.layer_tokens,
            table_stats,
            ple_histories,
            gdn_waiting,
            tensors,
            last_streams,
        }
    }

    fn restore_recurrent_backup(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        backup: &RecurrentBackup,
    ) -> Result<(), Qwen4Error> {
        match backup {
            RecurrentBackup::Empty => {
                let saved_ov = self.last_coop_overflows;
                self.reset(ctx);
                self.last_coop_overflows = saved_ov;
                self.last_streams = None;
                self.layer_tokens = 0;
                for layer in &mut self.layers {
                    layer.moe.table.hits = 0;
                    layer.moe.table.misses = 0;
                    layer.moe.table.tick = 0;
                    layer.moe.table.used.fill(0);
                }
                Ok(())
            }
            RecurrentBackup::Saved {
                pos,
                layer_tokens,
                table_stats,
                ple_histories,
                gdn_waiting,
                tensors,
                last_streams,
            } => {
                let mut h_idx = 0usize;
                let mut t_idx = 0usize;
                let mut g_idx = 0usize;
                for (layer, (hits, misses, tick, used)) in self.layers.iter_mut().zip(table_stats) {
                    layer.moe.table.hits = *hits;
                    layer.moe.table.misses = *misses;
                    layer.moe.table.tick = *tick;
                    layer.moe.table.used.clone_from(used);
                    if let Some(ple) = &mut layer.ple {
                        ple.hasher_mut().set_history(&ple_histories[h_idx])?;
                        h_idx += 1;
                        engine.copy_tensor(ctx, &tensors[t_idx], ple.conv_state(), 0);
                        t_idx += 1;
                    }
                    match &mut layer.mixer {
                        Mixer::Linear(gdn) => {
                            for dst in gdn.state_tensors() {
                                engine.copy_tensor(ctx, &tensors[t_idx], dst, 0);
                                t_idx += 1;
                            }
                            let pending = gdn_waiting[g_idx];
                            g_idx += 1;
                            if let (Some(list), Some(n)) = (gdn.updates(), pending) {
                                if n > 0 {
                                    engine.copy_tensor(ctx, &tensors[t_idx], list.tensor(), 0);
                                    t_idx += 1;
                                }
                                list.restore(n)?;
                            }
                        }
                        Mixer::Attention(a) => {
                            if let Some(ix) = &a.indexer {
                                engine.copy_tensor(ctx, &tensors[t_idx], &ix.krows, 0);
                                t_idx += 1;
                            }
                        }
                    }
                }
                if let Some(mtp) = self.mtp.as_mut() {
                    mtp.waiting = None;
                }
                self.last_streams = last_streams.as_ref().map(|src| {
                    let copy = UnifiedTensor::empty_shared(ctx, &src.shape, src.dtype);
                    engine.copy_tensor(ctx, src, &copy, 0);
                    copy
                });
                self.pos = *pos;
                self.layer_tokens = *layer_tokens;
                Ok(())
            }
        }
    }

    /// One chunk through the layers; without `ChunkHead::Last` the returned logits are empty.
    fn run_chunk(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
        head: ChunkHead<'_>,
    ) -> Result<Vec<f32>, Qwen4Error> {
        let Qwen4Config {
            hidden,
            hc_streams: streams,
            vocab,
            top_k,
            ..
        } = self.config;
        self.no_open_pass()?;
        let rows = tokens.len();
        if self.mtp.as_ref().is_some_and(|head| head.waiting.is_some()) {
            return Err(Qwen4Error(
                "the draft head has not taken in the chunk before: call mtp_fill".to_string(),
            ));
        }
        if let Some(&token) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(Qwen4Error(format!(
                "token {token} is outside the vocabulary of {vocab}"
            )));
        }
        if self.pos + rows > self.positions {
            return Err(Qwen4Error(format!(
                "the sequence is full at {} tokens: build the model with more positions (--context)",
                self.positions
            )));
        }
        let total = streams * hidden;
        let mut embedded = Vec::with_capacity(rows * total);
        for &token in tokens {
            let embedding = self
                .source
                .rows("model.embed_tokens.weight", token as usize, 1)?;
            for _ in 0..streams {
                embedded.extend_from_slice(&embedding);
            }
        }
        let mut x = vector(ctx, &embedded).reshaped(&[rows, total]);
        let pos = self.pos;
        let trace = self.trace.clone();
        let started = trace
            .as_ref()
            .map(|_| (Instant::now(), ctx.gpu_wait_time()));
        let layers = self.layers.len();
        // The picks of every token, layer by layer, for the trace.
        let mut routes = vec![
            0u16;
            if trace.is_some() {
                rows * layers * top_k
            } else {
                0
            }
        ];
        let mut tally = StepTally::default();
        let attn_shape = Qwen4AttnShape {
            heads: self.config.heads,
            kv_heads: self.config.kv_heads,
            head_dim: self.config.head_dim,
            rot_dim: self.config.rot_dim,
        };
        let all_gpu = self.all_layers_gpu_routed(ctx, engine);
        // The buffers of the batched expert calls, made at the first host-routed
        // chunk and again only for a larger one.
        if !all_gpu {
            let entries = rows * self.route_k.max(top_k);
            if self
                .row_buffers
                .as_ref()
                .is_none_or(|(have, _)| *have < rows)
            {
                let made =
                    RowBuffers::with_capacity(ctx, &self.layers[0].moe.experts, rows, entries)
                        .map_err(Qwen4Error)?;
                self.row_buffers = Some((rows, made));
            }
        }
        let gpu_route = self.exact_gpu_routing();
        for l in 0..layers {
            let layer = &mut self.layers[l];
            if let Some(ple) = &mut layer.ple {
                x = ple.apply(ctx, engine, &x, tokens)?;
            }
            let mixed = layer.attn_hc.mix(ctx, engine, &x)?;
            let block = match &layer.mixer {
                Mixer::Linear(gdn) => gdn.step(ctx, engine, &mixed.block_input)?,
                Mixer::Attention(a) => {
                    let out = attention_block(
                        ctx,
                        engine,
                        a,
                        &self.config,
                        attn_shape,
                        &mixed.block_input,
                        pos,
                    )?;
                    a.o.forward_rows(ctx, engine, &out, rows)
                }
            };
            // The expert block of the last layer feeds only the head, and
            // the head reads only the last token (a trace wants the picks
            // of every token, the draft head the streams).
            let tail = l + 1 == layers
                && trace.is_none()
                && self.mtp.is_none()
                && !matches!(head, ChunkHead::Nll { .. });
            if tail && matches!(head, ChunkHead::None) {
                break;
            }
            x = layer.attn_hc.combine(ctx, engine, &x, &block, &mixed)?;
            if tail {
                x = row_of(ctx, engine, &x, rows - 1, total);
            }
            let mixed = layer.mlp_hc.mix(ctx, engine, &x)?;
            let moe_out = if gpu_route
                && layer
                    .moe
                    .can_route_on_gpu(ctx, engine, &self.config, self.route_k)
            {
                let moe_rows = mixed.block_input.shape.iter().product::<usize>() / hidden;
                let out = UnifiedTensor::empty(ctx, &[moe_rows, hidden]);
                let moe = &mut layer.moe;
                let block = MoeBlock {
                    router: &moe.router,
                    experts: &moe.experts,
                    shared: &moe.shared,
                    shared_gate: &moe.shared_gate,
                    top_k: self.route_k,
                    norm_topk_prob: self.config.norm_topk_prob,
                    skip_beta: 0.0,
                };
                engine
                    .moe_block_routed_rows(ctx, &block, &mixed.block_input, &out)
                    .map_err(Qwen4Error)?;
                moe.table.hits += (moe_rows * top_k) as u64;
                moe.table.tick += moe_rows as u64;
                self.layer_tokens += moe_rows as u64;
                out
            } else {
                let Some((_, buffers)) = self.row_buffers.as_ref() else {
                    return Err(Qwen4Error("the row buffers are missing".to_string()));
                };
                let chunk = ChunkMoe {
                    config: &self.config,
                    source: self.source.as_ref(),
                    pool: self.read_ahead.as_ref(),
                    layer: l,
                    route_k: self.route_k,
                    skip_beta: self.skip_experts,
                    buffers,
                };
                let (moe_out, picks) = chunk.forward(
                    ctx,
                    engine,
                    &mut layer.moe,
                    &mixed.block_input,
                    &mut tally,
                    self.resident.as_mut(),
                )?;
                self.layer_tokens += picks.len() as u64;
                if trace.is_some() {
                    for (t, token_picks) in picks.iter().enumerate() {
                        // As in a step: the unused entries of a token that
                        // skipped experts repeat its last pick.
                        let mut last = 0;
                        let at = (t * layers + l) * top_k;
                        for (i, id) in routes[at..at + top_k].iter_mut().enumerate() {
                            if let Some(&pick) = token_picks.get(i) {
                                last = u16::try_from(pick).unwrap_or(u16::MAX);
                            }
                            *id = last;
                        }
                    }
                }
                moe_out
            };
            x = layer.mlp_hc.combine(ctx, engine, &x, &moe_out, &mixed)?;
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.waiting = Some((pos, x.clone()));
            self.last_streams = Some(row_of(ctx, engine, &x, rows - 1, total));
        }
        let mut logits = Vec::new();
        match head {
            ChunkHead::Last => {
                let x = row_of(ctx, engine, &x, rows - 1, total);
                let last = self.mixer_hc.mix(ctx, engine, &x)?;
                let parts: Vec<UnifiedTensor> = self
                    .head
                    .iter()
                    .map(|(proj, _)| proj.forward(ctx, engine, &last.block_input))
                    .collect();
                let refs: Vec<&UnifiedTensor> = parts.iter().collect();
                logits = pollster::block_on(UnifiedTensor::to_vec_joined(ctx, &refs))
                    .map_err(|e| Qwen4Error(e.to_string()))?;
                super::reject_nan_logits(&logits)?;
            }
            ChunkHead::Nll { targets, out } => {
                for start in (0..targets.len()).step_by(16) {
                    let sub = (targets.len() - start).min(16);
                    let x_sub = UnifiedTensor::empty(ctx, &[sub, total]);
                    engine.copy_tensor_slice(
                        ctx,
                        &x,
                        start * total * 4,
                        &x_sub,
                        0,
                        sub * total * 4,
                    );
                    let mixed = self.mixer_hc.mix(ctx, engine, &x_sub)?;
                    let parts: Vec<UnifiedTensor> = self
                        .head
                        .iter()
                        .map(|(proj, _)| proj.forward_rows(ctx, engine, &mixed.block_input, sub))
                        .collect();
                    let refs: Vec<&UnifiedTensor> = parts.iter().collect();
                    let raw = pollster::block_on(UnifiedTensor::read_many(ctx, &refs))
                        .map_err(|e| Qwen4Error(e.to_string()))?;
                    let mut part_vecs = Vec::with_capacity(parts.len());
                    for (t, v) in parts.iter().zip(raw) {
                        super::reject_nan_logits(&v)?;
                        part_vecs.push((v, t.shape[1]));
                    }
                    score_chunked_logits_nll(&part_vecs, &targets[start..start + sub], out)?;
                }
            }
            ChunkHead::None => {
                // No readback ends this chunk, so its kernels are handed to the
                // GPU here and run while the host prepares the next one.
                ctx.flush();
            }
        }
        if let (Some(trace), Some((started, gpu_wait))) = (trace, started) {
            // The clocks and the reads belong to the chunk as a whole: each
            // token gets an equal share, and the last one the remainder.
            let n = rows as u64;
            let wall = elapsed_ns(started);
            let gpu = u64::try_from(ctx.gpu_wait_time().saturating_sub(gpu_wait).as_nanos())
                .unwrap_or(u64::MAX);
            let share = |sum: u64, t: usize| sum / n + if t + 1 == rows { sum % n } else { 0 };
            let share32 = |sum: u32, t: usize| u32::try_from(share(u64::from(sum), t)).unwrap_or(0);
            for (t, &token) in tokens.iter().enumerate() {
                trace.token(&TokenEvent {
                    pos: u32::try_from(pos + t).unwrap_or(u32::MAX),
                    token,
                    hits: share32(tally.hits, t),
                    misses: share32(tally.misses, t),
                    prefetch: None,
                    draft: None,
                    ssd_reads: share32(tally.reads, t),
                    ssd_bytes: share(tally.bytes, t),
                    ssd_max_ns: tally.read_max_ns,
                    wall_ns: share(wall, t),
                    ssd_ns: share(tally.read_ns, t),
                    gpu_wait_ns: share(gpu, t),
                    experts: &routes[t * layers * top_k..(t + 1) * layers * top_k],
                });
            }
        }
        self.pos += rows;
        Ok(logits)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Runs `waves` on a model of the slots, the way the GPU would: returns
    /// the (token, pick) pairs served, and checks that a call reads a slot
    /// that holds the expert of its pick.
    fn replay(
        before: &[Option<u32>],
        waves: &[Wave],
        picks: &[Vec<u32>],
    ) -> (Vec<(usize, usize)>, Vec<Option<u32>>) {
        let mut slots = before.to_vec();
        let mut served = Vec::new();
        for wave in waves {
            for &(slot, expert) in &wave.loads {
                slots[slot] = Some(expert);
            }
            for call in &wave.calls {
                assert_eq!(call.picks.len(), call.slots.len());
                assert!(call.picks.windows(2).all(|w| w[0] < w[1]));
                for (&j, &slot) in call.picks.iter().zip(&call.slots) {
                    assert_eq!(slots[slot as usize], Some(picks[call.token][j]));
                    served.push((call.token, j));
                }
            }
        }
        served.sort_unstable();
        (served, slots)
    }

    #[test]
    fn a_chunk_loads_each_expert_once_and_serves_every_pick() {
        let mut table = SlotTable::new(3);
        // Experts 7 and 9 are in slots 0 and 1 from an earlier token.
        table.place(&[7, 9]).unwrap();
        let before = table.expert_of.clone();
        let (hits, misses) = (table.hits, table.misses);
        let picks = vec![vec![1, 7], vec![2, 1], vec![3, 4], vec![7, 5], vec![5, 2]];
        let waves = table.plan_chunk(&picks).unwrap();

        // The union is 1, 2, 3, 4, 5, 7: 7 is in a slot, the other five load once each.
        let mut loaded: Vec<u32> = waves
            .iter()
            .flat_map(|w| w.loads.iter().map(|l| l.1))
            .collect();
        // By the last token that uses them: 1 (token 1), 3 and 4 (token 2), 2 and 5 (token 4).
        assert_eq!(loaded, vec![1, 3, 4, 2, 5]);
        loaded.sort_unstable();
        assert_eq!(loaded, vec![1, 2, 3, 4, 5]);
        // The first wave keeps expert 7 and fills the two other slots; then
        // three slots a wave: 2 loads, then 3, of 5 in all.
        assert_eq!(
            waves.iter().map(|w| w.loads.len()).collect::<Vec<_>>(),
            vec![2, 3]
        );
        assert_eq!(waves[0].loads, vec![(2, 1), (1, 3)]);

        let (served, after) = replay(&before, &waves, &picks);
        let all: Vec<(usize, usize)> = (0..5).flat_map(|t| [(t, 0), (t, 1)]).collect();
        assert_eq!(served, all);
        // The batch of the layer: every (row, pick) is in the entries of
        // exactly one wave, and the slot of an entry holds its expert then.
        let entries: Vec<Vec<RowEntry>> = waves.iter().map(Wave::entries).collect();
        let mut seen: Vec<(u32, u32)> = entries.iter().flatten().map(|e| (e.row, e.pick)).collect();
        seen.sort_unstable();
        let every: Vec<(u32, u32)> = (0..5).flat_map(|t| [(t, 0), (t, 1)]).collect();
        assert_eq!(seen, every);
        let mut slots = before.clone();
        for (wave, entries) in waves.iter().zip(&entries) {
            for &(slot, expert) in &wave.loads {
                slots[slot] = Some(expert);
            }
            for e in entries {
                assert_eq!(
                    slots[e.slot as usize],
                    Some(picks[e.row as usize][e.pick as usize])
                );
            }
        }
        // The entries are numbered by wave, slot, row, pick. A row's entries
        // are added in today's order: wave after wave, and inside a wave in
        // the order of its picks.
        let weights: Vec<Vec<f32>> = (0..5)
            .map(|t| (0..2).map(|j| (t * 10 + j) as f32 + 0.5).collect())
            .collect();
        let batch = RowBatch::from_entries(ROW_TILE, &weights, &entries).unwrap();
        assert_eq!((batch.rows(), batch.entries(), batch.waves()), (5, 10, 2));
        let mut number: HashMap<(usize, u32, u32), u32> = HashMap::new();
        let mut next = 0;
        for (w, wave) in entries.iter().enumerate() {
            let mut sorted: Vec<&RowEntry> = wave.iter().collect();
            sorted.sort_unstable_by_key(|e| (e.slot, e.row, e.pick));
            for e in sorted {
                number.insert((w, e.row, e.pick), next);
                next += 1;
            }
        }
        for t in 0..5usize {
            let mut today = Vec::new();
            for (w, wave) in waves.iter().enumerate() {
                for call in wave.calls.iter().filter(|c| c.token == t) {
                    for &j in &call.picks {
                        today.push(number[&(w, t as u32, j as u32)]);
                    }
                }
            }
            assert_eq!(batch.row_entries(t), today.as_slice(), "row {t}");
            for &e in &today {
                assert_eq!(batch.entry_row(e as usize), Some(t as u32));
            }
        }
        for (&(_, row, pick), &e) in &number {
            assert_eq!(
                batch.weights()[e as usize],
                weights[row as usize][pick as usize]
            );
        }
        // 10 picks, 5 loads.
        assert_eq!(table.misses - misses, 5);
        assert_eq!(table.hits - hits, 5);
        assert_eq!(table.expert_of, after);
        for (slot, expert) in after.iter().enumerate() {
            assert_eq!(table.slot_of.get(&expert.unwrap()), Some(&slot));
        }
        assert_eq!(table.slot_of.len(), 3);
        // The pool ends with the experts of the last tokens: 2 and 5 (token
        // 4) and one of token 2.
        let mut end: Vec<u32> = after.iter().map(|e| e.unwrap()).collect();
        end.sort_unstable();
        assert_eq!(end, vec![2, 4, 5]);
    }

    #[test]
    fn one_token_is_one_call_with_its_picks_in_order() {
        let mut table = SlotTable::new(4);
        table.place(&[6]).unwrap();
        let waves = table.plan_chunk(&[vec![3, 6, 1]]).unwrap();
        assert_eq!(waves.len(), 1);
        assert_eq!(waves[0].calls.len(), 1);
        assert_eq!(waves[0].calls[0].picks, vec![0, 1, 2]);
        // Expert 6 stays in slot 0; 1 and 3 take the empty slots 1 and 2.
        assert_eq!(waves[0].loads, vec![(1, 1), (2, 3)]);
        assert_eq!(waves[0].calls[0].slots, vec![2, 0, 1]);
    }

    #[test]
    fn a_chunk_whose_experts_are_all_in_slots_loads_nothing() {
        let mut table = SlotTable::new(4);
        table.place(&[1, 2, 3]).unwrap();
        let (hits, misses) = (table.hits, table.misses);
        let waves = table.plan_chunk(&[vec![3, 1], vec![2, 3]]).unwrap();
        assert_eq!(waves.len(), 1);
        assert!(waves[0].loads.is_empty());
        assert_eq!((table.hits - hits, table.misses - misses), (4, 0));
        // Expert 3 was used by the later token, so it is the newest.
        let slot = |e: u32| table.slot_of[&e];
        assert!(table.used[slot(3)] > table.used[slot(1)]);
        assert_eq!(table.used[slot(3)], table.used[slot(2)]);
    }
}
