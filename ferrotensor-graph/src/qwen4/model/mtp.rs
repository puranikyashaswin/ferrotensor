//! The multi-token-prediction head of Qwen4: one more attention layer with a
//! mixture of experts that reads the final streams of position `t` and the
//! token at `t + 1`, and guesses the token at `t + 2` with the head of the
//! model. Its weights are the `mtp.*` tensors of the pack.
//!
//! [`Qwen4Model::mtp_next`] makes one guess with all experts and the whole
//! output matrix. [`Qwen4Model::mtp_chain`] makes several in a row for a pass
//! of several rows ([`Qwen4Model::wide_step`]): it feeds the head its own
//! streams, runs the experts that are in its slots and ranks a part of the
//! vocabulary.

use super::{
    attention_block, load_hc,
    resident::{is_worth_a_read, Wanted},
    row_of, vector, AttnLayer, ExpertEncoding, ExpertSlots, HyperConnection, MoeBlock, MoeLayer,
    Proj, Qwen4AttnShape, Qwen4Config, Qwen4Error, Qwen4Model, Qwen4Source, SlotTable,
};
use crate::qwen4::hyper::HyperMixed;
use ferrotensor_backend::{
    ComputeEngine, MoeRouting, ResidentArgs, ResidentTable, RouteLog, TableChange, UnifiedTensor,
    WgpuContext,
};
use ferrotensor_loader::argmax;
use std::cmp::Reverse;
use std::ops::Range;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The fused expert matrices of the head: `[experts * 2 * inter, hidden]` with
/// the gate rows of an expert first, and `[experts * hidden, inter]`.
const GATE_UP: &str = "mtp.layers.0.mlp.experts.gate_up_proj";
const DOWN: &str = "mtp.layers.0.mlp.experts.down_proj";
const LAYER: &str = "mtp.layers.0";

/// Experts that are read after a chain once every slot holds one, while the
/// model runs its next pass.
const CHAIN_LOADS: usize = 2;

/// The same while slots are free.
const CHAIN_FILLS: usize = 8;

/// How [`Qwen4Model::mtp_chain`] runs the experts of the head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MtpChainOptions {
    /// Guesses after which a routing weight counts half as much for what
    /// stays in the slots of the head, at least 1.
    pub half_life: u32,
    /// An expert is read when it is worth more than this many times the one
    /// it pushes out, at least 1.
    pub load_gain: f32,
    /// Every wanted expert runs, and a guess waits for the reads of the
    /// missing ones: the reference for a chain that skips them.
    pub exact: bool,
    /// A chain ends before the guess with which the chance that all its
    /// guesses are right falls below this, by the probabilities of the head;
    /// 0 for chains of full length.
    pub least_chance: f32,
}

impl Default for MtpChainOptions {
    fn default() -> Self {
        Self {
            half_life: 32,
            load_gain: 2.0,
            exact: false,
            least_chance: 0.0,
        }
    }
}

/// The softmax probability of `values[best]`, the largest of `values`.
fn chance_of(values: &[f32], best: usize) -> f32 {
    /// What is this far below the largest adds less than 1e-6 of it, and
    /// `exp` is not cheap for a vocabulary.
    const FAR: f32 = -14.0;
    let top = values[best];
    let near = values.iter().map(|v| v - top).filter(|&d| d > FAR);
    1.0 / near.map(f32::exp).sum::<f32>()
}

/// Where the wall time of [`Qwen4Model::mtp_chain`] went, summed over the
/// calls.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MtpTimes {
    /// Calls.
    pub chains: u64,
    /// Guesses.
    pub guesses: u64,
    /// Experts read into the slots of the head.
    pub reads: u64,
    /// All of it, the parts below included.
    pub total: Duration,
    /// Rows of the embedding: the read and the upload.
    pub embed: Duration,
    /// Reads of experts that the call waited for.
    pub read: Duration,
    /// Experts into slots, and the table of the slots.
    pub place: Duration,
    /// Waiting for the GPU, with the time it takes to start and to wake the
    /// host.
    pub gpu_wait: Duration,
    /// The rest of the readback: the copy out of the mapped buffer and the
    /// search for the best id.
    pub readback: Duration,
}

/// Adds the time since `start` to `sum`.
fn lap(sum: &mut Duration, start: Instant) {
    *sum += start.elapsed();
}

/// The weights shared by [`MtpHead`] and [`crate::qwen4::paged::Qwen4PagedModel`]'s MTP head.
pub(in crate::qwen4) struct MtpBase {
    embed_norm: UnifiedTensor,
    hidden_norm: UnifiedTensor,
    fc_embedding: Proj,
    fc_hidden: Proj,
    pub(in crate::qwen4) attn_hc: HyperConnection,
    pub(in crate::qwen4) mlp_hc: HyperConnection,
    pub(in crate::qwen4) mixer_hc: HyperConnection,
    /// `[1, streams]` ones: the coefficients that make a combine a plain add.
    ones: UnifiedTensor,
}

impl MtpBase {
    pub(in crate::qwen4) fn load(
        ctx: &WgpuContext,
        src: &dyn Qwen4Source,
        config: &Qwen4Config,
        (f16, q4_hyper): (bool, bool),
    ) -> Result<Self, Qwen4Error> {
        let (hidden, streams) = (config.hidden, config.hc_streams);
        let vec = |name: &str, len: usize| -> Result<UnifiedTensor, Qwen4Error> {
            let w = src.tensor(name)?;
            crate::qwen4::expect_len(name, &w, len)?;
            Ok(vector(ctx, &w))
        };
        let hc = |name: &str, inject: bool| {
            load_hc(
                ctx,
                src,
                config,
                &format!("mtp.{name}"),
                inject,
                (f16, q4_hyper),
            )
        };
        Ok(Self {
            embed_norm: vec("mtp.pre_fc_norm_embedding.weight", hidden)?,
            hidden_norm: vec("mtp.pre_fc_norm_hidden.weight", streams * hidden)?,
            fc_embedding: Proj::load(ctx, src, "mtp.fc_embedding.weight", (hidden, hidden), f16)?,
            fc_hidden: Proj::load(ctx, src, "mtp.fc_hidden.weight", (hidden, hidden), f16)?,
            attn_hc: hc("layers.0.attn_hyper_connection", true)?,
            mlp_hc: hc("layers.0.mlp_hyper_connection", true)?,
            mixer_hc: hc("hyper_connection_mixer", false)?,
            ones: vector(ctx, &vec![1.0; streams]),
        })
    }

    pub(in crate::qwen4) fn fuse_inputs(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        (hidden, streams, eps): (usize, usize, f32),
        streams_in: &UnifiedTensor,
        embed: &UnifiedTensor,
        rows: usize,
    ) -> Result<UnifiedTensor, Qwen4Error> {
        let total = hidden * streams;
        let e_norm = UnifiedTensor::empty(ctx, &[rows, hidden]);
        engine.group_rms_norm(ctx, embed, &self.embed_norm, &e_norm, (hidden, 1), eps)?;
        let e = self.fc_embedding.forward_rows(ctx, engine, &e_norm, rows);
        let n = UnifiedTensor::empty(ctx, &[rows, total]);
        engine.group_rms_norm(ctx, streams_in, &self.hidden_norm, &n, (total, 1), eps)?;
        let f = self.fc_hidden.forward_rows(ctx, engine, &n, rows * streams);
        let ones = match rows {
            1 => self.ones.clone(),
            _ => UnifiedTensor::new(ctx, &vec![1.0; rows * streams], &[rows, streams]),
        };
        let x = UnifiedTensor::empty(ctx, &[rows, total]);
        engine.hc_combine(
            ctx,
            (&f.reshaped(&[rows, total]), &e, &ones),
            &x,
            (hidden, streams),
            1.0,
        )?;
        Ok(x)
    }
}

/// The weights and the KV cache of the head.
pub(super) struct MtpHead {
    base: MtpBase,
    attn: AttnLayer,
    moe: MoeLayer,
    /// Whether every routed expert was preloaded into its own identity slot.
    all_resident: bool,
    /// What [`Qwen4Model::mtp_chain`] needs besides.
    chain: Option<Chain>,
    entry: ExpertEntry,
    /// The first position and the final streams of a chunk of the prompt
    /// whose keys and values the head does not have yet.
    pub(super) waiting: Option<(usize, UnifiedTensor)>,
    times: MtpTimes,
}

/// The routing on the GPU and the output matrix of the guesses of a chain.
struct Chain {
    table: ResidentTable,
    log: RouteLog,
    /// The expert in each slot, as `table` has it.
    held: Vec<Option<u32>>,
    options: MtpChainOptions,
    /// What the guesses wanted.
    wanted: Wanted,
    reader: HeadReader,
    /// How many experts are on their way from the reader.
    coming: usize,
    /// How many come before those that were asked for by the sequence before
    /// the last reset, and get no slot.
    stale: usize,
    /// The rows of the output matrix from this id on that a guess can name
    /// besides those of its first part.
    special: Option<(u32, Proj)>,
}

impl Chain {
    /// Counts what a guess `wanted` and adds the experts without a slot to
    /// `missed`.
    fn note(&mut self, wanted: &MoeRouting, missed: &mut Vec<u32>) {
        self.wanted.observe(wanted);
        let held = &self.held;
        let experts = wanted.experts.iter().copied();
        missed.extend(experts.filter(|&e| !held.contains(&Some(e))));
    }
}

/// An expert and its entry, or why it could not be read.
type ReadExpert = (u32, Result<Vec<u8>, Qwen4Error>);

/// A thread that reads the entries of the experts it is asked for, in order.
/// It ends with this value.
struct HeadReader {
    ask: Sender<u32>,
    done: Receiver<ReadExpert>,
}

impl HeadReader {
    fn start(source: Arc<dyn Qwen4Source>, entry: ExpertEntry) -> Result<Self, Qwen4Error> {
        let (ask, asked) = channel::<u32>();
        let (send, done) = channel();
        std::thread::Builder::new()
            .name("qwen4-draft-read".to_string())
            .spawn(move || {
                for expert in asked {
                    let read = entry.read(source.as_ref(), expert as usize);
                    if send.send((expert, read)).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| Qwen4Error(format!("no thread for the reads of the draft head: {e}")))?;
        Ok(Self { ask, done })
    }
}

fn reader_gone<E>(_: E) -> Qwen4Error {
    Qwen4Error("the thread that reads for the draft head has ended".to_string())
}

/// The layout of the q4 entry of an expert of the head: that of a routed
/// expert of the pack.
#[derive(Clone, Copy)]
pub(in crate::qwen4) struct ExpertEntry {
    pub(in crate::qwen4) hidden: usize,
    pub(in crate::qwen4) inter: usize,
    pub(in crate::qwen4) group: usize,
}

impl ExpertEntry {
    /// The entry of expert `expert`, from row ranges of the two fused
    /// matrices.
    pub(in crate::qwen4) fn read(
        self,
        source: &dyn Qwen4Source,
        expert: usize,
    ) -> Result<Vec<u8>, Qwen4Error> {
        let section = ExpertEncoding::q4_section_bytes(self.hidden, self.inter, self.group);
        let mut entry = vec![0; 3 * section];
        let parts = expert_rows(expert, self.hidden, self.inter);
        let names = [GATE_UP, GATE_UP, DOWN];
        for ((name, (first, count)), out) in
            names.iter().zip(parts).zip(entry.chunks_exact_mut(section))
        {
            let group = source.q4_rows_into(name, first, count, out)?;
            if group != Some(self.group) {
                return Err(Qwen4Error(format!(
                    "{name} is not stored at 4 bits in groups of {} in this pack",
                    self.group
                )));
            }
        }
        Ok(entry)
    }
}

/// How much of the head runs for a position.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// Up to the key and value of the position, which is all that a later one
    /// needs of it.
    Fill,
    /// All of it, with every expert the router wants.
    Exact,
    /// All of it, with the wanted experts that are in slots.
    Resident,
}

/// What [`MtpHead::attend`] leaves for the rest of the layer.
struct Attended {
    /// The streams that go into the layer.
    x: UnifiedTensor,
    mixed: HyperMixed,
    /// The attention before its output matrix.
    out: UnifiedTensor,
}

/// What the head gives for a position.
struct Guess {
    /// The `[1, hidden]` input of the output matrix.
    input: UnifiedTensor,
    /// The `[1, streams * hidden]` streams after the layer.
    streams: UnifiedTensor,
}

/// The row ranges `(first row, count)` of expert `expert` in the gate-up
/// matrix (gate, then up) and in the down matrix: the experts are stacked
/// along the rows of the two fused matrices.
pub(in crate::qwen4) fn expert_rows(
    expert: usize,
    hidden: usize,
    inter: usize,
) -> [(usize, usize); 3] {
    [
        (expert * 2 * inter, inter),
        (expert * 2 * inter + inter, inter),
        (expert * hidden, hidden),
    ]
}

impl MtpHead {
    /// Loads the head from `source` with `slots` expert slots (preloading all
    /// `config.experts` in identity order when `preload` is set).
    fn load(
        ctx: &WgpuContext,
        source: &Arc<dyn Qwen4Source>,
        config: &Qwen4Config,
        (positions, slots, preload): (usize, usize, bool),
        (f16, q4_hyper): (bool, bool),
    ) -> Result<Self, Qwen4Error> {
        let hidden = config.hidden;
        let src = source.as_ref();
        // The group of the experts comes from the first row range.
        let probe = src
            .q4_rows(GATE_UP, 0, config.moe_inter)?
            .ok_or_else(|| Qwen4Error(format!("{GATE_UP} is not stored at 4 bits in this pack")))?;
        let group = u32::try_from(probe.group)
            .map_err(|_| Qwen4Error(format!("q4 group {} is too large", probe.group)))?;
        let experts = ExpertSlots::with_encoding(
            ctx,
            slots,
            hidden,
            config.moe_inter,
            ExpertEncoding::Q4 { group },
        )
        .map_err(Qwen4Error)?;
        let router = src.tensor(&format!("{LAYER}.mlp.gate.weight"))?;
        crate::qwen4::expect_len("mtp router", &router, config.experts * hidden)?;
        let shared_gate = src.tensor(&format!("{LAYER}.mlp.shared_expert_gate.weight"))?;
        crate::qwen4::expect_len("mtp shared_expert_gate", &shared_gate, hidden)?;
        let entry = ExpertEntry {
            hidden,
            inter: config.moe_inter,
            group: probe.group,
        };
        let all_resident = preload && slots == config.experts;
        let mut table = SlotTable::new(slots);
        if all_resident {
            for e in 0..config.experts {
                let bytes = entry.read(src, e)?;
                experts
                    .write_slot_bytes(ctx, e, &bytes)
                    .map_err(Qwen4Error)?;
                table.expert_of[e] = Some(e as u32);
                table.slot_of.insert(e as u32, e);
            }
        }
        Ok(Self {
            base: MtpBase::load(ctx, src, config, (f16, q4_hyper))?,
            attn: AttnLayer::load(ctx, src, config, LAYER, positions, f16)?,
            moe: MoeLayer {
                router: UnifiedTensor::from_f32_as_f16(ctx, &router, &[config.experts, hidden]),
                experts,
                shared: Qwen4Model::build_shared(ctx, config, src, LAYER)?,
                shared_gate: UnifiedTensor::new(ctx, &shared_gate, &[hidden]),
                table,
            },
            all_resident,
            chain: None,
            entry,
            waiting: None,
            times: MtpTimes::default(),
        })
    }

    /// The head up to its attention for the positions from `pos` on, one for
    /// each of `tokens`, the token after the position; the rows of
    /// `streams_in` are their final streams. This writes their keys and
    /// values.
    fn attend(
        &mut self,
        (ctx, engine): (&WgpuContext, &ComputeEngine),
        source: &dyn Qwen4Source,
        config: &Qwen4Config,
        streams_in: &UnifiedTensor,
        tokens: &[u32],
        pos: usize,
    ) -> Result<Attended, Qwen4Error> {
        let (hidden, streams, eps) = (config.hidden, config.hc_streams, config.eps);
        let rows = tokens.len();
        let start = Instant::now();
        let mut embedding = Vec::with_capacity(rows * hidden);
        for &token in tokens {
            embedding.extend(source.rows("model.embed_tokens.weight", token as usize, 1)?);
        }
        let e_in = vector(ctx, &embedding);
        lap(&mut self.times.embed, start);
        let x =
            self.base
                .fuse_inputs(ctx, engine, (hidden, streams, eps), streams_in, &e_in, rows)?;
        let shape = Qwen4AttnShape {
            heads: config.heads,
            kv_heads: config.kv_heads,
            head_dim: config.head_dim,
            rot_dim: config.rot_dim,
        };
        let mixed = self.base.attn_hc.mix(ctx, engine, &x)?;
        let input = &mixed.block_input;
        let out = attention_block(ctx, engine, &self.attn, config, shape, input, pos)?;
        Ok(Attended { x, mixed, out })
    }

    /// Runs the head for position `pos`: `token` is the token at `pos + 1` and
    /// `streams_in` the final streams of `pos` before the main mixer. Returns
    /// `None` for [`Pass::Fill`].
    #[expect(
        clippy::too_many_arguments,
        reason = "the context, the engine, the source, the shape and the three inputs of one step"
    )]
    fn forward(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        source: &dyn Qwen4Source,
        config: &Qwen4Config,
        streams_in: &UnifiedTensor,
        token: u32,
        pos: usize,
        pass: Pass,
    ) -> Result<Option<Guess>, Qwen4Error> {
        let hidden = config.hidden;
        let Attended { x: x0, mixed, out } =
            self.attend((ctx, engine), source, config, streams_in, &[token], pos)?;
        if pass == Pass::Fill {
            return Ok(None);
        }
        let block = self.attn.o.forward(ctx, engine, &out);
        let x1 = self
            .base
            .attn_hc
            .combine(ctx, engine, &x0, &block, &mixed)?;

        let mixed = self.base.mlp_hc.mix(ctx, engine, &x1)?;
        let moe_out = UnifiedTensor::empty(ctx, &[1, hidden]);
        let moe = &mut self.moe;
        let block = MoeBlock {
            router: &moe.router,
            experts: &moe.experts,
            shared: &moe.shared,
            shared_gate: &moe.shared_gate,
            top_k: config.top_k,
            norm_topk_prob: config.norm_topk_prob,
            skip_beta: 0.0,
        };
        if pass == Pass::Resident {
            let chain = self.chain.as_ref().ok_or_else(no_chain)?;
            let args = ResidentArgs {
                table: &chain.table,
                log: &chain.log,
                layer: 0,
                entry: 0,
            };
            engine
                .moe_block_forward_resident(ctx, &block, &mixed.block_input, &moe_out, &args)
                .map_err(Qwen4Error)?;
        } else if moe.can_route_on_gpu(ctx, engine, config, config.top_k) {
            engine
                .moe_block_routed_rows(ctx, &block, &mixed.block_input, &moe_out)
                .map_err(Qwen4Error)?;
            moe.table.hits += config.top_k as u64;
            moe.table.tick += 1;
        } else {
            let table = &mut moe.table;
            let (slots, entry) = (&moe.experts, self.entry);
            engine
                .moe_block_forward(ctx, &block, &mixed.block_input, &moe_out, &mut |picks| {
                    let (placed, loads) = table.place(picks).map_err(|e| e.0)?;
                    for (slot, expert) in loads {
                        let bytes = entry.read(source, expert as usize).map_err(|e| e.0)?;
                        slots.write_slot_bytes(ctx, slot, &bytes)?;
                    }
                    Ok(placed)
                })
                .map_err(Qwen4Error)?;
        }
        let streams = self
            .base
            .mlp_hc
            .combine(ctx, engine, &x1, &moe_out, &mixed)?;
        Ok(Some(Guess {
            input: self.base.mixer_hc.mix(ctx, engine, &streams)?.block_input,
            streams,
        }))
    }

    /// Starts a new sequence. Its guesses depend on nothing that ran before:
    /// the scores of a chain are empty, and so are its slots unless every
    /// expert stays resident in its own slot.
    pub(super) fn forget(&mut self) {
        self.waiting = None;
        if let Some(chain) = self.chain.as_mut() {
            chain.wanted = Wanted::new(chain.options.half_life);
            chain.stale += std::mem::take(&mut chain.coming);
            if !self.all_resident {
                self.moe.table.fill(&[]);
            }
        }
    }

    /// Brings the slot table of the chain on the GPU to the slots of the head.
    /// Nothing that reads it may be waiting for the GPU.
    fn sync_chain(&mut self, ctx: &WgpuContext) -> Result<(), Qwen4Error> {
        let chain = self.chain.as_mut().ok_or_else(no_chain)?;
        let change = |expert, slot| TableChange {
            layer: 0,
            expert,
            slot,
        };
        let mut gone = Vec::new();
        let mut come = Vec::new();
        let slots = chain.held.iter_mut().zip(&self.moe.table.expert_of);
        for (slot, (held, &now)) in slots.enumerate() {
            if *held != now {
                gone.extend(held.map(|e| change(e, None)));
                come.extend(now.map(|e| change(e, Some(slot as u32))));
                *held = now;
            }
        }
        // An expert that moved to another slot is in both lists, and the
        // later entry holds.
        gone.append(&mut come);
        chain.table.write(ctx, &gone).map_err(Qwen4Error)
    }

    /// Gives the experts that were read since the last chain their slots, each
    /// in place of the least valuable one when it is worth more. Waits for
    /// those still on their way, so that what a guess runs does not depend on
    /// the speed of the disk.
    fn land(&mut self, ctx: &WgpuContext) -> Result<(), Qwen4Error> {
        let chain = self.chain.as_mut().ok_or_else(no_chain)?;
        while chain.stale > 0 {
            let (_, entry) = chain.reader.done.recv().map_err(reader_gone)?;
            chain.stale -= 1;
            let _stale_bytes = entry?;
        }
        while chain.coming > 0 {
            let start = Instant::now();
            let (expert, entry) = chain.reader.done.recv().map_err(reader_gone)?;
            chain.coming -= 1;
            let entry = entry?;
            lap(&mut self.times.read, start);
            self.times.reads += 1;
            let start = Instant::now();
            if let Some(slot) = self.moe.table.admit(expert, &chain.wanted) {
                self.moe
                    .experts
                    .write_slot_bytes(ctx, slot, &entry)
                    .map_err(Qwen4Error)?;
            }
            lap(&mut self.times.place, start);
        }
        let start = Instant::now();
        self.sync_chain(ctx)?;
        lap(&mut self.times.place, start);
        Ok(())
    }

    /// Asks for the experts of `missed`, wanted by a chain and in no slot, the
    /// most valuable first: [`CHAIN_FILLS`] while slots are free, then
    /// [`CHAIN_LOADS`] of those worth it. Nothing is on its way before it.
    fn ask(&mut self, mut missed: Vec<u32>) -> Result<(), Qwen4Error> {
        let chain = self.chain.as_mut().ok_or_else(no_chain)?;
        missed.sort_by_key(|&e| (Reverse(chain.wanted.rank(e)), e));
        missed.dedup();
        let lowest = self.moe.table.ranks(&chain.wanted);
        let free = lowest.iter().filter(|held| held.is_none()).count();
        let room = free.clamp(CHAIN_LOADS, CHAIN_FILLS);
        for (expert, held) in missed.into_iter().zip(lowest).take(room) {
            let rank = chain.wanted.rank(expert);
            if !is_worth_a_read(rank, held, chain.options.load_gain) {
                break;
            }
            chain.reader.ask.send(expert).map_err(reader_gone)?;
            chain.coming += 1;
        }
        Ok(())
    }
}

fn no_chain() -> Qwen4Error {
    Qwen4Error("the draft head has no chain: call enable_mtp_chain first".to_string())
}

impl Qwen4Model {
    /// Loads the draft head with `slots` expert slots and starts keeping the
    /// final streams of every step for it. Call before the first step.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the source has no 4-bit `mtp.*` tensors
    /// or one of them is the wrong size.
    pub fn enable_mtp(
        &mut self,
        ctx: &WgpuContext,
        slots: usize,
        q4_hyper: bool,
    ) -> Result<(), Qwen4Error> {
        if self.config.mtp_layers != 1 {
            return Err(Qwen4Error(format!(
                "the model has {} draft layers, not 1",
                self.config.mtp_layers
            )));
        }
        let preload = slots == 0;
        let slots = if preload {
            self.config.experts
        } else {
            slots.clamp(self.config.top_k, self.config.experts)
        };
        self.mtp = Some(MtpHead::load(
            ctx,
            &self.source,
            &self.config,
            (self.positions, slots, preload),
            (self.f16_weights, q4_hyper),
        )?);
        Ok(())
    }

    /// Makes the head of [`enable_mtp`](Self::enable_mtp) ready for
    /// [`mtp_chain`](Self::mtp_chain). Its guesses are ids below the rows of
    /// the first part of the output matrix (65,536 of them with a hidden size
    /// of 2048, or the whole vocabulary when that is smaller) or in `special`.
    /// The first part is the tensor the model has; only the rows of `special`
    /// outside it are loaded again.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the head is not enabled, when `special`
    /// leaves the vocabulary, or when a weight read or a buffer fails.
    pub fn enable_mtp_chain(
        &mut self,
        ctx: &WgpuContext,
        special: Range<u32>,
        options: MtpChainOptions,
    ) -> Result<(), Qwen4Error> {
        let Some(head) = self.mtp.as_mut() else {
            return Err(Qwen4Error("the draft head is not enabled".to_string()));
        };
        if special.end as usize > self.config.vocab {
            return Err(Qwen4Error(format!(
                "ids {special:?} are outside the vocabulary of {}",
                self.config.vocab
            )));
        }
        let shared = self.head.first().map_or(0, |(_, count)| *count);
        let first = (special.start as usize).max(shared);
        let count = (special.end as usize).saturating_sub(first);
        let special = if count == 0 {
            None
        } else {
            let rows = Proj::load_rows(
                ctx,
                self.source.as_ref(),
                self.head_name,
                (first, count),
                self.config.hidden,
                self.f16_weights,
            )?;
            Some((first as u32, rows))
        };
        let slots = head.moe.table.expert_of.len();
        head.chain = Some(Chain {
            table: ResidentTable::new(ctx, 1, self.config.experts, slots).map_err(Qwen4Error)?,
            log: RouteLog::new(ctx, 1, self.config.top_k).map_err(Qwen4Error)?,
            held: vec![None; slots],
            options,
            wanted: Wanted::new(options.half_life),
            reader: HeadReader::start(Arc::clone(&self.source), head.entry)?,
            coming: 0,
            stale: 0,
            special,
        });
        Ok(())
    }

    /// Takes the last positions of the sequence into the head and guesses up
    /// to `depth` tokens after them, each from the guess before. `accepted`
    /// has the token after each of these positions: one after a step or a
    /// prompt, `n` after [`keep_rows`](Self::keep_rows)`(n)`. Every position
    /// needs this once, so a `depth` of 0 still takes them in, without a wait
    /// for the GPU; each guess waits once.
    ///
    /// Only the wanted experts in the slots of the head run for a guess, and
    /// no guess waits for a read. The best of the others are read while the
    /// next pass of the model runs, and get a slot at the next call with a
    /// guess. The guesses therefore depend on what ran before, and fewer come
    /// back when the positions of the model end or the head is not sure
    /// enough ([`MtpChainOptions::least_chance`]).
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] without
    /// [`enable_mtp_chain`](Self::enable_mtp_chain), when `accepted` is empty
    /// or longer than the last pass, while a pass waits for `keep_rows`, and
    /// when a kernel or a weight read fails.
    pub fn mtp_chain(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        accepted: &[u32],
        depth: usize,
    ) -> Result<Vec<u32>, Qwen4Error> {
        self.no_open_pass()?;
        let called = Instant::now();
        let (Some(head), Some(last)) = (self.mtp.as_mut(), self.last_streams.as_ref()) else {
            return Err(Qwen4Error(
                "the draft head is not enabled or no token has run".to_string(),
            ));
        };
        let (source, config) = (self.source.as_ref(), &self.config);
        let width = config.hc_streams * config.hidden;
        let (Some((&token, before)), true) = (accepted.split_last(), accepted.len() <= self.pos)
        else {
            return Err(Qwen4Error(format!(
                "{} tokens after the last of {} positions",
                accepted.len(),
                self.pos
            )));
        };
        let first = self.pos - accepted.len();
        head.times.chains += 1;
        if !before.is_empty() {
            let rows = self
                .wide_streams
                .as_ref()
                .filter(|all| all.shape.iter().product::<usize>() >= accepted.len() * width);
            let Some(rows) = rows else {
                return Err(Qwen4Error(format!(
                    "the last pass has no streams for {} tokens",
                    accepted.len()
                )));
            };
            for (r, &token) in before.iter().enumerate() {
                let row = row_of(ctx, engine, rows, r, width);
                head.forward(
                    ctx,
                    engine,
                    source,
                    config,
                    &row,
                    token,
                    first + r,
                    Pass::Fill,
                )?;
            }
        }
        let pos = self.pos - 1;
        let depth = depth.min(self.positions - pos);
        if depth == 0 {
            head.forward(ctx, engine, source, config, last, token, pos, Pass::Fill)?;
            lap(&mut head.times.total, called);
            return Ok(Vec::new());
        }
        // The guesses write keys and values after `pos`. The true tokens write
        // them again, but a guess that opens a group of the indexer writes over
        // raw keys of the group before it, which can still be open then.
        let mut raw_keys = None;
        let mut guesses = Vec::with_capacity(depth);
        let mut streams = last.clone();
        let mut token = token;
        head.land(ctx)?;
        let options = head.chain.as_ref().ok_or_else(no_chain)?.options;
        let (exact, mut chance) = (options.exact, 1.0);
        let mut missed = Vec::new();
        for i in 0..depth {
            let at = pos + i;
            let guess = head
                .forward(
                    ctx,
                    engine,
                    source,
                    config,
                    &streams,
                    token,
                    at,
                    if exact { Pass::Exact } else { Pass::Resident },
                )?
                .ok_or_else(no_chain)?;
            if let (0, Some(indexer)) = (i, &head.attn.indexer) {
                if pos % indexer.shape.group + depth > indexer.shape.group {
                    let saved = UnifiedTensor::empty(ctx, &indexer.krows.shape);
                    engine.copy_from_flat(ctx, &indexer.krows, 0, &saved);
                    raw_keys = Some(saved);
                }
            }
            let chain = head.chain.as_mut().ok_or_else(no_chain)?;
            let mut parts = Vec::with_capacity(3);
            let shared = self.head.first().map_or(0, |(_, count)| *count);
            parts.extend(
                self.head
                    .first()
                    .map(|(p, _)| p.forward(ctx, engine, &guess.input)),
            );
            let special = chain.special.as_ref();
            parts.extend(special.map(|(_, p)| p.forward(ctx, engine, &guess.input)));
            let (start, waited) = (Instant::now(), ctx.gpu_wait_time());
            let parts: Vec<&UnifiedTensor> = parts.iter().collect();
            let (routed, values) = if exact {
                let values = pollster::block_on(UnifiedTensor::to_vec_joined(ctx, &parts))
                    .map_err(|e| Qwen4Error(e.to_string()))?;
                (Vec::new(), values)
            } else {
                chain.log.read_with(ctx, 1, &parts).map_err(Qwen4Error)?
            };
            if super::reject_nan_logits(&values).is_err() {
                break;
            }
            let best = argmax(&values) as usize;
            token = match special {
                Some((first, _)) if best >= shared => first + (best - shared) as u32,
                _ => best as u32,
            };
            let waited = ctx.gpu_wait_time().saturating_sub(waited);
            head.times.gpu_wait += waited;
            head.times.readback += start.elapsed().saturating_sub(waited);
            head.times.guesses += 1;
            for wanted in &routed {
                chain.note(wanted, &mut missed);
            }
            if options.least_chance > 0.0 {
                chance *= chance_of(&values, best);
                if chance < options.least_chance {
                    break;
                }
            }
            guesses.push(token);
            streams = guess.streams;
        }
        if let (Some(saved), Some(indexer)) = (raw_keys, &head.attn.indexer) {
            engine.copy_into_flat(ctx, &saved, &indexer.krows, 0);
        }
        head.ask(missed)?;
        lap(&mut head.times.total, called);
        Ok(guesses)
    }

    /// Where the time of [`mtp_chain`](Self::mtp_chain) went so far; `None`
    /// without the draft head.
    #[must_use]
    pub fn mtp_times(&self) -> Option<MtpTimes> {
        self.mtp.as_ref().map(|head| head.times)
    }

    /// Gives the draft head the keys and values of the last chunk of a prompt
    /// ([`advance_chunked`](Self::advance_chunked),
    /// [`prefill_chunked`](Self::prefill_chunked)), in one call for all its
    /// rows: `after[i]` is the token after token `i` of the chunk. Due after
    /// every chunk. The last token of a prompt can be left out: its successor
    /// is not known yet, and the first [`mtp_chain`](Self::mtp_chain) or
    /// [`mtp_next`](Self::mtp_next) takes that position in.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the head is not enabled, no chunk waits,
    /// `after` is not as long as the chunk or one shorter, or a kernel fails.
    pub fn mtp_fill(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        after: &[u32],
    ) -> Result<(), Qwen4Error> {
        let head = self.mtp.as_mut();
        let Some((head, (first, streams))) =
            head.and_then(|h| h.waiting.take().map(|waiting| (h, waiting)))
        else {
            return Err(Qwen4Error(
                "no chunk of a prompt waits for the draft head".to_string(),
            ));
        };
        let width = self.config.hc_streams * self.config.hidden;
        let rows = streams.shape.iter().product::<usize>() / width;
        if after.len() > rows || after.len() + 1 < rows {
            return Err(Qwen4Error(format!(
                "{} tokens after those of a chunk of {rows}",
                after.len()
            )));
        }
        if after.is_empty() {
            return Ok(());
        }
        let known = UnifiedTensor::empty(ctx, &[after.len(), width]);
        engine.copy_from_flat(ctx, &streams, 0, &known);
        let source = self.source.as_ref();
        head.attend((ctx, engine), source, &self.config, &known, after, first)?;
        Ok(())
    }

    /// Runs the head on the streams of the last step (position `position() - 1`)
    /// and `token`, the token that follows it. With `draft` it returns the
    /// head's guess for the token after `token`; without, it only fills the
    /// head's KV cache, which each position of the sequence needs once.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the head is not enabled, no step has run,
    /// or a kernel or a weight read fails.
    pub fn mtp_next(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        token: u32,
        draft: bool,
    ) -> Result<Option<u32>, Qwen4Error> {
        self.no_open_pass()?;
        let (Some(head), Some(streams)) = (self.mtp.as_mut(), self.last_streams.as_ref()) else {
            return Err(Qwen4Error(
                "the draft head is not enabled or no token has run".to_string(),
            ));
        };
        let pos = self.pos.saturating_sub(1);
        let guess = head.forward(
            ctx,
            engine,
            self.source.as_ref(),
            &self.config,
            streams,
            token,
            pos,
            if draft { Pass::Exact } else { Pass::Fill },
        )?;
        let Some(Guess { input, .. }) = guess else {
            return Ok(None);
        };
        let mut best = (0u32, f32::NEG_INFINITY);
        let mut base = 0u32;
        for (proj, count) in &self.head {
            let part = proj.forward(ctx, engine, &input);
            let values =
                pollster::block_on(part.to_vec(ctx)).map_err(|e| Qwen4Error(e.to_string()))?;
            if super::reject_nan_logits(&values).is_err() {
                return Ok(None);
            }
            for (i, &v) in values.iter().enumerate() {
                if v > best.1 {
                    best = (base + u32::try_from(i).unwrap_or(u32::MAX), v);
                }
            }
            base += u32::try_from(*count).unwrap_or(u32::MAX);
        }
        Ok(Some(best.0))
    }
}

#[cfg(test)]
mod tests {
    use super::{chance_of, expert_rows};

    #[test]
    fn the_chance_of_the_best_value_is_its_softmax() {
        let values = [1.0f32, 3.0, -40.0, 2.5, 3.0 - 13.9];
        let all: f32 = values.iter().map(|v| v.exp()).sum();
        let want = 3.0f32.exp() / all;
        assert!((chance_of(&values, 1) - want).abs() < 1e-5);
        assert_eq!(chance_of(&[0.5], 0), 1.0);
        assert_eq!(chance_of(&[2.0, 2.0], 0), 0.5);
    }

    #[test]
    fn expert_rows_tile_the_fused_matrices_without_gaps() {
        // The pack stores gate_up as [256, 1024, 2048] and down as
        // [256, 2048, 512]: 2 * 512 rows and 2048 rows for each expert.
        let (hidden, inter, experts) = (2048, 512, 256);
        let mut gate_up_end = 0;
        let mut down_end = 0;
        for e in 0..experts {
            let [gate, up, down] = expert_rows(e, hidden, inter);
            assert_eq!(gate, (gate_up_end, inter));
            assert_eq!(up, (gate_up_end + inter, inter));
            assert_eq!(down, (down_end, hidden));
            gate_up_end += 2 * inter;
            down_end += hidden;
        }
        assert_eq!(gate_up_end, experts * 1024);
        assert_eq!(down_end, experts * 2048);
    }
}
