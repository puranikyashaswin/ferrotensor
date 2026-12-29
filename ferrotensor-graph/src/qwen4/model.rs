//! The whole Qwen4 mixture-of-experts model for decode: embedding, the
//! hyper-connection streams, every decoder layer (Gated DeltaNet or full
//! attention, n-gram layer, MoE block), the final mixer and the head. One
//! token goes through [`Qwen4Model::step`]; a prompt is a loop of steps.

mod chunk;
mod late;
mod mtp;
mod one_stop;
mod resident;
mod snapshot;
mod wide;

use super::embedding::EmbeddingRows;
use super::read_ahead::{buffer, Key, ReadAhead};
use super::source::{Qwen4Source, SourceRows};
use super::trace::{TokenEvent, Trace};
use super::{
    hyper::Streams, vector, GatedDeltaNet, GatedDeltaNetConfig, HyperConnection, NgramConfig,
    NgramPle, NgramPleWeights, Proj, Qwen4Error,
};
pub(super) use chunk::score_chunked_logits_nll;
pub use chunk::{ChunkEvent, ChunkStep};
use ferrotensor_backend::{
    moe_route_skipping, qwen4_index_rope, qwen4_rope_table, ComputeEngine, ExpertEncoding,
    ExpertSlots, ExpertStore, MoeBlock, MoeRouting, PlacedExperts, Qwen4AttnArgs, Qwen4AttnShape,
    Qwen4IndexArgs, Qwen4IndexShape, RowBuffers, UnifiedTensor, WgpuContext,
};
use ferrotensor_loader::q4pack::Q4Rows;
use ferrotensor_loader::qwen4_config::{Qwen4Config, Qwen4LayerKind};
pub use late::LateStats;
use late::{LateBuffers, LatePass};
pub(super) use mtp::{ExpertEntry as MtpExpertEntry, MtpBase};
pub use mtp::{MtpChainOptions, MtpTimes};
use one_stop::OneStop;
use resident::Resident;
pub use resident::{ResidentOptions, ResidentToken};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;
use wide::moe_block;
pub use wide::WIDE_ROWS;

/// The default of [`Qwen4Options::head_chunk_bytes`]: bytes of f16 weights
/// that one matrix of the head covers at most.
const HEAD_CHUNK_BYTES: usize = 256 << 20;

/// How the reads of missed experts run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReadAheadMode {
    /// One read at a time on the step's thread, through the page cache.
    #[default]
    Off,
    /// When a layer's picks are known, all of its misses are read at once by
    /// a pool of reader threads (around the page cache where the system
    /// allows it) and written to the slots as they land.
    Layer,
    /// As `Layer`, and the router of the next layer is also applied to the
    /// input of this layer's expert block: the experts it picks that are not
    /// in a slot are read while this layer computes. The router of the next
    /// layer still decides what runs; a wrong guess costs only the bytes.
    Predict,
}

/// How the model is placed on the GPU.
#[derive(Clone, Copy, Debug)]
pub struct Qwen4Options {
    /// Dense projections as f16 (false keeps f32, for exact parity runs).
    pub f16_weights: bool,
    /// Positions of the KV cache: the longest sequence the model takes. Up to
    /// 2,051 tokens every key is kept, the attention is dense and the sparse
    /// indexer is not loaded. A longer cache loads the indexer of every
    /// full-attention layer (its weights and a key cache of 128 bytes per
    /// token), which selects the keys of each token.
    pub positions: usize,
    /// Expert slots per layer on the GPU; 0 keeps every expert resident.
    pub expert_slots: usize,
    /// Keep the experts of a 4-bit pack as 4 bits in the slots: a miss copies
    /// the entry of the pack and the GPU decodes it while it multiplies. With
    /// false, or a source without raw experts, a miss is decoded on the host
    /// and the slot holds f16.
    pub q4_experts: bool,
    /// How misses are read. Anything but `Off` needs a 4-bit pack with
    /// `q4_experts` and a pool of `expert_slots`.
    pub read_ahead: ReadAheadMode,
    /// Reader threads of the read-ahead modes. The SSD of an M2 Air gives
    /// about 3.2 GB/s with 4; 8 only add latency.
    pub read_threads: usize,
    /// Hold the low-rank matrices of the hyper-connections (f16 in the pack,
    /// 655 MiB of the GPU) as 4 bits, quantized at load. Off keeps them f16.
    pub q4_hyper: bool,
    /// Dynamic expert skipping: a token drops every routed expert whose
    /// weight is below this fraction of its largest weight, and the kept
    /// weights are rescaled to the same sum. A dropped expert is not read and
    /// not run. In `0..1`; 0 keeps all of them.
    pub skip_experts: f32,
    /// Routed experts one token uses per layer: the router keeps its top
    /// this-many and renormalises their weights. `None` keeps the model's
    /// `top_k`; otherwise a value in `1..=top_k`. Skipping applies to these.
    pub experts_per_token: Option<usize>,
    /// Resident routing, for the steps after
    /// [`Qwen4Model::start_resident_routing`]: a token runs the experts it
    /// wants that sit in a slot, and the heaviest of the others are read
    /// inside the pass and added some layers later. It changes the output.
    /// Needs a `read_ahead` mode, for its reader threads, and no
    /// `skip_experts`.
    pub resident: Option<ResidentOptions>,
    /// Bytes of f16 weights that one matrix of the head covers at most, so
    /// that none passes one storage binding. The head runs as one matrix per
    /// chunk and its logits come back in one readback.
    pub head_chunk_bytes: usize,
}

impl Default for Qwen4Options {
    fn default() -> Self {
        Self {
            f16_weights: true,
            positions: Qwen4Config::QSA_BUDGET_TOKENS,
            expert_slots: 0,
            q4_experts: true,
            read_ahead: ReadAheadMode::Off,
            read_threads: 4,
            q4_hyper: false,
            skip_experts: 0.0,
            experts_per_token: None,
            resident: None,
            head_chunk_bytes: HEAD_CHUNK_BYTES,
        }
    }
}

/// What loading one expert read from the source.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ReadCost {
    /// Bytes of expert data the source gave.
    bytes: u64,
    /// Time inside the source's read (with the host decode, for a source
    /// that gives f16 values), in nanoseconds.
    ns: u64,
}

/// Writes expert `expert` of layer `layer` into `slot`: the entry of the pack
/// as it is for q4 slots, else the values decoded on the host as f16.
pub(super) fn load_expert(
    ctx: &WgpuContext,
    source: &dyn Qwen4Source,
    slots: &ExpertSlots,
    layer: usize,
    slot: usize,
    expert: usize,
) -> Result<ReadCost, Qwen4Error> {
    match slots.encoding() {
        ExpertEncoding::Q4 { .. } => {
            let mut entry = vec![0u8; slots.slot_bytes()];
            let started = Instant::now();
            source.expert_raw(layer, expert, &mut entry)?;
            let ns = elapsed_ns(started);
            slots
                .write_slot_bytes(ctx, slot, &entry)
                .map_err(Qwen4Error)?;
            Ok(ReadCost {
                bytes: entry.len() as u64,
                ns,
            })
        }
        _ => {
            let started = Instant::now();
            let (gu, d) = source.expert(layer, expert)?;
            let ns = elapsed_ns(started);
            slots
                .write_expert_f32(ctx, slot, &gu, &d)
                .map_err(Qwen4Error)?;
            // The source holds 2 bytes per weight (f16 or bf16).
            Ok(ReadCost {
                bytes: 2 * (gu.len() + d.len()) as u64,
                ns,
            })
        }
    }
}

fn elapsed_ns(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// What the experts of one token cost, summed over the layers.
#[derive(Clone, Copy, Debug, Default)]
struct StepTally {
    hits: u32,
    misses: u32,
    reads: u32,
    bytes: u64,
    read_ns: u64,
    read_max_ns: u32,
    /// Experts read ahead of the layer that needs them, and the ones that
    /// layer then used.
    prefetch_issued: u32,
    prefetch_used: u32,
}

/// The router of the next layer and its slot table, for the guess of the
/// experts that layer will need.
#[derive(Clone, Copy)]
struct Guess<'a> {
    /// Router logits of the next layer on this layer's expert-block input.
    logits: &'a UnifiedTensor,
    table: &'a SlotTable,
    layer: usize,
    top_k: usize,
    norm_topk_prob: bool,
    /// The skip threshold of the run: the guess drops the experts the layer
    /// would drop, so none of them is read ahead.
    skip_beta: f32,
}

/// Takes the experts of `loads` (slot, expert) of `layer` from the reader
/// pool, where [`LayerStore::place`] has queued them, and writes each to its
/// slot as it lands. With a `guess` (the guess and the values of its logits,
/// which came back with the router logits of this layer), the next layer's
/// likely misses are queued behind them first.
fn fetch_experts(
    ctx: &WgpuContext,
    pool: &ReadAhead,
    slots: &ExpertSlots,
    layer: usize,
    loads: &[(usize, u32)],
    guess: Option<(Guess<'_>, Vec<f32>)>,
    tally: &mut StepTally,
) -> Result<(), Qwen4Error> {
    if let Some((guess, logits)) = guess {
        let routing =
            moe_route_skipping(&logits, guess.top_k, guess.norm_topk_prob, guess.skip_beta)
                .map_err(Qwen4Error)?;
        for expert in routing.experts {
            if !guess.table.slot_of.contains_key(&expert) && pool.issue((guess.layer, expert)) {
                tally.prefetch_issued += 1;
            }
        }
    }
    take_loads(ctx, pool, slots, layer, loads, tally)?;
    // What the guess read for this layer and the layer did not take.
    pool.discard_layer(layer);
    Ok(())
}

/// Waits for the queued reads of `loads` (slot, expert) of `layer` and writes
/// each to its slot as it lands.
fn take_loads(
    ctx: &WgpuContext,
    pool: &ReadAhead,
    slots: &ExpertSlots,
    layer: usize,
    loads: &[(usize, u32)],
    tally: &mut StepTally,
) -> Result<(), Qwen4Error> {
    let mut remaining: Vec<Key> = Vec::with_capacity(loads.len());
    let mut slot_of: HashMap<Key, usize> = HashMap::with_capacity(loads.len());
    for &(slot, expert) in loads {
        let key = (layer, expert);
        remaining.push(key);
        slot_of.insert(key, slot);
    }
    if !remaining.is_empty() {
        // The GPU runs what the block has recorded for the experts that are
        // in a slot while the reads land.
        ctx.flush();
    }
    while !remaining.is_empty() {
        let waited = Instant::now();
        let landed = pool.wait_any(&remaining)?;
        tally.read_ns += elapsed_ns(waited);
        remaining.retain(|k| *k != landed.key);
        let entry = buffer(landed.result)?;
        let slot = slot_of.get(&landed.key).copied().ok_or_else(|| {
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

/// The expert slots of one layer as the store of its MoE block: `place`
/// starts the reads of the misses and `load` waits for them, so the block
/// can put the shared expert and the experts in a slot on the GPU in between.
struct LayerStore<'a> {
    table: &'a mut SlotTable,
    slots: &'a ExpertSlots,
    source: &'a dyn Qwen4Source,
    pool: Option<&'a ReadAhead>,
    guess: Option<Guess<'a>>,
    layer: usize,
    tally: &'a mut StepTally,
    /// Where the trace wants the picks of the token.
    route: Option<&'a mut [u16]>,
    /// The (slot, expert) pairs the last `place` found missing.
    loads: Vec<(usize, u32)>,
    /// The values of the guess logits, which the block read together with
    /// the router logits.
    guess_values: Option<Vec<f32>>,
    /// Resident routing, when the model has it: while it is off it learns from
    /// the routing which experts are in use.
    resident: Option<&'a mut Resident>,
}

/// Writes the experts that a layer ran to its entries in the trace.
fn trace_picks(route: &mut [u16], picks: &[u32]) {
    // A layer that skipped experts has fewer picks than entries: the unused
    // ones repeat the last pick, so none keeps the id of an earlier token.
    // One that ran none has the id of no expert.
    let mut last = if picks.is_empty() { u16::MAX } else { 0 };
    for (i, id) in route.iter_mut().enumerate() {
        if let Some(&pick) = picks.get(i) {
            last = u16::try_from(pick).unwrap_or(u16::MAX);
        }
        *id = last;
    }
}

impl ExpertStore for LayerStore<'_> {
    fn route(
        &mut self,
        logits: &[f32],
        top_k: usize,
        norm_topk_prob: bool,
        skip_beta: f32,
    ) -> Result<MoeRouting, String> {
        let routing = moe_route_skipping(logits, top_k, norm_topk_prob, skip_beta)?;
        if let Some(resident) = self.resident.as_deref_mut() {
            resident.observe(self.layer, &routing);
        }
        Ok(routing)
    }

    fn companion(&self) -> Option<UnifiedTensor> {
        self.guess.map(|guess| guess.logits.clone())
    }

    fn set_companion(&mut self, values: Vec<f32>) {
        self.guess_values = Some(values);
    }

    fn place(&mut self, picks: &[u32]) -> Result<PlacedExperts, String> {
        let (hits, misses) = (self.table.hits, self.table.misses);
        let (slots, loads) = self.table.place(picks).map_err(|e| e.0)?;
        self.tally.hits += u32::try_from(self.table.hits - hits).unwrap_or(u32::MAX);
        self.tally.misses += u32::try_from(self.table.misses - misses).unwrap_or(u32::MAX);
        if let Some(pool) = self.pool {
            for &(_, expert) in &loads {
                // A read that is there already was queued by the guess of
                // the layer before.
                if !pool.issue((self.layer, expert)) {
                    self.tally.prefetch_used += 1;
                }
            }
        }
        if let Some(route) = self.route.as_deref_mut() {
            trace_picks(route, picks);
        }
        let loading = slots
            .iter()
            .map(|&slot| loads.iter().any(|&(load, _)| load == slot as usize))
            .collect();
        self.loads = loads;
        Ok(PlacedExperts { slots, loading })
    }

    fn load(&mut self, ctx: &WgpuContext) -> Result<(), String> {
        let loads = std::mem::take(&mut self.loads);
        if let Some(pool) = self.pool {
            let guess = match (self.guess, self.guess_values.take()) {
                (Some(guess), Some(values)) => Some((guess, values)),
                // A block that did not hand the values over: read them now.
                (Some(guess), None) => {
                    let values =
                        pollster::block_on(guess.logits.to_vec(ctx)).map_err(|e| e.to_string())?;
                    Some((guess, values))
                }
                (None, _) => None,
            };
            return fetch_experts(ctx, pool, self.slots, self.layer, &loads, guess, self.tally)
                .map_err(|e| e.0);
        }
        if !loads.is_empty() {
            // The GPU runs what the block has recorded during the reads.
            ctx.flush();
        }
        for (slot, expert) in loads {
            let cost = load_expert(
                ctx,
                self.source,
                self.slots,
                self.layer,
                slot,
                expert as usize,
            )
            .map_err(|e| e.0)?;
            self.tally.reads += 1;
            self.tally.bytes += cost.bytes;
            self.tally.read_ns += cost.ns;
            self.tally.read_max_ns = self
                .tally
                .read_max_ns
                .max(u32::try_from(cost.ns).unwrap_or(u32::MAX));
        }
        Ok(())
    }
}

/// The slot of each expert asked for, and the (slot, expert) pairs to load.
type Placement = (Vec<u32>, Vec<(usize, u32)>);

/// Which routed experts sit in which slots of one layer, least recently used
/// out first.
struct SlotTable {
    expert_of: Vec<Option<u32>>,
    slot_of: HashMap<u32, usize>,
    used: Vec<u64>,
    tick: u64,
    hits: u64,
    misses: u64,
}

impl SlotTable {
    fn new(slots: usize) -> Self {
        Self {
            expert_of: vec![None; slots],
            slot_of: HashMap::new(),
            used: vec![0; slots],
            tick: 0,
            hits: 0,
            misses: 0,
        }
    }

    /// Whether every expert in `0..experts` sits in the slot of its own index.
    pub(super) fn is_all_resident(&self, experts: usize) -> bool {
        self.expert_of.len() == experts
            && self
                .expert_of
                .iter()
                .enumerate()
                .all(|(s, &e)| e == Some(s as u32))
    }

    /// The slot of each of `picks`, and the (slot, expert) pairs to load. A
    /// slot that one of `picks` holds is never chosen for another.
    fn place(&mut self, picks: &[u32]) -> Result<Placement, Qwen4Error> {
        self.tick += 1;
        let mut slots = Vec::with_capacity(picks.len());
        let mut loads = Vec::new();
        for &expert in picks {
            if let Some(&slot) = self.slot_of.get(&expert) {
                self.hits += 1;
                self.used[slot] = self.tick;
                slots.push(slot as u32);
                continue;
            }
            let victim = (0..self.expert_of.len())
                .filter(|s| {
                    self.expert_of[*s].is_none_or(|e| !picks.contains(&e))
                        && self.used[*s] != self.tick
                })
                .min_by_key(|s| (self.expert_of[*s].is_some(), self.used[*s]))
                .ok_or_else(|| {
                    Qwen4Error(format!(
                        "{} expert slots cannot hold the {} experts of one token",
                        self.expert_of.len(),
                        picks.len()
                    ))
                })?;
            if let Some(old) = self.expert_of[victim] {
                self.slot_of.remove(&old);
            }
            self.misses += 1;
            self.expert_of[victim] = Some(expert);
            self.slot_of.insert(expert, victim);
            self.used[victim] = self.tick;
            loads.push((victim, expert));
            slots.push(victim as u32);
        }
        Ok((slots, loads))
    }

    /// The table of a pool of `slots` slots that keeps the experts of this
    /// one, and for each new slot that holds an expert the old slot its
    /// bytes come from. A larger pool keeps every expert in its slot; a
    /// smaller one keeps the most recently used, in the order of their old
    /// slots. The hit and miss counts and the clock carry on.
    fn resized(&self, slots: usize) -> (Self, Vec<usize>) {
        let mut kept: Vec<usize> = (0..self.expert_of.len())
            .filter(|s| self.expert_of[*s].is_some())
            .collect();
        if slots >= self.expert_of.len() {
            // Every slot stays where it is, the empty ones too, so that the
            // bytes move in one copy.
            kept = (0..self.expert_of.len()).collect();
        } else if kept.len() > slots {
            kept.sort_by_key(|s| (std::cmp::Reverse(self.used[*s]), *s));
            kept.truncate(slots);
            kept.sort_unstable();
        }
        let mut table = Self::new(slots);
        table.tick = self.tick;
        table.hits = self.hits;
        table.misses = self.misses;
        for (new, &old) in kept.iter().enumerate() {
            table.used[new] = self.used[old];
            if let Some(expert) = self.expert_of[old] {
                table.expert_of[new] = Some(expert);
                table.slot_of.insert(expert, new);
            }
        }
        (table, kept)
    }
}

struct AttnLayer {
    q: Proj,
    k: Proj,
    v: Proj,
    o: Proj,
    q_norm: UnifiedTensor,
    k_norm: UnifiedTensor,
    k_cache: UnifiedTensor,
    v_cache: UnifiedTensor,
    /// The sparse indexer; `None` when the cache is no longer than the dense
    /// limit, where it would keep every key.
    indexer: Option<IndexLayer>,
}

/// The sparse indexer of one full-attention layer: its weights and the state
/// it keeps between tokens.
struct IndexLayer {
    /// `index_qk_proj`, `[(heads + 1) * head_dim, hidden]`: the query heads,
    /// then the one key head.
    proj: Proj,
    q_norm: UnifiedTensor,
    k_norm: UnifiedTensor,
    shape: Qwen4IndexShape,
    /// The normed and rotated query heads of the token.
    q: UnifiedTensor,
    /// The raw keys of the tokens of the unfinished group.
    krows: UnifiedTensor,
    /// The keys of the complete groups.
    keys: UnifiedTensor,
    /// The score of every group, for the token.
    scores: UnifiedTensor,
    /// The positions the token keeps.
    selected: UnifiedTensor,
}

/// Loads the QSA indexer projection, norm weights, and shape for layer prefix `p`.
pub(super) fn load_indexer_weights(
    ctx: &WgpuContext,
    source: &dyn Qwen4Source,
    config: &Qwen4Config,
    p: &str,
    f16: bool,
) -> Result<(Proj, UnifiedTensor, UnifiedTensor, Qwen4IndexShape), Qwen4Error> {
    let ix = config.indexer;
    let name = |n: &str| format!("{p}.self_attn.indexer.{n}.weight");
    let proj = Proj::load(
        ctx,
        source,
        &name("index_qk_proj"),
        ((ix.heads + 1) * ix.head_dim, config.hidden),
        f16,
    )?;
    let norm = |n: &str| -> Result<UnifiedTensor, Qwen4Error> {
        let w = source.tensor(&name(n))?;
        super::expect_len(n, &w, ix.head_dim)?;
        Ok(UnifiedTensor::new(ctx, &w, &[ix.head_dim]))
    };
    let shape = Qwen4IndexShape {
        heads: ix.heads,
        head_dim: ix.head_dim,
        rot_dim: config.rot_dim,
        group: ix.group,
        budget_groups: ix.budget / ix.group,
    };
    Ok((proj, norm("q_layernorm")?, norm("k_layernorm")?, shape))
}

impl IndexLayer {
    /// Loads the indexer under the prefix `p` and its state for `positions`
    /// tokens.
    fn load(
        ctx: &WgpuContext,
        source: &dyn Qwen4Source,
        config: &Qwen4Config,
        p: &str,
        positions: usize,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        let (proj, q_norm, k_norm, shape) = load_indexer_weights(ctx, source, config, p, f16)?;
        let ix = config.indexer;
        let groups = positions.div_ceil(ix.group);
        Ok(Self {
            proj,
            q_norm,
            k_norm,
            shape,
            q: UnifiedTensor::zeros(ctx, &[ix.heads * ix.head_dim]),
            krows: UnifiedTensor::zeros(ctx, &[ix.group, ix.head_dim]),
            keys: UnifiedTensor::zeros(ctx, &[groups, ix.head_dim]),
            scores: UnifiedTensor::zeros(ctx, &[groups]),
            selected: UnifiedTensor::zeros(ctx, &[shape.selected_tokens()]),
        })
    }

    /// Whether the token at `pos` attends to a selection of the keys, not to
    /// all of them: the same test as the indexer kernels make.
    fn selects(&self, pos: usize) -> bool {
        (pos + 1) / self.shape.group > self.shape.budget_groups
    }

    /// Takes the token at `pos` into the indexer. Returns how many positions
    /// of `selected` the token attends to, or `None` when it attends to all.
    fn step(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        config: &Qwen4Config,
        block_input: &UnifiedTensor,
        pos: usize,
    ) -> Result<Option<usize>, Qwen4Error> {
        let qk = self.proj.forward(ctx, engine, block_input);
        let rope = UnifiedTensor::new(
            ctx,
            &qwen4_index_rope(config.rope_theta, config.rot_dim, pos, self.shape.group),
            &[2, config.rot_dim],
        );
        engine
            .qwen4_index(
                ctx,
                self.shape,
                &Qwen4IndexArgs {
                    qk: &qk,
                    q_norm: &self.q_norm,
                    k_norm: &self.k_norm,
                    rope: &rope,
                    q: &self.q,
                    krows: &self.krows,
                    keys: &self.keys,
                    pages: None,
                    scores: &self.scores,
                    selected: &self.selected,
                    pos,
                    eps: config.eps,
                },
            )
            .map_err(Qwen4Error)
    }
}

impl AttnLayer {
    /// The arguments of an attention call for tokens whose projections are
    /// `[qg, k, v]`, the first at position `pos0`.
    fn args<'a>(
        &'a self,
        config: &Qwen4Config,
        [qg, k, v]: [&'a UnifiedTensor; 3],
        rope: &'a UnifiedTensor,
        pos0: usize,
        out: &'a UnifiedTensor,
    ) -> Qwen4AttnArgs<'a> {
        Qwen4AttnArgs {
            qg,
            k,
            v,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            rope,
            k_cache: &self.k_cache,
            v_cache: &self.v_cache,
            pos0,
            out,
            eps: config.eps,
        }
    }

    /// Loads the projections and norms under the prefix `p` (`model.layers.N`
    /// or `mtp.layers.0`) and a KV cache of `positions`.
    fn load(
        ctx: &WgpuContext,
        source: &dyn Qwen4Source,
        config: &Qwen4Config,
        p: &str,
        positions: usize,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        let (heads, kv, dim, hidden) = (
            config.heads,
            config.kv_heads,
            config.head_dim,
            config.hidden,
        );
        let proj = |n: &str, dims: (usize, usize)| -> Result<Proj, Qwen4Error> {
            Proj::load(ctx, source, &format!("{p}.self_attn.{n}.weight"), dims, f16)
        };
        let norm = |n: &str| -> Result<UnifiedTensor, Qwen4Error> {
            let w = source.tensor(&format!("{p}.self_attn.{n}.weight"))?;
            super::expect_len(n, &w, dim)?;
            Ok(UnifiedTensor::new(ctx, &w, &[dim]))
        };
        Ok(Self {
            q: proj("q_proj", (heads * 2 * dim, hidden))?,
            k: proj("k_proj", (kv * dim, hidden))?,
            v: proj("v_proj", (kv * dim, hidden))?,
            o: proj("o_proj", (hidden, heads * dim))?,
            q_norm: norm("q_norm")?,
            k_norm: norm("k_norm")?,
            k_cache: UnifiedTensor::zeros_f16(ctx, &[positions, kv, dim]),
            v_cache: UnifiedTensor::zeros_f16(ctx, &[positions, kv, dim]),
            indexer: if positions > config.dense_tokens() {
                Some(IndexLayer::load(ctx, source, config, p, positions, f16)?)
            } else {
                None
            },
        })
    }
}

/// Row `r` of `x`, which holds rows of `width` values, as a tensor of its own.
fn row_of(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    x: &UnifiedTensor,
    r: usize,
    width: usize,
) -> UnifiedTensor {
    if x.shape.iter().product::<usize>() <= width {
        return x.reshaped(&[1, width]);
    }
    let row = UnifiedTensor::empty(ctx, &[1, width]);
    engine.copy_from_flat(ctx, x, r * width, &row);
    row
}

/// The attention of the tokens of `block_input` (`[rows, hidden]`), the first
/// at position `pos`, up to the output projection: writes their keys and
/// values into the cache of `a` and returns the attended values `[rows, heads
/// * head_dim]`. A token attends to the cache up to its own position.
fn attention_block(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    a: &AttnLayer,
    config: &Qwen4Config,
    shape: Qwen4AttnShape,
    block_input: &UnifiedTensor,
    pos: usize,
) -> Result<UnifiedTensor, Qwen4Error> {
    let input = (block_input, pos);
    attention_block_noting(ctx, engine, a, (config, shape), input, &|_| ())
}

/// [`attention_block`], with a call of `indexed(r)` when the indexer has taken
/// in token `r` and not yet the next.
fn attention_block_noting(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    a: &AttnLayer,
    (config, shape): (&Qwen4Config, Qwen4AttnShape),
    (block_input, pos): (&UnifiedTensor, usize),
    indexed: &dyn Fn(usize),
) -> Result<UnifiedTensor, Qwen4Error> {
    let rows = block_input.shape.iter().product::<usize>() / config.hidden;
    let qg = a.q.forward_rows(ctx, engine, block_input, rows);
    let k = a.k.forward_rows(ctx, engine, block_input, rows);
    let v = a.v.forward_rows(ctx, engine, block_input, rows);
    let rope = UnifiedTensor::new(
        ctx,
        &qwen4_rope_table(config.rope_theta, config.rot_dim, pos, rows),
        &[rows, config.rot_dim],
    );
    let out = UnifiedTensor::empty(ctx, &[rows, config.heads * config.head_dim]);
    let Some(indexer) = &a.indexer else {
        engine
            .qwen4_attention(ctx, shape, &a.args(config, [&qg, &k, &v], &rope, pos, &out))
            .map_err(Qwen4Error)?;
        return Ok(out);
    };
    // The indexer sees every token, also while the attention is still dense,
    // because the keys of the groups are built from the first token on.
    if !indexer.selects(pos + rows - 1) {
        // No token of the chunk selects, so each takes its keys into the
        // indexer in order and the attention is dense over all of them.
        for r in 0..rows {
            let row = row_of(ctx, engine, block_input, r, config.hidden);
            indexer.step(ctx, engine, config, &row, pos + r)?;
            indexed(r);
        }
        engine
            .qwen4_attention(ctx, shape, &a.args(config, [&qg, &k, &v], &rope, pos, &out))
            .map_err(Qwen4Error)?;
        return Ok(out);
    }
    // A token past the dense limit attends to its own selection, and the
    // list of the indexer holds one token's: the chunk runs token by token
    // (one index step, then one attention) from its first row on.
    let width = config.heads * config.head_dim;
    if rows == 1 {
        let kept = indexer.step(ctx, engine, config, block_input, pos)?;
        indexed(0);
        let call = a.args(config, [&qg, &k, &v], &rope, pos, &out);
        match kept {
            Some(count) => {
                engine.qwen4_attention_selected(ctx, shape, &call, &indexer.selected, count)
            }
            None => engine.qwen4_attention(ctx, shape, &call),
        }
        .map_err(Qwen4Error)?;
        return Ok(out);
    }
    for r in 0..rows {
        let at = pos + r;
        let row = row_of(ctx, engine, block_input, r, config.hidden);
        let kept = indexer.step(ctx, engine, config, &row, at)?;
        indexed(r);
        let qg_r = row_of(ctx, engine, &qg, r, config.heads * 2 * config.head_dim);
        let k_r = row_of(ctx, engine, &k, r, config.kv_heads * config.head_dim);
        let v_r = row_of(ctx, engine, &v, r, config.kv_heads * config.head_dim);
        let rope_r = UnifiedTensor::new(
            ctx,
            &qwen4_rope_table(config.rope_theta, config.rot_dim, at, 1),
            &[1, config.rot_dim],
        );
        let out_r = UnifiedTensor::empty(ctx, &[1, width]);
        let call = a.args(config, [&qg_r, &k_r, &v_r], &rope_r, at, &out_r);
        match kept {
            Some(count) => {
                engine.qwen4_attention_selected(ctx, shape, &call, &indexer.selected, count)
            }
            None => engine.qwen4_attention(ctx, shape, &call),
        }
        .map_err(Qwen4Error)?;
        engine.copy_into_flat(ctx, &out_r, &out, r * width);
    }
    Ok(out)
}

/// One hyper-connection of the tensors under `name`; `inject` is whether it
/// has the combine weight (all but the final mixers).
pub(super) fn load_hc(
    ctx: &WgpuContext,
    source: &dyn Qwen4Source,
    config: &Qwen4Config,
    name: &str,
    inject: bool,
    (f16, q4): (bool, bool),
) -> Result<HyperConnection, Qwen4Error> {
    let norm = source.tensor(&format!("{name}.hc_norm.weight"))?;
    let down = source.tensor(&format!("{name}.input_mix_weight_down.weight"))?;
    let up = source.tensor(&format!("{name}.input_mix_weight_up.weight"))?;
    let inject = inject
        .then(|| source.tensor(&format!("{name}.block_inject_weight.weight")))
        .transpose()?;
    HyperConnection::new(
        ctx,
        (config.hidden, config.hc_streams, config.hc_lowrank),
        config.eps,
        &norm,
        &down,
        &up,
        inject.as_deref(),
        (f16, q4),
    )
}

enum Mixer {
    Linear(Box<GatedDeltaNet>),
    Attention(Box<AttnLayer>),
}

struct MoeLayer {
    router: UnifiedTensor,
    experts: ExpertSlots,
    shared: ExpertSlots,
    shared_gate: UnifiedTensor,
    table: SlotTable,
}

impl MoeLayer {
    /// Whether all routed experts of this layer sit in their identity slots
    /// and `engine` can run [`ComputeEngine::moe_block_routed_rows`] on `ctx`.
    pub(super) fn can_route_on_gpu(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        config: &Qwen4Config,
        top_k: usize,
    ) -> bool {
        if !self.table.is_all_resident(config.experts) {
            return false;
        }
        let block = MoeBlock {
            router: &self.router,
            experts: &self.experts,
            shared: &self.shared,
            shared_gate: &self.shared_gate,
            top_k,
            norm_topk_prob: config.norm_topk_prob,
            skip_beta: 0.0,
        };
        match engine.moe_block_routed_rows_ready(ctx, &block) {
            Ok(()) => true,
            Err(reason) => {
                static LOGGED: std::sync::Once = std::sync::Once::new();
                LOGGED.call_once(|| {
                    log::warn!("falling back to host MoE routing: {reason}");
                });
                false
            }
        }
    }
}

/// Rejects NaN logits already read back on the host so a NaN router logit on the
/// GPU-routed path stops generation with an error instead of returning garbage.
///
/// # Errors
/// Returns a [`Qwen4Error`] when any value in `logits` is `NaN`.
pub fn reject_nan_logits(logits: &[f32]) -> Result<(), Qwen4Error> {
    if logits.iter().any(|v| v.is_nan()) {
        return Err(Qwen4Error(
            "a router or head logit produced NaN".to_string(),
        ));
    }
    Ok(())
}

struct Layer {
    ple: Option<NgramPle>,
    attn_hc: HyperConnection,
    mlp_hc: HyperConnection,
    mixer: Mixer,
    moe: MoeLayer,
}

/// Sees the hyper-connection streams after a layer, with the layer number.
type LayerProbe<'a> = dyn FnMut(usize, &UnifiedTensor) + 'a;

/// A Qwen4 mixture-of-experts model on the GPU, with the state of one
/// sequence.
pub struct Qwen4Model {
    config: Qwen4Config,
    source: Arc<dyn Qwen4Source>,
    layers: Vec<Layer>,
    mixer_hc: HyperConnection,
    head: Vec<(Proj, usize)>,
    head_name: &'static str,
    expert_encoding: ExpertEncoding,
    f16_weights: bool,
    positions: usize,
    pos: usize,
    trace: Option<Arc<Trace>>,
    read_ahead: Option<ReadAhead>,
    /// The embedding rows of the last tokens.
    embeddings: EmbeddingRows,
    /// Whether the guess of the next layer's experts runs.
    predict: bool,
    /// Resident routing, when [`Qwen4Options::resident`] asks for it.
    resident: Option<Resident>,
    /// The buffers of routing on the GPU, made at the first step that does.
    one_stop: Option<OneStop>,
    /// The skip threshold of [`Qwen4Options::skip_experts`].
    skip_experts: f32,
    /// Whether [`Qwen4Options::experts_per_token`] left the model's `top_k` unchanged.
    exact_top_k: bool,
    /// Routed experts kept per token and layer, from
    /// [`Qwen4Options::experts_per_token`] (the model's `top_k` when unset).
    route_k: usize,
    /// Times a token went through an expert block, for the experts per
    /// token of [`ExpertStats`].
    layer_tokens: u64,
    /// Experts picked in each layer by the token that ran last, `top_k` per
    /// layer, for the trace.
    route: Vec<u16>,
    /// The draft head, once [`enable_mtp`](Self::enable_mtp) has loaded it.
    mtp: Option<mtp::MtpHead>,
    /// The streams of the last step before the final mixer, kept for the head.
    last_streams: Option<UnifiedTensor>,
    /// A pass of several rows that waits for `keep_rows`.
    wide: Option<wide::WidePass>,
    /// What the passes save the states in, from the first pass on.
    undo_buffers: Option<wide::UndoBuffers>,
    /// The final streams of every row of the last such pass, for the head.
    wide_streams: Option<UnifiedTensor>,
    /// The time and the reads since the first pass of a token that no kept
    /// row has ended yet.
    wide_span: Option<wide::Span>,
    /// Where late experts wait for their product, from the first step with
    /// them on.
    late_buffers: Option<LateBuffers>,
    late_stats: LateStats,
    /// The buffers of the batched expert calls of chunked prefill, with the
    /// rows they were made for. Made at the first chunk, reused by every
    /// layer and chunk, made again only for a larger chunk.
    row_buffers: Option<(usize, RowBuffers)>,
    /// Staging overflows observed and recovered on `f32` in chunked prefill
    /// since the last [`take_coop_overflows`](Self::take_coop_overflows).
    last_coop_overflows: u64,
}

/// What the expert slots did over a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertStats {
    /// Picks that found their expert in a slot.
    pub hits: u64,
    /// Picks that loaded their expert.
    pub misses: u64,
    /// How many times a token went through an expert block.
    pub layer_tokens: u64,
}

impl ExpertStats {
    /// The counts since `before`, an earlier reading of the same model.
    #[must_use]
    pub fn since(self, before: Self) -> Self {
        Self {
            hits: self.hits.saturating_sub(before.hits),
            misses: self.misses.saturating_sub(before.misses),
            layer_tokens: self.layer_tokens.saturating_sub(before.layer_tokens),
        }
    }

    /// Routed experts one token used in one layer on average (8 for Qwen4
    /// without skipping); `None` before any token ran.
    #[must_use]
    pub fn experts_per_token(&self) -> Option<f64> {
        (self.layer_tokens > 0).then(|| (self.hits + self.misses) as f64 / self.layer_tokens as f64)
    }
}

impl Qwen4Model {
    /// Builds the model from `source`, uploading the dense weights and
    /// creating the expert slots (experts load on first use unless
    /// `options.expert_slots` is 0, which loads them all now).
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when a weight is missing or has the wrong
    /// size, or the GPU cannot take a buffer.
    pub fn build(
        ctx: &WgpuContext,
        config: Qwen4Config,
        source: Arc<dyn Qwen4Source>,
        options: Qwen4Options,
    ) -> Result<Self, Qwen4Error> {
        let hidden = config.hidden;
        let f16 = options.f16_weights;
        if options.positions == 0 {
            return Err(Qwen4Error(
                "the model needs at least one position".to_string(),
            ));
        }
        if !(0.0..1.0).contains(&options.skip_experts) {
            return Err(Qwen4Error(format!(
                "the expert skip threshold {} is not in 0..1",
                options.skip_experts
            )));
        }
        let route_k = options.experts_per_token.unwrap_or(config.top_k);
        if route_k == 0 || route_k > config.top_k {
            return Err(Qwen4Error(format!(
                "{route_k} experts per token: the model routes 1 to {}",
                config.top_k
            )));
        }
        if let Some(resident) = &options.resident {
            if options.read_ahead == ReadAheadMode::Off {
                return Err(Qwen4Error(
                    "resident routing needs the reader threads of a read-ahead mode".to_string(),
                ));
            }
            if options.skip_experts > 0.0 {
                return Err(Qwen4Error(
                    "resident routing does not run with expert skipping".to_string(),
                ));
            }
            if resident.late == 0 {
                return Err(Qwen4Error(
                    "resident routing reads at least 1 missing expert a layer".to_string(),
                ));
            }
            if !(0.0..=1.0).contains(&resident.late_floor) {
                return Err(Qwen4Error(format!(
                    "the least share of a late expert is 0 to 1, not {}",
                    resident.late_floor
                )));
            }
        }
        let slots = if options.expert_slots == 0 {
            config.experts
        } else {
            options.expert_slots.min(config.experts)
        };
        if slots < config.top_k {
            return Err(Qwen4Error(format!(
                "{slots} expert slots are fewer than the {} experts of a token",
                config.top_k
            )));
        }
        let expert_encoding = match (options.q4_experts, source.raw_experts()) {
            (true, Some(raw)) => {
                let group = u32::try_from(raw.group)
                    .map_err(|_| Qwen4Error(format!("q4 group {} is too large", raw.group)))?;
                let encoding = ExpertEncoding::Q4 { group };
                let want = encoding.slot_bytes(hidden, config.moe_inter);
                if want != raw.entry_bytes {
                    return Err(Qwen4Error(format!(
                        "an expert entry of the pack is {} bytes, a q4 slot of {hidden} x {} is {want}",
                        raw.entry_bytes, config.moe_inter
                    )));
                }
                encoding
            }
            _ => ExpertEncoding::F16,
        };
        let t = |name: String| source.tensor(&name);
        let hc = |name: &str, inject: bool| {
            load_hc(
                ctx,
                source.as_ref(),
                &config,
                name,
                inject,
                (f16, options.q4_hyper),
            )
        };
        let mut layers = Vec::with_capacity(config.layers);
        for l in 0..config.layers {
            let p = format!("model.layers.{l}");
            let mixer = match config.layer_kinds[l] {
                Qwen4LayerKind::Linear => Mixer::Linear(Box::new(GatedDeltaNet::from_source(
                    ctx,
                    GatedDeltaNetConfig {
                        hidden,
                        key_heads: config.linear_key_heads,
                        value_heads: config.linear_value_heads,
                        key_dim: config.linear_key_dim,
                        value_dim: config.linear_value_dim,
                        conv_taps: config.linear_conv_taps,
                        eps: config.eps,
                    },
                    source.as_ref(),
                    &format!("{p}.linear_attn"),
                    f16,
                )?)),
                Qwen4LayerKind::Attention => Mixer::Attention(Box::new(AttnLayer::load(
                    ctx,
                    source.as_ref(),
                    &config,
                    &p,
                    options.positions,
                    f16,
                )?)),
            };
            let ple = if config.has_ple(l) {
                Some(Self::build_ple(ctx, &config, &source, l, f16)?)
            } else {
                None
            };
            let experts =
                ExpertSlots::with_encoding(ctx, slots, hidden, config.moe_inter, expert_encoding)
                    .map_err(Qwen4Error)?;
            let shared = Self::build_shared(ctx, &config, source.as_ref(), &p)?;
            let router = t(format!("{p}.mlp.gate.weight"))?;
            super::expect_len("router", &router, config.experts * hidden)?;
            let shared_gate = t(format!("{p}.mlp.shared_expert_gate.weight"))?;
            super::expect_len("shared_expert_gate", &shared_gate, hidden)?;
            let mut table = SlotTable::new(slots);
            if slots == config.experts {
                // Everything fits: load it now, in expert order, so that
                // expert e sits in slot e.
                for e in 0..config.experts {
                    load_expert(ctx, source.as_ref(), &experts, l, e, e)?;
                    table.expert_of[e] = Some(e as u32);
                    table.slot_of.insert(e as u32, e);
                }
            }
            layers.push(Layer {
                ple,
                attn_hc: hc(&format!("{p}.attn_hyper_connection"), true)?,
                mlp_hc: hc(&format!("{p}.mlp_hyper_connection"), true)?,
                mixer,
                moe: MoeLayer {
                    // The pack keeps the router as f16, so this loses nothing.
                    router: UnifiedTensor::from_f32_as_f16(ctx, &router, &[config.experts, hidden]),
                    experts,
                    shared,
                    shared_gate: UnifiedTensor::new(ctx, &shared_gate, &[hidden]),
                    table,
                },
            });
        }
        let mixer_hc = hc("model.hyper_connection_mixer", false)?;
        let head_name = if source.shape("lm_head.weight").is_some() {
            "lm_head.weight"
        } else if config.tie_word_embeddings {
            "model.embed_tokens.weight"
        } else {
            return Err(Qwen4Error("lm_head.weight is missing".to_string()));
        };
        let chunk = (options.head_chunk_bytes / (2 * hidden)).max(1);
        let mut head = Vec::new();
        let mut first = 0;
        while first < config.vocab {
            let count = chunk.min(config.vocab - first);
            head.push((
                Proj::load_rows(ctx, source.as_ref(), head_name, (first, count), hidden, f16)?,
                count,
            ));
            first += count;
        }
        let read_ahead = match (options.read_ahead, source.raw_experts(), expert_encoding) {
            (ReadAheadMode::Off, ..) => None,
            (_, Some(raw), ExpertEncoding::Q4 { .. }) if options.expert_slots > 0 => {
                Some(ReadAhead::start(
                    source.clone(),
                    raw.entry_bytes,
                    options.read_threads,
                    options.resident.map_or(0, |r| r.readers),
                )?)
            }
            _ => {
                return Err(Qwen4Error(
                    "read-ahead needs a 4-bit pack with q4 experts and --expert-slots".to_string(),
                ))
            }
        };
        let route = vec![0u16; config.layers * config.top_k];
        let resident = options
            .resident
            .map(|resident| Resident::new(resident, config.layers, config.experts));
        Ok(Self {
            config,
            source,
            layers,
            mixer_hc,
            head,
            head_name,
            expert_encoding,
            f16_weights: f16,
            positions: options.positions,
            pos: 0,
            trace: None,
            read_ahead,
            predict: options.read_ahead == ReadAheadMode::Predict,
            resident,
            one_stop: None,
            embeddings: EmbeddingRows::default(),
            skip_experts: options.skip_experts,
            exact_top_k: options.experts_per_token.is_none(),
            route_k,
            layer_tokens: 0,
            route,
            mtp: None,
            last_streams: None,
            wide: None,
            undo_buffers: None,
            late_buffers: None,
            late_stats: LateStats::default(),
            wide_streams: None,
            wide_span: None,
            row_buffers: None,
            last_coop_overflows: 0,
        })
    }

    /// The shared expert of layer prefix `p` in one slot: the 4-bit matrices of
    /// the pack as they are when it has them (a quarter of the f16 bytes),
    /// else the values decoded as f16.
    pub(super) fn build_shared(
        ctx: &WgpuContext,
        config: &Qwen4Config,
        source: &dyn Qwen4Source,
        p: &str,
    ) -> Result<ExpertSlots, Qwen4Error> {
        let (hidden, inter) = (config.hidden, config.shared_inter);
        let names = ["gate_proj", "up_proj", "down_proj"]
            .map(|n| format!("{p}.mlp.shared_expert.{n}.weight"));
        let mut mats = Vec::new();
        for (i, name) in names.iter().enumerate() {
            // gate and up are [inter, hidden], down is [hidden, inter].
            let rows = if i == 2 { hidden } else { inter };
            match source.q4_rows(name, 0, rows)? {
                Some(m) => mats.push(m),
                None => break,
            }
        }
        if let Some(entry) = shared_q4_entry(&mats, hidden, inter, p)? {
            let group = u32::try_from(mats[0].group)
                .map_err(|_| Qwen4Error(format!("q4 group {} is too large", mats[0].group)))?;
            let encoding = ExpertEncoding::Q4 { group };
            let slots =
                ExpertSlots::with_encoding(ctx, 1, hidden, inter, encoding).map_err(Qwen4Error)?;
            slots.write_slot_bytes(ctx, 0, &entry).map_err(Qwen4Error)?;
            return Ok(slots);
        }
        let slots = ExpertSlots::new(ctx, 1, hidden, inter).map_err(Qwen4Error)?;
        let gate = source.tensor(&names[0])?;
        let up = source.tensor(&names[1])?;
        let down = source.tensor(&names[2])?;
        slots
            .write_expert_f32(ctx, 0, &[gate, up].concat(), &down)
            .map_err(Qwen4Error)?;
        Ok(slots)
    }

    fn build_ple(
        ctx: &WgpuContext,
        config: &Qwen4Config,
        source: &Arc<dyn Qwen4Source>,
        layer: usize,
        f16: bool,
    ) -> Result<NgramPle, Qwen4Error> {
        let p = format!("model.layers.{layer}.ple");
        let w = |n: &str| source.tensor(&format!("{p}.{n}"));
        let (key_proj, value_proj, norm_key, norm_query, norm_conv, conv1d) = (
            w("key_proj.weight")?,
            w("value_proj.weight")?,
            w("norm_key.weight")?,
            w("norm_query.weight")?,
            w("norm_conv.weight")?,
            w("conv1d.weight")?,
        );
        let table = SourceRows::new(
            source.clone(),
            &format!("{p}.ple_embedding.ngram_embedding"),
            config.ngram_shards,
        )?;
        NgramPle::new(
            ctx,
            NgramConfig::from_model(config, layer),
            NgramPleWeights {
                key_proj: &key_proj,
                value_proj: &value_proj,
                norm_key: &norm_key,
                norm_query: &norm_query,
                norm_conv: &norm_conv,
                conv1d: &conv1d,
            },
            Box::new(table),
            f16,
        )
    }

    /// The settings of the model.
    #[must_use]
    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    /// Tokens run since the last [`reset`](Self::reset).
    #[must_use]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// The most tokens one sequence may hold.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.positions
    }

    /// Hits and loads of the expert slots, summed over the layers.
    #[must_use]
    pub fn expert_stats(&self) -> ExpertStats {
        self.layers.iter().fold(
            ExpertStats {
                layer_tokens: self.layer_tokens,
                ..ExpertStats::default()
            },
            |acc, l| ExpertStats {
                hits: acc.hits + l.moe.table.hits,
                misses: acc.misses + l.moe.table.misses,
                layer_tokens: acc.layer_tokens,
            },
        )
    }

    /// How the experts sit in the slots.
    #[must_use]
    pub fn expert_encoding(&self) -> ExpertEncoding {
        self.expert_encoding
    }

    /// Expert slots per layer now.
    #[must_use]
    pub fn expert_slots(&self) -> usize {
        self.layers
            .first()
            .map_or(0, |l| l.moe.table.expert_of.len())
    }

    /// Starts recording every step to `trace`, or stops with `None`. A model
    /// without a trace reads no clock and counts nothing for it.
    pub fn set_trace(&mut self, trace: Option<Arc<Trace>>) {
        self.trace = trace;
    }

    /// The trace the model records to.
    #[must_use]
    pub fn trace(&self) -> Option<&Arc<Trace>> {
        self.trace.as_ref()
    }

    /// Changes the pool to `slots` expert slots per layer between two tokens.
    /// A larger pool keeps every expert and adds empty slots; a smaller one
    /// keeps the most recently used experts and gives the memory of the
    /// others back. The router does not see the pool, so the logits, the hit
    /// and miss counts of later tokens aside, are those of a pool that never
    /// changed.
    ///
    /// # Errors
    ///
    /// Fewer slots than `top_k`, more than the experts of a layer, a buffer
    /// the GPU cannot create, or a GPU that does not finish the copies.
    pub fn resize_expert_slots(
        &mut self,
        ctx: &WgpuContext,
        slots: usize,
    ) -> Result<(), Qwen4Error> {
        if slots < self.config.top_k || slots > self.config.experts {
            return Err(Qwen4Error(format!(
                "{slots} expert slots are outside {}..={}",
                self.config.top_k, self.config.experts
            )));
        }
        if slots == self.expert_slots() {
            return Ok(());
        }
        for layer in &mut self.layers {
            let moe = &mut layer.moe;
            let (table, keep) = moe.table.resized(slots);
            moe.experts = moe.experts.resized(ctx, slots, &keep).map_err(Qwen4Error)?;
            moe.table = table;
            // The old buffer of the layer is freed once the GPU has run the
            // copies out of it. Waiting here keeps the extra memory of a
            // resize at one layer's buffer, not at the whole old pool.
            ctx.try_synchronize()
                .map_err(|e| Qwen4Error(format!("resizing the expert slots: {e}")))?;
        }
        Ok(())
    }

    /// Turns resident routing on for the steps that follow. The prompt runs
    /// with it off, exactly; its routing decides which experts the pool of
    /// every layer starts with, and the ones that no slot holds are read
    /// here. Returns the bytes read. The chunked prefill never uses the mode.
    ///
    /// # Errors
    /// When the model was built without [`Qwen4Options::resident`], and when a
    /// read fails.
    pub fn start_resident_routing(&mut self, ctx: &WgpuContext) -> Result<u64, Qwen4Error> {
        self.late_stats = LateStats::default();
        match (self.resident.as_mut(), &self.read_ahead) {
            (Some(resident), Some(pool)) => resident.start(ctx, pool, &mut self.layers),
            _ => Err(Qwen4Error(
                "the model was built without resident routing".to_string(),
            )),
        }
    }

    /// Turns resident routing off for the steps that follow.
    /// [`reset`](Self::reset) does it too.
    pub fn stop_resident_routing(&mut self) {
        if let (Some(resident), Some(pool)) = (self.resident.as_mut(), &self.read_ahead) {
            resident.stop(pool);
        }
    }

    /// What resident routing did in the last step; `None` while it is off.
    #[must_use]
    pub fn resident_token(&self) -> Option<ResidentToken> {
        self.resident
            .as_ref()
            .filter(|r| r.is_active())
            .map(Resident::token)
    }

    /// The experts in the slots of `layer` now, in ascending order.
    #[must_use]
    pub fn resident_experts(&self, layer: usize) -> Vec<u32> {
        let table = self.layers.get(layer).map(|l| &l.moe.table);
        let mut experts: Vec<u32> =
            table.map_or_else(Vec::new, |t| t.slot_of.keys().copied().collect());
        experts.sort_unstable();
        experts
    }

    /// Reads from the disk what the layers need of `tokens`, which come next:
    /// returns the embedding row of each, `copies` times, and leaves the rows
    /// of the n-gram layers with those. These are some KB each while the
    /// experts being read ahead are 1.77 MB each, and the step waits for
    /// them, so no read of an expert starts meanwhile.
    fn token_rows(&mut self, tokens: &[u32], copies: usize) -> Result<Vec<f32>, Qwen4Error> {
        let hold = self.read_ahead.as_ref().map(ReadAhead::hold);
        let source = self.source.as_ref();
        let (layers, embeddings) = (&mut self.layers, &mut self.embeddings);
        let mut rows = Vec::with_capacity(tokens.len() * copies * self.config.hidden);
        std::thread::scope(|scope| {
            let ngrams: Vec<_> = layers
                .iter_mut()
                .filter_map(|layer| layer.ple.as_mut())
                .map(|ple| scope.spawn(move || ple.prepare(tokens)))
                .collect();
            for &token in tokens {
                let row = embeddings.row(source, token)?;
                (0..copies).for_each(|_| rows.extend_from_slice(row));
            }
            for ngram in ngrams {
                ngram
                    .join()
                    .map_err(|_| Qwen4Error("a thread that read n-gram rows panicked".into()))??;
            }
            Ok::<(), Qwen4Error>(())
        })?;
        drop(hold);
        Ok(rows)
    }

    /// Returns and clears the count of cooperative-matrix `f16` overflows
    /// recovered during chunked prefill or advance.
    #[must_use]
    pub fn take_coop_overflows(&mut self) -> u64 {
        std::mem::take(&mut self.last_coop_overflows)
    }

    /// Starts a new sequence: clears the recurrent states, the n-gram history
    /// and the position. The KV caches need no clearing, since a position is
    /// read only after it is written.
    pub fn reset(&mut self, ctx: &WgpuContext) {
        for layer in &mut self.layers {
            if let Mixer::Linear(gdn) = &layer.mixer {
                gdn.reset(ctx);
            }
            if let Some(ple) = &mut layer.ple {
                ple.reset(ctx);
            }
        }
        self.wide = None;
        self.wide_span = None;
        self.stop_resident_routing();
        if let Some(resident) = self.resident.as_mut() {
            resident.forget();
        }
        if let Some(head) = self.mtp.as_mut() {
            head.forget();
        }
        self.pos = 0;
        self.last_coop_overflows = 0;
    }

    /// Runs one token and returns the logits of the next.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] for a token outside the vocabulary, for a
    /// sequence longer than [`positions`](Self::positions), or when a kernel
    /// or a weight read fails. After a failed kernel or read the state is
    /// unknown: call [`reset`](Self::reset).
    pub fn step(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        token: u32,
    ) -> Result<Vec<f32>, Qwen4Error> {
        self.step_inner(ctx, engine, token, true, None)
    }

    /// Runs one token for its state only: a prompt token before the last
    /// needs no logits, so the head (13 ms of 150 on an M2 Air) and the
    /// expert block of the last layer, which only the head reads, are left
    /// out.
    ///
    /// # Errors
    /// As [`step`](Self::step).
    pub fn advance(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        token: u32,
    ) -> Result<(), Qwen4Error> {
        self.step_inner(ctx, engine, token, false, None).map(|_| ())
    }

    /// [`step`](Self::step) that also hands the hyper-connection streams
    /// (`[1, streams * hidden]`) after every layer to `probe` with the layer
    /// number, for tests and diagnosis.
    ///
    /// # Errors
    /// As [`step`](Self::step).
    pub fn step_probe(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        token: u32,
        probe: &mut LayerProbe<'_>,
    ) -> Result<Vec<f32>, Qwen4Error> {
        self.step_inner(ctx, engine, token, true, Some(probe))
    }

    /// One token through the layers; without `head` the logits are empty.
    fn step_inner(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        token: u32,
        head: bool,
        probe: Option<&mut LayerProbe<'_>>,
    ) -> Result<Vec<f32>, Qwen4Error> {
        let vocab = self.config.vocab;
        self.no_open_pass()?;
        if token as usize >= vocab {
            return Err(Qwen4Error(format!(
                "token {token} is outside the vocabulary of {vocab}"
            )));
        }
        if self.pos >= self.positions {
            return Err(Qwen4Error(format!(
                "the sequence is full at {} tokens: build the model with more positions (--context)",
                self.positions
            )));
        }
        let logits = self.run_token(ctx, engine, token, head, probe);
        if logits.is_err() {
            self.forget_late_slots();
        }
        logits
    }

    /// After a pass that failed: empties the slots if resident routing is on.
    /// The table names an expert before its bytes are there, and now they may
    /// never come.
    fn forget_late_slots(&mut self) {
        if self.resident.as_ref().is_some_and(|r| r.is_active()) {
            for layer in &mut self.layers {
                layer.moe.table.fill(&[]);
            }
        }
    }

    /// Whether exact full routing on the device applies to layers whose experts
    /// are all resident in identity slot order.
    pub(super) fn exact_gpu_routing(&self) -> bool {
        self.skip_experts == 0.0
            && self.exact_top_k
            && self.resident.is_none()
            && self.trace.is_none()
    }

    /// Whether every layer has all its routed experts resident in identity order
    /// and exact full routing on the device is active and supported by `ctx`.
    pub(super) fn all_layers_gpu_routed(&self, ctx: &WgpuContext, engine: &ComputeEngine) -> bool {
        self.exact_gpu_routing()
            && self.layers.iter().all(|l| {
                l.moe
                    .can_route_on_gpu(ctx, engine, &self.config, self.route_k)
            })
    }

    /// [`step_inner`](Self::step_inner) for a token that fits.
    fn run_token(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        token: u32,
        head: bool,
        mut probe: Option<&mut LayerProbe<'_>>,
    ) -> Result<Vec<f32>, Qwen4Error> {
        let Qwen4Config {
            hidden,
            hc_streams: streams,
            ..
        } = self.config;
        let repeated = self.token_rows(&[token], streams)?;
        let mut x = Streams::new(vector(ctx, &repeated));
        let pos = self.pos;
        let top_k = self.config.top_k;
        let trace = self.trace.as_ref();
        let step_start = trace.map(|_| (Instant::now(), ctx.gpu_wait_time()));
        let mut tally = StepTally::default();
        let attn_shape = Qwen4AttnShape {
            heads: self.config.heads,
            kv_heads: self.config.kv_heads,
            head_dim: self.config.head_dim,
            rot_dim: self.config.rot_dim,
        };
        // The expert block of the last layer feeds only the head, the draft
        // head and the trace: the sequence state is complete after its mixer.
        let tail = head || self.mtp.is_some() || trace.is_some();
        let last_layer = self.layers.len().saturating_sub(1);
        let gpu_route = self.exact_gpu_routing();
        let mut resident = self.resident.as_mut();
        let options = resident.as_deref().and_then(Resident::active_options);
        let mut late = match (options, resident.as_deref_mut(), &self.read_ahead) {
            (Some(options), Some(resident), Some(pool)) => {
                resident.begin_token();
                let sizes = (self.config.experts, self.route_k);
                let gpu = OneStop::ready(&mut self.one_stop, ctx, &self.layers, sizes)?;
                let (cell, sizes) = (&mut self.late_buffers, (self.route_k, 1));
                let buffers = LateBuffers::ready(cell, ctx, &self.layers, sizes, &options)?;
                let pass = LatePass::new(pool, gpu, buffers, options, 1, self.late_stats);
                Some((gpu, pass))
            }
            _ => None,
        };
        let norm = self.config.norm_topk_prob;
        let routing = (self.route_k, norm, self.skip_experts);
        for l in 0..self.layers.len() {
            if let (Some((_, late)), Some(resident)) = (&mut late, resident.as_deref()) {
                late.before_layer((ctx, engine), resident, &mut self.layers, &x, &mut tally)?;
            }
            let layer = &mut self.layers[l];
            if let Some(ple) = &mut layer.ple {
                let settled = x.settled(ctx, engine)?;
                x = Streams::new(ple.apply(ctx, engine, settled, &[token])?);
            }
            let mixed = layer.attn_hc.mix_streams(ctx, engine, &mut x)?;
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
                    a.o.forward(ctx, engine, &out)
                }
            };
            if !tail && l == last_layer {
                break;
            }
            layer
                .attn_hc
                .combine_streams(ctx, engine, &mut x, &block, &mixed)?;

            let keep = late.as_ref().map(|(_, late)| late.keep(l));
            let mixed = layer
                .mlp_hc
                .mix_streams_keeping(ctx, engine, &mut x, keep)?;
            let moe_out = UnifiedTensor::empty(ctx, &[1, hidden]);
            if let (Some((gpu, late)), Some(resident)) = (&mut late, resident.as_deref()) {
                let input = &mixed.block_input;
                let routed = gpu.route(ctx, engine, &moe_block(layer, routing), (l, l), input)?;
                let router = [routed.logits.clone()];
                // The host learns what is missing while the experts run.
                late.routed(ctx, &router, resident, &mut self.layers, &mut tally)?;
                let moe = moe_block(&self.layers[l], routing);
                gpu.run_routed(ctx, engine, &moe, (l, l), (input, &moe_out), &routed)?;
            } else if gpu_route
                && self.layers[l]
                    .moe
                    .can_route_on_gpu(ctx, engine, &self.config, self.route_k)
            {
                let moe = &mut self.layers[l].moe;
                let block = MoeBlock {
                    router: &moe.router,
                    experts: &moe.experts,
                    shared: &moe.shared,
                    shared_gate: &moe.shared_gate,
                    top_k: self.route_k,
                    norm_topk_prob: norm,
                    skip_beta: 0.0,
                };
                engine
                    .moe_block_routed_rows(ctx, &block, &mixed.block_input, &moe_out)
                    .map_err(Qwen4Error)?;
                moe.table.hits += top_k as u64;
                moe.table.tick += 1;
            } else {
                let (done, ahead) = self.layers.split_at_mut(l + 1);
                let moe = &mut done[l].moe;
                let next = ahead.first().filter(|_| self.predict);
                // The router of the next layer on this layer's expert-block
                // input: queued now, read after the router of this layer has
                // run, when the GPU has finished it too.
                let guess_logits = match (&self.read_ahead, next) {
                    (Some(_), Some(next)) => Some(
                        engine
                            .moe_router_logits(ctx, &next.moe.router, &mixed.block_input)
                            .map_err(Qwen4Error)?,
                    ),
                    _ => None,
                };
                let block = MoeBlock {
                    router: &moe.router,
                    experts: &moe.experts,
                    shared: &moe.shared,
                    shared_gate: &moe.shared_gate,
                    top_k: self.route_k,
                    norm_topk_prob: norm,
                    skip_beta: self.skip_experts,
                };
                let guess = match (&guess_logits, next) {
                    (Some(logits), Some(next)) => Some(Guess {
                        logits,
                        table: &next.moe.table,
                        layer: l + 1,
                        top_k: self.route_k,
                        norm_topk_prob: norm,
                        skip_beta: self.skip_experts,
                    }),
                    _ => None,
                };
                let mut store = LayerStore {
                    table: &mut moe.table,
                    slots: &moe.experts,
                    source: self.source.as_ref(),
                    pool: self.read_ahead.as_ref(),
                    guess,
                    layer: l,
                    tally: &mut tally,
                    route: trace.map(|_| &mut self.route[l * top_k..(l + 1) * top_k]),
                    loads: Vec::new(),
                    guess_values: None,
                    resident: resident.as_deref_mut(),
                };
                engine
                    .moe_block_forward_streamed(
                        ctx,
                        &block,
                        &mixed.block_input,
                        &moe_out,
                        &mut store,
                    )
                    .map_err(Qwen4Error)?;
            }
            self.layer_tokens += 1;
            self.layers[l]
                .mlp_hc
                .combine_streams(ctx, engine, &mut x, &moe_out, &mixed)?;
            if let Some(probe) = &mut probe {
                probe(l, x.settled(ctx, engine)?);
            }
            if let (Some((_, late)), Some(resident)) = (&mut late, resident.as_deref()) {
                late.experts_done(ctx, resident, &mut self.layers, &mut tally)?;
            }
        }
        if let (Some((_, late)), Some(resident)) = (&mut late, resident.as_deref()) {
            late.after_layers((ctx, engine), resident, &mut self.layers, &x, &mut tally)?;
        }
        if self.mtp.is_some() {
            self.last_streams = Some(x.settled(ctx, engine)?.clone());
        }
        let mut parts: Vec<UnifiedTensor> = Vec::new();
        if head {
            let last = self.mixer_hc.mix_streams(ctx, engine, &mut x)?;
            // Every chunk of the head runs before one readback brings the
            // logits of all of them to the host.
            let chunks = self.head.iter();
            parts.extend(chunks.map(|(proj, _)| proj.forward(ctx, engine, &last.block_input)));
        }
        let mut routes = None;
        if let (Some((_, late)), Some(resident)) = (late, resident.as_deref_mut()) {
            let (judged, stats) = late.end(ctx, resident, &mut self.layers, &mut tally)?;
            routes = Some(judged);
            self.late_stats = stats;
            self.late_stats.tokens += 1;
        }
        let mut logits = Vec::new();
        if head {
            let parts: Vec<&UnifiedTensor> = parts.iter().collect();
            logits = pollster::block_on(UnifiedTensor::to_vec_joined(ctx, &parts))
                .map_err(|e| Qwen4Error(e.to_string()))?;
            reject_nan_logits(&logits)?;
        } else {
            // No readback ends this token, so its kernels are handed to the
            // GPU here and run while the host prepares the next one.
            ctx.flush();
        }
        if let (Some(routes), Some(resident)) = (routes, resident) {
            let ran = routes.len();
            resident.count(routes, &mut self.layers, &mut tally);
            if trace.is_some() {
                for (l, route) in self.route.chunks_exact_mut(top_k).take(ran).enumerate() {
                    trace_picks(route, resident.ran(l));
                }
            }
            resident.end_token();
        }
        if let (Some(trace), Some((started, gpu_wait))) = (trace, step_start) {
            trace.token(&TokenEvent {
                pos: u32::try_from(pos).unwrap_or(u32::MAX),
                token,
                hits: tally.hits,
                misses: tally.misses,
                prefetch: self
                    .predict
                    .then_some((tally.prefetch_issued, tally.prefetch_used)),
                draft: None,
                ssd_reads: tally.reads,
                ssd_bytes: tally.bytes,
                ssd_max_ns: tally.read_max_ns,
                wall_ns: elapsed_ns(started),
                ssd_ns: tally.read_ns,
                gpu_wait_ns: u64::try_from(ctx.gpu_wait_time().saturating_sub(gpu_wait).as_nanos())
                    .unwrap_or(u64::MAX),
                experts: &self.route,
            });
        }
        self.pos += 1;
        Ok(logits)
    }

    /// Runs `tokens` in order and returns the logits after the last: a
    /// prompt is a loop of decode steps, and only the last runs the head.
    ///
    /// # Errors
    /// As [`step`](Self::step), and when `tokens` is empty.
    pub fn prefill(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
    ) -> Result<Vec<f32>, Qwen4Error> {
        let (&last, before) = tokens
            .split_last()
            .ok_or_else(|| Qwen4Error("no tokens to run".to_string()))?;
        for &t in before {
            self.advance(ctx, engine, t)?;
        }
        self.step(ctx, engine, last)
    }

    /// Name of the tensor the head reads (`lm_head.weight`, or the embedding
    /// when the model ties them).
    #[must_use]
    pub fn head_tensor(&self) -> &'static str {
        self.head_name
    }
}

/// The q4 entry of a shared expert, laid out as a routed expert of the pack
/// (gate, up and down sections of 4-bit codes then scale words, each padded),
/// from its three matrices. `None` when the pack does not hold all three at
/// 4 bits, or when the group does not divide both sides, as in a small fixture:
/// the caller then keeps the values as f16.
///
/// # Errors
///
/// Returns an error when the matrices do not share one group or do not fit
/// their section, which would mean a pack this loader does not understand.
fn shared_q4_entry(
    mats: &[Q4Rows],
    hidden: usize,
    inter: usize,
    layer: &str,
) -> Result<Option<Vec<u8>>, Qwen4Error> {
    let [gate, up, down] = mats else {
        return Ok(None);
    };
    let group = gate.group;
    if group == 0 || !hidden.is_multiple_of(group) || !inter.is_multiple_of(group) {
        return Ok(None);
    }
    let section = ExpertEncoding::q4_section_bytes(hidden, inter, group);
    let mut entry = Vec::with_capacity(3 * section);
    for m in [gate, up, down] {
        if m.group != group || m.words.len() * 4 > section {
            return Err(Qwen4Error(format!(
                "the shared expert of {layer} has matrices that do not share one q4 layout"
            )));
        }
        let start = entry.len();
        entry.extend(m.words.iter().flat_map(|w| w.to_le_bytes()));
        entry.resize(start + section, 0);
    }
    Ok(Some(entry))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{shared_q4_entry, ExpertEncoding, Q4Rows, SlotTable};

    #[test]
    fn slots_load_misses_and_keep_hits() {
        let mut t = SlotTable::new(3);
        let (slots, loads) = t.place(&[5, 6]).unwrap();
        assert_eq!(loads.len(), 2);
        assert_ne!(slots[0], slots[1]);
        let (again, loads) = t.place(&[6, 5]).unwrap();
        assert!(loads.is_empty());
        assert_eq!(again, vec![slots[1], slots[0]]);
        assert_eq!((t.hits, t.misses), (2, 2));
    }

    #[test]
    fn the_least_recent_expert_goes_first_and_picks_are_safe() {
        let mut t = SlotTable::new(3);
        t.place(&[1, 2]).unwrap();
        t.place(&[3, 1]).unwrap(); // 3 takes the free slot
                                   // 2 is the least recent; 4 evicts it, and 1 (a pick) stays.
        let (slots, loads) = t.place(&[4, 1]).unwrap();
        assert_eq!(loads.len(), 1);
        assert!(!t.slot_of.contains_key(&2));
        assert!(t.slot_of.contains_key(&1) && t.slot_of.contains_key(&3));
        assert_eq!(slots[1] as usize, t.slot_of[&1]);
    }

    #[test]
    fn a_table_never_holds_more_than_its_slots_and_every_pick_gets_its_expert() {
        let slots = 5;
        let mut t = SlotTable::new(slots);
        // A fixed pseudo-random walk over 20 experts, 3 picks a token.
        let mut x: u32 = 12345;
        let mut next = || {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 16) % 20
        };
        for token in 1..=300u64 {
            let mut picks: Vec<u32> = Vec::new();
            while picks.len() < 3 {
                let e = next();
                if !picks.contains(&e) {
                    picks.push(e);
                }
            }
            let (placed, loads) = t.place(&picks).unwrap();
            let held = t.expert_of.iter().flatten().count();
            assert!(held <= slots);
            assert_eq!(t.slot_of.len(), held);
            for (i, &pick) in picks.iter().enumerate() {
                assert_eq!(t.expert_of[placed[i] as usize], Some(pick));
                assert_eq!(t.slot_of[&pick], placed[i] as usize);
            }
            for (slot, expert) in loads {
                assert_eq!(t.expert_of[slot], Some(expert));
            }
            assert_eq!(t.hits + t.misses, 3 * token);
        }
    }

    #[test]
    fn too_few_slots_for_one_token_is_an_error() {
        let mut t = SlotTable::new(2);
        t.place(&[1, 2]).unwrap();
        assert!(t.place(&[3, 4, 5]).is_err());
    }

    #[test]
    fn a_resized_slot_table_keeps_the_experts_used_last_and_counts_on() {
        let mut t = SlotTable::new(4);
        t.place(&[10, 11]).unwrap();
        t.place(&[12, 13]).unwrap();
        // 10 is a hit; 14 takes the slot of 11, the expert used longest ago.
        assert_eq!(t.place(&[10, 14]).unwrap(), (vec![0, 1], vec![(1, 14)]));
        assert_eq!(t.expert_of, vec![Some(10), Some(14), Some(12), Some(13)]);
        assert_eq!((t.hits, t.misses), (1, 5));

        // One slot fewer: 12 and 13 are as old as each other, the lower slot stays.
        let (three, keep) = t.resized(3);
        assert_eq!(keep, vec![0, 1, 2]);
        assert_eq!(three.expert_of, vec![Some(10), Some(14), Some(12)]);
        assert!(!three.slot_of.contains_key(&13));
        assert_eq!((three.hits, three.misses, three.tick), (1, 5, 3));

        // Half the slots, after 13 and 12 were used again: they move down to
        // slots 0 and 1 in the order of their old slots.
        t.place(&[13, 12]).unwrap();
        let (mut two, keep) = t.resized(2);
        assert_eq!(keep, vec![2, 3]);
        assert_eq!(two.expert_of, vec![Some(12), Some(13)]);
        assert_eq!((two.slot_of[&12], two.slot_of[&13]), (0, 1));
        assert_eq!((two.hits, two.misses), (3, 5));
        // The small table goes on: 13 is a hit, 10 has to be loaded again.
        assert_eq!(two.place(&[13, 10]).unwrap(), (vec![1, 0], vec![(0, 10)]));
        assert_eq!((two.hits, two.misses), (4, 6));

        // Two slots more: every expert keeps its slot, and the next miss
        // takes an empty slot, so nothing is thrown out.
        let (mut six, keep) = t.resized(6);
        assert_eq!(keep, vec![0, 1, 2, 3]);
        assert_eq!(
            six.expert_of,
            vec![Some(10), Some(14), Some(12), Some(13), None, None]
        );
        assert_eq!(six.place(&[20, 10]).unwrap(), (vec![4, 0], vec![(4, 20)]));
        assert_eq!((six.hits, six.misses), (4, 6));

        // A table with empty slots keeps its experts when the empty ones go.
        let mut sparse = SlotTable::new(4);
        sparse.place(&[7, 8]).unwrap();
        let (small, keep) = sparse.resized(3);
        assert_eq!(keep, vec![0, 1]);
        assert_eq!(small.expert_of, vec![Some(7), Some(8), None]);
    }

    #[test]
    fn a_shared_expert_entry_has_padded_sections_and_falls_back_when_the_group_does_not_fit() {
        // 64 x 64 weights at group 64: 512 code words and 64 scale words.
        let mat = |fill: u32| Q4Rows {
            words: vec![fill; 512 + 64],
            rows: 64,
            cols: 64,
            group: 64,
        };
        let mats = [mat(1), mat(2), mat(3)];
        let entry = shared_q4_entry(&mats, 64, 64, "l").unwrap().unwrap();
        let section = ExpertEncoding::q4_section_bytes(64, 64, 64);
        assert_eq!(section, 2304);
        assert_eq!(entry.len(), 3 * section);
        for (i, fill) in [1u32, 2, 3].into_iter().enumerate() {
            let at = i * section;
            assert_eq!(entry[at..at + 4], fill.to_le_bytes());
            assert_eq!(entry[at + 576 * 4 - 4..at + 576 * 4], fill.to_le_bytes());
            assert!(entry[at + 576 * 4..at + section].iter().all(|&b| b == 0));
        }
        // A group of 64 does not divide an inter of 16: no entry.
        assert!(shared_q4_entry(&mats, 64, 16, "l").unwrap().is_none());
        // Two matrices only (a pack that is not q4): no entry.
        assert!(shared_q4_entry(&mats[..2], 64, 64, "l").unwrap().is_none());
        // Matrices of two groups are refused.
        let mut odd = mats.to_vec();
        odd[2].group = 32;
        assert!(shared_q4_entry(&odd, 64, 64, "l").is_err());
    }

    #[test]
    fn reject_nan_logits_accepts_finite_and_refuses_nan() {
        assert!(super::reject_nan_logits(&[-1.5, 0.0, 4.25]).is_ok());
        assert!(super::reject_nan_logits(&[1.0, f32::NAN, 2.0]).is_err());
    }
}
