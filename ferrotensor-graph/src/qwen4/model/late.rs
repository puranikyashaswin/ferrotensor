//! Missing experts that arrive late, inside the same pass. The experts in
//! slots run at once. The heaviest of the others are read while the layers
//! after them run, computed on the input that their own layer had, and added
//! to the streams a few layers further on. Delaying part of the experts is the
//! idea of `KTransformers` (SOSP 2025).
//!
//! What layer `l` missed is added before layer `l + 1 + late_delay`, or after
//! the last layer, and the pass waits for the reads there: the order never
//! depends on the disk, so neither does the output. An expert that came late
//! and is worth it gets a slot for the next token. Its layer has routed by
//! then, so this token never sees it.
//!
//! A pass of several rows reads one set of experts for all of them, chosen by
//! what each is worth over the rows ([`ROW_CHANCES`]), and adds each to every
//! row that wanted it. Only the first row, which always stays, decides which
//! of them get a slot.
//!
//! The router of a layer goes to the GPU before the experts of the layer, so
//! that the host knows what is missing while they run. The reads of a layer
//! begin as soon as its routes are there, also behind those of the layer
//! before.
//!
//! The host records the products of late experts while the reads that they
//! need are under way, and holds them back until they are there: from the last
//! read to the submission nothing is left to record. A read goes into the
//! memory that the GPU takes the expert from: a place that the layers take in
//! turn, from where the GPU copies an expert that stays to its slot.

use super::super::hyper::{Streams, COMBINE_SCALE};
use super::super::read_ahead::{Key, Landed, ReadAhead, Target};
use super::super::Qwen4Error;
use super::one_stop::{layer_routes, OneStop};
use super::resident::{choose_late, Judged, Late, Resident, ResidentOptions};
use super::wide::WIDE_ROWS;
use super::{elapsed_ns, Layer, Qwen4Model, StepTally};
use ferrotensor_backend::{
    ComputeEngine, ExpertSlots, HeldWork, HyperKeep, LateExpert, LateInputs, PendingRoutes,
    UnifiedTensor, WgpuContext, LATE_ENTRIES_MAX, LATE_PLACES_MAX, MAX_UPLOADS_AHEAD,
};
use ferrotensor_loader::nocache::StagingBuf;
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

/// How often row `r` of a pass is kept, which says how much its missing
/// experts are worth. Measured with drafts on code; those of the rows after
/// the fourth were not and follow it.
const ROW_CHANCES: [f32; WIDE_ROWS] = [1.0, 0.9, 0.75, 0.5, 0.4, 0.3, 0.2, 0.15];

/// What the late experts did and cost, summed over the tokens; see
/// [`ResidentOptions::late`](super::ResidentOptions::late).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LateStats {
    /// Tokens that ran with late experts on and stayed.
    pub tokens: u32,
    /// The passes they ran in.
    pub passes: u32,
    /// Experts read and added late.
    pub reads: u32,
    /// Those that got a slot for the tokens after.
    pub kept: u32,
    /// Those that went through a buffer of the host, because the GPU's memory
    /// could not be read into.
    pub copied: u32,
    /// The wait for the routers.
    pub route_wait: Duration,
    /// The wait for the reads, with the copies to the GPU.
    pub read_wait: Duration,
    /// After the last layer: the late experts of the last layers, without the
    /// recording of the head. The GPU has only those to do meanwhile.
    pub tail: Duration,
    /// Waits for the reads of a layer: those that began with reads missing.
    pub waits: u32,
    /// Reads missing for the layer when such a wait began.
    pub open_at_wait: u32,
    /// Reads of later layers that were queued or running then.
    pub next_at_wait: u32,
    /// Waits in which the reads of a later layer began.
    pub waits_with_next: u32,
    /// Encoding of the held work, a part of `read_wait`.
    pub seal: Duration,
    /// Time with at least one read running.
    pub disk: Duration,
    /// Time with at least two reads running.
    pub disk_two: Duration,
}

/// How often the wait for the reads of a layer looks for the routes of the next.
const ROUTE_POLL: Duration = Duration::from_micros(50);

/// What late experts need on the GPU, kept from one token to the next.
pub(super) struct LateBuffers {
    /// Where the experts wait for their product, in [`sets`](place_sets) of
    /// `set` places.
    places: ExpertSlots,
    /// As many as one layer can ask for.
    set: usize,
    /// The input of every expert block of the pass: the rows of the first
    /// layer, then those of the next.
    inputs: UnifiedTensor,
    /// The coefficients of its combines, the same way.
    coefs: UnifiedTensor,
}

/// How many layers have their late experts on the GPU at once. The routes that
/// a layer is added for are of the submission that carries the product of the
/// layer this many before it, so the places of that one are free again.
fn place_sets(options: &ResidentOptions) -> usize {
    options.late_delay + 1
}

impl LateBuffers {
    /// The buffers in `cell`, made or made again when they do not fit the
    /// experts of `layers`: with as many places as the layers of a pass of
    /// `rows` can ask for at once.
    pub(super) fn ready<'a>(
        cell: &'a mut Option<Self>,
        ctx: &WgpuContext,
        layers: &[Layer],
        (top_k, rows): (usize, usize),
        options: &ResidentOptions,
    ) -> Result<&'a Self, Qwen4Error> {
        let (experts, streams) = match layers.first() {
            Some(layer) => (&layer.moe.experts, layer.mlp_hc.streams()),
            None => return Err(Qwen4Error("a model without layers".to_string())),
        };
        let set = options.late.min(top_k * rows);
        let kept = layers.len() * rows;
        let (hidden, inter) = (experts.hidden(), experts.inter());
        let fits = |held: &Self| {
            held.set >= set
                && held.places.slots() >= held.set * place_sets(options)
                && held.places.encoding() == experts.encoding()
                && (held.places.hidden(), held.places.inter()) == (hidden, inter)
                && held.coefs.shape.first().is_some_and(|&held| held >= kept)
        };
        let fresh = match cell.take().filter(fits) {
            Some(held) => held,
            None => {
                let places = ExpertSlots::with_encoding(
                    ctx,
                    set * place_sets(options),
                    hidden,
                    inter,
                    experts.encoding(),
                )
                .map_err(Qwen4Error)?;
                // Without memory that the host can write, each of them is an
                // upload ahead of the held work.
                if set > MAX_UPLOADS_AHEAD && places.slot_memory(0).is_none() {
                    return Err(Qwen4Error(format!(
                        "{set} late experts in one layer, but this GPU takes {MAX_UPLOADS_AHEAD}"
                    )));
                }
                Self {
                    places,
                    set,
                    inputs: UnifiedTensor::zeros(ctx, &[kept, hidden]),
                    coefs: UnifiedTensor::zeros(ctx, &[kept, streams]),
                }
            }
        };
        Ok(cell.insert(fresh))
    }

    /// The first place of layer `l`.
    fn first_place(&self, l: usize, options: &ResidentOptions) -> usize {
        l % place_sets(options) * self.set
    }
}

/// A pass with late experts.
pub(super) struct LatePass<'a> {
    pool: &'a ReadAhead,
    gpu: &'a OneStop,
    buffers: &'a LateBuffers,
    options: ResidentOptions,
    /// The tokens of the pass.
    rows: usize,
    /// The expert blocks so far.
    ran: usize,
    /// What the routers wanted so far: the rows of the first layer, then those
    /// of the next.
    routed: Vec<Judged>,
    /// The layers whose routes are on their way, oldest first.
    routes: VecDeque<(usize, PendingRoutes)>,
    /// The layers before them whose reads have begun and whose late experts
    /// are not added yet, oldest first.
    chosen: VecDeque<Chosen<'a>>,
    /// The late experts that the recorded work waits for.
    loads: Option<Loads<'a>>,
    /// Bytes read for late experts.
    read_bytes: u64,
    /// [`ReadAhead::busy`] when the pass began.
    disk: [Duration; 2],
    stats: LateStats,
}

/// Late experts on their way.
struct Reads<'a> {
    pool: &'a ReadAhead,
    /// The place of each.
    places: HashMap<Key, usize>,
    /// The experts to come.
    open: Vec<Key>,
}

impl Drop for Reads<'_> {
    fn drop(&mut self) {
        // After an error reads may be under way that fill what the work reads,
        // and the end of the hold would wait for them.
        drain(self.pool, std::mem::take(&mut self.open));
    }
}

/// The late experts of a layer whose products are not recorded yet.
struct Chosen<'a> {
    reads: Reads<'a>,
    products: Vec<LateExpert>,
    /// The experts that stay: the place, and the layer with the slot.
    copies: Vec<(usize, (usize, usize))>,
}

/// Reads whose experts the held work uses.
struct Loads<'a> {
    // Before the hold, which waits for the reads when it is dropped.
    reads: Reads<'a>,
    /// Keeps that work from the GPU until every read has landed.
    _held: HeldWork<'a>,
}

/// Waits for the reads of `open` and drops what they gave.
fn drain(pool: &ReadAhead, mut open: Vec<Key>) {
    while !open.is_empty() {
        match pool.wait_any(&open) {
            Ok(landed) => open.retain(|k| *k != landed.key),
            Err(e) => {
                log::warn!("late reads were left: {e}");
                return;
            }
        }
    }
}

/// Starts `reads` in this order, ahead of the queue but behind the reads of
/// `behind`, each into the place that is given with it or, where its memory
/// cannot be written directly, into a buffer of the pool.
fn start(pool: &ReadAhead, places: &ExpertSlots, reads: &[(Key, usize)], behind: &[Key]) {
    let mut direct: Vec<(Key, Box<dyn Target>)> = Vec::new();
    let mut staged = Vec::new();
    for &(key, place) in reads {
        match places.slot_memory(place) {
            Some(memory) if !pool.holds(key) => direct.push((key, Box::new(memory))),
            _ => staged.push(key),
        }
    }
    if direct.is_empty() && staged.is_empty() {
        return;
    }
    // Each goes to the front of the queue, so the last is read first.
    for &key in staged.iter().rev() {
        pool.issue_first(key);
    }
    pool.issue_into(direct, behind);
    pool.burst(true);
}

impl<'a> LatePass<'a> {
    pub(super) fn new(
        pool: &'a ReadAhead,
        gpu: &'a OneStop,
        buffers: &'a LateBuffers,
        options: ResidentOptions,
        rows: usize,
        stats: LateStats,
    ) -> Self {
        Self {
            pool,
            gpu,
            buffers,
            options,
            rows,
            ran: 0,
            routed: Vec::new(),
            routes: VecDeque::new(),
            chosen: VecDeque::new(),
            loads: None,
            read_bytes: 0,
            disk: pool.busy(),
            stats,
        }
    }

    /// Where the mix in front of the expert block of layer `l` leaves what the
    /// late experts of that layer need.
    pub(super) fn keep(&self, l: usize) -> HyperKeep<'a> {
        HyperKeep {
            block_input: &self.buffers.inputs,
            coef: &self.buffers.coefs,
            first_row: l * self.rows,
        }
    }

    /// Before layer `l` is recorded: adds what the layer that is due missed.
    pub(super) fn before_layer(
        &mut self,
        (ctx, engine): (&'a WgpuContext, &ComputeEngine),
        resident: &Resident,
        layers: &mut [Layer],
        x: &Streams,
        tally: &mut StepTally,
    ) -> Result<(), Qwen4Error> {
        while self.routes.len() + self.chosen.len() > self.options.late_delay {
            self.add_oldest((ctx, engine), resident, layers, x, tally)?;
        }
        Ok(())
    }

    /// Between the routers of a layer, with these logits, one tensor per row,
    /// and its experts: hands the work so far to the GPU, with the copy of the
    /// routes.
    pub(super) fn routed(
        &mut self,
        ctx: &WgpuContext,
        routers: &[UnifiedTensor],
        resident: &Resident,
        layers: &mut [Layer],
        tally: &mut StepTally,
    ) -> Result<(), Qwen4Error> {
        // What waited for its late experts goes with the copy of the routes.
        self.let_go(ctx, resident, layers, tally)?;
        let l = self.ran;
        self.ran += 1;
        let entries = l * self.rows..self.ran * self.rows;
        let routes = self.gpu.start_routes(ctx, entries, routers)?;
        self.routes.push_back((l, routes));
        Ok(())
    }

    /// After the experts of a layer, whose routers [`routed`](Self::routed)
    /// had.
    pub(super) fn experts_done(
        &mut self,
        ctx: &WgpuContext,
        resident: &Resident,
        layers: &mut [Layer],
        tally: &mut StepTally,
    ) -> Result<(), Qwen4Error> {
        // The GPU has only the routers before these experts.
        ctx.flush();
        self.choose_ready(ctx, resident, layers, tally)
    }

    /// After the last layer: adds what is still to come. The experts of the last
    /// one may be on their way still, so that what follows the layers can be
    /// recorded before [`end`](Self::end).
    pub(super) fn after_layers(
        &mut self,
        (ctx, engine): (&'a WgpuContext, &ComputeEngine),
        resident: &Resident,
        layers: &mut [Layer],
        x: &Streams,
        tally: &mut StepTally,
    ) -> Result<(), Qwen4Error> {
        let started = Instant::now();
        if self.let_go(ctx, resident, layers, tally)? {
            ctx.flush();
        }
        while !(self.routes.is_empty() && self.chosen.is_empty()) {
            self.add_oldest((ctx, engine), resident, layers, x, tally)?;
        }
        self.stats.tail += started.elapsed();
        Ok(())
    }

    /// Waits for the last late experts and lets the work go that needs them;
    /// the next submission carries it. Returns what the routers wanted, the rows
    /// of the first layer, then those of the next, and the counters.
    pub(super) fn end(
        mut self,
        ctx: &WgpuContext,
        resident: &mut Resident,
        layers: &mut [Layer],
        tally: &mut StepTally,
    ) -> Result<(Vec<Judged>, LateStats), Qwen4Error> {
        let started = Instant::now();
        if self.let_go(ctx, resident, layers, tally)? {
            ctx.flush();
        }
        resident.late_read(std::mem::take(&mut self.read_bytes));
        self.stats.passes += 1;
        self.stats.tail += started.elapsed();
        let [one, two] = self.pool.busy();
        self.stats.disk += one.saturating_sub(self.disk[0]);
        self.stats.disk_two += two.saturating_sub(self.disk[1]);
        Ok((std::mem::take(&mut self.routed), self.stats))
    }

    /// Whether the oldest routes are there.
    fn is_next_ready(&self, ctx: &WgpuContext) -> Result<bool, Qwen4Error> {
        match self.routes.front() {
            Some((_, routes)) => routes.is_ready(ctx).map_err(Qwen4Error),
            None => Ok(false),
        }
    }

    /// Starts the reads of the layers whose routes are there.
    fn choose_ready(
        &mut self,
        ctx: &WgpuContext,
        resident: &Resident,
        layers: &mut [Layer],
        tally: &mut StepTally,
    ) -> Result<(), Qwen4Error> {
        self.take_landed(ctx, tally)?;
        while self.is_next_ready(ctx)? {
            self.choose(ctx, resident, layers)?;
        }
        Ok(())
    }

    /// Waits for the oldest routes and starts the reads of the heaviest
    /// experts that the layer missed. The layers come here in their order,
    /// and nothing that is decided here follows from when.
    fn choose(
        &mut self,
        ctx: &WgpuContext,
        resident: &Resident,
        layers: &mut [Layer],
    ) -> Result<(), Qwen4Error> {
        let Some((l, routes)) = self.routes.pop_front() else {
            return Ok(());
        };
        let started = Instant::now();
        let (wanted, logits) = routes.finish(ctx).map_err(Qwen4Error)?;
        self.stats.route_wait += started.elapsed();
        let routes = layer_routes(wanted, &logits);
        let mut routes = Resident::judge(l, routes, layers)?;
        let chances = ROW_CHANCES.get(..self.rows).unwrap_or(&ROW_CHANCES);
        let late = choose_late(&routes, chances, &self.options);
        let kept = match routes.first() {
            Some(route) => resident.keep_late(layers, route, &late),
            None => HashMap::new(),
        };
        let place = self.buffers.first_place(l, &self.options);
        let products = self.entries((l, place), &late, &mut routes)?;
        self.routed.append(&mut routes);
        self.stats.kept += u32::try_from(kept.len()).unwrap_or(u32::MAX);
        self.stats.reads += u32::try_from(late.len()).unwrap_or(u32::MAX);
        self.read_bytes += (late.len() * self.pool.entry_bytes()) as u64;

        // The order of the pack, which is the one the SSD reads best.
        let mut reads: Vec<(Key, usize)> = late.iter().map(|late| late.key).zip(place..).collect();
        reads.sort_unstable();
        let copy = |&(key, place): &(Key, usize)| Some((place, (key.0, *kept.get(&key)?)));
        let copies = reads.iter().filter_map(copy).collect();
        // Behind the reads that the layers before wait for.
        let before = self.loads.iter().map(|loads| &loads.reads);
        let before = before.chain(self.chosen.iter().map(|chosen| &chosen.reads));
        let behind: Vec<Key> = before.flat_map(|r| r.open.iter().copied()).collect();
        start(self.pool, &self.buffers.places, &reads, &behind);
        self.chosen.push_back(Chosen {
            reads: Reads {
                pool: self.pool,
                open: reads.iter().map(|&(key, _)| key).collect(),
                places: reads.into_iter().collect(),
            },
            products,
            copies,
        });
        Ok(())
    }

    /// The products of the experts `late` of layer `l`, in the places from
    /// `place` on, for every row that wanted them. Their shares are added to
    /// `routes`, what the rows wanted.
    fn entries(
        &self,
        (l, place): (usize, usize),
        late: &[Late],
        routes: &mut [Judged],
    ) -> Result<Vec<LateExpert>, Qwen4Error> {
        let mut entries = Vec::with_capacity(late.len() * self.rows);
        for (place, Late { rows, .. }) in (place..).zip(late) {
            for &(row, weight) in rows {
                let route = routes.get_mut(row);
                let route = route.ok_or_else(|| {
                    Qwen4Error(format!("a late expert of layer {l} for row {row}"))
                })?;
                route.late_share += f64::from(weight / route.total());
                let at = l * self.rows + row;
                entries.push(LateExpert {
                    x_row: at,
                    place: Some(place as u32),
                    weight,
                    coef_row: at,
                    target: row,
                });
            }
        }
        Ok(entries)
    }

    /// Records the late experts of the oldest layer on the streams. That and
    /// what is recorded after it is held until they are there.
    fn add_oldest(
        &mut self,
        (ctx, engine): (&'a WgpuContext, &ComputeEngine),
        resident: &Resident,
        layers: &mut [Layer],
        x: &Streams,
        tally: &mut StepTally,
    ) -> Result<(), Qwen4Error> {
        // One hold at a time: the layer before has to be submitted, which the
        // hold does.
        self.let_go(ctx, resident, layers, tally)?;
        if self.chosen.is_empty() {
            self.choose(ctx, resident, layers)?;
        }
        let Some(chosen) = self.chosen.pop_front() else {
            return Ok(());
        };
        let Chosen {
            reads,
            products,
            copies,
        } = chosen;
        if products.is_empty() {
            return Ok(());
        }
        self.loads = Some(Loads {
            reads,
            _held: ctx.hold().map_err(Qwen4Error)?,
        });
        let inputs = LateInputs {
            places: &self.buffers.places,
            x: &self.buffers.inputs,
            coef: &self.buffers.coefs,
            scale: COMBINE_SCALE,
        };
        for entries in calls(&products) {
            engine
                .moe_late_experts(ctx, &inputs, entries, x.unsettled())
                .map_err(Qwen4Error)?;
        }
        // The layer itself may still run on the slots, so an expert that stays
        // is read into a place and gets its slot behind that.
        for (place, (l, slot)) in copies {
            let slots = layers.get(l).map(|layer| &layer.moe.experts);
            let slots = slots.ok_or_else(|| Qwen4Error(format!("a late expert of layer {l}")))?;
            slots
                .copy_slot(ctx, slot, (&self.buffers.places, place))
                .map_err(Qwen4Error)?;
        }
        self.take_landed(ctx, tally)
    }

    /// Counts a read that has landed. Returns its bytes when they are not in
    /// the memory of the GPU yet.
    fn count(
        &mut self,
        landed: Landed,
        tally: &mut StepTally,
    ) -> Result<Option<StagingBuf>, Qwen4Error> {
        let read_ns = u32::try_from(landed.read_ns).unwrap_or(u32::MAX);
        tally.read_max_ns = tally.read_max_ns.max(read_ns);
        let entry = landed.result.map_err(Qwen4Error)?;
        tally.reads += 1;
        tally.bytes += self.pool.entry_bytes() as u64;
        self.stats.copied += u32::from(entry.is_some());
        Ok(entry)
    }

    /// Waits until every expert is there that the held work needs, and lets it
    /// go; the next submission carries it. `false` when nothing was held.
    /// Meanwhile the reads of the layers behind it start.
    fn let_go(
        &mut self,
        ctx: &WgpuContext,
        resident: &Resident,
        layers: &mut [Layer],
        tally: &mut StepTally,
    ) -> Result<bool, Qwen4Error> {
        if self.loads.is_none() {
            return Ok(false);
        }
        let started = Instant::now();
        let mut is_sealed = false;
        let later = |chosen: &VecDeque<Chosen<'_>>| -> usize {
            chosen.iter().map(|c| c.reads.open.len()).sum()
        };
        let mut layers_chosen = self.chosen.len();
        loop {
            self.choose_ready(ctx, resident, layers, tally)?;
            let limit = if self.routes.is_empty() {
                Duration::MAX
            } else {
                ROUTE_POLL
            };
            let is_open = |loads: &mut Loads<'_>| !loads.reads.open.is_empty();
            let Some(mut loads) = self.loads.take_if(is_open) else {
                break;
            };
            if !std::mem::replace(&mut is_sealed, true) {
                self.stats.waits += 1;
                let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
                self.stats.open_at_wait += count(loads.reads.open.len());
                self.stats.next_at_wait += count(later(&self.chosen));
                layers_chosen = self.chosen.len();
                // The time to encode the held work goes into the wait.
                let sealing = Instant::now();
                ctx.seal();
                self.stats.seal += sealing.elapsed();
            }
            let waited = Instant::now();
            let landed = self.pool.wait_any_for(&loads.reads.open, limit)?;
            tally.read_ns += elapsed_ns(waited);
            if let Some(landed) = landed {
                self.place(ctx, &mut loads, landed, tally)?;
            }
            self.loads = Some(loads);
        }
        if is_sealed && self.chosen.len() > layers_chosen {
            self.stats.waits_with_next += 1;
        }
        // Dropping it ends the hold.
        self.loads = None;
        if self.chosen.iter().all(|c| c.reads.open.is_empty()) {
            self.pool.burst(false);
        }
        self.stats.read_wait += started.elapsed();
        Ok(true)
    }

    /// Takes in the experts that have landed, without waiting for the others.
    fn take_landed(&mut self, ctx: &WgpuContext, tally: &mut StepTally) -> Result<(), Qwen4Error> {
        let Some(mut loads) = self.loads.take() else {
            return Ok(());
        };
        while let Some(landed) = self.pool.take_any(&loads.reads.open) {
            self.place(ctx, &mut loads, landed, tally)?;
        }
        self.loads = Some(loads);
        Ok(())
    }

    /// Counts an expert that has landed, and copies it to its place in front
    /// of the held work when its read could not go there.
    fn place(
        &mut self,
        ctx: &WgpuContext,
        loads: &mut Loads<'_>,
        landed: Landed,
        tally: &mut StepTally,
    ) -> Result<(), Qwen4Error> {
        let key = landed.key;
        let Reads { places, open, .. } = &mut loads.reads;
        open.retain(|k| *k != key);
        if let Some(entry) = self.count(landed, tally)? {
            let &place = places.get(&key).ok_or_else(|| no_place(key))?;
            let target = (&self.buffers.places, place);
            ExpertSlots::write_ahead(ctx, &[target], entry.entry()).map_err(Qwen4Error)?;
            self.pool.recycle(entry);
        }
        Ok(())
    }
}

/// Splits `entries`, those of one place together, into calls that keep the
/// limits of [`ComputeEngine::moe_late_experts`].
fn calls(entries: &[LateExpert]) -> Vec<&[LateExpert]> {
    let mut calls = Vec::new();
    let (mut start, mut at, mut places) = (0, 0, 0);
    for expert in entries.chunk_by(|a, b| a.place == b.place) {
        if places == LATE_PLACES_MAX || at + expert.len() - start > LATE_ENTRIES_MAX {
            calls.push(&entries[start..at]);
            (start, places) = (at, 0);
        }
        at += expert.len();
        places += 1;
    }
    if start < at {
        calls.push(&entries[start..at]);
    }
    calls
}

impl Drop for LatePass<'_> {
    fn drop(&mut self) {
        // A pass that failed may have left the readers at their full number.
        self.pool.burst(false);
    }
}

fn no_place((layer, expert): Key) -> Qwen4Error {
    Qwen4Error(format!("expert {expert} of layer {layer} has no place"))
}

impl Qwen4Model {
    /// What the late experts did since
    /// [`start_resident_routing`](Self::start_resident_routing).
    #[must_use]
    pub fn late_stats(&self) -> LateStats {
        self.late_stats
    }
}

#[cfg(test)]
mod tests {
    use super::super::resident::Late;
    use super::*;
    use ferrotensor_backend::MoeRouting;

    #[test]
    fn a_call_keeps_both_limits_and_no_expert_is_split() {
        let entries = |experts: usize, rows: usize| -> Vec<LateExpert> {
            let of = |i: usize| LateExpert {
                x_row: i % rows,
                place: Some((i / rows) as u32),
                weight: 1.0,
                coef_row: i % rows,
                target: i % rows,
            };
            (0..experts * rows).map(of).collect()
        };
        for (experts, rows, want) in [
            (0, 1, vec![]),
            (16, 1, vec![16]),
            (17, 1, vec![16, 1]),
            (17, 4, vec![64, 4]),
            (11, 7, vec![63, 14]),
            (20, 3, vec![48, 12]),
        ] {
            let all = entries(experts, rows);
            let split = calls(&all);
            assert_eq!(split.iter().map(|c| c.len()).collect::<Vec<_>>(), want);
            assert_eq!(split.concat(), all);
        }
    }

    fn judged(layer: usize, wanted: &[(u32, f32)], held: &[u32]) -> Judged {
        let missing = (0..wanted.len()).filter(|&i| !held.contains(&wanted[i].0));
        Judged::of(
            layer,
            MoeRouting {
                experts: wanted.iter().map(|w| w.0).collect(),
                weights: wanted.iter().map(|w| w.1).collect(),
            },
            missing.collect(),
        )
    }

    #[test]
    fn the_rows_choose_by_what_an_expert_is_worth_over_them() {
        let options = |late, late_floor| ResidentOptions {
            late,
            late_floor,
            ..ResidentOptions::default()
        };
        // Expert 1 is the heaviest of the sure row. Expert 2 is lighter in it,
        // and worth more with the second row: 0.09 + 0.5 * 0.36 > 0.25.
        let routes = [
            judged(3, &[(1, 0.5), (2, 0.3), (7, 0.2)], &[7]),
            judged(3, &[(2, 0.6), (4, 0.4)], &[]),
        ];
        let keys = |chances: &[f32], options| -> Vec<u32> {
            let late = choose_late(&routes, chances, &options);
            late.iter().map(|late| late.key.1).collect()
        };
        assert_eq!(keys(&[1.0, 0.5], options(9, 0.0)), [2, 1, 4]);
        assert_eq!(keys(&[1.0, 0.0], options(2, 0.0)), [1, 2]);
        assert_eq!(keys(&[1.0, 0.5], options(1, 0.0)), [2]);
        // Expert 4 is worth 0.08.
        assert_eq!(keys(&[1.0, 0.5], options(9, 0.28)), [2, 1, 4]);
        assert_eq!(keys(&[1.0, 0.5], options(9, 0.29)), [2, 1]);
        let first = choose_late(&routes, &[1.0, 0.5], &options(1, 0.0));
        let want = Late {
            key: (3, 2),
            rows: vec![(0, 0.3), (1, 0.6)],
        };
        assert_eq!(first, [want]);
    }
}
