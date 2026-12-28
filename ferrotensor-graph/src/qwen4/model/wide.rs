//! A pass of several rows with GPU routing (either resident routing or exact
//! all-resident routing), and its undo: the last accepted token and the drafts
//! after it go through the layers together, and the rows that turn out wrong
//! are taken back.
//!
//! Every operator of a layer is one function here over `[rows, width]`
//! tensors. With 2 to 4 rows the projections of the mixers and the head read
//! their weights once for all rows, in kernels that round their input to 11
//! bits ([`ComputeEngine::q4_lane_rows`]); everything else, and every operator
//! of a pass of more rows, runs the one-row kernels row by row, so there a row
//! has the values of a decode step.
//!
//! The missing experts come late, inside the pass; see late.rs. The rows are
//! independent there too, but which experts are read follows from what all of
//! them want.

use super::super::delta_net::GatedDeltaNet;
use super::super::hyper::Streams;
use super::super::ngram::NgramPle;
use super::super::{vector, Qwen4Error};
use super::late::{LateBuffers, LatePass};
use super::one_stop::OneStop;
use super::resident::{Judged, Resident};
use super::{
    attention_block_noting, elapsed_ns, row_of, trace_picks, AttnLayer, IndexLayer, Layer, Mixer,
    Qwen4Model, StepTally, TokenEvent,
};
use ferrotensor_backend::{
    ComputeEngine, CopyRange, MoeBlock, Qwen4AttnShape, RoutedBlock, UnifiedTensor, WgpuContext,
};
use std::time::{Duration, Instant};

/// The most rows of a [`Qwen4Model::wide_step`]. The waiting updates of a
/// Gated DeltaNet layer hold this many tokens, and only a waiting update can
/// be undone.
pub const WIDE_ROWS: usize = 8;

fn values_of(t: &UnifiedTensor) -> usize {
    t.shape.iter().product()
}

/// The rows of a state that shifts or fills by one row per token, side by side
/// for a whole pass: the state before it, then the new row of every token but
/// the last, which no undo needs. The state after any of those tokens is a run
/// of these rows.
struct Carried {
    all: UnifiedTensor,
    width: usize,
    /// Where the row of the first token of the pass lies.
    first_new: usize,
    rows: usize,
}

impl Carried {
    /// The copy of the state before the pass, which has to run before the first
    /// token.
    fn save<'a>(&'a self, state: &'a UnifiedTensor) -> CopyRange<'a> {
        CopyRange {
            from: state,
            from_at: 0,
            to: &self.all,
            to_at: 0,
            values: values_of(state),
        }
    }

    /// Keeps row `from` of `state`, which token `r` of the pass has written.
    fn push(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        state: &UnifiedTensor,
        from: usize,
        r: usize,
    ) {
        if r + 1 == self.rows {
            return;
        }
        let row = CopyRange {
            from: state,
            from_at: from * self.width,
            to: &self.all,
            to_at: (self.first_new + r) * self.width,
            values: self.width,
        };
        engine.copy_ranges(ctx, &[row]);
    }

    /// Keeps the rows of all tokens of the pass, `[rows, width]`, in one go.
    fn push_all(&self, ctx: &WgpuContext, engine: &ComputeEngine, all: &UnifiedTensor) {
        if self.rows < 2 {
            return;
        }
        let rows = CopyRange {
            from: all,
            from_at: 0,
            to: &self.all,
            to_at: self.first_new * self.width,
            values: (self.rows - 1) * self.width,
        };
        engine.copy_ranges(ctx, &[rows]);
    }

    /// The copy that fills `state` with the rows from `first` on.
    fn put_back<'a>(&'a self, state: &'a UnifiedTensor, first: usize) -> CopyRange<'a> {
        CopyRange {
            from: &self.all,
            from_at: first * self.width,
            to: state,
            to_at: 0,
            values: values_of(state),
        }
    }
}

/// The inputs of a causal convolution over a pass. Its state holds the last
/// inputs, the oldest first.
struct ConvInputs(Carried);

impl ConvInputs {
    /// Room for the state and the inputs of `rows` tokens.
    fn room(ctx: &WgpuContext, state: &UnifiedTensor, rows: usize) -> UnifiedTensor {
        let (held, width) = Self::sizes(state);
        UnifiedTensor::empty(ctx, &[held + rows, width])
    }

    /// `all` is from [`room`](Self::room), for at least `rows` tokens.
    fn new(all: &UnifiedTensor, state: &UnifiedTensor, rows: usize) -> Self {
        let (held, width) = Self::sizes(state);
        Self(Carried {
            all: all.clone(),
            width,
            first_new: held,
            rows,
        })
    }

    /// The rows of a state and the channels of one.
    fn sizes(state: &UnifiedTensor) -> (usize, usize) {
        let held = state.shape[0];
        (held, values_of(state) / held)
    }

    /// After token `r` of the pass has run.
    fn push(&self, ctx: &WgpuContext, engine: &ComputeEngine, state: &UnifiedTensor, r: usize) {
        let (held, _) = Self::sizes(state);
        self.0.push(ctx, engine, state, held - 1, r);
    }
}

/// What takes the rows of a pass out of a Gated DeltaNet layer.
struct DeltaUndo {
    inputs: ConvInputs,
    /// The recurrent matrices before every row, for a layer that writes them
    /// in place. Empty when the updates of the pass wait in a list.
    matrices: Vec<UnifiedTensor>,
}

/// What takes the rows of a pass out of an attention layer. The keys and
/// values, and the keys of complete groups, need nothing: a position is
/// written again before anything reads it.
struct IndexUndo {
    /// The raw keys of the pass, from the first position of the group that
    /// was open before it. A row that opens the next group writes over them in
    /// the indexer.
    raw_keys: Carried,
}

enum MixerUndo {
    Linear(DeltaUndo),
    Attention(Option<IndexUndo>),
}

struct NgramUndo {
    /// The hash history before the pass.
    history: Vec<u32>,
    inputs: ConvInputs,
}

struct LayerUndo {
    ngram: Option<NgramUndo>,
    mixer: MixerUndo,
}

/// The buffers that hold the states before a pass, kept from pass to pass and
/// made again only for a pass of more rows.
pub(super) struct UndoBuffers {
    rows: usize,
    /// Per layer: for the convolution of its n-gram layer, and for that of its
    /// mixer or the raw keys of its indexer.
    layers: Vec<[Option<UnifiedTensor>; 2]>,
}

impl UndoBuffers {
    fn new(ctx: &WgpuContext, layers: &[Layer], rows: usize) -> Self {
        let of_layer = |layer: &Layer| {
            let ngram = layer.ple.as_ref();
            let mixer = match &layer.mixer {
                Mixer::Linear(gdn) => Some(ConvInputs::room(ctx, gdn.state_tensors()[0], rows)),
                Mixer::Attention(a) => a
                    .indexer
                    .as_ref()
                    .map(|indexer| IndexUndo::room(ctx, indexer, rows)),
            };
            [
                ngram.map(|ple| ConvInputs::room(ctx, ple.conv_state(), rows)),
                mixer,
            ]
        };
        Self {
            rows,
            layers: layers.iter().map(of_layer).collect(),
        }
    }
}

/// Saves what a pass of `rows` tokens from position `pos` on changes in the
/// `layers`, before the first of them runs.
fn begin_undo(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    buffers: &mut Option<UndoBuffers>,
    layers: &[Layer],
    (pos, rows): (usize, usize),
) -> Result<Vec<LayerUndo>, Qwen4Error> {
    let kept = buffers.take().filter(|kept| kept.rows >= rows);
    let buffers = buffers.insert(kept.unwrap_or_else(|| UndoBuffers::new(ctx, layers, rows)));
    let missing = || Qwen4Error("a layer has no buffer for its undo".to_string());
    let mut undo = Vec::with_capacity(layers.len());
    for (layer, [ngram, mixer]) in layers.iter().zip(&buffers.layers) {
        let ngram = match &layer.ple {
            Some(ple) => {
                let all = ngram.as_ref().ok_or_else(missing)?;
                Some(NgramUndo {
                    history: ple.hasher().history().to_vec(),
                    inputs: ConvInputs::new(all, ple.conv_state(), rows),
                })
            }
            None => None,
        };
        let mixer = match &layer.mixer {
            Mixer::Linear(gdn) => {
                let all = mixer.as_ref().ok_or_else(missing)?;
                MixerUndo::Linear(DeltaUndo::new(all, gdn, rows))
            }
            Mixer::Attention(a) => MixerUndo::Attention(match &a.indexer {
                Some(indexer) => {
                    let all = mixer.as_ref().ok_or_else(missing)?;
                    Some(IndexUndo::new(all, indexer, (pos, rows)))
                }
                None => None,
            }),
        };
        undo.push(LayerUndo { ngram, mixer });
    }
    let mut copies = Vec::with_capacity(2 * layers.len());
    for (layer, undo) in layers.iter().zip(&undo) {
        if let (Some(ple), Some(undo)) = (&layer.ple, &undo.ngram) {
            copies.push(undo.inputs.0.save(ple.conv_state()));
        }
        match (&layer.mixer, &undo.mixer) {
            (Mixer::Linear(gdn), MixerUndo::Linear(undo)) => {
                copies.push(undo.inputs.0.save(gdn.state_tensors()[0]));
            }
            (Mixer::Attention(a), MixerUndo::Attention(Some(undo))) => {
                copies.extend(a.indexer.iter().map(|i| undo.raw_keys.save(&i.krows)));
            }
            _ => {}
        }
    }
    engine.copy_ranges(ctx, &copies);
    Ok(undo)
}

/// A pass that waits for [`Qwen4Model::keep_rows`].
pub(super) struct WidePass {
    pub(super) tokens: Vec<u32>,
    layers: Vec<LayerUndo>,
    /// Per row: what the router of every layer wanted, and what ran of it.
    routes: Vec<Vec<Judged>>,
}

/// What it took to decode the next token so far, over the passes that were
/// taken back whole.
pub(super) struct Span {
    started: Instant,
    /// The time the context had waited for the GPU at the start.
    gpu_wait: Duration,
    reads: StepTally,
}

impl Span {
    fn start(ctx: &WgpuContext) -> Self {
        Self {
            started: Instant::now(),
            gpu_wait: ctx.gpu_wait_time(),
            reads: StepTally::default(),
        }
    }

    /// Counts the reads of `tally`.
    pub(super) fn add(&mut self, tally: &StepTally) {
        let reads = &mut self.reads;
        reads.reads += tally.reads;
        reads.bytes += tally.bytes;
        reads.read_ns += tally.read_ns;
        reads.read_max_ns = reads.read_max_ns.max(tally.read_max_ns);
    }
}

/// Runs `row` for each of the `rows` rows of `x` and joins what it returns, a
/// tensor of `width` values each, to `[rows, width]`. A single row is used as
/// it is, without a copy.
fn each_row(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    x: &UnifiedTensor,
    (rows, width): (usize, usize),
    mut row: impl FnMut(usize, &UnifiedTensor) -> Result<UnifiedTensor, Qwen4Error>,
) -> Result<UnifiedTensor, Qwen4Error> {
    let input = values_of(x) / rows;
    if rows == 1 {
        let out = row(0, &x.reshaped(&[1, input]))?;
        return Ok(out.reshaped(&[1, width]));
    }
    let out = UnifiedTensor::empty(ctx, &[rows, width]);
    for r in 0..rows {
        let one = row(r, &row_of(ctx, engine, x, r, input))?;
        engine.copy_into_flat(ctx, &one, &out, r * width);
    }
    Ok(out)
}

/// The rows of a matrix that lies in `parts`, one after the other: each is
/// `[rows, width]` of the columns that follow those of the part before.
fn joined_rows(parts: &[f32], widths: &[usize], rows: usize) -> Vec<Vec<f32>> {
    let of_row = |r: usize| {
        let mut row = Vec::with_capacity(parts.len() / rows);
        let mut first = 0;
        for width in widths {
            row.extend_from_slice(&parts[first + r * width..][..*width]);
            first += rows * width;
        }
        row
    };
    (0..rows).map(of_row).collect()
}

/// The n-gram layer over the streams `x` of `tokens`.
fn ngram_rows(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    ple: &mut NgramPle,
    x: &UnifiedTensor,
    tokens: &[u32],
    undo: &NgramUndo,
) -> Result<UnifiedTensor, Qwen4Error> {
    let rows = tokens.len();
    let width = values_of(x) / rows;
    each_row(ctx, engine, x, (rows, width), |r, row| {
        let out = ple.apply(ctx, engine, row, &tokens[r..=r])?;
        undo.inputs.push(ctx, engine, ple.conv_state(), r);
        Ok(out)
    })
}

/// The Gated DeltaNet mixer over `x`, `[rows, hidden]`, its projections over
/// all rows at once with `together`.
fn delta_rows(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    gdn: &GatedDeltaNet,
    x: &UnifiedTensor,
    (rows, together): (usize, bool),
    undo: &mut DeltaUndo,
) -> Result<UnifiedTensor, Qwen4Error> {
    let [conv, matrices] = gdn.state_tensors();
    let list = gdn.updates().filter(|_| engine.delta_core_builds(ctx));
    if let Some(list) = list {
        // A list that fills up inside the pass goes into the matrices, and
        // the rows in it could not be undone. So it is emptied before.
        if list.room() < rows {
            engine.delta_fold(ctx, matrices, list)?;
        }
        if together {
            let (out, inputs) = gdn.step_with_inputs(ctx, engine, x)?;
            undo.inputs.0.push_all(ctx, engine, &inputs);
            return Ok(out);
        }
    }
    let width = values_of(x) / rows;
    each_row(ctx, engine, x, (rows, width), |r, row| {
        if list.is_none() {
            let before = UnifiedTensor::empty(ctx, &matrices.shape);
            engine.copy_from_flat(ctx, matrices, 0, &before);
            undo.matrices.push(before);
        }
        let out = gdn.step(ctx, engine, row)?;
        undo.inputs.push(ctx, engine, conv, r);
        Ok(out)
    })
}

impl DeltaUndo {
    /// `all` is from [`ConvInputs::room`] of the convolution of `gdn`.
    fn new(all: &UnifiedTensor, gdn: &GatedDeltaNet, rows: usize) -> Self {
        Self {
            inputs: ConvInputs::new(all, gdn.state_tensors()[0], rows),
            matrices: Vec::new(),
        }
    }

    /// Takes all but the first `kept` of `rows` rows out of `gdn`, once the
    /// `copies` have run.
    fn undo<'a>(
        &'a self,
        gdn: &'a GatedDeltaNet,
        (kept, rows): (usize, usize),
        copies: &mut Vec<CopyRange<'a>>,
    ) -> Result<(), Qwen4Error> {
        let [conv, matrices] = gdn.state_tensors();
        copies.push(self.inputs.0.put_back(conv, kept));
        if let Some(before) = self.matrices.get(kept) {
            copies.push(CopyRange {
                from: before,
                from_at: 0,
                to: matrices,
                to_at: 0,
                values: values_of(matrices),
            });
        } else if let Some(list) = gdn.updates() {
            list.undo(rows - kept)?;
        }
        Ok(())
    }
}

/// The attention mixer over `x`, `[rows, hidden]`, the first at position `pos`,
/// its projections over all rows at once with `together`.
fn attention_rows(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    a: &AttnLayer,
    (config, shape): (&super::Qwen4Config, Qwen4AttnShape),
    x: &UnifiedTensor,
    ((pos, rows), together): ((usize, usize), bool),
    undo: Option<&IndexUndo>,
) -> Result<UnifiedTensor, Qwen4Error> {
    let sizes = (config, shape);
    let indexed = |r: usize| {
        if let (Some(undo), Some(indexer)) = (undo, &a.indexer) {
            let phase = (pos + r) % indexer.shape.group;
            undo.raw_keys.push(ctx, engine, &indexer.krows, phase, r);
        }
    };
    if together {
        let out = attention_block_noting(ctx, engine, a, sizes, (x, pos), &indexed)?;
        return Ok(a.o.forward_rows(ctx, engine, &out, rows));
    }
    each_row(ctx, engine, x, (rows, config.hidden), |r, row| {
        let one = |_| indexed(r);
        let out = attention_block_noting(ctx, engine, a, sizes, (row, pos + r), &one)?;
        Ok(a.o.forward(ctx, engine, &out))
    })
}

impl IndexUndo {
    /// Room for the open group and the raw keys of `rows` tokens: the state
    /// read back may begin at the group after it.
    fn room(ctx: &WgpuContext, indexer: &IndexLayer, rows: usize) -> UnifiedTensor {
        let width = indexer.shape.head_dim;
        let held = values_of(&indexer.krows) / width;
        UnifiedTensor::empty(ctx, &[2 * held + rows, width])
    }

    /// `all` is from [`room`](Self::room), for at least `rows` tokens.
    fn new(all: &UnifiedTensor, indexer: &IndexLayer, (pos, rows): (usize, usize)) -> Self {
        Self {
            raw_keys: Carried {
                all: all.clone(),
                width: indexer.shape.head_dim,
                first_new: pos % indexer.shape.group,
                rows,
            },
        }
    }

    /// The copy that makes the open group what it was before position `next`,
    /// for a pass that began at `pos`.
    fn undo<'a>(&'a self, indexer: &'a IndexLayer, (pos, next): (usize, usize)) -> CopyRange<'a> {
        let group = indexer.shape.group;
        let first = next / group * group - pos / group * group;
        self.raw_keys.put_back(&indexer.krows, first)
    }
}

/// The expert block of `layer`, with the experts per token, whether their
/// weights are normalised, and the threshold to skip one.
pub(super) fn moe_block(
    layer: &Layer,
    (top_k, norm, skip_beta): (usize, bool, f32),
) -> MoeBlock<'_> {
    MoeBlock {
        router: &layer.moe.router,
        experts: &layer.moe.experts,
        shared: &layer.moe.shared,
        shared_gate: &layer.moe.shared_gate,
        top_k,
        norm_topk_prob: norm,
        skip_beta,
    }
}

/// The routers of layer `l` alone, for each row of `x`: the row, and what
/// [`run_rows`] needs to run its experts.
fn route_rows(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    gpu: &OneStop,
    block: &MoeBlock<'_>,
    (l, rows): (usize, usize),
    x: &UnifiedTensor,
) -> Result<Vec<(UnifiedTensor, RoutedBlock)>, Qwen4Error> {
    let hidden = values_of(x) / rows;
    let route = |r| {
        let row = match rows {
            1 => x.reshaped(&[1, hidden]),
            _ => row_of(ctx, engine, x, r, hidden),
        };
        let routed = gpu.route(ctx, engine, block, (l, l * rows + r), &row)?;
        Ok((row, routed))
    };
    (0..rows).map(route).collect()
}

/// The experts of layer `l` for the rows that [`route_rows`] routed:
/// `[rows, hidden]`.
fn run_rows(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
    gpu: &OneStop,
    block: &MoeBlock<'_>,
    l: usize,
    routed: &[(UnifiedTensor, RoutedBlock)],
) -> Result<UnifiedTensor, Qwen4Error> {
    let (rows, hidden) = (routed.len(), block.experts.hidden());
    let run = |r: usize, (row, routed): &(UnifiedTensor, RoutedBlock)| {
        let out = UnifiedTensor::empty(ctx, &[1, hidden]);
        gpu.run_routed(ctx, engine, block, (l, l * rows + r), (row, &out), routed)?;
        Ok(out)
    };
    if let [one] = routed {
        return run(0, one);
    }
    let all = UnifiedTensor::empty(ctx, &[rows, hidden]);
    for (r, one) in routed.iter().enumerate() {
        engine.copy_into_flat(ctx, &run(r, one)?, &all, r * hidden);
    }
    Ok(all)
}

impl Qwen4Model {
    /// An error when a [`wide_step`](Self::wide_step) still waits for
    /// [`keep_rows`](Self::keep_rows): the state is then that of drafts.
    pub(super) fn no_open_pass(&self) -> Result<(), Qwen4Error> {
        match &self.wide {
            Some(pass) => Err(Qwen4Error(format!(
                "a pass of {} rows waits: call keep_rows first",
                pass.tokens.len()
            ))),
            None => Ok(()),
        }
    }

    /// The final streams of every row of the last [`wide_step`](Self::wide_step),
    /// `[rows, streams * hidden]`, for a draft head. They stay after
    /// [`keep_rows`](Self::keep_rows), until the next pass.
    #[must_use]
    pub fn wide_streams(&self) -> Option<&UnifiedTensor> {
        self.wide_streams.as_ref()
    }

    /// Runs `tokens` in one pass with one readback and returns the logits
    /// after each of them: the last accepted token, then up to 7 drafts of the
    /// tokens after it. Call [`keep_rows`](Self::keep_rows) before anything
    /// else runs.
    ///
    /// When every layer has all its routed experts resident in identity slot
    /// order and exact GPU routing is active (full `top_k`, no expert
    /// skipping, no resident routing, no [`Trace`](super::Trace), and the
    /// device supports the routed-rows kernels), every row runs its exact
    /// experts on the GPU in full `f32` precision without router readbacks.
    /// Otherwise active resident routing is required: all rows of a layer
    /// choose among the experts that were in its slots before the pass, and
    /// they share the late ones
    /// ([`ResidentOptions::late`](super::ResidentOptions::late)): which of
    /// those come follows from the drafts too, unless every missing expert is
    /// read. Attaching a [`Trace`](super::Trace) disables exact GPU routing
    /// (because exact GPU routing does not read per-token expert picks back to
    /// the host), so a traced `wide_step` requires active resident routing.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when neither active resident routing nor exact
    /// all-resident GPU routing is available, for no tokens or more than
    /// [`WIDE_ROWS`], for a token outside the vocabulary, when the sequence
    /// has no room for them, when the pass before still waits, or when a
    /// kernel or a read fails.
    /// After a failed kernel or read the state is unknown: call
    /// [`reset`](Self::reset).
    pub fn wide_step(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, Qwen4Error> {
        self.check_pass(tokens)?;
        let logits = self.run_pass(ctx, engine, tokens);
        if logits.is_err() {
            self.forget_late_slots();
        }
        logits
    }

    /// [`wide_step`](Self::wide_step) for tokens that [can
    /// run](Self::check_pass).
    fn run_pass(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, Qwen4Error> {
        if self.all_layers_gpu_routed(ctx, engine) {
            return self.run_exact_pass(ctx, engine, tokens);
        }
        let rows = tokens.len();
        let options = self.resident.as_ref().and_then(Resident::active_options);
        let Some(options) = options else {
            return Err(Qwen4Error(
                "a wide pass needs resident routing, switched on".into(),
            ));
        };
        let streams = self.token_rows(tokens, self.config.hc_streams)?;
        let (Some(resident), Some(pool)) = (self.resident.as_mut(), &self.read_ahead) else {
            return Err(Qwen4Error("a wide pass needs resident routing".into()));
        };
        let span = self.wide_span.get_or_insert_with(|| Span::start(ctx));
        let width = streams.len() / rows;
        let mut x = Streams::new(vector(ctx, &streams).reshaped(&[rows, width]));
        resident.begin_token();
        let gpu = OneStop::ready(
            &mut self.one_stop,
            ctx,
            &self.layers,
            (self.config.experts, self.route_k),
        )?;
        let (cell, sizes) = (&mut self.late_buffers, (self.route_k, rows));
        let buffers = LateBuffers::ready(cell, ctx, &self.layers, sizes, &options)?;
        let mut late = LatePass::new(pool, gpu, buffers, options, rows, self.late_stats);
        let mut tally = StepTally::default();
        let shape = Qwen4AttnShape {
            heads: self.config.heads,
            kv_heads: self.config.kv_heads,
            head_dim: self.config.head_dim,
            rot_dim: self.config.rot_dim,
        };
        let at = (self.pos, rows);
        // Until it is dropped at the end of the pass, products of all rows
        // read their weight once.
        let lanes = engine.q4_lane_rows(rows);
        let together = lanes.is_some();
        let mut undo = begin_undo(ctx, engine, &mut self.undo_buffers, &self.layers, at)?;
        let norm = self.config.norm_topk_prob;
        let routing = (self.route_k, norm, self.skip_experts);
        for (l, undo) in undo.iter_mut().enumerate() {
            let layers = &mut self.layers;
            late.before_layer((ctx, engine), resident, layers, &x, &mut tally)?;
            let layer = &mut self.layers[l];
            if let (Some(ple), Some(undo)) = (&mut layer.ple, &undo.ngram) {
                let settled = x.settled(ctx, engine)?;
                x = Streams::new(ngram_rows(ctx, engine, ple, settled, tokens, undo)?);
            }
            let mixed = layer.attn_hc.mix_streams(ctx, engine, &mut x)?;
            let input = &mixed.block_input;
            let block = match (&layer.mixer, &mut undo.mixer) {
                (Mixer::Linear(gdn), MixerUndo::Linear(undo)) => {
                    delta_rows(ctx, engine, gdn, input, (rows, together), undo)?
                }
                (Mixer::Attention(a), MixerUndo::Attention(undo)) => {
                    let sizes = (&self.config, shape);
                    let at = (at, together);
                    attention_rows(ctx, engine, a, sizes, input, at, undo.as_ref())?
                }
                _ => return Err(Qwen4Error(format!("layer {l} has the undo of another"))),
            };
            layer
                .attn_hc
                .combine_streams(ctx, engine, &mut x, &block, &mixed)?;
            let keep = Some(late.keep(l));
            let mixed = layer
                .mlp_hc
                .mix_streams_keeping(ctx, engine, &mut x, keep)?;
            let moe = moe_block(layer, routing);
            let input = &mixed.block_input;
            // The host learns what is missing while the experts run.
            let routed = route_rows(ctx, engine, gpu, &moe, (l, rows), input)?;
            let logits = routed.iter().map(|(_, routed)| routed.logits.clone());
            let logits: Vec<UnifiedTensor> = logits.collect();
            late.routed(ctx, &logits, resident, &mut self.layers, &mut tally)?;
            let moe = moe_block(&self.layers[l], routing);
            let out = run_rows(ctx, engine, gpu, &moe, l, &routed)?;
            self.layers[l]
                .mlp_hc
                .combine_streams(ctx, engine, &mut x, &out, &mixed)?;
            late.experts_done(ctx, resident, &mut self.layers, &mut tally)?;
        }
        let layers = &mut self.layers;
        late.after_layers((ctx, engine), resident, layers, &x, &mut tally)?;
        self.wide_streams = match self.mtp {
            Some(_) => Some(x.settled(ctx, engine)?.clone()),
            None => None,
        };
        let last = self.mixer_hc.mix_streams(ctx, engine, &mut x)?.block_input;
        let mut parts = Vec::with_capacity(self.head.len());
        for (proj, _) in &self.head {
            let of_row = |_, row: &UnifiedTensor| Ok(proj.forward(ctx, engine, row));
            parts.push(match together {
                true => proj.forward_rows(ctx, engine, &last, rows),
                false => each_row(ctx, engine, &last, (rows, proj.out_dim), of_row)?,
            });
        }
        drop(lanes);
        let (routed, stats) = late.end(ctx, resident, &mut self.layers, &mut tally)?;
        self.late_stats = stats;
        span.add(&tally);
        let tensors: Vec<&UnifiedTensor> = parts.iter().collect();
        let logits = pollster::block_on(UnifiedTensor::to_vec_joined(ctx, &tensors))
            .map_err(|e| Qwen4Error(e.to_string()))?;
        super::reject_nan_logits(&logits)?;
        let mut routes: Vec<Vec<Judged>> = (0..rows).map(|_| Vec::new()).collect();
        for (i, route) in routed.into_iter().enumerate() {
            routes[i % rows].push(route);
        }
        self.wide = Some(WidePass {
            tokens: tokens.to_vec(),
            layers: undo,
            routes,
        });
        let widths: Vec<usize> = parts.iter().map(|part| values_of(part) / rows).collect();
        Ok(joined_rows(&logits, &widths, rows))
    }

    /// [`wide_step`](Self::wide_step) when every layer has all its routed experts
    /// resident on the GPU and exact full routing is active: zero router readbacks,
    /// one readback at the end for all `[rows, vocab]` head logits, and full f32
    /// precision without approximate 11-bit input rounding.
    fn run_exact_pass(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, Qwen4Error> {
        let rows = tokens.len();
        let hidden = self.config.hidden;
        let streams = self.token_rows(tokens, self.config.hc_streams)?;
        let width = streams.len() / rows;
        let mut x = Streams::new(vector(ctx, &streams).reshaped(&[rows, width]));
        let shape = Qwen4AttnShape {
            heads: self.config.heads,
            kv_heads: self.config.kv_heads,
            head_dim: self.config.head_dim,
            rot_dim: self.config.rot_dim,
        };
        let at = (self.pos, rows);
        let mut undo = begin_undo(ctx, engine, &mut self.undo_buffers, &self.layers, at)?;
        let routing = (self.route_k, self.config.norm_topk_prob, 0.0);
        for (l, undo) in undo.iter_mut().enumerate() {
            let layer = &mut self.layers[l];
            if let (Some(ple), Some(undo)) = (&mut layer.ple, &undo.ngram) {
                let settled = x.settled(ctx, engine)?;
                x = Streams::new(ngram_rows(ctx, engine, ple, settled, tokens, undo)?);
            }
            let mixed = layer.attn_hc.mix_streams(ctx, engine, &mut x)?;
            let input = &mixed.block_input;
            let block = match (&layer.mixer, &mut undo.mixer) {
                (Mixer::Linear(gdn), MixerUndo::Linear(undo)) => {
                    delta_rows(ctx, engine, gdn, input, (rows, false), undo)?
                }
                (Mixer::Attention(a), MixerUndo::Attention(undo)) => {
                    let sizes = (&self.config, shape);
                    attention_rows(ctx, engine, a, sizes, input, (at, false), undo.as_ref())?
                }
                _ => return Err(Qwen4Error(format!("layer {l} has the undo of another"))),
            };
            layer
                .attn_hc
                .combine_streams(ctx, engine, &mut x, &block, &mixed)?;
            let mixed = layer.mlp_hc.mix_streams(ctx, engine, &mut x)?;
            let moe = moe_block(layer, routing);
            let out = UnifiedTensor::empty(ctx, &[rows, hidden]);
            engine
                .moe_block_routed_rows(ctx, &moe, &mixed.block_input, &out)
                .map_err(Qwen4Error)?;
            layer
                .mlp_hc
                .combine_streams(ctx, engine, &mut x, &out, &mixed)?;
        }
        self.wide_streams = match self.mtp {
            Some(_) => Some(x.settled(ctx, engine)?.clone()),
            None => None,
        };
        let last = self.mixer_hc.mix_streams(ctx, engine, &mut x)?.block_input;
        let mut parts = Vec::with_capacity(self.head.len());
        for (proj, _) in &self.head {
            let of_row = |_, row: &UnifiedTensor| Ok(proj.forward(ctx, engine, row));
            parts.push(each_row(ctx, engine, &last, (rows, proj.out_dim), of_row)?);
        }
        let tensors: Vec<&UnifiedTensor> = parts.iter().collect();
        let logits = pollster::block_on(UnifiedTensor::to_vec_joined(ctx, &tensors))
            .map_err(|e| Qwen4Error(e.to_string()))?;
        super::reject_nan_logits(&logits)?;
        self.wide = Some(WidePass {
            tokens: tokens.to_vec(),
            layers: undo,
            routes: Vec::new(),
        });
        let widths: Vec<usize> = parts.iter().map(|part| values_of(part) / rows).collect();
        Ok(joined_rows(&logits, &widths, rows))
    }

    /// Whether a pass over `tokens` can run now; nothing has changed yet.
    fn check_pass(&self, tokens: &[u32]) -> Result<(), Qwen4Error> {
        self.no_open_pass()?;
        let rows = tokens.len();
        if !(1..=WIDE_ROWS).contains(&rows) {
            return Err(Qwen4Error(format!(
                "a pass takes 1 to {WIDE_ROWS} rows, not {rows}"
            )));
        }
        if let Some(token) = tokens.iter().find(|&&t| t as usize >= self.config.vocab) {
            return Err(Qwen4Error(format!(
                "token {token} is outside the vocabulary of {}",
                self.config.vocab
            )));
        }
        if self.pos + rows > self.positions {
            return Err(Qwen4Error(format!(
                "{rows} rows after {} tokens: the model has {} positions (--context)",
                self.pos, self.positions
            )));
        }
        Ok(())
    }

    /// Ends the last [`wide_step`](Self::wide_step): its first `n` rows count
    /// as decoded, and the state is what it was before the others ran. With 0
    /// the whole pass never happened. Only the rows that count are uses of an
    /// expert. Nothing waits for the GPU.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when no pass waits, when `n` is above its rows
    /// (the pass then still waits), or when a kernel fails.
    pub fn keep_rows(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        n: usize,
    ) -> Result<(), Qwen4Error> {
        let Some(pass) = self.wide.take() else {
            return Err(Qwen4Error("no pass waits for keep_rows".to_string()));
        };
        let rows = pass.tokens.len();
        if n > rows {
            self.wide = Some(pass);
            return Err(Qwen4Error(format!("{n} rows to keep of a pass of {rows}")));
        }
        let start = self.pos;
        if n < rows {
            let mut copies = Vec::with_capacity(2 * pass.layers.len());
            for (layer, undo) in self.layers.iter().zip(&pass.layers) {
                if let (Some(ple), Some(undo)) = (&layer.ple, &undo.ngram) {
                    copies.push(undo.inputs.0.put_back(ple.conv_state(), n));
                }
                match (&layer.mixer, &undo.mixer) {
                    (Mixer::Linear(gdn), MixerUndo::Linear(undo)) => {
                        undo.undo(gdn, (n, rows), &mut copies)?;
                    }
                    (Mixer::Attention(a), MixerUndo::Attention(Some(undo))) => {
                        let indexer = a.indexer.iter();
                        copies.extend(indexer.map(|i| undo.undo(i, (start, start + n))));
                    }
                    _ => {}
                }
            }
            engine.copy_ranges(ctx, &copies);
            for (layer, undo) in self.layers.iter_mut().zip(&pass.layers) {
                if let (Some(ple), Some(undo)) = (&mut layer.ple, &undo.ngram) {
                    let hasher = ple.hasher_mut();
                    hasher.set_history(&undo.history)?;
                    for &token in &pass.tokens[..n] {
                        hasher.next_ids(token);
                    }
                }
            }
        }
        let Some(last) = n.checked_sub(1) else {
            return Ok(());
        };
        self.last_streams = self.wide_streams.as_ref().map(|all| {
            let width = all.shape.iter().product::<usize>() / rows;
            row_of(ctx, engine, all, last, width)
        });
        self.pos = start + n;
        self.layer_tokens += (n * self.layers.len()) as u64;
        if self.resident.is_none() {
            let hits = (n * self.config.top_k) as u64;
            for layer in &mut self.layers {
                layer.moe.table.hits += hits;
                layer.moe.table.tick += n as u64;
            }
        }
        if let Some(resident) = &mut self.resident {
            if resident.is_active() {
                self.late_stats.tokens += n as u32;
                let span = self.wide_span.take().unwrap_or_else(|| Span::start(ctx));
                let share = |ns: u64| ns / n as u64;
                let wall_ns = share(elapsed_ns(span.started));
                let gpu_wait = ctx.gpu_wait_time().saturating_sub(span.gpu_wait);
                let gpu_wait_ns = share(u64::try_from(gpu_wait.as_nanos()).unwrap_or(u64::MAX));
                // The reads of the pass count for its first token.
                let mut tally = span.reads;
                let rows = pass.routes.into_iter().zip(&pass.tokens).take(n);
                for (r, (routes, &token)) in rows.enumerate() {
                    resident.count(routes, &mut self.layers, &mut tally);
                    let tally = std::mem::take(&mut tally);
                    let Some(trace) = &self.trace else {
                        continue;
                    };
                    let picks = self.route.chunks_exact_mut(self.config.top_k);
                    for (l, picks) in picks.take(self.layers.len()).enumerate() {
                        trace_picks(picks, resident.ran(l));
                    }
                    trace.token(&TokenEvent {
                        pos: u32::try_from(start + r).unwrap_or(u32::MAX),
                        token,
                        hits: tally.hits,
                        misses: tally.misses,
                        prefetch: self.predict.then_some((0, 0)),
                        draft: None,
                        ssd_reads: tally.reads,
                        ssd_bytes: tally.bytes,
                        ssd_max_ns: tally.read_max_ns,
                        wall_ns,
                        ssd_ns: tally.read_ns,
                        gpu_wait_ns,
                        experts: &self.route,
                    });
                }
                resident.end_token();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::super::super::delta_net::{GatedDeltaNetConfig, GatedDeltaNetWeights};
    use super::*;

    const HIDDEN: usize = 2048;

    #[test]
    fn a_row_of_logits_is_joined_from_every_part_of_the_head() {
        // Two rows of a head in parts of 3 and 2 columns.
        let parts = [0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 3.0, 4.0, 13.0, 14.0];
        let rows = joined_rows(&parts, &[3, 2], 2);
        assert_eq!(rows[0], [0.0, 1.0, 2.0, 3.0, 4.0]);
        assert_eq!(rows[1], [10.0, 11.0, 12.0, 13.0, 14.0]);
        assert_eq!(joined_rows(&parts, &[10], 1), [parts.to_vec()]);
    }

    struct Rng(u64);

    impl Rng {
        fn values(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n)
                .map(|_| {
                    self.0 = self
                        .0
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * scale
                })
                .collect()
        }
    }

    /// A layer of the sizes of the real model, whose updates wait in a list.
    fn layer(ctx: &WgpuContext) -> GatedDeltaNet {
        let config = GatedDeltaNetConfig {
            hidden: HIDDEN,
            key_heads: 16,
            value_heads: 32,
            key_dim: 128,
            value_dim: 128,
            conv_taps: 4,
            eps: 1e-6,
        };
        let mut rng = Rng(7);
        let (channels, values) = (8192, 4096);
        let weights = GatedDeltaNetWeights {
            in_proj_qkv: &rng.values(channels * HIDDEN, 0.05),
            in_proj_z: &rng.values(values * HIDDEN, 0.05),
            in_proj_b: &rng.values(32 * HIDDEN, 0.05),
            in_proj_a: &rng.values(32 * HIDDEN, 0.05),
            conv1d: &rng.values(channels * 4, 1.0),
            a_log: &rng.values(32, 1.0),
            dt_bias: &rng.values(32, 1.0),
            norm: &rng.values(128, 2.0),
            out_proj: &rng.values(HIDDEN * values, 0.05),
        };
        GatedDeltaNet::new(ctx, config, weights, true).expect("layer")
    }

    /// The undo of the layers whose updates wait in a list, which the tiny
    /// model has none of: whatever the list holds before a pass, the kept rows
    /// and the steps after the undo have the bits of a layer that never saw
    /// the others, or its values when the rows share their projections: a
    /// product of two rows and more may run in f16, whose values have 11 bits.
    #[test]
    #[ignore = "needs a GPU"]
    fn rows_taken_back_leave_no_trace_in_a_delta_layer_of_the_real_size() {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        let (wide, plain) = (layer(&ctx), layer(&ctx));
        if wide.updates().is_none() || !engine.delta_core_builds(&ctx) {
            eprintln!("skipped: this device writes every update into the state");
            return;
        }
        let read = |t: &UnifiedTensor| pollster::block_on(t.to_vec(&ctx)).expect("read");
        let check = |got: &[f32], want: &[f32], together: bool, what: &str| {
            if !together {
                let same = got
                    .iter()
                    .zip(want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                return assert!(same && got.len() == want.len(), "{what}");
            }
            let top = want.iter().fold(0.0f32, |top, v| top.max(v.abs()));
            for (a, b) in got.iter().zip(want) {
                assert!((a - b).abs() < 2e-3 * top, "{what}: {a} for {b}");
            }
        };
        let mut rng = Rng(11);
        let mut folded = 0;
        for before in 0..=WIDE_ROWS {
            for (rows, kept, together) in [
                (1, 0, false),
                (1, 1, false),
                (2, 1, false),
                (2, 1, true),
                (4, 1, false),
                (4, 1, true),
                (4, 3, false),
                (4, 3, true),
                (4, 4, true),
                (8, 1, false),
                (8, 5, false),
                (8, 8, false),
            ] {
                wide.reset(&ctx);
                plain.reset(&ctx);
                let step = |layer: &GatedDeltaNet, x: &[f32]| {
                    let x = UnifiedTensor::new(&ctx, x, &[1, HIDDEN]);
                    layer.step(&ctx, &engine, &x).expect("step")
                };
                for _ in 0..before {
                    let x = rng.values(HIDDEN, 2.0);
                    step(&wide, &x);
                    step(&plain, &x);
                }
                let x = rng.values(rows * HIDDEN, 2.0);
                // The pass empties a list without room. The same fold here
                // keeps the order of the sums, and so the bits.
                let list = plain.updates().expect("list");
                if list.room() < rows {
                    engine
                        .delta_fold(&ctx, plain.state_tensors()[1], list)
                        .expect("fold");
                    folded += 1;
                }
                let input = UnifiedTensor::new(&ctx, &x, &[rows, HIDDEN]);
                let conv = wide.state_tensors()[0];
                // Room for the widest pass, as after one of that many rows.
                let all = ConvInputs::room(&ctx, conv, WIDE_ROWS);
                let mut undo = DeltaUndo::new(&all, &wide, rows);
                engine.copy_ranges(&ctx, &[undo.inputs.0.save(conv)]);
                let how = (rows, together);
                let out = delta_rows(&ctx, &engine, &wide, &input, how, &mut undo).expect("pass");
                assert!(undo.matrices.is_empty());
                if kept < rows {
                    let mut copies = Vec::new();
                    undo.undo(&wide, (kept, rows), &mut copies).expect("undo");
                    engine.copy_ranges(&ctx, &copies);
                }
                let out = read(&out);
                for r in 0..kept {
                    let at = r * HIDDEN..(r + 1) * HIDDEN;
                    let want = read(&step(&plain, &x[at.clone()]));
                    let what = format!("{before} before, row {r} of {how:?}");
                    check(&out[at], &want, together, &what);
                }
                for later in 0..10 {
                    let x = rng.values(HIDDEN, 2.0);
                    let (got, want) = (read(&step(&wide, &x)), read(&step(&plain, &x)));
                    let what = format!("{before} before, {kept} of {how:?}, step {later}");
                    check(&got, &want, together, &what);
                }
            }
        }
        assert!(folded > 0, "no pass had to empty the list");
    }
}
