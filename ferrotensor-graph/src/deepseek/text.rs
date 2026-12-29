//! The text model of DeepSeek-V4.1-Flash, one pass over a whole sequence.
//!
//! This is the first form of it, to have every layer right: it keeps no cache, reads the
//! index's scores and the router's back to choose on the host, and runs the experts token
//! by token. It reads the published checkpoint ([`MxCheckpoint`]), whose tensors have the
//! names of the released inference code.
//!
//! A [`DeepseekText`] has a run of the layers. What one run hands to the next goes through
//! the memory of the host ([`Handed`]), so the runs can be on several devices, or on one
//! after the other. Experts and rows of the lookup tables are read when a token needs them.

use super::engram::EngramLayout;
use crate::RMSNorm;
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{
    moe_route_sqrt_softplus, ComputeEngine, DType, DeepseekRounding, DeepseekStream,
    DeepseekVectors, Epilogue, ExpertEncoding, ExpertSlots, UnifiedTensor, WgpuContext,
    DEEPSEEK_COPIES, DEEPSEEK_IN_STORE, DEEPSEEK_MIXES, DEEPSEEK_NO_POSITION,
};
use ferrotensor_loader::deepseek_config::TextConfig;
use ferrotensor_loader::mx_checkpoint::MxCheckpoint;
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

fn join_columns(engine: &ComputeEngine, x: &Tensor, parts: &[Tensor]) -> Tensor {
    let width = |t: &Tensor| t.data.shape.last().copied().unwrap_or(0);
    let total = parts.iter().map(width).sum();
    let mut shape = x.data.shape.clone();
    let rows = shape.iter().product::<usize>() / width(x).max(1);
    if let Some(last) = shape.last_mut() {
        *last = total;
    }
    let out = UnifiedTensor::empty(&x.ctx, &shape);
    let mut first = 0;
    for part in parts {
        let bytes = width(part) * 4;
        for row in 0..rows {
            let to = (row * total + first) * 4;
            engine.copy_tensor_slice(&x.ctx, &part.data, row * bytes, &out, to, bytes);
        }
        first += width(part);
    }
    Tensor::frozen(x.ctx.clone(), out)
}

/// What a pass shows on its way, for a test.
pub enum Seen<'a> {
    /// A tensor of a layer.
    Tensor(&'a UnifiedTensor),
    /// The positions of the store that each row reads.
    Choice(&'a [Vec<u32>]),
}

/// What a run of layers hands to the next one, in the memory of the host.
#[derive(Debug, Clone, Default)]
pub struct Handed {
    /// The next layer index expected to consume this state (`0` after [`DeepseekText::start`],
    /// `config.n_layers` after the last layer).
    next_layer: usize,
    /// The residual stream, `[rows, copies, dim]`.
    stream: Vec<f32>,
    /// The numbers of the last sublayer, which merge the copies for the next.
    mixes: Vec<f32>,
    /// The store and the index's keys of the last layer that made them, as places and
    /// values.
    store: Option<(usize, Vec<f32>)>,
    keys: Option<(usize, Vec<f32>)>,
    /// The places of the store that each row reads.
    choice: Vec<Vec<u32>>,
    /// Which places the first of the two levels of the choice left, for each row.
    candidates: Option<Vec<bool>>,
}

/// A weight as products take it, in parts of whole outputs where the device cannot bind
/// all of it.
struct Weight(Vec<UnifiedTensor>);

struct Layer {
    attn_norm: UnifiedTensor,
    ffn_norm: UnifiedTensor,
    /// The projection and the coefficients of the mixes, for attention and the experts.
    mixes: [(UnifiedTensor, UnifiedTensor); 2],
    sinks: UnifiedTensor,
    wq_a: Weight,
    q_norm: RMSNorm,
    wq_b: Weight,
    wkv: Weight,
    kv_norm: RMSNorm,
    /// The first half of the output projection, for each group of heads.
    wo_a: Vec<Weight>,
    wo_b: Weight,
    /// What pools the store, in a layer that makes one: values, gates and their norm.
    store: Option<(Weight, Option<Weight>, RMSNorm)>,
    index: Option<Index>,
    router: Weight,
    bias: Vec<f32>,
    experts: Experts,
    /// The projection of the rows of the lookup table, and the weights of the match.
    lookup: Option<(Weight, UnifiedTensor)>,
}

struct Index {
    wq_b: Weight,
    by_head: Weight,
    /// The projection of the keys and their norm, in a layer that makes the store.
    keys: Option<(Weight, RMSNorm)>,
}

/// The experts of a layer on the device: the shared one, and the routed ones that were
/// needed last.
struct Experts {
    shared: ExpertSlots,
    /// The slots of the routed ones, in buffers of as many as a binding holds.
    routed: Vec<ExpertSlots>,
    /// The expert in each slot, buffer after buffer, and when it was used.
    held: Mutex<Vec<Option<(u32, u64)>>>,
}

impl Experts {
    /// Slots for `count` routed experts of layer `l` at least, and the shared one.
    fn new(r: &Reader<'_>, c: &TextConfig, l: usize, count: usize) -> Result<Self, String> {
        let ffn = |what: &str| format!("layers.{l}.ffn.{what}.weight");
        let slots = |n: usize, encoding| {
            let (hidden, inter) = (c.dim, c.moe_inter_dim);
            let slots = ExpertSlots::with_encoding(r.0, n, hidden, inter, encoding)?;
            slots.with_swiglu_limit(c.swiglu_limit)
        };
        let one = slots(1, ExpertEncoding::F16)?;
        r.expert(&one, 0, |w| ffn(&format!("shared_experts.{w}")))?;
        // The routed ones stay in FP4 where they are published in it.
        let encoding = match r.1.fp4(&ffn("experts.0.w1")) {
            Some(_) => ExpertEncoding::Fp4,
            None => ExpertEncoding::F16,
        };
        let size = encoding.slot_bytes(c.dim, c.moe_inter_dim).max(1) as u64;
        let limit = r.0.max_storage_binding_bytes() / size;
        let each = usize::try_from(limit)
            .unwrap_or(count)
            .clamp(1, count.max(1));
        let routed: Result<Vec<_>, String> = (0..count.div_ceil(each))
            .map(|_| slots(each, encoding))
            .collect();
        let routed = routed?;
        Ok(Self {
            shared: one,
            held: Mutex::new(vec![None; routed.len() * each]),
            routed,
        })
    }
}

/// A run of the text model's layers.
pub struct DeepseekText {
    ctx: Arc<WgpuContext>,
    engine: Arc<ComputeEngine>,
    config: TextConfig,
    checkpoint: Arc<MxCheckpoint>,
    first: usize,
    layers: Vec<Layer>,
    /// The last norm and the output head, with the last layer.
    head: Option<(UnifiedTensor, Weight)>,
    layout: EngramLayout,
    multipliers: Vec<Vec<i64>>,
}

/// What the layers hand down on the device.
struct Shared {
    store: Option<UnifiedTensor>,
    keys: Option<UnifiedTensor>,
    choice: Vec<Vec<u32>>,
    candidates: Option<Vec<bool>>,
}

/// Reads weights by name.
struct Reader<'a>(&'a Arc<WgpuContext>, &'a MxCheckpoint);

impl Reader<'_> {
    fn values(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        let read = self.1.values(name)?;
        Ok((read.values, read.shape))
    }

    /// A tensor as it is stored.
    fn tensor(&self, name: &str) -> Result<UnifiedTensor, String> {
        let (values, shape) = self.values(name)?;
        Ok(UnifiedTensor::new(self.0, &values, &shape))
    }

    /// The weight `name`, stored `[out, in]`, for each of `groups` runs of its outputs. It
    /// takes f16 where that holds every value unless `force_f32` is set.
    fn weights_with_dtype(
        &self,
        name: &str,
        groups: usize,
        force_f32: bool,
    ) -> Result<Vec<Weight>, String> {
        let read = self.1.values(name)?;
        let &[out, inputs] = &read.shape[..] else {
            return Err(format!("{name} has shape {:?}", read.shape));
        };
        if groups == 0 || !out.is_multiple_of(groups) {
            return Err(format!("{name} has {out} outputs for {groups} groups"));
        }
        let dtype = if !force_f32 && read.exact_in_f16 {
            DType::FP16
        } else {
            DType::FP32
        };
        let limit = self.0.max_storage_binding_bytes();
        let most = limit / (inputs * dtype.size_bytes()).max(1) as u64;
        let most = usize::try_from(most).unwrap_or(usize::MAX).max(1);
        let part = |values: &[f32]| {
            let rows = values.len() / inputs;
            UnifiedTensor::from_f32_transposed(self.0, values, rows, inputs, dtype)
        };
        let group = |values: &[f32]| Weight(values.chunks(most * inputs).map(part).collect());
        let size = out / groups * inputs;
        Ok(read.values.chunks(size.max(1)).map(group).collect())
    }

    fn weights(&self, name: &str, groups: usize) -> Result<Vec<Weight>, String> {
        self.weights_with_dtype(name, groups, false)
    }

    fn weight(&self, name: &str) -> Result<Weight, String> {
        let one = self.weights(name, 1)?.pop();
        one.ok_or_else(|| format!("{name} is empty"))
    }

    fn weight_f32(&self, name: &str) -> Result<Weight, String> {
        let one = self.weights_with_dtype(name, 1, true)?.pop();
        one.ok_or_else(|| format!("{name} is empty"))
    }

    fn norm(&self, name: &str, eps: f32) -> Result<RMSNorm, String> {
        let weight = Tensor::frozen(self.0.clone(), self.tensor(name)?);
        Ok(RMSNorm::new(weight, eps))
    }

    /// Writes an expert into a slot; `name` gives the name of each of its matrices.
    fn expert(
        &self,
        slots: &ExpertSlots,
        slot: usize,
        name: impl Fn(&str) -> String,
    ) -> Result<(), String> {
        if slots.encoding() == ExpertEncoding::Fp4 {
            // The slot has the published bytes.
            let mut bytes = Vec::with_capacity(slots.slot_bytes());
            for w in ["w1", "w3", "w2"] {
                let name = name(w);
                let of = self
                    .1
                    .fp4(&name)
                    .ok_or_else(|| format!("{name} is not in FP4"))?;
                of.iter().for_each(|part| bytes.extend_from_slice(part));
            }
            return slots.write_slot_bytes(self.0, slot, &bytes);
        }
        // The slot has f16 values.
        let exact = |w: &str| {
            let name = name(w);
            let read = self.1.values(&name)?;
            if read.exact_in_f16 {
                Ok(read.values)
            } else {
                Err(format!("{name} has values that f16 does not hold"))
            }
        };
        let mut gate_up = exact("w1")?;
        gate_up.extend(exact("w3")?);
        slots.write_expert_f32(self.0, slot, &gate_up, &exact("w2")?)
    }
}

impl DeepseekText {
    /// Loads the layers `layers`, and with the last one the output head. `multipliers` has
    /// the odd numbers that each lookup layer of the model hashes with, one for each
    /// look-back. The device holds `experts` routed experts of each layer at most.
    ///
    /// # Errors
    /// A sentence that names a missing or misshapen tensor, or a setting this model cannot
    /// have.
    pub fn load(
        (ctx, engine): (&Arc<WgpuContext>, &Arc<ComputeEngine>),
        checkpoint: &Arc<MxCheckpoint>,
        config: &TextConfig,
        multipliers: Vec<Vec<i64>>,
        (layers, experts): (Range<usize>, usize),
    ) -> Result<Self, String> {
        let c = config;
        if c.hc_mult != DEEPSEEK_COPIES {
            return Err(format!("{} copies of the residual stream", c.hc_mult));
        }
        if layers.end > c.n_layers {
            return Err(format!(
                "a model of {} layers has no {layers:?}",
                c.n_layers
            ));
        }
        if experts < c.n_activated_experts {
            return Err(format!(
                "a token needs {} experts at once and not {experts}",
                c.n_activated_experts
            ));
        }
        let rows = |l: &usize| -> Result<u64, String> {
            let name = table(*l);
            let shape = checkpoint
                .shape(&name)
                .ok_or_else(|| format!("{name} is missing"))?;
            let &[n, width] = &shape[..] else {
                return Err(format!(
                    "{name} has shape {shape:?}, expected [rows, {}]",
                    c.engram_head_dim
                ));
            };
            if n == 0 || width != c.engram_head_dim {
                return Err(format!(
                    "{name} has shape {shape:?}, expected [rows > 0, {}]",
                    c.engram_head_dim
                ));
            }
            Ok(n as u64)
        };
        let rows: Result<Vec<u64>, String> = c.engram_layer_ids.iter().map(rows).collect();
        let layout = EngramLayout::new(
            &c.engram_layer_ids,
            c.engram_max_ngram_size,
            c.engram_n_heads,
            c.engram_vocab_size,
            &rows?,
        )?;
        if multipliers.len() != c.engram_layer_ids.len()
            || multipliers
                .iter()
                .any(|m| m.len() != c.engram_max_ngram_size)
        {
            return Err("one row of max_ngram multipliers for each lookup layer".into());
        }
        shapes(checkpoint, c, layers.clone())?;
        let r = Reader(ctx, checkpoint);
        let head = (layers.end == c.n_layers).then(|| {
            let norm = r.tensor("norm.weight")?;
            Ok::<_, String>((norm, r.weight("head.weight")?))
        });
        let experts = experts.min(c.n_routed_experts);
        Ok(Self {
            ctx: ctx.clone(),
            engine: engine.clone(),
            config: config.clone(),
            checkpoint: checkpoint.clone(),
            first: layers.start,
            layers: layers
                .map(|l| layer(&r, c, l, experts))
                .collect::<Result<_, String>>()?,
            head: head.transpose()?,
            layout,
            multipliers,
        })
    }

    /// What the first layer takes for `ids`, a sequence from its start.
    ///
    /// # Errors
    /// For empty `ids` or an id that the model does not have.
    pub fn start(&self, ids: &[u32]) -> Result<Handed, String> {
        if ids.is_empty() {
            return Err("ids must not be empty".into());
        }
        let dim = self.config.dim;
        let ids: Vec<u64> = ids.iter().map(|&id| u64::from(id)).collect();
        let rows = self.checkpoint.rows("embed.weight", &ids)?;
        // The first sublayer reads the first copy.
        let mut mixes = vec![0.0; ids.len() * DEEPSEEK_MIXES];
        mixes
            .chunks_mut(DEEPSEEK_MIXES)
            .for_each(|row| row[0] = 1.0);
        Ok(Handed {
            next_layer: 0,
            stream: rows
                .chunks(dim)
                .flat_map(|r| r.repeat(DEEPSEEK_COPIES))
                .collect(),
            mixes,
            ..Handed::default()
        })
    }

    /// The logits (`[ids.len(), vocab]`) of `ids`, a sequence from its start, for a model
    /// loaded whole. `compressed` has the tokens under the ids that n-grams are hashed over,
    /// `pad` the one that stands before the start. With `rounded` the keys and values that a
    /// cache would hold, and the index, are rounded to their formats. `see` gets what a test
    /// looks at.
    ///
    /// # Errors
    /// What the device refuses, and when this is not the whole model.
    pub fn forward(
        &self,
        ids: &[u32],
        (compressed, pad): (&[i64], i64),
        rounded: bool,
        see: &mut dyn FnMut(&str, Seen<'_>) -> Result<(), String>,
    ) -> Result<UnifiedTensor, String> {
        if self.first != 0 {
            return Err(format!("the model starts at layer {}", self.first));
        }
        if ids.is_empty() || compressed.len() != ids.len() {
            return Err(format!(
                "{} ids and {} compressed ones",
                ids.len(),
                compressed.len()
            ));
        }
        let hashes = self.hashes(compressed, pad)?;
        let handed = self.run(self.start(ids)?, &hashes, rounded, see)?;
        self.logits(&handed)
    }

    /// The rows that every n-gram has in the tables, `[ids][lookup layers][columns]`.
    ///
    /// # Errors
    /// When `compressed` is empty or `pad` is negative.
    pub fn hashes(&self, compressed: &[i64], pad: i64) -> Result<Vec<u64>, String> {
        if compressed.is_empty() {
            return Err("compressed tokens must not be empty".into());
        }
        if pad < 0 {
            return Err(format!("pad id {pad} must be non-negative"));
        }
        Ok(self.layout.hash(compressed, 0, pad, &self.multipliers))
    }

    fn coop_overflows_before(&self) -> Result<Option<u64>, String> {
        if self.engine.coop_matmul_active() {
            let count = pollster::block_on(self.engine.coop_f16_overflows(&self.ctx))
                .map_err(|e| e.to_string())?;
            Ok(Some(count))
        } else {
            Ok(None)
        }
    }

    fn coop_overflowed(&self, before: Option<u64>) -> Result<bool, String> {
        let Some(before) = before else {
            return Ok(false);
        };
        if !self.engine.coop_matmul_active() {
            return Ok(false);
        }
        let now = pollster::block_on(self.engine.coop_f16_overflows(&self.ctx))
            .map_err(|e| e.to_string())?;
        let grown = now.saturating_sub(before);
        if grown == 0 {
            return Ok(false);
        }
        self.engine.disable_coop();
        log::warn!(
            "{grown} values exceeded the f16 range in cooperative matmuls; disabling cooperative kernels and retrying on f32"
        );
        Ok(true)
    }

    /// The logits of every row after the last layer.
    ///
    /// # Errors
    /// What the device refuses, when `handed` is not at the final layer, when the output
    /// exceeds the device's storage-binding limit, and when this run of layers is not the last.
    pub fn logits(&self, handed: &Handed) -> Result<UnifiedTensor, String> {
        let before = self.coop_overflows_before()?;
        let result = self.logits_inner(handed);
        if self.coop_overflowed(before)? {
            return self.logits_inner(handed);
        }
        result
    }

    fn logits_inner(&self, handed: &Handed) -> Result<UnifiedTensor, String> {
        let (norm, head) = self.head.as_ref().ok_or("these are not the last layers")?;
        if handed.next_layer != self.config.n_layers {
            return Err(format!(
                "handed state is for layer {}, expected final layer {}",
                handed.next_layer, self.config.n_layers
            ));
        }
        let rows = self.checked_rows(handed)?;
        let logit_elems = rows
            .checked_mul(self.config.vocab_size)
            .ok_or_else(|| "deepseek logits size overflow".to_string())?;
        let logit_bytes = (logit_elems as u64)
            .checked_mul(4)
            .ok_or_else(|| "deepseek logits byte size overflow".to_string())?;
        self.ctx
            .check_storage_binding_bytes(logit_bytes, "deepseek logits output")?;
        let (s, stream, mixes) = self.take(handed)?;
        let merged = (&mixes, norm);
        let x = self.engine.deepseek_merge(&self.ctx, &s, &stream, merged)?;
        self.product(&x, head)
    }

    fn checked_rows(&self, h: &Handed) -> Result<usize, String> {
        if h.mixes.is_empty() || !h.mixes.len().is_multiple_of(DEEPSEEK_MIXES) {
            return Err(format!(
                "handed mixes has {} values, expected a non-zero multiple of {DEEPSEEK_MIXES}",
                h.mixes.len()
            ));
        }
        let rows = h.mixes.len() / DEEPSEEK_MIXES;
        let expected_stream = rows
            .checked_mul(DEEPSEEK_COPIES)
            .and_then(|n| n.checked_mul(self.config.dim))
            .ok_or_else(|| "deepseek stream size overflow".to_string())?;
        if h.stream.len() != expected_stream {
            return Err(format!("{} values for {rows} rows", h.stream.len()));
        }
        Ok(rows)
    }

    /// The stream and the mixes on the device.
    fn take(&self, h: &Handed) -> Result<(DeepseekStream, UnifiedTensor, UnifiedTensor), String> {
        let rows = self.checked_rows(h)?;
        let dim = self.config.dim;
        let stream_bytes = (h.stream.len() as u64)
            .checked_mul(4)
            .ok_or_else(|| "deepseek stream byte size overflow".to_string())?;
        let mixes_bytes = (h.mixes.len() as u64)
            .checked_mul(4)
            .ok_or_else(|| "deepseek mixes byte size overflow".to_string())?;
        self.ctx
            .check_storage_binding_bytes(stream_bytes, "deepseek stream")?;
        self.ctx
            .check_storage_binding_bytes(mixes_bytes, "deepseek mixes")?;
        let s = DeepseekStream {
            rows,
            dim,
            eps: self.config.norm_eps,
        };
        let stream = UnifiedTensor::new(&self.ctx, &h.stream, &[rows, DEEPSEEK_COPIES, dim]);
        let mixes = UnifiedTensor::new(&self.ctx, &h.mixes, &[rows, DEEPSEEK_MIXES]);
        Ok((s, stream, mixes))
    }

    /// These layers on what the layers before handed over. `hashes` are those of the whole
    /// sequence ([`hashes`](Self::hashes)).
    ///
    /// # Errors
    /// What the device refuses, invalid `handed` or `hashes`, or a tensor of the checkpoint
    /// that cannot be read.
    pub fn run(
        &self,
        handed: Handed,
        hashes: &[u64],
        rounded: bool,
        see: &mut dyn FnMut(&str, Seen<'_>) -> Result<(), String>,
    ) -> Result<Handed, String> {
        no_grad(|| {
            let before = self.coop_overflows_before()?;
            let saved = before.is_some().then(|| handed.clone());
            let result = self.pass(handed, hashes, rounded, see);
            if self.coop_overflowed(before)? {
                if let Some(handed) = saved {
                    return self.pass(handed, hashes, rounded, see);
                }
            }
            result
        })
    }

    fn pass(
        &self,
        handed: Handed,
        hashes: &[u64],
        rounded: bool,
        see: &mut dyn FnMut(&str, Seen<'_>) -> Result<(), String>,
    ) -> Result<Handed, String> {
        let (ctx, engine, c) = (&self.ctx, &self.engine, &self.config);
        if handed.next_layer != self.first {
            return Err(format!(
                "handed state is for layer {}, expected layer {}",
                handed.next_layer, self.first
            ));
        }
        let (s, stream, mut before) = self.take(&handed)?;
        let expected_hashes = s
            .rows
            .checked_mul(c.engram_layer_ids.len())
            .and_then(|n| n.checked_mul(self.layout.cols()))
            .ok_or_else(|| "deepseek hash count overflow".to_string())?;
        if hashes.len() != expected_hashes {
            return Err(format!(
                "expected {expected_hashes} hash ids for {} rows, got {}",
                s.rows,
                hashes.len()
            ));
        }
        if !handed.choice.is_empty() && handed.choice.len() != s.rows {
            return Err(format!(
                "handed choice has {} rows, expected {}",
                handed.choice.len(),
                s.rows
            ));
        }
        let upload_shared = |pair: Option<(usize, Vec<f32>)>,
                             width: usize,
                             what: &str|
         -> Result<Option<UnifiedTensor>, String> {
            let Some((places, values)) = pair else {
                return Ok(None);
            };
            let elems = places
                .checked_mul(width)
                .ok_or_else(|| format!("{what}: size overflow"))?;
            if places == 0 || values.len() != elems {
                return Err(format!(
                    "{what}: got {} values for {places} x {width}",
                    values.len()
                ));
            }
            let bytes = (values.len() as u64)
                .checked_mul(4)
                .ok_or_else(|| format!("{what}: byte size overflow"))?;
            ctx.check_storage_binding_bytes(bytes, what)?;
            Ok(Some(UnifiedTensor::new(ctx, &values, &[places, width])))
        };
        let store_places = handed.store.as_ref().map(|(places, _)| *places);
        if let (Some(kept), Some(places)) = (&handed.candidates, store_places) {
            let expected = s
                .rows
                .checked_mul(places)
                .ok_or_else(|| "handed candidates size overflow".to_string())?;
            if kept.len() != expected {
                return Err(format!(
                    "handed candidates has {} entries, expected {expected}",
                    kept.len()
                ));
            }
        }
        let mut shared = Shared {
            store: upload_shared(handed.store, c.head_dim, "handed store")?,
            keys: upload_shared(handed.keys, c.index_head_dim, "handed keys")?,
            choice: handed.choice,
            candidates: handed.candidates,
        };
        for (l, layer) in (self.first..).zip(&self.layers) {
            let name = |what: &str| format!("layers.{l}.{what}");
            if let Some((project, weight)) = &layer.lookup {
                let found = self.product(&self.look_up(l, hashes, s.rows)?, project)?;
                engine.deepseek_lookup(ctx, &s, (&found, weight), &stream)?;
                see(&name("after_lookup"), Seen::Tensor(&stream))?;
            }
            let steer = (c.hc_sinkhorn_iters, c.hc_eps);
            let [attention, experts] = &layer.mixes;
            let mixes = |of: &(UnifiedTensor, UnifiedTensor)| {
                engine.deepseek_mixes(ctx, &s, &stream, (&of.0, &of.1), steer)
            };
            let now = mixes(attention)?;
            let x = engine.deepseek_merge(ctx, &s, &stream, (&before, &layer.attn_norm))?;
            let x = self.attend(l, layer, &x, rounded, &mut shared)?;
            if layer.index.is_some() {
                see(&name("choice"), Seen::Choice(&shared.choice))?;
            }
            see(&name("attention"), Seen::Tensor(&x))?;
            engine.deepseek_spread(ctx, &s, (&x, &now), &stream)?;
            let after = mixes(experts)?;
            let x = engine.deepseek_merge(ctx, &s, &stream, (&now, &layer.ffn_norm))?;
            let x = self.run_experts(l, layer, &x)?;
            see(&name("experts"), Seen::Tensor(&x))?;
            engine.deepseek_spread(ctx, &s, (&x, &after), &stream)?;
            see(&name("out"), Seen::Tensor(&stream))?;
            before = after;
        }
        let host = |t: Option<UnifiedTensor>| -> Result<Option<(usize, Vec<f32>)>, String> {
            t.map(|t| Ok((t.shape[0], self.read(&t)?))).transpose()
        };
        Ok(Handed {
            next_layer: self.first + self.layers.len(),
            stream: self.read(&stream)?,
            mixes: self.read(&before)?,
            store: host(shared.store)?,
            keys: host(shared.keys)?,
            choice: shared.choice,
            candidates: shared.candidates,
        })
    }

    /// `x` (`[rows, in]`) times a weight.
    fn product(&self, x: &UnifiedTensor, weight: &Weight) -> Result<UnifiedTensor, String> {
        let rows = *x
            .shape
            .first()
            .ok_or_else(|| "deepseek product input has empty shape".to_string())?;
        self.ctx
            .check_storage_buffer(x.buffer(), "deepseek product input")?;
        let mut total_cols = 0usize;
        for w in &weight.0 {
            self.ctx
                .check_storage_buffer(w.buffer(), "deepseek product weight")?;
            let cols = *w
                .shape
                .get(1)
                .ok_or_else(|| format!("deepseek product weight has shape {:?}", w.shape))?;
            let part_bytes = (rows as u64)
                .checked_mul(cols as u64)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| "deepseek product output byte size overflow".to_string())?;
            self.ctx
                .check_storage_binding_bytes(part_bytes, "deepseek product output part")?;
            total_cols = total_cols
                .checked_add(cols)
                .ok_or_else(|| "deepseek product width overflow".to_string())?;
        }
        let total_bytes = (rows as u64)
            .checked_mul(total_cols as u64)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "deepseek product output byte size overflow".to_string())?;
        self.ctx
            .check_storage_binding_bytes(total_bytes, "deepseek product output")?;
        let part = |weight: &UnifiedTensor| {
            let out = UnifiedTensor::empty(&self.ctx, &[rows, weight.shape[1]]);
            let store = Epilogue::STORE;
            self.engine.matmul_into(&self.ctx, x, weight, &out, store);
            out
        };
        if let [whole] = &weight.0[..] {
            return Ok(part(whole));
        }
        let frozen = |t: UnifiedTensor| Tensor::frozen(self.ctx.clone(), t);
        let parts: Vec<Tensor> = weight.0.iter().map(|w| frozen(part(w))).collect();
        let joined = join_columns(&self.engine, &frozen(x.clone()), &parts);
        Ok((*joined.data).clone())
    }

    fn normed(&self, norm: &RMSNorm, x: UnifiedTensor) -> UnifiedTensor {
        let out = norm.forward(&self.engine, &Tensor::frozen(self.ctx.clone(), x));
        (*out.data).clone()
    }

    fn read(&self, t: &UnifiedTensor) -> Result<Vec<f32>, String> {
        pollster::block_on(t.to_vec(&self.ctx)).map_err(|e| e.to_string())
    }

    /// The cosines and sines of the angles at `positions`, for a layer with a store or one
    /// without.
    fn angles(&self, positions: impl Iterator<Item = usize>, store: bool) -> UnifiedTensor {
        let table = angles(&self.config, positions, store);
        let shape = [
            table.len() / self.config.rope_head_dim,
            self.config.rope_head_dim,
        ];
        UnifiedTensor::new(&self.ctx, &table, &shape)
    }

    /// Turns the ends of `vectors` (`[rows, .., dim]`) by the angles of their rows.
    fn turn(
        &self,
        vectors: &UnifiedTensor,
        table: &UnifiedTensor,
        back: bool,
    ) -> Result<(), String> {
        let rows = table.shape[0];
        let dim = vectors.shape.last().copied().unwrap_or(0);
        let all: usize = vectors.shape.iter().product();
        let v = DeepseekVectors {
            rows,
            each: all / rows.max(1) / dim.max(1),
            dim,
            turned: self.config.rope_head_dim,
        };
        self.engine
            .deepseek_turn(&self.ctx, &v, (table, back), vectors)
    }

    fn attend(
        &self,
        l: usize,
        layer: &Layer,
        x: &UnifiedTensor,
        rounded: bool,
        shared: &mut Shared,
    ) -> Result<UnifiedTensor, String> {
        let (ctx, engine, c) = (&self.ctx, &self.engine, &self.config);
        let (rows, ratio) = (x.shape[0], c.compress_ratios[l]);
        let turns = self.angles(0..rows, ratio > 0);
        let round = |format, t: &UnifiedTensor| match rounded {
            true => engine.deepseek_round(ctx, format, t),
            false => Ok(()),
        };
        let qr = self.normed(&layer.q_norm, self.product(x, &layer.wq_a)?);
        let mut q = self.product(&qr, &layer.wq_b)?;
        q.shape = vec![rows, c.n_heads, c.head_dim];
        self.turn(&q, &turns, false)?;
        let window = self.normed(&layer.kv_norm, self.product(x, &layer.wkv)?);
        self.turn(&window, &turns, false)?;
        round(DeepseekRounding::Fp8, &window)?;
        let store_places = rows.checked_div(ratio).unwrap_or(0);
        if ratio > 0 && store_places > 0 {
            let mut made = None;
            if let Some((values, gates, norm)) = &layer.store {
                let mut v = self.product(x, values)?;
                if let Some(gates) = gates {
                    let g = self.product(x, gates)?;
                    v = engine.deepseek_pool(ctx, (&v, &g), ratio)?;
                }
                made = Some(self.normed(norm, v));
            }
            // A place of the store stands at the first position of its group.
            let firsts = self.angles((0..store_places).map(|p| p * ratio), true);
            if let Some(index) = &layer.index {
                if let (Some((wk, norm)), Some(made)) = (&index.keys, &made) {
                    let keys = self.normed(norm, self.product(made, wk)?);
                    self.turn(&keys, &firsts, false)?;
                    round(DeepseekRounding::Fp4, &keys)?;
                    shared.keys = Some(keys);
                }
                let mut q = self.product(&qr, &index.wq_b)?;
                q.shape = vec![rows, c.index_n_heads, c.index_head_dim];
                self.turn(&q, &turns, false)?;
                round(DeepseekRounding::Fp4, &q)?;
                let scale = ((c.index_head_dim * c.index_n_heads) as f32).sqrt().recip();
                let by_head = self.product(x, &index.by_head)?;
                let by_head = Tensor::frozen(ctx.clone(), by_head);
                let by_head = Tensor::scale(&by_head, scale, engine);
                let keys = shared.keys.as_ref().ok_or("an index without keys")?;
                let scores = engine.deepseek_index_scores(ctx, (&q, &by_head.data), keys)?;
                let scores = self.read(&scores)?;
                shared.choice = choose(c, l, &scores, rows, &mut shared.candidates);
            }
            if let Some(made) = made {
                self.turn(&made, &firsts, false)?;
                round(DeepseekRounding::Fp4ByFp8, &made)?;
                shared.store = Some(made);
            }
        } else if ratio > 0 {
            shared.store = None;
            shared.keys = None;
            shared.choice.clear();
            shared.candidates = None;
        }
        let from = if ratio > 0 && store_places > 0 {
            &shared.choice[..]
        } else {
            &[]
        };
        let table = places(c.window_size, rows, from);
        let table_bytes = (table.len() as u64)
            .checked_mul(4)
            .ok_or_else(|| "deepseek attend table byte size overflow".to_string())?;
        ctx.check_storage_binding_bytes(table_bytes, "deepseek attend table")?;
        let table = UnifiedTensor::from_u32(ctx, &table, &[rows, table.len() / rows]);
        let store = shared
            .store
            .as_ref()
            .filter(|_| ratio > 0 && store_places > 0);
        let o = engine.deepseek_attend(ctx, (&q, &layer.sinks), (&window, store), &table)?;
        self.turn(&o, &turns, true)?;
        // Every group of heads has a projection of its own.
        let width = c.n_heads * c.head_dim / c.o_groups;
        let part_bytes = (rows as u64)
            .checked_mul(width as u64)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "deepseek attention group part overflow".to_string())?;
        ctx.check_storage_binding_bytes(part_bytes, "deepseek attention group part")?;
        let mut parts = Vec::with_capacity(layer.wo_a.len());
        for (g, weight) in layer.wo_a.iter().enumerate() {
            let part = UnifiedTensor::empty(ctx, &[rows, width]);
            for row in 0..rows {
                let from = (row * c.o_groups + g) * width * 4;
                engine.copy_tensor_slice(ctx, &o, from, &part, row * width * 4, width * 4);
            }
            parts.push(Tensor::frozen(ctx.clone(), self.product(&part, weight)?));
        }
        let first = parts.first().ok_or("no groups of heads")?;
        let joined = join_columns(engine, first, &parts);
        self.product(&joined.data, &layer.wo_b)
    }

    /// The experts of layer `l` on every row of `x`.
    fn run_experts(
        &self,
        l: usize,
        layer: &Layer,
        x: &UnifiedTensor,
    ) -> Result<UnifiedTensor, String> {
        let (ctx, c) = (&self.ctx, &self.config);
        let logits = self.read(&self.product(x, &layer.router)?)?;
        ctx.check_storage_buffer(x.buffer(), "deepseek experts output")?;
        let out = UnifiedTensor::empty(ctx, &x.shape);
        for (row, logits) in logits.chunks(c.n_routed_experts).enumerate() {
            let k = c.n_activated_experts;
            let route = moe_route_sqrt_softplus(logits, &layer.bias, k, c.route_scale)?;
            let experts = &layer.experts;
            let places = self.place(l, experts, &route.experts)?;
            // The shared expert first, which takes a whole part.
            let one = UnifiedTensor::new(ctx, &[1.0], &[1]);
            let engine = &self.engine;
            engine.moe_experts(ctx, &experts.shared, x, row, &[0], &one, &out, false)?;
            for (buffer, slots) in experts.routed.iter().enumerate() {
                let here = places.iter().zip(&route.weights);
                let here = here.filter(|((of, _), _)| *of == buffer);
                let (ids, weights): (Vec<u32>, Vec<f32>) =
                    here.map(|((_, slot), w)| (*slot, *w)).unzip();
                if ids.is_empty() {
                    continue;
                }
                let weights = UnifiedTensor::new(ctx, &weights, &[weights.len()]);
                engine.moe_experts(ctx, slots, x, row, &ids, &weights, &out, true)?;
            }
        }
        Ok(out)
    }

    /// The buffer and the slot of each of the routed experts `wanted` of layer `l`, which are
    /// read from the checkpoint where no slot has them, into the slots that were used longest
    /// ago.
    fn place(
        &self,
        l: usize,
        experts: &Experts,
        wanted: &[u32],
    ) -> Result<Vec<(usize, u32)>, String> {
        let mut held = experts.held.lock().unwrap_or_else(PoisonError::into_inner);
        let used = held.iter().flatten().map(|(_, at)| *at).max();
        let now = used.unwrap_or(0) + 1;
        for slot in held.iter_mut().flatten() {
            if wanted.contains(&slot.0) {
                slot.1 = now;
            }
        }
        let mut places = Vec::with_capacity(wanted.len());
        let each = experts.routed.first().map_or(1, ExpertSlots::slots);
        let place = |slot: usize| (slot / each, (slot % each) as u32);
        for &expert in wanted {
            let has = |slot: &Option<(u32, u64)>| slot.is_some_and(|(e, _)| e == expert);
            if let Some(slot) = held.iter().position(has) {
                places.push(place(slot));
                continue;
            }
            let oldest = |slot: &usize| held[*slot].map_or(0, |(_, at)| at);
            let slot = (0..held.len()).min_by_key(oldest).ok_or("no slots")?;
            // The write joins the recorded work, which still reads the expert that goes.
            let reader = Reader(&self.ctx, &self.checkpoint);
            let name = |w: &str| format!("layers.{l}.ffn.experts.{expert}.{w}.weight");
            let (buffer, at) = place(slot);
            reader.expert(&experts.routed[buffer], at as usize, name)?;
            held[slot] = Some((expert, now));
            places.push((buffer, at));
        }
        Ok(places)
    }

    /// The rows of the table of layer `l` for the n-grams that end at each of `rows` rows,
    /// side by side.
    fn look_up(&self, l: usize, hashes: &[u64], rows: usize) -> Result<UnifiedTensor, String> {
        let (cols, all) = (self.layout.cols(), &self.config.engram_layer_ids);
        let of = all
            .iter()
            .position(|&id| id == l)
            .ok_or_else(|| format!("layer {l} has no engram table"))?;
        let stride = all
            .len()
            .checked_mul(cols)
            .ok_or_else(|| "engram hash stride overflow".to_string())?;
        let want_hashes = rows
            .checked_mul(stride)
            .ok_or_else(|| "engram hash count overflow".to_string())?;
        if hashes.len() != want_hashes {
            return Err(format!(
                "expected {want_hashes} hash ids for {rows} rows, got {}",
                hashes.len()
            ));
        }
        let ids: Vec<u64> = hashes
            .chunks_exact(stride)
            .flat_map(|r| r[of * cols..][..cols].iter().copied())
            .collect();
        let found = self.checkpoint.rows(&table(l), &ids)?;
        let width = cols
            .checked_mul(self.config.engram_head_dim)
            .ok_or_else(|| "engram lookup width overflow".to_string())?;
        let expected_elems = rows
            .checked_mul(width)
            .ok_or_else(|| "engram lookup size overflow".to_string())?;
        if found.len() != expected_elems {
            return Err(format!(
                "engram lookup returned {} values, expected {expected_elems}",
                found.len()
            ));
        }
        let bytes = (found.len() as u64)
            .checked_mul(4)
            .ok_or_else(|| "engram lookup byte size overflow".to_string())?;
        self.ctx
            .check_storage_binding_bytes(bytes, "deepseek engram lookup")?;
        Ok(UnifiedTensor::new(&self.ctx, &found, &[rows, width]))
    }
}

/// The name of a layer's lookup table.
fn table(l: usize) -> String {
    format!("layers.{l}.engram.embed.weight")
}

/// Holds the shapes of every weight of `layers` against the settings.
fn shapes(checkpoint: &MxCheckpoint, c: &TextConfig, layers: Range<usize>) -> Result<(), String> {
    let mut want = vec![("embed.weight".to_string(), vec![c.vocab_size, c.dim])];
    if layers.end == c.n_layers {
        want.push(("head.weight".into(), vec![c.vocab_size, c.dim]));
        want.push(("norm.weight".into(), vec![c.dim]));
    }
    let (query, inner) = (c.n_heads * c.head_dim, c.o_groups * c.o_lora_rank);
    let engram_cols = c
        .engram_max_ngram_size
        .saturating_sub(1)
        .checked_mul(c.engram_n_heads)
        .ok_or_else(|| "engram column count overflow".to_string())?;
    for l in layers {
        let mut add =
            |name: &str, shape: &[usize]| want.push((format!("layers.{l}.{name}"), shape.to_vec()));
        add("attn.attn_sink", &[c.n_heads]);
        add("attn.wq_a.weight", &[c.q_lora_rank, c.dim]);
        add("attn.q_norm.weight", &[c.q_lora_rank]);
        add("attn.wq_b.weight", &[query, c.q_lora_rank]);
        add("attn.wkv.weight", &[c.head_dim, c.dim]);
        add("attn.kv_norm.weight", &[c.head_dim]);
        add("attn.wo_a.weight", &[inner, query / c.o_groups]);
        add("attn.wo_b.weight", &[c.dim, inner]);
        let makes = c.kv_source_layers.contains(&l);
        if makes {
            add("attn.compressor.wkv.weight", &[c.head_dim, c.dim]);
            add("attn.compressor.norm.weight", &[c.head_dim]);
            if c.compress_ratios[l] > 1 {
                add("attn.compressor.wgate.weight", &[c.head_dim, c.dim]);
            }
        }
        if c.index_source_layers.contains(&l) {
            add(
                "attn.indexer.wq_b.weight",
                &[c.index_n_heads * c.index_head_dim, c.q_lora_rank],
            );
            add(
                "attn.indexer.weights_proj.weight",
                &[c.index_n_heads, c.dim],
            );
            if makes {
                add("attn.indexer.wk.weight", &[c.index_head_dim, c.head_dim]);
                add("attn.indexer.k_norm.weight", &[c.index_head_dim]);
            }
        }
        add("ffn.gate.weight", &[c.n_routed_experts, c.dim]);
        add("ffn.gate.bias", &[c.n_routed_experts]);
        add("attn_norm.weight", &[c.dim]);
        add("ffn_norm.weight", &[c.dim]);
        let experts = (0..c.n_routed_experts).map(|e| format!("experts.{e}"));
        for of in experts.chain(["shared_experts".to_string()]) {
            add(&format!("ffn.{of}.w1.weight"), &[c.moe_inter_dim, c.dim]);
            add(&format!("ffn.{of}.w3.weight"), &[c.moe_inter_dim, c.dim]);
            add(&format!("ffn.{of}.w2.weight"), &[c.dim, c.moe_inter_dim]);
        }
        for part in ["attn", "ffn"] {
            add(
                &format!("hc_{part}_fn"),
                &[DEEPSEEK_MIXES, c.hc_mult * c.dim],
            );
            add(&format!("hc_{part}_scale"), &[3]);
            add(&format!("hc_{part}_base"), &[DEEPSEEK_MIXES]);
        }
        if c.engram_layer_ids.contains(&l) {
            let embed_name = table(l);
            let embed_shape = checkpoint
                .shape(&embed_name)
                .ok_or_else(|| format!("{embed_name} is missing"))?;
            let &[rows, width] = &embed_shape[..] else {
                return Err(format!(
                    "{embed_name} has shape {embed_shape:?}, expected [rows, {}]",
                    c.engram_head_dim
                ));
            };
            if rows == 0 || width != c.engram_head_dim {
                return Err(format!(
                    "{embed_name} has shape {embed_shape:?}, expected [rows > 0, {}]",
                    c.engram_head_dim
                ));
            }
            add(
                "engram.wkv.weight",
                &[c.dim * (c.hc_mult + 1), engram_cols * c.engram_head_dim],
            );
            add("engram.q_weight", &[c.hc_mult, c.dim]);
            add("engram.k_weight", &[c.hc_mult, c.dim]);
        }
    }
    for (name, want) in want {
        let shape = checkpoint
            .shape(&name)
            .ok_or_else(|| format!("{name} is missing"))?;
        if shape != want {
            return Err(format!("{name} has shape {shape:?} and not {want:?}"));
        }
    }
    Ok(())
}

fn layer(r: &Reader<'_>, c: &TextConfig, l: usize, experts: usize) -> Result<Layer, String> {
    let n = |what: &str| format!("layers.{l}.{what}");
    let attn = |what: &str| format!("layers.{l}.attn.{what}");
    let mixes = |part: &str| -> Result<_, String> {
        let projection = r.tensor(&n(&format!("hc_{part}_fn")))?;
        let mut coefficients = r.values(&n(&format!("hc_{part}_scale")))?.0;
        coefficients.push(0.0);
        coefficients.extend(r.values(&n(&format!("hc_{part}_base")))?.0);
        let shape = [coefficients.len()];
        Ok((projection, UnifiedTensor::new(r.0, &coefficients, &shape)))
    };
    let makes = c.kv_source_layers.contains(&l);
    let store = makes.then(|| {
        let gates = (c.compress_ratios[l] > 1).then(|| r.weight(&attn("compressor.wgate.weight")));
        let norm = r.norm(&attn("compressor.norm.weight"), c.norm_eps)?;
        Ok::<_, String>((
            r.weight(&attn("compressor.wkv.weight"))?,
            gates.transpose()?,
            norm,
        ))
    });
    let index = c.index_source_layers.contains(&l).then(|| {
        let keys = makes.then(|| {
            let norm = r.norm(&attn("indexer.k_norm.weight"), c.norm_eps)?;
            Ok::<_, String>((r.weight(&attn("indexer.wk.weight"))?, norm))
        });
        Ok::<_, String>(Index {
            wq_b: r.weight(&attn("indexer.wq_b.weight"))?,
            by_head: r.weight(&attn("indexer.weights_proj.weight"))?,
            keys: keys.transpose()?,
        })
    });
    let lookup = c.engram_layer_ids.contains(&l).then(|| {
        let q = r.values(&n("engram.q_weight"))?.0;
        let k = r.values(&n("engram.k_weight"))?.0;
        let weight: Vec<f32> = q.iter().zip(k).map(|(q, k)| q * k).collect();
        let weight = UnifiedTensor::new(r.0, &weight, &[c.hc_mult, c.dim]);
        Ok::<_, String>((r.weight(&n("engram.wkv.weight"))?, weight))
    });
    let experts = Experts::new(r, c, l, experts)?;
    Ok(Layer {
        attn_norm: r.tensor(&n("attn_norm.weight"))?,
        ffn_norm: r.tensor(&n("ffn_norm.weight"))?,
        mixes: [mixes("attn")?, mixes("ffn")?],
        sinks: r.tensor(&attn("attn_sink"))?,
        wq_a: r.weight(&attn("wq_a.weight"))?,
        q_norm: r.norm(&attn("q_norm.weight"), c.norm_eps)?,
        wq_b: r.weight(&attn("wq_b.weight"))?,
        wkv: r.weight(&attn("wkv.weight"))?,
        kv_norm: r.norm(&attn("kv_norm.weight"), c.norm_eps)?,
        wo_a: r.weights(&attn("wo_a.weight"), c.o_groups)?,
        wo_b: r.weight(&attn("wo_b.weight"))?,
        store: store.transpose()?,
        index: index.transpose()?,
        router: r.weight_f32(&n("ffn.gate.weight"))?,
        bias: r.values(&n("ffn.gate.bias"))?.0,
        experts,
        lookup: lookup.transpose()?,
    })
}

/// A cosine and a sine for each pair of turned values at each of `positions`. A layer with
/// a store has a base frequency of its own, and there YaRN stretches the turns that take
/// longer than the context of the training.
fn angles(c: &TextConfig, positions: impl Iterator<Item = usize>, store: bool) -> Vec<f32> {
    let dim = c.rope_head_dim;
    let theta = if store {
        c.compress_rope_theta
    } else {
        c.rope_theta
    };
    let mut speeds: Vec<f64> = (0..dim / 2)
        .map(|i| theta.powf(-((2 * i) as f64) / dim as f64))
        .collect();
    if store && c.original_seq_len > 0 {
        // The pair that makes so many turns over the context of the training.
        let at = |turns: f64| {
            let length = c.original_seq_len as f64 / (turns * std::f64::consts::TAU);
            dim as f64 * length.ln() / (2.0 * theta.ln())
        };
        let low = at(c.beta_fast).floor().max(0.0);
        let high = at(c.beta_slow).ceil().min((dim - 1) as f64);
        for (i, speed) in speeds.iter_mut().enumerate() {
            let slow = ((i as f64 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
            *speed = *speed / c.rope_factor * slow + *speed * (1.0 - slow);
        }
    }
    let turn = |p: usize| {
        let pair = move |speed: &f64| {
            let (sin, cos) = (p as f64 * speed).sin_cos();
            [cos as f32, sin as f32]
        };
        speeds.iter().flat_map(pair).collect::<Vec<f32>>()
    };
    positions.flat_map(turn).collect()
}

/// The places of the store that each row reads: the best `index_topk` of those whose group
/// is complete at the row, in the order of their positions. The layer
/// `candidate_source_layer` also chooses the best blocks, and the layers after it look into
/// those alone.
fn choose(
    c: &TextConfig,
    l: usize,
    scores: &[f32],
    rows: usize,
    candidates: &mut Option<Vec<bool>>,
) -> Vec<Vec<u32>> {
    let places = scores.len() / rows.max(1);
    let seen = |row: usize| ((row + 1) / c.compress_ratios[l]).min(places);
    let here = i64::try_from(l).unwrap_or(i64::MAX);
    if here == c.candidate_source_layer {
        let mut kept = Vec::with_capacity(scores.len());
        for (row, scores) in scores.chunks(places.max(1)).enumerate() {
            kept.extend(blocks(c, &scores[..seen(row)], places));
        }
        *candidates = Some(kept);
    }
    let second = c.candidate_source_layer >= 0 && here > c.candidate_source_layer;
    let candidates = candidates.as_ref();
    let left = |row: usize, place: usize| match candidates {
        Some(kept) if second => kept[row * places + place],
        _ => true,
    };
    let best = |(row, scores): (usize, &[f32])| {
        let mut order: Vec<usize> = (0..seen(row)).filter(|&p| left(row, p)).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        order.truncate(c.index_topk);
        order.sort_unstable();
        order.into_iter().map(|p| p as u32).collect()
    };
    scores.chunks(places.max(1)).enumerate().map(best).collect()
}

/// Which of `places` places lie in the `candidate_topk_blocks` best blocks, given the scores
/// of those that a row sees. A block is as good as its best place, and the newest one is
/// always in.
fn blocks(c: &TextConfig, seen: &[f32], places: usize) -> Vec<bool> {
    let size = c.candidate_block_size.max(1);
    let best = |block: &[f32]| block.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut order: Vec<(usize, f32)> = seen.chunks(size).map(best).enumerate().collect();
    if let Some(newest) = order.last_mut() {
        newest.1 = f32::INFINITY;
    }
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    order.truncate(c.candidate_topk_blocks);
    let mut kept = vec![false; places];
    for (block, _) in order {
        let end = ((block + 1) * size).min(places);
        kept[block * size..end].fill(true);
    }
    kept
}

/// The table of an attention: for each row the last `window` positions up to its own, and
/// its `choice` of the store.
fn places(window: usize, rows: usize, choice: &[Vec<u32>]) -> Vec<u32> {
    let chosen = choice.iter().map(Vec::len).max().unwrap_or(0);
    let near = window.min(rows);
    let mut table = Vec::with_capacity(rows * (near + chosen));
    for row in 0..rows {
        let first = (row + 1).saturating_sub(window);
        let end = table.len() + near + chosen;
        table.extend((first..=row).map(|p| p as u32));
        let of = choice.get(row).into_iter().flatten();
        table.extend(of.map(|place| place | DEEPSEEK_IN_STORE));
        table.resize(end, DEEPSEEK_NO_POSITION);
    }
    table
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn write_f32_checkpoint(tensors: &[(&str, &[usize])]) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "ferrotensor-ds-shapes-{}-{}.safetensors",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let (mut head, mut data) = (serde_json::Map::new(), Vec::new());
        for &(name, shape) in tensors {
            let nbytes = shape.iter().product::<usize>() * 4;
            let at = [data.len(), data.len() + nbytes];
            head.insert(
                name.to_string(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": at}),
            );
            data.resize(data.len() + nbytes, 0u8);
        }
        let head = serde_json::Value::Object(head).to_string();
        let size = (head.len() as u64).to_le_bytes();
        std::fs::write(&path, [&size[..], head.as_bytes(), &data].concat()).unwrap();
        path
    }

    #[test]
    fn shapes_rejects_every_swapped_or_misshapen_weight() {
        // Every 2D weight has distinct rows != cols so swapping axes always changes its shape.
        let cfg = TextConfig::read(
            r#"{"vocab_size": 48, "dim": 64, "n_layers": 1, "moe_inter_dim": 32,
            "n_routed_experts": 2, "n_activated_experts": 1, "route_scale": 1.5,
            "swiglu_limit": 10.0, "n_heads": 4, "head_dim": 24, "rope_head_dim": 16,
            "q_lora_rank": 32, "o_groups": 2, "o_lora_rank": 20, "norm_eps": 1e-6,
            "window_size": 4, "compress_ratios": [2], "kv_source_layers": [0],
            "index_source_layers": [0], "rope_theta": 10000, "compress_rope_theta": 160000,
            "original_seq_len": 16, "rope_factor": 16, "beta_fast": 32, "beta_slow": 1,
            "index_n_heads": 3, "index_head_dim": 16, "index_topk": 2,
            "candidate_source_layer": -1, "candidate_topk_blocks": 0, "candidate_block_size": 0,
            "hc_mult": 4, "hc_sinkhorn_iters": 4, "hc_eps": 1e-6, "engram_layer_ids": [0],
            "engram_max_ngram_size": 3, "engram_vocab_size": 20, "engram_n_heads": 2,
            "engram_head_dim": 12}"#,
        )
        .unwrap();
        let base: Vec<(&str, Vec<usize>)> = vec![
            ("embed.weight", vec![48, 64]),
            ("head.weight", vec![48, 64]),
            ("norm.weight", vec![64]),
            ("layers.0.attn.attn_sink", vec![4]),
            ("layers.0.attn.wq_a.weight", vec![32, 64]),
            ("layers.0.attn.q_norm.weight", vec![32]),
            ("layers.0.attn.wq_b.weight", vec![96, 32]),
            ("layers.0.attn.wkv.weight", vec![24, 64]),
            ("layers.0.attn.kv_norm.weight", vec![24]),
            ("layers.0.attn.wo_a.weight", vec![40, 48]),
            ("layers.0.attn.wo_b.weight", vec![64, 40]),
            ("layers.0.attn.compressor.wkv.weight", vec![24, 64]),
            ("layers.0.attn.compressor.wgate.weight", vec![24, 64]),
            ("layers.0.attn.compressor.norm.weight", vec![24]),
            ("layers.0.attn.indexer.wq_b.weight", vec![48, 32]),
            ("layers.0.attn.indexer.weights_proj.weight", vec![3, 64]),
            ("layers.0.attn.indexer.wk.weight", vec![16, 24]),
            ("layers.0.attn.indexer.k_norm.weight", vec![16]),
            ("layers.0.ffn.gate.weight", vec![2, 64]),
            ("layers.0.ffn.gate.bias", vec![2]),
            ("layers.0.attn_norm.weight", vec![64]),
            ("layers.0.ffn_norm.weight", vec![64]),
            ("layers.0.ffn.experts.0.w1.weight", vec![32, 64]),
            ("layers.0.ffn.experts.0.w3.weight", vec![32, 64]),
            ("layers.0.ffn.experts.0.w2.weight", vec![64, 32]),
            ("layers.0.ffn.experts.1.w1.weight", vec![32, 64]),
            ("layers.0.ffn.experts.1.w3.weight", vec![32, 64]),
            ("layers.0.ffn.experts.1.w2.weight", vec![64, 32]),
            ("layers.0.ffn.shared_experts.w1.weight", vec![32, 64]),
            ("layers.0.ffn.shared_experts.w3.weight", vec![32, 64]),
            ("layers.0.ffn.shared_experts.w2.weight", vec![64, 32]),
            ("layers.0.hc_attn_fn", vec![DEEPSEEK_MIXES, 256]),
            ("layers.0.hc_attn_scale", vec![3]),
            ("layers.0.hc_attn_base", vec![DEEPSEEK_MIXES]),
            ("layers.0.hc_ffn_fn", vec![DEEPSEEK_MIXES, 256]),
            ("layers.0.hc_ffn_scale", vec![3]),
            ("layers.0.hc_ffn_base", vec![DEEPSEEK_MIXES]),
            ("layers.0.engram.embed.weight", vec![120, 12]),
            ("layers.0.engram.wkv.weight", vec![320, 48]),
            ("layers.0.engram.q_weight", vec![4, 64]),
            ("layers.0.engram.k_weight", vec![4, 64]),
        ];

        fn as_slices<'a>(v: &'a [(&'static str, Vec<usize>)]) -> Vec<(&'static str, &'a [usize])> {
            v.iter().map(|(n, s)| (*n, s.as_slice())).collect()
        }
        let ok_path = write_f32_checkpoint(&as_slices(&base));
        let ok_cp = MxCheckpoint::open(&ok_path).unwrap();
        assert!(shapes(&ok_cp, &cfg, 0..1).is_ok());
        let _ = std::fs::remove_file(&ok_path);

        for idx in 0..base.len() {
            let (target, orig) = &base[idx];
            let bad_shape = match *orig.as_slice() {
                [r, c] => {
                    assert_ne!(r, c, "{target} must not be square in the swap test");
                    vec![c, r]
                }
                [n] => vec![n + 1],
                _ => unreachable!(),
            };
            let mut mutated = base.clone();
            mutated[idx].1 = bad_shape;
            let bad_path = write_f32_checkpoint(&as_slices(&mutated));
            let bad_cp = MxCheckpoint::open(&bad_path).unwrap();
            let err = shapes(&bad_cp, &cfg, 0..1).unwrap_err();
            let _ = std::fs::remove_file(&bad_path);
            assert!(err.contains(target), "expected {target} in {err}");
        }
    }
}
