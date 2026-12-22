//! The text model of DeepSeek-V4.1-Flash, one pass over a whole sequence.
//!
//! This is the first form of it, to have every layer right: it keeps no cache, reads the
//! index's scores and the router's back to choose on the host, and runs the experts token
//! by token. Its weights are the names of the released inference code.

use super::engram::EngramLayout;
use crate::muse::join_columns;
use crate::RMSNorm;
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{
    moe_route_sqrt_softplus, ComputeEngine, DType, DeepseekRounding, DeepseekStream,
    DeepseekVectors, Epilogue, ExpertSlots, UnifiedTensor, WgpuContext, DEEPSEEK_COPIES,
    DEEPSEEK_IN_STORE, DEEPSEEK_MIXES, DEEPSEEK_NO_POSITION,
};
use ferrotensor_loader::deepseek_config::TextConfig;
use ferrotensor_loader::WeightsContext;
use std::sync::Arc;

/// What a pass shows on its way, for a test.
pub enum Seen<'a> {
    /// A tensor of a layer.
    Tensor(&'a UnifiedTensor),
    /// The positions of the store that each row reads.
    Choice(&'a [Vec<u32>]),
}

struct Layer {
    attn_norm: UnifiedTensor,
    ffn_norm: UnifiedTensor,
    /// The projection and the coefficients of the mixes, for attention and the experts.
    mixes: [(UnifiedTensor, UnifiedTensor); 2],
    sinks: UnifiedTensor,
    wq_a: UnifiedTensor,
    q_norm: RMSNorm,
    wq_b: UnifiedTensor,
    wkv: UnifiedTensor,
    kv_norm: RMSNorm,
    /// The first half of the output projection, for each group of heads.
    wo_a: Vec<UnifiedTensor>,
    wo_b: UnifiedTensor,
    /// What pools the store, in a layer that makes one: values, gates and their norm.
    store: Option<(UnifiedTensor, Option<UnifiedTensor>, RMSNorm)>,
    index: Option<Index>,
    router: UnifiedTensor,
    bias: Vec<f32>,
    /// The routed experts, then the shared one.
    experts: ExpertSlots,
    lookup: Option<Lookup>,
}

struct Index {
    wq_b: UnifiedTensor,
    by_head: UnifiedTensor,
    /// The projection of the keys and their norm, in a layer that makes the store.
    keys: Option<(UnifiedTensor, RMSNorm)>,
}

struct Lookup {
    /// The table, which stays on the host.
    table: Vec<f32>,
    wkv: UnifiedTensor,
    weight: UnifiedTensor,
}

/// The text model.
pub struct DeepseekText {
    ctx: Arc<WgpuContext>,
    engine: Arc<ComputeEngine>,
    config: TextConfig,
    embed: Vec<f32>,
    layers: Vec<Layer>,
    norm: UnifiedTensor,
    head: UnifiedTensor,
    layout: EngramLayout,
    multipliers: Vec<Vec<i64>>,
}

/// What the layers hand down: the store and the index's keys of the last layer that made
/// them, and the last choice.
#[derive(Default)]
struct Shared {
    store: Option<UnifiedTensor>,
    keys: Option<UnifiedTensor>,
    choice: Vec<Vec<u32>>,
    /// Which positions the first of the two levels left, for each row.
    candidates: Option<Vec<bool>>,
}

/// Reads weights by name.
struct Reader<'a>(&'a Arc<WgpuContext>, &'a WeightsContext);

impl Reader<'_> {
    fn values(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), String> {
        let read = self.1.read_f32_tensor(name);
        read.map_err(|e| format!("{name}: {e}"))
    }

    /// A tensor as it is stored.
    fn tensor(&self, name: &str) -> Result<UnifiedTensor, String> {
        let (values, shape) = self.values(name)?;
        Ok(UnifiedTensor::new(self.0, &values, &shape))
    }

    /// A weight stored `[out, in]`, as products take it.
    fn weight(&self, name: &str) -> Result<UnifiedTensor, String> {
        let (values, shape) = self.values(name)?;
        let &[out, inputs] = &shape[..] else {
            return Err(format!("{name} has shape {shape:?}"));
        };
        let f32 = DType::FP32;
        Ok(UnifiedTensor::from_f32_transposed(
            self.0, &values, out, inputs, f32,
        ))
    }

    fn norm(&self, name: &str, eps: f32) -> Result<RMSNorm, String> {
        let weight = Tensor::frozen(self.0.clone(), self.tensor(name)?);
        Ok(RMSNorm::new(weight, eps))
    }
}

impl DeepseekText {
    /// Loads the model from decoded weights. `multipliers` has the odd numbers that each
    /// lookup layer hashes with, one for each look-back.
    ///
    /// # Errors
    /// A sentence that names a missing or misshapen tensor, or a setting this model cannot
    /// have.
    pub fn load(
        (ctx, engine): (&Arc<WgpuContext>, &Arc<ComputeEngine>),
        weights: &WeightsContext,
        config: TextConfig,
        multipliers: Vec<Vec<i64>>,
    ) -> Result<Self, String> {
        let c = &config;
        if c.hc_mult != DEEPSEEK_COPIES {
            return Err(format!("{} copies of the residual stream", c.hc_mult));
        }
        if c.compress_ratios.len() < c.n_layers {
            return Err(format!("{} layers, {:?}", c.n_layers, c.compress_ratios));
        }
        let r = Reader(ctx, weights);
        let layers: Result<Vec<Layer>, String> = (0..c.n_layers).map(|l| layer(&r, c, l)).collect();
        let layers = layers?;
        let tables = layers.iter().filter_map(|l| l.lookup.as_ref());
        let rows: Vec<u64> = tables
            .map(|t| (t.table.len() / c.engram_head_dim.max(1)) as u64)
            .collect();
        let layout = EngramLayout::new(
            &c.engram_layer_ids,
            c.engram_max_ngram_size,
            c.engram_n_heads,
            c.engram_vocab_size,
            &rows,
        )?;
        Ok(Self {
            ctx: ctx.clone(),
            engine: engine.clone(),
            embed: r.values("embed.weight")?.0,
            layers,
            norm: r.tensor("norm.weight")?,
            head: r.weight("head.weight")?,
            layout,
            multipliers,
            config,
        })
    }

    /// The logits (`[ids.len(), vocab]`) of `ids`, a sequence from its start. `compressed`
    /// has the tokens under the ids that n-grams are hashed over, `pad` the one that stands
    /// before the start. With `rounded` the keys and values that a cache would hold, and
    /// the index, are rounded to their formats. `see` gets what a test looks at.
    ///
    /// # Errors
    /// What the device refuses.
    pub fn forward(
        &self,
        ids: &[u32],
        (compressed, pad): (&[i64], i64),
        rounded: bool,
        see: &mut dyn FnMut(&str, Seen<'_>) -> Result<(), String>,
    ) -> Result<UnifiedTensor, String> {
        no_grad(|| self.pass(ids, (compressed, pad), rounded, see))
    }

    /// The rows that every n-gram has in the tables, `[ids][lookup layers][columns]`.
    #[doc(hidden)]
    pub fn hashes(&self, compressed: &[i64], pad: i64) -> Vec<u64> {
        self.layout.hash(compressed, 0, pad, &self.multipliers)
    }

    fn pass(
        &self,
        ids: &[u32],
        (compressed, pad): (&[i64], i64),
        rounded: bool,
        see: &mut dyn FnMut(&str, Seen<'_>) -> Result<(), String>,
    ) -> Result<UnifiedTensor, String> {
        let (ctx, engine, c) = (&self.ctx, &self.engine, &self.config);
        let (rows, dim) = (ids.len(), c.dim);
        let s = DeepseekStream {
            rows,
            dim,
            eps: c.norm_eps,
        };
        let mut start = Vec::with_capacity(rows * DEEPSEEK_COPIES * dim);
        for &id in ids {
            let row = &self.embed[id as usize * dim..][..dim];
            (0..DEEPSEEK_COPIES).for_each(|_| start.extend_from_slice(row));
        }
        let stream = UnifiedTensor::new(ctx, &start, &[rows, DEEPSEEK_COPIES, dim]);
        // The first sublayer reads the first copy.
        let mut one = vec![0.0; rows * DEEPSEEK_MIXES];
        one.chunks_mut(DEEPSEEK_MIXES).for_each(|row| row[0] = 1.0);
        let mut before = UnifiedTensor::new(ctx, &one, &[rows, DEEPSEEK_MIXES]);
        let hashes = self.hashes(compressed, pad);
        let mut shared = Shared::default();
        for (l, layer) in self.layers.iter().enumerate() {
            let name = |what: &str| format!("layers.{l}.{what}");
            if let Some(lookup) = &layer.lookup {
                let of = c.engram_layer_ids.iter().position(|&id| id == l);
                let found = self.look_up(lookup, &hashes, (rows, of.unwrap_or(0)))?;
                engine.deepseek_lookup(ctx, &s, (&found, &lookup.weight), &stream)?;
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
            let x = self.run_experts(layer, &x)?;
            see(&name("experts"), Seen::Tensor(&x))?;
            engine.deepseek_spread(ctx, &s, (&x, &after), &stream)?;
            see(&name("out"), Seen::Tensor(&stream))?;
            before = after;
        }
        let x = engine.deepseek_merge(ctx, &s, &stream, (&before, &self.norm))?;
        Ok(self.product(&x, &self.head))
    }

    /// `x` (`[rows, in]`) times a weight (`[in, out]`).
    fn product(&self, x: &UnifiedTensor, weight: &UnifiedTensor) -> UnifiedTensor {
        let out = UnifiedTensor::empty(&self.ctx, &[x.shape[0], weight.shape[1]]);
        self.engine
            .matmul_into(&self.ctx, x, weight, &out, Epilogue::STORE);
        out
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
        let qr = self.normed(&layer.q_norm, self.product(x, &layer.wq_a));
        let mut q = self.product(&qr, &layer.wq_b);
        q.shape = vec![rows, c.n_heads, c.head_dim];
        self.turn(&q, &turns, false)?;
        let window = self.normed(&layer.kv_norm, self.product(x, &layer.wkv));
        self.turn(&window, &turns, false)?;
        round(DeepseekRounding::Fp8, &window)?;
        if ratio > 0 {
            let mut made = None;
            if let Some((values, gates, norm)) = &layer.store {
                let mut v = self.product(x, values);
                if let Some(gates) = gates {
                    v = engine.deepseek_pool(ctx, (&v, &self.product(x, gates)), ratio)?;
                }
                made = Some(self.normed(norm, v));
            }
            // A place of the store stands at the first position of its group.
            let places = rows / ratio;
            let firsts = self.angles((0..places).map(|p| p * ratio), true);
            if let Some(index) = &layer.index {
                if let (Some((wk, norm)), Some(made)) = (&index.keys, &made) {
                    let keys = self.normed(norm, self.product(made, wk));
                    self.turn(&keys, &firsts, false)?;
                    round(DeepseekRounding::Fp4, &keys)?;
                    shared.keys = Some(keys);
                }
                let mut q = self.product(&qr, &index.wq_b);
                q.shape = vec![rows, c.index_n_heads, c.index_head_dim];
                self.turn(&q, &turns, false)?;
                round(DeepseekRounding::Fp4, &q)?;
                let scale = ((c.index_head_dim * c.index_n_heads) as f32).sqrt().recip();
                let by_head = self.product(x, &index.by_head);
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
        }
        let from = if ratio > 0 { &shared.choice[..] } else { &[] };
        let table = places(c.window_size, rows, from);
        let table = UnifiedTensor::from_u32(ctx, &table, &[rows, table.len() / rows]);
        let store = shared.store.as_ref().filter(|_| ratio > 0);
        let o = engine.deepseek_attend(ctx, (&q, &layer.sinks), (&window, store), &table)?;
        self.turn(&o, &turns, true)?;
        // Every group of heads has a projection of its own.
        let width = c.n_heads * c.head_dim / c.o_groups;
        let parts = layer.wo_a.iter().enumerate().map(|(g, weight)| {
            let part = UnifiedTensor::empty(ctx, &[rows, width]);
            for row in 0..rows {
                let from = (row * c.o_groups + g) * width * 4;
                engine.copy_tensor_slice(ctx, &o, from, &part, row * width * 4, width * 4);
            }
            Tensor::frozen(ctx.clone(), self.product(&part, weight))
        });
        let parts: Vec<Tensor> = parts.collect();
        let first = parts.first().ok_or("no groups of heads")?;
        let joined = join_columns(engine, first, &parts);
        Ok(self.product(&joined.data, &layer.wo_b))
    }

    /// The experts of a layer on every row of `x`.
    fn run_experts(&self, layer: &Layer, x: &UnifiedTensor) -> Result<UnifiedTensor, String> {
        let (ctx, c) = (&self.ctx, &self.config);
        let logits = self.read(&self.product(x, &layer.router))?;
        let out = UnifiedTensor::empty(ctx, &x.shape);
        for (row, logits) in logits.chunks(c.n_routed_experts).enumerate() {
            let k = c.n_activated_experts;
            let mut route = moe_route_sqrt_softplus(logits, &layer.bias, k, c.route_scale)?;
            // The shared expert has the last slot and takes a whole part.
            route.experts.push(c.n_routed_experts as u32);
            route.weights.push(1.0);
            let weights = UnifiedTensor::new(ctx, &route.weights, &[route.weights.len()]);
            let slots = &layer.experts;
            self.engine
                .moe_experts(ctx, slots, x, row, &route.experts, &weights, &out, false)?;
        }
        Ok(out)
    }

    /// The keys and the value that the n-grams ending at every row have in the table of
    /// lookup layer `of`: `[rows, copies + 1, dim]`.
    fn look_up(
        &self,
        lookup: &Lookup,
        hashes: &[u64],
        (rows, of): (usize, usize),
    ) -> Result<UnifiedTensor, String> {
        let (cols, dim) = (self.layout.cols(), self.config.engram_head_dim);
        let mut found = Vec::with_capacity(rows * cols * dim);
        for row in hashes.chunks(self.layout.layers.len() * cols) {
            for &id in &row[of * cols..][..cols] {
                let id = usize::try_from(id).map_err(|e| e.to_string())?;
                found.extend_from_slice(&lookup.table[id * dim..][..dim]);
            }
        }
        let found = UnifiedTensor::new(&self.ctx, &found, &[rows, cols * dim]);
        Ok(self.product(&found, &lookup.wkv))
    }
}

fn layer(r: &Reader<'_>, c: &TextConfig, l: usize) -> Result<Layer, String> {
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
    let (wo_a, shape) = r.values(&attn("wo_a.weight"))?;
    let (rank, width) = (c.o_lora_rank, c.n_heads * c.head_dim / c.o_groups);
    if shape != [c.o_groups * rank, width] {
        return Err(format!(
            "the output projection of layer {l} has shape {shape:?}"
        ));
    }
    let of_group = |w: &[f32]| UnifiedTensor::from_f32_transposed(r.0, w, rank, width, DType::FP32);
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
        Ok::<_, String>(Lookup {
            table: r.values(&n("engram.embed.weight"))?.0,
            wkv: r.weight(&n("engram.wkv.weight"))?,
            weight: UnifiedTensor::new(r.0, &weight, &[c.hc_mult, c.dim]),
        })
    });
    let experts = ExpertSlots::new(r.0, c.n_routed_experts + 1, c.dim, c.moe_inter_dim)?
        .with_swiglu_limit(c.swiglu_limit)?;
    for slot in 0..=c.n_routed_experts {
        let of = |w: &str| match slot == c.n_routed_experts {
            true => n(&format!("ffn.shared_experts.{w}.weight")),
            false => n(&format!("ffn.experts.{slot}.{w}.weight")),
        };
        let mut gate_up = r.values(&of("w1"))?.0;
        gate_up.extend(r.values(&of("w3"))?.0);
        experts.write_expert_f32(r.0, slot, &gate_up, &r.values(&of("w2"))?.0)?;
    }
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
        wo_a: wo_a.chunks(rank * width).map(of_group).collect(),
        wo_b: r.weight(&attn("wo_b.weight"))?,
        store: store.transpose()?,
        index: index.transpose()?,
        router: r.weight(&n("ffn.gate.weight"))?,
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
