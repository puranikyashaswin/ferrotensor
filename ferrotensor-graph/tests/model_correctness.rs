//! Whole-model forward checks for the Llama-style decoder.
//!
//! A tiny random checkpoint is written to a temp dir and loaded through
//! [`Lfm2ModelBuilder`](ferrotensor_graph::model_builder::Lfm2ModelBuilder).
//! Its logits are compared with a plain f32 CPU implementation of the same
//! decoder written below from the math and the config (it calls no
//! Ferrotensor op), and with itself under changes that must not matter.
//!
//! These need a GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test --release -p ferrotensor-graph --test model_correctness -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::*;
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{DType, UnifiedTensor};
use ferrotensor_graph::lfm::{Lfm2LayerOp, Lfm2Model};
use ferrotensor_graph::model_builder::Lfm2ModelBuilder;
use ferrotensor_graph::{Embedding, FuseChoice, FuseSwitch, FusedMode, KvCacheDtype, Linear};
use ferrotensor_loader::{ModelLoader, WeightsContext};
use std::collections::HashMap;
use std::sync::Arc;

/// Tokens of the test prompt (every id is in the vocabulary).
const IDS: [u32; 8] = [3, 17, 5, 29, 0, 11, 23, 8];

/// Heads 64 wide, which the cooperative-matrix attention takes.
const WIDE: Sizes = Sizes {
    hidden: 128,
    heads: 2,
    kv_heads: 1,
    ffn: 128,
};

/// Logits agree with the CPU reference within this absolute error.
///
/// Both sides compute in f32 with the same weights, so they differ only in
/// summation order (blocked matmuls, online softmax) and in the GPU's
/// `exp`, `pow`, `sin` and `cos`. Each of those is off by a few f32 ulps
/// (about 1e-7 relative); through two layers the logits, which are of order
/// 1, move by about 1e-5. 1e-3 leaves plenty of room for that, while any
/// real mistake (wrong RoPE pairing or base, wrong epsilon, missing scale,
/// wrong head grouping, a lost residual) moves logits by 1e-2 or more.
const REFERENCE_TOL: f32 = 1e-3;

// ---------------------------------------------------------------------------
// CPU reference
// ---------------------------------------------------------------------------

fn get<'a>(weights: &'a Weights, name: &str) -> &'a [f32] {
    &weights
        .get(name)
        .unwrap_or_else(|| panic!("missing weight {name}"))
        .1
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `y = W x` for every row `x` of `rows`, with `W` in Hugging Face layout
/// `[out, in]`.
fn linear(rows: &[f32], w: &[f32], in_dim: usize) -> Vec<f32> {
    rows.chunks(in_dim)
        .flat_map(|x| w.chunks(in_dim).map(move |w_row| dot(x, w_row)))
        .collect()
}

/// `x / sqrt(mean(x^2) + eps) * g` for every row `x`.
fn rms_norm(rows: &[f32], g: &[f32], eps: f32) -> Vec<f32> {
    rows.chunks(g.len())
        .flat_map(|x| {
            let mean_square = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (mean_square + eps).sqrt();
            x.iter().zip(g).map(move |(v, w)| v * inv * w)
        })
        .collect()
}

/// Rotary embedding in the Llama "rotate half" form: inside each head, the
/// pair `(x[i], x[i + d/2])` is rotated by `pos * theta^(-2i/d)`. `rows` is
/// `[seq, heads * d]` and token `t` sits at position `t`.
fn rope(rows: &mut [f32], heads: usize, d: usize, theta: f32) {
    let half = d / 2;
    for (pos, token) in rows.chunks_mut(heads * d).enumerate() {
        for head in token.chunks_mut(d) {
            let (first, second) = head.split_at_mut(half);
            for (i, (x1, x2)) in first.iter_mut().zip(second.iter_mut()).enumerate() {
                let angle = pos as f32 * theta.powf(-2.0 * i as f32 / d as f32);
                let (sin, cos) = angle.sin_cos();
                let (a, b) = (*x1, *x2);
                *x1 = a * cos - b * sin;
                *x2 = a * sin + b * cos;
            }
        }
    }
}

/// Causal attention, `softmax(q k^T / sqrt(d)) v` per head. `q` is
/// `[seq, HEADS * d]`, `k` and `v` are `[seq, KV_HEADS * d]`; query head `h`
/// reads key/value head `h / (HEADS / KV_HEADS)` (grouped-query attention).
fn attention(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let d = HEAD_DIM;
    let group = HEADS / KV_HEADS;
    let seq = q.len() / (HEADS * d);
    let scale = 1.0 / (d as f32).sqrt();
    let kv_row = |t: usize, kv_head: usize| (t * KV_HEADS + kv_head) * d;
    let mut out = vec![0.0; q.len()];
    for t in 0..seq {
        for head in 0..HEADS {
            let kv_head = head / group;
            let q_start = (t * HEADS + head) * d;
            let query = &q[q_start..q_start + d];
            let scores: Vec<f32> = (0..=t)
                .map(|j| dot(query, &k[kv_row(j, kv_head)..kv_row(j, kv_head) + d]) * scale)
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f32 = exps.iter().sum();
            let o = &mut out[q_start..q_start + d];
            for (j, e) in exps.iter().enumerate() {
                let value = &v[kv_row(j, kv_head)..kv_row(j, kv_head) + d];
                for (oi, vi) in o.iter_mut().zip(value) {
                    *oi += e / total * vi;
                }
            }
        }
    }
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn add_in_place(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

/// Logits `[seq, VOCAB]` of the decoder for `ids`, the first at position 0.
fn reference_forward(w: &Weights, ids: &[u32]) -> Vec<f32> {
    reference_forward_with(w, ids, false)
}

/// [`reference_forward`], with the keys (after RoPE) and the values rounded to
/// f16 before attention when `round_kv`: what a model that keeps an f16 KV
/// cache computes, with every layer attending over the rounded values.
fn reference_forward_with(w: &Weights, ids: &[u32], round_kv: bool) -> Vec<f32> {
    let embed = get(w, "model.embed_tokens.weight");
    let mut x: Vec<f32> = ids
        .iter()
        .flat_map(|&id| embed[id as usize * HIDDEN..(id as usize + 1) * HIDDEN].to_vec())
        .collect();
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        let lw = |name: &str| get(w, &format!("{p}.{name}.weight"));

        let h = rms_norm(&x, lw("input_layernorm"), EPS);
        let mut q = linear(&h, lw("self_attn.q_proj"), HIDDEN);
        let mut k = linear(&h, lw("self_attn.k_proj"), HIDDEN);
        let mut v = linear(&h, lw("self_attn.v_proj"), HIDDEN);
        rope(&mut q, HEADS, HEAD_DIM, THETA);
        rope(&mut k, KV_HEADS, HEAD_DIM, THETA);
        if round_kv {
            for x in k.iter_mut().chain(v.iter_mut()) {
                *x = half::f16::from_f32(*x).to_f32();
            }
        }
        let attn = attention(&q, &k, &v);
        add_in_place(
            &mut x,
            &linear(&attn, lw("self_attn.o_proj"), HEADS * HEAD_DIM),
        );

        let h = rms_norm(&x, lw("post_attention_layernorm"), EPS);
        let gate = linear(&h, lw("mlp.gate_proj"), HIDDEN);
        let up = linear(&h, lw("mlp.up_proj"), HIDDEN);
        let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        add_in_place(&mut x, &linear(&act, lw("mlp.down_proj"), FFN));
    }
    let h = rms_norm(&x, get(w, "model.norm.weight"), EPS);
    linear(&h, get(w, "lm_head.weight"), HIDDEN)
}

/// LoRA factors by layer prefix: `a` is `[in, rank]`, `b` is `[rank, out]`.
struct Adapter {
    a: Vec<f32>,
    b: Vec<f32>,
}

/// `weights` with every adapter folded in: `W'[o][i] = W[o][i] +
/// (alpha / rank) * sum_r a[i][r] * b[r][o]`. This is the update that
/// `Linear` documents (`x @ a @ b * alpha / rank`), written as a weight.
fn merge_adapters(
    weights: &Weights,
    adapters: &HashMap<String, Adapter>,
    rank: usize,
    alpha: f32,
) -> Weights {
    let scale = alpha / rank as f32;
    let mut merged = weights.clone();
    for (prefix, adapter) in adapters {
        let (shape, w) = merged
            .get_mut(&format!("{prefix}.weight"))
            .unwrap_or_else(|| panic!("no base weight for {prefix}"));
        let (out_dim, in_dim) = (shape[0], shape[1]);
        for (o, w_row) in w.chunks_mut(in_dim).enumerate() {
            for (i, w_oi) in w_row.iter_mut().enumerate() {
                let delta: f32 = (0..rank)
                    .map(|r| adapter.a[i * rank + r] * adapter.b[r * out_dim + o])
                    .sum();
                *w_oi += scale * delta;
            }
        }
    }
    merged
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn host(gpu: &Gpu, t: &Tensor) -> Vec<f32> {
    pollster::block_on(t.data.to_vec(&gpu.ctx)).expect("GPU readback")
}

/// Logits of `model` for `ids`, checked to be `[1, ids.len(), VOCAB]`.
fn logits(gpu: &Gpu, model: &Lfm2Model, ids: &[u32]) -> Vec<f32> {
    let out = model.forward(&gpu.engine, ids, 0, None, None);
    assert_eq!(out.data.shape, vec![1, ids.len(), VOCAB]);
    host(gpu, &out)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

fn assert_close(actual: &[f32], expected: &[f32], tol: f32, what: &str) {
    assert!(
        actual.iter().all(|v| v.is_finite()),
        "{what}: non-finite output"
    );
    let diff = max_abs_diff(actual, expected);
    assert!(diff <= tol, "{what}: max abs diff {diff} > {tol}");
}

/// Every `Linear` of the model that can carry an adapter, with the weight
/// name prefix it was loaded from.
fn linears_mut(model: &mut Lfm2Model) -> Vec<(String, &mut Linear)> {
    let mut out = Vec::new();
    for (l, layer) in model.layers.iter_mut().enumerate() {
        let p = format!("model.layers.{l}");
        if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
            out.push((format!("{p}.self_attn.q_proj"), &mut attn.q_proj));
            out.push((format!("{p}.self_attn.k_proj"), &mut attn.k_proj));
            out.push((format!("{p}.self_attn.v_proj"), &mut attn.v_proj));
            out.push((format!("{p}.self_attn.o_proj"), &mut attn.o_proj));
        }
        out.push((
            format!("{p}.mlp.gate_proj"),
            layer
                .mlp
                .gate_proj
                .as_mut()
                .expect("a Llama MLP has a gate"),
        ));
        out.push((format!("{p}.mlp.up_proj"), &mut layer.mlp.up_proj));
        out.push((format!("{p}.mlp.down_proj"), &mut layer.mlp.down_proj));
    }
    out.push(("lm_head".to_string(), &mut model.lm_head));
    out
}

/// Load the fixture with the given options.
fn setup(tag: &str, lora: bool, f16_weights: bool) -> (TempDir, Gpu, Weights, Lfm2Model) {
    let dir = TempDir::new(tag);
    let weights = tiny_llama_weights();
    write_tiny_llama(dir.path(), &weights);
    let gpu = gpu();
    let model = build_model(&gpu, dir.path(), lora.then(lora_everywhere), f16_weights);
    (dir, gpu, weights, model)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
#[ignore = "needs a GPU"]
fn full_forward_matches_a_cpu_reference() {
    let (_dir, gpu, weights, model) = setup("reference", false, false);
    assert!(model.supports_kv_cache(), "every block should be attention");
    let actual = logits(&gpu, &model, &IDS);
    let expected = reference_forward(&weights, &IDS);
    assert_close(&actual, &expected, REFERENCE_TOL, "logits vs CPU reference");
}

#[test]
#[ignore = "needs a GPU"]
fn earlier_logits_do_not_depend_on_later_tokens() {
    let (_dir, gpu, _weights, model) = setup("causal", false, false);
    let mut changed = IDS;
    changed[IDS.len() - 1] = (IDS[IDS.len() - 1] + 1) % VOCAB as u32;
    let a = logits(&gpu, &model, &IDS);
    let b = logits(&gpu, &model, &changed);
    let before = (IDS.len() - 1) * VOCAB;
    // Attention is causal and every other op works per token, so the rows
    // before the changed token run the exact same arithmetic: bit-identical.
    assert_eq!(
        a[..before].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b[..before].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "logits before the last position changed"
    );
    // And the last position does see its own token.
    assert!(
        max_abs_diff(&a[before..], &b[before..]) > 1e-3,
        "the last position did not react to its token"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn batched_forward_matches_each_sequence_alone() {
    let (_dir, gpu, _weights, model) = setup("batch", false, false);
    assert!(model.supports_batching());
    let first: [u32; 8] = IDS;
    let second: [u32; 8] = [30, 2, 19, 7, 7, 26, 1, 14];
    let batched = model.forward_batch(&gpu.engine, &[&first[..], &second[..]]);
    assert_eq!(batched.data.shape, vec![2, IDS.len(), VOCAB]);
    let batched = host(&gpu, &batched);
    let (b0, b1) = batched.split_at(IDS.len() * VOCAB);
    // Same math, only the number of rows per kernel launch changes, which
    // may change how sums are blocked; allow a little rounding.
    assert_close(b0, &logits(&gpu, &model, &first), 1e-4, "batch row 0");
    assert_close(b1, &logits(&gpu, &model, &second), 1e-4, "batch row 1");
}

#[test]
#[ignore = "needs a GPU"]
fn packed_batch_matches_the_padded_batch_on_its_real_rows() {
    let (_dir, gpu, _weights, model) = setup("packed", true, false);
    let first: [u32; 8] = IDS;
    // Five real tokens, padded on the right with the last one, as the
    // trainer pads.
    let second: [u32; 8] = [30, 2, 19, 7, 26, 26, 26, 26];
    let rows = [&first[..], &second[..]];
    let lens = [8, 5];
    let head: Vec<u32> = (0..13).collect();
    let padded = model.forward_batch_head_rows(&gpu.engine, &rows, None, &head);
    let packed = model
        .forward_batch_head_rows_packed(&gpu.engine, (&rows, &lens), None, &head)
        .expect("a padded all-attention batch packs");
    assert_eq!(packed.data.shape, vec![head.len(), VOCAB]);
    assert_eq!(packed.data.shape, padded.data.shape);
    // Same math on every real row; only the row counts of the kernels
    // change, which may change how sums are blocked.
    assert_close(
        &host(&gpu, &packed),
        &host(&gpu, &padded),
        1e-4,
        "packed vs padded logits",
    );
    // A head row on a pad, or a batch without padding, is not packed.
    let pad = [13];
    assert!(model
        .forward_batch_head_rows_packed(&gpu.engine, (&rows, &lens), None, &pad)
        .is_none());
    assert!(model
        .forward_batch_head_rows_packed(&gpu.engine, (&rows, &[8, 8]), None, &head)
        .is_none());
}

/// Sequences of `lens` random tokens.
fn random_sequences(lens: &[usize], seed: u64) -> Vec<Vec<u32>> {
    lens.iter()
        .zip(seed..)
        .map(|(&len, seed)| {
            pseudo_random(len, seed, 1.0)
                .iter()
                .map(|x| ((x + 1.0) * 1e4) as u32 % VOCAB as u32)
                .collect()
        })
        .collect()
}

/// The logits `[real tokens, VOCAB]` of one packed pass over `sequences`,
/// which the trainer hands over as rows padded to the longest.
fn packed_pass(gpu: &Gpu, model: &Lfm2Model, sequences: &[Vec<u32>]) -> Tensor {
    let longest = sequences.iter().map(Vec::len).max().expect("a sequence");
    let lens: Vec<usize> = sequences.iter().map(Vec::len).collect();
    let padded: Vec<Vec<u32>> = sequences
        .iter()
        .map(|s| {
            let mut row = s.clone();
            row.resize(longest, *s.last().expect("a token"));
            row
        })
        .collect();
    let rows: Vec<&[u32]> = padded.iter().map(Vec::as_slice).collect();
    let real: Vec<u32> = lens
        .iter()
        .enumerate()
        .flat_map(|(s, &len)| (0..len).map(move |p| (s * longest + p) as u32))
        .collect();
    let out = model
        .forward_batch_head_rows_packed(&gpu.engine, (&rows, &lens), None, &real)
        .expect("a padded all-attention batch packs");
    assert_eq!(out.data.shape, vec![real.len(), VOCAB]);
    out
}

/// Mean next-token cross-entropy of one sequence's logits, on the host.
fn mean_cross_entropy(logits: &[f32], ids: &[u32]) -> f32 {
    let rows = ids.len() - 1;
    let total: f32 = logits
        .chunks(VOCAB)
        .zip(&ids[1..])
        .map(|(row, &target)| {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sum: f32 = row.iter().map(|x| (x - max).exp()).sum();
            max + sum.ln() - row[target as usize]
        })
        .sum();
    total / rows as f32
}

/// An adapter starts with a zero B, which leaves A without a gradient.
fn set_lora_b(gpu: &Gpu, model: &Lfm2Model) {
    for (i, b) in model.lora_params().iter().enumerate().skip(1).step_by(2) {
        let values = pseudo_random(b.data.shape.iter().product(), 500 + i as u64, 0.05);
        b.data.write_data(&gpu.ctx, bytemuck::cast_slice(&values));
    }
}

/// The tiny model with an adapter on every linear layer. With `learned` it is
/// shaped like GPT-2 instead of Llama: positions come from a table and q and
/// k are not rotated.
fn adapter_model(gpu: &Gpu, dir: &TempDir, learned: bool) -> Lfm2Model {
    let mut model = build_model(gpu, dir.path(), Some(lora_everywhere()), false);
    set_lora_b(gpu, &model);
    if !learned {
        return model;
    }
    for layer in &mut model.layers {
        if let Lfm2LayerOp::Attention(attention) = &mut layer.op {
            attention.rope = false;
        }
    }
    let values = pseudo_random(64 * HIDDEN, 99, 0.5);
    let table = UnifiedTensor::new(&gpu.ctx, &values, &[64, HIDDEN]);
    model.with_learned_positions(Tensor::frozen(gpu.ctx.clone(), table))
}

fn adapter_gradients(gpu: &Gpu, model: &Lfm2Model) -> Vec<Vec<f32>> {
    model
        .lora_params()
        .iter()
        .map(|p| {
            let gradient = p.grad.borrow();
            let gradient = gradient.as_ref().expect("a gradient on every adapter");
            pollster::block_on(gradient.to_vec(&gpu.ctx)).expect("GPU readback")
        })
        .collect()
}

/// Sequences end to end in one row, attention cut by the segment table: every
/// sequence's logits, loss and share of the gradients are those of its own
/// unpacked pass, with RoPE and with learned positions, and with checkpointed
/// blocks.
#[test]
#[ignore = "needs a GPU"]
fn segment_attention_matches_each_sequence_alone() {
    let sequences = random_sequences(&[17, 40, 1, 9, 33, 12], 7);
    let tokens: usize = sequences.iter().map(Vec::len).sum();
    // The gradient of the logits, the same numbers for both passes.
    let seed = pseudo_random(tokens * VOCAB, 3, 0.1);
    let dir = TempDir::new("segments");
    write_tiny_llama(dir.path(), &tiny_llama_weights());
    let gpu = gpu();
    for (learned, checkpoint) in [(false, false), (false, true), (true, false)] {
        let case = format!("learned positions {learned}, checkpointing {checkpoint}");
        let packed_model = adapter_model(&gpu, &dir, learned)
            .with_segment_attention(true)
            .with_block_checkpointing(checkpoint);
        let out = packed_pass(&gpu, &packed_model, &sequences);
        let packed = host(&gpu, &out);
        out.accumulate_grad(
            &gpu.engine,
            &UnifiedTensor::new(&gpu.ctx, &seed, &out.data.shape),
        );
        out.backward(&gpu.engine);

        // Each sequence alone, its gradients added up over the same adapters.
        let alone_model = adapter_model(&gpu, &dir, learned);
        let mut start = 0;
        for (s, ids) in sequences.iter().enumerate() {
            let range = start * VOCAB..(start + ids.len()) * VOCAB;
            start += ids.len();
            let out = alone_model.forward_batch(&gpu.engine, &[ids]);
            let alone = host(&gpu, &out);
            out.accumulate_grad(
                &gpu.engine,
                &UnifiedTensor::new(&gpu.ctx, &seed[range.clone()], &out.data.shape),
            );
            out.backward(&gpu.engine);
            let got = &packed[range];
            assert_close(got, &alone, 1e-5, &format!("logits of {s}, {case}"));
            if ids.len() > 1 {
                let (got, want) = (
                    mean_cross_entropy(got, ids),
                    mean_cross_entropy(&alone, ids),
                );
                assert!(
                    (got - want).abs() <= 1e-5,
                    "loss of {s}, {case}: {got} against {want}"
                );
            }
        }
        let got = adapter_gradients(&gpu, &packed_model);
        let want = adapter_gradients(&gpu, &alone_model);
        assert_eq!(got.len(), want.len());
        for (i, (got, want)) in got.iter().zip(&want).enumerate() {
            let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
            assert_close(got, want, 1e-5 * scale, &format!("gradient {i}, {case}"));
            assert!(want.iter().any(|v| *v != 0.0), "gradient {i} is zero");
        }
    }
}

/// The fused q, k and v groups and no other.
const QKV_ONLY: FuseChoice = FuseChoice {
    qkv: FuseSwitch::On,
    gate_up: FuseSwitch::Off,
};

/// A packed step runs the fused q, k and v group as a padded one does: in
/// fewer dispatches than with the separate projections, with the same logits
/// and adapter gradients. The wide model's heads fit the cooperative-matrix
/// attention, which then rotates q and k inside its kernels.
#[test]
#[ignore = "needs a GPU"]
fn segment_attention_takes_the_fused_qkv_group() {
    let sequences = random_sequences(&[17, 40, 1, 9, 33, 12], 7);
    let tokens: usize = sequences.iter().map(Vec::len).sum();
    // The gradient of the logits, the same numbers for every pass.
    let seed = pseudo_random(tokens * VOCAB, 3, 0.1);
    let gpu = gpu();
    for (sizes, checkpoint) in [(TINY, false), (TINY, true), (WIDE, false)] {
        let head_dim = sizes.hidden / sizes.heads;
        let case = format!("heads of {head_dim}, checkpointing {checkpoint}");
        let dir = TempDir::new("segments-fused");
        write_llama(dir.path(), &llama_weights(sizes), sizes);
        let model = || {
            let model = build_model(&gpu, dir.path(), Some(lora_everywhere()), true)
                .with_segment_attention(true)
                .with_block_checkpointing(checkpoint);
            set_lora_b(&gpu, &model);
            model
        };
        let off = model();
        let mut on = model();
        let groups = on
            .enable_fused_projections_with(&gpu.engine, FusedMode::Force, QKV_ONLY, tokens)
            .expect("enable");
        assert_eq!(groups, (LAYERS, 0), "{case}: a q, k and v group per block");

        // The dispatches of one packed forward pass, its logits and the
        // adapter gradients.
        let pass = |model: &Lfm2Model| {
            let before = gpu.ctx.gpu_counters();
            let out = packed_pass(&gpu, model, &sequences);
            let dispatches = gpu.ctx.gpu_counters().since(&before).dispatches;
            let logits = host(&gpu, &out);
            out.accumulate_grad(
                &gpu.engine,
                &UnifiedTensor::new(&gpu.ctx, &seed, &out.data.shape),
            );
            out.backward(&gpu.engine);
            (dispatches, logits, adapter_gradients(&gpu, model))
        };
        let (dispatches_off, logits_off, grads_off) = pass(&off);
        let (dispatches_on, logits_on, grads_on) = pass(&on);
        assert!(
            dispatches_on < dispatches_off,
            "{case}: {dispatches_on} dispatches with the group and {dispatches_off} without, \
             so the packed step did not take it"
        );
        assert_close(&logits_on, &logits_off, 1e-2, &format!("logits, {case}"));
        assert_eq!(grads_on.len(), grads_off.len());
        for (i, (got, want)) in grads_on.iter().zip(&grads_off).enumerate() {
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(scale > 0.0, "{case}: gradient {i} is zero");
            assert_close(got, want, 0.05 * scale, &format!("gradient {i}, {case}"));
        }
    }
}

/// Packed sequences against each one alone: within 1e-2 on the
/// cooperative-matrix kernels, which compute in f16, where the device has
/// them, and within 1e-5 on the f32 scalar kernels, with the separate
/// projections and with the fused q, k and v group. The scalar case turns the
/// cooperative matmuls off too: they round their f16 inputs, and a packed
/// product and one sequence's can take different kernels. Every sequence is
/// long enough, and every head wide enough, for the cooperative attention.
#[test]
#[ignore = "needs a GPU"]
fn segment_attention_matches_each_sequence_alone_on_either_kernel() {
    let sequences = random_sequences(&[40, 33, 64, 35], 17);
    let tokens: usize = sequences.iter().map(Vec::len).sum();
    let seed = pseudo_random(tokens * VOCAB, 5, 0.1);
    let dir = TempDir::new("segments-kernels");
    write_llama(dir.path(), &llama_weights(WIDE), WIDE);
    let gpu = gpu();
    gpu.engine.set_flash_coop(true);
    let mut kernels = Vec::new();
    // First, with the matmul routing still at the device's default.
    if gpu.engine.flash_coop_active() {
        kernels.push((true, 1e-2));
    } else {
        eprintln!("no cooperative-matrix attention here: the scalar kernels only");
    }
    kernels.push((false, 1e-5));
    for (coop, tol) in kernels {
        gpu.engine.set_flash_coop(coop);
        if !coop {
            gpu.engine.set_coop_routed(false);
        }
        // The fused group needs f16 copies of the frozen weights.
        for fused in [false, true] {
            let kernel = if coop { "cooperative" } else { "scalar" };
            let case = format!("{kernel}, fused group {fused}");
            let model = |packed: bool| {
                let mut model = build_model(&gpu, dir.path(), Some(lora_everywhere()), fused)
                    .with_segment_attention(packed);
                set_lora_b(&gpu, &model);
                if fused {
                    let groups = model
                        .enable_fused_projections_with(
                            &gpu.engine,
                            FusedMode::Force,
                            QKV_ONLY,
                            tokens,
                        )
                        .expect("enable");
                    assert_eq!(groups, (LAYERS, 0), "{case}: a q, k and v group per block");
                }
                model
            };
            let (packed_model, alone_model) = (model(true), model(false));
            let before = gpu.engine.flash_coop_runs();

            let out = packed_pass(&gpu, &packed_model, &sequences);
            let packed = host(&gpu, &out);
            out.accumulate_grad(
                &gpu.engine,
                &UnifiedTensor::new(&gpu.ctx, &seed, &out.data.shape),
            );
            out.backward(&gpu.engine);
            let mut start = 0;
            for (s, ids) in sequences.iter().enumerate() {
                let range = start * VOCAB..(start + ids.len()) * VOCAB;
                start += ids.len();
                let out = alone_model.forward_batch(&gpu.engine, &[ids]);
                assert_close(
                    &packed[range.clone()],
                    &host(&gpu, &out),
                    tol,
                    &format!("logits of {s}, {case}"),
                );
                out.accumulate_grad(
                    &gpu.engine,
                    &UnifiedTensor::new(&gpu.ctx, &seed[range], &out.data.shape),
                );
                out.backward(&gpu.engine);
            }

            // Every attention call, forward and backward, ran on these kernels.
            let calls = if coop {
                (LAYERS * (1 + sequences.len())) as u64
            } else {
                0
            };
            let runs = gpu.engine.flash_coop_runs();
            assert_eq!(
                (runs.0 - before.0, runs.1 - before.1),
                (calls, calls),
                "{case}: attention calls on the cooperative kernels"
            );
            let got = adapter_gradients(&gpu, &packed_model);
            let want = adapter_gradients(&gpu, &alone_model);
            assert_eq!(got.len(), want.len());
            for (i, (got, want)) in got.iter().zip(&want).enumerate() {
                let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
                assert_close(got, want, tol * scale, &format!("gradient {i}, {case}"));
            }
        }
    }
}

/// Changing one sequence of a packed row changes no bit of any other.
#[test]
#[ignore = "needs a GPU"]
fn segment_attention_keeps_sequences_apart() {
    let lens = [17, 40, 9, 33];
    let sequences = random_sequences(&lens, 11);
    let (_dir, gpu, _weights, model) = setup("apart", false, false);
    let model = model.with_segment_attention(true);
    let before = host(&gpu, &packed_pass(&gpu, &model, &sequences));
    let mut changed = sequences.clone();
    for id in &mut changed[1] {
        *id = (*id + 1) % VOCAB as u32;
    }
    let after = host(&gpu, &packed_pass(&gpu, &model, &changed));
    let mut start = 0;
    for (s, &len) in lens.iter().enumerate() {
        let range = start * VOCAB..(start + len) * VOCAB;
        start += len;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        if s == 1 {
            assert!(max_abs_diff(&before[range.clone()], &after[range]) > 1e-3);
        } else {
            assert_eq!(
                bits(&before[range.clone()]),
                bits(&after[range]),
                "sequence {s} saw another sequence"
            );
        }
    }
}

/// A head that trains as one tensor with the embedding table, as `pretrain`
/// ties them by default: the packed pass adds the gradients of the lookup and
/// of the head into that table as the sequences' own passes do.
#[test]
#[ignore = "needs a GPU"]
fn segment_attention_matches_each_sequence_alone_with_a_shared_head() {
    let sequences = random_sequences(&[17, 40, 1, 9, 33, 12], 13);
    let tokens: usize = sequences.iter().map(Vec::len).sum();
    let seed = pseudo_random(tokens * VOCAB, 5, 0.1);
    let dir = TempDir::new("segments-shared");
    let mut weights = tiny_llama_weights();
    weights.remove("lm_head.weight");
    write_tiny_llama(dir.path(), &weights);
    let gpu = gpu();
    let build = || {
        let config = ModelLoader::load_config(dir.path().join("config.json")).expect("config");
        let mut checkpoint = WeightsContext::new();
        checkpoint.load_model_dir(dir.path()).expect("weights");
        let model = Lfm2ModelBuilder::new(gpu.ctx.clone(), gpu.engine.clone(), &checkpoint, config)
            .with_trainable_base(true)
            .with_shared_head(true)
            .build()
            .expect("build")
            // A built model keeps its table frozen until it is selected, as
            // `train` and `pretrain` select it.
            .with_trainable_base_weights(|_| true)
            .expect("every weight trains");
        assert!(model.embed_tokens.requires_grad);
        assert!(Arc::ptr_eq(
            &model.lm_head.weight.grad,
            &model.embed_tokens.grad
        ));
        model
    };
    let gradients = |model: &Lfm2Model| -> Vec<Vec<f32>> {
        model
            .params()
            .iter()
            .map(|p| {
                let gradient = p.grad.borrow();
                let gradient = gradient.as_ref().expect("a gradient on every parameter");
                pollster::block_on(gradient.to_vec(&gpu.ctx)).expect("GPU readback")
            })
            .collect()
    };

    let packed_model = build().with_segment_attention(true);
    let out = packed_pass(&gpu, &packed_model, &sequences);
    let packed = host(&gpu, &out);
    out.accumulate_grad(
        &gpu.engine,
        &UnifiedTensor::new(&gpu.ctx, &seed, &out.data.shape),
    );
    out.backward(&gpu.engine);

    let alone_model = build();
    let mut start = 0;
    for (s, ids) in sequences.iter().enumerate() {
        let range = start * VOCAB..(start + ids.len()) * VOCAB;
        start += ids.len();
        let out = alone_model.forward_batch(&gpu.engine, &[ids]);
        assert_close(
            &packed[range.clone()],
            &host(&gpu, &out),
            1e-5,
            &format!("logits of {s}"),
        );
        out.accumulate_grad(
            &gpu.engine,
            &UnifiedTensor::new(&gpu.ctx, &seed[range], &out.data.shape),
        );
        out.backward(&gpu.engine);
    }

    let (got, want) = (gradients(&packed_model), gradients(&alone_model));
    assert_eq!(got.len(), want.len());
    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
        let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
        assert_close(got, want, 1e-5 * scale, &format!("gradient {i}"));
        assert!(want.iter().any(|v| *v != 0.0), "gradient {i} is zero");
    }
}

/// The blocks hand each other the fused residual add and norm. Block
/// checkpointing keeps the add and the norm apart, so it is the reference:
/// the logits have the same bits, and the adapter gradients agree, on the
/// padded batch and on the packed one.
#[test]
#[ignore = "needs a GPU"]
fn chained_residual_norms_match_the_separate_ops() {
    let first: [u32; 8] = IDS;
    let second: [u32; 8] = [30, 2, 19, 7, 26, 26, 26, 26];
    let rows = [&first[..], &second[..]];
    let lens = [8, 5];
    let head: Vec<u32> = (0..13).collect();
    let run = |checkpoint: bool, packed: bool| {
        let dir = TempDir::new("chained");
        write_tiny_llama(dir.path(), &tiny_llama_weights());
        let gpu = gpu();
        let model = build_model(&gpu, dir.path(), Some(lora_everywhere()), false)
            .with_block_checkpointing(checkpoint);
        let out = if packed {
            model
                .forward_batch_head_rows_packed(&gpu.engine, (&rows, &lens), None, &head)
                .expect("a padded all-attention batch packs")
        } else {
            model.forward_batch_head_rows(&gpu.engine, &rows, None, &head)
        };
        let logits = host(&gpu, &out);
        let seed: Vec<f32> = (0..logits.len())
            .map(|i| ((i % 7) as f32 - 3.0) * 0.01)
            .collect();
        out.accumulate_grad(
            &gpu.engine,
            &UnifiedTensor::new(&gpu.ctx, &seed, &out.data.shape),
        );
        out.backward(&gpu.engine);
        let grads: Vec<Vec<f32>> = model
            .lora_params()
            .iter()
            .map(|p| match p.grad.borrow().as_ref() {
                Some(g) => pollster::block_on(g.to_vec(&gpu.ctx)).expect("GPU readback"),
                None => Vec::new(),
            })
            .collect();
        (logits, grads)
    };
    for packed in [false, true] {
        let (want, want_grads) = run(true, packed);
        let (got, got_grads) = run(false, packed);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "logits, packed {packed}");
        assert_eq!(got_grads.len(), want_grads.len());
        let mut nonzero = 0;
        for (i, (g, w)) in got_grads.iter().zip(&want_grads).enumerate() {
            assert_close(g, w, 1e-6, &format!("adapter grad {i}, packed {packed}"));
            nonzero += usize::from(g.iter().any(|v| *v != 0.0));
        }
        assert!(nonzero > 0, "every adapter gradient is zero");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn kv_cache_decoding_matches_the_full_forward() {
    let (_dir, gpu, _weights, model) = setup("kv-cache", false, false);
    let full = logits(&gpu, &model, &IDS);
    let mut cache = model.new_kv_cache(IDS.len()).expect("all-attention model");
    // A prompt of 4 tokens, then one token at a time.
    let prompt = 4;
    let prefill = model.forward(&gpu.engine, &IDS[..prompt], 0, Some(&mut cache), None);
    // The base weights are frozen and the cached path records no attention
    // op, so nothing in it can receive a gradient, even outside `no_grad`.
    assert!(!prefill.requires_grad, "cached prefill requires a gradient");
    let mut decoded = host(&gpu, &prefill);
    for pos in prompt..IDS.len() {
        let step = model.forward(&gpu.engine, &IDS[pos..=pos], pos, Some(&mut cache), None);
        assert!(!step.requires_grad, "cached step {pos} requires a gradient");
        decoded.extend(host(&gpu, &step));
    }
    // A different attention launch (cache offsets) over the same values.
    assert_close(&decoded, &full, 1e-4, "cached decoding vs full forward");
}

/// Cached decoding with `forward_last_row`: every call returns one row of
/// `VOCAB` logits, which must equal the row of the CPU reference at the
/// position of the call's last id. The prompt of 4 ids and each later single
/// id run the two shapes of the head (gathered row, plain head).
fn assert_last_rows_match_the_reference(tag: &str, f16_weights: bool, tol: f32) {
    let (_dir, gpu, weights, model) = setup(tag, false, f16_weights);
    let expected = reference_forward(&weights, &IDS);
    let row = |pos: usize| &expected[pos * VOCAB..(pos + 1) * VOCAB];
    let mut cache = model.new_kv_cache(IDS.len()).expect("all-attention model");
    let prompt = 4;
    let out = model.forward_last_row(&gpu.engine, &IDS[..prompt], 0, Some(&mut cache));
    assert!(!out.requires_grad, "cached prefill requires a gradient");
    let actual = host(&gpu, &out);
    assert_eq!(actual.len(), VOCAB, "prefill must return one row");
    assert_close(&actual, row(prompt - 1), tol, "prefill last row");
    for pos in prompt..IDS.len() {
        let out = model.forward_last_row(&gpu.engine, &IDS[pos..=pos], pos, Some(&mut cache));
        let actual = host(&gpu, &out);
        assert_eq!(actual.len(), VOCAB, "step {pos} must return one row");
        assert_close(&actual, row(pos), tol, &format!("cached step {pos}"));
    }
}

#[test]
#[ignore = "needs a GPU"]
fn last_row_logits_with_a_kv_cache_match_the_cpu_reference() {
    assert_last_rows_match_the_reference("last-row-f32", false, REFERENCE_TOL);
}

/// Same with f16 weights, where the final norm and head run on the gathered
/// row too; the bound is that of `f16_base_weights_stay_close_to_f32`.
#[test]
#[ignore = "needs a GPU"]
fn last_row_logits_with_f16_weights_match_the_cpu_reference() {
    assert_last_rows_match_the_reference("last-row-f16", true, 1e-2);
}

/// Cached decoding over 310 positions, so that the single-token steps attend
/// over several chunks of keys. The model has 4 heads on 2 KV heads of size 8,
/// which the decode attention takes in 32-key chunks here. Each row must equal
/// the row of the CPU reference, and the greedy token must agree wherever the
/// best logit leads the second by more than the tolerance.
#[test]
#[ignore = "needs a GPU"]
fn cached_decoding_over_a_long_context_matches_the_cpu_reference() {
    let (_dir, gpu, weights, model) = setup("long-context", false, false);
    let total = 310;
    let prompt = 300;
    let ids: Vec<u32> = (0..total).map(|i| ((i * 7 + 3) % VOCAB) as u32).collect();
    let expected = reference_forward(&weights, &ids);
    let row = |pos: usize| &expected[pos * VOCAB..(pos + 1) * VOCAB];
    let argmax = |x: &[f32]| {
        x.iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
                if v > best.1 {
                    (i, v)
                } else {
                    best
                }
            })
    };
    let mut cache = model.new_kv_cache(total).expect("all-attention model");
    let out = model.forward_last_row(&gpu.engine, &ids[..prompt], 0, Some(&mut cache));
    assert_close(
        &host(&gpu, &out),
        row(prompt - 1),
        REFERENCE_TOL,
        "prefill last row",
    );
    for pos in prompt..total {
        let out = model.forward_last_row(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache));
        let actual = host(&gpu, &out);
        assert_close(
            &actual,
            row(pos),
            REFERENCE_TOL,
            &format!("cached step {pos}"),
        );
        let (want_id, best) = argmax(row(pos));
        let second = row(pos)
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != want_id)
            .map(|(_, &v)| v)
            .fold(f32::NEG_INFINITY, f32::max);
        if best - second > 2.0 * REFERENCE_TOL {
            assert_eq!(argmax(&actual).0, want_id, "greedy token at step {pos}");
        }
    }
}

/// Tolerance against the CPU reference over unrounded keys and values.
///
/// The GPU reads f16-rounded values, so against the rounded reference it
/// matches within `REFERENCE_TOL`. Against the unrounded reference it differs
/// by the rounding itself: each stored entry is off by at most 2^-11 of its
/// size (relative), and the error passes through attention and the layers
/// above it. 5e-3 allows for that and is still far below the shift that a
/// wrong cache row or a wrong position gives, which is of the order of the
/// logits themselves.
const F16_CACHE_TOL: f32 = 5e-3;

/// The same 300-token prefill and 10 cached steps with an f16 cache: prefill
/// reads the widened rows, each step reads the f16 cache in the split kernel.
/// The cache is f16 in every layer and holds half the bytes of the f32 one.
#[test]
#[ignore = "needs a GPU"]
fn cached_decoding_over_an_f16_cache_matches_the_cpu_reference() {
    let (_dir, gpu, weights, model) = setup("long-context-f16", false, false);
    let total = 310;
    let prompt = 300;
    let ids: Vec<u32> = (0..total).map(|i| ((i * 7 + 3) % VOCAB) as u32).collect();
    let rounded = reference_forward_with(&weights, &ids, true);
    let exact = reference_forward(&weights, &ids);
    let row = |logits: &[f32], pos: usize| logits[pos * VOCAB..(pos + 1) * VOCAB].to_vec();
    let argmax = |x: &[f32]| {
        x.iter()
            .enumerate()
            .fold((0, f32::NEG_INFINITY), |best, (i, &v)| {
                if v > best.1 {
                    (i, v)
                } else {
                    best
                }
            })
    };
    let mut cache = model
        .new_kv_cache_with(&gpu.engine, total, KvCacheDtype::F16)
        .expect("all-attention model");
    let wide = model.new_kv_cache(total).expect("all-attention model");
    assert_eq!(cache.layers.len(), wide.layers.len());
    for (half, full) in cache.layers.iter().zip(&wide.layers) {
        for (h, f) in [(&half.key, &full.key), (&half.value, &full.value)] {
            assert_eq!((h.dtype, f.dtype), (DType::FP16, DType::FP32));
            assert_eq!(h.shape, f.shape);
            assert_eq!(2 * h.size_in_bytes(), f.size_in_bytes());
        }
    }
    let out = model.forward_last_row(&gpu.engine, &ids[..prompt], 0, Some(&mut cache));
    let actual = host(&gpu, &out);
    assert_close(
        &actual,
        &row(&rounded, prompt - 1),
        REFERENCE_TOL,
        "prefill last row vs rounded reference",
    );
    assert_close(
        &actual,
        &row(&exact, prompt - 1),
        F16_CACHE_TOL,
        "prefill last row vs unrounded reference",
    );
    for pos in prompt..total {
        let out = model.forward_last_row(&gpu.engine, &ids[pos..=pos], pos, Some(&mut cache));
        let actual = host(&gpu, &out);
        assert_close(
            &actual,
            &row(&rounded, pos),
            REFERENCE_TOL,
            &format!("cached step {pos} vs rounded reference"),
        );
        assert_close(
            &actual,
            &row(&exact, pos),
            F16_CACHE_TOL,
            &format!("cached step {pos} vs unrounded reference"),
        );
        let (want_id, best) = argmax(&row(&rounded, pos));
        let second = row(&rounded, pos)
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != want_id)
            .map(|(_, &v)| v)
            .fold(f32::NEG_INFINITY, f32::max);
        if best - second > 2.0 * REFERENCE_TOL {
            assert_eq!(argmax(&actual).0, want_id, "greedy token at step {pos}");
        }
    }
    for layer in &cache.layers {
        assert_eq!(
            (layer.key.dtype, layer.value.dtype),
            (DType::FP16, DType::FP16)
        );
    }
}

/// Without a cache: `forward_head_rows` at the last position of a prompt, and
/// `forward_last_row` on a single id, both against the CPU reference.
#[test]
#[ignore = "needs a GPU"]
fn last_row_logits_without_a_cache_match_the_cpu_reference() {
    let (_dir, gpu, weights, model) = setup("last-row-nocache", false, false);
    let expected = reference_forward(&weights, &IDS);
    let last = IDS.len() - 1;
    let out = model.forward_head_rows(&gpu.engine, &IDS, None, &[last as u32]);
    let actual = host(&gpu, &out);
    assert_eq!(actual.len(), VOCAB, "one row");
    assert_close(
        &actual,
        &expected[last * VOCAB..],
        REFERENCE_TOL,
        "head_rows last row",
    );
    let single = model.forward_last_row(&gpu.engine, &IDS[..1], 0, None);
    assert_close(
        &host(&gpu, &single),
        &expected[..VOCAB],
        REFERENCE_TOL,
        "one-id pass",
    );
}

#[test]
#[ignore = "needs a GPU"]
fn embedding_lookup_copies_rows_as_a_constant() {
    let gpu = gpu();
    // A trainable 4 x 3 table whose row r holds 3r, 3r + 1, 3r + 2.
    let table: Vec<f32> = (0..12u8).map(f32::from).collect();
    let weight = Tensor::new(
        gpu.ctx.clone(),
        UnifiedTensor::new(&gpu.ctx, &table, &[4, 3]),
    );
    let out = Embedding::new(weight).forward(&gpu.ctx, &gpu.engine, &[2, 0, 2]);
    assert_eq!(out.data.shape, vec![1, 3, 3]);
    let expected = [6.0, 7.0, 8.0, 0.0, 1.0, 2.0, 6.0, 7.0, 8.0];
    assert_close(&host(&gpu, &out), &expected, 0.0, "embedding rows");
    // No op is recorded, so a gradient here could never reach the table.
    assert!(!out.requires_grad, "embedding output requires a gradient");
}

#[test]
#[ignore = "needs a GPU"]
fn fresh_lora_adapters_do_not_change_the_output() {
    let (_dir, gpu, weights, with_lora) = setup("lora-fresh", true, false);
    assert_eq!(
        with_lora.lora_params().len(),
        2 * (LAYERS * 7 + 1),
        "an adapter (A and B) on every linear layer and the LM head"
    );
    let dir = TempDir::new("lora-fresh-base");
    write_tiny_llama(dir.path(), &weights);
    let base = build_model(&gpu, dir.path(), None, false);
    let a = logits(&gpu, &with_lora, &IDS);
    let b = logits(&gpu, &base, &IDS);
    // B starts at zero, so the adapter adds exactly 0.0 to each output and
    // the base matmuls are the same kernels on the same data.
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "fresh adapters changed the logits"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn trained_like_lora_delta_matches_the_merged_weight() {
    let (_dir, gpu, weights, mut model) = setup("lora-merged", true, false);
    let config = lora_everywhere();
    let mut adapters = HashMap::new();
    let mut seed = 1000;
    for (prefix, linear) in linears_mut(&mut model) {
        let lora = linear
            .lora
            .as_mut()
            .unwrap_or_else(|| panic!("{prefix} has no adapter"));
        assert_eq!((lora.rank, lora.alpha), (config.rank, config.alpha));
        let [in_dim, rank] = lora.a.data.shape[..] else {
            panic!("{prefix}: A should be 2-D");
        };
        let out_dim = lora.b.data.shape[1];
        seed += 2;
        let a = pseudo_random(in_dim * rank, seed, 0.3);
        let b = pseudo_random(rank * out_dim, seed + 1, 0.3);
        lora.a = Tensor::new(
            gpu.ctx.clone(),
            UnifiedTensor::new(&gpu.ctx, &a, &[in_dim, rank]),
        );
        lora.b = Tensor::new(
            gpu.ctx.clone(),
            UnifiedTensor::new(&gpu.ctx, &b, &[rank, out_dim]),
        );
        adapters.insert(prefix, Adapter { a, b });
    }
    assert_eq!(adapters.len(), LAYERS * 7 + 1);

    let actual = logits(&gpu, &model, &IDS);
    let merged = merge_adapters(&weights, &adapters, config.rank, config.alpha);
    let expected = reference_forward(&merged, &IDS);
    assert_close(
        &actual,
        &expected,
        REFERENCE_TOL,
        "LoRA logits vs merged weights",
    );
    // The adapters must matter, or the comparison above proves nothing.
    let base = reference_forward(&weights, &IDS);
    assert!(
        max_abs_diff(&expected, &base) > 0.1,
        "the adapters barely change the logits"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn forward_is_deterministic() {
    let (_dir, gpu, _weights, model) = setup("deterministic", false, false);
    let a = logits(&gpu, &model, &IDS);
    let b = logits(&gpu, &model, &IDS);
    assert_eq!(
        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "two runs gave different logits"
    );
}

/// `(shape, values)` of every f32 tensor in a safetensors file.
fn read_safetensors(path: &std::path::Path) -> Weights {
    let bytes =
        std::fs::read(path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    let file = safetensors::SafeTensors::deserialize(&bytes).expect("safetensors");
    let mut out = Weights::new();
    for (name, view) in file.tensors() {
        assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name} is not f32");
        let values = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        out.insert(name, (view.shape().to_vec(), values));
    }
    out
}

/// The PyTorch fixture of the gradient-parity tests in ferrotensor-trainer
/// (`scripts/gen_gradient_fixtures.py`) describes this file's model: same
/// config, bit-identical weights, and logits (without and with its LoRA
/// adapters) that equal the CPU reference above. This ties the PyTorch
/// mirror to an independent forward pass. CPU only, so it always runs.
#[test]
fn pytorch_gradient_fixture_matches_the_cpu_reference() {
    let dir =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gradient_parity");

    let config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).expect("config"))
            .expect("config json");
    for (key, value) in [
        ("hidden_size", HIDDEN),
        ("intermediate_size", FFN),
        ("num_attention_heads", HEADS),
        ("num_key_value_heads", KV_HEADS),
        ("num_hidden_layers", LAYERS),
        ("vocab_size", VOCAB),
    ] {
        assert_eq!(config[key].as_u64(), Some(value as u64), "config {key}");
    }
    assert_eq!(config["rms_norm_eps"].as_f64().map(|v| v as f32), Some(EPS));
    assert_eq!(config["rope_theta"].as_f64().map(|v| v as f32), Some(THETA));
    assert_eq!(config["tie_word_embeddings"].as_bool(), Some(false));

    let weights = tiny_llama_weights();
    let fixture = read_safetensors(&dir.join("model.safetensors"));
    let mut names: Vec<&String> = fixture.keys().collect();
    names.sort();
    let mut expected_names: Vec<&String> = weights.keys().collect();
    expected_names.sort();
    assert_eq!(names, expected_names, "fixture weight names");
    for (name, (shape, values)) in &weights {
        let (f_shape, f_values) = &fixture[name];
        assert_eq!(f_shape, shape, "{name} shape");
        assert!(
            f_values
                .iter()
                .zip(values)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{name}: fixture weights differ from tiny_llama_weights()"
        );
    }

    let cases: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("cases.json")).expect("cases"))
            .expect("cases json");
    let first_row: Vec<u32> = cases["cases"]["single"]["rows"][0]
        .as_array()
        .expect("rows")
        .iter()
        .map(|v| v.as_u64().expect("id") as u32)
        .collect();
    assert_eq!(first_row, IDS, "the fixture's first row is IDS");
    let config = lora_everywhere();
    assert_eq!(
        cases["lora_rank"].as_u64(),
        Some(config.rank as u64),
        "LoRA rank"
    );
    assert_eq!(
        cases["lora_alpha"].as_f64().map(|v| v as f32),
        Some(config.alpha),
        "LoRA alpha"
    );

    let raw = read_safetensors(&dir.join("adapters.safetensors"));
    let adapters: HashMap<String, Adapter> = raw
        .keys()
        .filter_map(|k| k.strip_suffix(".lora_a"))
        .map(|prefix| {
            let a = raw[&format!("{prefix}.lora_a")].1.clone();
            let b = raw[&format!("{prefix}.lora_b")].1.clone();
            (prefix.to_string(), Adapter { a, b })
        })
        .collect();
    assert_eq!(
        adapters.len(),
        LAYERS * 7 + 1,
        "an adapter per linear layer"
    );

    // Two f32 CPU implementations of the same math: they differ only in
    // summation order and libm, about 1e-6 on logits of order 1 (both are
    // within 1.5e-6 of an f64 evaluation).
    let tol = 1e-4;
    let expected = read_safetensors(&dir.join("expected.safetensors"));
    let base = reference_forward(&weights, &IDS);
    assert_close(
        &expected["logits.base"].1,
        &base,
        tol,
        "PyTorch base logits",
    );
    let merged = merge_adapters(&weights, &adapters, config.rank, config.alpha);
    let with_lora = reference_forward(&merged, &IDS);
    assert_close(
        &expected["logits.single"].1,
        &with_lora,
        tol,
        "PyTorch LoRA logits",
    );
}

#[test]
#[ignore = "needs a GPU"]
fn f16_base_weights_stay_close_to_f32() {
    let (_dir, gpu, weights, model) = setup("f16", false, true);
    assert_eq!(model.lm_head.weight.data.dtype, DType::FP16);
    let actual = logits(&gpu, &model, &IDS);
    let expected = reference_forward(&weights, &IDS);
    // Rounding a weight to f16 changes it by at most 2^-11 (about 5e-4) of
    // its value. A 32- or 64-term dot product of such errors with random
    // signs moves an output of order 1 by a few 1e-4, and about ten such
    // products lie between the input and the logits. That gives errors of
    // order 1e-3, so 1e-2 is a safe bound that still catches a broken f16
    // path (wrong unpacking or a missing transpose gives errors of order 1).
    assert_close(&actual, &expected, 1e-2, "f16 logits vs f32 reference");
}
