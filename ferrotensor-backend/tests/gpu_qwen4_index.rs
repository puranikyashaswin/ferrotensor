//! The sparse indexer of Qwen4 (QSA) and the attention over its selected keys:
//! a hand-computed fixture, an f64 reference at the shape of the real
//! checkpoint, and the selected-key attention against the dense one. Run it
//! with:
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor-backend --test gpu_qwen4_index -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::panic, clippy::too_many_arguments)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::{
    qwen4_index_rope, qwen4_rope_table, ComputeEngine, Qwen4AttnArgs, Qwen4AttnShape,
    Qwen4IndexArgs, Qwen4IndexShape, Qwen4PageTable, UnifiedTensor, WgpuContext,
};

fn max_abs_diff_f64(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f64;
    for (&a, &b) in got.iter().zip(want) {
        if !a.is_finite() || !b.is_finite() {
            return f64::NAN;
        }
        worst = worst.max((f64::from(a) - b).abs());
    }
    worst
}
use gpu_lock::GpuLock;
use std::sync::OnceLock;

struct Gpu {
    ctx: WgpuContext,
    engine: ComputeEngine,
}

fn gpu() -> (GpuLock, &'static Gpu) {
    let lock = gpu_lock::lock();
    static GPU: OnceLock<Gpu> = OnceLock::new();
    let gpu = GPU.get_or_init(|| {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        Gpu { ctx, engine }
    });
    (lock, gpu)
}

/// A small deterministic generator of values in [-1, 1).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

/// The state tensors of one indexer, as the model keeps them.
struct Indexer {
    shape: Qwen4IndexShape,
    q_norm: UnifiedTensor,
    k_norm: UnifiedTensor,
    q: UnifiedTensor,
    krows: UnifiedTensor,
    keys: UnifiedTensor,
    scores: UnifiedTensor,
    selected: UnifiedTensor,
}

impl Indexer {
    fn new(g: &Gpu, shape: Qwen4IndexShape, positions: usize, q_w: &[f32], k_w: &[f32]) -> Self {
        let ctx = &g.ctx;
        let d = shape.head_dim;
        let groups = positions.div_ceil(shape.group);
        Self {
            shape,
            q_norm: UnifiedTensor::new(ctx, q_w, &[d]),
            k_norm: UnifiedTensor::new(ctx, k_w, &[d]),
            q: UnifiedTensor::zeros(ctx, &[shape.heads * d]),
            krows: UnifiedTensor::zeros(ctx, &[shape.group, d]),
            keys: UnifiedTensor::zeros(ctx, &[groups, d]),
            scores: UnifiedTensor::zeros(ctx, &[groups]),
            selected: UnifiedTensor::zeros(ctx, &[shape.selected_tokens()]),
        }
    }

    /// Runs the token at `pos` with the projection output `qk` and the rope
    /// rows `rope` (`[2, rot_dim]`); returns the count the call reports.
    fn step(&self, g: &Gpu, qk: &[f32], rope: &[f32], pos: usize, eps: f32) -> Option<usize> {
        let ctx = &g.ctx;
        let qk = UnifiedTensor::new(ctx, qk, &[qk.len()]);
        let rope = UnifiedTensor::new(ctx, rope, &[2, self.shape.rot_dim]);
        g.engine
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
                    eps,
                },
            )
            .unwrap()
    }

    fn read(&self, g: &Gpu, t: &UnifiedTensor) -> Vec<f32> {
        pollster::block_on(t.to_vec(&g.ctx)).unwrap()
    }

    fn kept(&self, g: &Gpu, count: usize) -> Vec<u32> {
        self.read(g, &self.selected)[..count]
            .iter()
            .map(|v| v.to_bits())
            .collect()
    }
}

/// Rotation by the identity: cosine 1 and sine 0 in both rows.
const IDENTITY_ROPE: [f32; 4] = [1.0, 0.0, 1.0, 0.0];

/// One token of the hand-computed fixture: the query values, then the raw key.
fn fixture_token(q: [f32; 4], k: [f32; 4]) -> Vec<f32> {
    q.into_iter().chain(k).collect()
}

/// Groups of 2 tokens, one indexer head of 4 values, no norm weight and no
/// epsilon, so a vector of mean square 4 is normed by exactly 1 / 2, and the
/// identity rotation. The raw keys of group g are `m_g + d` and `m_g - d`, so
/// that their mean is `m_g`, a vector of entries +-2: its normed key is
/// `m_g / 2`. The scale is `1 / sqrt(4) = 1 / 2`. By hand:
///
/// ```text
/// m0 = [ 2, 2, 2, 2]   key0 = [ 1, 1, 1, 1]
/// m1 = [ 2, 2,-2,-2]   key1 = [ 1, 1,-1,-1]
/// m2 = [ 2,-2, 2,-2]   key2 = [ 1,-1, 1,-1]
/// m3 = [-2,-2,-2,-2]   key3 = [-1,-1,-1,-1]
/// m4 = [-2, 2,-2, 2]   key4 = [-1, 1,-1, 1]
/// ```
///
/// The budget is 2 groups, so tokens 0 to 4 (2 complete groups) are dense.
#[test]
#[ignore = "needs a GPU"]
fn the_hand_computed_fixture_selects_the_groups_worked_out_by_hand() {
    let (_lock, g) = gpu();
    let shape = Qwen4IndexShape {
        heads: 1,
        head_dim: 4,
        rot_dim: 2,
        group: 2,
        budget_groups: 2,
    };
    let means: [[f32; 4]; 5] = [
        [2.0, 2.0, 2.0, 2.0],
        [2.0, 2.0, -2.0, -2.0],
        [2.0, -2.0, 2.0, -2.0],
        [-2.0, -2.0, -2.0, -2.0],
        [-2.0, 2.0, -2.0, 2.0],
    ];
    let spread = [0.5f32, -1.0, 1.5, 0.0];
    let key = |t: usize| -> [f32; 4] {
        let sign = if t.is_multiple_of(2) { 1.0 } else { -1.0 };
        let m = means[t / 2];
        std::array::from_fn(|i| m[i] + sign * spread[i])
    };
    // The query of each token; only the tokens that select use theirs.
    let up = [2.0, 2.0, 2.0, 2.0];
    let query: [[f32; 4]; 10] = [
        up,
        up,
        up,
        up,
        up,
        [2.0, 2.0, 2.0, -2.0],  // token 5
        up,                     // token 6
        up,                     // token 7
        [2.0, 2.0, 2.0, -2.0],  // token 8
        [2.0, -2.0, 2.0, -2.0], // token 9
    ];
    let ix = Indexer::new(g, shape, 10, &[0.0; 4], &[0.0; 4]);
    // (position, count, positions kept), worked out by hand:
    //  token 5: groups 0,1,2 score 1,1,1 -> the tie keeps groups 0 and 1.
    //  token 6: scores 2,0,0 -> group 0, then the tie of zeros keeps group 1;
    //           the open group has token 6.
    //  token 7: scores 2,0,0,0 (group 3 is -2, cut to 0) -> groups 0 and 1.
    //  token 8: scores 1,1,1,0 -> groups 0 and 1; the open group has token 8.
    //  token 9: scores 0,0,2,0,0 -> group 2, then the lowest of the zeros,
    //           group 0.
    let want: [(usize, usize, &[u32]); 5] = [
        (5, 4, &[0, 1, 2, 3]),
        (6, 5, &[0, 1, 2, 3, 6]),
        (7, 4, &[0, 1, 2, 3]),
        (8, 5, &[0, 1, 2, 3, 8]),
        (9, 4, &[0, 1, 4, 5]),
    ];
    for (pos, query) in query.iter().enumerate() {
        let rope = IDENTITY_ROPE;
        let got = ix.step(g, &fixture_token(*query, key(pos)), &rope, pos, 0.0);
        match want.iter().find(|(p, _, _)| *p == pos) {
            None => assert_eq!(got, None, "token {pos} sees at most 2 complete groups"),
            Some(&(_, count, kept)) => {
                assert_eq!(got, Some(count), "token {pos}");
                assert_eq!(ix.kept(g, count), kept, "token {pos}");
            }
        }
        if pos == 9 {
            let scores = ix.read(g, &ix.scores);
            for (group, want) in [0.0f32, 0.0, 2.0, 0.0, 0.0].into_iter().enumerate() {
                assert!(
                    (scores[group] - want).abs() < 1e-5,
                    "score of group {group}: {} against {want}",
                    scores[group]
                );
            }
        }
    }
    // The keys of the five complete groups.
    let keys = ix.read(g, &ix.keys);
    for (group, m) in means.iter().enumerate() {
        for i in 0..4 {
            let want = m[i] / 2.0;
            assert!(
                (keys[group * 4 + i] - want).abs() < 1e-5,
                "key {group}[{i}]: {} against {want}",
                keys[group * 4 + i]
            );
        }
    }
}

/// A token that runs twice leaves the same state: the open group keeps one
/// raw key per token, not a running sum.
#[test]
#[ignore = "needs a GPU"]
fn a_token_that_runs_twice_leaves_the_same_keys() {
    let (_lock, g) = gpu();
    let shape = Qwen4IndexShape {
        heads: 1,
        head_dim: 4,
        rot_dim: 2,
        group: 4,
        budget_groups: 8,
    };
    let mut rng = Rng(7);
    let tokens: Vec<Vec<f32>> = (0..8).map(|_| rng.vec(8, 2.0)).collect();
    let run = |repeat: bool| {
        let ix = Indexer::new(g, shape, 8, &[0.1; 4], &[0.2; 4]);
        for (pos, qk) in tokens.iter().enumerate() {
            let rope = qwen4_index_rope(1.0e7, 2, pos, 4);
            ix.step(g, qk, &rope, pos, 1e-6);
            if repeat && pos % 4 != 3 {
                ix.step(g, qk, &rope, pos, 1e-6);
            }
        }
        ix.read(g, &ix.keys)
    };
    assert_eq!(run(false), run(true));
}

/// The indexer rule in f64: the score of every complete group for the query
/// at position `pos`, from the raw projection outputs of all tokens.
fn reference_scores(
    shape: Qwen4IndexShape,
    theta: f64,
    eps: f64,
    q_w: &[f32],
    k_w: &[f32],
    qk: &[Vec<f32>],
    pos: usize,
) -> Vec<f64> {
    let (h, d, rot, group) = (shape.heads, shape.head_dim, shape.rot_dim, shape.group);
    let norm_rope = |x: &[f64], w: &[f32], at: usize| -> Vec<f64> {
        let ss: f64 = x.iter().map(|v| v * v).sum();
        let inv = 1.0 / (ss / d as f64 + eps).sqrt();
        let y: Vec<f64> = x
            .iter()
            .zip(w)
            .map(|(&v, &w)| v * inv * (1.0 + f64::from(w)))
            .collect();
        let half = rot / 2;
        let mut out = y.clone();
        for i in 0..half {
            let angle = at as f64 * theta.powf(-((2 * i) as f64) / rot as f64);
            let (c, s) = (angle.cos(), angle.sin());
            out[i] = y[i] * c - y[i + half] * s;
            out[i + half] = y[i + half] * c + y[i] * s;
        }
        out
    };
    let groups = (pos + 1) / group;
    let queries: Vec<Vec<f64>> = (0..h)
        .map(|head| {
            let raw: Vec<f64> = qk[pos][head * d..(head + 1) * d]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            norm_rope(&raw, q_w, pos)
        })
        .collect();
    (0..groups)
        .map(|gr| {
            let mean: Vec<f64> = (0..d)
                .map(|i| {
                    (0..group)
                        .map(|t| f64::from(qk[gr * group + t][h * d + i]))
                        .sum::<f64>()
                        / group as f64
                })
                .collect();
            let key = norm_rope(&mean, k_w, gr * group);
            queries
                .iter()
                .map(|q| q.iter().zip(&key).map(|(a, b)| a * b).sum::<f64>().max(0.0))
                .sum::<f64>()
                / (d as f64).sqrt()
        })
        .collect()
}

/// Runs `n` random tokens through the indexer and checks the last selection
/// against the f64 rule: every kept group scores at least the threshold minus
/// a tolerance, every group above the threshold plus a tolerance is kept, the
/// positions ascend, and the tail follows.
fn check_selection(shape: Qwen4IndexShape, n: usize, seed: u64) {
    let (_lock, g) = gpu();
    const THETA: f64 = 10_000_000.0;
    const EPS: f32 = 1e-6;
    let (d, group) = (shape.head_dim, shape.group);
    let mut rng = Rng(seed);
    let q_w = rng.vec(d, 0.5);
    let k_w = rng.vec(d, 0.5);
    let qk: Vec<Vec<f32>> = (0..n)
        .map(|_| rng.vec((shape.heads + 1) * d, 2.0))
        .collect();
    let ix = Indexer::new(g, shape, n, &q_w, &k_w);
    let mut last = None;
    for (pos, tokens) in qk.iter().enumerate() {
        let rope = qwen4_index_rope(THETA, shape.rot_dim, pos, group);
        last = ix.step(g, tokens, &rope, pos, EPS);
    }
    let pos = n - 1;
    let groups = n / group;
    let tail = n % group;
    let count = last.unwrap();
    assert_eq!(count, shape.budget_groups * group + tail);
    let kept = ix.kept(g, count);
    assert!(kept.windows(2).all(|w| w[0] < w[1]), "positions ascend");
    let (body, tail_positions) = kept.split_at(shape.budget_groups * group);
    let want_tail: Vec<u32> = (groups * group..n).map(|t| t as u32).collect();
    assert_eq!(tail_positions, want_tail.as_slice());
    let chosen: Vec<usize> = body
        .chunks(group)
        .map(|c| {
            let first = c[0] as usize;
            assert_eq!(first % group, 0, "a kept group starts on a group boundary");
            for (j, &p) in c.iter().enumerate() {
                assert_eq!(p as usize, first + j, "a kept group is whole");
            }
            first / group
        })
        .collect();

    let scores = reference_scores(shape, THETA, f64::from(EPS), &q_w, &k_w, &qk, pos);
    let mut sorted = scores.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let threshold = sorted[shape.budget_groups - 1];
    let slack = 2e-4 * (1.0 + threshold.abs());
    for &gr in &chosen {
        assert!(
            scores[gr] >= threshold - slack,
            "group {gr} scores {} under the threshold {threshold}",
            scores[gr]
        );
    }
    for (gr, &s) in scores.iter().enumerate() {
        if s > threshold + slack {
            assert!(
                chosen.contains(&gr),
                "group {gr} scores {s} and is not kept"
            );
        }
    }
    let device = ix.read(g, &ix.scores);
    let worst = max_abs_diff_f64(&device[..scores.len()], &scores);
    eprintln!(
        "indexer {}x{}, {n} tokens, {groups} groups: largest score error {worst:.3e}, threshold {threshold:.4}",
        shape.heads, shape.head_dim
    );
    assert!(worst.is_finite() && worst < 1e-3, "score error {worst}");
}

#[test]
#[ignore = "needs a GPU"]
fn the_selection_matches_the_f64_rule_at_the_real_shape() {
    // 2,402 tokens: 600 complete groups past the budget of 512, two tokens
    // in the open group, and 3 groups per thread of the selection kernel.
    check_selection(
        Qwen4IndexShape {
            heads: 4,
            head_dim: 128,
            rot_dim: 64,
            group: 4,
            budget_groups: 512,
        },
        2402,
        11,
    );
}

#[test]
#[ignore = "needs a GPU"]
fn the_selection_matches_the_f64_rule_on_a_small_shape() {
    check_selection(
        Qwen4IndexShape {
            heads: 2,
            head_dim: 16,
            rot_dim: 8,
            group: 3,
            budget_groups: 8,
        },
        61,
        5,
    );
}

/// The attention over a list of keys.
const ATTN: Qwen4AttnShape = Qwen4AttnShape {
    heads: 2,
    kv_heads: 1,
    head_dim: 8,
    rot_dim: 4,
};

/// The attention inputs of `n` tokens.
struct Seq {
    qg: Vec<Vec<f32>>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    q_w: Vec<f32>,
    k_w: Vec<f32>,
}

fn sequence(n: usize, seed: u64) -> Seq {
    let mut rng = Rng(seed);
    let (h, kv, d) = (ATTN.heads, ATTN.kv_heads, ATTN.head_dim);
    Seq {
        qg: (0..n).map(|_| rng.vec(h * 2 * d, 2.0)).collect(),
        k: (0..n).map(|_| rng.vec(kv * d, 2.0)).collect(),
        v: (0..n).map(|_| rng.vec(kv * d, 1.0)).collect(),
        q_w: rng.vec(d, 0.5),
        k_w: rng.vec(d, 0.5),
    }
}

/// Runs the tokens `0..=pos` through the attention, the first `pos` one by
/// one, and the last one with `selected` when it is given. Returns its
/// output.
fn run_attention(g: &Gpu, seq: &Seq, pos: usize, selected: Option<&[u32]>) -> Vec<f32> {
    let ctx = &g.ctx;
    let d = ATTN.head_dim;
    let q_norm = UnifiedTensor::new(ctx, &seq.q_w, &[d]);
    let k_norm = UnifiedTensor::new(ctx, &seq.k_w, &[d]);
    let k_cache = UnifiedTensor::zeros_f16(ctx, &[pos + 1, ATTN.kv_heads, d]);
    let v_cache = UnifiedTensor::zeros_f16(ctx, &[pos + 1, ATTN.kv_heads, d]);
    let mut last = Vec::new();
    for t in 0..=pos {
        let qg = UnifiedTensor::new(ctx, &seq.qg[t], &[1, ATTN.heads * 2 * d]);
        let k = UnifiedTensor::new(ctx, &seq.k[t], &[1, ATTN.kv_heads * d]);
        let v = UnifiedTensor::new(ctx, &seq.v[t], &[1, ATTN.kv_heads * d]);
        let rope = UnifiedTensor::new(
            ctx,
            &qwen4_rope_table(1.0e7, ATTN.rot_dim, t, 1),
            &[1, ATTN.rot_dim],
        );
        let out = UnifiedTensor::empty(ctx, &[1, ATTN.heads * d]);
        let args = Qwen4AttnArgs {
            qg: &qg,
            k: &k,
            v: &v,
            q_norm: &q_norm,
            k_norm: &k_norm,
            rope: &rope,
            k_cache: &k_cache,
            v_cache: &v_cache,
            pos0: t,
            out: &out,
            eps: 1e-6,
        };
        match (t == pos, selected) {
            (true, Some(list)) => {
                let bits: Vec<f32> = list.iter().map(|&p| f32::from_bits(p)).collect();
                let list = UnifiedTensor::new(ctx, &bits, &[bits.len()]);
                g.engine
                    .qwen4_attention_selected(ctx, ATTN, &args, &list, bits.len())
                    .unwrap();
            }
            _ => g.engine.qwen4_attention(ctx, ATTN, &args).unwrap(),
        }
        last = pollster::block_on(out.to_vec(ctx)).unwrap();
    }
    last
}

#[test]
#[ignore = "needs a GPU"]
fn attention_over_every_position_equals_the_dense_attention() {
    let (_lock, g) = gpu();
    // Three chunks of keys: the list crosses the chunk size of the kernel.
    let pos = 300;
    let seq = sequence(pos + 1, 3);
    let all: Vec<u32> = (0..=pos as u32).collect();
    let dense = run_attention(g, &seq, pos, None);
    let listed = run_attention(g, &seq, pos, Some(&all));
    assert_eq!(
        dense, listed,
        "the full list reads the same keys in the same order"
    );
}

/// The attention of the new token over the positions `kept` in f64, with the
/// f16 rounding of the cache.
fn reference_attention(seq: &Seq, pos: usize, kept: &[u32]) -> Vec<f64> {
    let (h, d, rot) = (ATTN.heads, ATTN.head_dim, ATTN.rot_dim);
    let round = |x: f64| f64::from(half::f16::from_f64(x).to_f32());
    let norm_rope = |x: &[f32], w: &[f32], at: usize| -> Vec<f64> {
        let ss: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let inv = 1.0 / (ss / d as f64 + 1e-6).sqrt();
        let y: Vec<f64> = x
            .iter()
            .zip(w)
            .map(|(&v, &w)| f64::from(v) * inv * (1.0 + f64::from(w)))
            .collect();
        let mut out = y.clone();
        for i in 0..rot / 2 {
            let angle = at as f64 * 1.0e7f64.powf(-((2 * i) as f64) / rot as f64);
            let (c, s) = (angle.cos(), angle.sin());
            out[i] = y[i] * c - y[i + rot / 2] * s;
            out[i + rot / 2] = y[i + rot / 2] * c + y[i] * s;
        }
        out
    };
    let keys: Vec<Vec<f64>> = kept
        .iter()
        .map(|&p| {
            norm_rope(&seq.k[p as usize], &seq.k_w, p as usize)
                .into_iter()
                .map(round)
                .collect()
        })
        .collect();
    let mut out = Vec::new();
    for head in 0..h {
        let row = &seq.qg[pos][head * 2 * d..(head + 1) * 2 * d];
        let q = norm_rope(&row[..d], &seq.q_w, pos);
        let scores: Vec<f64> = keys
            .iter()
            .map(|k| q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() / (d as f64).sqrt())
            .collect();
        let top = scores.iter().copied().fold(f64::MIN, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let total: f64 = weights.iter().sum();
        for i in 0..d {
            let mix: f64 = kept
                .iter()
                .zip(&weights)
                .map(|(&p, w)| w * round(f64::from(seq.v[p as usize][i])))
                .sum::<f64>()
                / total;
            let gate = f64::from(row[d + i]);
            out.push(mix / (1.0 + (-gate).exp()));
        }
    }
    out
}

#[test]
#[ignore = "needs a GPU"]
fn attention_over_a_list_matches_the_f64_reference_on_those_keys() {
    let (_lock, g) = gpu();
    let pos = 400;
    let seq = sequence(pos + 1, 4);
    // Scattered positions, the current token among them, and 134 keys: two
    // chunks of the kernel.
    let mut kept: Vec<u32> = (0..pos as u32)
        .filter(|p| p % 2 == 1 && p % 3 != 0)
        .collect();
    kept.push(pos as u32);
    let got = run_attention(g, &seq, pos, Some(&kept));
    let want = reference_attention(&seq, pos, &kept);
    let err = max_abs_diff_f64(&got, &want);
    eprintln!(
        "selected attention over {} keys: max error {err:.3e}",
        kept.len()
    );
    assert!(err.is_finite() && err < 2e-4, "max error {err}");
}

#[test]
#[ignore = "needs a GPU"]
fn a_list_the_attention_cannot_use_is_refused() {
    let (_lock, g) = gpu();
    let ctx = &g.ctx;
    let d = ATTN.head_dim;
    let qg = UnifiedTensor::zeros(ctx, &[1, ATTN.heads * 2 * d]);
    let k = UnifiedTensor::zeros(ctx, &[1, ATTN.kv_heads * d]);
    let v = UnifiedTensor::zeros(ctx, &[1, ATTN.kv_heads * d]);
    let w = UnifiedTensor::zeros(ctx, &[d]);
    let rope = UnifiedTensor::zeros(ctx, &[1, ATTN.rot_dim]);
    let cache = UnifiedTensor::zeros_f16(ctx, &[4, ATTN.kv_heads, d]);
    let out = UnifiedTensor::empty(ctx, &[1, ATTN.heads * d]);
    let args = Qwen4AttnArgs {
        qg: &qg,
        k: &k,
        v: &v,
        q_norm: &w,
        k_norm: &w,
        rope: &rope,
        k_cache: &cache,
        v_cache: &cache,
        pos0: 2,
        out: &out,
        eps: 1e-6,
    };
    let list = UnifiedTensor::zeros(ctx, &[8]);
    // No keys, and more keys than the cache holds.
    for count in [0, 4] {
        let error = g
            .engine
            .qwen4_attention_selected(ctx, ATTN, &args, &list, count)
            .unwrap_err();
        assert!(error.contains("selected keys"), "{error}");
    }
    // A list shorter than the count it is given.
    let short = UnifiedTensor::zeros(ctx, &[1]);
    let error = g
        .engine
        .qwen4_attention_selected(ctx, ATTN, &args, &short, 2)
        .unwrap_err();
    assert!(error.contains("at least 2 positions"), "{error}");
}

#[test]
#[ignore = "needs a GPU"]
fn paged_indexer_matches_contiguous_indexer_across_scrambled_pages() {
    use ferrotensor_backend::PAGE;
    let (_lock, g) = gpu();
    let ctx = &g.ctx;
    let shape = Qwen4IndexShape {
        heads: 4,
        head_dim: 128,
        rot_dim: 64,
        group: 4,
        budget_groups: 32,
    };
    let n = 301usize;
    let mut rng = Rng(123);
    let q_w = rng.vec(shape.head_dim, 0.5);
    let k_w = rng.vec(shape.head_dim, 0.5);
    let tokens: Vec<Vec<f32>> = (0..n)
        .map(|_| rng.vec((shape.heads + 1) * shape.head_dim, 2.0))
        .collect();
    let contig = Indexer::new(g, shape, n, &q_w, &k_w);
    let pages_host: [u32; 3] = [3, 0, 2];
    let page_table = Qwen4PageTable::new(ctx, &pages_host);
    let page_groups = PAGE / shape.group;
    let aux = UnifiedTensor::zeros(ctx, &[5, page_groups, shape.head_dim]);
    let krows = UnifiedTensor::zeros(ctx, &[shape.group, shape.head_dim]);
    let q_buf = UnifiedTensor::zeros(ctx, &[shape.heads * shape.head_dim]);
    let scores_buf = UnifiedTensor::zeros(ctx, &[n.div_ceil(shape.group)]);
    let selected_buf = UnifiedTensor::zeros(ctx, &[shape.selected_tokens()]);
    for (pos, qk_vals) in tokens.iter().enumerate() {
        let rope_vals = qwen4_index_rope(1.0e7, shape.rot_dim, pos, shape.group);
        let c_cnt = contig.step(g, qk_vals, &rope_vals, pos, 1e-6);
        let qk_t = UnifiedTensor::new(ctx, qk_vals, &[qk_vals.len()]);
        let rope_t = UnifiedTensor::new(ctx, &rope_vals, &[2, shape.rot_dim]);
        let p_cnt = g
            .engine
            .qwen4_index(
                ctx,
                shape,
                &Qwen4IndexArgs {
                    qk: &qk_t,
                    q_norm: &contig.q_norm,
                    k_norm: &contig.k_norm,
                    rope: &rope_t,
                    q: &q_buf,
                    krows: &krows,
                    keys: &aux,
                    pages: Some(&page_table),
                    scores: &scores_buf,
                    selected: &selected_buf,
                    pos,
                    eps: 1e-6,
                },
            )
            .unwrap();
        assert_eq!(c_cnt, p_cnt, "pos {pos}");
        if let Some(count) = c_cnt {
            let p_kept: Vec<u32> = contig.read(g, &selected_buf)[..count]
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(contig.kept(g, count), p_kept, "pos {pos}");
        }
    }

    // Reject out-of-range page IDs and undersized page lists cleanly.
    let qk_t = UnifiedTensor::new(ctx, &tokens[0], &[tokens[0].len()]);
    let rope_vals = qwen4_index_rope(1.0e7, shape.rot_dim, 0, shape.group);
    let rope_t = UnifiedTensor::new(ctx, &rope_vals, &[2, shape.rot_dim]);
    let bad_pages = Qwen4PageTable::new(ctx, &[3u32, 99, 2]);
    let short_pages = Qwen4PageTable::new(ctx, &pages_host[..1]);
    assert!(g
        .engine
        .qwen4_index(
            ctx,
            shape,
            &Qwen4IndexArgs {
                qk: &qk_t,
                q_norm: &contig.q_norm,
                k_norm: &contig.k_norm,
                rope: &rope_t,
                q: &q_buf,
                krows: &krows,
                keys: &aux,
                pages: Some(&bad_pages),
                scores: &scores_buf,
                selected: &selected_buf,
                pos: PAGE,
                eps: 1e-6,
            },
        )
        .is_err());
    assert!(g
        .engine
        .qwen4_index(
            ctx,
            shape,
            &Qwen4IndexArgs {
                qk: &qk_t,
                q_norm: &contig.q_norm,
                k_norm: &contig.k_norm,
                rope: &rope_t,
                q: &q_buf,
                krows: &krows,
                keys: &aux,
                pages: Some(&short_pages),
                scores: &scores_buf,
                selected: &selected_buf,
                pos: PAGE,
                eps: 1e-6,
            },
        )
        .is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn qwen4_index_select_propagates_nan_and_pos_inf() {
    let (_lock, g) = gpu();
    let shape = Qwen4IndexShape {
        heads: 2,
        head_dim: 4,
        rot_dim: 2,
        group: 2,
        budget_groups: 2,
    };
    let q_w = [0.0f32; 4];
    let k_w = [0.0f32; 4];

    // Case 1: group 1 receives a NaN key while groups 0, 2, 3 are finite.
    // qwen4_index_select must keep NaN in scores[1] and include group 1 in selected
    // instead of turning NaN into 0.0 and dropping it.
    let idx_nan = Indexer::new(g, shape, 8, &q_w, &k_w);
    let q_pos = [1.0f32; 8];
    let k_finite = [1.0f32, 1.0, 1.0, 1.0];
    let k_nan = [f32::NAN, 1.0, 1.0, 1.0];
    for pos in 0..8usize {
        let k = if pos == 2 || pos == 3 {
            k_nan
        } else {
            k_finite
        };
        let qk: Vec<f32> = q_pos.into_iter().chain(k).collect();
        let res = idx_nan.step(g, &qk, &IDENTITY_ROPE, pos, 1e-6);
        if pos == 7 {
            let count = res.unwrap();
            let scores = idx_nan.read(g, &idx_nan.scores);
            assert!(
                scores[1].is_nan(),
                "group 1 NaN key must produce NaN score, got {}",
                scores[1]
            );
            assert_eq!(
                scores[1].to_bits(),
                0x7fc0_0000u32,
                "group 1 NaN score must be canonical +qNaN"
            );
            assert!(scores[0].is_finite() && scores[2].is_finite() && scores[3].is_finite());
            let kept = idx_nan.kept(g, count);
            assert!(
                kept.contains(&2) && kept.contains(&3),
                "NaN group 1 (positions 2,3) must stay visible in selected: {kept:?}"
            );
        }
    }

    // Case 2: group 2 receives a +inf key -> score is +inf (or NaN from inf/inf RMSNorm)
    // and stays visible in selected. Also test directly injecting +inf into keys[2].
    let idx_inf = Indexer::new(g, shape, 8, &q_w, &k_w);
    let qk_fin: Vec<f32> = q_pos.into_iter().chain(k_finite).collect();
    for pos in 0..7usize {
        let _ = idx_inf.step(g, &qk_fin, &IDENTITY_ROPE, pos, 1e-6);
    }
    let mut keys_data = idx_inf.read(g, &idx_inf.keys);
    keys_data[2 * 4] = f32::INFINITY;
    idx_inf
        .keys
        .write_data(&g.ctx, bytemuck::cast_slice(&keys_data));
    let count = idx_inf.step(g, &qk_fin, &IDENTITY_ROPE, 7, 1e-6).unwrap();
    let scores = idx_inf.read(g, &idx_inf.scores);
    assert!(
        scores[2].is_infinite() && scores[2].is_sign_positive(),
        "group 2 +inf key must produce +inf score, got {}",
        scores[2]
    );
    let kept = idx_inf.kept(g, count);
    assert!(
        kept.contains(&4) && kept.contains(&5),
        "+inf group 2 (positions 4,5) must be selected: {kept:?}"
    );

    // Case 3: group 0 receives a -inf key while groups 1, 2, 3 are finite positive ->
    // ReLU maps -inf to canonical +0.0 (0x00000000) and positive groups win selection.
    let idx_neginf = Indexer::new(g, shape, 8, &q_w, &k_w);
    for pos in 0..7usize {
        let _ = idx_neginf.step(g, &qk_fin, &IDENTITY_ROPE, pos, 1e-6);
    }
    let mut keys_neg = idx_neginf.read(g, &idx_neginf.keys);
    keys_neg[0] = f32::NEG_INFINITY;
    idx_neginf
        .keys
        .write_data(&g.ctx, bytemuck::cast_slice(&keys_neg));
    let count = idx_neginf
        .step(g, &qk_fin, &IDENTITY_ROPE, 7, 1e-6)
        .unwrap();
    let scores = idx_neginf.read(g, &idx_neginf.scores);
    assert_eq!(
        scores[0].to_bits(),
        0u32,
        "group 0 -inf key must map to canonical +0.0, got {} ({:#x})",
        scores[0],
        scores[0].to_bits()
    );
    let kept = idx_neginf.kept(g, count);
    assert!(
        !kept.contains(&0) && !kept.contains(&1),
        "-inf group 0 must not displace positive finite groups: {kept:?}"
    );

    // Case 4: > 32 heads exercises the second branch of qwen4_index_select on NaN.
    let wide_shape = Qwen4IndexShape {
        heads: 36,
        head_dim: 4,
        rot_dim: 2,
        group: 2,
        budget_groups: 2,
    };
    let idx_wide = Indexer::new(g, wide_shape, 8, &q_w, &k_w);
    let q_wide = [1.0f32; 36 * 4];
    for pos in 0..8usize {
        let k = if pos == 2 || pos == 3 {
            k_nan
        } else {
            k_finite
        };
        let qk: Vec<f32> = q_wide.into_iter().chain(k).collect();
        let res = idx_wide.step(g, &qk, &IDENTITY_ROPE, pos, 1e-6);
        if pos == 7 {
            let count = res.unwrap();
            let scores = idx_wide.read(g, &idx_wide.scores);
            assert!(
                scores[1].is_nan(),
                "wide (>32 heads) group 1 NaN key must produce NaN score, got {}",
                scores[1]
            );
            assert_eq!(
                scores[1].to_bits(),
                0x7fc0_0000u32,
                "wide (>32 heads) NaN score must be canonical +qNaN"
            );
            let kept = idx_wide.kept(g, count);
            assert!(
                kept.contains(&2) && kept.contains(&3),
                "wide (>32 heads) NaN group 1 must stay visible in selected: {kept:?}"
            );
        }
    }
}
