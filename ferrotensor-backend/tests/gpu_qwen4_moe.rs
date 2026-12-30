//! The Qwen4 MoE block (router softmax, top-k, renormalised weights, fused
//! gate_up and down experts read from a slot buffer, shared expert behind its
//! sigmoid gate) against an f64 CPU reference. Run it with:
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor-backend --test gpu_qwen4_moe -- --ignored --test-threads=1
//! ```
//!
//! `FERROTENSOR_QWEN4_TINY_FIXTURE` may name the directory of the tiny Qwen4
//! checkpoint in the layout of the real one (`model.safetensors` with the text
//! tensors under `model.language_model.` and the fused `experts.gate_up_proj`
//! and `experts.down_proj`); the fixture tests then run
//! the MoE weights of its layers 0 and 3, and are skipped without it.

#![allow(clippy::unwrap_used, clippy::panic, clippy::too_many_arguments)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;
#[path = "common/st.rs"]
mod st;
#[path = "support/mod.rs"]
mod support;

use ferrotensor_backend::{
    moe_route, moe_route_skipping, ComputeEngine, ExpertEncoding, ExpertSlots, ExpertStore,
    LateExpert, LateInputs, MoeBlock, PlacedExperts, RowBatch, RowBuffers, RowEntry, RowPicks,
    UnifiedTensor, WgpuContext,
};
use gpu_lock::GpuLock;

struct Gpu {
    engine: ComputeEngine,
    ctx: WgpuContext,
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.ctx.synchronize();
    }
}

fn gpu() -> (GpuLock, Gpu) {
    let lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    (lock, Gpu { engine, ctx })
}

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

fn round_f16(x: f32) -> f64 {
    f64::from(half::f16::from_f32(x).to_f32())
}

/// One expert's weights as f32 (to be rounded to f16 on the device).
#[derive(Clone)]
struct Expert {
    gate_up: Vec<f32>,
    down: Vec<f32>,
}

fn random_expert(rng: &mut Rng, hidden: usize, inter: usize) -> Expert {
    Expert {
        gate_up: rng.vec(2 * inter * hidden, 0.04),
        down: rng.vec(hidden * inter, 0.06),
    }
}

/// `down (silu(gate x) * up x)` in f64 on the f16-rounded weights.
fn expert_ref(e: &Expert, x: &[f32], hidden: usize, inter: usize) -> Vec<f64> {
    let dot = |row: usize| -> f64 {
        (0..hidden)
            .map(|c| round_f16(e.gate_up[row * hidden + c]) * f64::from(x[c]))
            .sum()
    };
    let act: Vec<f64> = (0..inter)
        .map(|i| {
            let g = dot(i);
            g / (1.0 + (-g).exp()) * dot(inter + i)
        })
        .collect();
    (0..hidden)
        .map(|r| {
            (0..inter)
                .map(|i| round_f16(e.down[r * inter + i]) * act[i])
                .sum()
        })
        .collect()
}

fn max_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

fn max_err(got: &[f32], want: &[f64]) -> f64 {
    support::max_abs_diff_f64(got, want)
}

fn load(g: &Gpu, slots: &ExpertSlots, at: usize, e: &Expert) {
    slots
        .write_expert_f32(&g.ctx, at, &e.gate_up, &e.down)
        .unwrap();
}

fn read(g: &Gpu, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(&g.ctx)).unwrap()
}

/// The identity map of resident experts.
fn resident(experts: &[u32]) -> Result<Vec<u32>, String> {
    Ok(experts.to_vec())
}

#[test]
#[ignore = "needs a GPU"]
fn routed_experts_match_the_reference_at_three_sizes() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    // (hidden, inter, experts, k): the tiny fixture's, a middle one and the
    // shape of the 35B model's routed experts.
    for (hidden, inter, experts, k) in [(128, 16, 8, 2), (512, 256, 16, 4), (2048, 512, 16, 8)] {
        let mut rng = Rng(100 + hidden as u64);
        let slots = ExpertSlots::new(&g.ctx, experts, hidden, inter).unwrap();
        let pool: Vec<Expert> = (0..experts)
            .map(|_| random_expert(&mut rng, hidden, inter))
            .collect();
        for (s, e) in pool.iter().enumerate() {
            load(g, &slots, s, e);
        }
        let n = 3;
        let x = rng.vec(n * hidden, 1.0);
        let xt = UnifiedTensor::new(&g.ctx, &x, &[n, hidden]);
        let out = UnifiedTensor::zeros(&g.ctx, &[n, hidden]);
        let mut worst = 0.0f64;
        for t in 0..n {
            // Distinct slots in a token-dependent order.
            let ids: Vec<u32> = (0..k).map(|j| ((t * 5 + j * 3) % experts) as u32).collect();
            let w = rng
                .vec(k, 0.5)
                .into_iter()
                .map(f32::abs)
                .collect::<Vec<_>>();
            let wt = UnifiedTensor::new(&g.ctx, &w, &[k]);
            g.engine
                .moe_experts(&g.ctx, &slots, &xt, t, &ids, &wt, &out, false)
                .unwrap();
            let mut want = vec![0.0f64; hidden];
            for (j, &s) in ids.iter().enumerate() {
                let y = expert_ref(
                    &pool[s as usize],
                    &x[t * hidden..(t + 1) * hidden],
                    hidden,
                    inter,
                );
                for r in 0..hidden {
                    want[r] += f64::from(w[j]) * y[r];
                }
            }
            let got = read(g, &out);
            worst = max_nan(worst, max_err(&got[t * hidden..(t + 1) * hidden], &want));
        }
        eprintln!("experts H={hidden} I={inter} k={k}: max error {worst:.3e}");
        assert!(worst < 2e-4, "H={hidden}: {worst}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_slot_holding_an_expert_is_the_callers_choice() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter, experts, k) = (128, 16, 8, 3);
    let mut rng = Rng(7);
    let pool: Vec<Expert> = (0..experts)
        .map(|_| random_expert(&mut rng, hidden, inter))
        .collect();
    // Expert e lives in slot perm[e] of a buffer with spare slots.
    let perm = [11usize, 4, 9, 0, 7, 2, 13, 5];
    let slots = ExpertSlots::new(&g.ctx, 14, hidden, inter).unwrap();
    for (e, &s) in perm.iter().enumerate() {
        load(g, &slots, s, &pool[e]);
    }
    let x = rng.vec(hidden, 1.0);
    let xt = UnifiedTensor::new(&g.ctx, &x, &[1, hidden]);
    let picked = [6u32, 1, 3];
    let slot_ids: Vec<u32> = picked.iter().map(|&e| perm[e as usize] as u32).collect();
    let w = [0.5f32, 0.3, 0.2];
    let wt = UnifiedTensor::new(&g.ctx, &w, &[k]);
    let out = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
    g.engine
        .moe_experts(&g.ctx, &slots, &xt, 0, &slot_ids, &wt, &out, false)
        .unwrap();
    let mut want = vec![0.0f64; hidden];
    for (j, &e) in picked.iter().enumerate() {
        let y = expert_ref(&pool[e as usize], &x, hidden, inter);
        for r in 0..hidden {
            want[r] += f64::from(w[j]) * y[r];
        }
    }
    let err = max_err(&read(g, &out), &want);
    eprintln!("experts in shuffled slots: max error {err:.3e}");
    assert!(err < 2e-4);
}

#[test]
#[ignore = "needs a GPU"]
fn a_slot_can_be_refilled_between_tokens() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter) = (128, 16);
    let mut rng = Rng(8);
    let (a, b) = (
        random_expert(&mut rng, hidden, inter),
        random_expert(&mut rng, hidden, inter),
    );
    let slots = ExpertSlots::new(&g.ctx, 1, hidden, inter).unwrap();
    let x = rng.vec(hidden, 1.0);
    let xt = UnifiedTensor::new(&g.ctx, &x, &[1, hidden]);
    let wt = UnifiedTensor::new(&g.ctx, &[1.0], &[1]);
    // Both calls are recorded before anything is read back: the write for the
    // second expert must not reach the device ahead of the first call.
    let out_a = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
    let out_b = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
    load(g, &slots, 0, &a);
    g.engine
        .moe_experts(&g.ctx, &slots, &xt, 0, &[0], &wt, &out_a, false)
        .unwrap();
    load(g, &slots, 0, &b);
    g.engine
        .moe_experts(&g.ctx, &slots, &xt, 0, &[0], &wt, &out_b, false)
        .unwrap();
    let (ea, eb) = (
        max_err(&read(g, &out_a), &expert_ref(&a, &x, hidden, inter)),
        max_err(&read(g, &out_b), &expert_ref(&b, &x, hidden, inter)),
    );
    eprintln!("refilled slot: first expert {ea:.3e}, second {eb:.3e}");
    assert!(ea < 2e-4 && eb < 2e-4);
}

#[test]
#[ignore = "needs a GPU"]
fn accumulate_adds_to_the_output_and_replace_does_not() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter) = (128, 16);
    let mut rng = Rng(9);
    let e = random_expert(&mut rng, hidden, inter);
    let slots = ExpertSlots::new(&g.ctx, 1, hidden, inter).unwrap();
    load(g, &slots, 0, &e);
    let x = rng.vec(hidden, 1.0);
    let xt = UnifiedTensor::new(&g.ctx, &x, &[1, hidden]);
    let wt = UnifiedTensor::new(&g.ctx, &[2.0], &[1]);
    let start = rng.vec(hidden, 3.0);
    let y = expert_ref(&e, &x, hidden, inter);
    for accumulate in [false, true] {
        let out = UnifiedTensor::new(&g.ctx, &start, &[1, hidden]);
        g.engine
            .moe_experts(&g.ctx, &slots, &xt, 0, &[0], &wt, &out, accumulate)
            .unwrap();
        let want: Vec<f64> = (0..hidden)
            .map(|r| 2.0 * y[r] + if accumulate { f64::from(start[r]) } else { 0.0 })
            .collect();
        let err = max_err(&read(g, &out), &want);
        assert!(err < 2e-4, "accumulate {accumulate}: {err}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_shared_expert_is_scaled_by_its_sigmoid_gate() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter) = (512, 64);
    let mut rng = Rng(10);
    let e = random_expert(&mut rng, hidden, inter);
    let shared = ExpertSlots::new(&g.ctx, 1, hidden, inter).unwrap();
    load(g, &shared, 0, &e);
    let n = 2;
    let x = rng.vec(n * hidden, 1.0);
    let xt = UnifiedTensor::new(&g.ctx, &x, &[n, hidden]);
    for scale in [0.01f32, 0.1] {
        // A gate dot product of a few units on each side of zero.
        let sg = rng.vec(hidden, scale);
        let gate = UnifiedTensor::new(&g.ctx, &sg, &[hidden]);
        let start = rng.vec(n * hidden, 1.0);
        let out = UnifiedTensor::new(&g.ctx, &start, &[n, hidden]);
        for t in 0..n {
            g.engine
                .moe_shared_expert(&g.ctx, &shared, &gate, &xt, t, &out)
                .unwrap();
        }
        let got = read(g, &out);
        let mut worst = 0.0f64;
        for t in 0..n {
            let row = &x[t * hidden..(t + 1) * hidden];
            let z: f64 = (0..hidden)
                .map(|c| f64::from(sg[c]) * f64::from(row[c]))
                .sum();
            let s = 1.0 / (1.0 + (-z).exp());
            let y = expert_ref(&e, row, hidden, inter);
            let want: Vec<f64> = (0..hidden)
                .map(|r| f64::from(start[t * hidden + r]) + s * y[r])
                .collect();
            worst = max_nan(worst, max_err(&got[t * hidden..(t + 1) * hidden], &want));
        }
        eprintln!("shared expert, gate scale {scale}: max error {worst:.3e}");
        assert!(worst < 2e-4);
    }
}

/// The whole block in f64: routing from f32 logits of the f16-or-f32 router,
/// the picked experts and the shared expert.
struct BlockRef {
    router: Vec<f32>,
    experts: Vec<Expert>,
    shared: Expert,
    shared_gate: Vec<f32>,
    hidden: usize,
    inter: usize,
    shared_inter: usize,
    top_k: usize,
    skip_beta: f32,
}

impl BlockRef {
    fn logits(&self, x: &[f32], router_f16: bool) -> Vec<f64> {
        let e = self.experts.len();
        (0..e)
            .map(|r| {
                (0..self.hidden)
                    .map(|c| {
                        let w = self.router[r * self.hidden + c];
                        let w = if router_f16 {
                            round_f16(w)
                        } else {
                            f64::from(w)
                        };
                        w * f64::from(x[c])
                    })
                    .sum()
            })
            .collect()
    }

    /// The output row and the f64 routing of one token.
    fn forward(&self, x: &[f32], router_f16: bool) -> (Vec<f64>, Vec<u32>, f64) {
        let logits = self.logits(x, router_f16);
        let lf: Vec<f32> = logits.iter().map(|&v| v as f32).collect();
        let routing = moe_route_skipping(&lf, self.top_k, true, self.skip_beta).unwrap();
        // The gap between the k-th and the (k+1)-th logit.
        let mut sorted = logits.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let gap =
            sorted[self.top_k - 1] - sorted.get(self.top_k).copied().unwrap_or(f64::NEG_INFINITY);
        let mut out = vec![0.0f64; self.hidden];
        for (j, &e) in routing.experts.iter().enumerate() {
            let y = expert_ref(&self.experts[e as usize], x, self.hidden, self.inter);
            for r in 0..self.hidden {
                out[r] += f64::from(routing.weights[j]) * y[r];
            }
        }
        let z: f64 = (0..self.hidden)
            .map(|c| f64::from(self.shared_gate[c]) * f64::from(x[c]))
            .sum();
        let s = 1.0 / (1.0 + (-z).exp());
        let y = expert_ref(&self.shared, x, self.hidden, self.shared_inter);
        for r in 0..self.hidden {
            out[r] += s * y[r];
        }
        (out, routing.experts, gap)
    }
}

/// Runs the block on the device for `n` tokens and checks output rows and
/// picks against [`BlockRef`]. A token whose k-th and (k+1)-th logits are
/// closer than 1e-4 may pick either; its output is not compared.
fn check_block(
    g: &Gpu,
    b: &BlockRef,
    n: usize,
    router_f16: bool,
    seed: u64,
    label: &str,
) -> Vec<usize> {
    let (h, e) = (b.hidden, b.experts.len());
    let routed = ExpertSlots::new(&g.ctx, e, h, b.inter).unwrap();
    for (s, ex) in b.experts.iter().enumerate() {
        load(g, &routed, s, ex);
    }
    let shared = ExpertSlots::new(&g.ctx, 1, h, b.shared_inter).unwrap();
    load(g, &shared, 0, &b.shared);
    let router = if router_f16 {
        UnifiedTensor::from_f32_as_f16(&g.ctx, &b.router, &[e, h])
    } else {
        UnifiedTensor::new(&g.ctx, &b.router, &[e, h])
    };
    let shared_gate = UnifiedTensor::new(&g.ctx, &b.shared_gate, &[h]);
    let block = MoeBlock {
        router: &router,
        experts: &routed,
        shared: &shared,
        shared_gate: &shared_gate,
        top_k: b.top_k,
        norm_topk_prob: true,
        skip_beta: b.skip_beta,
    };
    let x = Rng(seed).vec(n * h, 1.0);
    let xt = UnifiedTensor::new(&g.ctx, &x, &[n, h]);
    let out = UnifiedTensor::zeros(&g.ctx, &[n, h]);
    let mut resolved = Vec::new();
    let picks = g
        .engine
        .moe_block_forward(&g.ctx, &block, &xt, &out, &mut |ex| {
            resolved.push(ex.len());
            resident(ex)
        })
        .unwrap();
    assert_eq!(resolved.len(), n, "resolve runs once per token");
    let got = read(g, &out);
    let (mut worst, mut compared, mut ties) = (0.0f64, 0, 0);
    for t in 0..n {
        let (want, want_picks, gap) = b.forward(&x[t * h..(t + 1) * h], router_f16);
        if picks[t].experts != want_picks {
            assert!(
                gap < 1e-4,
                "{label}: token {t} picked {:?}, f64 {want_picks:?}, gap {gap}",
                picks[t].experts
            );
            ties += 1;
            continue;
        }
        compared += 1;
        worst = max_nan(worst, max_err(&got[t * h..(t + 1) * h], &want));
    }
    eprintln!(
        "{label}: {compared} of {n} tokens compared, {ties} near ties, max error {worst:.3e}"
    );
    assert!(worst < 3e-4, "{label}: {worst}");
    assert!(compared > 0);
    resolved
}

fn random_block(
    seed: u64,
    hidden: usize,
    inter: usize,
    shared_inter: usize,
    e: usize,
    k: usize,
) -> BlockRef {
    let mut rng = Rng(seed);
    BlockRef {
        router: rng.vec(e * hidden, 0.2),
        experts: (0..e)
            .map(|_| random_expert(&mut rng, hidden, inter))
            .collect(),
        shared: random_expert(&mut rng, hidden, shared_inter),
        shared_gate: rng.vec(hidden, 0.1),
        hidden,
        inter,
        shared_inter,
        top_k: k,
        skip_beta: 0.0,
    }
}

#[test]
#[ignore = "needs a GPU"]
fn skipped_experts_are_not_resolved_and_the_output_matches_the_skipping_reference() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let mut block = random_block(23, 128, 16, 16, 16, 8);
    // The router is small, so the weights of one token are close to each
    // other: a threshold near 1 drops some experts of most tokens.
    let exact = check_block(g, &block, 24, false, 61, "no skip");
    assert!(exact.iter().all(|&k| k == 8), "{exact:?}");
    block.skip_beta = 0.92;
    let kept = check_block(g, &block, 24, false, 61, "skip 0.92");
    eprintln!("experts resolved per token with beta 0.92: {kept:?}");
    assert!(kept.iter().all(|&k| (1..=8).contains(&k)));
    assert!(kept.iter().any(|&k| k < 8), "nothing was skipped: {kept:?}");
    assert!(kept.iter().sum::<usize>() < exact.iter().sum::<usize>());
}

#[test]
#[ignore = "needs a GPU"]
fn the_block_matches_the_reference_with_an_f32_and_an_f16_router() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let tiny = random_block(21, 128, 16, 16, 8, 2);
    check_block(g, &tiny, 16, false, 51, "tiny block, f32 router");
    check_block(g, &tiny, 16, true, 52, "tiny block, f16 router");
    // 16 slots of 2048 x 512 take 96 MiB: 32 would be 192 MiB, above the
    // 128 MiB storage binding of software Vulkan, and `ExpertSlots` refuses it.
    let wide = random_block(22, 2048, 512, 512, 16, 8);
    check_block(
        g,
        &wide,
        4,
        true,
        53,
        "35B shape (H 2048, I 512, k 8), f16 router",
    );
    check_block(
        g,
        &wide,
        4,
        false,
        53,
        "35B shape (H 2048, I 512, k 8), f32 router",
    );
}

#[test]
#[ignore = "needs a GPU"]
fn resolve_can_map_experts_to_other_slots() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter, e, k) = (128, 16, 8, 2);
    let b = random_block(23, hidden, inter, 16, e, k);
    // Four slots serve eight experts: the callback fills them as picks come in.
    let slots = ExpertSlots::new(&g.ctx, 4, hidden, inter).unwrap();
    let shared = ExpertSlots::new(&g.ctx, 1, hidden, 16).unwrap();
    load(g, &shared, 0, &b.shared);
    let router = UnifiedTensor::new(&g.ctx, &b.router, &[e, hidden]);
    let shared_gate = UnifiedTensor::new(&g.ctx, &b.shared_gate, &[hidden]);
    let block = MoeBlock {
        router: &router,
        experts: &slots,
        shared: &shared,
        shared_gate: &shared_gate,
        top_k: k,
        norm_topk_prob: true,
        skip_beta: 0.0,
    };
    let n = 12;
    let x = Rng(54).vec(n * hidden, 1.0);
    let xt = UnifiedTensor::new(&g.ctx, &x, &[n, hidden]);
    let out = UnifiedTensor::zeros(&g.ctx, &[n, hidden]);
    // Slot s holds expert held[s]; a miss takes slots in turn.
    let mut held = [u32::MAX; 4];
    let mut next = 0usize;
    let mut loads = 0;
    let picks = g
        .engine
        .moe_block_forward(&g.ctx, &block, &xt, &out, &mut |experts| {
            let mut ids = Vec::new();
            for &ex in experts {
                let slot = match held.iter().position(|&h| h == ex) {
                    Some(s) => s,
                    None => {
                        // Never evict a slot the same token already uses.
                        while ids.contains(&(next as u32)) {
                            next = (next + 1) % 4;
                        }
                        let s = next;
                        next = (next + 1) % 4;
                        held[s] = ex;
                        loads += 1;
                        load(g, &slots, s, &b.experts[ex as usize]);
                        s
                    }
                };
                ids.push(slot as u32);
            }
            Ok(ids)
        })
        .unwrap();
    let got = read(g, &out);
    let (mut worst, mut compared) = (0.0f64, 0);
    for t in 0..n {
        let (want, want_picks, gap) = b.forward(&x[t * hidden..(t + 1) * hidden], false);
        if picks[t].experts != want_picks {
            assert!(gap < 1e-4);
            continue;
        }
        compared += 1;
        worst = max_nan(worst, max_err(&got[t * hidden..(t + 1) * hidden], &want));
    }
    eprintln!("4 slots for 8 experts: {loads} loads, {compared} of {n} tokens compared, max error {worst:.3e}");
    assert!(worst < 3e-4 && compared > 0);
}

/// A store with fewer slots than experts: a miss takes the slots in turn and
/// is written in `load`, after the block has recorded the shared expert and
/// the experts that are in a slot.
struct LateStore<'a> {
    write: &'a dyn Fn(usize, u32),
    held: Vec<u32>,
    next: usize,
    pending: Vec<(usize, u32)>,
    /// Tokens with a late expert, and of those the ones that also had an
    /// expert in a slot.
    late_tokens: usize,
    mixed_tokens: usize,
}

impl ExpertStore for LateStore<'_> {
    fn place(&mut self, experts: &[u32]) -> Result<PlacedExperts, String> {
        let n = self.held.len();
        let mut placed = PlacedExperts::default();
        for &ex in experts {
            let hit = self.held.iter().position(|&h| h == ex);
            let slot = hit.unwrap_or_else(|| {
                // Never evict a slot the same token already uses.
                while placed.slots.contains(&(self.next as u32)) {
                    self.next = (self.next + 1) % n;
                }
                let s = self.next;
                self.next = (self.next + 1) % n;
                self.held[s] = ex;
                self.pending.push((s, ex));
                s
            });
            placed.slots.push(slot as u32);
            placed.loading.push(hit.is_none());
        }
        // A hit on an expert that an earlier pick of this token evicted
        // cannot happen: the picks of a token are distinct, and a miss never
        // takes a slot the token uses.
        if !self.pending.is_empty() {
            self.late_tokens += 1;
            if placed.loading.contains(&false) {
                self.mixed_tokens += 1;
            }
        }
        Ok(placed)
    }

    fn load(&mut self, ctx: &WgpuContext) -> Result<(), String> {
        if !self.pending.is_empty() {
            // As the model's store does: the GPU gets the recorded work
            // before the wait for the reads.
            ctx.flush();
        }
        for (slot, ex) in self.pending.drain(..) {
            (self.write)(slot, ex);
        }
        Ok(())
    }
}

#[test]
#[ignore = "needs a GPU"]
fn experts_that_load_late_give_the_bits_of_experts_that_are_there() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    // (hidden, inter, shared inter, experts, k, slots, Q4 group or 0 for
    // f16): the tiny pack's shape in both encodings, and the 35B model's
    // shape with its group.
    for (hidden, inter, shared_inter, e, k, held, group) in [
        (128, 16, 16, 8, 2, 4, 0),
        (128, 16, 16, 8, 2, 4, 16),
        (2048, 512, 512, 16, 8, 10, 64),
    ] {
        let raw = random_block(
            61 + hidden as u64 + group as u64,
            hidden,
            inter,
            shared_inter,
            e,
            k,
        );
        let encoding = if group == 0 {
            ExpertEncoding::F16
        } else {
            ExpertEncoding::Q4 {
                group: group as u32,
            }
        };
        let make = |slots: usize, inter: usize| {
            ExpertSlots::with_encoding(&g.ctx, slots, hidden, inter, encoding).unwrap()
        };
        // What each encoding stores of an expert, and for 4 bits the values
        // the stored bytes decode to.
        let entries: Vec<(Vec<u8>, Expert)> = if group == 0 {
            Vec::new()
        } else {
            raw.experts
                .iter()
                .map(|x| q4_entry(x, hidden, inter, group))
                .collect()
        };
        let write = |slots: &ExpertSlots, at: usize, ex: u32| {
            if group == 0 {
                load(g, slots, at, &raw.experts[ex as usize]);
            } else {
                slots
                    .write_slot_bytes(&g.ctx, at, &entries[ex as usize].0)
                    .unwrap();
            }
        };
        let shared = make(1, shared_inter);
        let shared_decoded = if group == 0 {
            load(g, &shared, 0, &raw.shared);
            None
        } else {
            let (bytes, decoded) = q4_entry(&raw.shared, hidden, shared_inter, group);
            shared.write_slot_bytes(&g.ctx, 0, &bytes).unwrap();
            Some(decoded)
        };
        let router = UnifiedTensor::new(&g.ctx, &raw.router, &[e, hidden]);
        let shared_gate = UnifiedTensor::new(&g.ctx, &raw.shared_gate, &[hidden]);
        let n = 12;
        let x = Rng(77 + group as u64).vec(n * hidden, 1.0);
        let xt = UnifiedTensor::new(&g.ctx, &x, &[n, hidden]);

        // The block with `held` slots for `e` experts, misses written late.
        let few = make(held, inter);
        let out = UnifiedTensor::zeros(&g.ctx, &[n, hidden]);
        let write_few = |at: usize, ex: u32| write(&few, at, ex);
        let mut store = LateStore {
            write: &write_few,
            held: vec![u32::MAX; held],
            next: 0,
            pending: Vec::new(),
            late_tokens: 0,
            mixed_tokens: 0,
        };
        let block = MoeBlock {
            router: &router,
            experts: &few,
            shared: &shared,
            shared_gate: &shared_gate,
            top_k: k,
            norm_topk_prob: true,
            skip_beta: 0.0,
        };
        let picks = g
            .engine
            .moe_block_forward_streamed(&g.ctx, &block, &xt, &out, &mut store)
            .unwrap();
        let got = read(g, &out);

        // The same block with every expert in its own slot from the start:
        // what is late changes no bit.
        let all = make(e, inter);
        for ex in 0..e {
            write(&all, ex, ex as u32);
        }
        let old = UnifiedTensor::zeros(&g.ctx, &[n, hidden]);
        let block = MoeBlock {
            experts: &all,
            ..block
        };
        let there = g
            .engine
            .moe_block_forward(&g.ctx, &block, &xt, &old, &mut resident)
            .unwrap();
        assert_eq!(there, picks);
        let want = read(g, &old);
        let differ = got
            .iter()
            .zip(&want)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "late experts H={hidden} I={inter} g={group}: {} of {n} tokens waited for an expert, {} of them with one in a slot, {differ} of {} values differ",
            store.late_tokens,
            store.mixed_tokens,
            got.len()
        );
        assert_eq!(differ, 0, "H={hidden} g={group}");
        assert!(store.late_tokens > 1 && store.mixed_tokens > 0);

        // And against the host: the f16 block as the other block tests, the
        // 4-bit block on the values its bytes decode to.
        let reference = match shared_decoded {
            None => raw,
            Some(shared) => BlockRef {
                experts: entries.into_iter().map(|(_, decoded)| decoded).collect(),
                shared,
                ..raw
            },
        };
        let (mut worst, mut compared) = (0.0f64, 0);
        for t in 0..n {
            let (y, want_picks, gap) = reference.forward(&x[t * hidden..(t + 1) * hidden], false);
            if picks[t].experts != want_picks {
                assert!(gap < 1e-4);
                continue;
            }
            compared += 1;
            worst = max_nan(worst, max_err(&got[t * hidden..(t + 1) * hidden], &y));
        }
        eprintln!("  {compared} of {n} tokens against the host, max error {worst:.3e}");
        assert!(compared > 0);
        assert!(
            worst < 3e-4 * (hidden as f64 / 128.0),
            "H={hidden} g={group}: {worst}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_calls_refuse_what_they_cannot_run() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter) = (128, 16);
    // A pool larger than one storage binding, and sizes the shader cannot read.
    assert!(ExpertSlots::new(&g.ctx, 1 << 20, 2048, 512).is_err());
    assert!(ExpertSlots::new(&g.ctx, 1, 130, 16).is_err());
    assert!(ExpertSlots::new(&g.ctx, 0, hidden, inter).is_err());
    let slots = ExpertSlots::new(&g.ctx, 2, hidden, inter).unwrap();
    assert_eq!(slots.encoding(), ExpertEncoding::F16);
    assert_eq!(
        slots.slot_bytes(),
        ExpertEncoding::F16.slot_bytes(hidden, inter)
    );
    assert!(slots
        .write_slot_bytes(&g.ctx, 2, &vec![0; slots.slot_bytes()])
        .is_err());
    assert!(slots.write_slot_bytes(&g.ctx, 0, &[0; 4]).is_err());
    assert!(slots
        .write_expert_f32(&g.ctx, 0, &[0.0; 4], &[0.0; 4])
        .is_err());
    let x = UnifiedTensor::new(&g.ctx, &vec![0.0; hidden], &[1, hidden]);
    let out = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
    let w = UnifiedTensor::new(&g.ctx, &[1.0], &[1]);
    // A slot out of range, no slots, a token that is not a row.
    assert!(g
        .engine
        .moe_experts(&g.ctx, &slots, &x, 0, &[2], &w, &out, false)
        .is_err());
    assert!(g
        .engine
        .moe_experts(&g.ctx, &slots, &x, 0, &[], &w, &out, false)
        .is_err());
    assert!(g
        .engine
        .moe_experts(&g.ctx, &slots, &x, 1, &[0], &w, &out, false)
        .is_err());
    // A resolve that returns the wrong number of slots.
    let b = random_block(24, hidden, inter, 16, 8, 2);
    let routed = ExpertSlots::new(&g.ctx, 8, hidden, inter).unwrap();
    let shared = ExpertSlots::new(&g.ctx, 1, hidden, 16).unwrap();
    let router = UnifiedTensor::new(&g.ctx, &b.router, &[8, hidden]);
    let gate = UnifiedTensor::new(&g.ctx, &b.shared_gate, &[hidden]);
    let block = MoeBlock {
        router: &router,
        experts: &routed,
        shared: &shared,
        shared_gate: &gate,
        top_k: 2,
        norm_topk_prob: true,
        skip_beta: 0.0,
    };
    assert!(g
        .engine
        .moe_block_forward(&g.ctx, &block, &x, &out, &mut |_| Ok(vec![0]))
        .is_err());
    assert!(g
        .engine
        .moe_block_forward(
            &g.ctx,
            &block,
            &x,
            &out,
            &mut |_| Err("no slot".to_string())
        )
        .is_err());
    rows_calls_refuse_what_they_cannot_run(g, &slots, &x, &out);
}

/// The batch of rows whose picks are `picks[row]` with the router weights
/// `weights[row]`, where wave `w` holds the experts `waves[w]`, each as
/// `(expert, slot)`.
fn batch_of(picks: &[Vec<u32>], weights: &[Vec<f32>], waves: &[Vec<(u32, u32)>]) -> RowBatch {
    let entries: Vec<Vec<RowEntry>> = waves
        .iter()
        .map(|wave| {
            let mut entries = Vec::new();
            for (row, row_picks) in picks.iter().enumerate() {
                for (pick, expert) in row_picks.iter().enumerate() {
                    if let Some(&(_, slot)) = wave.iter().find(|(e, _)| e == expert) {
                        entries.push(RowEntry {
                            row: row as u32,
                            pick: pick as u32,
                            slot,
                        });
                    }
                }
            }
            entries
        })
        .collect();
    RowBatch::from_entries(4, weights, &entries).unwrap()
}

/// Buffers sized for `batch`, filled with it.
fn buffers_of(g: &Gpu, slots: &ExpertSlots, batch: &RowBatch) -> RowBuffers {
    let buffers = RowBuffers::with_capacity(&g.ctx, slots, batch.rows(), batch.entries()).unwrap();
    buffers.fill(&g.ctx, batch).unwrap();
    buffers
}

/// The refusals of the rows calls, on `slots` of 2 experts of 128 by 16.
fn rows_calls_refuse_what_they_cannot_run(
    g: &Gpu,
    slots: &ExpertSlots,
    x: &UnifiedTensor,
    out: &UnifiedTensor,
) {
    let hidden = 128;
    let picks = vec![vec![0u32, 1]];
    let weights = vec![vec![0.5f32, 0.5]];
    let waves = vec![vec![(0u32, 0u32), (1, 1)]];
    let batch = batch_of(&picks, &weights, &waves);
    let bufs = buffers_of(g, slots, &batch);
    // The calls that are right.
    g.engine
        .moe_experts_rows(&g.ctx, slots, x, &batch, &bufs, 0)
        .unwrap();
    g.engine
        .moe_combine_rows(&g.ctx, slots, &batch, &bufs, out, false)
        .unwrap();
    // A wave the batch does not have.
    assert!(g
        .engine
        .moe_experts_rows(&g.ctx, slots, x, &batch, &bufs, 1)
        .is_err());
    // A slot that the slot buffer does not have.
    let high = batch_of(&picks, &weights, &[vec![(0, 0), (1, 2)]]);
    let high_bufs = buffers_of(g, slots, &high);
    assert!(g
        .engine
        .moe_experts_rows(&g.ctx, slots, x, &high, &high_bufs, 0)
        .is_err());
    // An x with fewer rows than the batch, and one that is not f32 rows.
    let two = batch_of(&[vec![0, 1], vec![1]], &[vec![0.5, 0.5], vec![1.0]], &waves);
    let two_bufs = buffers_of(g, slots, &two);
    assert!(g
        .engine
        .moe_experts_rows(&g.ctx, slots, x, &two, &two_bufs, 0)
        .is_err());
    let narrow = UnifiedTensor::zeros(&g.ctx, &[1, hidden / 2]);
    assert!(g
        .engine
        .moe_experts_rows(&g.ctx, slots, &narrow, &batch, &bufs, 0)
        .is_err());
    // Buffers that hold another batch, and one that does not fit.
    assert!(g
        .engine
        .moe_experts_rows(&g.ctx, slots, x, &batch, &high_bufs, 0)
        .is_err());
    assert!(g
        .engine
        .moe_combine_rows(&g.ctx, slots, &batch, &high_bufs, out, false)
        .is_err());
    assert!(bufs.fill(&g.ctx, &two).is_err());
    bufs.fill(&g.ctx, &high).unwrap();
    assert!(g
        .engine
        .moe_combine_rows(&g.ctx, slots, &batch, &bufs, out, false)
        .is_err());
    // Buffers made for experts of another size.
    let other = ExpertSlots::new(&g.ctx, 2, hidden, 32).unwrap();
    bufs.fill(&g.ctx, &batch).unwrap();
    assert!(g
        .engine
        .moe_experts_rows(&g.ctx, &other, x, &batch, &bufs, 0)
        .is_err());
    // An out with fewer rows than the batch, and one that is not f32 rows.
    let short = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
    two_bufs.fill(&g.ctx, &two).unwrap();
    assert!(g
        .engine
        .moe_combine_rows(&g.ctx, slots, &two, &two_bufs, &short, false)
        .is_err());
    assert!(g
        .engine
        .moe_combine_rows(&g.ctx, slots, &batch, &bufs, &narrow, false)
        .is_err());
    // No buffers for nothing.
    assert!(RowBuffers::with_capacity(&g.ctx, slots, 0, 1).is_err());
    assert!(RowBuffers::with_capacity(&g.ctx, slots, 1, 0).is_err());
}

/// The MoE weights of one layer of the tiny fixture.
fn fixture_block(st: &st::Safetensors, layer: usize) -> BlockRef {
    let name = |s: &str| format!("model.language_model.layers.{layer}.mlp.{s}");
    let f32s = |s: &str| -> Vec<f32> { st.f64s(&name(s)).into_iter().map(|v| v as f32).collect() };
    let router = f32s("gate.weight");
    let hidden = st.shape(&name("gate.weight"))[1];
    let e = st.shape(&name("gate.weight"))[0];
    // experts.gate_up_proj is [E, 2 * inter, hidden] with the gate rows first,
    // the fused layout of the block; experts.down_proj is [E, hidden, inter].
    let inter = st.shape(&name("experts.down_proj"))[2];
    let gate_up = f32s("experts.gate_up_proj");
    let down = f32s("experts.down_proj");
    let shared = |s: &str| f32s(&format!("shared_expert.{s}.weight"));
    BlockRef {
        router,
        experts: (0..e)
            .map(|i| Expert {
                gate_up: gate_up[i * 2 * inter * hidden..(i + 1) * 2 * inter * hidden].to_vec(),
                down: down[i * hidden * inter..(i + 1) * hidden * inter].to_vec(),
            })
            .collect(),
        shared: Expert {
            gate_up: [shared("gate_proj"), shared("up_proj")].concat(),
            down: shared("down_proj"),
        },
        shared_gate: f32s("shared_expert_gate.weight"),
        hidden,
        inter,
        shared_inter: st.shape(&name("shared_expert.gate_proj.weight"))[0],
        top_k: 2,
        skip_beta: 0.0,
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_tiny_fixture_blocks_match_the_reference() {
    let Some(dir) = support::fixture_dir("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        return;
    };
    let weights_path = dir.join("model.safetensors");
    assert!(
        weights_path.is_file(),
        "tiny Qwen4 fixture weights missing: {}",
        weights_path.display()
    );
    let st = st::Safetensors::open(&weights_path);
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    for layer in [0, 3] {
        let b = fixture_block(&st, layer);
        assert_eq!((b.hidden, b.inter, b.experts.len()), (128, 16, 8));
        check_block(
            g,
            &b,
            32,
            true,
            60 + layer as u64,
            &format!("fixture layer {layer} (bf16 weights, f16 router)"),
        );
        check_block(
            g,
            &b,
            32,
            false,
            70 + layer as u64,
            &format!("fixture layer {layer} (f32 router)"),
        );
    }
}

/// The values `words` (codes, then scale and minimum words) decode to, as the
/// pack's host reference does: `code * scale + min` in f32.
fn decode_q4(words: &[u32], numel: usize, group: usize) -> Vec<f32> {
    let codes = numel / 8;
    (0..numel)
        .map(|s| {
            let q = (words[s / 8] >> (4 * (s % 8))) & 15;
            let sm = words[codes + s / group];
            let scale = half::f16::from_bits(sm as u16).to_f32();
            let min = half::f16::from_bits((sm >> 16) as u16).to_f32();
            q as f32 * scale + min
        })
        .collect()
}

/// One expert as a 4-bit pack entry (three sections padded to the stride of
/// `ExpertEncoding::Q4`) and as the f32 values the entry decodes to.
fn q4_entry(e: &Expert, hidden: usize, inter: usize, group: usize) -> (Vec<u8>, Expert) {
    use ferrotensor_backend::q4::{quantize_rows, Q4Group};
    let g = Q4Group::new(group).unwrap();
    let stride = ExpertEncoding::q4_section_bytes(hidden, inter, group);
    let numel = hidden * inter;
    let mut entry = vec![0u8; 3 * stride];
    let mut decoded = Vec::new();
    let sections = [
        (&e.gate_up[..numel], inter, hidden),
        (&e.gate_up[numel..], inter, hidden),
        (&e.down[..], hidden, inter),
    ];
    for (n, (values, rows, cols)) in sections.into_iter().enumerate() {
        let words = quantize_rows(values, rows, cols, g).unwrap();
        assert_eq!(words.len() * 4, numel / 8 * 4 + numel / group * 4);
        decoded.push(decode_q4(&words, numel, group));
        entry[n * stride..n * stride + words.len() * 4].copy_from_slice(&le_bytes(&words));
    }
    let down = decoded.pop().unwrap();
    let gate_up = decoded.concat();
    (entry, Expert { gate_up, down })
}

fn le_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// `down (silu(gate x) * up x)` in f64 on the decoded weights, not rounded.
fn expert_ref_exact(e: &Expert, x: &[f32], hidden: usize, inter: usize) -> Vec<f64> {
    let dot = |row: usize| -> f64 {
        (0..hidden)
            .map(|c| f64::from(e.gate_up[row * hidden + c]) * f64::from(x[c]))
            .sum()
    };
    let act: Vec<f64> = (0..inter)
        .map(|i| {
            let g = dot(i);
            g / (1.0 + (-g).exp()) * dot(inter + i)
        })
        .collect();
    (0..hidden)
        .map(|r| {
            (0..inter)
                .map(|i| f64::from(e.down[r * inter + i]) * act[i])
                .sum()
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn q4_slots_match_the_decoded_reference() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    // (hidden, inter, group, experts, k): the tiny pack's shape with group
    // 16, groups 32 and 128, the 35B model's shape with group 64, and rows
    // longer than the fast kernel of Apple GPUs takes.
    for (hidden, inter, group, experts, k) in [
        (128, 16, 16, 8, 2),
        (512, 256, 32, 16, 4),
        (512, 256, 128, 16, 4),
        (2048, 512, 64, 16, 8),
        (256, 768, 64, 4, 2),
        (256, 1024, 128, 4, 2),
    ] {
        let mut rng = Rng(300 + hidden as u64 + group as u64);
        let encoding = ExpertEncoding::Q4 {
            group: group as u32,
        };
        let slots = ExpertSlots::with_encoding(&g.ctx, experts, hidden, inter, encoding).unwrap();
        assert_eq!(slots.encoding(), encoding);
        let stride = ExpertEncoding::q4_section_bytes(hidden, inter, group);
        assert_eq!(slots.slot_bytes(), 3 * stride);
        let mut pool = Vec::new();
        for s in 0..experts {
            let raw = random_expert(&mut rng, hidden, inter);
            let (entry, decoded) = q4_entry(&raw, hidden, inter, group);
            slots.write_slot_bytes(&g.ctx, s, &entry).unwrap();
            pool.push(decoded);
        }
        let n = 3;
        let x = rng.vec(n * hidden, 1.0);
        let xt = UnifiedTensor::new(&g.ctx, &x, &[n, hidden]);
        let out = UnifiedTensor::zeros(&g.ctx, &[n, hidden]);
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for t in 0..n {
            let ids: Vec<u32> = (0..k).map(|j| ((t * 5 + j * 3) % experts) as u32).collect();
            let w: Vec<f32> = rng.vec(k, 0.5).into_iter().map(f32::abs).collect();
            let wt = UnifiedTensor::new(&g.ctx, &w, &[k]);
            g.engine
                .moe_experts(&g.ctx, &slots, &xt, t, &ids, &wt, &out, false)
                .unwrap();
            let mut want = vec![0.0f64; hidden];
            for (j, &s) in ids.iter().enumerate() {
                let y = expert_ref_exact(
                    &pool[s as usize],
                    &x[t * hidden..(t + 1) * hidden],
                    hidden,
                    inter,
                );
                for r in 0..hidden {
                    want[r] += f64::from(w[j]) * y[r];
                }
            }
            let got = read(g, &out);
            worst = max_nan(worst, max_err(&got[t * hidden..(t + 1) * hidden], &want));
            scale = want.iter().fold(scale, |m, v| m.max(v.abs()));
        }
        eprintln!(
            "q4 experts H={hidden} I={inter} g={group} k={k}: max error {worst:.3e} on outputs up to {scale:.3e}"
        );
        // Weights are decoded exactly as on the host, so only the f32 sums differ.
        assert!(
            worst < 1e-5 * scale.max(1.0),
            "H={hidden} g={group}: {worst}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_shared_expert_beside_the_routed_ones_matches_the_reference() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter, group, experts, rows) = (2048, 512, 64, 10, 3);
    let mut rng = Rng(911);
    let encoding = ExpertEncoding::Q4 { group: 64 };
    let slots = ExpertSlots::with_encoding(&g.ctx, experts, hidden, inter, encoding).unwrap();
    let own = ExpertSlots::with_encoding(&g.ctx, 1, hidden, inter, encoding).unwrap();
    let mut pool = Vec::new();
    for s in 0..=experts {
        let (entry, decoded) = q4_entry(
            &random_expert(&mut rng, hidden, inter),
            hidden,
            inter,
            group,
        );
        let (to, at) = if s < experts { (&slots, s) } else { (&own, 0) };
        to.write_slot_bytes(&g.ctx, at, &entry).unwrap();
        pool.push(decoded);
    }
    let gate = rng.vec(hidden, 0.05);
    let router = rng.vec(experts * hidden, 0.1);
    let x = rng.vec(rows * hidden, 1.0);
    let gate_t = UnifiedTensor::new(&g.ctx, &gate, &[1, hidden]);
    let router_t = UnifiedTensor::new(&g.ctx, &router, &[experts, hidden]);
    let xt = UnifiedTensor::new(&g.ctx, &x, &[rows, hidden]);
    for top_k in [8, 6, 1] {
        let block = MoeBlock {
            router: &router_t,
            experts: &slots,
            shared: &own,
            shared_gate: &gate_t,
            top_k,
            norm_topk_prob: true,
            skip_beta: 0.0,
        };
        // Filled with ones: the block has to replace what is there.
        let out = UnifiedTensor::new(&g.ctx, &vec![1.0; rows * hidden], &[rows, hidden]);
        let routings = g
            .engine
            .moe_block_forward(&g.ctx, &block, &xt, &out, &mut resident)
            .unwrap();
        let out = read(g, &out);
        for (token, routing) in routings.iter().enumerate() {
            let at = token * hidden..(token + 1) * hidden;
            let row = &x[at.clone()];
            let score: f64 = gate
                .iter()
                .zip(row)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let mut want = expert_ref_exact(&pool[experts], row, hidden, inter);
            want.iter_mut().for_each(|v| *v /= 1.0 + (-score).exp());
            assert_eq!(routing.experts.len(), top_k);
            for (&e, &w) in routing.experts.iter().zip(&routing.weights) {
                let y = expert_ref_exact(&pool[e as usize], row, hidden, inter);
                want.iter_mut()
                    .zip(y)
                    .for_each(|(v, y)| *v += f64::from(w) * y);
            }
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let error = max_err(&out[at], &want);
            eprintln!("{top_k} routed and the shared expert: max error {error:.3e} on outputs up to {scale:.3e}");
            assert!(error < 1e-5 * scale, "{top_k} routed: {error}");
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn late_experts_add_to_the_streams_what_the_reference_adds() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    // The merged kernels run the first size, the calls by layer the others.
    for (hidden, inter, group) in [(2048, 512, 64), (2048, 512, 32), (128, 16, 16)] {
        let (layers, places) = (40, 20);
        let mut rng = Rng(4711);
        let encoding = ExpertEncoding::Q4 {
            group: group as u32,
        };
        let slots = ExpertSlots::with_encoding(&g.ctx, places, hidden, inter, encoding).unwrap();
        let pool: Vec<Expert> = (0..places)
            .map(|at| {
                let raw = random_expert(&mut rng, hidden, inter);
                let (entry, decoded) = q4_entry(&raw, hidden, inter, group);
                slots.write_slot_bytes(&g.ctx, at, &entry).unwrap();
                decoded
            })
            .collect();
        let x = rng.vec(layers * hidden, 1.0);
        let coef = rng.vec(layers * 4, 0.5);
        let tokens = 4;
        let before = rng.vec(tokens * 4 * hidden, 2.0);
        let xt = UnifiedTensor::new(&g.ctx, &x, &[layers, hidden]);
        let coef_t = UnifiedTensor::new(&g.ctx, &coef, &[layers, 4]);
        let inputs = LateInputs {
            places: &slots,
            x: &xt,
            coef: &coef_t,
            scale: 2.0,
        };
        // Entries, the places they share, and the tokens they are for.
        for (n, shared, targets) in [
            (0usize, 20usize, 1usize),
            (1, 20, 1),
            (5, 20, 1),
            (16, 16, 1),
            (12, 5, 4),
            (64, 16, 4),
        ] {
            // From 5 on the first two are of one layer, the third has no place
            // and the last reads the coefficients of another row.
            let mut entries: Vec<LateExpert> = (0..n)
                .map(|e| LateExpert {
                    x_row: (39 + e * 7) % layers,
                    place: Some((19 - (e / targets * 3) % shared) as u32),
                    weight: rng.vec(1, 0.5)[0].abs() + 0.01,
                    coef_row: (39 + e * 7) % layers,
                    // One token is the third, so the others must stay as they are.
                    target: if targets == 1 { 2 } else { e % targets },
                })
                .collect();
            if n >= 5 {
                (entries[1].x_row, entries[1].coef_row) = (39, 39);
                entries[2].place = None;
                entries[n - 1].x_row = 39;
            }
            let mut want: Vec<f64> = before.iter().map(|&v| f64::from(v)).collect();
            let mut size = 0.0f64;
            for e in &entries {
                let Some(place) = e.place else { continue };
                let row = &x[e.x_row * hidden..(e.x_row + 1) * hidden];
                let y = expert_ref_exact(&pool[place as usize], row, hidden, inter);
                for s in 0..4 {
                    let c = 2.0 * f64::from(coef[e.coef_row * 4 + s]) * f64::from(e.weight);
                    let at = (e.target * 4 + s) * hidden;
                    for (w, y) in want[at..at + hidden].iter_mut().zip(&y) {
                        *w += c * y;
                        size = size.max((c * y).abs());
                    }
                }
            }
            let streams = UnifiedTensor::new(&g.ctx, &before, &[tokens, 4 * hidden]);
            g.engine
                .moe_late_experts(&g.ctx, &inputs, &entries, &streams)
                .unwrap();
            let got = read(g, &streams);
            let err = max_err(&got, &want);
            eprintln!("late experts {hidden}x{inter} group {group}, {n} entries for {targets} tokens: max error {err:.3e}, largest term {size:.3e}, streams up to 2");
            assert!(err <= 1e-6 * (2.0 + size), "{n} entries: {err}");
            for t in (0..tokens).filter(|&t| entries.iter().all(|e| e.target != t)) {
                let of_t = t * 4 * hidden..(t + 1) * 4 * hidden;
                assert_eq!(got[of_t.clone()], before[of_t], "token {t} has no entry");
            }
        }
        // What the call refuses leaves the streams alone.
        let streams = UnifiedTensor::new(&g.ctx, &before, &[tokens, 4 * hidden]);
        let bad = LateExpert {
            x_row: 0,
            place: Some(places as u32),
            weight: 1.0,
            coef_row: 0,
            target: 0,
        };
        assert!(g
            .engine
            .moe_late_experts(&g.ctx, &inputs, &[bad], &streams)
            .is_err());
        assert_eq!(read(g, &streams), before);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn many_slot_writes_land_in_order_and_share_a_few_submissions() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter, group, experts) = (128, 16, 16, 40);
    let mut rng = Rng(77);
    let encoding = ExpertEncoding::Q4 {
        group: group as u32,
    };
    let slots = ExpertSlots::with_encoding(&g.ctx, experts, hidden, inter, encoding).unwrap();
    let mut pool = Vec::new();
    let before = g.ctx.gpu_counters();
    for s in 0..experts {
        let raw = random_expert(&mut rng, hidden, inter);
        let (entry, decoded) = q4_entry(&raw, hidden, inter, group);
        slots.write_slot_bytes(&g.ctx, s, &entry).unwrap();
        pool.push(decoded);
    }
    let written = g.ctx.gpu_counters().since(&before);
    // The 8 staging buffers are mapped again after a submission that carried
    // their copies, not after one submission per write.
    assert!(
        written.submits <= (experts / 8 + 1) as u64,
        "{} submits for {experts} writes",
        written.submits
    );
    // Slot 3 again, with another expert, while the earlier copies still wait.
    let raw = random_expert(&mut rng, hidden, inter);
    let (entry, decoded) = q4_entry(&raw, hidden, inter, group);
    slots.write_slot_bytes(&g.ctx, 3, &entry).unwrap();
    pool[3] = decoded;
    let x = rng.vec(hidden, 1.0);
    let xt = UnifiedTensor::new(&g.ctx, &x, &[1, hidden]);
    let one = UnifiedTensor::new(&g.ctx, &[1.0], &[1]);
    for (s, want) in pool.iter().enumerate() {
        let out = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
        g.engine
            .moe_experts(&g.ctx, &slots, &xt, 0, &[s as u32], &one, &out, false)
            .unwrap();
        let reference = expert_ref_exact(want, &x, hidden, inter);
        let err = max_err(&read(g, &out), &reference);
        let scale = reference.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        assert!(err < 1e-5 * scale, "slot {s}: {err}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn q4_slots_refuse_what_they_cannot_hold() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    // A group that does not divide the widths, and one that is not a size.
    let bad = |hidden, inter, group| {
        ExpertSlots::with_encoding(&g.ctx, 2, hidden, inter, ExpertEncoding::Q4 { group })
    };
    assert!(bad(128, 16, 32).is_err());
    assert!(bad(128, 16, 24).is_err());
    assert!(bad(128, 16, 16).is_ok());
    let slots = bad(128, 16, 16).unwrap();
    // Only the bytes of an entry go in, not f32 values or a short slice.
    assert!(slots.write_slot_bytes(&g.ctx, 0, &[0; 4]).is_err());
    assert!(slots
        .write_expert_f32(&g.ctx, 0, &vec![0.0; 2 * 16 * 128], &vec![0.0; 128 * 16])
        .is_err());
    assert!(slots
        .write_slot_bytes(&g.ctx, 2, &vec![0; slots.slot_bytes()])
        .is_err());
}

/// Experts for a rows test: f16 slots with the f32 values the reference
/// rounds, or 4-bit entries with the values they decode to.
struct RowsPool {
    /// The entries as written into a slot (f16 values are written from `raw`).
    entries: Vec<Option<Vec<u8>>>,
    raw: Vec<Expert>,
    /// What the reference reads: `raw` for f16, the decoded values for 4-bit.
    refs: Vec<Expert>,
}

impl RowsPool {
    fn new(
        rng: &mut Rng,
        experts: usize,
        hidden: usize,
        inter: usize,
        group: Option<usize>,
    ) -> Self {
        let mut pool = Self {
            entries: Vec::new(),
            raw: Vec::new(),
            refs: Vec::new(),
        };
        for _ in 0..experts {
            let raw = random_expert(rng, hidden, inter);
            match group {
                None => {
                    pool.entries.push(None);
                    pool.refs.push(raw.clone());
                }
                Some(group) => {
                    let (entry, decoded) = q4_entry(&raw, hidden, inter, group);
                    pool.entries.push(Some(entry));
                    pool.refs.push(decoded);
                }
            }
            pool.raw.push(raw);
        }
        pool
    }

    fn write(&self, g: &Gpu, slots: &ExpertSlots, slot: usize, expert: usize) {
        match &self.entries[expert] {
            None => load(g, slots, slot, &self.raw[expert]),
            Some(bytes) => slots.write_slot_bytes(&g.ctx, slot, bytes).unwrap(),
        }
    }

    fn reference(
        &self,
        expert: usize,
        x: &[f32],
        hidden: usize,
        inter: usize,
        f16: bool,
    ) -> Vec<f64> {
        if f16 {
            expert_ref(&self.refs[expert], x, hidden, inter)
        } else {
            expert_ref_exact(&self.refs[expert], x, hidden, inter)
        }
    }
}

/// `picks` of `k` distinct experts for each of `rows` rows (the last row
/// picks two fewer, as a skipped row does), with positive weights.
fn random_picks(
    rng: &mut Rng,
    rows: usize,
    experts: usize,
    k: usize,
) -> (Vec<Vec<u32>>, Vec<Vec<f32>>) {
    let mut picks = Vec::new();
    let mut weights = Vec::new();
    for r in 0..rows {
        let n = if r + 1 == rows && k > 2 { k - 2 } else { k };
        let mut row: Vec<u32> = Vec::new();
        while row.len() < n {
            let e = ((rng.next() * 0.5 + 0.5) * experts as f32) as usize % experts;
            if !row.contains(&(e as u32)) {
                row.push(e as u32);
            }
        }
        weights.push(rng.vec(n, 0.5).into_iter().map(f32::abs).collect());
        picks.push(row);
    }
    (picks, weights)
}

/// The waves of `slots` experts each, every expert in the wave of its number.
fn waves_of(experts: usize, slots: usize) -> Vec<Vec<(u32, u32)>> {
    (0..experts.div_ceil(slots))
        .map(|w| {
            (w * slots..((w + 1) * slots).min(experts))
                .map(|e| (e as u32, (e % slots) as u32))
                .collect()
        })
        .collect()
}

#[test]
#[ignore = "needs a GPU"]
fn rows_routed_on_the_device_get_what_the_host_routes() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    // (hidden, inter, experts, k, rows, group): a few rows, more than ROWS_AT_ONCE=1024
    // to exercise the second chunk offset, and all rows with the same experts.
    let cases = [
        (64, 32, 256, 8, 3, None, false),
        (64, 32, 40, 8, 700, None, false),
        (64, 32, 8, 2, 1100, None, false),
        (128, 64, 20, 4, 50, Some(64), false),
        (128, 64, 256, 8, 37, Some(64), true),
    ];
    for (hidden, inter, experts, k, rows, group, alike) in cases {
        let f16 = group.is_none();
        let encoding = group.map_or(ExpertEncoding::F16, |group| ExpertEncoding::Q4 {
            group: group as u32,
        });
        let mut rng = Rng(3 + rows as u64);
        // The shared expert is one more, in the last slot.
        let pool = RowsPool::new(&mut rng, experts + 1, hidden, inter, group);
        let slots =
            ExpertSlots::with_encoding(&g.ctx, experts + 1, hidden, inter, encoding).unwrap();
        for e in 0..=experts {
            pool.write(g, &slots, e, e);
        }
        let x = rng.vec(rows * hidden, 1.0);
        let mut logits = rng.vec(rows * (experts + 1), 4.0);
        if alike {
            let first = logits[..=experts].to_vec();
            logits
                .chunks_mut(experts + 1)
                .for_each(|row| row.copy_from_slice(&first));
        }
        // Equal logits go to the lower expert first.
        logits[5] = logits[2];
        for shared in [true, false] {
            let picks = RowPicks {
                experts,
                top_k: k,
                shared,
            };
            let each = experts + usize::from(shared);
            let given: Vec<f32> = logits
                .chunks(experts + 1)
                .flat_map(|row| row[..each].to_vec())
                .collect();
            let given = UnifiedTensor::new(&g.ctx, &given, &[rows, each]);
            let xt = UnifiedTensor::new(&g.ctx, &x, &[rows, hidden]);
            let out = UnifiedTensor::zeros(&g.ctx, &[rows, hidden]);
            g.engine
                .moe_routed_rows(&g.ctx, &slots, picks, (&given, &xt), &out)
                .unwrap();
            let got = read(g, &out);
            let mut want = Vec::with_capacity(rows * hidden);
            for (row, x) in logits.chunks(experts + 1).zip(x.chunks(hidden)) {
                let routed = moe_route(&row[..experts], k, true).unwrap();
                let mut sum = vec![0.0f64; hidden];
                let mut add = |e: usize, weight: f64| {
                    for (s, y) in sum.iter_mut().zip(pool.reference(e, x, hidden, inter, f16)) {
                        *s += weight * y;
                    }
                };
                for (&e, &weight) in routed.experts.iter().zip(&routed.weights) {
                    add(e as usize, f64::from(weight));
                }
                if shared {
                    add(experts, 1.0 / (1.0 + (-f64::from(row[experts])).exp()));
                }
                want.extend(sum);
            }
            let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let far = max_err(&got, &want) / largest;
            eprintln!("{rows} rows, {k} of {experts}, shared {shared}, {group:?}: {far:.2e}");
            assert!(far < 3e-6, "{rows} rows, {k} of {experts}: {far}");
        }
    }
    let slots = ExpertSlots::new(&g.ctx, 4, 64, 32).unwrap();
    for (experts, top_k) in [(4, 5), (5, 2), (4, 0), (300, 8)] {
        let picks = RowPicks {
            experts,
            top_k,
            shared: false,
        };
        assert!(g
            .engine
            .moe_routed_rows_ready(&g.ctx, &slots, picks)
            .is_err());
    }

    // An expert so wide that one product takes more workgroups than the device counts.
    let most = g.ctx.device.limits().max_compute_workgroups_per_dimension as usize;
    if most > 1 << 20 {
        eprintln!("skipped: this device counts {most} workgroups, more than an expert here has");
    } else {
        let picks = RowPicks {
            experts: 1,
            top_k: 1,
            shared: false,
        };
        // A workgroup makes 8 values.
        for (inter, fits) in [(8 * most, true), (8 * most + 8, false)] {
            let slots = ExpertSlots::new(&g.ctx, 1, 4, inter).unwrap();
            let ready = g.engine.moe_routed_rows_ready(&g.ctx, &slots, picks);
            assert_eq!(ready.is_ok(), fits, "{inter} values: {ready:?}");
            let one = |n: usize| UnifiedTensor::zeros(&g.ctx, &[1, n]);
            let (logits, x, out) = (one(1), one(4), one(4));
            let ran = g
                .engine
                .moe_routed_rows(&g.ctx, &slots, picks, (&logits, &x), &out);
            assert_eq!(ran, ready, "{inter} values");
        }
    }

    // Raw IEEE-754 logit ranking must select [1.0, 2^-26] over 0.0 when top_k=2
    // even though 1.0f32 - 2^-26f32 rounds to 1.0f32 in f32 subtraction.
    let (h, inter, experts) = (64usize, 32usize, 3usize);
    let mut rng = Rng(707);
    let pool = RowsPool::new(&mut rng, experts, h, inter, None);
    let slots3 = ExpertSlots::new(&g.ctx, experts, h, inter).unwrap();
    for e in 0..experts {
        pool.write(g, &slots3, e, e);
    }
    let tiny_pos = f32::from_bits(0x3280_0000); // 2^-26
    assert_eq!(
        1.0f32 - tiny_pos,
        1.0f32,
        "must collide under f32 subtraction"
    );
    assert!(tiny_pos > 0.0);
    let x_vec = rng.vec(h, 1.0);
    let logits_vec = vec![1.0f32, 0.0, tiny_pos];
    let xt = UnifiedTensor::new(&g.ctx, &x_vec, &[1, h]);
    let lt = UnifiedTensor::new(&g.ctx, &logits_vec, &[1, experts]);
    let out = UnifiedTensor::zeros(&g.ctx, &[1, h]);
    g.engine
        .moe_routed_rows(
            &g.ctx,
            &slots3,
            RowPicks {
                experts,
                top_k: 2,
                shared: false,
            },
            (&lt, &xt),
            &out,
        )
        .unwrap();
    let got = read(g, &out);
    // Compute expected picks and weights from `moe_route` (which ranks raw f32 logits).
    let host = ferrotensor_backend::moe_route(&logits_vec, 2, true).unwrap();
    assert_eq!(
        host.experts,
        vec![0, 2],
        "host moe_route must rank raw logits [1.0, 0.0, 2^-26] as [0, 2]"
    );
    let mut want = vec![0.0f64; h];
    for (&e, &w) in host.experts.iter().zip(&host.weights) {
        for (dst, y) in want
            .iter_mut()
            .zip(pool.reference(e as usize, &x_vec, h, inter, true))
        {
            *dst += f64::from(w) * y;
        }
    }
    let rel = support::max_rel_diff_f64(&got, &want, 1e-12);
    assert!(
        rel.is_finite() && rel < 3e-6,
        "raw logit ranking [1.0, 0.0, 2^-26] selected wrong expert (rel err {rel:e})"
    );
}

#[test]
#[ignore = "needs a GPU"]
fn rows_calls_keep_the_limit_on_the_activations() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter, experts, k, rows) = (256, 128, 4, 2, 6);
    let limit = 7.0f32;
    for group in [None, Some(64)] {
        let f16 = group.is_none();
        let encoding = group.map_or(ExpertEncoding::F16, |group| ExpertEncoding::Q4 {
            group: group as u32,
        });
        let mut rng = Rng(77);
        let pool = RowsPool::new(&mut rng, experts, hidden, inter, group);
        // Scale x so pre-activation gate and up dot products exceed +7.0 and -7.0.
        let x_vec = rng.vec(rows * hidden, 40.0);
        let x = UnifiedTensor::new(&g.ctx, &x_vec, &[rows, hidden]);
        let (picks, weights) = random_picks(&mut rng, rows, experts, k);
        let batch = batch_of(&picks, &weights, &waves_of(experts, experts));

        // Independent host f64 reference for both clamped (limit=7.0) and unclamped (limit=0.0).
        let host_eval = |lim: f64| -> (Vec<f64>, f64, f64, f64) {
            let mut out = vec![0.0f64; rows * hidden];
            let (mut max_g, mut max_u, mut min_u) =
                (f64::NEG_INFINITY, f64::NEG_INFINITY, f64::INFINITY);
            for r in 0..rows {
                let xr = &x_vec[r * hidden..(r + 1) * hidden];
                for (&e, &w) in picks[r].iter().zip(&weights[r]) {
                    let ex = &pool.refs[e as usize];
                    let val = |v: f32| if f16 { round_f16(v) } else { f64::from(v) };
                    let mut act = vec![0.0f64; inter];
                    for i in 0..inter {
                        let g_dot: f64 = (0..hidden)
                            .map(|c| val(ex.gate_up[i * hidden + c]) * f64::from(xr[c]))
                            .sum();
                        let u_dot: f64 = (0..hidden)
                            .map(|c| val(ex.gate_up[(inter + i) * hidden + c]) * f64::from(xr[c]))
                            .sum();
                        max_g = max_g.max(g_dot);
                        max_u = max_u.max(u_dot);
                        min_u = min_u.min(u_dot);
                        let (gc, uc) = if lim > 0.0 {
                            (g_dot.min(lim), u_dot.clamp(-lim, lim))
                        } else {
                            (g_dot, u_dot)
                        };
                        act[i] = (gc / (1.0 + (-gc.clamp(-40.0, 40.0)).exp())) * uc;
                    }
                    for o in 0..hidden {
                        let d_dot: f64 = (0..inter)
                            .map(|i| val(ex.down[o * inter + i]) * act[i])
                            .sum();
                        out[r * hidden + o] += f64::from(w) * d_dot;
                    }
                }
            }
            (out, max_g, max_u, min_u)
        };
        let (want_clamped, max_g, max_u, min_u) = host_eval(f64::from(limit));
        let (want_free, _, _, _) = host_eval(0.0);
        assert!(
            max_g > 7.5 && max_u > 7.5 && min_u < -7.5,
            "swiglu_limit test inputs must exceed +-7.0 (max_g={max_g:.2}, max_u={max_u:.2}, min_u={min_u:.2})"
        );
        let clamp_shift = want_free
            .iter()
            .zip(&want_clamped)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            clamp_shift > 1.0,
            "limit {limit} must materially change outputs: {clamp_shift}"
        );

        let slots = ExpertSlots::with_encoding(&g.ctx, experts, hidden, inter, encoding)
            .and_then(|slots| slots.with_swiglu_limit(limit))
            .unwrap();
        for e in 0..experts {
            pool.write(g, &slots, e, e);
        }
        let one = UnifiedTensor::zeros(&g.ctx, &[rows, hidden]);
        for r in 0..rows {
            let wt = UnifiedTensor::new(&g.ctx, &weights[r], &[weights[r].len()]);
            g.engine
                .moe_experts(&g.ctx, &slots, &x, r, &picks[r], &wt, &one, false)
                .unwrap();
        }
        let bufs = buffers_of(g, &slots, &batch);
        g.engine
            .moe_experts_rows(&g.ctx, &slots, &x, &batch, &bufs, 0)
            .unwrap();
        let got = UnifiedTensor::zeros(&g.ctx, &[rows, hidden]);
        g.engine
            .moe_combine_rows(&g.ctx, &slots, &batch, &bufs, &got, false)
            .unwrap();

        let one_vec = read(g, &one);
        let rows_vec = read(g, &got);
        let scale = want_clamped.iter().fold(1.0f64, |m, v| m.max(v.abs()));
        let rel_one = max_err(&one_vec, &want_clamped) / scale;
        let rel_rows = max_err(&rows_vec, &want_clamped) / scale;
        assert!(
            rel_one < 1e-5,
            "one-row moe_experts with swiglu_limit={limit} ({group:?}) vs host f64: rel {rel_one:.3e}"
        );
        assert!(
            rel_rows < 1e-5,
            "multi-row moe_experts_rows with swiglu_limit={limit} ({group:?}) vs host f64: rel {rel_rows:.3e}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn rows_calls_give_the_one_row_calls_within_rounding() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    // (hidden, inter, experts, k, slots, group): the three sizes of the
    // routed experts test with a slot for each expert, and the 35B shape in
    // 4-bit with ten slots and so two waves.
    let cases = [
        (128, 16, 8, 2, 8, None),
        (512, 256, 16, 4, 16, None),
        (2048, 512, 16, 8, 16, None),
        (2048, 512, 16, 8, 10, Some(64)),
    ];
    for (hidden, inter, experts, k, nslots, group) in cases {
        let f16 = group.is_none();
        let encoding = group.map_or(ExpertEncoding::F16, |group| ExpertEncoding::Q4 {
            group: group as u32,
        });
        let mut rng = Rng(900 + hidden as u64 + nslots as u64);
        let pool = RowsPool::new(&mut rng, experts, hidden, inter, group);
        // Every expert in its own slot, for the one-row calls.
        let all = ExpertSlots::with_encoding(&g.ctx, experts, hidden, inter, encoding).unwrap();
        for e in 0..experts {
            pool.write(g, &all, e, e);
        }
        let wave_slots =
            ExpertSlots::with_encoding(&g.ctx, nslots, hidden, inter, encoding).unwrap();
        let rows = if hidden >= 2048 { 20 } else { 14 };
        let x = rng.vec(rows * hidden, 1.0);
        let xt = UnifiedTensor::new(&g.ctx, &x, &[rows, hidden]);
        let (picks, weights) = random_picks(&mut rng, rows, experts, k);
        let waves = waves_of(experts, nslots);
        // The one-row calls: the order of the picks, one call a row.
        let base = rng.vec(rows * hidden, 0.5);
        let one = UnifiedTensor::new(&g.ctx, &base, &[rows, hidden]);
        for r in 0..rows {
            let wt = UnifiedTensor::new(&g.ctx, &weights[r], &[weights[r].len()]);
            g.engine
                .moe_experts(&g.ctx, &all, &xt, r, &picks[r], &wt, &one, true)
                .unwrap();
        }
        let one = read(g, &one);
        // The f64 reference of every row.
        let mut want = vec![0.0f64; rows * hidden];
        let mut scale = 0.0f64;
        for r in 0..rows {
            for (j, &e) in picks[r].iter().enumerate() {
                let y = pool.reference(
                    e as usize,
                    &x[r * hidden..(r + 1) * hidden],
                    hidden,
                    inter,
                    f16,
                );
                for c in 0..hidden {
                    want[r * hidden + c] += f64::from(weights[r][j]) * y[c];
                }
            }
            for c in 0..hidden {
                want[r * hidden + c] += f64::from(base[r * hidden + c]);
                scale = scale.max(want[r * hidden + c].abs());
            }
        }
        let batch = batch_of(&picks, &weights, &waves);
        let bufs = buffers_of(g, &wave_slots, &batch);
        for (w, wave) in waves.iter().enumerate() {
            for &(e, s) in wave {
                pool.write(g, &wave_slots, s as usize, e as usize);
            }
            g.engine
                .moe_experts_rows(&g.ctx, &wave_slots, &xt, &batch, &bufs, w)
                .unwrap();
        }
        // Added to the same base the one-row calls started from.
        let got = UnifiedTensor::new(&g.ctx, &base, &[rows, hidden]);
        g.engine
            .moe_combine_rows(&g.ctx, &wave_slots, &batch, &bufs, &got, true)
            .unwrap();
        let got = read(g, &got);
        let to_ref = max_err(&got, &want);
        let to_one = got
            .iter()
            .zip(&one)
            .map(|(a, b)| f64::from((a - b).abs()) / (1.0 + f64::from(b.abs())))
            .fold(0.0, f64::max);
        eprintln!(
            "rows H={hidden} I={inter} k={k} slots={nslots} {}: {:.3e} from the f64 reference, {:.3e} from the one-row calls (relative), outputs up to {scale:.3e}",
            if f16 { "f16" } else { "q4" },
            to_ref,
            to_one
        );
        assert!(to_ref < 1e-4, "H={hidden}: {to_ref}");
        assert!(to_one < 1e-5, "H={hidden}: {to_one}");
        // Without accumulate the base is not added.
        let plain = UnifiedTensor::zeros(&g.ctx, &[rows, hidden]);
        g.engine
            .moe_combine_rows(&g.ctx, &wave_slots, &batch, &bufs, &plain, false)
            .unwrap();
        let plain = read(g, &plain);
        let want_plain: Vec<f64> = want
            .iter()
            .zip(&base)
            .map(|(w, b)| w - f64::from(*b))
            .collect();
        assert!(max_err(&plain, &want_plain) < 1e-4, "H={hidden} plain");
    }
}

fn routed_ref_row(
    routed_pool: &RowsPool,
    shared_pool: Option<(&RowsPool, usize, bool)>,
    xr: &[f32],
    row_logits: &[f32],
    shared_gate: Option<f64>,
    (hidden, moe_inter, shared_inter, k): (usize, usize, usize, usize),
    (norm_topk_prob, routed_is_f16): (bool, bool),
) -> Vec<f64> {
    let routed = moe_route(row_logits, k, norm_topk_prob).unwrap();
    let mut sum = vec![0.0f64; hidden];
    for (&e, &w) in routed.experts.iter().zip(&routed.weights) {
        let y = routed_pool.reference(e as usize, xr, hidden, moe_inter, routed_is_f16);
        for (s, yv) in sum.iter_mut().zip(y) {
            *s += f64::from(w) * yv;
        }
    }
    if let (Some((sp, s_idx, shared_is_f16)), Some(gate_dot)) = (shared_pool, shared_gate) {
        let sg = 1.0 / (1.0 + (-gate_dot.clamp(-40.0, 40.0)).exp());
        let sy = sp.reference(s_idx, xr, hidden, shared_inter, shared_is_f16);
        for (s, yv) in sum.iter_mut().zip(sy) {
            *s += sg * yv;
        }
    }
    sum
}

#[test]
#[ignore = "needs a GPU"]
fn moe_block_routed_rows_matches_host_routing_without_readbacks() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    // (hidden, moe_inter, shared_inter, experts, top_k, rows, routed_group, shared_group, norm_topk, f16_router)
    let cases = [
        (64, 32, 32, 16, 4, 1, None, None, true, false),
        (64, 32, 96, 16, 4, 1, None, None, false, true),
        (128, 64, 128, 32, 8, 1, Some(64), Some(64), true, true),
        (128, 128, 64, 32, 8, 1, Some(64), None, false, false),
        (64, 32, 64, 24, 4, 2, None, None, true, false),
        (64, 48, 32, 24, 4, 7, None, None, false, true),
        (128, 64, 128, 256, 8, 37, Some(64), Some(64), true, true),
        (128, 128, 64, 64, 8, 37, Some(64), Some(64), false, false),
        (64, 32, 64, 32, 4, 520, Some(16), None, true, false),
        (64, 32, 32, 16, 4, 1100, Some(16), None, true, false),
    ];
    let mut worst_rel_host = 0.0f64;
    let mut worst_rel_f64 = 0.0f64;
    for (
        case_idx,
        (
            hidden,
            moe_inter,
            shared_inter,
            experts,
            k,
            rows,
            routed_group,
            shared_group,
            norm_topk_prob,
            f16_router,
        ),
    ) in cases.into_iter().enumerate()
    {
        let mut rng = Rng(4_000 + case_idx as u64);
        let routed_enc = routed_group.map_or(ExpertEncoding::F16, |gr| ExpertEncoding::Q4 {
            group: gr as u32,
        });
        let shared_enc = shared_group.map_or(ExpertEncoding::F16, |gr| ExpertEncoding::Q4 {
            group: gr as u32,
        });
        let routed_pool = RowsPool::new(&mut rng, experts, hidden, moe_inter, routed_group);
        let shared_pool = RowsPool::new(&mut rng, 1, hidden, shared_inter, shared_group);
        let routed_slots =
            ExpertSlots::with_encoding(&g.ctx, experts, hidden, moe_inter, routed_enc).unwrap();
        for e in 0..experts {
            routed_pool.write(g, &routed_slots, e, e);
        }
        let shared_slots =
            ExpertSlots::with_encoding(&g.ctx, 1, hidden, shared_inter, shared_enc).unwrap();
        shared_pool.write(g, &shared_slots, 0, 0);

        let mut router_w = rng.vec(experts * hidden, 0.5);
        // Tie two experts' router rows so deterministic lower-index tie-breaking is exercised.
        if experts > 5 {
            let row2 = router_w[2 * hidden..3 * hidden].to_vec();
            router_w[5 * hidden..6 * hidden].copy_from_slice(&row2);
        }
        let router = if f16_router {
            UnifiedTensor::from_f32_as_f16(&g.ctx, &router_w, &[experts, hidden])
        } else {
            UnifiedTensor::new(&g.ctx, &router_w, &[experts, hidden])
        };
        let shared_gate_w = rng.vec(hidden, 0.5);
        let shared_gate = UnifiedTensor::new(&g.ctx, &shared_gate_w, &[hidden]);
        let x = rng.vec(rows * hidden, 1.0);
        let xt = UnifiedTensor::new(&g.ctx, &x, &[rows, hidden]);

        let block = MoeBlock {
            router: &router,
            experts: &routed_slots,
            shared: &shared_slots,
            shared_gate: &shared_gate,
            top_k: k,
            norm_topk_prob,
            skip_beta: 0.0,
        };
        g.engine
            .moe_block_routed_rows_ready(&g.ctx, &block)
            .unwrap();

        let out_gpu = UnifiedTensor::zeros(&g.ctx, &[rows, hidden]);
        // Flush uploads before counting readbacks of the MoE block itself.
        g.ctx.flush();
        let before = g.ctx.gpu_counters();
        g.engine
            .moe_block_routed_rows(&g.ctx, &block, &xt, &out_gpu)
            .unwrap();
        let readbacks = g.ctx.gpu_counters().since(&before).readbacks;
        assert_eq!(
            readbacks, 0,
            "case {case_idx}: moe_block_routed_rows performed {readbacks} readbacks"
        );
        let got = read(g, &out_gpu);

        // Host-routed GPU reference: 1-row uses moe_block_forward, multi-row uses RowBatch + moe_experts_rows.
        let out_host = UnifiedTensor::zeros(&g.ctx, &[rows, hidden]);
        let logits_t = g.engine.moe_router_logits(&g.ctx, &router, &xt).unwrap();
        let logits_host = read(g, &logits_t);
        if rows == 1 {
            g.engine
                .moe_block_forward(&g.ctx, &block, &xt, &out_host, &mut |ids| Ok(ids.to_vec()))
                .unwrap();
        } else {
            let mut picks = Vec::with_capacity(rows);
            let mut weights = Vec::with_capacity(rows);
            for r in 0..rows {
                let routed = moe_route(
                    &logits_host[r * experts..(r + 1) * experts],
                    k,
                    norm_topk_prob,
                )
                .unwrap();
                picks.push(routed.experts);
                weights.push(routed.weights);
            }
            for r in 0..rows {
                g.engine
                    .moe_shared_expert(&g.ctx, &shared_slots, &shared_gate, &xt, r, &out_host)
                    .unwrap();
            }
            let waves = waves_of(experts, experts);
            let batch = batch_of(&picks, &weights, &waves);
            let bufs = buffers_of(g, &routed_slots, &batch);
            g.engine
                .moe_experts_rows(&g.ctx, &routed_slots, &xt, &batch, &bufs, 0)
                .unwrap();
            g.engine
                .moe_combine_rows(&g.ctx, &routed_slots, &batch, &bufs, &out_host, true)
                .unwrap();
        }
        let host_vals: Vec<f64> = read(g, &out_host).into_iter().map(f64::from).collect();

        // Independent f64 reference from the GPU router logits and decoded expert weights.
        let mut ref_f64 = Vec::with_capacity(rows * hidden);
        let (routed_is_f16, shared_is_f16) = (routed_group.is_none(), shared_group.is_none());
        for r in 0..rows {
            let xr = &x[r * hidden..(r + 1) * hidden];
            let gate_dot: f64 = xr
                .iter()
                .zip(&shared_gate_w)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            ref_f64.extend(routed_ref_row(
                &routed_pool,
                Some((&shared_pool, 0, shared_is_f16)),
                xr,
                &logits_host[r * experts..(r + 1) * experts],
                Some(gate_dot),
                (hidden, moe_inter, shared_inter, k),
                (norm_topk_prob, routed_is_f16),
            ));
        }

        let largest_host = host_vals.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let rel_host = max_err(&got, &host_vals) / largest_host;
        let largest_f64 = ref_f64.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let rel_f64 = max_err(&got, &ref_f64) / largest_f64;
        worst_rel_host = max_nan(worst_rel_host, rel_host);
        worst_rel_f64 = max_nan(worst_rel_f64, rel_f64);
        eprintln!(
            "case {case_idx} (rows={rows}, H={hidden}, I={moe_inter}/{shared_inter}, E={experts}, k={k}, norm={norm_topk_prob}, q4={routed_group:?}/{shared_group:?}, f16_router={f16_router}): rel_host={rel_host:.3e}, rel_f64={rel_f64:.3e}"
        );
        assert!(
            rel_host <= 1e-6,
            "case {case_idx}: GPU vs host-routed relative diff {rel_host:e} > 1e-6"
        );
        assert!(
            rel_f64 <= 1e-6,
            "case {case_idx}: GPU vs f64 relative diff {rel_f64:e} > 1e-6"
        );
    }
    eprintln!(
        "moe_block_routed_rows summary: max rel_host={worst_rel_host:.3e}, max rel_f64={worst_rel_f64:.3e}"
    );

    // Readiness checks reject unsupported settings without recording work.
    let s4 = ExpertSlots::new(&g.ctx, 4, 64, 32).unwrap();
    let s1 = ExpertSlots::new(&g.ctx, 1, 64, 32).unwrap();
    let s_bad_h = ExpertSlots::new(&g.ctx, 1, 32, 32).unwrap();
    let router = UnifiedTensor::zeros(&g.ctx, &[4, 64]);
    let sg = UnifiedTensor::zeros(&g.ctx, &[64]);
    let skip_block = MoeBlock {
        router: &router,
        experts: &s4,
        shared: &s1,
        shared_gate: &sg,
        top_k: 2,
        norm_topk_prob: true,
        skip_beta: 0.1,
    };
    assert!(g
        .engine
        .moe_block_routed_rows_ready(&g.ctx, &skip_block)
        .is_err());
    let bad_shared = MoeBlock {
        shared: &s_bad_h,
        skip_beta: 0.0,
        ..skip_block
    };
    assert!(g
        .engine
        .moe_block_routed_rows_ready(&g.ctx, &bad_shared)
        .is_err());

    // Passing x as out (directly or via reshaped view) must be refused by both block entry points.
    let valid_block = MoeBlock {
        skip_beta: 0.0,
        ..skip_block
    };
    let x_alias = UnifiedTensor::zeros(&g.ctx, &[2, 64]);
    let x_alias_reshaped = x_alias.reshaped(&[1, 2, 64]);
    assert!(g
        .engine
        .moe_block_routed_rows(&g.ctx, &valid_block, &x_alias, &x_alias)
        .is_err());
    assert!(g
        .engine
        .moe_block_routed_rows(&g.ctx, &valid_block, &x_alias, &x_alias_reshaped)
        .is_err());
    assert!(g
        .engine
        .moe_block_forward(&g.ctx, &valid_block, &x_alias, &x_alias, &mut resident)
        .is_err());
    assert!(g
        .engine
        .moe_block_forward(
            &g.ctx,
            &valid_block,
            &x_alias,
            &x_alias_reshaped,
            &mut resident
        )
        .is_err());

    // Storage bindings above max_storage_buffer_binding_size return Err instead of panicking in wgpu.
    let limits = g.ctx.device.limits();
    let max_bind = limits.max_storage_buffer_binding_size;
    if limits.max_buffer_size > max_bind && max_bind <= 256 << 20 {
        let over_rows = (max_bind as usize / (64 * 4)) + 16;
        let big_x = UnifiedTensor::empty(&g.ctx, &[over_rows, 64]);
        let big_out = UnifiedTensor::empty(&g.ctx, &[over_rows, 64]);
        let small_x = UnifiedTensor::zeros(&g.ctx, &[1, 64]);
        let small_out = UnifiedTensor::zeros(&g.ctx, &[1, 64]);
        let one_w = UnifiedTensor::new(&g.ctx, &[1.0], &[1]);
        assert!(g
            .engine
            .moe_block_routed_rows(&g.ctx, &valid_block, &big_x, &big_out)
            .is_err());
        let big_logits = UnifiedTensor::empty(&g.ctx, &[over_rows, 4]);
        assert!(g
            .engine
            .moe_routed_rows(
                &g.ctx,
                &s4,
                RowPicks {
                    experts: 4,
                    top_k: 2,
                    shared: false,
                },
                (&big_logits, &big_x),
                &big_out,
            )
            .is_err());
        let batch = batch_of(&[vec![0]], &[vec![1.0]], &[vec![(0, 0)]]);
        let bufs = buffers_of(g, &s4, &batch);
        assert!(g
            .engine
            .moe_experts_rows(&g.ctx, &s4, &big_x, &batch, &bufs, 0)
            .is_err());
        assert!(g
            .engine
            .moe_combine_rows(&g.ctx, &s4, &batch, &bufs, &big_out, false)
            .is_err());
        assert!(g
            .engine
            .moe_experts(&g.ctx, &s4, &big_x, 0, &[0], &one_w, &small_out, false)
            .is_err());
        assert!(g
            .engine
            .moe_experts(&g.ctx, &s4, &small_x, 0, &[0], &one_w, &big_out, false)
            .is_err());
        assert!(g
            .engine
            .moe_shared_expert(&g.ctx, &s1, &sg, &big_x, 0, &small_out)
            .is_err());
        assert!(g
            .engine
            .moe_shared_expert(&g.ctx, &s1, &sg, &small_x, 0, &big_out)
            .is_err());
        assert!(g.engine.moe_router_logits(&g.ctx, &router, &big_x).is_err());
    } else {
        eprintln!(
            "skipped: storage binding limit test requires max_buffer_size ({}) > max_storage_buffer_binding_size ({max_bind}) <= 256 MiB",
            limits.max_buffer_size
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn non_finite_router_logits_propagate_nan_instead_of_zero_or_uniform() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter, experts, k) = (64, 32, 16, 4);
    let mut rng = Rng(9_421);
    let pool = RowsPool::new(&mut rng, experts + 1, hidden, inter, None);
    let routed_slots = ExpertSlots::new(&g.ctx, experts, hidden, inter).unwrap();
    let with_shared_slots = ExpertSlots::new(&g.ctx, experts + 1, hidden, inter).unwrap();
    for e in 0..experts {
        pool.write(g, &routed_slots, e, e);
        pool.write(g, &with_shared_slots, e, e);
    }
    pool.write(g, &with_shared_slots, experts, experts);
    let shared_slots = ExpertSlots::new(&g.ctx, 1, hidden, inter).unwrap();
    pool.write(g, &shared_slots, 0, experts);

    // 1. Multi-row `moe_routed_rows_with`:
    //    row 0: finite logits (valid)
    //    row 1: positive quiet NaN (0x7fc0_0000) -> all NaN
    //    row 2: negative quiet NaN (0xffc0_0000) -> all NaN
    //    row 3: all -inf -> all NaN (never uniform 1/top_k)
    //    row 4: one +inf -> all NaN
    //    row 5: finite logits with one -inf masked expert -> valid finite output
    let rows = 6;
    let x = rng.vec(rows * hidden, 1.0);
    let xt = UnifiedTensor::new(&g.ctx, &x, &[rows, hidden]);
    for norm_topk_prob in [true, false] {
        for shared in [false, true] {
            let slots = if shared {
                &with_shared_slots
            } else {
                &routed_slots
            };
            let picks = RowPicks {
                experts,
                top_k: k,
                shared,
            };
            let cols = experts + usize::from(shared);
            let mut logits = rng.vec(rows * cols, 2.0);
            // Row 1: positive quiet NaN at expert 3.
            logits[cols + 3] = f32::from_bits(0x7fc0_0000);
            // Row 2: negative quiet NaN at expert 0 (whose sign bit is 1).
            logits[2 * cols] = f32::from_bits(0xffc0_0000);
            // Row 3: all routed logits are -inf.
            for e in 0..experts {
                logits[3 * cols + e] = f32::NEG_INFINITY;
            }
            // Row 4: one +inf at expert 7.
            logits[4 * cols + 7] = f32::INFINITY;
            // Row 5: one -inf masked expert alongside finite logits.
            logits[5 * cols + 2] = f32::NEG_INFINITY;

            let logits_t = UnifiedTensor::new(&g.ctx, &logits, &[rows, cols]);
            let out = UnifiedTensor::zeros(&g.ctx, &[rows, hidden]);
            g.engine
                .moe_routed_rows_with(
                    &g.ctx,
                    slots,
                    picks,
                    (norm_topk_prob, false),
                    (&logits_t, &xt),
                    &out,
                )
                .unwrap();
            let got = read(g, &out);

            for bad_row in [1usize, 2, 3, 4] {
                let slice = &got[bad_row * hidden..(bad_row + 1) * hidden];
                assert!(
                    slice.iter().all(|v| v.is_nan()),
                    "row {bad_row} (norm={norm_topk_prob}, shared={shared}) did not propagate NaN: {:?}",
                    &slice[..4]
                );
            }
            for good_row in [0usize, 5] {
                let want = routed_ref_row(
                    &pool,
                    shared.then_some((&pool, experts, true)),
                    &x[good_row * hidden..(good_row + 1) * hidden],
                    &logits[good_row * cols..good_row * cols + experts],
                    shared.then(|| f64::from(logits[good_row * cols + experts])),
                    (hidden, inter, inter, k),
                    (norm_topk_prob, true),
                );
                let slice = &got[good_row * hidden..(good_row + 1) * hidden];
                assert!(
                    slice.iter().all(|v| v.is_finite()),
                    "good row {good_row} poisoned by neighboring NaN rows"
                );
                let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                let rel = max_err(slice, &want) / largest;
                assert!(rel < 3e-6, "good row {good_row}: rel {rel:e}");
            }
        }
    }

    // 2. Full `moe_block_routed_rows` on both 1-row (`moe_pick_one`) and multi-row (`moe_pick_rows`):
    //    verify both a NaN router row and an all-`-inf` router matrix propagate NaN outputs.
    let shared_gate = UnifiedTensor::new(&g.ctx, &rng.vec(hidden, 0.2), &[hidden]);
    let mut nan_router_w = rng.vec(experts * hidden, 0.5);
    nan_router_w[5 * hidden] = f32::NAN;
    let nan_router = UnifiedTensor::new(&g.ctx, &nan_router_w, &[experts, hidden]);
    let neg_inf_router = UnifiedTensor::new(
        &g.ctx,
        &vec![f32::NEG_INFINITY; experts * hidden],
        &[experts, hidden],
    );

    for n_rows in [1usize, 3] {
        // Strictly positive inputs ensure `(-inf) * x_i` sums to `-inf` without `(-inf) * 0.0`.
        let pos_x: Vec<f32> = (0..n_rows * hidden)
            .map(|i| 0.25 + ((i % 17) as f32) * 0.05)
            .collect();
        let pos_xt = UnifiedTensor::new(&g.ctx, &pos_x, &[n_rows, hidden]);
        for norm_topk_prob in [true, false] {
            for (label, router) in [
                ("nan_router", &nan_router),
                ("all_neg_inf", &neg_inf_router),
            ] {
                let block = MoeBlock {
                    router,
                    experts: &routed_slots,
                    shared: &shared_slots,
                    shared_gate: &shared_gate,
                    top_k: k,
                    norm_topk_prob,
                    skip_beta: 0.0,
                };
                let out = UnifiedTensor::zeros(&g.ctx, &[n_rows, hidden]);
                g.engine
                    .moe_block_routed_rows(&g.ctx, &block, &pos_xt, &out)
                    .unwrap();
                let got = read(g, &out);
                assert!(
                    got.iter().all(|v| v.is_nan()),
                    "{label} (rows={n_rows}, norm={norm_topk_prob}) failed to propagate NaN: {:?}",
                    &got[..4]
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn swiglu_limit_propagates_nan_from_expert_weights() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter, experts) = (64usize, 16usize, 2usize);
    let mut rng = Rng(8801);
    let x_vec: Vec<f32> = (0..2 * hidden)
        .map(|i| 0.5 + (i % 7) as f32 * 0.1)
        .collect();
    let x = UnifiedTensor::new(&g.ctx, &x_vec, &[2, hidden]);

    for (case, poison_up) in [("nan_gate", false), ("nan_up", true)] {
        let mut e0 = random_expert(&mut rng, hidden, inter);
        // Ensure non-zero down weights so any NaN activation reaches every output element.
        e0.down.fill(0.25);
        if poison_up {
            e0.gate_up[inter * hidden] = f32::NAN;
        } else {
            e0.gate_up[0] = f32::NAN;
        }
        let e1 = random_expert(&mut rng, hidden, inter);
        let slots = ExpertSlots::new(&g.ctx, experts, hidden, inter)
            .and_then(|s| s.with_swiglu_limit(7.0))
            .unwrap();
        load(g, &slots, 0, &e0);
        load(g, &slots, 1, &e1);

        // One-row kernel (`moe_experts`).
        let wt = UnifiedTensor::new(&g.ctx, &[1.0f32], &[1]);
        let one = UnifiedTensor::zeros(&g.ctx, &[2, hidden]);
        g.engine
            .moe_experts(&g.ctx, &slots, &x, 0, &[0], &wt, &one, false)
            .unwrap();
        let one_got = read(g, &one);
        assert!(
            one_got[..hidden].iter().all(|v| v.is_nan()),
            "{case}: one-row moe_experts with swiglu_limit swallowed NaN: {:?}",
            &one_got[..4]
        );

        // Multi-row kernel (`moe_experts_rows` + `moe_combine_rows`).
        let picks = vec![vec![0u32], vec![1u32]];
        let weights = vec![vec![1.0f32], vec![1.0f32]];
        let waves = vec![vec![(0u32, 0u32), (1u32, 1u32)]];
        let batch = batch_of(&picks, &weights, &waves);
        let bufs = buffers_of(g, &slots, &batch);
        g.engine
            .moe_experts_rows(&g.ctx, &slots, &x, &batch, &bufs, 0)
            .unwrap();
        let rows_out = UnifiedTensor::zeros(&g.ctx, &[2, hidden]);
        g.engine
            .moe_combine_rows(&g.ctx, &slots, &batch, &bufs, &rows_out, false)
            .unwrap();
        let rows_got = read(g, &rows_out);
        assert!(
            rows_got[..hidden].iter().all(|v| v.is_nan()),
            "{case}: multi-row moe_experts_rows with swiglu_limit swallowed NaN: {:?}",
            &rows_got[..4]
        );
        assert!(
            rows_got[hidden..].iter().all(|v| v.is_finite()),
            "{case}: clean expert row became non-finite"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn shared_expert_gate_propagates_nan() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let (hidden, inter) = (64usize, 16usize);
    let mut rng = Rng(8802);
    let shared_ex = random_expert(&mut rng, hidden, inter);
    let shared_slots = ExpertSlots::new(&g.ctx, 1, hidden, inter).unwrap();
    load(g, &shared_slots, 0, &shared_ex);

    let x_vec: Vec<f32> = (0..2 * hidden)
        .map(|i| 0.5 + (i % 5) as f32 * 0.1)
        .collect();
    let x = UnifiedTensor::new(&g.ctx, &x_vec, &[2, hidden]);
    let mut sg_vec = rng.vec(hidden, 0.25);
    sg_vec[0] = f32::NAN;
    let shared_gate = UnifiedTensor::new(&g.ctx, &sg_vec, &[hidden]);

    // Single-row shared expert (`moe_shared_expert` -> `moe_scalar_gate`).
    let out_one = UnifiedTensor::zeros(&g.ctx, &[2, hidden]);
    g.engine
        .moe_shared_expert(&g.ctx, &shared_slots, &shared_gate, &x, 0, &out_one)
        .unwrap();
    let got_one = read(g, &out_one);
    assert!(
        got_one[..hidden].iter().all(|v| v.is_nan()),
        "moe_shared_expert swallowed NaN in shared_gate: {:?}",
        &got_one[..4]
    );

    // Multi-row shared expert (`moe_shared_rows` -> `moe_scalar_gate`).
    let out_rows = UnifiedTensor::zeros(&g.ctx, &[2, hidden]);
    g.engine
        .moe_shared_rows(&g.ctx, &shared_slots, &shared_gate, &x, &out_rows)
        .unwrap();
    let got_rows = read(g, &out_rows);
    assert!(
        got_rows.iter().all(|v| v.is_nan()),
        "moe_shared_rows swallowed NaN in shared_gate: {:?}",
        &got_rows[..4]
    );
}

#[test]
#[ignore = "needs a GPU"]
fn moe_workgroup_limits_return_err() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let max_wg = g.ctx.device.limits().max_compute_workgroups_per_dimension as usize;

    // 1. moe_experts with max_wg + 1 (65,536) slot ids exceeds the y workgroup limit.
    let small = ExpertSlots::new(&g.ctx, 1, 4, 4).unwrap();
    let too_many_ids = vec![0u32; max_wg + 1];
    let weights = UnifiedTensor::zeros(&g.ctx, &[max_wg + 1]);
    let x4 = UnifiedTensor::zeros(&g.ctx, &[1, 4]);
    let out4 = UnifiedTensor::zeros(&g.ctx, &[1, 4]);
    let err = g
        .engine
        .moe_experts(
            &g.ctx,
            &small,
            &x4,
            0,
            &too_many_ids,
            &weights,
            &out4,
            false,
        )
        .unwrap_err();
    assert!(err.contains("workgroups"), "unexpected error: {err}");

    // 2. moe_routed_rows with inter or hidden = (max_wg + 1) * 8 (524,288)
    //    exceeds the x workgroup limit on gate_up / down even though the 12 MiB
    //    slot buffer fits well inside a 128 MiB storage binding.
    let too_wide = (max_wg + 1) * 8;
    let picks = RowPicks {
        experts: 1,
        top_k: 1,
        shared: false,
    };
    let logits1 = UnifiedTensor::zeros(&g.ctx, &[1, 1]);
    if let Ok(wide_inter) = ExpertSlots::new(&g.ctx, 1, 4, too_wide) {
        let err = g
            .engine
            .moe_routed_rows(&g.ctx, &wide_inter, picks, (&logits1, &x4), &out4)
            .unwrap_err();
        assert!(err.contains("workgroups"), "unexpected error: {err}");
    } else {
        eprintln!(
            "skipped wide_inter workgroup check: 1x4x{too_wide} exceeds device storage binding limit"
        );
    }
    if let Ok(wide_hidden) = ExpertSlots::new(&g.ctx, 1, too_wide, 4) {
        let x_wide = UnifiedTensor::zeros(&g.ctx, &[1, too_wide]);
        let out_wide = UnifiedTensor::zeros(&g.ctx, &[1, too_wide]);
        let err = g
            .engine
            .moe_routed_rows(&g.ctx, &wide_hidden, picks, (&logits1, &x_wide), &out_wide)
            .unwrap_err();
        assert!(err.contains("workgroups"), "unexpected error: {err}");
    } else {
        eprintln!(
            "skipped wide_hidden workgroup check: 1x{too_wide}x4 exceeds device storage binding limit"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn overflowing_slot_and_row_buffer_sizes_return_err() {
    let (_lock, g_owned) = gpu();
    let g = &g_owned;
    let half = 1usize << (usize::BITS / 2);
    assert_eq!(half.wrapping_mul(half), 0);

    // Without checked multiplication, release builds wrapped hidden * inter to 0
    // and returned Ok with a 4-byte buffer.
    for (label, res) in [
        ("f16 hidden*inter", ExpertSlots::new(&g.ctx, 1, half, half)),
        (
            "q4 hidden*inter",
            ExpertSlots::with_encoding(&g.ctx, 1, half, half, ExpertEncoding::Q4 { group: 32 }),
        ),
        (
            "slots*slot_bytes",
            ExpertSlots::new(&g.ctx, usize::MAX / 6 + 1, 4, 4),
        ),
    ] {
        let err = res.err().unwrap();
        assert!(
            err.contains("overflows"),
            "{label} returned unexpected error: {err}"
        );
    }

    let small = ExpertSlots::new(&g.ctx, 1, 4, 4).unwrap();
    for (label, res) in [
        (
            "entries*5",
            RowBuffers::with_capacity(&g.ctx, &small, 1, usize::MAX / 5 + 1),
        ),
        (
            "table+rows",
            RowBuffers::with_capacity(&g.ctx, &small, usize::MAX, 1),
        ),
    ] {
        let err = res.err().unwrap();
        assert!(
            err.contains("overflows"),
            "{label} returned unexpected error: {err}"
        );
    }
}
