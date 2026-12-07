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

use ferrotensor_backend::{
    moe_route_skipping, ComputeEngine, ExpertEncoding, ExpertSlots, ExpertStore, MoeBlock,
    PlacedExperts, UnifiedTensor, WgpuContext,
};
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

fn max_err(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(&a, &b)| (f64::from(a) - b).abs())
        .fold(0.0, f64::max)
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
    let (_lock, g) = gpu();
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
            worst = worst.max(max_err(&got[t * hidden..(t + 1) * hidden], &want));
        }
        eprintln!("experts H={hidden} I={inter} k={k}: max error {worst:.3e}");
        assert!(worst < 2e-4, "H={hidden}: {worst}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_slot_holding_an_expert_is_the_callers_choice() {
    let (_lock, g) = gpu();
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
    let (_lock, g) = gpu();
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
    let (_lock, g) = gpu();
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
    let (_lock, g) = gpu();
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
            worst = worst.max(max_err(&got[t * hidden..(t + 1) * hidden], &want));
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
        worst = worst.max(max_err(&got[t * h..(t + 1) * h], &want));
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
    let (_lock, g) = gpu();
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
    let (_lock, g) = gpu();
    let tiny = random_block(21, 128, 16, 16, 8, 2);
    check_block(g, &tiny, 16, false, 51, "tiny block, f32 router");
    check_block(g, &tiny, 16, true, 52, "tiny block, f16 router");
    // 16 slots of 2048 x 512 take 100 MiB: 32 would be 192 MiB, above the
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
    let (_lock, g) = gpu();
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
        worst = worst.max(max_err(&got[t * hidden..(t + 1) * hidden], &want));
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
fn experts_that_load_late_give_the_bits_of_the_calls_in_the_old_order() {
    let (_lock, g) = gpu();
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

        // The same picks through the two public calls in the order the block
        // had before the split, every expert in its own slot from the start.
        let all = make(e, inter);
        for ex in 0..e {
            write(&all, ex, ex as u32);
        }
        let old = UnifiedTensor::zeros(&g.ctx, &[n, hidden]);
        for (t, routing) in picks.iter().enumerate() {
            let wt = UnifiedTensor::new(&g.ctx, &routing.weights, &[k]);
            g.engine
                .moe_experts(&g.ctx, &all, &xt, t, &routing.experts, &wt, &old, false)
                .unwrap();
            g.engine
                .moe_shared_expert(&g.ctx, &shared, &shared_gate, &xt, t, &old)
                .unwrap();
        }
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
            worst = worst.max(max_err(&got[t * hidden..(t + 1) * hidden], &y));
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
    let (_lock, g) = gpu();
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
    let Some(dir) = std::env::var_os("FERROTENSOR_QWEN4_TINY_FIXTURE") else {
        eprintln!("skipped: FERROTENSOR_QWEN4_TINY_FIXTURE is not set");
        return;
    };
    let st = st::Safetensors::open(&std::path::Path::new(&dir).join("model.safetensors"));
    let (_lock, g) = gpu();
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
    let (_lock, g) = gpu();
    // (hidden, inter, group, experts, k): the tiny pack's shape with group
    // 16, groups 32 and 128, and the 35B model's shape with group 64.
    for (hidden, inter, group, experts, k) in [
        (128, 16, 16, 8, 2),
        (512, 256, 32, 16, 4),
        (512, 256, 128, 16, 4),
        (2048, 512, 64, 16, 8),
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
            worst = worst.max(max_err(&got[t * hidden..(t + 1) * hidden], &want));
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
fn q4_slots_refuse_what_they_cannot_hold() {
    let (_lock, g) = gpu();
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
