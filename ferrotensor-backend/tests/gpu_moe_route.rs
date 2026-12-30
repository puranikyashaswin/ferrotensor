//! Resident routing on the GPU (the picks of a token and the slot of each)
//! against an f64 routing on the host, and the block that runs on it against
//! the block that routes on the host. Run it with:
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor-backend --test gpu_moe_route -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used, clippy::panic, clippy::too_many_arguments)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::q4::{quantize_rows, Q4Group};
use ferrotensor_backend::{
    moe_route, ComputeEngine, ExpertEncoding, ExpertSlots, ExpertStore, MoeBlock, MoeRouting,
    PlacedExperts, ResidentArgs, ResidentTable, RouteLog, TableChange, UnifiedTensor, WgpuContext,
    RESIDENT_TOP_K_MAX,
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
    fn bits(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }
    /// In -1 .. 1.
    fn next(&mut self) -> f32 {
        ((self.bits() >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        ((u64::from(self.bits()) * n as u64) >> 32) as usize
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
    /// The numbers below `n` in a random order.
    fn shuffled(&mut self, n: usize) -> Vec<u32> {
        let mut v: Vec<u32> = (0..n as u32).collect();
        for i in (1..n).rev() {
            v.swap(i, self.below(i + 1));
        }
        v
    }
}

/// Picks (expert, weight), the best first.
type Picks = Vec<(u32, f32)>;

/// The routing in f64: the wanted experts over all, and the same with weight 0
/// for those that `held` refuses. The order is by raw f32 logit (with -0.0 and
/// +0.0 equal), then by index.
fn route_ref(logits: &[f32], top_k: usize, held: impl Fn(u32) -> bool) -> (Picks, Picks) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let norm_zero = |v: f32| if v == 0.0 { 0.0 } else { v };
    let mut order: Vec<u32> = (0..logits.len() as u32).collect();
    order.sort_by(|&a, &b| {
        norm_zero(logits[b as usize])
            .total_cmp(&norm_zero(logits[a as usize]))
            .then(a.cmp(&b))
    });
    order.truncate(top_k);
    let exp = |e: u32| f64::from(logits[e as usize] - max).exp();
    let sum: f64 = order.iter().map(|&e| exp(e)).sum();
    let wanted: Picks = order.iter().map(|&e| (e, (exp(e) / sum) as f32)).collect();
    let run = |&(e, w): &(u32, f32)| (e, if held(e) { w } else { 0.0 });
    let run = wanted.iter().map(run).collect();
    (wanted, run)
}

/// How far the weights are off, over many comparisons.
#[derive(Default)]
struct WeightErrors {
    compared: usize,
    other_bits: usize,
    worst: f64,
    tiny: usize,
}

impl WeightErrors {
    fn add(&mut self, got: f32, want: f32) {
        self.compared += 1;
        if want < f32::MIN_POSITIVE {
            // The kernel writes 0 for what f32 holds only as a subnormal.
            assert_eq!(got.to_bits(), 0, "{got:e} for {want:e}");
            self.tiny += 1;
            return;
        }
        self.other_bits += usize::from(got.to_bits() != want.to_bits());
        let error = (f64::from(got) - f64::from(want)).abs() / f64::from(want);
        self.worst = self.worst.max(error);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn ten_thousand_random_cases_pick_and_weigh_as_the_host_does() {
    let (_lock, g) = gpu();
    let mut rng = Rng(2026);
    let mut errors = WeightErrors::default();
    let (mut cases, mut exactly_k, mut tied) = (0, 0, 0);
    let (mut missing, mut none_held) = (0, 0);
    // (experts, top_k): the 35B model's shape, then fewer picks, more, and
    // other expert counts.
    for (experts, k) in [(256, 8), (256, 4), (256, 1), (200, 16), (32, 8), (8, 8)] {
        // Every case is a layer of the table and of the log.
        let n = 1680;
        let mut logits = Vec::with_capacity(n * experts);
        let mut changes = Vec::new();
        let mut slots = vec![vec![None; experts]; n];
        for case in 0..n {
            let scale = [0.01, 1.0, 6.0, 25.0, 120.0][case % 5];
            let mut row = rng.vec(experts, scale);
            if case % 3 == 0 {
                // Steps of a quarter of the scale: a few distinct values.
                for v in &mut row {
                    *v = (*v / scale * 4.0).round() * scale / 4.0;
                }
            }
            logits.extend_from_slice(&row);
            let held = if case % 4 == 1 {
                // Down to a layer without any expert in a slot.
                rng.below(k + 1)
            } else if case % 4 == 0 {
                exactly_k += 1;
                k
            } else {
                k + rng.below(experts - k + 1)
            };
            let names = rng.shuffled(experts);
            let places = rng.shuffled(experts);
            for (&expert, &slot) in names.iter().zip(&places).take(held) {
                slots[case][expert as usize] = Some(slot);
                changes.push(TableChange {
                    layer: case,
                    expert,
                    slot: Some(slot),
                });
            }
        }
        let mut table = ResidentTable::new(&g.ctx, n, experts, experts).unwrap();
        table.write(&g.ctx, &changes).unwrap();
        let log = RouteLog::new(&g.ctx, n, k).unwrap();
        let logits_t = UnifiedTensor::new(&g.ctx, &logits, &[n, experts]);
        let picks: Vec<_> = (0..n)
            .map(|case| {
                let args = ResidentArgs {
                    table: &table,
                    log: &log,
                    layer: case,
                    entry: case,
                };
                g.engine
                    .moe_route_resident(&g.ctx, &logits_t, case, &args)
                    .unwrap()
            })
            .collect();
        let (wanted, echo) = log.read_with(&g.ctx, n, &[&logits_t]).unwrap();
        assert_eq!(echo, logits);
        let tensors: Vec<&UnifiedTensor> =
            picks.iter().flat_map(|p| [&p.ids, &p.weights]).collect();
        let read = pollster::block_on(UnifiedTensor::read_many(&g.ctx, &tensors)).unwrap();

        for case in 0..n {
            let row = &logits[case * experts..(case + 1) * experts];
            let what = format!("case {case} of {experts} experts, top {k}");
            let held = |e: u32| slots[case][e as usize].is_some();
            let (want_log, want_run) = route_ref(row, k, held);
            let names: Vec<u32> = want_log.iter().map(|x| x.0).collect();
            assert_eq!(wanted[case].experts, names, "{what}");
            let mut want_ids: Vec<u32> = want_run
                .iter()
                .map(|&(e, _)| slots[case][e as usize].unwrap_or(u32::MAX))
                .collect();
            let without = want_ids.iter().filter(|&&s| s == u32::MAX).count();
            missing += without;
            none_held += usize::from(without == k);
            want_ids.extend(0..k as u32);
            let ids: Vec<u32> = read[2 * case].iter().map(|v| v.to_bits()).collect();
            assert_eq!(ids, want_ids, "{what}");
            let run_weights = &read[2 * case + 1];
            assert_eq!((run_weights.len(), want_run.len()), (k, k), "{what}");
            for (&got, &(_, want)) in run_weights.iter().zip(&want_run) {
                errors.add(got, want);
            }
            for (&got, &(_, want)) in wanted[case].weights.iter().zip(&want_log) {
                errors.add(got, want);
            }
            cases += 1;
            let mut values: Vec<u32> = want_log
                .iter()
                .map(|&(e, _)| row[e as usize].to_bits())
                .collect();
            values.sort_unstable();
            values.dedup();
            tied += usize::from(values.len() < k);
        }
    }
    eprintln!(
        "{cases} cases ({exactly_k} with exactly top_k in slots, {tied} with equal logits among the wanted; {missing} picks without a slot, {none_held} cases of only those): {} weights, {} with other bits, worst relative error {:.2e}, {} below the normal f32",
        errors.compared, errors.other_bits, errors.worst, errors.tiny
    );
    assert!(cases >= 10_000 && tied > 1000);
    assert!(missing > 1000 && none_held > 100);
    assert!(errors.worst <= 1e-6, "{:e}", errors.worst);
}

/// One gate-up-down expert as f32.
struct Expert {
    gate_up: Vec<f32>,
    down: Vec<f32>,
}

/// A slot buffer with `experts[i]` in slot `at[i]`, in f16 or (`group` above
/// 0) in 4 bits.
fn fill(
    g: &Gpu,
    experts: &[Expert],
    at: &[u32],
    slots: usize,
    hidden: usize,
    inter: usize,
    group: usize,
) -> ExpertSlots {
    let encoding = if group == 0 {
        ExpertEncoding::F16
    } else {
        ExpertEncoding::Q4 {
            group: group as u32,
        }
    };
    let buffer = ExpertSlots::with_encoding(&g.ctx, slots, hidden, inter, encoding).unwrap();
    for (e, &slot) in experts.iter().zip(at) {
        if group == 0 {
            buffer
                .write_expert_f32(&g.ctx, slot as usize, &e.gate_up, &e.down)
                .unwrap();
            continue;
        }
        let stride = ExpertEncoding::q4_section_bytes(hidden, inter, group);
        let mut entry = vec![0u8; 3 * stride];
        let (gate, up) = e.gate_up.split_at(hidden * inter);
        for (n, (values, rows, cols)) in [
            (gate, inter, hidden),
            (up, inter, hidden),
            (&e.down[..], hidden, inter),
        ]
        .into_iter()
        .enumerate()
        {
            let words = quantize_rows(values, rows, cols, Q4Group::new(group).unwrap()).unwrap();
            for (i, w) in words.iter().enumerate() {
                entry[n * stride + 4 * i..][..4].copy_from_slice(&w.to_le_bytes());
            }
        }
        buffer
            .write_slot_bytes(&g.ctx, slot as usize, &entry)
            .unwrap();
    }
    buffer
}

/// The tensors of a random block, and where its experts sit.
struct Block {
    router: UnifiedTensor,
    experts: ExpertSlots,
    shared: ExpertSlots,
    shared_gate: UnifiedTensor,
    /// The slot of each expert in `experts`.
    at: Vec<u32>,
    top_k: usize,
}

impl Block {
    /// `n` experts of which the first `filled` get weights, each in a random
    /// slot of `slots`.
    fn random(
        g: &Gpu,
        rng: &mut Rng,
        hidden: usize,
        inter: usize,
        n: usize,
        filled: usize,
        slots: usize,
        top_k: usize,
        group: usize,
    ) -> Self {
        let mut expert = || Expert {
            gate_up: rng.vec(2 * inter * hidden, 0.04),
            down: rng.vec(hidden * inter, 0.06),
        };
        let pool: Vec<Expert> = (0..filled).map(|_| expert()).collect();
        let shared = [expert()];
        let at: Vec<u32> = rng.shuffled(slots)[..filled].to_vec();
        Self {
            router: UnifiedTensor::new(&g.ctx, &rng.vec(n * hidden, 0.2), &[n, hidden]),
            experts: fill(g, &pool, &at, slots, hidden, inter, group),
            shared: fill(g, &shared, &[0], 1, hidden, inter, group),
            shared_gate: UnifiedTensor::new(&g.ctx, &rng.vec(hidden, 0.05), &[hidden]),
            at,
            top_k,
        }
    }

    fn args(&self) -> MoeBlock<'_> {
        MoeBlock {
            router: &self.router,
            experts: &self.experts,
            shared: &self.shared,
            shared_gate: &self.shared_gate,
            top_k: self.top_k,
            norm_topk_prob: true,
            skip_beta: 0.0,
        }
    }

    /// The changes that put `experts` of `layer` in the table.
    fn changes(&self, layer: usize, experts: &[u32]) -> Vec<TableChange> {
        experts
            .iter()
            .map(|&expert| TableChange {
                layer,
                expert,
                slot: Some(self.at[expert as usize]),
            })
            .collect()
    }
}

fn read(g: &Gpu, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(&g.ctx)).unwrap()
}

fn same_bits(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

#[test]
#[ignore = "needs a GPU"]
fn the_block_with_every_expert_in_a_slot_has_the_bits_of_the_block_routed_on_the_host() {
    let (_lock, g) = gpu();
    let n = 32;
    // The last shape has kernels with the shared expert beside the others.
    for (hidden, inter, group, top_k) in [
        (256, 128, 64, 8),
        (256, 128, 0, 8),
        (256, 128, 64, 3),
        (256, 128, 0, 3),
        (2048, 512, 64, 8),
    ] {
        let mut rng = Rng(11 + group as u64 + top_k as u64);
        let block = Block::random(g, &mut rng, hidden, inter, n, n, n + 3, top_k, group);
        // The block is layer 2 of 4.
        let mut table = ResidentTable::new(&g.ctx, 4, n, n + 3).unwrap();
        let all: Vec<u32> = (0..n as u32).collect();
        table.write(&g.ctx, &block.changes(2, &all)).unwrap();
        for token in 0..24 {
            let x = UnifiedTensor::new(&g.ctx, &rng.vec(hidden, 2.0), &[1, hidden]);
            let want = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
            let mut resolve = |experts: &[u32]| {
                Ok(experts
                    .iter()
                    .map(|&e| block.at[e as usize])
                    .collect::<Vec<_>>())
            };
            let routing = g
                .engine
                .moe_block_forward(&g.ctx, &block.args(), &x, &want, &mut resolve)
                .unwrap();
            let want = read(g, &want);

            // The layers next to it must not touch the entry of layer 2.
            let one = RouteLog::new(&g.ctx, 3, top_k).unwrap();
            let args = ResidentArgs {
                table: &table,
                log: &one,
                layer: 2,
                entry: 2,
            };
            let got = UnifiedTensor::new(&g.ctx, &vec![7.0; hidden], &[1, hidden]);
            g.engine
                .moe_block_forward_resident(&g.ctx, &block.args(), &x, &got, &args)
                .unwrap();
            let error = one.read_with(&g.ctx, 3, &[&got]).unwrap_err();
            assert!(error.contains("entry 0"), "{error}");
            let got = read(g, &got);
            assert!(want.iter().any(|v| v.abs() > 1e-3));
            assert_eq!(
                same_bits(&got, &want),
                0,
                "group {group} top {top_k} token {token}"
            );

            // Alone in a table of one layer, for the log.
            let mut single = ResidentTable::new(&g.ctx, 1, n, n + 3).unwrap();
            single.write(&g.ctx, &block.changes(0, &all)).unwrap();
            let log = RouteLog::new(&g.ctx, 1, top_k).unwrap();
            let args = ResidentArgs {
                table: &single,
                log: &log,
                layer: 0,
                entry: 0,
            };
            let again = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
            g.engine
                .moe_block_forward_resident(&g.ctx, &block.args(), &x, &again, &args)
                .unwrap();
            let (logged, again) = log.read_with(&g.ctx, 1, &[&again]).unwrap();
            assert_eq!(same_bits(&again, &want), 0);
            assert_eq!(logged, routing);
        }
        eprintln!(
            "full table, hidden {hidden}, group {group}, top {top_k}: 24 tokens with the same bits"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_two_halves_of_the_block_have_the_bits_of_the_one_call() {
    let (_lock, g) = gpu();
    let (hidden, n, top_k) = (256, 32, 4);
    let mut rng = Rng(53);
    let block = Block::random(g, &mut rng, hidden, 128, n, n, n, top_k, 64);
    let mut table = ResidentTable::new(&g.ctx, 1, n, n).unwrap();
    let held = rng.shuffled(n)[..12].to_vec();
    table.write(&g.ctx, &block.changes(0, &held)).unwrap();
    let (whole, halves) = (
        RouteLog::new(&g.ctx, 8, top_k).unwrap(),
        RouteLog::new(&g.ctx, 8, top_k).unwrap(),
    );
    for token in 0..8 {
        let x = UnifiedTensor::new(&g.ctx, &rng.vec(hidden, 2.0), &[1, hidden]);
        let args = |log| ResidentArgs {
            table: &table,
            log,
            layer: 0,
            entry: token,
        };
        let want = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
        g.engine
            .moe_block_forward_resident(&g.ctx, &block.args(), &x, &want, &args(&whole))
            .unwrap();
        let got = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
        let args = args(&halves);
        let routed = g
            .engine
            .moe_block_route_resident(&g.ctx, &block.args(), &x, &args)
            .unwrap();
        // The routes are there before the experts are recorded.
        g.ctx.flush();
        let early = halves.start_read(&g.ctx, token..token + 1, &[]).unwrap();
        let (early, _) = early.finish(&g.ctx).unwrap();
        g.engine
            .moe_block_run_routed(&g.ctx, &block.args(), &x, &got, &args, &routed)
            .unwrap();
        let (want, got) = (read(g, &want), read(g, &got));
        assert!(want.iter().any(|&v| v != 0.0));
        assert_eq!(same_bits(&got, &want), 0, "token {token}");
        let (all, _) = whole.read_with(&g.ctx, token + 1, &[]).unwrap();
        assert_eq!(early[0], all[token], "token {token}");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_readback_of_some_entries_has_the_values_of_the_whole_one() {
    let (_lock, g) = gpu();
    let (hidden, n, top_k, layers) = (256, 32, 3, 5);
    let mut rng = Rng(77);
    let block = Block::random(g, &mut rng, hidden, 128, n, n, n, top_k, 64);
    let mut table = ResidentTable::new(&g.ctx, layers, n, n).unwrap();
    let log = RouteLog::new(&g.ctx, layers, top_k).unwrap();
    for layer in 0..layers {
        let held = rng.shuffled(n)[..top_k + layer].to_vec();
        table.write(&g.ctx, &block.changes(layer, &held)).unwrap();
    }
    let route = |layer: usize, x: &UnifiedTensor| {
        let args = ResidentArgs {
            table: &table,
            log: &log,
            layer,
            entry: layer,
        };
        let out = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
        g.engine
            .moe_block_forward_resident(&g.ctx, &block.args(), x, &out, &args)
            .unwrap();
        out
    };
    let xs: Vec<UnifiedTensor> = (0..layers)
        .map(|_| UnifiedTensor::new(&g.ctx, &rng.vec(hidden, 2.0), &[1, hidden]))
        .collect();
    let first = route(0, &xs[0]);
    route(1, &xs[1]);
    let start = |entries, others: &[&UnifiedTensor]| log.start_read(&g.ctx, entries, others);
    let head = start(0..2, &[&first]).unwrap();
    route(2, &xs[2]);
    // Entry 3 has not routed when this copy runs.
    let early = start(2..4, &[]).unwrap();
    route(3, &xs[3]);
    route(4, &xs[4]);
    let tail = start(2..5, &[]).unwrap();

    let (whole, _) = log.read_with(&g.ctx, layers, &[]).unwrap();
    let (tail, none) = tail.finish(&g.ctx).unwrap();
    assert!(none.is_empty());
    assert_eq!(tail, whole[2..]);
    assert!(head.is_ready(&g.ctx).unwrap());
    let (head, values) = head.finish(&g.ctx).unwrap();
    assert_eq!(head, whole[..2]);
    assert_eq!(same_bits(&values, &read(g, &first)), 0);
    let error = early.finish(&g.ctx).unwrap_err();
    assert!(error.contains("entry 3"), "{error}");
    assert!(start(2..6, &[]).is_err());
    assert!(start(2..2, &[]).is_err());
}

/// A store that routes on the host and leaves out the wanted experts that are
/// not `held`.
struct Held<'a> {
    held: &'a [u32],
    /// The slot of each expert.
    at: &'a [u32],
}

impl ExpertStore for Held<'_> {
    fn route(
        &mut self,
        logits: &[f32],
        top_k: usize,
        _norm_topk_prob: bool,
        _skip_beta: f32,
    ) -> Result<MoeRouting, String> {
        let (_, mut run) = route_ref(logits, top_k, |e| self.held.contains(&e));
        run.retain(|(e, _)| self.held.contains(e));
        if run.is_empty() {
            // The block needs one expert: this one adds nothing.
            run.push((0, 0.0));
        }
        let (experts, weights) = run.into_iter().unzip();
        Ok(MoeRouting { experts, weights })
    }

    fn place(&mut self, experts: &[u32]) -> Result<PlacedExperts, String> {
        Ok(PlacedExperts {
            slots: experts.iter().map(|&e| self.at[e as usize]).collect(),
            loading: vec![false; experts.len()],
        })
    }

    fn load(&mut self, _ctx: &WgpuContext) -> Result<(), String> {
        Ok(())
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_block_with_missing_experts_has_the_bits_of_the_experts_the_host_picks() {
    let (_lock, g) = gpu();
    let n = 32;
    // The last shape has kernels with the shared expert beside the others.
    for (hidden, inter, group, top_k) in [
        (256, 128, 64, 8),
        (256, 128, 0, 8),
        (256, 128, 64, 3),
        (256, 128, 0, 3),
        (2048, 512, 64, 8),
    ] {
        let mut rng = Rng(400 + group as u64 + top_k as u64);
        let block = Block::random(g, &mut rng, hidden, inter, n, n, n, top_k, group);
        let (mut missing, mut short, mut none) = (0, 0, 0);
        for token in 0..60 {
            // Every eighth token has fewer experts in slots than it wants.
            let count = if token % 24 == 23 {
                0
            } else if token % 8 == 7 {
                1 + rng.below(top_k - 1)
            } else {
                top_k + rng.below(n - top_k)
            };
            let held = rng.shuffled(n)[..count].to_vec();
            let mut table = ResidentTable::new(&g.ctx, 2, n, n).unwrap();
            table.write(&g.ctx, &block.changes(1, &held)).unwrap();

            let x = UnifiedTensor::new(&g.ctx, &rng.vec(hidden, 2.0), &[1, hidden]);
            let want = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
            let mut store = Held {
                held: &held,
                at: &block.at,
            };
            let run = g
                .engine
                .moe_block_forward_streamed(&g.ctx, &block.args(), &x, &want, &mut store)
                .unwrap();
            let run = run[0].weights.iter().filter(|&&w| w > 0.0).count();
            missing += top_k - run;
            short += usize::from(run < top_k);
            none += usize::from(run == 0);
            let want = read(g, &want);

            let log = RouteLog::new(&g.ctx, 2, top_k).unwrap();
            let args = ResidentArgs {
                table: &table,
                log: &log,
                layer: 1,
                entry: 1,
            };
            let got = UnifiedTensor::zeros(&g.ctx, &[1, hidden]);
            g.engine
                .moe_block_forward_resident(&g.ctx, &block.args(), &x, &got, &args)
                .unwrap();
            assert_eq!(
                same_bits(&read(g, &got), &want),
                0,
                "group {group} top {top_k} token {token} with {count} in slots"
            );
        }
        eprintln!(
            "partial table, hidden {hidden}, group {group}, top {top_k}: 60 tokens with the same bits, {missing} wanted experts missing, {short} tokens that run fewer than {top_k}, {none} that run none"
        );
        assert!(missing > 10 && short > 0 && none > 1);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn layers_recorded_before_a_table_change_route_with_the_old_table() {
    let (_lock, g) = gpu();
    let mut table = ResidentTable::new(&g.ctx, 1, 4, 4).unwrap();
    let change = |expert, slot| TableChange {
        layer: 0,
        expert,
        slot,
    };
    table
        .write(&g.ctx, &[change(0, Some(3)), change(1, Some(2))])
        .unwrap();
    let log = RouteLog::new(&g.ctx, 1, 1).unwrap();
    let logits = UnifiedTensor::new(&g.ctx, &[2.0, 1.0, 3.0, 0.0], &[1, 4]);
    let route = |table: &ResidentTable| {
        let args = ResidentArgs {
            table,
            log: &log,
            layer: 0,
            entry: 0,
        };
        g.engine
            .moe_route_resident(&g.ctx, &logits, 0, &args)
            .unwrap()
    };
    let before = route(&table);
    // Expert 2 takes the slot of expert 0.
    table
        .write(&g.ctx, &[change(0, None), change(2, Some(3))])
        .unwrap();
    let swapped = route(&table);
    table.write(&g.ctx, &[change(2, None)]).unwrap();
    let after = route(&table);
    let slot = |p: &ferrotensor_backend::ResidentPicks| read(g, &p.ids)[0].to_bits();
    assert_eq!(
        (slot(&before), slot(&swapped), slot(&after)),
        (u32::MAX, 3, u32::MAX)
    );
    let (wanted, _) = log.read_with(&g.ctx, 1, &[&logits]).unwrap();
    assert_eq!(wanted[0].experts, [2]);
}

#[test]
#[ignore = "needs a GPU"]
fn logits_without_an_order_are_an_error_of_the_layer() {
    let (_lock, g) = gpu();
    let mut table = ResidentTable::new(&g.ctx, 1, 3, 3).unwrap();
    let held: Vec<TableChange> = (0..2)
        .map(|expert| TableChange {
            layer: 0,
            expert,
            slot: Some(expert),
        })
        .collect();
    table.write(&g.ctx, &held).unwrap();
    let inf = f32::INFINITY;
    for (row, fine) in [
        ([1.0, 2.0, 3.0], true),
        ([1.0, -inf, 3.0], true),
        ([1.0, 2.0, -inf], true),
        ([1.0, f32::NAN, 3.0], false),
        ([1.0, 2.0, f32::NAN], false),
        ([1.0, 2.0, inf], false),
        ([-inf, -inf, 1.0], true),
        ([-inf, -inf, -inf], false),
    ] {
        let log = RouteLog::new(&g.ctx, 1, 2).unwrap();
        let logits = UnifiedTensor::new(&g.ctx, &row, &[1, 3]);
        let args = ResidentArgs {
            table: &table,
            log: &log,
            layer: 0,
            entry: 0,
        };
        let picks = g
            .engine
            .moe_route_resident(&g.ctx, &logits, 0, &args)
            .unwrap();
        let wt = read(g, &picks.weights);
        let read_log = log.read_with(&g.ctx, 1, &[&logits]);
        assert_eq!(read_log.is_ok(), fine, "{row:?}");
        if let Ok((wanted, _)) = read_log {
            assert_eq!(wanted[0], moe_route(&row, 2, true).unwrap(), "{row:?}");
            assert!(wt.iter().all(|v| v.is_finite()), "{row:?}: {wt:?}");
        } else {
            assert!(
                wt.iter().all(|v| v.is_nan()),
                "unordered route must write NaN to rr_wt for {row:?}, got {wt:?}"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn the_calls_refuse_what_they_cannot_run() {
    let (_lock, g) = gpu();
    let ctx = &g.ctx;
    assert!(ResidentTable::new(ctx, 1, 257, 4).is_err());
    assert!(ResidentTable::new(ctx, 0, 4, 4).is_err());
    assert!(RouteLog::new(ctx, 1, RESIDENT_TOP_K_MAX + 1).is_err());
    assert!(RouteLog::new(ctx, 1, 0).is_err());

    let mut rng = Rng(5);
    let (hidden, n) = (128, 8);
    let block = Block::random(g, &mut rng, hidden, 16, n, n, n, 2, 0);
    let mut table = ResidentTable::new(ctx, 2, n, n).unwrap();
    table.write(ctx, &block.changes(0, &[0, 1, 2])).unwrap();
    let change = |layer, expert, slot| TableChange {
        layer,
        expert,
        slot,
    };
    let (first, second) = (Some(block.at[0]), Some(block.at[1]));
    let two = RouteLog::new(ctx, 2, 2).unwrap();
    let mut logits = vec![0.0; n];
    (logits[0], logits[1]) = (2.0, 1.0);
    let logits = UnifiedTensor::new(ctx, &logits, &[1, n]);
    for (bad, why) in [
        (change(2, 0, Some(0)), "layer"),
        (change(0, 8, Some(0)), "expert"),
        (change(0, 0, Some(8)), "slot"),
        (change(0, 5, first), "slot of another expert"),
    ] {
        // A change that is fine goes with it, and must not be applied.
        let changes = [change(0, 1, None), bad];
        assert!(table.write(ctx, &changes).is_err(), "{why}");
        let args = ResidentArgs {
            table: &table,
            log: &two,
            layer: 0,
            entry: 0,
        };
        let picks = g.engine.moe_route_resident(ctx, &logits, 0, &args).unwrap();
        let slots = read(g, &picks.ids);
        let slots = [Some(slots[0].to_bits()), Some(slots[1].to_bits())];
        assert_eq!(slots, [first, second], "{why}");
    }

    let log = RouteLog::new(ctx, 2, 2).unwrap();
    let x = UnifiedTensor::zeros(ctx, &[1, hidden]);
    let out = UnifiedTensor::zeros(ctx, &[1, hidden]);
    let args = ResidentArgs {
        table: &table,
        log: &log,
        layer: 0,
        entry: 0,
    };
    let run = |block: &MoeBlock<'_>, x: &UnifiedTensor, args: &ResidentArgs<'_>| {
        g.engine
            .moe_block_forward_resident(ctx, block, x, &out, args)
    };
    let good = block.args();
    run(&good, &x, &args).unwrap();
    // A layer without experts in slots runs, the others do not exist.
    run(&good, &x, &ResidentArgs { layer: 1, ..args }).unwrap();
    assert!(run(&good, &x, &ResidentArgs { entry: 2, ..args }).is_err());
    assert!(run(&good, &x, &ResidentArgs { layer: 2, ..args }).is_err());
    let two = UnifiedTensor::zeros(ctx, &[2, hidden]);
    assert!(run(&good, &two, &args).is_err());
    let other = MoeBlock { top_k: 3, ..good };
    assert!(run(&other, &x, &args).is_err());
    let good = block.args();
    let other = MoeBlock {
        skip_beta: 0.1,
        ..good
    };
    assert!(run(&other, &x, &args).is_err());
    let good = block.args();
    let other = MoeBlock {
        norm_topk_prob: false,
        ..good
    };
    assert!(run(&other, &x, &args).is_err());
    let large = ResidentTable::new(ctx, 2, n, n + 1).unwrap();
    let good = block.args();
    assert!(run(
        &good,
        &x,
        &ResidentArgs {
            table: &large,
            ..args
        }
    )
    .is_err());
}

#[test]
#[ignore = "needs a GPU"]
fn resident_router_ranks_raw_logits_for_close_values() {
    let (_lock, g) = gpu();
    let ctx = &g.ctx;
    let tiny_pos = 2.0f32.powi(-26);
    assert_eq!(1.0f32 - tiny_pos, 1.0f32);
    let logits_vec = [1.0f32, 0.0, tiny_pos];
    let host = ferrotensor_backend::moe_route(&logits_vec, 2, true).unwrap();
    assert_eq!(host.experts, vec![0, 2]);
    let mut table = ResidentTable::new(ctx, 1, 3, 3).unwrap();
    let changes: Vec<TableChange> = (0..3u32)
        .map(|e| TableChange {
            layer: 0,
            expert: e,
            slot: Some(e),
        })
        .collect();
    table.write(ctx, &changes).unwrap();
    let log = RouteLog::new(ctx, 1, 2).unwrap();
    let logits = UnifiedTensor::new(ctx, &logits_vec, &[1, 3]);
    let args = ResidentArgs {
        table: &table,
        log: &log,
        layer: 0,
        entry: 0,
    };
    let picks = g.engine.moe_route_resident(ctx, &logits, 0, &args).unwrap();
    let ids = read(g, &picks.ids);
    assert_eq!([ids[0].to_bits(), ids[1].to_bits()], [0, 2]);
    let (got_log, _) = log.read_with(ctx, 1, &[]).unwrap();
    assert_eq!(got_log[0].experts, host.experts);
}

#[test]
#[ignore = "needs a GPU"]
fn resident_router_writes_nan_weights_on_unordered_logits() {
    let (_lock, g) = gpu();
    let ctx = &g.ctx;
    // Test both a populated resident table and an empty one (all slots RR_NONE)
    // so an invalid route writes canonical NaN (0x7fc00000) to every rr_wt lane
    // regardless of slot residency.
    let mut populated = ResidentTable::new(ctx, 1, 4, 4).unwrap();
    let changes: Vec<TableChange> = (0..4u32)
        .map(|e| TableChange {
            layer: 0,
            expert: e,
            slot: Some(e),
        })
        .collect();
    populated.write(ctx, &changes).unwrap();
    let empty = ResidentTable::new(ctx, 1, 4, 4).unwrap();

    let bad_rows = [
        ("pos_qnan", [1.0, f32::from_bits(0x7fc0_0000), 2.0, 0.5]),
        ("neg_qnan", [1.0, 2.0, f32::from_bits(0xffc0_0000), 0.5]),
        ("pos_inf", [1.0, f32::INFINITY, 2.0, 0.5]),
        (
            "all_neg_inf",
            [
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
            ],
        ),
    ];
    for (table_name, table) in [("populated", &populated), ("empty", &empty)] {
        for (case, row) in bad_rows {
            let log = RouteLog::new(ctx, 1, 3).unwrap();
            let logits = UnifiedTensor::new(ctx, &row, &[1, 4]);
            let args = ResidentArgs {
                table,
                log: &log,
                layer: 0,
                entry: 0,
            };
            let picks = g.engine.moe_route_resident(ctx, &logits, 0, &args).unwrap();
            let weights = read(g, &picks.weights);
            assert_eq!(weights.len(), 3, "{table_name}/{case}");
            for (lane, w) in weights.iter().enumerate() {
                assert_eq!(
                    w.to_bits(),
                    0x7fc0_0000,
                    "{table_name}/{case} lane {lane}: expected canonical NaN in rr_wt, got {w:?} ({:#010x})",
                    w.to_bits()
                );
            }
            assert!(
                log.read_with(ctx, 1, &[]).is_err(),
                "{table_name}/{case}: RouteLog must report unordered route error"
            );
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn resident_block_refuses_x_aliasing_out() {
    let (_lock, g) = gpu();
    let ctx = &g.ctx;
    let mut rng = Rng(901);
    let (hidden, n, top_k) = (128, 8, 2);
    let block = Block::random(g, &mut rng, hidden, 32, n, n, n, top_k, 0);
    let mut table = ResidentTable::new(ctx, 1, n, n).unwrap();
    table.write(ctx, &block.changes(0, &[0, 1, 2, 3])).unwrap();
    let log = RouteLog::new(ctx, 1, top_k).unwrap();
    let args = ResidentArgs {
        table: &table,
        log: &log,
        layer: 0,
        entry: 0,
    };
    let x = UnifiedTensor::new(ctx, &rng.vec(hidden, 1.0), &[1, hidden]);
    let x_reshaped = x.reshaped(&[hidden]);
    let good = block.args();

    // Direct and reshaped aliases must fail before routing writes the log.
    for out in [&x, &x_reshaped] {
        let err = g
            .engine
            .moe_block_forward_resident(ctx, &good, &x, out, &args)
            .unwrap_err();
        assert!(err.contains("alias"), "unexpected error: {err}");
    }
    assert!(
        log.read_with(ctx, 1, &[]).is_err(),
        "failed aliased moe_block_forward_resident must not record routing into log"
    );

    // The split execution half must also refuse aliasing x and out.
    let routed = g
        .engine
        .moe_block_route_resident(ctx, &good, &x, &args)
        .unwrap();
    for out in [&x, &x_reshaped] {
        let err = g
            .engine
            .moe_block_run_routed(ctx, &good, &x, out, &args, &routed)
            .unwrap_err();
        assert!(err.contains("alias"), "unexpected error: {err}");
    }
}
