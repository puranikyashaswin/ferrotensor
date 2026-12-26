//! The lifetime recorder over whole training steps: forward, backward and
//! AdamW. Recording must change nothing, and the log must add up to what the
//! tracker measured on the same step.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test lifetimes -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::arc_with_non_send_sync)]

use std::sync::{Arc, OnceLock};

use ferrotensor_autograd::{checkpoint_with_params, AdamW, Tensor};
use ferrotensor_backend::memory::{LifetimeLog, Position};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

const T: usize = 37;
const K: usize = 24;

struct Gpu(Arc<WgpuContext>, Arc<ComputeEngine>);

/// One device for every run: creating several is unreliable on some drivers.
fn gpu() -> &'static Gpu {
    static GPU: OnceLock<Gpu> = OnceLock::new();
    GPU.get_or_init(|| {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = Arc::new(ComputeEngine::new(&ctx));
        Gpu(ctx, engine)
    })
}

fn leaf(shape: &[usize], seed: f32) -> Tensor {
    let Gpu(ctx, _) = gpu();
    let n = shape.iter().product::<usize>();
    let data: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37 + seed).sin()).collect();
    Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, &data, shape))
}

/// Two blocks, the second checkpointed, and the optimizer of their weights.
struct Model {
    weights: Vec<Tensor>,
    optimizer: AdamW,
}

fn block(x: &Tensor, norm: &Tensor, w: &Tensor) -> Tensor {
    let Gpu(_, engine) = gpu();
    let h = Tensor::rms_norm(x, norm, 1e-5, engine);
    let h = Tensor::silu(&Tensor::matmul(&h, w, engine), engine);
    Tensor::add(x, &h, engine)
}

impl Model {
    fn new() -> Self {
        let weights = vec![
            leaf(&[K], 0.3),
            leaf(&[K, K], 0.7),
            leaf(&[K], 1.1),
            leaf(&[K, K], 1.9),
        ];
        Self {
            weights,
            optimizer: AdamW::new(gpu().1.clone(), 1e-3),
        }
    }

    fn step(&mut self) {
        let Gpu(_, engine) = gpu();
        let w = &self.weights;
        let h = block(&leaf(&[T, K], 0.1), &w[0], &w[1]);
        let captured = [w[2].clone(), w[3].clone()];
        let y = checkpoint_with_params(
            vec![h],
            &w[2..],
            move |i, _| vec![block(&i[0], &captured[0], &captured[1])],
            engine,
        );
        y[0].backward(engine);
        drop(y);
        self.optimizer.step(&self.weights);
        for t in &self.weights {
            t.zero_grad();
        }
    }
}

/// The highest and the last sum of served bytes, from `live` at the start.
fn replay(log: &LifetimeLog, mut live: u64) -> (u64, u64) {
    let mut events: Vec<(Position, bool, u64)> = Vec::new();
    for b in &log.buffers {
        events.extend(b.birth.map(|at| (at, true, b.served_bytes)));
        events.extend(b.death.map(|at| (at, false, b.served_bytes)));
    }
    events.sort_unstable_by_key(|e| e.0.event);
    let places: Vec<u64> = events.iter().map(|e| e.0.event).collect();
    let all: Vec<u64> = (0..events.len() as u64).collect();
    assert_eq!(places, all, "one birth or death per place, none missing");
    assert!(events.is_sorted_by_key(|e| e.0.op), "ops only go up");
    let mut peak = live;
    for (_, born, bytes) in events {
        live = if born { live + bytes } else { live - bytes };
        peak = peak.max(live);
    }
    (peak, live)
}

#[test]
#[ignore = "needs a GPU"]
fn a_recorded_step_replays_to_the_tracked_peak() {
    let Gpu(ctx, _) = gpu();
    let mem = ctx.memory();
    let mut model = Model::new();
    // The first step makes the optimizer state, the second reuses the pool.
    for step in 0..2 {
        mem.reset_peak();
        let live = mem.live_bytes();
        let before = ctx.gpu_counters().dispatches;
        mem.record_lifetimes();
        model.step();
        // The last to be born, after every op of the step.
        drop(UnifiedTensor::empty(ctx, &[1]));
        let log = mem.take_lifetimes().expect("a recording");
        let kernels = ctx.gpu_counters().dispatches - before;
        let last = log.buffers.last().and_then(|b| b.birth).expect("a birth");
        // The input of each block is a leaf where its backward runs, and the
        // sum that ends the block copies the gradient of a leaf.
        let copies = 2;
        assert_eq!(last.op, kernels + copies, "step {step}");
        assert_eq!(
            replay(&log, live),
            (mem.peak_live_bytes(), mem.live_bytes()),
            "step {step}"
        );
        assert!(log.buffers.iter().any(|b| b.pooled));
        assert!(log.peak_requested_bytes > 0);
        // What the pool held includes what was asked of it at the peak.
        assert!(log.peak_requested_bytes + log.outlived_bytes <= log.peak_held_bytes);
        assert!(log.peak_held_bytes <= mem.peak_held_bytes());
        for b in &log.buffers {
            assert!(b.requested_bytes <= b.served_bytes, "{b:?}");
            assert!(b.birth.is_some() || b.death.is_some(), "{b:?}");
            assert!(b.birth < b.death || b.death.is_none(), "{b:?}");
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn recording_changes_no_pool_counter() {
    let Gpu(ctx, _) = gpu();
    let mem = ctx.memory();
    let mut model = Model::new();
    for _ in 0..3 {
        model.step();
    }
    ctx.synchronize();
    let mut run = |record: bool| {
        let (created, reused) = (ctx.pool.buffers_created(), ctx.pool.buffers_reused());
        mem.reset_peak();
        if record {
            mem.record_lifetimes();
        }
        model.step();
        assert_eq!(mem.take_lifetimes().is_some(), record);
        ctx.synchronize();
        [
            ctx.pool.buffers_created() - created,
            ctx.pool.buffers_reused() - reused,
            ctx.pool.pooled_bytes(),
            mem.peak_live_bytes(),
            mem.peak_held_bytes(),
            mem.live_bytes(),
        ]
    };
    let off = run(false);
    assert!(off[1] > 0, "the step uses the pool");
    assert_eq!(off, run(true), "recorded");
    assert_eq!(off, run(false), "after a recording");
}
