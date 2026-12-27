//! Training with int8 weights ([`Int8Weights`]): the forward pass and the
//! straight-through backward of a small model, against an f64 computation on
//! the host from the copies the GPU drew.
//!
//! These need a GPU, so they are `#[ignore]`d by default:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test gpu_int8 -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic, clippy::arc_with_non_send_sync)]

use std::sync::{Arc, OnceLock};

use ferrotensor_autograd::{AdamW, Int8Weights, Optimizer, Tensor};
use ferrotensor_backend::{ComputeEngine, Q8Train, UnifiedTensor, WgpuContext};

/// Rows of the input, its width, the two hidden widths, the rows of the table
/// read transposed and the width of the frozen output matrix. `K` is not a
/// multiple of the 32-element block.
const M: usize = 6;
const K: usize = 40;
const H: usize = 48;
const L: usize = 33;
const V: usize = 17;
const F: usize = 5;

/// One device for every test: creating several is unreliable on some drivers.
fn gpu() -> &'static (Arc<WgpuContext>, ComputeEngine) {
    static GPU: OnceLock<(Arc<WgpuContext>, ComputeEngine)> = OnceLock::new();
    GPU.get_or_init(|| {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        (ctx, engine)
    })
}

/// `n` values in `(-1, 1)` whose magnitude changes from block to block, so a
/// product with the wrong block scale is far off.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|i| {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let u = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32 / (1u64 << 24) as f32;
            let size = if (i / 32) % 3 == 0 { 1.0 } else { 0.2 };
            (u * 2.0 - 1.0) * size
        })
        .collect()
}

fn host(t: &UnifiedTensor) -> Vec<f32> {
    let (ctx, _) = gpu();
    pollster::block_on(t.to_vec(ctx)).expect("GPU readback")
}

fn widen(values: &[f32]) -> Vec<f64> {
    values.iter().map(|&v| f64::from(v)).collect()
}

fn grad(t: &Tensor) -> Vec<f32> {
    host(t.grad.borrow().as_ref().expect("a gradient"))
}

/// `a @ b` in f64 for row-major `a` `[m, k]` and `b` `[k, n]`.
fn mm(a: &[f64], b: &[f64], (m, k, n): (usize, usize, usize)) -> Vec<f64> {
    assert_eq!((a.len(), b.len()), (m * k, k * n));
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for p in 0..k {
            for j in 0..n {
                out[i * n + j] += a[i * k + p] * b[p * n + j];
            }
        }
    }
    out
}

fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| a[r * cols + c]))
        .collect()
}

/// `y = silu(x @ W1) @ W2 @ E^T @ F`: two weights read as `x @ W`, one read
/// transposed, and a frozen one.
struct Net {
    x: Tensor,
    w1: Tensor,
    w2: Tensor,
    e: Tensor,
    f: Tensor,
}

impl Net {
    fn new() -> Self {
        let (ctx, _) = gpu();
        let tensor = |seed: u64, shape: &[usize]| {
            let data = values(shape.iter().product(), seed);
            Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, &data, shape))
        };
        let f = UnifiedTensor::new(ctx, &values(V * F, 5), &[V, F]);
        Self {
            x: tensor(1, &[M, K]),
            w1: tensor(2, &[K, H]),
            w2: tensor(3, &[H, L]),
            e: tensor(4, &[V, L]),
            f: Tensor::frozen(ctx.clone(), f),
        }
    }

    fn weights(&self) -> [Tensor; 4] {
        [
            self.w1.clone(),
            self.w2.clone(),
            self.e.clone(),
            self.f.clone(),
        ]
    }

    fn forward(&self) -> Tensor {
        let (_, engine) = gpu();
        let h = Tensor::silu(&Tensor::matmul(&self.x, &self.w1, engine), engine);
        let y = Tensor::matmul(&h, &self.w2, engine);
        let y = Tensor::matmul_bt(&y, &self.e, engine);
        Tensor::matmul(&y, &self.f, engine)
    }
}

/// The output and the gradients of [`Net`] in f64, for backward from `seed`.
struct Reference {
    y: Vec<f64>,
    x: Vec<f64>,
    w1: Vec<f64>,
    w2: Vec<f64>,
    e: Vec<f64>,
}

impl Reference {
    /// The backward uses the very weights of the forward: with the copies'
    /// values for `w1`, `w2` and `e` this is the straight-through rule.
    fn new(x: &[f64], w1: &[f64], w2: &[f64], e: &[f64], f: &[f64], seed: &[f64]) -> Self {
        let sigmoid = |v: f64| 1.0 / (1.0 + (-v).exp());
        let y1 = mm(x, w1, (M, K, H));
        let h: Vec<f64> = y1.iter().map(|&v| v * sigmoid(v)).collect();
        let y2 = mm(&h, w2, (M, H, L));
        let y3 = mm(&y2, &transpose(e, V, L), (M, L, V));
        let y = mm(&y3, f, (M, V, F));

        let dy3 = mm(seed, &transpose(f, V, F), (M, F, V));
        let de = mm(&transpose(&dy3, M, V), &y2, (V, M, L));
        let dy2 = mm(&dy3, e, (M, V, L));
        let dw2 = mm(&transpose(&h, M, H), &dy2, (H, M, L));
        let dh = mm(&dy2, &transpose(w2, H, L), (M, L, H));
        let dy1: Vec<f64> = dh
            .iter()
            .zip(&y1)
            .map(|(g, &v)| g * sigmoid(v) * (1.0 + v * (1.0 - sigmoid(v))))
            .collect();
        let dw1 = mm(&transpose(x, M, K), &dy1, (K, M, H));
        let dx = mm(&dy1, &transpose(w1, K, H), (M, H, K));
        Self {
            y,
            x: dx,
            w1: dw1,
            w2: dw2,
            e: de,
        }
    }
}

/// The largest gap to `want`, as a fraction of the largest value of `want`.
fn gap(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let largest = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    assert!(largest > 0.0, "the reference is all zero");
    got.iter()
        .zip(want)
        .map(|(&g, &w)| (f64::from(g) - w).abs())
        .fold(0.0, f64::max)
        / largest
}

/// The values the copy of `weight` stands for, in the layout of `weight`.
fn dequantized(int8: &Int8Weights, weight: &Tensor) -> Vec<f32> {
    let (ctx, engine) = gpu();
    let (codes, order) = int8.copy_of(weight).expect("a copy");
    let out = UnifiedTensor::empty(ctx, &weight.data.shape);
    Q8Train::new(ctx, engine)
        .expect("kernels")
        .dequantize(ctx, engine, &codes, &out, order)
        .expect("dequantize");
    host(&out)
}

/// The output, every gradient of a trained weight and the input gradient of
/// a model that reads int8 copies equal the f64 model that holds the copies'
/// values, with the weight gradients taken at those values (straight
/// through). The frozen matrix is read as it is.
#[test]
#[ignore = "needs a GPU"]
fn int8_forward_and_straight_through_backward_match_f64() {
    let (ctx, engine) = gpu();
    let net = Net::new();
    let int8 = Int8Weights::new(ctx, engine, 11).expect("kernels");
    let seed = values(M * F, 9);

    let y = {
        let _scope = int8.enter(ctx, engine, &net.weights(), 3).expect("enter");
        let y = net.forward();
        y.accumulate_grad(engine, &UnifiedTensor::new(ctx, &seed, &[M, F]));
        y.backward(engine);
        y
    };
    assert_eq!(int8.take_error(), None);
    // The three trained matrices, and not the frozen one.
    assert_eq!(int8.report().tensors, 3);
    assert!(int8.copy_of(&net.f).is_none());

    let x = widen(&host(&net.x.data));
    let f = widen(&host(&net.f.data));
    let seed = widen(&seed);
    let int8_values = [&net.w1, &net.w2, &net.e].map(|w| widen(&dequantized(&int8, w)));
    let [w1, w2, e] = &int8_values;
    let want = Reference::new(&x, w1, w2, e, &f, &seed);

    // Cooperative matmul (Vulkan NVIDIA) stages the f32 products in f16.
    let tolerance = if engine.coop_matmul_active() {
        5e-3
    } else {
        2e-5
    };
    for (name, got, want) in [
        ("output", host(&y.data), &want.y),
        ("input grad", grad(&net.x), &want.x),
        ("w1 grad", grad(&net.w1), &want.w1),
        ("w2 grad", grad(&net.w2), &want.w2),
        ("transposed weight grad", grad(&net.e), &want.e),
    ] {
        let off = gap(&got, want);
        assert!(off <= tolerance, "{name} is off by {off:e}");
    }

    // The control: the f32 weights give something else by far more than the
    // tolerance, so the copies were what was read.
    let f32_values = [&net.w1, &net.w2, &net.e].map(|w| widen(&host(&w.data)));
    let [w1, w2, e] = &f32_values;
    let plain = Reference::new(&x, w1, w2, e, &f, &seed);
    for (name, got, other) in [
        ("output", host(&y.data), &plain.y),
        ("input grad", grad(&net.x), &plain.x),
    ] {
        let off = gap(&got, other);
        assert!(off > 1e-4, "{name} equals the f32 model's (gap {off:e})");
    }
}

/// The rounding is fixed by the seed, the step and the weight: a step draws
/// new copies, and coming back to a step, or starting at it as a resumed run
/// does, draws the same ones.
#[test]
#[ignore = "needs a GPU"]
fn copies_repeat_for_a_seed_and_step_and_change_with_either() {
    let (ctx, engine) = gpu();
    let net = Net::new();
    let drawn = |int8: &Arc<Int8Weights>, step: u64| -> Vec<f32> {
        let _scope = int8
            .enter(ctx, engine, &net.weights(), step)
            .expect("enter");
        let _ = net.forward();
        [&net.w1, &net.w2, &net.e]
            .iter()
            .flat_map(|w| dequantized(int8, w))
            .collect()
    };
    let run = Int8Weights::new(ctx, engine, 11).expect("kernels");
    let first = drawn(&run, 0);
    let second = drawn(&run, 1);
    assert_ne!(first, second, "step 1 draws new roundings");
    assert_eq!(drawn(&run, 0), first, "step 0 again");

    let resumed = Int8Weights::new(ctx, engine, 11).expect("kernels");
    assert_eq!(drawn(&resumed, 1), second, "a run that starts at step 1");
    let other = Int8Weights::new(ctx, engine, 12).expect("kernels");
    assert_ne!(drawn(&other, 0), first, "another seed");
}

/// Rounding to nearest reads the masters as they are then, whatever the seed
/// and however often; the next step's scope reads that step's copies again,
/// also when the step number is the one before.
#[test]
#[ignore = "needs a GPU"]
fn nearest_copies_follow_the_masters_and_leave_the_steps_alone() {
    let (ctx, engine) = gpu();
    let net = Net::new();
    let trained = [&net.w1, &net.w2, &net.e];
    let drawn = |int8: &Arc<Int8Weights>, step: Option<u64>| -> Vec<f32> {
        let weights = net.weights();
        let _scope = match step {
            Some(step) => int8.enter(ctx, engine, &weights, step),
            None => int8.enter_nearest(ctx, engine, &weights),
        }
        .expect("enter");
        let _ = net.forward();
        trained.iter().flat_map(|w| dequantized(int8, w)).collect()
    };
    let run = Int8Weights::new(ctx, engine, 11).expect("kernels");
    let step = drawn(&run, Some(0));
    let nearest = drawn(&run, None);
    assert_ne!(nearest, step, "to nearest is not the step's rounding");
    assert_eq!(drawn(&run, Some(0)), step, "step 0 again");

    // Another seed, and no step before it: the same copies.
    let other = Int8Weights::new(ctx, engine, 12).expect("kernels");
    assert_eq!(drawn(&other, None), nearest, "the seed plays no part");
    assert_ne!(drawn(&other, Some(0)), step, "another seed's step");

    // The masters move between two nearest roundings, with no step between;
    // the second one follows them.
    assert_eq!(drawn(&run, None), nearest, "to nearest again");
    let halved: Vec<u8> = host(&net.w1.data)
        .iter()
        .flat_map(|v| (v * 0.5).to_le_bytes())
        .collect();
    net.w1.data.write_data(ctx, &halved);
    let after = drawn(&run, None);
    let w1 = K * H;
    assert_ne!(after[..w1], nearest[..w1], "w1 was rounded again");
    assert_eq!(after[w1..], nearest[w1..], "the others did not move");
    assert_eq!(run.take_error(), None);
}

/// Only the matrices named at `enter` are read as int8, and only while the
/// scope lives.
#[test]
#[ignore = "needs a GPU"]
fn other_weights_and_products_outside_the_scope_read_f32() {
    let (ctx, engine) = gpu();
    let net = Net::new();
    let product = |w: &Tensor, x: &Tensor| host(&Tensor::matmul(x, w, engine).data);
    let h = Tensor::new(
        ctx.clone(),
        UnifiedTensor::new(ctx, &values(M * H, 8), &[M, H]),
    );
    let first = product(&net.w1, &net.x);
    let second = product(&net.w2, &h);

    let int8 = Int8Weights::new(ctx, engine, 11).expect("kernels");
    {
        let _scope = int8
            .enter(ctx, engine, std::slice::from_ref(&net.w1), 0)
            .expect("enter");
        assert_ne!(product(&net.w1, &net.x), first, "w1 is read as int8");
        assert_eq!(product(&net.w2, &h), second, "w2 was not named");
    }
    assert_eq!(product(&net.w1, &net.x), first, "the scope is gone");
    assert_eq!(int8.report().tensors, 1);
}

/// A fused AdamW step writes the next step's copy from the updated master in
/// the same dispatch, and the next step reads it without drawing again. A
/// master written after a step is drawn again once the copies are
/// invalidated.
#[test]
#[ignore = "needs a GPU"]
fn a_fused_step_prepares_the_copy_the_next_step_reads() {
    let (ctx, engine) = gpu();
    let net = Net::new();
    let trained = [net.w1.clone(), net.w2.clone(), net.e.clone()];
    let seed = UnifiedTensor::new(ctx, &values(M * F, 9), &[M, F]);
    let run = Int8Weights::new(ctx, engine, 11).expect("kernels");
    let mut adam = AdamW::new(Arc::new(ComputeEngine::new(ctx)), 0.05);
    let read = |int8: &Int8Weights| -> Vec<f32> {
        trained.iter().flat_map(|w| dequantized(int8, w)).collect()
    };
    let drawn_fresh = |step: u64| -> Vec<f32> {
        let fresh = Int8Weights::new(ctx, engine, 11).expect("kernels");
        let _scope = fresh
            .enter_training(ctx, engine, &net.weights(), step, false)
            .expect("enter");
        let _ = net.forward();
        read(&fresh)
    };
    let mut step_of = |step: u64| {
        for w in &trained {
            w.zero_grad();
        }
        let _scope = run
            .enter_training(ctx, engine, &net.weights(), step, false)
            .expect("enter");
        let y = net.forward();
        y.accumulate_grad(engine, &seed);
        y.backward(engine);
        adam.try_step_int8(&trained, &run, 1.0, engine)
            .expect("step");
    };

    step_of(0);
    {
        let _scope = run
            .enter_training(ctx, engine, &net.weights(), 1, false)
            .expect("enter");
        assert_eq!(
            read(&run),
            drawn_fresh(1),
            "step 1 reads the updated masters"
        );
    }

    step_of(1);
    let halved: Vec<u8> = host(&net.w1.data)
        .iter()
        .flat_map(|v| (v * 0.5).to_le_bytes())
        .collect();
    net.w1.data.write_data(ctx, &halved);
    run.invalidate_copies();
    let _scope = run
        .enter_training(ctx, engine, &net.weights(), 2, false)
        .expect("enter");
    assert_eq!(
        read(&run),
        drawn_fresh(2),
        "a written master is drawn again"
    );
    assert_eq!(run.take_error(), None);
}
