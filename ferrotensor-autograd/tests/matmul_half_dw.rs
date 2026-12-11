//! The weight gradient of `Tensor::matmul_half` (f16-mixed training) on the
//! cooperative kernel, and the f32 layer that keeps the f32 kernel.
//!
//! The two overflow tests also run on a device whose weight gradient is the f32 product (Metal, or
//! no cooperative matrices), and there they assert the f32 result.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test matmul_half_dw -- --ignored --test-threads=1
//! ```

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::arc_with_non_send_sync,
    clippy::let_and_return
)]

use std::sync::{Arc, OnceLock};

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

/// One device for every run: creating several is unreliable on some drivers.
fn gpu() -> &'static (Arc<WgpuContext>, ComputeEngine) {
    static GPU: OnceLock<(Arc<WgpuContext>, ComputeEngine)> = OnceLock::new();
    GPU.get_or_init(|| {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        (ctx, engine)
    })
}

/// `n` values `k / 8` with `k` in `-16..16`: exact in f16.
fn exact_values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + seed * 5) % 32) as f32 / 8.0 - 2.0)
        .collect()
}

fn to_host(t: &UnifiedTensor) -> Vec<f32> {
    let (ctx, _) = gpu();
    pollster::block_on(t.to_vec(ctx)).expect("GPU readback")
}

/// `x[M, K]^T @ dy[M, N]` in f64, as `[K, N]`.
fn reference_dw((m, k, n): (usize, usize, usize), dy: &[f32]) -> Vec<f64> {
    let x = exact_values(m * k, 1);
    let mut out = vec![0.0f64; k * n];
    for p in 0..k {
        for j in 0..n {
            out[p * n + j] = (0..m)
                .map(|i| f64::from(x[i * k + p]) * f64::from(dy[i * n + j]))
                .sum();
        }
    }
    out
}

/// Asserts that `got` is the f64 weight gradient of `dy` to f32 rounding.
fn assert_f32_dw((m, k, n): (usize, usize, usize), dy: &[f32], got: &[f32]) {
    let want = reference_dw((m, k, n), dy);
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (f64::from(g) - w).abs() <= 1e-6 * w.abs().max(1.0),
            "dW[{}, {}]: {g} vs {w}",
            i / n,
            i % n
        );
    }
}

/// Runs `y = x @ w` (f16 copy of `w` when `half`) and backward from `seed`;
/// returns `(dx, dw)` on the host.
fn run((m, k, n): (usize, usize, usize), half: bool, seed: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let (ctx, engine) = gpu();
    let x = Tensor::new(
        ctx.clone(),
        UnifiedTensor::new(ctx, &exact_values(m * k, 1), &[m, k]),
    );
    let w_host = exact_values(k * n, 2);
    let w = Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, &w_host, &[k, n]));
    let y = if half {
        let copy = UnifiedTensor::from_f32_as_f16(ctx, &w_host, &[k, n]);
        Tensor::matmul_half(&x, &w, &copy, engine)
    } else {
        Tensor::matmul(&x, &w, engine)
    };
    y.accumulate_grad(engine, &UnifiedTensor::new(ctx, seed, &[m, n]));
    y.backward(engine);
    let dx = to_host(x.grad.borrow().as_ref().expect("input gradient"));
    let dw = to_host(w.grad.borrow().as_ref().expect("weight gradient"));
    (dx, dw)
}

/// With a dY above 65504 the input gradient (which reads dY through the overflow-checked loader) is
/// NaN, and so is the weight gradient (the cast of dY keeps the overflow as an infinity).
// Either non-finite gradient is what makes the loss scaler skip the step.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn half_matmul_overflow_in_dy_gives_a_non_finite_input_gradient() {
    let (_, engine) = gpu();
    let (m, k, n) = (64, 64, 128);
    let mut seed = exact_values(m * n, 3);
    let (dx, _) = run((m, k, n), true, &seed);
    assert!(dx.iter().all(|v| v.is_finite()), "in-range dY gave NaN");
    seed[9 * n + 4] = 70_000.0;
    let (dx, dw) = run((m, k, n), true, &seed);
    // The input gradient reads dY through the overflow-checked loader whenever matmuls run on
    // cooperative matrices of any size; the weight gradient only on the 16x16 route.
    if engine.coop_matmul_active() {
        assert!(
            dx.iter().any(|v| !v.is_finite()),
            "an f16 overflow in dY left the input gradient finite"
        );
    } else {
        assert!(dx.iter().all(|v| v.is_finite()), "the f32 product gave NaN");
    }
    if engine.coop_weight_gradient_active() {
        assert!(
            dw.iter().any(|v| !v.is_finite()),
            "an f16 overflow in dY left the weight gradient finite"
        );
    } else {
        // The f32 product holds 70000 as it is.
        assert_f32_dw((m, k, n), &seed, &dw);
    }
}

/// The case the input gradient cannot flag: the layer's input needs no gradient, so no
/// input-gradient product reads dY.
// One dY entry of 70000 must still raise the overflow count and make the weight gradient not
// finite; before, the cast clamped it to 65504 and nothing was flagged.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn half_matmul_overflow_in_dy_is_flagged_when_the_input_needs_no_gradient() {
    let (ctx, engine) = gpu();
    let on_coop = engine.coop_weight_gradient_active();
    let (m, k, n) = (64, 64, 128);
    let overflows = || pollster::block_on(engine.coop_f16_overflows(ctx)).expect("counter");
    let mut seed = exact_values(m * n, 3);
    let weight_gradient = |seed: &[f32]| {
        let x = Tensor::frozen(
            ctx.clone(),
            UnifiedTensor::new(ctx, &exact_values(m * k, 1), &[m, k]),
        );
        let w_host = exact_values(k * n, 2);
        let w = Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, &w_host, &[k, n]));
        let copy = UnifiedTensor::from_f32_as_f16(ctx, &w_host, &[k, n]);
        let y = Tensor::matmul_half(&x, &w, &copy, engine);
        y.accumulate_grad(engine, &UnifiedTensor::new(ctx, seed, &[m, n]));
        y.backward(engine);
        assert!(x.grad.borrow().is_none(), "a frozen input got a gradient");
        let dw = to_host(w.grad.borrow().as_ref().expect("weight gradient"));
        dw
    };
    let before = overflows();
    let dw = weight_gradient(&seed);
    assert_eq!(overflows(), before, "in-range dY counted an overflow");
    assert!(dw.iter().all(|v| v.is_finite()), "in-range dY gave NaN");
    seed[9 * n + 4] = 70_000.0;
    let dw = weight_gradient(&seed);
    if on_coop {
        assert!(overflows() > before, "no overflow counted for dY = 70000");
        assert!(
            dw.iter().any(|v| !v.is_finite()),
            "dW is {:?} for column 4: the overflow was clamped",
            dw.get(4)
        );
    } else {
        // The f32 product holds 70000 as it is, and no other product reads dY here.
        assert_eq!(overflows(), before, "the f32 product counted an overflow");
        assert_f32_dw((m, k, n), &seed, &dw);
    }
}

/// On values exact in f16 the f16-mixed weight gradient is the f64 product.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn half_matmul_weight_gradient_matches_f64() {
    let (m, k, n) = (96, 64, 128);
    let seed = exact_values(m * n, 3);
    let (_, dw) = run((m, k, n), true, &seed);
    let x = exact_values(m * k, 1);
    for p in 0..k {
        for j in 0..n {
            let want: f64 = (0..m)
                .map(|i| f64::from(x[i * k + p]) * f64::from(seed[i * n + j]))
                .sum();
            let got = f64::from(dw[p * n + j]);
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                "dW[{p}, {j}]: {got} vs {want}"
            );
        }
    }
}

/// An f32 layer calls `matmul_at`: its weight gradient is the bits of that
/// kernel, whatever the cooperative kernel does for the f16-mixed layer.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn f32_matmul_weight_gradient_is_the_bits_of_matmul_at() {
    let (ctx, engine) = gpu();
    let (m, k, n) = (96, 64, 128);
    let seed = exact_values(m * n, 3);
    let (_, dw) = run((m, k, n), false, &seed);
    let x = UnifiedTensor::new(ctx, &exact_values(m * k, 1), &[m, k]);
    let dy = UnifiedTensor::new(ctx, &seed, &[m, n]);
    let want = UnifiedTensor::zeros(ctx, &[k, n]);
    engine.matmul_at(ctx, &x, &dy, &want);
    let want = to_host(&want);
    assert_eq!(dw.len(), want.len());
    for (i, (g, w)) in dw.iter().zip(&want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "dW[{i}]: {g} vs {w}");
    }
}
