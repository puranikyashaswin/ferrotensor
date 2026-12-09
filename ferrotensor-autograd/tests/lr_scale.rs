//! The per-parameter learning-rate scale of `AdamW` that LoRA+ uses: a
//! parameter with scale `s` takes the step of `s * lr`, the others are not
//! touched, and the flat step is off while a scale is set.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test lr_scale -- --ignored --test-threads=1
//! ```

#![allow(
    clippy::expect_used,
    clippy::panic,
    clippy::arc_with_non_send_sync,
    clippy::needless_range_loop
)]

use std::sync::Arc;

use ferrotensor_autograd::{AdamW, Optimizer, Tensor};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

/// A rate big enough that the update stands well above the rounding of f32
/// and of the GPU's `pow`.
const LR: f32 = 0.05;
const RATIO: f32 = 16.0;

struct Rig {
    ctx: Arc<WgpuContext>,
    engine: Arc<ComputeEngine>,
}

fn rig() -> Rig {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = Arc::new(ComputeEngine::new(&ctx));
    Rig { ctx, engine }
}

/// Deterministic pseudo-random values in [-scale, scale).
fn rand_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

/// One row each: AdamW decays tensors of two or more dimensions, and the
/// host reference below decays every tensor.
fn param(rig: &Rig, values: &[f32]) -> Tensor {
    let data = UnifiedTensor::new(&rig.ctx, values, &[1, values.len()]);
    Tensor::new(Arc::clone(&rig.ctx), data)
}

fn values(rig: &Rig, p: &Tensor) -> Vec<f32> {
    pollster::block_on(p.data.to_vec(&rig.ctx)).expect("GPU readback")
}

fn give_grad(rig: &Rig, p: &Tensor, grad: &[f32]) {
    *p.grad.borrow_mut() = Some(UnifiedTensor::new(&rig.ctx, grad, &p.data.shape));
}

/// One AdamW step in f64 (the optimizer's defaults), updating `w`, `m`, `v`.
fn adamw_ref(w: &mut [f64], g: &[f64], m: &mut [f64], v: &mut [f64], lr: f64, t: i32) {
    let (b1, b2, eps, wd) = (0.9f64, 0.999f64, 1e-8f64, 0.01f64);
    for i in 0..w.len() {
        m[i] = m[i] * b1 + (1.0 - b1) * g[i];
        v[i] = v[i] * b2 + (1.0 - b2) * g[i] * g[i];
        let m_hat = m[i] / (1.0 - b1.powi(t));
        let v_hat = v[i] / (1.0 - b2.powi(t));
        w[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd * w[i]);
    }
}

fn as_f64(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| f64::from(v)).collect()
}

#[test]
#[ignore = "needs a GPU"]
fn b_takes_ratio_times_the_step_of_ratio_one_and_a_is_unchanged() {
    let rig = rig();
    let a_init = rand_vec(40, 1, 1.0);
    let b_init = rand_vec(30, 2, 1.0);
    let grad_a = rand_vec(40, 3, 0.5);
    let grad_b = rand_vec(30, 4, 0.5);

    // The same state twice: ratio 1 (no scale) and LoRA+.
    let plain = [param(&rig, &a_init), param(&rig, &b_init)];
    let plus = [param(&rig, &a_init), param(&rig, &b_init)];
    let mut opt_plain = AdamW::new(Arc::clone(&rig.engine), LR);
    let mut opt_plus = AdamW::new(Arc::clone(&rig.engine), LR);
    opt_plus
        .set_lr_scale(&plus[1..], RATIO)
        .expect("a positive scale");
    for set in [&plain, &plus] {
        give_grad(&rig, &set[0], &grad_a);
        give_grad(&rig, &set[1], &grad_b);
    }
    opt_plain.step(&plain);
    opt_plus.step(&plus);

    // A is bit for bit what it is at ratio 1.
    let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&values(&rig, &plus[0])),
        bits(&values(&rig, &plain[0])),
        "A"
    );

    // B moved by RATIO times the ratio-1 update, weight decay included.
    let (b_plain, b_plus) = (values(&rig, &plain[1]), values(&rig, &plus[1]));
    for i in 0..b_init.len() {
        let step_plain = f64::from(b_plain[i]) - f64::from(b_init[i]);
        let step_plus = f64::from(b_plus[i]) - f64::from(b_init[i]);
        assert!(
            step_plain.abs() > 1e-3,
            "B[{i}] should move at ratio 1: {step_plain}"
        );
        let want = f64::from(RATIO) * step_plain;
        assert!(
            // The ratio-1 step carries half an ulp of f32 rounding of the
            // weight, and the ratio multiplies it.
            (step_plus - want).abs() <= 4e-6 + 1e-5 * want.abs(),
            "B[{i}]: step {step_plus}, want {want}"
        );
    }
}

#[test]
#[ignore = "needs a GPU"]
fn three_steps_match_a_host_reference_with_a_changing_learning_rate() {
    let rig = rig();
    let (n_a, n_b) = (40usize, 30usize);
    let a_init = rand_vec(n_a, 11, 1.0);
    let b_init = rand_vec(n_b, 12, 1.0);
    let params = [param(&rig, &a_init), param(&rig, &b_init)];
    let mut opt = AdamW::new(Arc::clone(&rig.engine), LR);
    opt.set_lr_scale(&params[1..], RATIO)
        .expect("a positive scale");

    let (mut w_a, mut w_b) = (as_f64(&a_init), as_f64(&b_init));
    let (mut m_a, mut v_a) = (vec![0.0; n_a], vec![0.0; n_a]);
    let (mut m_b, mut v_b) = (vec![0.0; n_b], vec![0.0; n_b]);
    for step in 1..=3i32 {
        // A schedule moves the base rate; the scale rides on top of it.
        let lr = LR * (1.0 - 0.25 * (step - 1) as f32);
        let grad_a = rand_vec(n_a, 100 + step as u64, 0.5);
        let grad_b = rand_vec(n_b, 200 + step as u64, 0.5);
        give_grad(&rig, &params[0], &grad_a);
        give_grad(&rig, &params[1], &grad_b);
        opt.set_lr(lr);
        opt.try_step(&params).expect("f32 parameters");

        adamw_ref(
            &mut w_a,
            &as_f64(&grad_a),
            &mut m_a,
            &mut v_a,
            f64::from(lr),
            step,
        );
        adamw_ref(
            &mut w_b,
            &as_f64(&grad_b),
            &mut m_b,
            &mut v_b,
            f64::from(lr) * f64::from(RATIO),
            step,
        );
        for (got, want, what) in [
            (values(&rig, &params[0]), &w_a, "A"),
            (values(&rig, &params[1]), &w_b, "B"),
        ] {
            for i in 0..want.len() {
                let tol = 1e-4 * want[i].abs().max(1.0);
                assert!(
                    (f64::from(got[i]) - want[i]).abs() <= tol,
                    "{what}[{i}], step {step}: got {}, want {}",
                    got[i],
                    want[i]
                );
            }
        }
    }
}

#[test]
#[ignore = "needs a GPU"]
fn a_scale_turns_the_flat_step_off_and_one_turns_it_back_on() {
    let rig = rig();
    let p = param(&rig, &[1.0, 2.0]);
    let mut opt = AdamW::new(Arc::clone(&rig.engine), LR);
    assert!(opt.supports_flat_step(), "no scale: flat step");
    opt.set_lr_scale(std::slice::from_ref(&p), 2.0)
        .expect("a positive scale");
    assert!(!opt.supports_flat_step(), "a scale: per-tensor steps");
    opt.set_lr_scale(std::slice::from_ref(&p), 1.0)
        .expect("a positive scale");
    assert!(opt.supports_flat_step(), "scale 1 clears the setting");
}

#[test]
#[ignore = "needs a GPU"]
fn a_scale_that_is_not_positive_and_finite_is_refused() {
    let rig = rig();
    let p = param(&rig, &[1.0]);
    let mut opt = AdamW::new(Arc::clone(&rig.engine), LR);
    for bad in [0.0f32, -2.0, f32::NAN, f32::INFINITY] {
        let err = opt
            .set_lr_scale(std::slice::from_ref(&p), bad)
            .expect_err("refused");
        assert!(err.contains("positive"), "{bad}: {err}");
        assert!(opt.supports_flat_step(), "{bad}: nothing was set");
    }
}
