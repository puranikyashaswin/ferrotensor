//! The fused AdamW step against an f64 AdamW written here, and against the two
//! kernels it replaces (gradient scaling, then `adamw_update`).
//!
//! Needs a GPU, so `#[ignore]`d by default, but for the check of the arithmetic
//! of the second moment at the end:
//!
//! ```text
//! cargo test -p ferrotensor-backend --test adamw_fused -- --ignored --test-threads=1
//! ```

#![allow(clippy::unwrap_used)]

use ferrotensor_backend::{
    with_fused_adamw, AdamParams, ComputeEngine, UnifiedTensor, WgpuContext,
};
use std::io::Write as _;

/// Error allowed between the f32 kernel and the f64 reference, relative to the
/// expected value.
const TOLERANCE: f64 = 1e-5;

struct Gpu {
    ctx: WgpuContext,
    engine: ComputeEngine,
}

fn gpu() -> Gpu {
    let ctx = pollster::block_on(WgpuContext::new());
    let engine = ComputeEngine::new(&ctx);
    Gpu { ctx, engine }
}

impl Gpu {
    fn tensor(&self, values: &[f32], shape: &[usize]) -> UnifiedTensor {
        UnifiedTensor::new(&self.ctx, values, shape)
    }

    fn read(&self, tensor: &UnifiedTensor) -> Vec<f32> {
        pollster::block_on(tensor.to_vec(&self.ctx)).unwrap()
    }
}

#[derive(Clone, Copy)]
struct Settings {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
}

const NO_DECAY: Settings = Settings {
    lr: 1e-2,
    beta1: 0.9,
    beta2: 0.999,
    eps: 1e-8,
    weight_decay: 0.0,
};

const DECAY: Settings = Settings {
    weight_decay: 0.1,
    ..NO_DECAY
};

impl Settings {
    fn params(self, step: u32) -> AdamParams {
        AdamParams {
            lr: self.lr,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            weight_decay: self.weight_decay,
            t: step as f32,
            _pad: [0.0; 2],
        }
    }
}

/// AdamW with decoupled weight decay in f64: the expected values.
struct Reference {
    w: Vec<f64>,
    m: Vec<f64>,
    v: Vec<f64>,
}

impl Reference {
    fn new(weights: &[f32]) -> Self {
        Self {
            w: weights.iter().map(|&w| f64::from(w)).collect(),
            m: vec![0.0; weights.len()],
            v: vec![0.0; weights.len()],
        }
    }

    /// Step `step` (1-based) on the elements from `from`, one per value of
    /// `grad`, each gradient multiplied by `scale`.
    fn step(&mut self, from: usize, grad: &[f32], scale: f32, s: Settings, step: u32) {
        let (beta1, beta2) = (f64::from(s.beta1), f64::from(s.beta2));
        let correction1 = 1.0 - beta1.powi(step as i32);
        let correction2 = 1.0 - beta2.powi(step as i32);
        for (i, &grad) in grad.iter().enumerate() {
            let i = from + i;
            let g = f64::from(grad) * f64::from(scale);
            self.m[i] = beta1 * self.m[i] + (1.0 - beta1) * g;
            self.v[i] = beta2 * self.v[i] + (1.0 - beta2) * g * g;
            let adaptive =
                (self.m[i] / correction1) / ((self.v[i] / correction2).sqrt() + f64::from(s.eps));
            self.w[i] -= f64::from(s.lr) * (adaptive + f64::from(s.weight_decay) * self.w[i]);
        }
    }
}

/// Weights between -1.45 and 1.55, none of them zero.
fn weights(len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i % 11) as f32 - 5.0) * 0.3 + 0.05)
        .collect()
}

/// A gradient of about `magnitude` that differs by element and step and keeps
/// its sign per element, so the first moment does not cancel.
fn gradient(len: usize, step: u32, magnitude: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
            sign * magnitude * (0.5 + 0.1 * (i % 7) as f32 + 0.05 * step as f32)
        })
        .collect()
}

/// Every value of `got` within [`TOLERANCE`] of `want`, relative to the larger
/// of `want`'s size and `floor`.
fn assert_close(got: &[f32], want: &[f64], floor: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
        assert!(
            (f64::from(got) - want).abs() <= TOLERANCE * want.abs().max(floor),
            "{what}[{i}]: {got} where the reference has {want}"
        );
    }
}

/// Runs `steps` fused steps on a tensor of `shape` and compares weight and
/// moments with the reference after each.
fn check(gpu: &Gpu, shape: &[usize], s: Settings, magnitude: f32, scale: f32, steps: u32) {
    let len = shape.iter().product();
    let start = weights(len);
    let zeros = vec![0.0; len];
    let weight = gpu.tensor(&start, shape);
    let (m, v) = (gpu.tensor(&zeros, shape), gpu.tensor(&zeros, shape));
    let mut want = Reference::new(&start);
    for step in 1..=steps {
        let grad = gradient(len, step, magnitude);
        let grad_tensor = gpu.tensor(&grad, shape);
        gpu.engine
            .adamw_fused_step(
                &gpu.ctx,
                &weight,
                &grad_tensor,
                &m,
                &v,
                &s.params(step),
                scale,
            )
            .unwrap();
        want.step(0, &grad, scale, s, step);
        let case = format!("step {step}, shape {shape:?}, decay {}", s.weight_decay);
        assert_close(&gpu.read(&weight), &want.w, 1.0, &format!("weight, {case}"));
        assert_close(&gpu.read(&m), &want.m, 0.0, &format!("m, {case}"));
        assert_close(&gpu.read(&v), &want.v, 0.0, &format!("v, {case}"));
        assert_eq!(gpu.read(&grad_tensor), grad, "the gradient is only read");
    }
}

#[test]
#[ignore = "needs a GPU"]
fn step_one_has_the_largest_bias_correction() {
    let gpu = gpu();
    for s in [NO_DECAY, DECAY] {
        check(&gpu, &[3, 5], s, 1.0, 1.0, 1);
        check(&gpu, &[7], s, 1.0, 1.0, 1);
    }
}

#[test]
#[ignore = "needs a GPU"]
fn ten_steps_without_weight_decay() {
    let gpu = gpu();
    check(&gpu, &[13, 11], NO_DECAY, 1.0, 1.0, 10);
    check(&gpu, &[17], NO_DECAY, 1.0, 1.0, 10);
}

#[test]
#[ignore = "needs a GPU"]
fn ten_steps_with_weight_decay() {
    let gpu = gpu();
    check(&gpu, &[13, 11], DECAY, 1.0, 1.0, 10);
    check(&gpu, &[17], DECAY, 1.0, 1.0, 10);
}

/// The square of the gradient is far below `eps`, so the step is set by `eps`.
#[test]
#[ignore = "needs a GPU"]
fn tiny_gradients() {
    let gpu = gpu();
    for s in [NO_DECAY, DECAY] {
        check(&gpu, &[6, 9], s, 1e-10, 1.0, 10);
    }
}

/// The square of the gradient is near the top of the f32 range.
#[test]
#[ignore = "needs a GPU"]
fn large_gradients() {
    let gpu = gpu();
    for s in [NO_DECAY, DECAY] {
        check(&gpu, &[6, 9], s, 1e15, 1.0, 10);
    }
}

/// The clip and unscale factor multiplies the gradient before the moments.
#[test]
#[ignore = "needs a GPU"]
fn the_gradient_scale_is_applied_before_the_moments() {
    let gpu = gpu();
    for scale in [0.25, 3.0] {
        check(&gpu, &[5, 8], DECAY, 1.0, scale, 10);
    }
}

/// One dispatch covers a tensor past the 65535 workgroups of one grid row, and
/// no tensor buffer is made for the step.
#[test]
#[ignore = "needs a GPU"]
fn a_tensor_past_one_grid_row_takes_one_dispatch() {
    let gpu = gpu();
    let len = 65535 * 64 + 1000;
    let start = weights(len);
    let grad = gradient(len, 1, 1.0);
    let zeros = vec![0.0; len];
    let weight = gpu.tensor(&start, &[len]);
    let grad_tensor = gpu.tensor(&grad, &[len]);
    let (m, v) = (gpu.tensor(&zeros, &[len]), gpu.tensor(&zeros, &[len]));
    gpu.ctx.synchronize();
    gpu.ctx.pool.set_overflow(false);
    gpu.ctx.pool.set_max_pooled_bytes(0);

    let buffers = gpu.ctx.pool.buffers_created();
    let before = gpu.ctx.gpu_counters();
    gpu.engine
        .adamw_fused_step(
            &gpu.ctx,
            &weight,
            &grad_tensor,
            &m,
            &v,
            &DECAY.params(1),
            0.5,
        )
        .unwrap();
    assert_eq!(gpu.ctx.gpu_counters().since(&before).dispatches, 1);
    assert_eq!(gpu.ctx.pool.buffers_created() - buffers, 0);

    let mut want = Reference::new(&start);
    want.step(0, &grad, 0.5, DECAY, 1);
    assert_close(&gpu.read(&weight), &want.w, 1.0, "weight");
    assert_close(&gpu.read(&m), &want.m, 0.0, "m");
    assert_close(&gpu.read(&v), &want.v, 0.0, "v");
}

/// Same results as scaling the gradient in place and then `adamw_update`, with
/// one dispatch a step instead of two.
#[test]
#[ignore = "needs a GPU"]
fn the_fused_step_matches_scaling_then_adamw_update() {
    let gpu = gpu();
    let shape = [12, 14];
    let len = 12 * 14;
    let start = weights(len);
    let zeros = vec![0.0; len];
    let scale = 0.3;

    let weight = gpu.tensor(&start, &shape);
    let (m, v) = (gpu.tensor(&zeros, &shape), gpu.tensor(&zeros, &shape));
    let old_weight = gpu.tensor(&start, &shape);
    let (old_m, old_v) = (gpu.tensor(&zeros, &shape), gpu.tensor(&zeros, &shape));

    for step in 1..=10 {
        let grad = gradient(len, step, 1.0);

        let grad_tensor = gpu.tensor(&grad, &shape);
        let before = gpu.ctx.gpu_counters();
        gpu.engine
            .adamw_fused_step(
                &gpu.ctx,
                &weight,
                &grad_tensor,
                &m,
                &v,
                &DECAY.params(step),
                scale,
            )
            .unwrap();
        assert_eq!(gpu.ctx.gpu_counters().since(&before).dispatches, 1);

        let grad_tensor = gpu.tensor(&grad, &shape);
        let before = gpu.ctx.gpu_counters();
        gpu.engine.gradient_scale(&gpu.ctx, &grad_tensor, scale);
        gpu.engine.adamw_update(
            &gpu.ctx,
            &old_weight,
            &grad_tensor,
            &old_m,
            &old_v,
            &DECAY.params(step),
        );
        assert_eq!(gpu.ctx.gpu_counters().since(&before).dispatches, 2);

        for (got, want, what) in [
            (&weight, &old_weight, "weight"),
            (&m, &old_m, "m"),
            (&v, &old_v, "v"),
        ] {
            let want: Vec<f64> = gpu.read(want).into_iter().map(f64::from).collect();
            assert_close(&gpu.read(got), &want, 1.0, &format!("{what}, step {step}"));
        }
    }
}

/// Values in [-1, 1) that use the whole mantissa, the same on every run.
fn noise(len: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as f32 / 8_388_608.0 - 1.0
        })
        .collect()
}

/// The fused kernel gives the weights and moments of scaling the gradient and
/// then `adamw_update` bit for bit, with factors whose products round, on
/// random values: whole tensors whose last workgroup is partly filled, and a
/// range that starts inside a workgroup. The engine's probe says the same.
/// Bits that differ fail the test on Vulkan; on another backend the engine
/// keeps two dispatches where the probe sees a difference.
#[test]
#[ignore = "needs a GPU"]
fn the_fused_kernel_has_the_bits_of_the_two_dispatches() {
    let gpu = gpu();
    let len = 64 * 40 + 13;
    let range = 70..len - 5;
    let tensor = |values: &[f32]| gpu.tensor(values, &[len]);
    let mut differ = 0;
    for (seed, scale) in [(1, 0.37), (11, 1.73), (21, 2.9e-3)] {
        let (weight, m) = (noise(len, seed), noise(len, seed + 1));
        let v: Vec<f32> = noise(len, seed + 2).iter().map(|x| x * x).collect();
        let state = || [tensor(&weight), tensor(&m), tensor(&v)];
        let (whole, two, ranged, two_ranged) = (state(), state(), state(), state());
        for step in 1..=3 {
            let grad = noise(len, seed + 2 + step);
            let params = DECAY.params(step + 2);
            let engine = &gpu.engine;
            engine
                .adamw_fused_step(
                    &gpu.ctx,
                    &whole[0],
                    &tensor(&grad),
                    &whole[1],
                    &whole[2],
                    &params,
                    scale,
                )
                .unwrap();
            let [w, m, v] = &ranged;
            let raw = tensor(&grad);
            with_fused_adamw(scale, || {
                engine.adamw_update_range(&gpu.ctx, w, &raw, m, v, &params, range.clone())
            })
            .0
            .unwrap();
            let scaled = tensor(&grad);
            engine.gradient_scale(&gpu.ctx, &scaled, scale);
            let [w, m, v] = &two;
            engine.adamw_update(&gpu.ctx, w, &scaled, m, v, &params);
            let [w, m, v] = &two_ranged;
            engine
                .adamw_update_range(&gpu.ctx, w, &scaled, m, v, &params, range.clone())
                .unwrap();
        }
        for (got, want) in [(&whole, &two), (&ranged, &two_ranged)] {
            for (got, want) in got.iter().zip(want) {
                let (got, want) = (gpu.read(got), gpu.read(want));
                differ += got
                    .iter()
                    .zip(&want)
                    .filter(|(got, want)| got.to_bits() != want.to_bits())
                    .count();
            }
        }
    }
    let exact = gpu.engine.fused_adamw_is_exact(&gpu.ctx);
    // A passing run shows this line too: libtest holds back `eprintln!`, not a
    // direct write.
    writeln!(
        std::io::stderr(),
        "fused AdamW on {}: {differ} values differ from the two dispatches, probe exact: {exact}",
        gpu.ctx.adapter_info()
    )
    .unwrap();
    assert_eq!(
        exact,
        differ == 0,
        "the probe and this comparison disagree: {differ} values differ"
    );
    assert!(
        differ == 0 || !gpu.ctx.adapter_info().contains("Vulkan"),
        "{differ} values differ from the two dispatches"
    );
}

/// Inside the scope every AdamW update of this thread is the fused kernel's,
/// with the scope's factor, also on an element range; outside it none is.
#[test]
#[ignore = "needs a GPU"]
fn the_scope_takes_every_adamw_update() {
    let gpu = gpu();
    let len = 10;
    let start = weights(len);
    let grad = gradient(len, 1, 1.0);
    let zeros = vec![0.0; len];
    let new = || {
        (
            gpu.tensor(&start, &[len]),
            gpu.tensor(&zeros, &[len]),
            gpu.tensor(&zeros, &[len]),
        )
    };
    let grad_tensor = gpu.tensor(&grad, &[len]);
    let params = DECAY.params(1);
    let update = |(w, m, v): &(UnifiedTensor, UnifiedTensor, UnifiedTensor)| {
        gpu.engine
            .adamw_update(&gpu.ctx, w, &grad_tensor, m, v, &params);
    };

    let (whole, ranged, nested, after) = (new(), new(), new(), new());
    let ((inner, range), outer) = with_fused_adamw(0.5, || {
        update(&whole);
        let inner = with_fused_adamw(2.0, || update(&nested)).1;
        let range = gpu.engine.adamw_update_range(
            &gpu.ctx,
            &ranged.0,
            &grad_tensor,
            &ranged.1,
            &ranged.2,
            &params,
            3..7,
        );
        (inner, range)
    });
    range.unwrap();
    update(&after);
    assert_eq!((inner, outer), (1, 2), "updates taken by each scope");

    for (buffers, scale, what) in [
        (&whole, 0.5, "in the outer scope"),
        (&nested, 2.0, "in the inner scope"),
        (&after, 1.0, "after the scopes"),
    ] {
        let mut want = Reference::new(&start);
        want.step(0, &grad, scale, DECAY, 1);
        assert_close(&gpu.read(&buffers.0), &want.w, 1.0, what);
        assert_close(&gpu.read(&buffers.1), &want.m, 0.0, what);
    }
    let mut want = Reference::new(&start);
    want.step(3, &grad[3..7], 0.5, DECAY, 1);
    assert_close(&gpu.read(&ranged.0), &want.w, 1.0, "range weight");
    assert_close(&gpu.read(&ranged.1), &want.m, 0.0, "range m");
}

#[test]
#[ignore = "needs a GPU"]
fn tensors_that_do_not_fit_are_refused() {
    let gpu = gpu();
    let weight = gpu.tensor(&weights(8), &[8]);
    let grad = gpu.tensor(&gradient(8, 1, 1.0), &[8]);
    let short = gpu.tensor(&[0.0; 4], &[4]);
    let half = UnifiedTensor::zeros_f16(&gpu.ctx, &[8]);
    let (m, v) = (gpu.tensor(&[0.0; 8], &[8]), gpu.tensor(&[0.0; 8], &[8]));
    let params = NO_DECAY.params(1);
    let before = gpu.ctx.gpu_counters();

    let error = gpu
        .engine
        .adamw_fused_step(&gpu.ctx, &weight, &short, &m, &v, &params, 1.0)
        .unwrap_err();
    assert!(error.contains("grad has 4"), "{error}");
    let error = gpu
        .engine
        .adamw_fused_step(&gpu.ctx, &weight, &grad, &half, &v, &params, 1.0)
        .unwrap_err();
    assert!(error.contains("m is FP16"), "{error}");

    assert_eq!(gpu.ctx.gpu_counters().since(&before).dispatches, 0);
    assert_eq!(gpu.read(&weight), weights(8));
}

/// Metal compiles shaders with fast math, and the values it gave are those of
/// `v * beta2 + (1.0 - beta2) * g * g` rewritten as
/// `g * g + beta2 * (v - g * g)` with two fused multiply-adds. At the second
/// step that difference rounds at the size of `g * g`, while the result is
/// about 0.002 of it. The kernels take `1 - beta2` from the host, so the
/// compiler cannot know that it and `beta2` sum to one. Both forms run here in
/// f32. This checks the arithmetic, not the kernels: only a run on Metal does
/// that.
#[test]
fn the_second_moment_needs_its_complement_from_the_host() {
    let s = NO_DECAY;
    let complement = 1.0 - s.beta2;
    let plain = |v: f32, g: f32| v * s.beta2 + complement * g * g;
    // The same sum with one product or the other fused into the addition.
    let fused_left = |v: f32, g: f32| v.mul_add(s.beta2, complement * g * g);
    let fused_right = |v: f32, g: f32| (complement * g).mul_add(g, v * s.beta2);
    let rewritten = |v: f32, g: f32| (-g).mul_add(g, v).mul_add(s.beta2, g * g);
    let forms: [&dyn Fn(f32, f32) -> f32; 4] = [&plain, &fused_left, &fused_right, &rewritten];

    // Elements, gradient magnitude and scale of the five GPU tests that failed
    // on Metal, then the element of `v` and its value where the job printed one.
    for (len, magnitude, scale, printed) in [
        (54, 1e15, 1.0, Some((1, 9.12053e26))),
        (54, 1e-10, 1.0, Some((0, 6.622116e-24))),
        (143, 1.0, 1.0, None),
        (17, 1.0, 1.0, None),
        (40, 1.0, 0.25, None),
        (40, 1.0, 3.0, None),
    ] {
        let mut want = Reference::new(&weights(len));
        let mut got = vec![[0.0f32; 4]; len];
        for step in 1..=10 {
            let grad = gradient(len, step, magnitude);
            want.step(0, &grad, scale, s, step);
            for (v, &grad) in got.iter_mut().zip(&grad) {
                for (v, form) in v.iter_mut().zip(forms) {
                    *v = form(*v, grad * scale);
                }
            }
            let holds = |form: usize| {
                got.iter()
                    .zip(&want.v)
                    .all(|(v, &want)| (f64::from(v[form]) - want).abs() <= TOLERANCE * want)
            };
            let case = format!("step {step}, {len} elements of {magnitude:e} times {scale}");
            assert!(holds(0) && holds(1) && holds(2), "{case}");
            if step == 2 {
                assert!(!holds(3), "{case}: the rewritten form kept its digits");
                if let Some((element, metal)) = printed {
                    assert_eq!(got[element][3], metal, "{case}");
                }
            }
        }
    }
}
