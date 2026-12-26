//! The 16-bit form of the activation kernels against a host reference: each
//! kernel gets f16 activations, the reference works in f64 on the same f16
//! values, and its result is rounded as the checked store does.
//!
//! The bounds. A sum, difference or product of two halves, a move and a
//! selection give the same bits: such a result is rounded to f32 and then to
//! f16, and because f32 has 24 >= 2 * 11 + 2 significant bits that is the
//! correctly rounded half. A kernel with a division or a transcendental is
//! within one unit of f16: the driver's f32 result is close to the true one,
//! and only a value near the middle of two halves can round the other way. A
//! reduction adds the f32 rounding of its sum: one unit, or an absolute term
//! where large terms cancel.

#![allow(clippy::unwrap_used, clippy::panic)]

#[path = "common/gpu_lock.rs"]
mod gpu_lock;

use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
use half::f16;

/// Elements of an element-wise case: several workgroups of 64 and a tail, and
/// an odd count.
const N: usize = 1031;

/// Values at the edges of f16: signed zeros, subnormals, the smallest normal
/// and the largest.
const EDGES: [f32; 12] = [
    0.0,
    -0.0,
    5.960_464_5e-8,
    -6.097_555e-5,
    6.103_515_6e-5,
    1.0,
    -1.0,
    65504.0,
    -65504.0,
    1000.0,
    -1000.0,
    0.333_251_95,
];

/// `n` values in [-4, 4), every seventh one from [`EDGES`], the same on every
/// run.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|i| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if i % 7 == 3 {
                EDGES[(i / 7 + seed as usize) % EDGES.len()]
            } else {
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
            }
        })
        .collect()
}

/// What a kernel loads from `data` stored as f16.
fn loaded(data: &[f32]) -> Vec<f64> {
    data.iter().map(|&v| f16::from_f32(v).to_f64()).collect()
}

/// The bits the checked store gives for `v`.
fn stored(v: f64) -> u16 {
    let v = v as f32;
    let v = if v.abs() > 65504.0 {
        f32::INFINITY.copysign(v)
    } else {
        v
    };
    f16::from_f32(v).to_bits()
}

/// How far a stored value may be from the reference.
#[derive(Clone, Copy)]
enum Bound<'a> {
    /// The same bits.
    Same,
    /// The same number: WGSL leaves open which zero `max` returns.
    Value,
    /// At most one unit of f16 apart, or, for element `i`, within `abs(i)` of
    /// the f64 value: the term for cancellation in the kernel's f32 arithmetic.
    Near(&'a dyn Fn(usize) -> f64),
}

/// The position of a half in the order of the finite halves and infinities.
fn place(bits: u16) -> i32 {
    let size = i32::from(bits & 0x7fff);
    if bits & 0x8000 != 0 {
        -size
    } else {
        size
    }
}

/// Whether element `i`, stored as `got`, agrees with the f64 value `want`.
fn agrees(i: usize, got: u16, want: f64, bound: Bound<'_>) -> bool {
    let exact = stored(want);
    if f16::from_bits(exact).is_nan() {
        return f16::from_bits(got).is_nan();
    }
    let value = f16::from_bits(got);
    match bound {
        Bound::Same => got == exact,
        Bound::Value => value == f16::from_bits(exact),
        Bound::Near(abs) => {
            !value.is_nan()
                && ((place(got) - place(exact)).abs() <= 1
                    || (value.to_f64() - want).abs() <= abs(i))
        }
    }
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// `erf` by its series near zero and its continued fraction further out, as in
/// gpu_kernels.rs.
fn erf(x: f64) -> f64 {
    let ax = x.abs();
    let value = if ax < 2.5 {
        let mut term = ax;
        let mut sum = ax;
        for n in 1..80 {
            term *= -ax * ax / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        let mut t = ax;
        for k in (1..=120).rev() {
            t = ax + (k as f64 / 2.0) / t;
        }
        1.0 - (-ax * ax).exp() / (std::f64::consts::PI.sqrt() * t)
    };
    value.copysign(x)
}

/// sqrt(2 / pi) (x + 0.044715 x^3), the argument of the tanh form of GELU.
fn gelu_tanh_argument(x: f64) -> f64 {
    (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)
}

fn gelu_tanh(x: f64) -> f64 {
    0.5 * x * (1.0 + gelu_tanh_argument(x).tanh())
}

fn gelu_tanh_slope(x: f64) -> f64 {
    let t = gelu_tanh_argument(x).tanh();
    let du = (2.0 / std::f64::consts::PI).sqrt() * (1.0 + 3.0 * 0.044715 * x * x);
    0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
}

fn gelu_erf(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

fn gelu_erf_slope(x: f64) -> f64 {
    let density = (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt();
    0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2)) + x * density
}

type Unary = fn(&ComputeEngine, &WgpuContext, &UnifiedTensor, &UnifiedTensor);
type UnaryBackward =
    fn(&ComputeEngine, &WgpuContext, &UnifiedTensor, &UnifiedTensor, &UnifiedTensor);
/// An element-wise entry point, the method that dispatches it and the f64 form
/// of what it computes.
type Form<K> = (&'static str, K, fn(f64) -> f64);

struct Cases<'a> {
    ctx: &'a WgpuContext,
    engine: &'a ComputeEngine,
    /// The entry points checked so far.
    ran: Vec<&'static str>,
    wrong: Vec<String>,
}

impl Cases<'_> {
    /// `data` rounded to f16, as an activation operand.
    fn act(&self, data: &[f32], shape: &[usize]) -> UnifiedTensor {
        let halves: Vec<u16> = data.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
        UnifiedTensor::from_f16_bits(self.ctx, &halves, shape)
    }

    /// An f16 output.
    fn out(&self, shape: &[usize]) -> UnifiedTensor {
        UnifiedTensor::zeros_f16(self.ctx, shape)
    }

    /// The bits of the elements of an f16 tensor.
    fn halves(&self, tensor: &UnifiedTensor) -> Vec<u16> {
        let words = pollster::block_on(tensor.to_vec(self.ctx)).unwrap();
        words
            .iter()
            .flat_map(|word| {
                let bits = word.to_bits();
                [bits as u16, (bits >> 16) as u16]
            })
            .take(tensor.shape.iter().product())
            .collect()
    }

    /// Checks the f16 output `got` of the entry point `name`.
    fn check(&mut self, name: &'static str, got: &UnifiedTensor, want: &[f64], bound: Bound<'_>) {
        let got = self.halves(got);
        assert_eq!(got.len(), want.len(), "{name}");
        let wrong = got
            .iter()
            .zip(want)
            .enumerate()
            .filter(|&(i, (&g, &w))| !agrees(i, g, w, bound))
            .collect::<Vec<_>>();
        if let Some(&(i, (&g, &w))) = wrong.first() {
            self.wrong.push(format!(
                "{name}: {} of {} wrong, first at {i}: {} ({g:#06x}) for {w}",
                wrong.len(),
                got.len(),
                f16::from_bits(g),
            ));
        }
        if !self.ran.contains(&name) {
            self.ran.push(name);
        }
    }

    fn arithmetic(&mut self) {
        let (a, b) = (values(N, 1), values(N, 2));
        let (ta, tb) = (self.act(&a, &[N]), self.act(&b, &[N]));
        let (a, b) = (loaded(&a), loaded(&b));
        let zip = |f: fn(f64, f64) -> f64| -> Vec<f64> {
            a.iter().zip(&b).map(|(&x, &y)| f(x, y)).collect()
        };

        let out = self.out(&[N]);
        self.engine.add(self.ctx, &ta, &tb, &out);
        self.check("add", &out, &zip(|x, y| x + y), Bound::Same);
        let out = self.out(&[N]);
        self.engine.mul(self.ctx, &ta, &tb, &out);
        self.check("mul", &out, &zip(|x, y| x * y), Bound::Same);
        let out = self.out(&[N]);
        self.engine.sub(self.ctx, &ta, &tb, &out);
        self.check("sub", &out, &zip(|x, y| x - y), Bound::Same);
    }

    fn gates(&mut self) {
        let (up, gate, grad) = (values(N, 3), values(N, 4), values(N, 5));
        let (tu, tg, tgrad) = (
            self.act(&up, &[N]),
            self.act(&gate, &[N]),
            self.act(&grad, &[N]),
        );
        let (up, gate, grad) = (loaded(&up), loaded(&gate), loaded(&grad));

        let out = self.out(&[N]);
        self.engine.silu_gate_fused(self.ctx, &tu, &tg, &out);
        let want: Vec<f64> = (0..N).map(|i| up[i] * sigmoid(up[i]) * gate[i]).collect();
        self.check("silu_gate_fused", &out, &want, Bound::Near(&|_| 1e-6));

        let (gu, gg) = (self.out(&[N]), self.out(&[N]));
        self.engine
            .silu_gate_backward(self.ctx, &tu, &tg, &tgrad, &gu, &gg);
        let want_up: Vec<f64> = (0..N)
            .map(|i| {
                let s = sigmoid(up[i]);
                grad[i] * gate[i] * (s * (1.0 + up[i] * (1.0 - s)))
            })
            .collect();
        let want_gate: Vec<f64> = (0..N).map(|i| grad[i] * (up[i] * sigmoid(up[i]))).collect();
        let near = |i: usize| (grad[i] * gate[i]).abs() * 2e-6 + 1e-6;
        self.check("silu_gate_backward", &gu, &want_up, Bound::Near(&near));
        let near = |i: usize| grad[i].abs() * 2e-6 + 1e-6;
        self.check("silu_gate_backward", &gg, &want_gate, Bound::Near(&near));
    }

    fn backward_arithmetic(&mut self) {
        let (grad, a, b) = (values(N, 6), values(N, 7), values(N, 8));
        let (tgrad, ta, tb) = (
            self.act(&grad, &[N]),
            self.act(&a, &[N]),
            self.act(&b, &[N]),
        );
        let (grad, a, b) = (loaded(&grad), loaded(&a), loaded(&b));

        let (ga, gb) = (self.out(&[N]), self.out(&[N]));
        self.engine.add_backward(self.ctx, &tgrad, &ga, &gb);
        self.check("add_backward", &ga, &grad, Bound::Same);
        self.check("add_backward", &gb, &grad, Bound::Same);

        let (ga, gb) = (self.out(&[N]), self.out(&[N]));
        self.engine.sub_backward(self.ctx, &tgrad, &ga, &gb);
        let negated: Vec<f64> = grad.iter().map(|&g| -g).collect();
        self.check("sub_backward", &ga, &grad, Bound::Same);
        self.check("sub_backward", &gb, &negated, Bound::Same);

        let (ga, gb) = (self.out(&[N]), self.out(&[N]));
        self.engine
            .mul_backward(self.ctx, &tgrad, &ta, &tb, &ga, &gb);
        let times = |x: &[f64]| -> Vec<f64> { grad.iter().zip(x).map(|(g, x)| g * x).collect() };
        self.check("mul_backward", &ga, &times(&b), Bound::Same);
        self.check("mul_backward", &gb, &times(&a), Bound::Same);
    }

    fn activations(&mut self) {
        let (x, grad) = (values(N, 9), values(N, 10));
        let (tx, tgrad) = (self.act(&x, &[N]), self.act(&grad, &[N]));
        let (x, grad) = (loaded(&x), loaded(&grad));
        let relu = |x: f64| if x > 0.0 { x } else { 0.0 };

        let forward: [Form<Unary>; 5] = [
            ("silu", ComputeEngine::silu, |x| x * sigmoid(x)),
            ("sigmoid", ComputeEngine::sigmoid, sigmoid),
            ("softplus", ComputeEngine::softplus, softplus),
            ("gelu_tanh", ComputeEngine::gelu_tanh, gelu_tanh),
            ("gelu_erf", ComputeEngine::gelu_erf, gelu_erf),
        ];
        for (name, kernel, value) in forward {
            let out = self.out(&[N]);
            kernel(self.engine, self.ctx, &tx, &out);
            let want: Vec<f64> = x.iter().map(|&x| value(x)).collect();
            self.check(name, &out, &want, Bound::Near(&|_| 1e-6));
        }
        let out = self.out(&[N]);
        self.engine.relu(self.ctx, &tx, &out);
        let want: Vec<f64> = x.iter().map(|&x| relu(x)).collect();
        self.check("relu", &out, &want, Bound::Value);

        // The slope is formed in f32, where 1 - t * t and 1 + x * (1 - s)
        // cancel; the term grows with the incoming gradient that scales it.
        let near = |i: usize| grad[i].abs() * 2e-6 + 1e-7;
        let backward: [Form<UnaryBackward>; 3] = [
            ("silu_backward_real", ComputeEngine::silu_backward, |x| {
                let s = sigmoid(x);
                s * (1.0 + x * (1.0 - s))
            }),
            (
                "gelu_tanh_backward",
                ComputeEngine::gelu_tanh_backward,
                gelu_tanh_slope,
            ),
            (
                "gelu_erf_backward",
                ComputeEngine::gelu_erf_backward,
                gelu_erf_slope,
            ),
        ];
        for (name, kernel, slope) in backward {
            let gi = self.out(&[N]);
            kernel(self.engine, self.ctx, &tgrad, &tx, &gi);
            let want: Vec<f64> = (0..N).map(|i| grad[i] * slope(x[i])).collect();
            self.check(name, &gi, &want, Bound::Near(&near));
        }
        let gi = self.out(&[N]);
        self.engine.relu_backward(self.ctx, &tgrad, &tx, &gi);
        let want: Vec<f64> = (0..N)
            .map(|i| if x[i] > 0.0 { grad[i] } else { 0.0 })
            .collect();
        self.check("relu_backward", &gi, &want, Bound::Same);
    }

    fn exp_gates(&mut self) {
        const HEADS: usize = 5;
        const SHAPE: [usize; 2] = [207, HEADS];
        let a = values(SHAPE[0] * HEADS, 11);
        let a_log = [-1.0f32, -0.25, 0.0, 0.5, 1.0];
        let dt_bias = [-3.0f32, -0.5, 0.0, 0.75, 4.0];
        let (ta, out) = (self.act(&a, &SHAPE), self.out(&SHAPE));
        let ta_log = UnifiedTensor::new(self.ctx, &a_log, &[HEADS]);
        let tdt_bias = UnifiedTensor::new(self.ctx, &dt_bias, &[HEADS]);
        self.engine
            .exp_gate(self.ctx, &ta, &ta_log, &tdt_bias, &out)
            .unwrap();
        let want: Vec<f64> = loaded(&a)
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let h = i % HEADS;
                (-f64::from(a_log[h]).exp() * softplus(a + f64::from(dt_bias[h]))).exp()
            })
            .collect();
        self.check("exp_gate", &out, &want, Bound::Near(&|_| 1e-7));
    }
}

/// A context that passes kernel parameters as immediates where the device has
/// them, and one that passes them in uniform buffers, as on DX12.
fn engines() -> Vec<(WgpuContext, ComputeEngine)> {
    let immediates = pollster::block_on(WgpuContext::new());
    let uniforms = pollster::block_on(WgpuContext::new()).with_uniform_params();
    [immediates, uniforms]
        .into_iter()
        .map(|ctx| {
            let engine = ComputeEngine::new(&ctx);
            (ctx, engine)
        })
        .collect()
}

/// Whether the GPU has 16-bit shader floats. Where it has, the engine's device
/// must too, so that no 16-bit test is skipped on it by mistake.
fn has_f16(ctx: &WgpuContext) -> bool {
    let adapter = ctx.adapter.features().contains(wgpu::Features::SHADER_F16);
    let device = ctx.device.features().contains(wgpu::Features::SHADER_F16);
    assert_eq!(adapter, device, "the device was not asked for SHADER_F16");
    if !device {
        eprintln!("skipped: {} has no SHADER_F16", ctx.adapter.get_info().name);
    }
    device
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn f16_kernels_match_the_host_reference() {
    let _lock = gpu_lock::lock();
    for (ctx, engine) in engines() {
        if !has_f16(&ctx) {
            return;
        }
        let mut cases = Cases {
            ctx: &ctx,
            engine: &engine,
            ran: Vec::new(),
            wrong: Vec::new(),
        };
        cases.arithmetic();
        cases.gates();
        cases.backward_arithmetic();
        cases.activations();
        cases.exp_gates();
        assert!(engine.act16_module_built());
        assert!(
            cases.wrong.is_empty(),
            "immediates {}:\n{}",
            engine.uses_immediates(),
            cases.wrong.join("\n")
        );
    }
}

/// Raw bits of the stores that a plain conversion may get wrong: overflow,
/// the largest half, the smallest subnormal, the sign of zero and a NaN.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn a_store_out_of_range_is_infinity_and_edge_values_keep_their_bits() {
    let _lock = gpu_lock::lock();
    for (ctx, engine) in engines() {
        if !has_f16(&ctx) {
            return;
        }
        let cases = Cases {
            ctx: &ctx,
            engine: &engine,
            ran: Vec::new(),
            wrong: Vec::new(),
        };
        let tiny = 2.0f32.powi(-24);
        // 65504 + 65504 and 65504 + 8 are above the largest half; a plain
        // conversion of the second would round it down to 65504.
        let a = [
            65504.0,
            -65504.0,
            65504.0,
            65504.0,
            tiny,
            -0.0,
            f32::NAN,
            1.0,
        ];
        let b = [65504.0, -65504.0, 8.0, 0.0, 0.0, -0.0, 0.0, -1.0];
        let out = cases.out(&[8]);
        engine.add(&ctx, &cases.act(&a, &[8]), &cases.act(&b, &[8]), &out);
        let got = cases.halves(&out);
        assert_eq!(
            got[..6],
            [0x7c00, 0xfc00, 0x7c00, 0x7bff, 0x0001, 0x8000],
            "add"
        );
        assert!(f16::from_bits(got[6]).is_nan(), "add NaN: {:#06x}", got[6]);
        assert_eq!(got[7], 0x0000, "add 1 - 1");

        // Exactly 1e6, -1e6, the smallest subnormal made by a product, a
        // negative zero and a NaN made by infinity times zero.
        let half_tiny = 2.0f32.powi(-12);
        let a = [1000.0, -1000.0, half_tiny, -0.0, f32::INFINITY];
        let b = [1000.0, 1000.0, half_tiny, 1.0, 0.0];
        let out = cases.out(&[5]);
        engine.mul(&ctx, &cases.act(&a, &[5]), &cases.act(&b, &[5]), &out);
        let got = cases.halves(&out);
        assert_eq!(got[..4], [0x7c00, 0xfc00, 0x0001, 0x8000], "mul");
        assert!(f16::from_bits(got[4]).is_nan(), "mul NaN: {:#06x}", got[4]);
    }
}
