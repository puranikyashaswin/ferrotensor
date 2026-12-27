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
#[path = "common/shader_f16.rs"]
mod shader_f16;

use ferrotensor_backend::{ComputeEngine, DType, UnifiedTensor, WgpuContext, MASKED_CE_SKIP};
use half::f16;
use shader_f16::has_f16;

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

/// `n` [`values`] with the large ones scaled down to below 4.
fn small(n: usize, seed: u64) -> Vec<f32> {
    values(n, seed)
        .into_iter()
        .map(|v| if v.abs() > 4.0 { v / 16384.0 } else { v })
        .collect()
}

/// `rows` rows of `size` values for a kernel that reduces over a row. The first
/// row has all of [`values`]; the others are [`small`], because one large value
/// in a row shrinks all its other normalised values.
fn row_values(rows: usize, size: usize, seed: u64) -> Vec<f32> {
    let mut v = small(rows * size, seed);
    v[..size].copy_from_slice(&values(size, seed));
    v
}

/// The reciprocal of the root mean square of `row`, with `eps` under the root.
fn inverse_rms(row: &[f64], eps: f64) -> f64 {
    1.0 / (row.iter().map(|v| v * v).sum::<f64>() / row.len() as f64 + eps).sqrt()
}

/// The mean of `row`, the reciprocal of its standard deviation with `eps` under
/// the root, and the mean of the sizes of its elements.
fn moments(row: &[f64], eps: f64) -> (f64, f64, f64) {
    let n = row.len() as f64;
    let mean = row.iter().sum::<f64>() / n;
    let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let spread = row.iter().map(|v| v.abs()).sum::<f64>() / n;
    (mean, 1.0 / (var + eps).sqrt(), spread)
}

/// The softmax of `row`.
fn softmax(row: &[f64]) -> Vec<f64> {
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let parts: Vec<f64> = row.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = parts.iter().sum();
    parts.iter().map(|p| p / sum).collect()
}

/// The logarithm of the sum of the exponentials of `row`.
fn log_sum_exp(row: &[f64]) -> f64 {
    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max + row.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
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

/// The inputs of the cast to f16: every half, the midpoint of every two
/// neighbouring halves with the f32 values on both sides of it, the edges of
/// the range, and bit patterns from all over f32 and from the range of the
/// halves. An odd number of them.
fn cast_inputs() -> Vec<f32> {
    let half = |bits: u16| f16::from_bits(bits).to_f32();
    let mut inputs: Vec<f32> = (0..=u16::MAX).map(half).collect();
    // Below 0x7bff and 0xfbff, the largest halves, every next one is finite.
    for bits in (0..0x7bff_u16).chain(0x8000..0xfbff) {
        let mid = (half(bits) + half(bits + 1)) / 2.0;
        inputs.extend([mid.next_down(), mid, mid.next_up()]);
    }
    let edges = [
        65504.0,
        65504.0_f32.next_up(),
        65505.0,
        65520.0_f32.next_down(),
        65520.0,
        65536.0,
        1e6,
        f32::MAX,
        f32::INFINITY,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        2.0f32.powi(-26),
        2.0f32.powi(-25),
        2.0f32.powi(-25).next_up(),
        f32::NAN,
    ];
    inputs.extend(edges.iter().flat_map(|&v| [v, -v]));
    let mut s = 0x9e37_79b9_7f4a_7c15_u64;
    for _ in 0..50_000 {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        inputs.push(f32::from_bits((s >> 32) as u32));
        // A biased exponent from 100 to 143: 2^-27 to 2^16.
        let sign = ((s >> 63) as u32) << 31;
        let exponent = (100 + (s >> 40) as u32 % 44) << 23;
        let mantissa = (s >> 8) as u32 & 0x007f_ffff;
        inputs.push(f32::from_bits(sign | exponent | mantissa));
    }
    if inputs.len().is_multiple_of(2) {
        inputs.push(1.0);
    }
    inputs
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
    /// Where either is infinite, the same bits.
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
        // Infinity is not near any number: there the bits are the same or wrong.
        Bound::Near(_) if value.is_infinite() || f16::from_bits(exact).is_infinite() => {
            got == exact
        }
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

    /// Checks an f32 output of the entry point `name`: element `i` within
    /// `abs(i)` of the reference.
    fn check_f32(
        &mut self,
        name: &'static str,
        got: &UnifiedTensor,
        want: &[f64],
        abs: &dyn Fn(usize) -> f64,
    ) {
        let got = pollster::block_on(got.to_vec(self.ctx)).unwrap();
        assert_eq!(got.len(), want.len(), "{name}");
        let wrong = got.iter().zip(want).enumerate().find(|&(i, (&g, &w))| {
            let g = f64::from(g);
            let agrees = g == w || (g - w).abs() <= abs(i) || (g.is_nan() && w.is_nan());
            !agrees
        });
        if let Some((i, (g, w))) = wrong {
            self.wrong
                .push(format!("{name}: f32 output at {i}: {g} for {w}"));
        }
        if !self.ran.contains(&name) {
            self.ran.push(name);
        }
    }

    /// Checks the `u32` indices that the entry point `name` wrote.
    fn check_indices(&mut self, name: &'static str, got: &UnifiedTensor, want: &[u32]) {
        let got: Vec<u32> = pollster::block_on(got.to_vec(self.ctx))
            .unwrap()
            .iter()
            .map(|word| word.to_bits())
            .collect();
        if got != want {
            self.wrong.push(format!("{name}: {got:?} for {want:?}"));
        }
        if !self.ran.contains(&name) {
            self.ran.push(name);
        }
    }

    /// Checks that two f16 outputs of `name` have the same bits.
    fn same(&mut self, name: &'static str, got: &UnifiedTensor, want: &UnifiedTensor) {
        let (got, want) = (self.halves(got), self.halves(want));
        let wrong = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        if got.len() != want.len() || wrong != 0 {
            self.wrong
                .push(format!("{name}: {wrong} of {} differ in bits", got.len()));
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

    /// Forward norms over rows of more elements than a workgroup has lanes,
    /// and an odd number of elements in all.
    fn norms(&mut self) {
        const ROWS: usize = 5;
        const SIZE: usize = 517;
        const SHAPE: [usize; 2] = [ROWS, SIZE];
        const EPS: f32 = 1e-5;
        let eps = f64::from(EPS);

        let (weight, bias) = (values(SIZE, 12), values(SIZE, 13));
        let tweight = UnifiedTensor::new(self.ctx, &weight, &[SIZE]);
        let tbias = UnifiedTensor::new(self.ctx, &bias, &[SIZE]);
        let x = row_values(ROWS, SIZE, 14);
        let tx = self.act(&x, &SHAPE);
        let x = loaded(&x);
        // Every row divided by its root mean square and scaled by the weight.
        let rms_normed = |x: &[f64], eps: f64| -> Vec<f64> {
            x.chunks(SIZE)
                .flat_map(|row| {
                    let inv = inverse_rms(row, eps);
                    row.iter()
                        .zip(&weight)
                        .map(move |(&v, &w)| v * inv * f64::from(w))
                })
                .collect()
        };

        let out = self.out(&SHAPE);
        self.engine.rms_norm_eps(self.ctx, &tx, &tweight, &out, EPS);
        self.check(
            "rms_norm",
            &out,
            &rms_normed(&x, eps),
            Bound::Near(&|_| 0.0),
        );

        let (a, b) = (small(ROWS * SIZE, 15), small(ROWS * SIZE, 16));
        let (ta, tb) = (self.act(&a, &SHAPE), self.act(&b, &SHAPE));
        let (sum, out) = (self.out(&SHAPE), self.out(&SHAPE));
        self.engine
            .add_rms_norm(self.ctx, &ta, &tb, &tweight, &sum, &out, EPS);
        let added: Vec<f64> = loaded(&a)
            .iter()
            .zip(loaded(&b))
            .map(|(a, b)| a + b)
            .collect();
        self.check("add_rms_norm", &sum, &added, Bound::Same);
        // The norm is taken of the sum as it is stored.
        let kept: Vec<f64> = added
            .iter()
            .map(|&v| f16::from_bits(stored(v)).to_f64())
            .collect();
        self.check(
            "add_rms_norm",
            &out,
            &rms_normed(&kept, eps),
            Bound::Near(&|_| 0.0),
        );
        // And the method promises the bits of the two kernels run one after
        // the other.
        let (sum_two, out_two) = (self.out(&SHAPE), self.out(&SHAPE));
        self.engine.add(self.ctx, &ta, &tb, &sum_two);
        self.engine
            .rms_norm_eps(self.ctx, &sum_two, &tweight, &out_two, EPS);
        self.same("add_rms_norm", &sum, &sum_two);
        self.same("add_rms_norm", &out, &out_two);

        let out = self.out(&SHAPE);
        let stats = UnifiedTensor::empty(self.ctx, &[ROWS, 2]);
        self.engine
            .layer_norm(self.ctx, &tx, &tweight, &tbias, &out, &stats, EPS)
            .unwrap();
        let rows: Vec<(f64, f64, f64)> = x.chunks(SIZE).map(|row| moments(row, eps)).collect();
        let want: Vec<f64> = (0..ROWS * SIZE)
            .map(|i| {
                let (mean, rstd, _) = rows[i / SIZE];
                (x[i] - mean) * rstd * f64::from(weight[i % SIZE]) + f64::from(bias[i % SIZE])
            })
            .collect();
        let near = |i: usize| {
            let (_, rstd, spread) = rows[i / SIZE];
            let scale = f64::from(weight[i % SIZE]).abs() * rstd;
            scale * (x[i].abs() + spread) * 1e-5 + f64::from(bias[i % SIZE]).abs() * 1e-6
        };
        self.check("layer_norm", &out, &want, Bound::Near(&near));
        let want: Vec<f64> = rows
            .iter()
            .flat_map(|&(mean, rstd, _)| [mean, rstd])
            .collect();
        let near = |i: usize| {
            let (_, rstd, spread) = rows[i / 2];
            if i.is_multiple_of(2) {
                spread * 1e-5
            } else {
                rstd * 1e-5
            }
        };
        self.check_f32("layer_norm", &stats, &want, &near);

        let out = self.out(&SHAPE);
        self.engine.l2_norm(self.ctx, &tx, &out, 1e-6);
        let want: Vec<f64> = x
            .chunks(SIZE)
            .flat_map(|row| {
                let squares: f64 = row.iter().map(|v| v * v).sum();
                let inv = 1.0 / (squares + f64::from(1e-6_f32)).sqrt();
                row.iter().map(move |v| v * inv)
            })
            .collect();
        self.check("l2_norm", &out, &want, Bound::Near(&|_| 0.0));

        // One row: the sum of the two stays in f32 and is not stored.
        let (a, b) = (small(SIZE, 18), small(SIZE, 19));
        let (ta, tb) = (self.act(&a, &[SIZE]), self.act(&b, &[SIZE]));
        let out = self.out(&[SIZE]);
        self.engine
            .rms_norm_residual(self.ctx, &ta, &tb, &tweight, &out);
        let added: Vec<f64> = loaded(&a)
            .iter()
            .zip(loaded(&b))
            .map(|(a, b)| a + b)
            .collect();
        let want = rms_normed(&added, f64::from(1e-5_f32));
        self.check("rms_norm_residual", &out, &want, Bound::Near(&|_| 0.0));
    }

    /// The backward passes of the norms, on the shape of [`norms`](Self::norms).
    fn norm_gradients(&mut self) {
        const ROWS: usize = 5;
        const SIZE: usize = 517;
        const SHAPE: [usize; 2] = [ROWS, SIZE];
        const EPS: f32 = 1e-5;
        let eps = f64::from(EPS);

        let weight = values(SIZE, 12);
        let tweight = UnifiedTensor::new(self.ctx, &weight, &[SIZE]);
        let w: Vec<f64> = weight.iter().map(|&w| f64::from(w)).collect();
        let x = row_values(ROWS, SIZE, 14);
        let grad = row_values(ROWS, SIZE, 17);
        let old = small(ROWS * SIZE, 20);
        let (tx, tgrad) = (self.act(&x, &SHAPE), self.act(&grad, &SHAPE));
        let (x, grad, old_loaded) = (loaded(&x), loaded(&grad), loaded(&old));

        // Per row: 1 / rms, the coefficient of x in the gradient, and the size
        // of the terms that cancel in it.
        let rows: Vec<(f64, f64, f64)> = (0..ROWS)
            .map(|r| {
                let at = r * SIZE..(r + 1) * SIZE;
                let inv = inverse_rms(&x[at.clone()], eps);
                let terms: Vec<f64> = at.map(|i| grad[i] * w[i % SIZE] * x[i]).collect();
                let cube = inv * inv * inv / SIZE as f64;
                let coefficient = terms.iter().sum::<f64>() * cube;
                let size = terms.iter().map(|t| t.abs()).sum::<f64>() * cube;
                (inv, coefficient, size)
            })
            .collect();
        let norm_gradient: Vec<f64> = (0..ROWS * SIZE)
            .map(|i| {
                let (inv, coefficient, _) = rows[i / SIZE];
                grad[i] * w[i % SIZE] * inv - x[i] * coefficient
            })
            .collect();
        let terms = |i: usize| {
            let (inv, _, size) = rows[i / SIZE];
            (grad[i] * w[i % SIZE] * inv).abs() + x[i].abs() * size
        };

        // beta = 0 writes the gradient, beta = 1 adds it to what is there.
        let gx = self.out(&SHAPE);
        let gw = UnifiedTensor::empty(self.ctx, &[SIZE]);
        self.engine
            .rms_norm_backward(self.ctx, &tx, &tweight, &tgrad, &gx, Some(&gw), EPS);
        let near = |i: usize| terms(i) * 1e-5;
        self.check("rms_norm_backward", &gx, &norm_gradient, Bound::Near(&near));
        let column = |i: usize| -> Vec<f64> {
            (0..ROWS)
                .map(|r| grad[r * SIZE + i] * x[r * SIZE + i] * rows[r].0)
                .collect()
        };
        let want: Vec<f64> = (0..SIZE).map(|i| column(i).iter().sum()).collect();
        let near = |i: usize| column(i).iter().map(|v| v.abs()).sum::<f64>() * 1e-5 + 1e-7;
        self.check_f32("rms_norm_backward_weight", &gw, &want, &near);

        let gx = self.act(&old, &SHAPE);
        self.engine
            .rms_norm_backward_beta(self.ctx, &tx, &tweight, &tgrad, (&gx, 1.0), None, EPS);
        let want: Vec<f64> = (0..ROWS * SIZE)
            .map(|i| old_loaded[i] + norm_gradient[i])
            .collect();
        let near = |i: usize| (terms(i) + old_loaded[i].abs()) * 1e-5;
        self.check("rms_norm_backward", &gx, &want, Bound::Near(&near));

        // LayerNorm, from statistics the reference shares with the kernel.
        let host_stats: Vec<(f32, f32)> = x
            .chunks(SIZE)
            .map(|row| {
                let (mean, rstd, _) = moments(row, eps);
                (mean as f32, rstd as f32)
            })
            .collect();
        let flat: Vec<f32> = host_stats.iter().flat_map(|&(m, r)| [m, r]).collect();
        let tstats = UnifiedTensor::new(self.ctx, &flat, &[ROWS, 2]);
        let xhat: Vec<f64> = (0..ROWS * SIZE)
            .map(|i| {
                let (mean, rstd) = host_stats[i / SIZE];
                (x[i] - f64::from(mean)) * f64::from(rstd)
            })
            .collect();
        let gws: Vec<f64> = (0..ROWS * SIZE).map(|i| grad[i] * w[i % SIZE]).collect();
        let sums: Vec<[f64; 4]> = (0..ROWS)
            .map(|r| {
                let at = r * SIZE..(r + 1) * SIZE;
                let n = SIZE as f64;
                [
                    at.clone().map(|i| gws[i]).sum::<f64>() / n,
                    at.clone().map(|i| gws[i] * xhat[i]).sum::<f64>() / n,
                    at.clone().map(|i| gws[i].abs()).sum::<f64>() / n,
                    at.map(|i| (gws[i] * xhat[i]).abs()).sum::<f64>() / n,
                ]
            })
            .collect();
        let want: Vec<f64> = (0..ROWS * SIZE)
            .map(|i| {
                let rstd = f64::from(host_stats[i / SIZE].1);
                let [s1, s2, _, _] = sums[i / SIZE];
                rstd * (gws[i] - s1 - xhat[i] * s2)
            })
            .collect();
        let near = |i: usize| {
            let rstd = f64::from(host_stats[i / SIZE].1);
            let [_, _, a1, a2] = sums[i / SIZE];
            rstd * (gws[i].abs() + a1 + xhat[i].abs() * a2) * 1e-5
        };
        let affine_w: Vec<f64> = (0..SIZE)
            .map(|i| {
                (0..ROWS)
                    .map(|r| grad[r * SIZE + i] * xhat[r * SIZE + i])
                    .sum()
            })
            .collect();
        let affine_b: Vec<f64> = (0..SIZE)
            .map(|i| (0..ROWS).map(|r| grad[r * SIZE + i]).sum())
            .collect();
        let near_w = |i: usize| {
            (0..ROWS)
                .map(|r| {
                    let (mean, rstd) = host_stats[r];
                    let spread = x[r * SIZE + i].abs() + f64::from(mean).abs();
                    grad[r * SIZE + i].abs() * spread * f64::from(rstd)
                })
                .sum::<f64>()
                * 1e-5
                + 1e-7
        };
        let near_b = |i: usize| (0..ROWS).map(|r| grad[r * SIZE + i].abs()).sum::<f64>() * 1e-6;

        for frozen_weight in [false, true] {
            let gx = self.out(&SHAPE);
            let gw = UnifiedTensor::empty(self.ctx, &[SIZE]);
            let gb = UnifiedTensor::empty(self.ctx, &[SIZE]);
            self.engine.layer_norm_backward(
                self.ctx,
                &tx,
                &tweight,
                &tgrad,
                &tstats,
                &gx,
                (!frozen_weight).then_some(&gw),
                Some(&gb),
            );
            self.check("layer_norm_backward", &gx, &want, Bound::Near(&near));
            if !frozen_weight {
                self.check_f32("layer_norm_backward_affine", &gw, &affine_w, &near_w);
            }
            self.check_f32("layer_norm_backward_affine", &gb, &affine_b, &near_b);
        }
    }

    /// Softmax over rows, and the losses. What goes in and the gradients are
    /// activations; the losses themselves stay f32.
    fn softmax_and_losses(&mut self) {
        const ROWS: usize = 5;
        const SIZE: usize = 517;
        const SHAPE: [usize; 2] = [ROWS, SIZE];

        let x = row_values(ROWS, SIZE, 21);
        let tx = self.act(&x, &SHAPE);
        let probabilities: Vec<f64> = loaded(&x).chunks(SIZE).flat_map(softmax).collect();
        let out = self.out(&SHAPE);
        self.engine.softmax(self.ctx, &tx, &out);
        self.check("softmax", &out, &probabilities, Bound::Near(&|_| 0.0));

        let grad = small(ROWS * SIZE, 22);
        let p: Vec<f32> = probabilities.iter().map(|&p| p as f32).collect();
        let (tgrad, tp) = (self.act(&grad, &SHAPE), self.act(&p, &SHAPE));
        let (grad, p) = (loaded(&grad), loaded(&p));
        // Per row: the dot product and the size of its terms.
        let dots: Vec<(f64, f64)> = (0..ROWS)
            .map(|r| {
                let terms = (r * SIZE..(r + 1) * SIZE).map(|i| grad[i] * p[i]);
                (terms.clone().sum(), terms.map(f64::abs).sum())
            })
            .collect();
        let gi = self.out(&SHAPE);
        self.engine.softmax_backward(self.ctx, &tgrad, &tp, &gi);
        let want: Vec<f64> = (0..ROWS * SIZE)
            .map(|i| p[i] * (grad[i] - dots[i / SIZE].0))
            .collect();
        let near = |i: usize| p[i].abs() * (grad[i].abs() + dots[i / SIZE].1) * 1e-5;
        self.check("softmax_backward", &gi, &want, Bound::Near(&near));

        let (pred, target) = (values(N, 23), values(N, 24));
        let (tpred, ttarget) = (self.act(&pred, &[N]), self.act(&target, &[N]));
        let diff: Vec<f64> = loaded(&pred)
            .iter()
            .zip(loaded(&target))
            .map(|(p, t)| p - t)
            .collect();
        let losses = UnifiedTensor::empty(self.ctx, &[N]);
        self.engine.mse_loss(self.ctx, &tpred, &ttarget, &losses);
        let want: Vec<f64> = diff.iter().map(|d| 0.5 * d * d).collect();
        self.check_f32("mse_loss", &losses, &want, &|i| want[i] * 1e-6);
        let gi = self.out(&[N]);
        self.engine
            .mse_loss_backward(self.ctx, &tpred, &ttarget, &gi);
        self.check("mse_loss_backward", &gi, &diff, Bound::Same);

        // One vector of logits, the target in the second stride of the lanes.
        const TARGET: usize = 300;
        let logits = small(SIZE, 25);
        let tlogits = self.act(&logits, &[SIZE]);
        let logits = loaded(&logits);
        let loss = UnifiedTensor::empty(self.ctx, &[1]);
        self.engine
            .cross_entropy_loss(self.ctx, &tlogits, TARGET as u32, &loss);
        let want = log_sum_exp(&logits) - logits[TARGET];
        self.check_f32("cross_entropy_loss", &loss, &[want], &|_| 1e-5);
        let gi = self.out(&[SIZE]);
        self.engine
            .cross_entropy_backward(self.ctx, &tlogits, TARGET as u32, &gi);
        let mut want = softmax(&logits);
        want[TARGET] -= 1.0;
        self.check("cross_entropy_backward", &gi, &want, Bound::Near(&|_| 1e-6));

        // Rows of logits, two of them outside the loss.
        let targets = [3, MASKED_CE_SKIP, 516, 260, MASKED_CE_SKIP];
        let weights = [0.5f32, 1.0, 0.25, 2.0, 1.0];
        let logits = small(ROWS * SIZE, 26);
        let tlogits = self.act(&logits, &SHAPE);
        let logits = loaded(&logits);
        let ids: Vec<f32> = targets.iter().map(|&t| f32::from_bits(t)).collect();
        let tids = UnifiedTensor::new(self.ctx, &ids, &[ROWS]);
        let tweights = UnifiedTensor::new(self.ctx, &weights, &[ROWS]);
        let gi = self.out(&SHAPE);
        let losses = UnifiedTensor::empty(self.ctx, &[ROWS]);
        self.engine
            .masked_cross_entropy_weighted(self.ctx, &tlogits, &tids, &tweights, &gi, &losses);
        let mut grads = vec![0.0; ROWS * SIZE];
        let mut row_losses = [0.0; ROWS];
        for (r, (row, &target)) in logits.chunks(SIZE).zip(&targets).enumerate() {
            if target == MASKED_CE_SKIP {
                continue;
            }
            let target = target as usize;
            row_losses[r] = log_sum_exp(row) - row[target];
            let mut p = softmax(row);
            p[target] -= 1.0;
            for (g, p) in grads[r * SIZE..(r + 1) * SIZE].iter_mut().zip(p) {
                *g = p * f64::from(weights[r]);
            }
        }
        self.check("masked_cross_entropy", &gi, &grads, Bound::Near(&|_| 1e-6));
        self.check_f32("masked_cross_entropy", &losses, &row_losses, &|_| 1e-5);
    }

    /// The depthwise convolution over channels longer than a workgroup, and
    /// its backward pass.
    fn convolutions(&mut self) {
        const DIM: usize = 5;
        const SEQ: usize = 517;
        const SHAPE: [usize; 2] = [DIM, SEQ];

        let weight = values(DIM * 3, 27);
        let bias = values(DIM, 28);
        let tweight = UnifiedTensor::new(self.ctx, &weight, &[DIM, 3]);
        let tbias = UnifiedTensor::new(self.ctx, &bias, &[DIM]);
        let w = |d: usize, k: usize| f64::from(weight[d * 3 + k]);
        let (x, grad) = (small(DIM * SEQ, 29), small(DIM * SEQ, 30));
        let (tx, tgrad) = (self.act(&x, &SHAPE), self.act(&grad, &SHAPE));
        let (x, grad) = (loaded(&x), loaded(&grad));
        let (x, grad): (&[f64], &[f64]) = (&x, &grad);
        // Element s + k - 1 of a channel, where there is one.
        let around = |v: &[f64], d: usize, s: usize, k: usize| -> f64 {
            (s + k)
                .checked_sub(1)
                .filter(|&at| at < SEQ)
                .map_or(0.0, |at| v[d * SEQ + at])
        };

        let out = self.out(&SHAPE);
        self.engine.conv1d(self.ctx, &tx, &tweight, &tbias, &out);
        let terms = |i: usize| {
            let (d, s) = (i / SEQ, i % SEQ);
            (0..3).map(move |k| around(x, d, s, k) * w(d, k))
        };
        let want: Vec<f64> = (0..DIM * SEQ)
            .map(|i| f64::from(bias[i / SEQ]) + terms(i).sum::<f64>())
            .collect();
        let near = |i: usize| {
            (f64::from(bias[i / SEQ]).abs() + terms(i).map(f64::abs).sum::<f64>()) * 1e-6
        };
        self.check("conv1d", &out, &want, Bound::Near(&near));

        let gx = self.out(&SHAPE);
        let gw = UnifiedTensor::empty(self.ctx, &[DIM, 3]);
        let gb = UnifiedTensor::empty(self.ctx, &[DIM]);
        self.engine
            .conv1d_backward(self.ctx, &tx, &tweight, &tgrad, &gx, &gw, &gb);
        // gx[d, s] = sum over k of g[d, s + 1 - k] * w[d, k].
        let into = |i: usize| {
            let (d, s) = (i / SEQ, i % SEQ);
            (0..3).map(move |k| around(grad, d, s, 2 - k) * w(d, k))
        };
        let want: Vec<f64> = (0..DIM * SEQ).map(|i| into(i).sum()).collect();
        let near = |i: usize| into(i).map(f64::abs).sum::<f64>() * 1e-6;
        self.check("conv1d_backward", &gx, &want, Bound::Near(&near));
        let weight_terms = |i: usize| {
            let (d, k) = (i / 3, i % 3);
            (0..SEQ).map(move |s| grad[d * SEQ + s] * around(x, d, s, k))
        };
        let want: Vec<f64> = (0..DIM * 3).map(|i| weight_terms(i).sum()).collect();
        let near = |i: usize| weight_terms(i).map(f64::abs).sum::<f64>() * 1e-5;
        self.check_f32("conv1d_backward", &gw, &want, &near);
        let channel = |d: usize| grad[d * SEQ..(d + 1) * SEQ].iter();
        let want: Vec<f64> = (0..DIM).map(|d| channel(d).sum()).collect();
        let near = |d: usize| channel(d).map(|g| g.abs()).sum::<f64>() * 1e-5;
        self.check_f32("conv1d_backward", &gb, &want, &near);
    }

    /// `top_k` and `argmax_rows` on f16 logits, with the ties, signed zeros
    /// and NaNs that their two orders treat differently.
    fn selections(&mut self) {
        const ROWS: usize = 5;
        // Odd, so rows start in either half of a word.
        const SIZE: usize = 517;
        const K: usize = 9;

        let data = values(SIZE, 31);
        let x = loaded(&data);
        let out = UnifiedTensor::empty(self.ctx, &[K]);
        let tx = self.act(&data, &[SIZE]);
        self.engine.top_k(self.ctx, &tx, &out, K as u32);
        // Larger first, then the lower index; the two zeros are equal.
        let mut order: Vec<u32> = (0..SIZE as u32).collect();
        order.sort_by(|&a, &b| {
            let by_value = x[b as usize].partial_cmp(&x[a as usize]).unwrap();
            by_value.then(a.cmp(&b))
        });
        self.check_indices("top_k", &out, &order[..K]);

        let mut halves: Vec<u16> = values(ROWS * SIZE, 32)
            .iter()
            .map(|&v| f16::from_f32(v).to_bits())
            .collect();
        // A NaN with its sign bit clear is the largest value, one with the bit
        // set the smallest.
        halves[SIZE + 300] = 0x7e00;
        halves[2 * SIZE + 300] = 0xfe00;
        // A row of negative zeros but for one positive zero, which is larger.
        halves[3 * SIZE..4 * SIZE].fill(0x8000);
        halves[3 * SIZE + 259] = 0x0000;
        // A row of equal values: the last wins.
        halves[4 * SIZE..].fill(0xbc00);
        let logits = UnifiedTensor::from_f16_bits(self.ctx, &halves, &[ROWS, SIZE]);
        let out = UnifiedTensor::empty(self.ctx, &[ROWS]);
        self.engine.argmax_rows(self.ctx, &logits, &out);
        let want: Vec<u32> = halves
            .chunks(SIZE)
            .map(|row| {
                let value = |i: &usize| f16::from_bits(row[*i]);
                let largest = (0..SIZE).max_by(|a, b| value(a).total_cmp(&value(b)));
                largest.unwrap() as u32
            })
            .collect();
        assert_eq!(want[1], 300, "the reference finds the NaN");
        assert_eq!(want[3..], [259, SIZE as u32 - 1]);
        self.check_indices("argmax_rows", &out, &want);
    }

    /// `gradient_scale` in place, by a factor that takes some values out of
    /// range and by one whose products need rounding.
    fn scaling(&mut self) {
        for factor in [100.0f32, 1.0 / 3.0] {
            let data = values(N, 33);
            let grad = self.act(&data, &[N]);
            self.engine.gradient_scale(self.ctx, &grad, factor);
            // A half times an f32 is exact in f64, so `stored` rounds it to
            // f32 as the kernel does and then as its store does.
            let want: Vec<f64> = loaded(&data)
                .iter()
                .map(|&x| x * f64::from(factor))
                .collect();
            self.check("gradient_scale", &grad, &want, Bound::Same);
        }
    }

    /// `pack_columns` of sources with odd element counts.
    fn packing(&mut self) {
        const ROWS: usize = 37;
        const WIDTHS: [usize; 3] = [3, 5, 1];
        let data: Vec<Vec<f32>> = (34..)
            .zip(WIDTHS)
            .map(|(seed, width)| values(ROWS * width, seed))
            .collect();
        let sources: Vec<UnifiedTensor> = data
            .iter()
            .zip(WIDTHS)
            .map(|(data, width)| self.act(data, &[ROWS, width]))
            .collect();
        let sources: Vec<&UnifiedTensor> = sources.iter().collect();
        let out = self.out(&[ROWS, 9]);
        self.engine.pack_columns(self.ctx, &sources, &out).unwrap();
        let mut want = Vec::new();
        for row in 0..ROWS {
            for (data, width) in data.iter().zip(WIDTHS) {
                want.extend(loaded(&data[row * width..(row + 1) * width]));
            }
        }
        self.check("pack_columns", &out, &want, Bound::Same);
    }

    /// The embedding lookup and its gradient, with an f32 table (a parameter)
    /// and with an f16 one (rows of activations).
    fn embeddings(&mut self) {
        const VOCAB: usize = 11;
        const HIDDEN: usize = 67;
        // 11 and 42 are outside the table; 9 rows of 67 are an odd count.
        let ids: [u32; 9] = [3, 0, 10, 3, 11, 7, 3, 42, 0];
        let n = ids.len();
        let tids = UnifiedTensor::from_u32(self.ctx, &ids, &[n]);
        let table = values(VOCAB * HIDDEN, 40);
        // The row of `table` each id names, or zeros.
        let gathered = |table: &[f64]| -> Vec<f64> {
            ids.iter()
                .flat_map(|&id| {
                    let row = table.chunks(HIDDEN).nth(id as usize);
                    row.map_or_else(|| vec![0.0; HIDDEN], <[f64]>::to_vec)
                })
                .collect()
        };

        let parameter = UnifiedTensor::new(self.ctx, &table, &[VOCAB, HIDDEN]);
        let out = self.out(&[n, HIDDEN]);
        self.engine
            .embedding_gather(self.ctx, &parameter, &tids, &out);
        let exact: Vec<f64> = table.iter().map(|&v| f64::from(v)).collect();
        self.check("embedding_gather", &out, &gathered(&exact), Bound::Same);

        let rows = self.act(&table, &[VOCAB, HIDDEN]);
        let out = self.out(&[n, HIDDEN]);
        self.engine.embedding_gather(self.ctx, &rows, &tids, &out);
        let want = gathered(&loaded(&table));
        self.check("embedding_gather_act", &out, &want, Bound::Same);

        let grad = values(n * HIDDEN, 41);
        let tgrad = self.act(&grad, &[n, HIDDEN]);
        let (index, slots) = ComputeEngine::embedding_scatter_index(&ids, VOCAB);
        let tindex = UnifiedTensor::from_u32(self.ctx, &index, &[index.len()]);
        // The sums the kernels make: in f32, in position order.
        let mut sums = vec![0.0f32; VOCAB * HIDDEN];
        for (row, &id) in grad.chunks(HIDDEN).zip(&ids) {
            if let Some(sum) = sums.chunks_mut(HIDDEN).nth(id as usize) {
                for (s, &g) in sum.iter_mut().zip(row) {
                    *s += f16::from_f32(g).to_f32();
                }
            }
        }
        let want: Vec<f64> = sums.iter().map(|&s| f64::from(s)).collect();
        let table_grad = UnifiedTensor::empty(self.ctx, &[VOCAB, HIDDEN]);
        self.engine
            .embedding_scatter(self.ctx, &tgrad, &tindex, slots, &table_grad);
        self.check_f32("embedding_scatter", &table_grad, &want, &|_| 0.0);
        let table_grad = self.out(&[VOCAB, HIDDEN]);
        self.engine
            .embedding_scatter(self.ctx, &tgrad, &tindex, slots, &table_grad);
        self.check("embedding_scatter_act", &table_grad, &want, Bound::Same);
    }

    /// The two casts, against `half`: the store to f16 is its rounding, with
    /// infinity for every size above 65504.
    fn casts(&mut self) {
        let data = cast_inputs();
        let wide = UnifiedTensor::new(self.ctx, &data, &[data.len()]);
        let out = self.out(&[data.len()]);
        self.engine.cast_to_f16(self.ctx, &wide, &out).unwrap();
        let want: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
        self.check("cast_f32_to_f16", &out, &want, Bound::Same);

        // Every half, and an odd number of them around the largest.
        let all: Vec<u16> = (0..=u16::MAX).collect();
        for part in [&all[..], &all[0x7b00..0x7b00 + N]] {
            let halves = UnifiedTensor::from_f16_bits(self.ctx, part, &[part.len()]);
            let out = UnifiedTensor::empty(self.ctx, &[part.len()]);
            self.engine.cast_to_f32(self.ctx, &halves, &out).unwrap();
            let got = pollster::block_on(out.to_vec(self.ctx)).unwrap();
            assert_eq!(got.len(), part.len());
            // Bit for bit, so that the sign of zero counts.
            let wrong = part
                .iter()
                .zip(&got)
                .filter(|&(&bits, got)| {
                    let want = f16::from_bits(bits).to_f32();
                    if want.is_nan() {
                        !got.is_nan()
                    } else {
                        got.to_bits() != want.to_bits()
                    }
                })
                .count();
            if wrong != 0 {
                self.wrong
                    .push(format!("cast_f16_to_f32: {wrong} of {} wrong", part.len()));
            }
        }
        self.ran.push("cast_f16_to_f32");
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

    /// RoPE in place and out of place. Each pair is within the error of the
    /// kernel's f32 sine and cosine, 2^-11 each (WGSL), of the f64 rotation.
    fn rotations(&mut self) {
        // Nine tokens of three heads, from position 5.
        const SHAPE: [usize; 4] = [1, 9, 3, 6];
        const POS: usize = 5;
        const THETA: f32 = 10000.0;
        let [_, _, heads, head_dim] = SHAPE;
        let x = values(SHAPE.iter().product(), 61);
        let a = loaded(&x);
        let (mut want, mut err) = (vec![0.0; a.len()], vec![0.0; a.len()]);
        for row in 0..a.len() / head_dim {
            let at = (POS + row / heads) as f64;
            for d in 0..head_dim / 2 {
                let freq = f64::from(THETA).powf(-2.0 * d as f64 / head_dim as f64);
                let (sin, cos) = (at * freq).sin_cos();
                let (i, j) = (row * head_dim + d, row * head_dim + head_dim / 2 + d);
                want[i] = a[i] * cos - a[j] * sin;
                want[j] = a[i] * sin + a[j] * cos;
                (err[i], err[j]) = (
                    1e-3 * (a[i].abs() + a[j].abs()),
                    1e-3 * (a[i].abs() + a[j].abs()),
                );
            }
        }
        let tensor = self.act(&x, &SHAPE);
        self.engine
            .rope_theta(self.ctx, &tensor, head_dim, POS, THETA);
        self.check("rope", &tensor, &want, Bound::Near(&|i| err[i]));
        let (src, out) = (self.act(&x, &SHAPE), self.out(&SHAPE));
        self.engine
            .rope_theta_to(self.ctx, (&src, &out), head_dim, POS, THETA);
        self.check("rope_out", &out, &want, Bound::Near(&|i| err[i]));
    }
}

/// The entry points the 16-bit module has for activations: those of
/// kernels.wgsl that reach the activation storage, and all of act16_extra.wgsl.
fn activation_kernels() -> Vec<&'static str> {
    // The name and body of every entry point of `wgsl`.
    fn entry_points(wgsl: &'static str) -> impl Iterator<Item = (&'static str, &'static str)> {
        wgsl.split("\n@compute").skip(1).filter_map(|chunk| {
            let (_, function) = chunk.split_once("\nfn ")?;
            let (body, _) = function.split_once("\n}")?;
            let (name, _) = body.split_once('(')?;
            Some((name, body))
        })
    }
    let uses = ["act_load(", "act_store(", "act_argmax_key("];
    entry_points(include_str!("../src/shaders/kernels.wgsl"))
        .filter(|(_, body)| uses.iter().any(|call| body.contains(call)))
        .chain(entry_points(include_str!(
            "../src/shaders/act16_extra.wgsl"
        )))
        .map(|(name, _)| name)
        .collect()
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
        cases.norms();
        cases.norm_gradients();
        cases.softmax_and_losses();
        cases.convolutions();
        cases.selections();
        cases.scaling();
        cases.packing();
        cases.embeddings();
        cases.casts();
        cases.exp_gates();
        cases.rotations();
        assert!(engine.act16_module_built());
        assert!(
            cases.wrong.is_empty(),
            "immediates {}:\n{}",
            engine.uses_immediates(),
            cases.wrong.join("\n")
        );
        // Every 16-bit kernel ran a case, so none can be skipped in silence.
        let (mut ran, mut kernels) = (cases.ran, activation_kernels());
        ran.sort_unstable();
        kernels.sort_unstable();
        assert_eq!(ran, kernels);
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

        // A row of ones has a root mean square of exactly 1, so RMSNorm stores
        // the f32 weight itself.
        let weight = [1e6, -1e6, 65504.0, tiny, -0.0, f32::NAN];
        let tweight = UnifiedTensor::new(&ctx, &weight, &[6]);
        let out = cases.out(&[1, 6]);
        engine.rms_norm_eps(&ctx, &cases.act(&[1.0; 6], &[1, 6]), &tweight, &out, 0.0);
        let got = cases.halves(&out);
        assert_eq!(
            got[..5],
            [0x7c00, 0xfc00, 0x7bff, 0x0001, 0x8000],
            "rms_norm"
        );
        assert!(
            f16::from_bits(got[5]).is_nan(),
            "rms_norm NaN: {:#06x}",
            got[5]
        );

        // The cast, and the cast back to f32.
        let a = [1e6, -1e6, 65504.0, tiny, -0.0, f32::NAN];
        let out = cases.out(&[6]);
        engine
            .cast_to_f16(&ctx, &UnifiedTensor::new(&ctx, &a, &[6]), &out)
            .unwrap();
        let got = cases.halves(&out);
        assert_eq!(
            got[..5],
            [0x7c00, 0xfc00, 0x7bff, 0x0001, 0x8000],
            "cast_f32_to_f16"
        );
        assert!(f16::from_bits(got[5]).is_nan(), "cast NaN: {:#06x}", got[5]);
        let back = UnifiedTensor::empty(&ctx, &[6]);
        engine.cast_to_f32(&ctx, &out, &back).unwrap();
        let got = pollster::block_on(back.to_vec(&ctx)).unwrap();
        let bits: Vec<u32> = got[..5].iter().map(|v| v.to_bits()).collect();
        let want = [f32::INFINITY, f32::NEG_INFINITY, 65504.0, tiny, -0.0];
        assert_eq!(bits, want.map(f32::to_bits), "cast_f16_to_f32");
        assert!(got[5].is_nan(), "cast back NaN: {}", got[5]);
    }
}

/// The message of the panic of `call`, or `None` when it returns.
fn refusal_of(call: impl FnOnce()) -> Option<String> {
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)).err()?;
    Some(panic.downcast_ref::<String>().cloned().unwrap_or_default())
}

/// The message of the panic with which the engine refuses `call`.
fn refusal(call: impl FnOnce()) -> String {
    refusal_of(call).unwrap_or_else(|| panic!("the call ran instead of refusing"))
}

/// A request for 16-bit work that the engine cannot do is refused as it refuses
/// operands of the wrong shape: a panic, or the error of a method that returns
/// one. This runs on any GPU.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn a_16_bit_request_the_engine_cannot_do_is_refused() {
    let _lock = gpu_lock::lock();
    let ctx = pollster::block_on(WgpuContext::new());
    let wide = UnifiedTensor::new(&ctx, &[1.0; 4], &[4]);
    let half = UnifiedTensor::from_f16_bits(&ctx, &[0x3c00; 4], &[4]);
    let out = UnifiedTensor::zeros_f16(&ctx, &[4]);
    let sum = UnifiedTensor::empty(&ctx, &[4]);
    // For pack_columns, which takes matrices.
    let square = UnifiedTensor::zeros_f16(&ctx, &[2, 2]);
    let wide_square = UnifiedTensor::new(&ctx, &[1.0; 4], &[2, 2]);

    // As on a device without SHADER_F16.
    let engine = ComputeEngine::new(&ctx).without_shader_f16();
    let why = refusal(|| engine.add(&ctx, &half, &half, &out));
    assert!(why.contains("SHADER_F16"), "add: {why}");
    let why = refusal(|| engine.gradient_scale(&ctx, &half, 2.0));
    assert!(why.contains("SHADER_F16"), "gradient_scale: {why}");
    for why in [
        engine.cast_to_f16(&ctx, &wide, &out),
        engine.cast_to_f32(&ctx, &half, &sum),
        engine.pack_columns(&ctx, &[&square], &UnifiedTensor::zeros_f16(&ctx, &[2, 2])),
    ] {
        assert!(
            why.clone().is_err_and(|e| e.contains("SHADER_F16")),
            "{why:?}"
        );
    }
    // The 16-bit module was never built, and f32 work goes on.
    assert!(!engine.act16_module_built());
    engine.add(&ctx, &wide, &wide, &sum);
    assert_eq!(pollster::block_on(sum.to_vec(&ctx)).unwrap(), [2.0; 4]);
    assert!(!engine.act16_module_built());

    // Operands a cast cannot take, on any device.
    let engine = ComputeEngine::new(&ctx);
    let three = UnifiedTensor::zeros_f16(&ctx, &[3]);
    assert!(engine.cast_to_f16(&ctx, &half, &out).is_err());
    assert!(engine.cast_to_f16(&ctx, &wide, &sum).is_err());
    assert!(engine.cast_to_f16(&ctx, &wide, &three).is_err());
    assert!(engine.cast_to_f32(&ctx, &wide, &sum).is_err());
    if !has_f16(&ctx) {
        return;
    }
    // Operands of two dtypes, and a frozen f16 weight beside activations.
    let why = refusal(|| engine.add(&ctx, &half, &wide, &out));
    assert!(why.contains("all f16 or all f32"), "add: {why}");
    let why = refusal(|| engine.rms_norm_eps(&ctx, &half, &half, &out, 1e-5));
    assert!(why.contains("must be f32"), "rms_norm: {why}");
    let packed = UnifiedTensor::zeros_f16(&ctx, &[2, 2]);
    let why = engine.pack_columns(&ctx, &[&wide_square], &packed);
    assert!(why.clone().is_err_and(|e| e.contains("f16")), "{why:?}");
    assert!(!engine.act16_module_built());
}

/// Counts that end half way through a word, through add, copy and readback.
/// `zeros_f16` and `from_f16_bits` hold such a tensor padded to a whole word;
/// `empty_with_dtype` sizes it to its values.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn odd_counts_go_through_add_copy_and_readback() {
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
        for n in [1, 3, 5, 257] {
            // Quarters below 100, whose sums are exact and never zero.
            let a: Vec<f32> = (0..n).map(|i| (i % 97) as f32 + 0.25).collect();
            let b: Vec<f32> = (0..n).map(|i| (i % 5) as f32 - 2.5).collect();
            let sum: Vec<u16> = a
                .iter()
                .zip(&b)
                .map(|(a, b)| f16::from_f32(a + b).to_bits())
                .collect();
            let (ta, tb) = (cases.act(&a, &[n]), cases.act(&b, &[n]));
            let out = cases.out(&[n]);
            engine.add(&ctx, &ta, &tb, &out);
            assert_eq!(cases.halves(&out), sum, "add of {n}");
            let copy = cases.out(&[n]);
            engine.copy_tensor(&ctx, &out, &copy, 0);
            assert_eq!(cases.halves(&copy), sum, "copy of {n}");

            // The same through tensors sized to their values: add into one,
            // copy it, add from the copy, and copy it to the end of a longer
            // tensor.
            let bare = || UnifiedTensor::empty_with_dtype(&ctx, &[n], DType::FP16);
            let (first, second) = (bare(), bare());
            engine.add(&ctx, &ta, &tb, &first);
            engine.copy_tensor(&ctx, &first, &second, 0);
            let back = cases.out(&[n]);
            engine.add(&ctx, &second, &cases.out(&[n]), &back);
            assert_eq!(cases.halves(&back), sum, "bare tensors of {n}");
            let longer = cases.out(&[n + 2]);
            engine.copy_tensor(&ctx, &second, &longer, 4);
            let got = cases.halves(&longer);
            assert_eq!(got[..2], [0, 0], "before the copy, {n}");
            assert_eq!(got[2..], sum, "copy to the end, {n}");
        }
    }
}

/// A tensor sized to an odd number of halves has no whole number of words,
/// which a readback copies.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn a_bare_f16_tensor_of_an_odd_count_reads_back() {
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
        for n in [1, 3, 5, 257] {
            let a = cases.act(&vec![1.5; n], &[n]);
            let out = UnifiedTensor::empty_with_dtype(&ctx, &[n], DType::FP16);
            engine.add(&ctx, &a, &a, &out);
            // 3.0 in every element.
            assert_eq!(cases.halves(&out), vec![0x4200; n]);
        }
    }
}

/// Fills the buffer of `tensor` with `data`, the bytes of its values, and then
/// with `poison` to its end. The buffer has to be larger than the values, as a
/// pooled one of most sizes is.
fn fill_with_poison(ctx: &WgpuContext, tensor: &UnifiedTensor, data: &[u8], poison: &[u8]) {
    let size = tensor.buffer().size() as usize;
    assert!(size > data.len(), "no padding to poison");
    let mut bytes = data.to_vec();
    while bytes.len() < size {
        bytes.extend_from_slice(poison);
    }
    // Whatever was recorded for a buffer the pool hands out again runs first.
    ctx.flush();
    ctx.queue.write_buffer(tensor.buffer(), 0, &bytes);
}

/// The words of the whole buffer of `tensor`.
fn buffer_words(ctx: &WgpuContext, engine: &ComputeEngine, tensor: &UnifiedTensor) -> Vec<u32> {
    let size = tensor.buffer().size() as usize;
    let all = UnifiedTensor::empty(ctx, &[size / 4]);
    engine.copy_tensor_slice(ctx, tensor, 0, &all, 0, size);
    let words = pollster::block_on(all.to_vec(ctx)).unwrap();
    words.iter().map(|word| word.to_bits()).collect()
}

/// The last word of the buffer of `tensor`.
fn last_word(ctx: &WgpuContext, engine: &ComputeEngine, tensor: &UnifiedTensor) -> u32 {
    *buffer_words(ctx, engine, tensor).last().unwrap()
}

/// Every readback of a tensor that ends half way through a word returns its
/// values and a zero in the unused half, where a reused buffer holds old
/// bytes, and a tensor of no values reads back as nothing. No kernel but a copy
/// runs, so this needs no 16-bit shader floats.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn readbacks_never_return_padding() {
    let _lock = gpu_lock::lock();
    let bits = |words: &[f32]| -> Vec<u32> { words.iter().map(|w| w.to_bits()).collect() };
    let packed = |halves: &[u16]| -> Vec<u32> {
        halves
            .chunks(2)
            .map(|pair| u32::from(pair[0]) | u32::from(pair.get(1).copied().unwrap_or(0)) << 16)
            .collect()
    };
    for (ctx, engine) in engines() {
        // Odd counts in pooled buffers, with infinity from their end on.
        let tensors: Vec<(UnifiedTensor, Vec<u16>)> = [1, 3, 5, 257]
            .iter()
            .map(|&n| {
                let halves: Vec<u16> = (0..n)
                    .map(|i| f16::from_f32(i as f32 + 0.5).to_bits())
                    .collect();
                let tensor = UnifiedTensor::empty_with_dtype(&ctx, &[n], DType::FP16);
                let data = bytemuck::cast_slice(&halves);
                fill_with_poison(&ctx, &tensor, data, &0x7c00u16.to_le_bytes());
                // The poison shares the word of the last value.
                assert_eq!(buffer_words(&ctx, &engine, &tensor)[n / 2] >> 16, 0x7c00);
                (tensor, halves)
            })
            .collect();
        for (tensor, halves) in &tensors {
            let (n, want) = (halves.len(), packed(halves));
            let back = pollster::block_on(tensor.to_vec(&ctx)).unwrap();
            assert_eq!(bits(&back), want, "to_vec of {n}");
            let started = tensor.start_readback(&ctx).finish(&ctx).unwrap();
            assert_eq!(bits(&started), want, "start_readback of {n}");
            let widened = pollster::block_on(tensor.to_vec_widened(&ctx)).unwrap();
            let values: Vec<f32> = halves.iter().map(|&h| f16::from_bits(h).to_f32()).collect();
            assert_eq!(widened, values, "to_vec_widened of {n}");
            let parts = [(tensor, usize::MAX)];
            let raw = UnifiedTensor::read_many_prefixes(&ctx, &parts);
            let raw = pollster::block_on(raw).unwrap();
            assert_eq!(raw, [bytemuck::cast_slice::<u16, u8>(halves)], "{n} raw");
        }

        let empties = [
            UnifiedTensor::new(&ctx, &[], &[0]),
            UnifiedTensor::empty(&ctx, &[0]),
            UnifiedTensor::empty_with_dtype(&ctx, &[0], DType::FP16),
            UnifiedTensor::zeros_f16(&ctx, &[0]),
        ];
        for (i, empty) in empties.iter().enumerate() {
            let back = pollster::block_on(empty.to_vec(&ctx)).unwrap();
            assert_eq!(back, [0.0; 0], "to_vec of empty tensor {i}");
            let started = empty.start_readback(&ctx).finish(&ctx).unwrap();
            assert_eq!(started, [0.0; 0], "start_readback of empty tensor {i}");
            let widened = pollster::block_on(empty.to_vec_widened(&ctx)).unwrap();
            assert_eq!(widened, [0.0; 0], "to_vec_widened of empty tensor {i}");
        }

        // Together in one readback, with tensors of no values in between.
        let parts: Vec<&UnifiedTensor> = tensors
            .iter()
            .flat_map(|(tensor, _)| [tensor, &empties[3]])
            .collect();
        let got = pollster::block_on(UnifiedTensor::read_many(&ctx, &parts)).unwrap();
        let want: Vec<Vec<u32>> = tensors
            .iter()
            .flat_map(|(_, halves)| [packed(halves), Vec::new()])
            .collect();
        let got: Vec<Vec<u32>> = got.iter().map(|words| bits(words)).collect();
        assert_eq!(got, want, "read_many");
    }
}

/// `copy_tensor` of f16 values writes those values and no other. A GPU copy
/// moves whole 32-bit words, so the unused half of a source of an odd count may
/// land only past the last value of `dst`. A copy that would need it elsewhere,
/// or that starts inside a word, is refused before anything is recorded. Only
/// copies run, so this needs no 16-bit shader floats.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn copy_tensor_of_f16_writes_only_the_copied_values() {
    let _lock = gpu_lock::lock();
    // The values of src, whether it is sized to them alone, the values of dst,
    // the byte offset, and whether a GPU can make the copy.
    let cases = [
        (3, false, 8, 0, false),
        (3, true, 8, 0, false),
        (3, false, 7, 8, true),
        (3, true, 7, 8, true),
        (3, false, 3, 0, true),
        (2, false, 8, 4, true),
        (2, false, 8, 6, false),
        (3, false, 8, 10, false),
    ];
    let mut wrong = Vec::new();
    for case @ (n, bare, room, at, fits) in cases {
        // A device each, since a copy that wgpu rejects ends in a panic.
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::new(&ctx);
        let values: Vec<f32> = (0..n).map(|i| 100.0 + i as f32).collect();
        let src = if bare {
            UnifiedTensor::empty_with_dtype(&ctx, &[n], DType::FP16)
        } else {
            UnifiedTensor::from_f32_as_f16(&ctx, &values, &[n])
        };
        // Infinity in the half past an odd count, which dst must never show.
        if n % 2 == 1 {
            let halves: Vec<u16> = values.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
            let data = bytemuck::cast_slice(&halves);
            fill_with_poison(&ctx, &src, data, &0x7c00u16.to_le_bytes());
        }
        let old: Vec<f32> = (1..=room).map(|i| i as f32).collect();
        let dst = UnifiedTensor::from_f32_as_f16(&ctx, &old, &[room]);
        let said = refusal_of(|| engine.copy_tensor(&ctx, &src, &dst, at));
        // The readback submits the recorded copy.
        let mut got = Vec::new();
        let rejected = refusal_of(|| {
            got = pollster::block_on(dst.to_vec_widened(&ctx)).unwrap();
        });
        let mut want = old;
        if fits {
            want[at / 2..at / 2 + n].copy_from_slice(&values);
        }
        let answered = match &said {
            None => fits,
            Some(why) => !fits && why.contains("32-bit word"),
        };
        if !answered || got != want {
            let rejected = rejected.map_or(String::new(), |why| format!(", wgpu: {why}"));
            wrong.push(format!("{case:?}: refused {said:?}, dst {got:?}{rejected}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Rows of negative logits, with the padding after them poisoned with values
/// above every logit: a kernel that reads past its values picks an index from
/// there. In both modules.
#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn top_k_and_argmax_rows_never_read_padding() {
    let _lock = gpu_lock::lock();
    const ROWS: usize = 5;
    const SIZE: usize = 517;
    const K: usize = 9;
    // Quarters from -26 to -1, exact in f16, with each value several times.
    let logits: Vec<f32> = (0..ROWS * SIZE)
        .map(|i| -1.0 - ((i * 37) % 101) as f32 / 4.0)
        .collect();
    let halves: Vec<u16> = logits.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    // Larger first, then the lower index.
    let mut top: Vec<u32> = (0..SIZE as u32).collect();
    top.sort_by(|&a, &b| {
        let by_value = logits[b as usize].total_cmp(&logits[a as usize]);
        by_value.then(a.cmp(&b))
    });
    // The last of the largest, as total_cmp and max_by give it.
    let largest: Vec<u32> = logits
        .chunks(SIZE)
        .map(|row| {
            let at = (0..SIZE).max_by(|&a, &b| row[a].total_cmp(&row[b]));
            at.unwrap() as u32
        })
        .collect();

    for (ctx, engine) in engines() {
        let sixteen_too = has_f16(&ctx);
        for sixteen in [false, true] {
            if sixteen && !sixteen_too {
                continue;
            }
            // `n` of the logits as a tensor of `shape`, its padding filled with
            // `poison`, given in f32 and in f16.
            let poisoned = |n: usize, shape: &[usize], poison: (f32, u16)| {
                let (dtype, data, poison) = if sixteen {
                    (
                        DType::FP16,
                        bytemuck::cast_slice::<u16, u8>(&halves[..n]),
                        poison.1.to_le_bytes().to_vec(),
                    )
                } else {
                    (
                        DType::FP32,
                        bytemuck::cast_slice::<f32, u8>(&logits[..n]),
                        poison.0.to_le_bytes().to_vec(),
                    )
                };
                let tensor = UnifiedTensor::empty_with_dtype(&ctx, shape, dtype);
                fill_with_poison(&ctx, &tensor, data, &poison);
                // The poison is in the buffer the kernel will bind.
                let tail = &poison.repeat(4 / poison.len())[..4];
                assert_eq!(
                    last_word(&ctx, &engine, &tensor).to_le_bytes(),
                    tail,
                    "f16 {sixteen}"
                );
                tensor
            };
            let indices = |out: &UnifiedTensor| -> Vec<u32> {
                let words = pollster::block_on(out.to_vec(&ctx)).unwrap();
                words.iter().map(|w| w.to_bits()).collect()
            };

            let x = poisoned(SIZE, &[SIZE], (f32::INFINITY, 0x7c00));
            let out = UnifiedTensor::empty(&ctx, &[K]);
            engine.top_k(&ctx, &x, &out, K as u32);
            assert_eq!(indices(&out), top[..K], "top_k, f16 {sixteen}");

            // A NaN with its sign clear is the largest value of all.
            let nan = (f32::from_bits(0x7fc0_0000), 0x7e00);
            let x = poisoned(ROWS * SIZE, &[ROWS, SIZE], nan);
            let out = UnifiedTensor::empty(&ctx, &[ROWS]);
            engine.argmax_rows(&ctx, &x, &out);
            assert_eq!(indices(&out), largest, "argmax_rows, f16 {sixteen}");
        }
    }
}

/// Needs no GPU: the comparison the cases above use, at the last finite half.
#[test]
fn near_takes_only_the_same_bits_at_infinity() {
    // Infinity is one place from the largest half, and the absolute term here
    // is wider than the distance between the two references.
    let term = |_: usize| 1.0e6_f64;
    let near = Bound::Near(&term);
    for sign in [1.0, -1.0] {
        let (max, past) = (sign * 65504.0, sign * 70000.0);
        let (finite, infinite) = (stored(max), stored(past));
        assert!(agrees(0, finite, max, near), "{sign}");
        assert!(agrees(0, infinite, past, near), "{sign}");
        assert!(
            !agrees(0, finite, past, near),
            "{sign}: finite for infinity"
        );
        assert!(
            !agrees(0, infinite, max, near),
            "{sign}: infinity for finite"
        );
    }
}
