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
enum Bound {
    /// The same bits.
    Same,
    /// At most one unit of f16 apart, or within `abs` of the f64 value.
    Near { abs: f64 },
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

fn agrees(got: u16, want: f64, bound: Bound) -> bool {
    let exact = stored(want);
    if f16::from_bits(exact).is_nan() {
        return f16::from_bits(got).is_nan();
    }
    match bound {
        Bound::Same => got == exact,
        Bound::Near { abs } => {
            let value = f16::from_bits(got);
            !value.is_nan()
                && ((place(got) - place(exact)).abs() <= 1 || (value.to_f64() - want).abs() <= abs)
        }
    }
}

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
    fn check(&mut self, name: &'static str, got: &UnifiedTensor, want: &[f64], bound: Bound) {
        let got = self.halves(got);
        assert_eq!(got.len(), want.len(), "{name}");
        let wrong = got
            .iter()
            .zip(want)
            .enumerate()
            .filter(|(_, (&g, &w))| !agrees(g, w, bound))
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
        let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
        let near = Bound::Near { abs: 1e-6 };

        let out = self.out(&[N]);
        self.engine.silu_gate_fused(self.ctx, &tu, &tg, &out);
        let want: Vec<f64> = (0..N).map(|i| up[i] * sigmoid(up[i]) * gate[i]).collect();
        self.check("silu_gate_fused", &out, &want, near);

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
        self.check("silu_gate_backward", &gu, &want_up, near);
        self.check("silu_gate_backward", &gg, &want_gate, near);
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
