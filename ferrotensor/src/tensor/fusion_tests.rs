//! Op fusion against one dispatch per op and against plain Rust arithmetic.
//!
//! These tests run with `FERROTENSOR_RUN_GPU_TESTS=1` and turn fusion on and
//! off themselves, whatever `FERROTENSOR_FUSION` says. The ops WGSL computes
//! exactly are checked bit for bit against Rust `f32` arithmetic in the same
//! order. The others, whose accuracy WGSL leaves to the GPU, are checked bit
//! for bit against one dispatch per op and within a tolerance against Rust.
#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use std::ops::Deref;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::tests::{shared_gpu, SharedGpu};
use crate::backend::{binary_op, unary_op};
use crate::device::{GroupSummary, CHAIN_NOW_ELEMENTS};
use crate::{no_grad, Device, Tensor};

// ============================================================================
// THE DEVICE
// ============================================================================

/// The shared GPU with fusion on; the switch is put back when dropped.
struct FusedGpu {
    gpu: SharedGpu,
    was: bool,
}

impl FusedGpu {
    /// `None` without `FERROTENSOR_RUN_GPU_TESTS=1`, or on a GPU that cannot
    /// bind the fused kernel.
    fn new() -> Option<Self> {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return None;
        }
        let gpu = shared_gpu();
        let ctx = gpu.gpu_ctx().expect("GPU device");
        if !ctx.engine.has("fused") {
            eprintln!("skipping: this GPU cannot bind enough buffers for the fused kernel");
            return None;
        }
        let was = ctx.fusion();
        ctx.set_fusion(true);
        // No chain an earlier test left unrecorded takes in this test's ops.
        gpu.synchronize();
        Some(Self { gpu, was })
    }

    fn set(&self, on: bool) {
        self.gpu.gpu_ctx().expect("GPU device").set_fusion(on);
    }

    /// The last fused dispatch recorded since the previous call.
    fn last_fused(&self) -> Option<GroupSummary> {
        self.gpu.gpu_ctx().expect("GPU device").last_fused()
    }

    /// Runs `f` with fusion off and then on.
    fn off_and_on<T>(&self, f: impl Fn(&Device) -> T) -> (T, T) {
        self.set(false);
        let off = f(&self.gpu);
        self.set(true);
        let on = f(&self.gpu);
        (off, on)
    }
}

impl Deref for FusedGpu {
    type Target = Device;

    fn deref(&self) -> &Device {
        &self.gpu
    }
}

impl Drop for FusedGpu {
    fn drop(&mut self) {
        self.set(self.was);
    }
}

// ============================================================================
// REFERENCE AND COMPARISONS
// ============================================================================

/// Every unary op code with the scalars it is tested with, and whether WGSL
/// computes it exactly.
const UNARY: [(u32, f32, f32, bool); 26] = [
    (unary_op::RELU, 0.0, 0.0, true),
    (unary_op::SILU, 0.0, 0.0, false),
    (unary_op::GELU, 0.0, 0.0, false),
    (unary_op::SIGMOID, 0.0, 0.0, false),
    (unary_op::TANH, 0.0, 0.0, false),
    (unary_op::EXP, 0.0, 0.0, false),
    (unary_op::LOG, 0.0, 0.0, false),
    (unary_op::ABS, 0.0, 0.0, true),
    (unary_op::SQRT, 0.0, 0.0, false),
    (unary_op::NEG, 0.0, 0.0, true),
    (unary_op::ADD_SCALAR, 0.25, 0.0, true),
    (unary_op::MUL_SCALAR, 1.5, 0.0, true),
    (unary_op::POW_SCALAR, 2.0, 0.0, false),
    (unary_op::CLAMP, -0.5, 0.5, true),
    (unary_op::LEAKY_RELU, 0.125, 0.0, true),
    (unary_op::STEP, 0.0, 0.0, true),
    (unary_op::SIGN, 0.0, 0.0, true),
    (unary_op::RECIP, 0.0, 0.0, false),
    (unary_op::SILU_GRAD, 0.0, 0.0, false),
    (unary_op::GELU_GRAD, 0.0, 0.0, false),
    (unary_op::RSUB_SCALAR, 1.0, 0.0, true),
    (unary_op::SQUARE, 0.0, 0.0, true),
    (unary_op::IN_RANGE, -1.0, 1.0, true),
    (unary_op::SIN, 0.0, 0.0, false),
    (unary_op::COS, 0.0, 0.0, false),
    (unary_op::LEAKY_RELU_GRAD, 0.125, 0.0, true),
];

/// Every binary op code. All but division are exact.
const BINARY: [u32; 11] = [
    binary_op::ADD,
    binary_op::SUB,
    binary_op::MUL,
    binary_op::DIV,
    binary_op::MAX,
    binary_op::MIN,
    binary_op::GT,
    binary_op::LT,
    binary_op::EQ,
    binary_op::GE,
    binary_op::LE,
];

fn flag(set: bool) -> f32 {
    if set {
        1.0
    } else {
        0.0
    }
}

/// Unary op `op` on one element in plain Rust `f32` arithmetic.
fn reference_unary(op: u32, x: f32, a: f32, b: f32) -> f32 {
    let sigmoid = 1.0 / (1.0 + (-x).exp());
    // GELU's tanh approximation, as in GPT-2.
    let c = (2.0 / std::f32::consts::PI).sqrt();
    let tanh = (c * (x + 0.044715 * x * x * x)).tanh();
    match op {
        unary_op::RELU => x.max(0.0),
        unary_op::SILU => x * sigmoid,
        unary_op::GELU => 0.5 * x * (1.0 + tanh),
        unary_op::SIGMOID => sigmoid,
        unary_op::TANH => x.tanh(),
        unary_op::EXP => x.exp(),
        unary_op::LOG => x.ln(),
        unary_op::ABS => x.abs(),
        unary_op::SQRT => x.sqrt(),
        unary_op::NEG => -x,
        unary_op::ADD_SCALAR => x + a,
        unary_op::MUL_SCALAR => x * a,
        unary_op::POW_SCALAR => x.powf(a),
        unary_op::CLAMP => x.max(a).min(b),
        unary_op::LEAKY_RELU => {
            if x > 0.0 {
                x
            } else {
                a * x
            }
        }
        unary_op::STEP => flag(x > 0.0),
        unary_op::SIGN => flag(x > 0.0) - flag(x < 0.0),
        unary_op::RECIP => 1.0 / x,
        unary_op::SILU_GRAD => sigmoid * (1.0 + x * (1.0 - sigmoid)),
        unary_op::GELU_GRAD => {
            let inner = c * (1.0 + 3.0 * 0.044715 * x * x);
            0.5 * (1.0 + tanh) + 0.5 * x * (1.0 - tanh * tanh) * inner
        }
        unary_op::RSUB_SCALAR => a - x,
        unary_op::SQUARE => x * x,
        unary_op::IN_RANGE => flag(x >= a && x <= b),
        unary_op::SIN => x.sin(),
        unary_op::COS => x.cos(),
        unary_op::LEAKY_RELU_GRAD => {
            if x > 0.0 {
                1.0
            } else {
                a
            }
        }
        other => panic!("unknown unary op {other}"),
    }
}

/// Binary op `op` on one pair in plain Rust `f32` arithmetic.
fn reference_binary(op: u32, x: f32, y: f32) -> f32 {
    match op {
        binary_op::ADD => x + y,
        binary_op::SUB => x - y,
        binary_op::MUL => x * y,
        binary_op::DIV => x / y,
        binary_op::MAX => x.max(y),
        binary_op::MIN => x.min(y),
        binary_op::GT => flag(x > y),
        binary_op::LT => flag(x < y),
        binary_op::EQ => flag(x == y),
        binary_op::GE => flag(x >= y),
        binary_op::LE => flag(x <= y),
        other => panic!("unknown binary op {other}"),
    }
}

/// Panics at the first element where `ok(got, want)` is false.
fn check(name: &str, got: &[f32], want: &[f32], ok: impl Fn(f32, f32) -> bool) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    if let Some(i) = got.iter().zip(want).position(|(&g, &w)| !ok(g, w)) {
        panic!(
            "{name}[{i}]: {} ({:08x}), want {} ({:08x})",
            got[i],
            got[i].to_bits(),
            want[i],
            want[i].to_bits()
        );
    }
}

/// The same bits, or both NaN.
fn assert_bits(name: &str, got: &[f32], want: &[f32]) {
    check(name, got, want, |g, w| {
        g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan())
    });
}

/// The bits of Rust arithmetic, except that -0.0 may stand for 0.0: WGSL
/// leaves the sign of a zero from `max` and `min` to the GPU.
fn assert_exact(name: &str, got: &[f32], want: &[f32]) {
    check(name, got, want, |g, w| {
        g.to_bits() == w.to_bits() || (g == 0.0 && w == 0.0)
    });
}

/// Within the accuracy WGSL gives the functions it does not compute exactly.
fn assert_close(name: &str, got: &[f32], want: &[f32]) {
    check(name, got, want, |g, w| {
        g == w || (g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-3 * w.abs().max(1.0)
    });
}

/// Multiples of 1/8 in [-2, 2], so that equal values meet often.
fn grid(n: usize, rng: &mut StdRng) -> Vec<f32> {
    (0..n)
        .map(|_| f32::from(rng.gen_range(-16i8..=16)) / 8.0)
        .collect()
}

/// Values in [0.1, 2], inside the domain of `log`, `sqrt` and `pow`.
fn positive(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n).map(|_| rng.gen_range(0.1..2.0)).collect()
}

// ============================================================================
// EVERY OP, EVERY CHAIN LENGTH
// ============================================================================

/// `(length, first)` for chains of 2 to 6 ops that hold the op under test at
/// positions `first`, `first + 2`, ..., so that it sits at every position.
fn chains() -> impl Iterator<Item = (usize, usize)> {
    (2..=6).flat_map(|len| [(len, 0), (len, 1)])
}

#[test]
fn every_unary_op_in_fused_chains_of_2_to_6_matches_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let data = positive(257, 1);
    let x = Tensor::from_data(&data, &[257], &gpu);
    for (op, a, b, exact) in UNARY {
        for (len, first) in chains() {
            // The other positions add 2.5, which keeps `log` in its domain.
            let steps: Vec<(u32, f32, f32)> = (0..len)
                .map(|k| {
                    if k % 2 == first {
                        (op, a, b)
                    } else {
                        (unary_op::ADD_SCALAR, 2.5, 0.0)
                    }
                })
                .collect();
            let name = format!("unary op {op}, chain of {len} from {first}");

            let ((off, off_count), (on, on_count)) = gpu.off_and_on(|d| {
                let start = d.dispatch_count();
                let y = steps
                    .iter()
                    .fold(x.clone(), |y, &(op, a, b)| y.unary_raw(op, a, b));
                (y.to_vec(), d.dispatch_count() - start)
            });

            assert_eq!((off_count, on_count), (len as u64, 1), "{name}: dispatches");
            let group = GroupSummary {
                steps: len,
                loads: 1,
                stores: 1,
            };
            assert_eq!(gpu.last_fused(), Some(group), "{name}");
            assert_bits(&name, &on, &off);
            let want: Vec<f32> = data
                .iter()
                .map(|&v| {
                    steps
                        .iter()
                        .fold(v, |v, &(op, a, b)| reference_unary(op, v, a, b))
                })
                .collect();
            if exact {
                assert_exact(&name, &on, &want);
            } else {
                assert_close(&name, &on, &want);
            }
        }
    }
}

#[test]
fn every_binary_op_in_fused_chains_of_2_to_6_matches_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let a = positive(257, 2);
    // Every fifth pair is equal, for the comparisons.
    let b: Vec<f32> = positive(257, 3)
        .into_iter()
        .enumerate()
        .map(|(i, v)| if i % 5 == 0 { a[i] } else { v })
        .collect();
    let x = Tensor::from_data(&a, &[257], &gpu);
    let y = Tensor::from_data(&b, &[257], &gpu);
    for op in BINARY {
        for (len, first) in chains() {
            // Both operand orders: `z op y` and `y op z`.
            for flipped in [false, true] {
                let name = format!("binary op {op}, chain of {len} from {first}, {flipped}");

                let ((off, off_count), (on, on_count)) = gpu.off_and_on(|d| {
                    let start = d.dispatch_count();
                    let z = (0..len).fold(x.clone(), |z, k| {
                        if k % 2 != first {
                            z.unary_raw(unary_op::ADD_SCALAR, 2.5, 0.0)
                        } else if flipped {
                            y.binary_raw(&z, op)
                        } else {
                            z.binary_raw(&y, op)
                        }
                    });
                    (z.to_vec(), d.dispatch_count() - start)
                });

                assert_eq!((off_count, on_count), (len as u64, 1), "{name}: dispatches");
                let group = GroupSummary {
                    steps: len,
                    loads: 2,
                    stores: 1,
                };
                assert_eq!(gpu.last_fused(), Some(group), "{name}");
                assert_bits(&name, &on, &off);
                let want: Vec<f32> = a
                    .iter()
                    .zip(&b)
                    .map(|(&x, &y)| {
                        (0..len).fold(x, |z, k| {
                            if k % 2 != first {
                                z + 2.5
                            } else if flipped {
                                reference_binary(op, y, z)
                            } else {
                                reference_binary(op, z, y)
                            }
                        })
                    })
                    .collect();
                if op == binary_op::DIV {
                    assert_close(&name, &on, &want);
                } else {
                    assert_exact(&name, &on, &want);
                }
            }
        }
    }
}

/// Values at the edges of `f32`.
const SPECIALS: [f32; 20] = [
    f32::NAN,
    f32::INFINITY,
    f32::NEG_INFINITY,
    0.0,
    -0.0,
    1e-40,
    -1e-40,
    f32::MIN_POSITIVE,
    -f32::MIN_POSITIVE,
    f32::MAX,
    f32::MIN,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.0,
    88.8,
    -104.0,
    100.0,
    -100.0,
];

/// Every pair of specials, `tiles` times over.
fn special_pairs(tiles: usize) -> (Vec<f32>, Vec<f32>) {
    let a: Vec<f32> = SPECIALS.iter().flat_map(|&v| [v; SPECIALS.len()]).collect();
    let b: Vec<f32> = (0..SPECIALS.len()).flat_map(|_| SPECIALS).collect();
    (a.repeat(tiles), b.repeat(tiles))
}

/// Copies of [`special_pairs`] that reach the size where a chain gets its
/// kernel on its first run.
const LARGE_TILES: usize = CHAIN_NOW_ELEMENTS.div_ceil(SPECIALS.len() * SPECIALS.len());

/// WGSL lets a GPU assume there is no NaN or infinity and flush denormals to
/// zero, so only zero and normal values have a result Rust can predict.
fn plain(v: f32) -> bool {
    v == 0.0 || v.is_normal()
}

#[test]
fn fused_chains_match_unfused_on_special_values_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let (a, b) = special_pairs(1);
    let x = Tensor::from_data(&a, &[a.len()], &gpu);
    let y = Tensor::from_data(&b, &[b.len()], &gpu);
    // Exact ops on plain inputs with plain results must give Rust's value.
    let against_rust = |name: &str, got: &[f32], want: &dyn Fn(usize) -> f32| {
        for (i, &got) in got.iter().enumerate() {
            let want = want(i);
            if plain(a[i]) && plain(b[i]) && plain(want) {
                assert_exact(&format!("{name}, pair {i}"), &[got], &[want]);
            }
        }
    };

    for (op, p, q, exact) in UNARY {
        let name = format!("unary op {op} on specials");
        let (off, on) = gpu.off_and_on(|_| {
            x.mul_scalar(1.0)
                .unary_raw(op, p, q)
                .mul_scalar(1.0)
                .to_vec()
        });
        assert_bits(&name, &on, &off);
        if exact {
            against_rust(&name, &on, &|i| reference_unary(op, a[i], p, q));
        }
    }
    for op in BINARY {
        let name = format!("binary op {op} on specials");
        let (off, on) = gpu.off_and_on(|_| {
            x.mul_scalar(1.0)
                .binary_raw(&y, op)
                .mul_scalar(1.0)
                .to_vec()
        });
        assert_bits(&name, &on, &off);
        if op != binary_op::DIV {
            against_rust(&name, &on, &|i| reference_binary(op, a[i], b[i]));
        }
    }

    // The same chains over enough elements for their own kernels.
    let (a, b) = special_pairs(LARGE_TILES);
    let x = Tensor::from_data(&a, &[a.len()], &gpu);
    let y = Tensor::from_data(&b, &[b.len()], &gpu);
    for (op, p, q, _) in UNARY {
        chain_kernel_against_unfused(&format!("unary op {op} on many specials"), &gpu, || {
            let out = x.mul_scalar(1.0).unary_raw(op, p, q).mul_scalar(1.0);
            vec![out.to_vec()]
        });
    }
    for op in BINARY {
        chain_kernel_against_unfused(&format!("binary op {op} on many specials"), &gpu, || {
            let out = x.mul_scalar(1.0).binary_raw(&y, op).mul_scalar(1.0);
            vec![out.to_vec()]
        });
    }
}

// ============================================================================
// CHAIN KERNELS
// ============================================================================

/// `run` with fusion off, then twice with it on, so that the second fused run
/// has the kernel of its chain's shape. All must give the same bits.
fn chain_kernel_against_unfused(
    name: &str,
    gpu: &FusedGpu,
    run: impl Fn() -> Vec<Vec<f32>>,
) -> Vec<Vec<f32>> {
    gpu.set(false);
    let off = run();
    gpu.set(true);
    let first = run();
    let ctx = gpu.gpu_ctx().expect("GPU device");
    let before = ctx.chain_runs();
    let on = run();
    assert_eq!(ctx.chain_runs() - before, 1, "{name}: chain kernel runs");
    for (i, ((first, on), off)) in first.iter().zip(&on).zip(&off).enumerate() {
        assert_bits(&format!("{name}, first run, result {i}"), first, off);
        assert_bits(&format!("{name}, result {i}"), on, off);
    }
    on
}

#[test]
fn chain_kernels_match_unfused_for_every_op_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    // Every pair of specials, then ordinary positive values.
    let pairs = SPECIALS.len() * SPECIALS.len();
    let mut a: Vec<f32> = SPECIALS.iter().flat_map(|&v| [v; SPECIALS.len()]).collect();
    let mut b: Vec<f32> = (0..SPECIALS.len()).flat_map(|_| SPECIALS).collect();
    a.extend(positive(113, 8));
    b.extend(positive(113, 9));
    let x = Tensor::from_data(&a, &[a.len()], &gpu);
    let y = Tensor::from_data(&b, &[b.len()], &gpu);

    // Four results held at once: one dispatch stores them all.
    for ops in UNARY.chunks(4) {
        let name = format!("unary ops from {}", ops[0].0);
        let got = chain_kernel_against_unfused(&name, &gpu, || {
            let held: Vec<Tensor> = ops
                .iter()
                .map(|&(op, p, q, _)| x.unary_raw(op, p, q))
                .collect();
            held.iter().map(Tensor::to_vec).collect()
        });
        for (&(op, p, q, exact), got) in ops.iter().zip(&got) {
            let name = format!("unary op {op}");
            let want: Vec<f32> = a.iter().map(|&v| reference_unary(op, v, p, q)).collect();
            if exact {
                for i in (0..a.len()).filter(|&i| plain(a[i]) && plain(want[i])) {
                    assert_exact(&format!("{name}, value {i}"), &[got[i]], &[want[i]]);
                }
            } else {
                assert_close(&name, &got[pairs..], &want[pairs..]);
            }
        }
    }
    for ops in BINARY.chunks(4) {
        let name = format!("binary ops from {}", ops[0]);
        let got = chain_kernel_against_unfused(&name, &gpu, || {
            let held: Vec<Tensor> = ops.iter().map(|&op| x.binary_raw(&y, op)).collect();
            held.iter().map(Tensor::to_vec).collect()
        });
        for (&op, got) in ops.iter().zip(&got) {
            let name = format!("binary op {op}");
            let want: Vec<f32> = a
                .iter()
                .zip(&b)
                .map(|(&v, &w)| reference_binary(op, v, w))
                .collect();
            if op == binary_op::DIV {
                assert_close(&name, &got[pairs..], &want[pairs..]);
            } else {
                for i in (0..a.len()).filter(|&i| plain(a[i]) && plain(b[i]) && plain(want[i])) {
                    assert_exact(&format!("{name}, value {i}"), &[got[i]], &[want[i]]);
                }
            }
        }
    }
}

/// A chain kernel has its steps as straight-line code, where a compiler may
/// merge a multiply and an add into one with a single rounding.
#[test]
fn chain_kernels_round_each_step_on_its_own_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    // (1 + 2^-12)^2 rounds to 1 + 2^-11, so taking that off again leaves 0.
    // A fused multiply-add keeps the 2^-24 the rounding drops.
    let factor = 1.0 + f32::EPSILON * 2048.0;
    let square = 1.0 + f32::EPSILON * 4096.0;
    let x = Tensor::from_data(&[factor; 300], &[300], &gpu);
    // Its own tensor: a chain that reads one value twice gets no kernel.
    let y = Tensor::from_data(&[factor; 300], &[300], &gpu);
    let c = Tensor::from_data(&[square; 300], &[300], &gpu);
    let got = chain_kernel_against_unfused("multiply, then add", &gpu, || {
        // One `let` each: a chain's temporaries drop at its end, which frees
        // their registers, so that all three chains share one kernel.
        let scaled = x.mul_scalar(factor).add_scalar(-square);
        let product_less = x.mul(&y).sub(&c);
        let less_product = c.sub(&x.mul(&y));
        let held = [scaled, product_less, less_product];
        held.iter().map(Tensor::to_vec).collect()
    });
    for (i, got) in got.iter().enumerate() {
        assert_exact(&format!("result {i}"), got, &[0.0; 300]);
    }
    // And through a negation, which flips a bit between the two steps.
    let got = chain_kernel_against_unfused("multiply, negate, then add", &gpu, || {
        let product_from = x.mul(&y).neg().add(&c);
        let scaled_from = x.mul_scalar(factor).neg().add_scalar(square);
        let held = [product_from, scaled_from];
        held.iter().map(Tensor::to_vec).collect()
    });
    for (i, got) in got.iter().enumerate() {
        assert_exact(&format!("negated result {i}"), got, &[0.0; 300]);
    }
}

type PairChain = fn(&Tensor, &Tensor) -> Tensor;

/// A chain kernel writes a step that reads one value twice as `op(v, v)`, and
/// a compiler with fast math may write a constant for `v - v`, `v / v`,
/// `v == v`, `v >= v` and `v <= v` although `v` is infinite or NaN. Such a step
/// on one tensor is dispatched on its own, as with fusion off.
#[test]
fn a_step_fast_math_could_fold_on_one_tensor_is_dispatched_alone_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    // NaN, both infinities and zeros, subnormals and the largest finite values
    // among them, over enough elements for a kernel on the first run.
    let (a, _) = special_pairs(LARGE_TILES);
    let x = Tensor::from_data(&a, &[a.len()], &gpu);
    let ctx = gpu.gpu_ctx().expect("GPU device");
    let check = |name: &str, chain: &dyn Fn() -> Tensor| {
        gpu.set(false);
        let before = gpu.dispatch_count();
        let off = chain().to_vec();
        let dispatches = gpu.dispatch_count() - before;
        gpu.set(true);
        for run in 1..=2 {
            let (fused, alone) = (ctx.fused_runs(), ctx.alone_runs());
            let before = gpu.dispatch_count();
            let on = chain().to_vec();
            assert_bits(&format!("{name}, run {run}"), &on, &off);
            assert_eq!(ctx.alone_runs() - alone, 1, "{name}: steps on their own");
            assert_eq!(ctx.fused_runs(), fused, "{name}: a group of two or more");
            assert_eq!(
                gpu.dispatch_count() - before,
                dispatches,
                "{name}: dispatches"
            );
        }
    };
    use binary_op::{DIV, EQ, GE, LE, SUB};
    for op in [SUB, DIV, EQ, GE, LE] {
        check(&format!("binary op {op} of x and x"), &|| {
            x.binary_raw(&x, op).mul_scalar(1.0)
        });
        check(&format!("binary op {op} of one result twice"), &|| {
            let v = x.mul_scalar(1.0);
            v.binary_raw(&v, op)
        });
    }
}

/// Two results computed alike are one value to a compiler too. The step that
/// reads both gets them from their buffers, after the group that wrote them,
/// and the steps around it still fuse.
#[test]
fn a_step_on_two_results_computed_alike_starts_a_new_group_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let (a, b) = special_pairs(LARGE_TILES);
    let x = Tensor::from_data(&a, &[a.len()], &gpu);
    let y = Tensor::from_data(&b, &[b.len()], &gpu);
    let ctx = gpu.gpu_ctx().expect("GPU device");
    use binary_op::{GE, GT, LE, LT, MAX, MIN};
    let chains: [(&str, PairChain); 8] = [
        ("relu(x) - relu(x)", |x, _| x.relu().sub(&x.relu())),
        ("-relu(x) / -relu(x)", |x, _| {
            x.relu().neg().div(&x.relu().neg())
        }),
        ("(x + y) - (y + x)", |x, y| x.add(y).sub(&y.add(x))),
        ("(x < y) - (y > x)", |x, y| {
            x.binary_raw(y, LT).sub(&y.binary_raw(x, GT))
        }),
        ("(x <= y) - (y >= x)", |x, y| {
            x.binary_raw(y, LE).sub(&y.binary_raw(x, GE))
        }),
        ("square(x) - x * x", |x, _| x.square().sub(&x.mul(x))),
        ("max(x, x) - min(x, x)", |x, _| {
            x.binary_raw(x, MAX).sub(&x.binary_raw(x, MIN))
        }),
        ("(x > x) / (y < y)", |x, y| {
            x.binary_raw(x, GT).div(&y.binary_raw(y, LT))
        }),
    ];
    for (name, chain) in chains {
        gpu.set(false);
        let off = chain(&x, &y).to_vec();
        gpu.set(true);
        for run in 1..=2 {
            let (fused, kernels) = (ctx.fused_runs(), ctx.chain_runs());
            let before = gpu.dispatch_count();
            let on = chain(&x, &y).to_vec();
            assert_bits(&format!("{name}, run {run}"), &on, &off);
            // The steps before the last as one kernel, then the last.
            assert_eq!(gpu.dispatch_count() - before, 2, "{name}: dispatches");
            assert_eq!(ctx.fused_runs() - fused, 1, "{name}: groups");
            assert_eq!(ctx.chain_runs() - kernels, 1, "{name}: chain kernels");
        }
    }
    // d - d in the middle of a chain: the steps after it fuse with each other,
    // not with d.
    let middle = |x: &Tensor, y: &Tensor| {
        let d = x.sub(y);
        d.sub(&d).add(y).relu()
    };
    gpu.set(false);
    let off = middle(&x, &y).to_vec();
    gpu.set(true);
    let (kernels, before) = (ctx.chain_runs(), gpu.dispatch_count());
    assert_bits("d - d in a chain", &middle(&x, &y).to_vec(), &off);
    assert_eq!(gpu.dispatch_count() - before, 3, "d - d in a chain");
    assert_eq!(ctx.chain_runs() - kernels, 1, "add and relu as one kernel");
}

/// The other ops on one value have no constant to fold to (`x + x`, `x * x`,
/// `max` and `min`), or are false for every value (`x > x`, `x < x`), so those
/// chains get kernels. Bit for bit, special values included.
#[test]
fn chains_that_repeat_a_value_safely_get_kernels_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let (a, b) = special_pairs(LARGE_TILES);
    let x = Tensor::from_data(&a, &[a.len()], &gpu);
    let y = Tensor::from_data(&b, &[b.len()], &gpu);
    use binary_op::{ADD, GT, LT, MAX, MIN, MUL};
    for op in [ADD, MUL, MAX, MIN, GT, LT] {
        chain_kernel_against_unfused(&format!("binary op {op} of x and x"), &gpu, || {
            vec![x.binary_raw(&x, op).mul_scalar(1.0).to_vec()]
        });
        let name = format!("binary op {op} of one result twice");
        chain_kernel_against_unfused(&name, &gpu, || {
            let v = x.mul_scalar(1.0);
            vec![v.binary_raw(&v, op).to_vec()]
        });
    }
    // With d = x - y, which is read twice.
    let chains: [(&str, PairChain); 5] = [
        ("d * d", |x, y| {
            let d = x.sub(y);
            d.mul(&d)
        }),
        ("relu(d * d + y)", |x, y| {
            let d = x.sub(y);
            d.mul(&d).add(y).relu()
        }),
        ("d + d", |x, y| {
            let d = x.sub(y);
            d.add(&d)
        }),
        ("max(d, d) + min(d, d)", |x, y| {
            let d = x.sub(y);
            d.binary_raw(&d, MAX).add(&d.binary_raw(&d, MIN))
        }),
        ("(d > d) + (d < d)", |x, y| {
            let d = x.sub(y);
            d.binary_raw(&d, GT).add(&d.binary_raw(&d, LT))
        }),
    ];
    for (name, chain) in chains {
        chain_kernel_against_unfused(name, &gpu, || vec![chain(&x, &y).to_vec()]);
    }
}

// ============================================================================
// SIZES, SHAPES AND WHAT SITS BETWEEN THE OPS
// ============================================================================

#[test]
fn fused_chains_of_every_size_match_rust_arithmetic_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    // One element, around one workgroup (256), not divisible by it, past the
    // 65535 workgroups of one dispatch dimension, a scalar and empty shapes.
    let sizes = [1, 2, 3, 255, 256, 257, 511, 513, 1000, 4097, 65_537];
    let shapes = sizes
        .into_iter()
        .chain([65_535 * 256 + 513])
        .map(|n| vec![n])
        .chain([vec![], vec![0], vec![0, 3]]);
    let mut rng = StdRng::seed_from_u64(4);
    for shape in shapes {
        let n: usize = shape.iter().product();
        let name = format!("shape {shape:?}");
        let data = grid(n, &mut rng);
        let x = Tensor::from_data(&data, &shape, &gpu);

        let ((off, off_count), (on, on_count)) = gpu.off_and_on(|d| {
            let start = d.dispatch_count();
            let z = x.mul_scalar(3.0).add_scalar(-1.0).relu().sub(&x);
            assert_eq!(z.size(), shape, "{name}");
            (z.to_vec(), d.dispatch_count() - start)
        });

        // An empty tensor dispatches nothing.
        let counts = if n == 0 { (0, 0) } else { (4, 1) };
        assert_eq!((off_count, on_count), counts, "{name}: dispatches");
        assert_bits(&name, &on, &off);
        let want: Vec<f32> = data
            .iter()
            .map(|&v| (v * 3.0 + -1.0).max(0.0) - v)
            .collect();
        assert_exact(&name, &on, &want);
    }
}

#[test]
fn fused_chains_around_broadcasts_and_views_match_rust_arithmetic_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let (off, on) = gpu.off_and_on(|d| {
        let a = Tensor::from_data(&[1.0, -2.0, 3.0, -4.0, 5.0, -6.0], &[2, 3], d);
        let bias = Tensor::from_data(&[1.0, 2.0, 3.0], &[3], d);
        let half = Tensor::from_data(&[0.5], &[], d);
        let h = a.mul_scalar(2.0).add(&bias).relu(); // the add broadcasts
        let s = h.mul(&half); // and so does this
        let o = &(&s * 2.0) - 1.0;
        let v = o.reshape(&[6]).add_scalar(1.0); // a view of a chain's result
        let t = o.transpose();
        let t2 = t.add(&t);
        let c = o.narrow(1, 1, 2);
        let c2 = c.mul(&c);
        let q = v.mul(&v).add(&v).sub(&v); // one operand again and again
        let pick = Tensor::where_cond(&s.gt(&half), &a, &s); // not fused
        [h, s, o, v, t2, c2, q, pick].map(|t| t.to_vec())
    });
    let want: [&[f32]; 8] = [
        &[3.0, 0.0, 9.0, 0.0, 12.0, 0.0],
        &[1.5, 0.0, 4.5, 0.0, 6.0, 0.0],
        &[2.0, -1.0, 8.0, -1.0, 11.0, -1.0],
        &[3.0, 0.0, 9.0, 0.0, 12.0, 0.0],
        &[4.0, -2.0, -2.0, 22.0, 16.0, -2.0],
        &[1.0, 64.0, 121.0, 1.0],
        &[9.0, 0.0, 81.0, 0.0, 144.0, 0.0],
        &[1.0, 0.0, 3.0, 0.0, 5.0, 0.0],
    ];
    for (i, want) in want.into_iter().enumerate() {
        assert_bits(&format!("result {i}"), &on[i], &off[i]);
        assert_exact(&format!("result {i}"), &on[i], want);
    }
}

#[test]
fn in_place_writes_do_not_reach_the_chains_before_them_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let x = Tensor::from_data(&[1.0, 2.0, 3.0, 4.0], &[4], &gpu);
    // A chain still unrecorded reads `x`; the write must come after it.
    let y = x.mul_scalar(10.0);
    x.copy_from_slice(&[5.0, 6.0, 7.0, 8.0]);
    let z = x.add_scalar(1.0);
    assert_eq!(y.to_vec(), [10.0, 20.0, 30.0, 40.0]);
    assert_eq!(z.to_vec(), [6.0, 7.0, 8.0, 9.0]);

    // The optimizer step: a chain's result assigned back into its input.
    let p = Tensor::from_data(&[1.0, 1.0, 1.0, 1.0], &[4], &gpu);
    let g = Tensor::from_data(&[0.5, 1.0, -1.0, 2.0], &[4], &gpu);
    for _ in 0..3 {
        p.assign(&p.sub(&g.mul_scalar(0.25)));
    }
    assert_eq!(p.to_vec(), [0.625, 0.25, 1.75, -0.5]);

    // Writes over a chain's unrecorded result.
    let q = x.add(&x);
    q.assign(&x.mul_scalar(3.0));
    let r = q.add_scalar(0.5);
    let s = x.add_scalar(1.0);
    s.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
    let t = s.add(&x);
    assert_eq!(q.to_vec(), [15.0, 18.0, 21.0, 24.0]);
    assert_eq!(r.to_vec(), [15.5, 18.5, 21.5, 24.5]);
    assert_eq!(s.to_vec(), [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(t.to_vec(), [5.0, 6.0, 7.0, 9.0]);
}

#[test]
fn reads_and_drops_in_the_middle_of_a_chain_give_its_values_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let x = Tensor::from_data(&[1.0, -2.0, 3.0, -4.0], &[4], &gpu);

    // A read records the chain so far.
    let y = x.mul_scalar(2.0).add_scalar(1.0);
    gpu.last_fused();
    assert_eq!(y.to_vec(), [3.0, -3.0, 7.0, -7.0]);
    assert_eq!(gpu.last_fused().map(|group| group.steps), Some(2));
    let z = y.relu().add(&x);
    assert_eq!(z.sum().item(), 8.0); // a reduction records it too
    let w = z.neg();
    let v = z.sub(&w);
    assert_eq!(v.to_vec(), [8.0, -4.0, 20.0, -8.0]);
    assert_eq!(w.to_vec(), [-4.0, 2.0, -10.0, 4.0]);

    // Temporaries dropped before the chain is recorded, and new tensors that
    // take their pooled buffers afterwards.
    let a = x.mul_scalar(2.0);
    let b = a.add_scalar(1.0);
    drop(a);
    let c = x.mul_scalar(10.0);
    let d = c.neg();
    drop(c);
    let e = b.add(&d);
    assert_eq!(e.to_vec(), [-7.0, 17.0, -23.0, 33.0]);
    let f = x.add(&x);
    let g = f.mul(&f);
    assert_eq!(g.to_vec(), [4.0, 16.0, 36.0, 64.0]);
    assert_eq!(b.to_vec(), [3.0, -3.0, 7.0, -7.0]);
    assert_eq!(d.to_vec(), [-10.0, 20.0, -30.0, 40.0]);
    assert_eq!(e.to_vec(), [-7.0, 17.0, -23.0, 33.0]);
}

// ============================================================================
// RANDOM CHAINS
// ============================================================================

/// One step of a random chain, over the values before it (inputs first).
enum Step {
    Unary(usize, (u32, f32, f32)),
    Binary(usize, usize, u32),
}

impl Step {
    fn reads(&self) -> [usize; 2] {
        match *self {
            Step::Unary(x, _) => [x, x],
            Step::Binary(x, y, _) => [x, y],
        }
    }
}

/// Exact ops on a few inputs, with intermediates used again, kept, dropped
/// and read at random.
struct RandomChain {
    inputs: Vec<Vec<f32>>,
    steps: Vec<Step>,
    /// Per value: read at the end rather than dropped after its last use.
    keep: Vec<bool>,
    /// Per step: its result is also read right after it.
    peek: Vec<bool>,
}

impl RandomChain {
    /// Not a multiple of the workgroup size.
    const LEN: usize = 131;

    fn new(rng: &mut StdRng) -> Self {
        let unary: Vec<(u32, f32, f32)> = UNARY
            .iter()
            .filter(|u| u.3)
            .map(|&(op, a, b, _)| (op, a, b))
            .collect();
        let binary: Vec<u32> = BINARY
            .into_iter()
            .filter(|&op| op != binary_op::DIV)
            .collect();
        let inputs: Vec<Vec<f32>> = (0..rng.gen_range(1..=4))
            .map(|_| grid(Self::LEN, rng))
            .collect();
        let steps: Vec<Step> = (0..rng.gen_range(1..=16))
            .map(|s| {
                let values = inputs.len() + s;
                // Mostly the newest value, so that long chains form.
                let pick = |rng: &mut StdRng| {
                    if rng.gen_bool(0.6) {
                        values - 1
                    } else {
                        rng.gen_range(0..values)
                    }
                };
                if rng.gen_bool(0.5) {
                    Step::Unary(pick(rng), unary[rng.gen_range(0..unary.len())])
                } else {
                    let op = binary[rng.gen_range(0..binary.len())];
                    Step::Binary(pick(rng), pick(rng), op)
                }
            })
            .collect();
        let values = inputs.len() + steps.len();
        let keep = (0..values)
            .map(|v| v + 1 == values || (v >= inputs.len() && rng.gen_bool(0.25)))
            .collect();
        let peek = steps.iter().map(|_| rng.gen_bool(0.1)).collect();
        Self {
            inputs,
            steps,
            keep,
            peek,
        }
    }

    /// Every value in plain Rust, or `None` where one overflows or is
    /// denormal.
    fn reference(&self) -> Option<Vec<Vec<f32>>> {
        let mut values = self.inputs.clone();
        for step in &self.steps {
            let out: Vec<f32> = match *step {
                Step::Unary(x, (op, a, b)) => values[x]
                    .iter()
                    .map(|&v| reference_unary(op, v, a, b))
                    .collect(),
                Step::Binary(x, y, op) => values[x]
                    .iter()
                    .zip(&values[y])
                    .map(|(&v, &w)| reference_binary(op, v, w))
                    .collect(),
            };
            if !out.iter().all(|&v| plain(v)) {
                return None;
            }
            values.push(out);
        }
        Some(values)
    }

    /// What `device` reads, with the index of each value: the peeked ones in
    /// step order, then the kept ones. Each input is `tiles` copies of itself,
    /// so each value is too.
    fn run(&self, device: &Device, tiles: usize) -> Vec<(usize, Vec<f32>)> {
        let mut values: Vec<Option<Tensor>> = self
            .inputs
            .iter()
            .map(|data| {
                let data = data.repeat(tiles);
                Some(Tensor::from_data(&data, &[data.len()], device))
            })
            .collect();
        let mut read = Vec::new();
        for (s, step) in self.steps.iter().enumerate() {
            let get = |v: usize| values[v].as_ref().expect("value still in use");
            let out = match *step {
                Step::Unary(x, (op, a, b)) => get(x).unary_raw(op, a, b),
                Step::Binary(x, y, op) => get(x).binary_raw(get(y), op),
            };
            if self.peek[s] {
                read.push((values.len(), out.to_vec()));
            }
            values.push(Some(out));
            // Drop what neither a later step nor the end reads.
            for (v, value) in values.iter_mut().enumerate() {
                if !self.keep[v] && !self.steps[s + 1..].iter().any(|t| t.reads().contains(&v)) {
                    *value = None;
                }
            }
        }
        for (v, value) in values.iter().enumerate() {
            if let (true, Some(tensor)) = (self.keep[v], value) {
                read.push((v, tensor.to_vec()));
            }
        }
        read
    }
}

#[test]
fn random_exact_chains_match_rust_arithmetic_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let mut rng = StdRng::seed_from_u64(5);
    let mut cases = 0;
    while cases < 300 {
        let chain = RandomChain::new(&mut rng);
        let Some(want) = chain.reference() else {
            continue;
        };
        cases += 1;
        let (off, on) = gpu.off_and_on(|d| chain.run(d, 1));
        assert_eq!(off.len(), on.len());
        for ((v, on), (_, off)) in on.iter().zip(&off) {
            let name = format!("random chain {cases}, value {v}");
            assert_bits(&name, on, off);
            assert_exact(&name, on, &want[*v]);
        }
    }
}

/// The same chains over enough elements for chain kernels: each fused dispatch
/// then has its own kernel from its first run.
#[test]
fn random_exact_chains_with_chain_kernels_match_unfused_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let ctx = gpu.gpu_ctx().expect("GPU device");
    let tiles = CHAIN_NOW_ELEMENTS.div_ceil(RandomChain::LEN);
    let mut rng = StdRng::seed_from_u64(5);
    let mut cases = 0;
    let before = (ctx.chain_runs(), ctx.alone_runs());
    while cases < 300 {
        let chain = RandomChain::new(&mut rng);
        let Some(want) = chain.reference() else {
            continue;
        };
        cases += 1;
        // A device stops compiling at its cap of chain shapes.
        ctx.engine.forget_chains();
        gpu.set(false);
        let off = chain.run(&gpu, tiles);
        gpu.set(true);
        for run in 1..=2 {
            let (fused, kernels) = (ctx.fused_runs(), ctx.chain_runs());
            let on = chain.run(&gpu, tiles);
            assert_eq!(
                ctx.fused_runs() - fused,
                ctx.chain_runs() - kernels,
                "random chain {cases}, run {run}: a dispatch without its kernel"
            );
            assert_eq!(off.len(), on.len());
            for ((v, on), (_, off)) in on.iter().zip(&off) {
                let name = format!("large random chain {cases}, run {run}, value {v}");
                assert_bits(&name, on, off);
                assert_exact(&name, on, &want[*v].repeat(tiles));
            }
        }
    }
    // Both kinds of step were met.
    assert!(ctx.chain_runs() > before.0, "no chain kernel ran");
    assert!(ctx.alone_runs() > before.1, "no step ran on its own");
}

// ============================================================================
// AUTOGRAD
// ============================================================================

#[test]
fn gradients_through_fused_chains_match_unfused_and_finite_differences_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let w0: Vec<f32> = positive(24, 6).iter().map(|v| v - 1.0).collect();
    let x = Tensor::from_data(&positive(24, 7), &[24], &gpu);
    let f = |w: &Tensor| {
        let h = w.mul(&x).add_scalar(0.3).tanh();
        let h = h.mul(&w.sigmoid()).add(&h).gelu().silu();
        h.square()
            .mul_scalar(0.5)
            .add(&w.exp())
            .sub(&w.div(&x))
            .sum()
    };

    let ((off_loss, off, off_count), (on_loss, on, on_count)) = gpu.off_and_on(|d| {
        let start = d.dispatch_count();
        let w = Tensor::from_data(&w0, &[24], d).requires_grad_();
        let loss = f(&w);
        loss.backward();
        let grad = w.grad().expect("gradient").to_vec();
        (loss.item(), grad, d.dispatch_count() - start)
    });
    assert!(
        on_count < off_count,
        "fused {on_count} against {off_count} dispatches"
    );
    assert_bits("loss", &[on_loss], &[off_loss]);
    assert_bits("gradient", &on, &off);

    let loss = |data: &[f32]| no_grad(|| f(&Tensor::from_data(data, &[24], &gpu)).item());
    let h = 1e-2f32;
    for (j, &got) in on.iter().enumerate() {
        let eval = |delta: f32| {
            let mut data = w0.clone();
            data[j] += delta;
            f64::from(loss(&data))
        };
        let numeric = (eval(h) - eval(-h)) / (2.0 * f64::from(h));
        assert!(
            (f64::from(got) - numeric).abs() <= 2e-3 + 2e-2 * numeric.abs(),
            "d/dw[{j}]: analytic {got} vs numeric {numeric}"
        );
    }
}

#[test]
fn a_fused_chain_across_no_grad_keeps_the_right_gradient_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    let leaf = || Tensor::from_data(&[1.0, -2.0, 0.5], &[3], &gpu).requires_grad_();

    // `y` is a constant, so d(sum(y * w))/dw = y.
    let w = leaf();
    let y = no_grad(|| w.mul_scalar(3.0).add_scalar(1.0));
    let z = y.mul(&w);
    z.sum().backward();
    assert_eq!(w.grad().expect("gradient").to_vec(), [4.0, -5.0, 2.5]);
    assert_eq!(z.to_vec(), [4.0, 10.0, 1.25]);
    assert_eq!(y.to_vec(), [4.0, -5.0, 2.5]);

    // Tracked, then constant, then tracked: with b = 2w + 1 held constant,
    // d(sum(b * a))/dw = 2b.
    let w = leaf();
    let a = w.mul_scalar(2.0);
    let b = no_grad(|| a.add_scalar(1.0));
    b.mul(&a).sum().backward();
    assert_eq!(w.grad().expect("gradient").to_vec(), [6.0, -6.0, 4.0]);
}

// ============================================================================
// THREADS
// ============================================================================

/// Threads that share a device also share its unrecorded chain.
#[test]
fn fused_chains_from_several_threads_match_rust_arithmetic_on_gpu() {
    let Some(gpu) = FusedGpu::new() else { return };
    std::thread::scope(|scope| {
        for t in 0..4u8 {
            let device = Device::clone(&gpu);
            scope.spawn(move || {
                let k = f32::from(t) + 1.0;
                let mut rng = StdRng::seed_from_u64(u64::from(t));
                for round in 0..25u8 {
                    let data = grid(99, &mut rng);
                    let x = Tensor::from_data(&data, &[99], &device);
                    let z = x
                        .mul_scalar(k)
                        .add(&x)
                        .add_scalar(f32::from(round))
                        .relu()
                        .sub(&x);
                    let want: Vec<f32> = data
                        .iter()
                        .map(|&v| (v * k + v + f32::from(round)).max(0.0) - v)
                        .collect();
                    assert_exact(&format!("thread {t} round {round}"), &z.to_vec(), &want);
                }
            });
        }
    });
}
