//! Gradient checks and GPU/CPU parity for every differentiable op.
//!
//! Each [`Case`] is checked on the CPU device against central finite
//! differences. With `FERROTENSOR_RUN_GPU_TESTS=1` the same cases also run on the
//! GPU and must match the CPU forward values and gradients.

#![allow(clippy::expect_used, clippy::panic, clippy::unwrap_used)]

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use std::cell::RefCell;
use std::ops::Deref;
use std::rc::{Rc, Weak};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use crate::device::{tests::device_on, GroupSummary};
use crate::{no_grad, Device, Tensor};

/// Input generator for one argument of a case.
#[derive(Clone, Copy)]
pub(crate) enum Init {
    /// Uniform in `[lo, hi)`.
    Uniform(f32, f32),
    /// Uniform in `[lo, hi)`, pushed at least 0.2 away from zero (keeps
    /// finite differences off kinks such as relu and abs at 0).
    AwayFromZero(f32, f32),
    /// Shuffled values 0.25 apart (no near-ties for max/min).
    Distinct,
}

pub(crate) struct Case {
    pub name: &'static str,
    pub inputs: Vec<(Vec<usize>, Init)>,
    pub f: fn(&[Tensor]) -> Tensor,
}

fn case(name: &'static str, inputs: &[(&[usize], Init)], f: fn(&[Tensor]) -> Tensor) -> Case {
    Case {
        name,
        inputs: inputs.iter().map(|(s, i)| (s.to_vec(), *i)).collect(),
        f,
    }
}

const U: Init = Init::Uniform(-2.0, 2.0);
const POS: Init = Init::Uniform(0.5, 2.0);
const NZ: Init = Init::AwayFromZero(-2.0, 2.0);
const D: Init = Init::Distinct;

pub(crate) fn cases() -> Vec<Case> {
    vec![
        case("add", &[(&[2, 3], U), (&[2, 3], U)], |x| x[0].add(&x[1])),
        case("add_broadcast_row", &[(&[2, 3], U), (&[3], U)], |x| {
            x[0].add(&x[1])
        }),
        case("add_broadcast_scalar", &[(&[], U), (&[2, 3], U)], |x| {
            x[0].add(&x[1])
        }),
        case("sub_broadcast", &[(&[2, 1], U), (&[1, 3], U)], |x| {
            x[0].sub(&x[1])
        }),
        case("mul_broadcast", &[(&[4, 1, 3], U), (&[2, 1], U)], |x| {
            x[0].mul(&x[1])
        }),
        case("mul_self", &[(&[5], U)], |x| x[0].mul(&x[0])),
        case("div", &[(&[2, 3], U), (&[2, 3], POS)], |x| x[0].div(&x[1])),
        case("div_broadcast", &[(&[3], U), (&[2, 3], POS)], |x| {
            x[0].div(&x[1])
        }),
        case("maximum", &[(&[6], D), (&[6], U)], |x| x[0].maximum(&x[1])),
        case("minimum", &[(&[2, 3], D), (&[3], U)], |x| {
            x[0].minimum(&x[1])
        }),
        case("add_scalar", &[(&[4], U)], |x| x[0].add_scalar(1.5)),
        case("sub_scalar", &[(&[4], U)], |x| x[0].sub_scalar(0.5)),
        case("rsub_scalar", &[(&[4], U)], |x| x[0].rsub_scalar(2.0)),
        case("mul_scalar", &[(&[4], U)], |x| x[0].mul_scalar(-3.0)),
        case("div_scalar", &[(&[4], U)], |x| x[0].div_scalar(4.0)),
        case("pow_cube_negative_base", &[(&[5], NZ)], |x| {
            x[0].pow_scalar(3.0)
        }),
        case("pow_half", &[(&[5], POS)], |x| x[0].pow_scalar(0.5)),
        case("neg", &[(&[4], U)], |x| x[0].neg()),
        case("relu", &[(&[8], NZ)], |x| x[0].relu()),
        case("leaky_relu", &[(&[8], NZ)], |x| x[0].leaky_relu(0.1)),
        case("silu", &[(&[8], U)], |x| x[0].silu()),
        case("gelu", &[(&[8], U)], |x| x[0].gelu()),
        case("sigmoid", &[(&[8], U)], |x| x[0].sigmoid()),
        case("tanh", &[(&[8], U)], |x| x[0].tanh()),
        case("exp", &[(&[6], U)], |x| x[0].exp()),
        case("log", &[(&[6], POS)], |x| x[0].log()),
        case("abs", &[(&[6], NZ)], |x| x[0].abs()),
        case("sqrt", &[(&[6], POS)], |x| x[0].sqrt()),
        case("rsqrt", &[(&[6], POS)], |x| x[0].rsqrt()),
        case("recip", &[(&[6], POS)], |x| x[0].recip()),
        case("square", &[(&[6], U)], |x| x[0].square()),
        case("sin", &[(&[6], U)], |x| x[0].sin()),
        case("cos", &[(&[6], U)], |x| x[0].cos()),
        case("clamp", &[(&[3, 4], U)], |x| x[0].clamp(-1.0, 1.0)),
        case("sum", &[(&[2, 3], U)], |x| x[0].sum()),
        case("mean", &[(&[2, 3], U)], |x| x[0].mean()),
        case("sum_dim0", &[(&[2, 3, 4], U)], |x| x[0].sum_dim(0, false)),
        case("sum_dim1_keep", &[(&[2, 3, 4], U)], |x| {
            x[0].sum_dim(1, true)
        }),
        case("sum_dim_last", &[(&[2, 3, 4], U)], |x| {
            x[0].sum_dim(-1, false)
        }),
        case("mean_dim", &[(&[3, 4], U)], |x| x[0].mean_dim(-1, true)),
        case("var_dim", &[(&[3, 4], U)], |x| x[0].var_dim(1, false)),
        case("max", &[(&[7], D)], |x| x[0].max()),
        case("min", &[(&[2, 3], D)], |x| x[0].min()),
        case("max_dim", &[(&[3, 4], D)], |x| x[0].max_dim(1, false)),
        case("min_dim_keep", &[(&[3, 4], D)], |x| x[0].min_dim(0, true)),
        case("reshape", &[(&[2, 6], U)], |x| {
            x[0].reshape(&[3, 4]).square()
        }),
        case("unsqueeze_squeeze", &[(&[3], U)], |x| {
            x[0].unsqueeze(0).mul(&x[0].unsqueeze(1)).squeeze()
        }),
        case("permute", &[(&[2, 3, 4], U)], |x| {
            x[0].permute(&[2, 0, 1])
                .mul(&x[0].permute(&[2, 0, 1]).sin())
        }),
        case("transpose", &[(&[3, 4], U)], |x| x[0].transpose().exp()),
        case("expand", &[(&[3, 1], U)], |x| {
            x[0].expand(&[2, 3, 4]).square()
        }),
        case("narrow", &[(&[4, 5], U)], |x| x[0].narrow(1, 1, 3).square()),
        case("cat", &[(&[2, 3], U), (&[2, 2], U)], |x| {
            Tensor::cat(&[x[0].clone(), x[1].clone()], 1).square()
        }),
        case("stack", &[(&[2, 3], U), (&[2, 3], U)], |x| {
            Tensor::stack(&[x[0].clone(), x[1].sin()], 1)
        }),
        case("split", &[(&[5, 2], U)], |x| {
            let parts = x[0].split(2, 0);
            parts[0].sum().add(&parts[2].square().sum())
        }),
        case("index_select_rows", &[(&[5, 3], U)], |x| {
            x[0].index_select(0, &[4, 0, 4, 2]).square()
        }),
        case("index_select_cols", &[(&[2, 4, 3], U)], |x| {
            x[0].index_select(1, &[1, 1, 3]).exp()
        }),
        case("matmul", &[(&[3, 4], U), (&[4, 2], U)], |x| {
            x[0].matmul(&x[1])
        }),
        case("matmul_nd_by_2d", &[(&[2, 3, 4], U), (&[4, 5], U)], |x| {
            x[0].matmul(&x[1])
        }),
        case("matmul_batched", &[(&[2, 3, 4], U), (&[2, 4, 2], U)], |x| {
            x[0].matmul(&x[1])
        }),
        case(
            "matmul_2d_by_batched",
            &[(&[3, 4], U), (&[2, 4, 2], U)],
            |x| x[0].matmul(&x[1]),
        ),
        case("softmax_last", &[(&[3, 5], U)], |x| x[0].softmax(-1)),
        case("softmax_first", &[(&[3, 5], U)], |x| x[0].softmax(0)),
        case("log_softmax", &[(&[2, 3, 4], U)], |x| x[0].log_softmax(1)),
        case("where_cond", &[(&[2, 3], U), (&[2, 3], U)], |x| {
            let cond = x[0].gt(&x[1]);
            Tensor::where_cond(&cond, &x[0].square(), &x[1].exp())
        }),
        case("where_cond_broadcast", &[(&[2, 3], U), (&[3], U)], |x| {
            let cond = Tensor::from_data(&[1.0, 0.0], &[2, 1], &x[0].device);
            Tensor::where_cond(&cond, &x[0].square(), &x[1].exp())
        }),
        // Both sides broadcast, along different dims, under a full-size mask.
        case(
            "where_cond_broadcast_sides",
            &[(&[2, 1], U), (&[3], U)],
            |x| {
                let mask = [1.0, 0.0, 1.0, 0.0, 1.0, 1.0];
                let cond = Tensor::from_data(&mask, &[2, 3], &x[0].device);
                Tensor::where_cond(&cond, &x[0].square(), &x[1].exp())
            },
        ),
        case("masked_fill", &[(&[3, 3], U)], |x| {
            let mask = Tensor::from_data(
                &[0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                &[3, 3],
                &x[0].device,
            );
            x[0].masked_fill(&mask, -1e9).softmax(-1)
        }),
        case("tril", &[(&[2, 3, 4], U)], |x| x[0].tril(0).exp()),
        case("tril_negative", &[(&[4, 3], U)], |x| x[0].tril(-1).square()),
        case("triu", &[(&[3, 5], U)], |x| x[0].triu(1).exp()),
        case("triu_negative", &[(&[2, 4, 4], U)], |x| x[0].triu(-2).sin()),
        case("shared_subexpression", &[(&[4], U), (&[4], U)], |x| {
            let h = x[0].mul(&x[1]).tanh();
            h.mul(&h).add(&h.mul(&x[0]))
        }),
        case(
            "mlp",
            &[(&[4, 3], U), (&[3, 5], U), (&[5], U), (&[5, 2], U)],
            |x| {
                x[0].matmul(&x[1])
                    .add(&x[2])
                    .gelu()
                    .matmul(&x[3])
                    .log_softmax(-1)
            },
        ),
    ]
}

pub(crate) fn make_inputs(case: &Case, device: &Device) -> Vec<Tensor> {
    let mut rng = StdRng::seed_from_u64(0x5eed ^ case.name.len() as u64);
    case.inputs
        .iter()
        .map(|(shape, init)| {
            let n: usize = shape.iter().product();
            if let Init::Distinct = init {
                let mut data: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 1.0).collect();
                for i in (1..n).rev() {
                    data.swap(i, rng.gen_range(0..=i));
                }
                return Tensor::from_data(&data, shape, device);
            }
            let data: Vec<f32> = (0..n)
                .map(|_| match *init {
                    Init::Uniform(lo, hi) => rng.gen_range(lo..hi),
                    Init::Distinct => unreachable!(),
                    Init::AwayFromZero(lo, hi) => {
                        let v: f32 = rng.gen_range(lo..hi);
                        if v.abs() < 0.2 {
                            v + 0.4 * v.signum()
                        } else {
                            v
                        }
                    }
                })
                .collect();
            Tensor::from_data(&data, shape, device)
        })
        .collect()
}

/// Fixed random weights so the checked scalar `sum(w * f(x))` exercises
/// every output element with a different coefficient.
fn projection(shape: &[usize], device: &Device) -> Tensor {
    let mut rng = StdRng::seed_from_u64(7);
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| rng.gen_range(0.5..1.5)).collect();
    Tensor::from_data(&data, shape, device)
}

/// Analytic gradients of `sum(w * f(inputs))` for each input.
fn analytic_grads(case: &Case, inputs: &[Tensor]) -> (Vec<f32>, Vec<Vec<f32>>) {
    let leaves: Vec<Tensor> = inputs.iter().map(|t| t.detach().requires_grad_()).collect();
    let out = (case.f)(&leaves);
    let w = projection(&out.shape, &out.device);
    out.mul(&w).sum().backward();
    let grads = leaves
        .iter()
        .map(|leaf| {
            leaf.grad()
                .unwrap_or_else(|| panic!("{}: no gradient reached an input", case.name))
                .to_vec()
        })
        .collect();
    (out.to_vec(), grads)
}

/// Check every case's gradients against central finite differences.
pub(crate) fn check_gradients(case: &Case) {
    let device = Device::cpu();
    let inputs = make_inputs(case, &device);
    let (_, analytic) = analytic_grads(case, &inputs);
    let w_shape = no_grad(|| (case.f)(&inputs)).shape;
    let w = projection(&w_shape, &device);
    let loss = |xs: &[Tensor]| no_grad(|| (case.f)(xs).mul(&w).sum().item()) as f64;

    let h = 1e-2f32;
    for (i, input) in inputs.iter().enumerate() {
        let base = input.to_vec();
        for j in 0..base.len() {
            let eval = |delta: f32| {
                let mut data = base.clone();
                data[j] += delta;
                let mut xs = inputs.clone();
                xs[i] = Tensor::from_data(&data, &input.shape, &device);
                loss(&xs)
            };
            let numeric = (eval(h) - eval(-h)) / (2.0 * h as f64);
            let got = analytic[i][j] as f64;
            let tol = 2e-3 + 2e-2 * numeric.abs();
            assert!(
                (got - numeric).abs() <= tol,
                "{}: d/d(input {i})[{j}] analytic {got:.6} vs numeric {numeric:.6}",
                case.name
            );
        }
    }
}

#[test]
fn gradients_match_finite_differences() {
    for case in cases() {
        check_gradients(&case);
    }
}

/// With `FERROTENSOR_RUN_GPU_TESTS=1`, check that each case's forward values and
/// gradients on the GPU match the CPU.
pub(crate) fn check_gpu_parity(cases: &[Case]) {
    if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping GPU parity; set FERROTENSOR_RUN_GPU_TESTS=1 to enable");
        return;
    }
    let gpu = shared_gpu();
    let cpu = Device::cpu();
    let close = |a: &[f32], b: &[f32], what: &str| {
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (k, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() <= 1e-4 + 1e-3 * y.abs(),
                "{what}[{k}]: gpu {x} vs cpu {y}"
            );
        }
    };
    for case in cases {
        let (cpu_out, cpu_grads) = analytic_grads(case, &make_inputs(case, &cpu));
        let (gpu_out, gpu_grads) = analytic_grads(case, &make_inputs(case, &gpu));
        close(&gpu_out, &cpu_out, &format!("{} forward", case.name));
        for (i, (g, c)) in gpu_grads.iter().zip(&cpu_grads).enumerate() {
            close(g, c, &format!("{} grad {i}", case.name));
        }
    }
}

#[test]
fn gpu_matches_cpu() {
    check_gpu_parity(&cases());
}

// ============================================================================
// AUTOGRAD ENGINE BEHAVIOUR
// ============================================================================

fn cpu_leaf(data: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_data(data, shape, &Device::cpu()).requires_grad_()
}

#[test]
fn gradients_accumulate_across_backward_calls() {
    let w = cpu_leaf(&[1.0, 2.0], &[2]);
    w.mul_scalar(3.0).sum().backward();
    w.mul_scalar(3.0).sum().backward();
    assert_eq!(w.grad().unwrap().to_vec(), vec![6.0, 6.0]);
    w.zero_grad();
    assert!(w.grad().is_none());
}

#[test]
fn leaf_grads_do_not_alias() {
    // add hands the same gradient to both inputs; each leaf needs its own copy.
    let a = cpu_leaf(&[1.0], &[1]);
    let b = cpu_leaf(&[2.0], &[1]);
    a.add(&b).sum().backward();
    a.grad().unwrap().copy_from_slice(&[10.0]);
    assert_eq!(b.grad().unwrap().to_vec(), vec![1.0]);
}

#[test]
fn no_grad_records_nothing() {
    let w = cpu_leaf(&[1.0], &[1]);
    let y = no_grad(|| w.mul_scalar(2.0));
    assert!(!y.requires_grad);
    assert!(y.is_leaf());
    assert!(crate::tensor::is_grad_enabled());
}

#[test]
fn detach_stops_gradient() {
    let w = cpu_leaf(&[3.0], &[1]);
    let y = w.mul(&w.detach());
    y.sum().backward();
    assert_eq!(w.grad().unwrap().to_vec(), vec![3.0]);
}

#[test]
fn backward_with_explicit_seed() {
    let w = cpu_leaf(&[1.0, 2.0], &[2]);
    let seed = Tensor::from_data(&[0.5, -1.0], &[2], &Device::cpu());
    w.square().backward_with(&seed);
    assert_eq!(w.grad().unwrap().to_vec(), vec![1.0, -4.0]);
}

#[test]
fn deep_graphs_do_not_overflow_the_stack() {
    let w = cpu_leaf(&[1.0], &[1]);
    let mut y = w.clone();
    for _ in 0..20_000 {
        y = y.add_scalar(0.0);
    }
    y.sum().backward();
    assert_eq!(w.grad().unwrap().to_vec(), vec![1.0]);
}

#[test]
fn ops_without_grad_inputs_build_no_graph() {
    let x = Tensor::ones(&[2], &Device::cpu());
    let y = x.exp().add(&x);
    assert!(y.is_leaf());
    assert_eq!(y.grad_fn_name(), None);
}

#[test]
fn reductions_return_scalars() {
    let x = Tensor::from_data(&[1.0, 5.0, 3.0, 2.0], &[2, 2], &Device::cpu());
    assert_eq!(x.sum().shape, Vec::<usize>::new());
    assert_eq!(x.sum().item(), 11.0);
    assert_eq!(x.max().item(), 5.0);
    assert_eq!(x.argmax(), 1);
    assert_eq!(x.argmin(), 0);
    assert_eq!(x.argmax_dim(1).to_vec(), vec![1.0, 0.0]);
    assert_eq!(x.mean_dim(0, false).to_vec(), vec![2.0, 3.5]);
}

#[test]
fn chunk_and_cat_round_trip() {
    let x = Tensor::arange(0.0, 10.0, 1.0, &Device::cpu()).reshape(&[5, 2]);
    let parts = x.chunk(2, 0);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].shape, vec![3, 2]);
    assert_eq!(parts[1].shape, vec![2, 2]);
    assert_eq!(Tensor::cat(&parts, 0).to_vec(), x.to_vec());
}

#[test]
fn operators_and_constructors() {
    let d = Device::cpu();
    let a = Tensor::from_data(&[1.0, 2.0], &[2], &d);
    let b = Tensor::full(&[2], 4.0, &d);
    assert_eq!((&a + &b).to_vec(), vec![5.0, 6.0]);
    assert_eq!((&b / 2.0).to_vec(), vec![2.0, 2.0]);
    assert_eq!((-&a).to_vec(), vec![-1.0, -2.0]);
    assert_eq!(Tensor::arange(0.0, 1.0, 0.25, &d).numel(), 4);
    assert_eq!(
        Tensor::linspace(0.0, 1.0, 3, &d).to_vec(),
        vec![0.0, 0.5, 1.0]
    );
    assert_eq!(Tensor::eye(2, &d).to_vec(), vec![1.0, 0.0, 0.0, 1.0]);
    assert_eq!(format!("{}", Tensor::scalar(1.5, &d)), "tensor(1.5000)");
}

#[test]
fn assign_updates_every_clone() {
    let d = Device::cpu();
    let p = Tensor::zeros(&[2], &d);
    let alias = p.clone();
    p.assign(&Tensor::ones(&[2], &d));
    assert_eq!(alias.to_vec(), vec![1.0, 1.0]);
}

#[test]
fn tril_and_triu_pick_triangles() {
    let x = Tensor::arange(1.0, 10.0, 1.0, &Device::cpu()).reshape(&[3, 3]);
    assert_eq!(
        x.tril(0).to_vec(),
        vec![1.0, 0.0, 0.0, 4.0, 5.0, 0.0, 7.0, 8.0, 9.0]
    );
    assert_eq!(
        x.triu(1).to_vec(),
        vec![0.0, 2.0, 3.0, 0.0, 0.0, 6.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        x.tril(-1).to_vec(),
        vec![0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 7.0, 8.0, 0.0]
    );
    // tril(k) + triu(k + 1) splits the matrix, also for non-square shapes.
    let y = Tensor::randn(&[2, 3, 5], &Device::cpu());
    let parts = y.tril(1).add(&y.triu(2));
    assert_eq!(parts.to_vec(), y.to_vec());
}

#[test]
#[should_panic(expected = "at least 2 dims")]
fn tril_needs_a_matrix() {
    Tensor::ones(&[3], &Device::cpu()).tril(0);
}

#[test]
#[should_panic(expected = "cannot be broadcast")]
fn incompatible_shapes_panic() {
    let d = Device::cpu();
    Tensor::zeros(&[2, 3], &d).add(&Tensor::zeros(&[2], &d));
}

// ============================================================================
// WHERE
// ============================================================================

#[test]
fn where_cond_ignores_the_side_it_does_not_pick() {
    let d = Device::cpu();
    let x = Tensor::from_data(&[0.0, 2.0], &[2], &d);
    let zero = Tensor::zeros(&[], &d);
    // log(0) = -inf is on the side that element 0 does not pick.
    let out = Tensor::where_cond(&x.gt(&zero), &x.log(), &zero);
    assert_eq!(out.to_vec(), vec![0.0, 2f32.ln()]);
}

/// Values and gradients of `where_cond` when both sides hold infinities and
/// NaNs, on `device`. The picked values must come through bit for bit (a NaN
/// with a payload and a negative zero show a copy from arithmetic), and each
/// element's gradient must go to the side that supplied it and be exactly 0
/// on the other, also when that gradient is infinite. In `cond`, a NaN and a
/// negative zero count as zero and a subnormal as non-zero.
fn check_where_cond_with_non_finite_values(device: &Device) {
    let (inf, nan) = (f32::INFINITY, f32::NAN);
    let payload = f32::from_bits(0x7fc0_0001);
    let subnormal = f32::from_bits(1);
    let cond_values = [1.0, 0.0, -2.0, 0.0, 0.5, 0.0, 1.0, nan, subnormal, -0.0];
    let a_values = [1.0, inf, -inf, nan, payload, 4.0, -0.0, 8.0, 9.0, 10.0];
    let b_values = [nan, 2.0, 3.0, -inf, inf, payload, 5.0, 11.0, 12.0, 13.0];
    let cond = Tensor::from_data(&cond_values, &[10], device);
    let a = Tensor::from_data(&a_values, &[10], device).requires_grad_();
    let b = Tensor::from_data(&b_values, &[10], device).requires_grad_();
    let out = Tensor::where_cond(&cond, &a, &b);
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&out.to_vec()),
        bits(&[1.0, 2.0, -inf, -inf, payload, payload, -0.0, 11.0, 9.0, 13.0]),
        "values on {}",
        device.name()
    );
    let seed = [inf, 2.0, 3.0, inf, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    out.backward_with(&Tensor::from_data(&seed, &[10], device));
    assert_eq!(
        a.grad().unwrap().to_vec(),
        vec![inf, 0.0, 3.0, 0.0, 5.0, 0.0, 7.0, 0.0, 9.0, 0.0]
    );
    assert_eq!(
        b.grad().unwrap().to_vec(),
        vec![0.0, 2.0, 0.0, inf, 0.0, 6.0, 0.0, 8.0, 0.0, 10.0]
    );
}

#[test]
fn where_cond_copies_non_finite_values() {
    check_where_cond_with_non_finite_values(&Device::cpu());
}

#[test]
fn where_cond_copies_non_finite_values_on_gpu() {
    let Some(gpu) = test_gpu() else { return };
    check_where_cond_with_non_finite_values(&gpu);
}

// ============================================================================
// GPU REDUCTIONS
// ============================================================================

/// The GPU when `FERROTENSOR_RUN_GPU_TESTS=1`.
fn test_gpu() -> Option<SharedGpu> {
    if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping GPU reductions; set FERROTENSOR_RUN_GPU_TESTS=1 to enable");
        return None;
    }
    Some(shared_gpu())
}

/// Makes the GPU tests of this binary run one at a time, so that at most one
/// shared device exists. A test holds its [`SharedGpu`] for its whole body, so
/// `--test-threads` of any value gives the results of `--test-threads=1`.
static GPU_LOCK: Mutex<()> = Mutex::new(());

/// The GPU device of the running test. The device comes before the lock, so
/// it is gone when the next test makes its own.
struct Lease {
    device: Device,
    _guard: MutexGuard<'static, ()>,
}

thread_local! {
    /// The lease this thread holds, if any, so that a helper called from a
    /// test that already holds the lock does not wait for it.
    static HELD: RefCell<Weak<Lease>> = const { RefCell::new(Weak::new()) };
}

/// The GPU device of this test, which derefs to [`Device`], with the lock that
/// keeps the other tests waiting until the last one of this thread is dropped.
pub(crate) struct SharedGpu(Rc<Lease>);

impl Deref for SharedGpu {
    type Target = Device;

    fn deref(&self) -> &Device {
        &self.0.device
    }
}

/// The GPU device of this test, dropped at its end.
///
/// No device may be alive when the process exits: the NVIDIA Vulkan driver
/// recompiles busy pipelines on a thread of its own, and an exit during such a
/// compile ends in a segmentation fault in that thread. Dropping the device
/// waits for the thread.
///
/// The adapter stays, and the Vulkan instance with it: on an NVIDIA L4, making
/// an instance per test found no GPU any more part way through the tests.
///
/// On DX12 one device serves every test: on WARP, its software adapter,
/// creating a device per test failed with `OutOfMemory` after about 20 devices
/// in one process.
pub(crate) fn shared_gpu() -> SharedGpu {
    static ADAPTER: OnceLock<wgpu::Adapter> = OnceLock::new();
    static DX12: OnceLock<Device> = OnceLock::new();
    HELD.with(|held| {
        if let Some(lease) = held.borrow().upgrade() {
            return SharedGpu(lease);
        }
        // A test that panicked while holding the lock does not stop the others.
        let guard = GPU_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        let device = DX12.get().cloned().unwrap_or_else(|| {
            let adapter = ADAPTER.get_or_init(|| {
                let device =
                    Device::gpu().expect("FERROTENSOR_RUN_GPU_TESTS=1 but no GPU is available");
                device.gpu_ctx().expect("GPU device").adapter.clone()
            });
            let device = device_on(adapter, adapter.limits());
            if adapter.get_info().backend == wgpu::Backend::Dx12 {
                DX12.get_or_init(|| device.clone());
            }
            device
        });
        let lease = Rc::new(Lease {
            device,
            _guard: guard,
        });
        *held.borrow_mut() = Rc::downgrade(&lease);
        SharedGpu(lease)
    })
}

#[test]
fn full_reductions_match_cpu_on_gpu() {
    let Some(gpu) = test_gpu() else { return };
    let cpu = Device::cpu();
    let mut rng = StdRng::seed_from_u64(11);
    for n in [1, 255, 256, 257, 65_537, 1_000_003, 4096 * 4096] {
        let data: Vec<f32> = (0..n).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let (c, g) = (
            Tensor::from_data(&data, &[n], &cpu),
            Tensor::from_data(&data, &[n], &gpu),
        );
        // max and min do not depend on the order of the elements.
        assert_eq!(g.max().item(), c.max().item(), "max of {n}");
        assert_eq!(g.min().item(), c.min().item(), "min of {n}");
        // The GPU adds in a different order than the CPU's left-to-right loop;
        // each order's rounding error is a few f32 epsilons per element of
        // sum(|x|) at most, so allow 1e-6 of sum(|x|) between them.
        let abs: f64 = data.iter().map(|v| v.abs() as f64).sum();
        let (gs, cs) = (g.sum().item(), c.sum().item());
        assert!(
            ((gs - cs) as f64).abs() <= 1e-6 * abs,
            "sum of {n}: gpu {gs} vs cpu {cs}"
        );
    }
}

/// Values with many ties, and NaN at `nans`.
fn tied(n: usize, nans: &[usize]) -> Vec<f32> {
    let mut data: Vec<f32> = (0..n).map(|i| ((i * 7919) % 13) as f32 - 6.0).collect();
    for &i in nans {
        data[i] = f32::NAN;
    }
    data
}

#[test]
fn arg_reductions_match_cpu_on_gpu() {
    let Some(gpu) = test_gpu() else { return };
    let cpu = Device::cpu();
    let cases: [(&[usize], &[usize]); 6] = [
        (&[1_000_003], &[]),
        (&[1_000_003], &[500_000, 900_000]),
        (&[3, 5, 4], &[]),
        (&[3, 5, 4], &[7, 9, 30, 31, 59]),
        (&[2, 100_000], &[150_000]),
        (&[70_000, 3], &[4, 5, 100]),
    ];
    for (shape, nans) in cases {
        let data = tied(shape.iter().product(), nans);
        let (c, g) = (
            Tensor::from_data(&data, shape, &cpu),
            Tensor::from_data(&data, shape, &gpu),
        );
        assert_eq!(g.argmax(), c.argmax(), "argmax {shape:?}");
        assert_eq!(g.argmin(), c.argmin(), "argmin {shape:?}");
        for d in 0..shape.len() {
            for smallest in [false, true] {
                assert_eq!(
                    g.arg_reduce_raw(d, smallest).to_vec(),
                    c.arg_reduce_raw(d, smallest).to_vec(),
                    "arg_reduce {shape:?} dim {d} smallest {smallest}"
                );
            }
        }
    }
}

#[test]
fn gpu_argmax_index_is_exact_past_f32_integers() {
    let Some(gpu) = test_gpu() else { return };
    // 2^24 + 1 is the first integer f32 cannot hold.
    let n = (1 << 24) + 2;
    let mut data = vec![0.0; n];
    data[n - 1] = 1.0;
    data[n - 2] = -1.0;
    let x = Tensor::from_vec(data, &[n], &gpu);
    assert_eq!(x.argmax(), n - 1);
    assert_eq!(x.argmin(), n - 2);
}

// ============================================================================
// GPU SCATTER-ADD
// ============================================================================

/// The weight gradient of an embedding lookup of `ids` (stored as `f32`)
/// with a seeded upstream gradient, on `device`.
fn embedding_grad(ids: &[f32], vocab: usize, dim: usize, device: &Device) -> Vec<f32> {
    let weight = Tensor::zeros(&[vocab, dim], device).requires_grad_();
    let x = Tensor::from_data(ids, &[ids.len()], device);
    let seed: Vec<f32> = (0..ids.len() * dim)
        .map(|i| ((i * 7919) % 101) as f32 * 0.37 - 17.0)
        .collect();
    let seed = Tensor::from_data(&seed, &[ids.len(), dim], device);
    weight.embedding(&x).mul(&seed).sum().backward();
    weight.grad().unwrap().to_vec()
}

/// The gradient of `index_select(dim, indices)` on a `shape` tensor with a
/// seeded upstream gradient, on `device`.
fn index_select_grad(shape: &[usize], dim: usize, indices: &[usize], device: &Device) -> Vec<f32> {
    let x = Tensor::zeros(shape, device).requires_grad_();
    let y = x.index_select(dim as isize, indices);
    let seed: Vec<f32> = (0..y.numel())
        .map(|i| ((i * 104_729) % 97) as f32 * 0.29 - 13.0)
        .collect();
    y.mul(&Tensor::from_data(&seed, &y.shape, device))
        .sum()
        .backward();
    x.grad().unwrap().to_vec()
}

/// The GPU scatter-add adds each row's gradients in position order, as the
/// CPU does, so the gradients match bit for bit: repeated ids, ids out of
/// range (negative, too large, NaN), fractional ids and id counts that are
/// not powers of two.
#[test]
fn scatter_backward_matches_cpu_on_gpu() {
    let Some(gpu) = test_gpu() else { return };
    let cpu = Device::cpu();
    for (n, vocab, dim) in [(1, 3, 2), (5, 4, 1), (300, 17, 3), (4097, 1000, 5)] {
        let mut ids: Vec<f32> = (0..n).map(|i| ((i * i * 31 + 7) % vocab) as f32).collect();
        if n > 4 {
            ids[1] = -1.0;
            ids[2] = vocab as f32;
            ids[3] = f32::NAN;
            ids[4] = 2.5;
        }
        assert_eq!(
            embedding_grad(&ids, vocab, dim, &gpu),
            embedding_grad(&ids, vocab, dim, &cpu),
            "embedding, {n} ids"
        );
    }
    for (shape, dim, indices) in [
        (&[5, 3][..], 0, &[4, 0, 4, 2][..]),
        (&[2, 4, 3], 1, &[1, 1, 3, 1, 0]),
        (&[3, 2, 6], 2, &[5, 5, 5, 0]),
        (&[64, 9], 0, &[]),
    ] {
        assert_eq!(
            index_select_grad(shape, dim, indices, &gpu),
            index_select_grad(shape, dim, indices, &cpu),
            "index_select({dim}) of {shape:?}"
        );
    }
}

/// `cat` copies on the GPU and gives the CPU's values exactly, along every
/// dim and with an empty part.
#[test]
fn cat_matches_cpu_on_gpu() {
    let Some(gpu) = test_gpu() else { return };
    let cpu = Device::cpu();
    let mut rng = StdRng::seed_from_u64(12);
    for dim in 0..3 {
        let shapes: Vec<Vec<usize>> = [3, 0, 1, 4]
            .iter()
            .map(|&k| {
                let mut s = vec![2, 5, 3];
                s[dim] = k;
                s
            })
            .collect();
        let datas: Vec<Vec<f32>> = shapes
            .iter()
            .map(|s| (0..s.iter().product()).map(|_| rng.gen()).collect())
            .collect();
        let on = |d: &Device| {
            let parts: Vec<Tensor> = shapes
                .iter()
                .zip(&datas)
                .map(|(s, v)| Tensor::from_data(v, s, d))
                .collect();
            let out = Tensor::cat(&parts, dim as isize);
            (out.shape.clone(), out.to_vec())
        };
        assert_eq!(on(&gpu), on(&cpu), "cat along {dim}");
    }
}

// ============================================================================
// OP FUSION
// ============================================================================

/// Runs `f` on the GPU with fusion off and then on and checks that the
/// results are bit-identical.
fn assert_fusion_matches(name: &str, gpu: &Device, f: impl Fn(&Device) -> Vec<f32>) {
    let ctx = gpu.gpu_ctx().expect("GPU device");
    if !ctx.engine.has("fused") {
        eprintln!("skipping {name}: this GPU cannot bind enough buffers for the fused kernel");
        return;
    }
    let was = ctx.fusion();
    ctx.set_fusion(false);
    let off = f(gpu);
    ctx.set_fusion(true);
    let on = f(gpu);
    ctx.set_fusion(was);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(off.len(), on.len(), "{name}: lengths differ");
    assert_eq!(
        bits(&on),
        bits(&off),
        "{name}: fused result differs from unfused"
    );
}

fn seeded(shape: &[usize], seed: u64, device: &Device) -> Tensor {
    let mut rng = StdRng::seed_from_u64(seed);
    Tensor::randn_with(shape, &mut rng, device)
}

#[test]
fn fused_chains_match_unfused_on_gpu() {
    let Some(gpu) = test_gpu() else { return };

    // The tensor-api benchmark's chain: 100 ops, with x re-read every 4.
    assert_fusion_matches("op chain", &gpu, |d| {
        let x = seeded(&[1000], 1, d);
        let mut y = x.clone();
        for i in 0..25 {
            y = y
                .mul_scalar(1.001)
                .add_scalar(0.01 * i as f32)
                .tanh()
                .add(&x);
        }
        y.to_vec()
    });

    // Every unary op code that has a public method, chained.
    assert_fusion_matches("unary ops", &gpu, |d| {
        let x = seeded(&[777], 2, d);
        let y = x
            .relu()
            .add(&x.sigmoid())
            .add(&x.tanh())
            .add(&x.silu())
            .add(&x.gelu());
        let z = y
            .abs()
            .add_scalar(0.5)
            .sqrt()
            .log()
            .exp()
            .neg()
            .square()
            .clamp(-2.0, 2.0);
        let w = z
            .mul(&x)
            .sub(&x.sin())
            .add(&x.cos())
            .div(&z.add_scalar(3.0));
        w.maximum(&x).minimum(&y).to_vec()
    });

    // Groups closed by a matmul, a broadcasting add and a reduction.
    assert_fusion_matches("interrupted", &gpu, |d| {
        let a = seeded(&[16, 32], 3, d);
        let w = seeded(&[32, 8], 4, d);
        let bias = seeded(&[8], 5, d);
        let h = a.mul_scalar(0.5).tanh().matmul(&w);
        let h = h.add(&bias).relu().mul_scalar(2.0);
        let s = h.sum();
        let mut out = h.add_scalar(1.0).to_vec();
        out.push(s.item());
        out
    });

    // The same buffer on both sides, and a chain longer than a batch.
    assert_fusion_matches("aliasing and length", &gpu, |d| {
        let x = seeded(&[300], 6, d);
        let mut y = x.add(&x).mul(&x);
        for i in 0..300 {
            y = if i % 2 == 0 {
                y.mul_scalar(0.999)
            } else {
                y.add_scalar(0.001)
            };
        }
        y.to_vec()
    });

    // Large enough to need the second grid dimension.
    assert_fusion_matches("large", &gpu, |d| {
        let x = seeded(&[70_000], 7, d);
        x.mul_scalar(3.0).add_scalar(-1.0).tanh().mul(&x).to_vec()
    });

    // Every intermediate held, so every one is stored.
    assert_fusion_matches("held intermediates", &gpu, |d| {
        let x = seeded(&[333], 10, d);
        let mut kept = vec![x.clone()];
        for i in 0..40 {
            let last = &kept[kept.len() - 1];
            let next = match i % 3 {
                0 => last.tanh(),
                1 => last.mul(&x),
                _ => last.add_scalar(0.5),
            };
            kept.push(next);
        }
        kept.iter().flat_map(Tensor::to_vec).collect()
    });

    // Some intermediates held and some dropped, and inputs dropped while
    // their group is still open.
    assert_fusion_matches("held and dropped", &gpu, |d| {
        let x = seeded(&[500], 11, d);
        let mut kept = Vec::new();
        let mut y = x.sigmoid();
        for k in 0..30 {
            let w = seeded(&[500], 20 + k, d);
            y = y.mul(&w).add_scalar(0.1).tanh();
            if k % 4 == 0 {
                kept.push(y.clone());
            }
        }
        kept.push(y);
        kept.iter().flat_map(Tensor::to_vec).collect()
    });
}

/// Without autograd a fused chain keeps its intermediates in registers: the
/// benchmark's 100-op chain is one dispatch that loads `x` once and stores
/// only its result. Every step used to store its result, six steps at most to
/// a dispatch.
#[test]
fn fused_chain_stores_only_its_result_on_gpu() {
    let Some(gpu) = test_gpu() else { return };
    let ctx = gpu.gpu_ctx().expect("GPU device");
    let chain = |x: &Tensor| {
        let mut y = x.clone();
        for i in 0..25 {
            y = y
                .mul_scalar(1.001)
                .add_scalar(0.01 * i as f32)
                .tanh()
                .add(x);
        }
        y.to_vec()
    };
    let recorded = std::cell::Cell::new(None);
    assert_fusion_matches("stores of the op chain", &gpu, |d| {
        let x = seeded(&[64], 1, d);
        ctx.last_fused();
        let y = chain(&x);
        recorded.set(ctx.last_fused());
        y
    });
    if !ctx.engine.has("fused") {
        return;
    }
    let one_store = Some(GroupSummary {
        steps: 100,
        loads: 1,
        stores: 1,
    });
    assert_eq!(recorded.into_inner(), one_store);

    // The same under `no_grad`, with `x` requiring a gradient.
    let was = ctx.fusion();
    ctx.set_fusion(true);
    let x = seeded(&[64], 1, &gpu).requires_grad_();
    ctx.last_fused();
    no_grad(|| chain(&x));
    let recorded = ctx.last_fused();
    ctx.set_fusion(was);
    assert_eq!(recorded, one_store);
}

/// A result no tensor holds goes back to the pool at the next step of its
/// group, unwritten, and a later step of the same group reuses its buffer.
#[test]
fn fused_dead_result_returns_to_the_pool_on_gpu() {
    let Some(gpu) = test_gpu() else { return };
    let ctx = gpu.gpu_ctx().expect("GPU device");
    if !ctx.engine.has("fused") {
        eprintln!("skipping: this GPU cannot bind enough buffers for the fused kernel");
        return;
    }
    let n = 12_347;
    let bytes = (n * 4) as u64;
    let run = |fused: bool| {
        let was = ctx.fusion();
        ctx.set_fusion(fused);
        gpu.synchronize();
        // Empty, so it has room for a and holds no other buffer of its size.
        ctx.clear_pool();
        ctx.last_fused();
        let x = seeded(&[n], 13, &gpu);
        let a = x.tanh();
        let b = a.exp();
        drop(a);
        let c = b.mul_scalar(0.5);
        let after_c = ctx.pooled(bytes);
        let e = c.add(&b);
        let after_e = ctx.pooled(bytes);
        let values = [b.to_vec(), c.to_vec(), e.to_vec()].concat();
        ctx.set_fusion(was);
        (after_c, after_e, ctx.last_fused(), values)
    };
    let (after_c, after_e, recorded, fused) = run(true);
    assert_eq!(
        (after_c, after_e),
        (1, 0),
        "a's buffer is in the pool after c and taken by e"
    );
    let stores_b_c_e = GroupSummary {
        steps: 4,
        loads: 1,
        stores: 3,
    };
    assert_eq!(recorded, Some(stores_b_c_e));
    let (_, _, _, unfused) = run(false);
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&fused), bits(&unfused));
}

#[test]
fn fused_gradients_match_unfused_on_gpu() {
    let Some(gpu) = test_gpu() else { return };
    assert_fusion_matches("gradients", &gpu, |d| {
        let w = seeded(&[64], 8, d).requires_grad_();
        let x = seeded(&[64], 9, d);
        let loss = w
            .mul(&x)
            .tanh()
            .mul_scalar(2.0)
            .add(&w.sigmoid())
            .square()
            .sum();
        loss.backward();
        let mut out = w.grad().expect("gradient").to_vec();
        out.push(loss.item());
        out
    });
}

#[test]
fn tiled_matmul_matches_cpu_across_tile_boundaries_on_gpu() {
    let Some(gpu) = test_gpu() else { return };
    let cpu = Device::cpu();
    for (a_shape, b_shape) in [
        (vec![1, 1], vec![1, 1]),
        (vec![17, 31], vec![31, 53]),
        (vec![64, 64], vec![64, 64]),
        (vec![73, 19], vec![19, 131]),
        (vec![3, 67, 29], vec![3, 29, 71]),
        (vec![3, 67, 29], vec![29, 71]),
    ] {
        let a_cpu = seeded(&a_shape, 101, &cpu);
        let b_cpu = seeded(&b_shape, 202, &cpu);
        let want = a_cpu.matmul(&b_cpu).to_vec();
        let got = a_cpu
            .to_device(&gpu)
            .matmul(&b_cpu.to_device(&gpu))
            .to_vec();
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let tol = 1e-4 + 1e-4 * w.abs();
            assert!(
                (g - w).abs() <= tol,
                "matmul {a_shape:?}x{b_shape:?} idx {i}: gpu={g} cpu={w}"
            );
        }
    }
}

#[test]
fn softmax_row_matches_cpu_for_large_axes_on_gpu() {
    let Some(gpu) = test_gpu() else { return };
    let cpu = Device::cpu();
    for (shape, dim) in [
        (vec![3, 64], 1),
        (vec![64, 3], 0),
        (vec![4, 300], 1),
        (vec![2, 513, 3], 1),
        (vec![1, 1024], 1),
    ] {
        let x_cpu = seeded(&shape, 303, &cpu);
        let x_gpu = x_cpu.to_device(&gpu);
        for log in [false, true] {
            let want = if log {
                x_cpu.log_softmax(dim).to_vec()
            } else {
                x_cpu.softmax(dim).to_vec()
            };
            let got = if log {
                x_gpu.log_softmax(dim).to_vec()
            } else {
                x_gpu.softmax(dim).to_vec()
            };
            assert_eq!(got.len(), want.len());
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                let tol = 1e-4 + 1e-4 * w.abs();
                assert!(
                    (g - w).abs() <= tol,
                    "softmax(log={log}) {shape:?} dim={dim} idx {i}: gpu={g} cpu={w}"
                );
            }
        }
    }
}

/// Axes of 64 and more use `softmax_row`, which starts its max at -inf where
/// the sequential `softmax` kernel starts at the first element. Run the same
/// rows through both: a row with a NaN and a row of -inf are NaN throughout in
/// each, and a row with one -inf matches.
#[test]
fn softmax_row_matches_the_sequential_kernel_on_nan_and_neg_inf_rows_on_gpu() {
    use super::Storage;
    use crate::backend::{ComputeEngine, KernelId};
    use crate::device::Arg;

    let Some(gpu) = test_gpu() else { return };
    let ctx = gpu.gpu_ctx().expect("GPU device");
    for size in [63, 64, 65, 300] {
        let mut rng = StdRng::seed_from_u64(size as u64);
        let mut data: Vec<f32> = (0..5 * size).map(|_| rng.gen_range(-4.0..4.0)).collect();
        data[0] = f32::NAN; // row 0: NaN first
        data[size + size / 2] = f32::NAN; // row 1: NaN inside
        data[2 * size..3 * size].fill(f32::NEG_INFINITY); // row 2: all -inf
        data[3 * size + 1] = f32::NEG_INFINITY; // row 3: one masked entry
        let x = Tensor::from_vec(data, &[5, size], &gpu);
        for log in [false, true] {
            let out = Tensor::zeros(&[5, size], &gpu);
            let (Storage::Gpu(input), Storage::Gpu(output)) = (&*x.storage, &*out.storage) else {
                panic!("expected GPU storage");
            };
            let params = Arg::Params([log as u32, 5, size as u32, 1]);
            ctx.dispatch(
                KernelId::Softmax,
                &[Arg::Buffer(input), Arg::Buffer(output), params],
                ComputeEngine::workgroups_1d(5),
            );
            let want = out.to_vec();
            let got = if log { x.log_softmax(1) } else { x.softmax(1) }.to_vec();
            assert_eq!(got.len(), want.len());
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                let at = format!("size {size} log {log} row {} col {}", i / size, i % size);
                if i / size <= 2 {
                    assert!(g.is_nan() && w.is_nan(), "{at}: got {g}, sequential {w}");
                } else {
                    let tol = 1e-4 + 1e-4 * w.abs();
                    assert!(
                        g == w || (g - w).abs() <= tol,
                        "{at}: got {g}, sequential {w}"
                    );
                }
            }
        }
    }
}

/// Panics on another thread while it holds the write lock of `x`.
fn poison(x: &Tensor) {
    let x = x.clone();
    let holder = std::thread::spawn(move || {
        let super::Storage::Cpu(lock) = &*x.storage else {
            return;
        };
        let _guard = lock.write().expect("fresh lock");
        panic!("poison the lock");
    });
    assert!(holder.join().is_err(), "the lock was not poisoned");
}

/// The raw CPU ops treat a poisoned lock as `to_vec` does.
#[test]
#[should_panic(expected = "tensor lock poisoned")]
fn raw_cpu_ops_panic_on_a_poisoned_lock() {
    let x = Tensor::from_vec(vec![1.0, 2.0], &[2], &Device::cpu());
    poison(&x);
    let _ = x.neg();
}

/// Runs `f` on another thread and panics if it does not finish, so that a
/// deadlock fails the test instead of hanging it.
fn finishes(f: impl FnOnce() + Send + 'static) {
    let (done, finished) = std::sync::mpsc::channel();
    let _worker = std::thread::spawn(move || {
        f();
        done.send(())
    });
    finished
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("did not finish: a deadlock or a panic");
}

/// Checks that `op`, which locks the storages of both `x` and `y`, takes the
/// one at the lower address first: while this thread holds that one, `op` has
/// to wait for it without holding the other.
pub(crate) fn assert_locks_in_address_order(
    x: &Tensor,
    y: &Tensor,
    op: impl FnOnce() + Send + 'static,
) {
    let (super::Storage::Cpu(x), super::Storage::Cpu(y)) = (&*x.storage, &*y.storage) else {
        panic!("expected CPU storage");
    };
    let (low, high) = if std::ptr::from_ref(x) < std::ptr::from_ref(y) {
        (x, y)
    } else {
        (y, x)
    };
    let held = low.write().expect("fresh lock");
    let worker = std::thread::spawn(op);
    // Time for `op` to reach the lock it has to wait for.
    std::thread::sleep(std::time::Duration::from_millis(200));
    let high_is_free = high.try_write().is_ok();
    drop(held);
    worker.join().expect("op panicked");
    assert!(high_is_free, "took the lock at the higher address first");
}

/// Two equal CPU tensors, the one with the lower storage address first.
pub(crate) fn two_by_address() -> (Tensor, Tensor) {
    let cpu = Device::cpu();
    let [a, b] = [0; 2].map(|_| Tensor::from_vec(vec![1.0, 2.0], &[2], &cpu));
    if std::sync::Arc::as_ptr(&a.storage) < std::sync::Arc::as_ptr(&b.storage) {
        (a, b)
    } else {
        (b, a)
    }
}

#[test]
fn opposite_assigns_on_two_threads_finish() {
    let cpu = Device::cpu();
    let a = Tensor::from_vec(vec![1.0; 64], &[64], &cpu);
    let b = Tensor::from_vec(vec![2.0; 64], &[64], &cpu);
    finishes(move || {
        let (a2, b2) = (a.clone(), b.clone());
        let other = std::thread::spawn(move || {
            for _ in 0..100_000 {
                b2.assign(&a2);
            }
        });
        for _ in 0..100_000 {
            a.assign(&b);
        }
        other.join().expect("assign panicked");
        assert_eq!(a.to_vec(), b.to_vec());
    });
}

#[test]
fn assigning_a_tensor_to_itself_keeps_its_values() {
    let a = Tensor::from_vec(vec![1.0, 2.0], &[2], &Device::cpu());
    finishes(move || {
        a.assign(&a);
        a.assign(&a.detach());
        assert_eq!(a.to_vec(), [1.0, 2.0]);
    });
}

#[test]
fn ops_that_lock_two_storages_take_the_lower_address_first() {
    let (low, high) = two_by_address();
    let ops: [fn(&Tensor, &Tensor); 5] = [
        |low, high| high.assign(low),
        |low, high| low.assign(high),
        |low, high| drop(high.add(low)),
        |low, high| drop(Tensor::where_cond(high, low, low)),
        |low, high| drop(Tensor::cat(&[high.clone(), low.clone()], 0)),
    ];
    for op in ops {
        let (l, h) = (low.clone(), high.clone());
        assert_locks_in_address_order(&low, &high, move || op(&l, &h));
    }
}

#[test]
fn cpu_ops_on_shared_storage_give_right_values() {
    finishes(|| {
        let cpu = Device::cpu();
        let x = Tensor::from_vec(vec![1.0, 0.0, 1.0], &[3], &cpu);
        let y = Tensor::from_vec(vec![7.0, 8.0, 9.0], &[3], &cpu);
        let twice = Tensor::cat(&[x.clone(), x.clone()], 0);
        assert_eq!(twice.to_vec(), [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        let mixed = Tensor::cat(&[x.clone(), y.clone(), x.reshape(&[3])], 0);
        assert_eq!(
            mixed.to_vec(),
            [1.0, 0.0, 1.0, 7.0, 8.0, 9.0, 1.0, 0.0, 1.0]
        );
        assert_eq!(Tensor::where_cond(&x, &x, &x).to_vec(), [1.0, 0.0, 1.0]);
        assert_eq!(Tensor::where_cond(&x, &y, &x).to_vec(), [7.0, 0.0, 9.0]);
        assert_eq!(Tensor::where_cond(&x, &x, &y).to_vec(), [1.0, 8.0, 1.0]);
        assert_eq!(x.add(&x).to_vec(), [2.0, 0.0, 2.0]);
    });
}
