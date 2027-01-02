//! Finite-difference gradient checks for every ferrotensor-autograd op on the GPU.
//!
//! Needs a GPU: runs only with `FERROTENSOR_RUN_GPU_TESTS=1` (use
//! `--test-threads=1`; creating several wgpu devices at once can fail).

#![allow(clippy::expect_used)]

use std::sync::Arc;

use ferrotensor_autograd::{checkpoint_single, Tensor};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

type Op = Box<dyn Fn(&[Tensor], &ComputeEngine) -> Tensor>;

struct Case {
    name: &'static str,
    inputs: Vec<(Vec<f32>, Vec<usize>)>,
    f: Op,
}

fn values(n: usize, seed: u32, away_from_zero: bool) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v =
                (((i as u32 + 1).wrapping_mul(2_654_435_761) ^ seed) % 1000) as f32 / 500.0 - 1.0;
            if away_from_zero && v.abs() < 0.2 {
                v + 0.4 * v.signum()
            } else {
                v
            }
        })
        .collect()
}

fn input(shape: &[usize], seed: u32) -> (Vec<f32>, Vec<usize>) {
    (values(shape.iter().product(), seed, true), shape.to_vec())
}

fn case(
    name: &'static str,
    inputs: Vec<(Vec<f32>, Vec<usize>)>,
    f: impl Fn(&[Tensor], &ComputeEngine) -> Tensor + 'static,
) -> Case {
    Case {
        name,
        inputs,
        f: Box::new(f),
    }
}

fn cases() -> Vec<Case> {
    vec![
        case(
            "matmul",
            vec![input(&[3, 4], 1), input(&[4, 2], 2)],
            |x, e| Tensor::matmul(&x[0], &x[1], e),
        ),
        case("add", vec![input(&[6], 1), input(&[6], 2)], |x, e| {
            Tensor::add(&x[0], &x[1], e)
        }),
        // One leaf used twice: its first gradient is kept, the second is added.
        case("shared_input", vec![input(&[6], 1)], |x, e| {
            Tensor::add(&x[0], &x[0], e)
        }),
        // A leaf reached once directly and once through a reshape.
        case("reshape_and_direct", vec![input(&[2, 3], 1)], |x, e| {
            let flat = Tensor::reshape(&x[0], &[6]);
            let back = Tensor::reshape(&flat, &[2, 3]);
            Tensor::mul(&x[0], &back, e)
        }),
        case("sub", vec![input(&[6], 1), input(&[6], 2)], |x, e| {
            Tensor::sub(&x[0], &x[1], e)
        }),
        case("mul", vec![input(&[6], 1), input(&[6], 2)], |x, e| {
            Tensor::mul(&x[0], &x[1], e)
        }),
        case("scale", vec![input(&[6], 1)], |x, e| {
            Tensor::scale(&x[0], 2.5, e)
        }),
        case("silu", vec![input(&[6], 3)], |x, e| Tensor::silu(&x[0], e)),
        case("relu", vec![input(&[6], 3)], |x, e| Tensor::relu(&x[0], e)),
        case("softmax_rows", vec![input(&[2, 5], 4)], |x, e| {
            Tensor::softmax(&x[0], e)
        }),
        // The rms_norm kernel uses eps = 1e-5.
        case(
            "rms_norm",
            vec![input(&[2, 6], 5), input(&[6], 6)],
            |x, e| Tensor::rms_norm(&x[0], &x[1], 0.1, e),
        ),
        // Both outputs feed the loss, so the sum's gradient is the direct
        // one plus the one through the norm.
        case(
            "add_rms_norm",
            vec![input(&[2, 6], 5), input(&[2, 6], 8), input(&[6], 6)],
            |x, e| {
                let (h, normed) = Tensor::add_rms_norm(&x[0], &x[1], &x[2], 0.1, e);
                Tensor::mul(&h, &normed, e)
            },
        ),
        case(
            "layer_norm",
            vec![input(&[2, 6], 5), input(&[6], 6), input(&[6], 7)],
            |x, e| Tensor::layer_norm(&x[0], &x[1], &x[2], 1e-3, e).expect("layer_norm"),
        ),
        case("gelu_tanh", vec![input(&[8], 3)], |x, e| {
            Tensor::gelu_tanh(&x[0], e)
        }),
        case("gelu_erf", vec![input(&[8], 3)], |x, e| {
            Tensor::gelu_erf(&x[0], e)
        }),
        case("rope_one_head", vec![input(&[1, 3, 4], 7)], |x, e| {
            Tensor::rope(&x[0], 4, 2, e)
        }),
        case("rope_two_heads", vec![input(&[1, 3, 8], 7)], |x, e| {
            Tensor::rope(&x[0], 4, 2, e)
        }),
        case("mse_loss", vec![input(&[5], 8), input(&[5], 9)], |x, e| {
            Tensor::mse_loss(&x[0], &x[1], e)
        }),
        case("cross_entropy", vec![input(&[7], 10)], |x, e| {
            Tensor::cross_entropy_loss(&x[0], 3, e)
        }),
        case(
            "silu_gate",
            vec![input(&[6], 11), input(&[6], 12)],
            |x, e| Tensor::silu_gate_fused(&x[0], &x[1], e),
        ),
        case(
            "conv1d",
            vec![input(&[3, 5], 28), input(&[3, 3], 29), input(&[3], 30)],
            |x, e| Tensor::conv1d(&x[0], &x[1], &x[2], e),
        ),
        case("select_token", vec![input(&[3, 5], 13)], |x, _| {
            Tensor::select_token(&x[0], 1)
        }),
        // Id 2 appears three times (its gradients add up), id 3 never, and
        // id 9 is outside the 5-row table (a zero row with no gradient).
        case("embedding", vec![input(&[5, 4], 31)], |x, _| {
            let table = read(&x[0].ctx, &x[0].data);
            Tensor::embedding(&x[0], &table, &[&[2, 0, 2], &[1, 9, 2]])
        }),
        case("reshape", vec![input(&[2, 3], 14)], |x, e| {
            let r = Tensor::reshape(&x[0], &[3, 2]);
            Tensor::mul(&r, &r, e)
        }),
        case(
            "flash_attention_causal",
            vec![
                input(&[1, 4, 2, 8], 16),
                input(&[1, 4, 2, 8], 17),
                input(&[1, 4, 2, 8], 18),
            ],
            |x, e| Tensor::flash_attention(&x[0], &x[1], &x[2], None, true, 0.0, 0, e),
        ),
        case(
            "flash_attention_mask",
            vec![
                input(&[1, 4, 2, 8], 19),
                input(&[1, 4, 2, 8], 20),
                input(&[1, 4, 2, 8], 21),
            ],
            |x, e| {
                // Additive [1, 1, q, k] mask, a constant (not a checked input).
                let mask_values: Vec<f32> = (0..16)
                    .map(|i| if (i / 4 + i % 4) % 3 == 0 { -1e4 } else { 0.0 })
                    .collect();
                let ctx = x[0].ctx.clone();
                let mask = Tensor::new(
                    ctx.clone(),
                    UnifiedTensor::new(&ctx, &mask_values, &[1, 1, 4, 4]),
                );
                Tensor::flash_attention(&x[0], &x[1], &x[2], Some(&mask), false, 0.0, 0, e)
            },
        ),
        case(
            "flash_attention_dropout",
            vec![
                input(&[1, 4, 2, 8], 22),
                input(&[1, 4, 2, 8], 23),
                input(&[1, 4, 2, 8], 24),
            ],
            |x, e| Tensor::flash_attention(&x[0], &x[1], &x[2], None, false, 0.3, 7, e),
        ),
        case(
            // A full-width seed, as the trainer derives per step and layer:
            // forward and backward must regenerate the same mask from it.
            "flash_attention_dropout_causal_mixed_seed",
            vec![
                input(&[2, 4, 2, 8], 25),
                input(&[2, 4, 1, 8], 26),
                input(&[2, 4, 1, 8], 27),
            ],
            |x, e| {
                Tensor::flash_attention(
                    &x[0],
                    &x[1],
                    &x[2],
                    None,
                    true,
                    0.4,
                    0xD1B5_4A32_D192_ED03,
                    e,
                )
            },
        ),
        case(
            "flash_attention_128_control",
            vec![
                input(&[1, 3, 2, 128], 32),
                input(&[1, 3, 1, 128], 33),
                input(&[1, 3, 1, 128], 34),
            ],
            |x, e| {
                Tensor::flash_attention_windowed_scaled(
                    &x[0],
                    &x[1],
                    &x[2],
                    None,
                    (true, 0, None),
                    0.0,
                    0,
                    e,
                )
            },
        ),
        case(
            "flash_attention_132_window_gqa",
            vec![
                input(&[1, 5, 2, 132], 35),
                input(&[1, 5, 1, 132], 36),
                input(&[1, 5, 1, 132], 37),
            ],
            |x, e| {
                Tensor::flash_attention_windowed_scaled(
                    &x[0],
                    &x[1],
                    &x[2],
                    None,
                    (true, 3, None),
                    0.0,
                    0,
                    e,
                )
            },
        ),
        case(
            "flash_attention_192_mask_noncausal",
            vec![
                input(&[1, 3, 2, 192], 38),
                input(&[1, 3, 2, 192], 39),
                input(&[1, 3, 2, 192], 40),
            ],
            |x, e| {
                let mask_values: Vec<f32> = (0..9)
                    .map(|i| if (i / 3 + i % 3) % 3 == 0 { -1e4 } else { 0.0 })
                    .collect();
                let ctx = x[0].ctx.clone();
                let mask = Tensor::new(
                    ctx.clone(),
                    UnifiedTensor::new(&ctx, &mask_values, &[1, 1, 3, 3]),
                );
                Tensor::flash_attention_windowed_scaled(
                    &x[0],
                    &x[1],
                    &x[2],
                    Some(&mask),
                    (false, 0, None),
                    0.0,
                    0,
                    e,
                )
            },
        ),
        case(
            "flash_attention_256_scaled_gqa",
            vec![
                input(&[1, 3, 2, 256], 41),
                input(&[1, 3, 1, 256], 42),
                input(&[1, 3, 1, 256], 43),
            ],
            |x, e| {
                Tensor::flash_attention_windowed_scaled(
                    &x[0],
                    &x[1],
                    &x[2],
                    None,
                    (true, 0, Some(1.0 / 16.0)),
                    0.0,
                    0,
                    e,
                )
            },
        ),
        case("checkpoint", vec![input(&[6], 15)], |x, e| {
            checkpoint_single(
                x[0].clone(),
                |h, eng| Tensor::mul(&Tensor::silu(h, eng), h, eng),
                e,
            )
        }),
    ]
}

fn read(ctx: &WgpuContext, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(ctx)).expect("GPU readback")
}

/// Analytic gradients of `sum(w * f(inputs))`, by `backward_release` when
/// `release` is set and by `backward` when not.
fn analytic(
    ctx: &Arc<WgpuContext>,
    engine: &ComputeEngine,
    case: &Case,
    w: &[f32],
    release: bool,
) -> Vec<Vec<f32>> {
    let leaves: Vec<Tensor> = case
        .inputs
        .iter()
        .map(|(data, shape)| Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, data, shape)))
        .collect();
    let out = (case.f)(&leaves, engine);
    let seed = UnifiedTensor::new(ctx, w, &out.data.shape);
    out.accumulate_grad(engine, &seed);
    if release {
        out.backward_release(engine).expect("a graph of one pass");
    } else {
        out.backward(engine);
    }
    leaves
        .iter()
        .map(|leaf| match leaf.grad.borrow().as_ref() {
            Some(g) => read(ctx, g),
            None => vec![0.0; leaf.data.shape.iter().product()],
        })
        .collect()
}

fn loss(
    ctx: &Arc<WgpuContext>,
    engine: &ComputeEngine,
    case: &Case,
    inputs: &[(Vec<f32>, Vec<usize>)],
) -> (f64, usize) {
    let tensors: Vec<Tensor> = inputs
        .iter()
        .map(|(data, shape)| Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, data, shape)))
        .collect();
    let out = read(ctx, &(case.f)(&tensors, engine).data);
    let w = values(out.len(), 99, false);
    let total = out.iter().zip(&w).map(|(y, wi)| (*y * *wi) as f64).sum();
    (total, out.len())
}

#[test]
fn gpu_gradients_match_finite_differences() {
    if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping GPU grad checks; set FERROTENSOR_RUN_GPU_TESTS=1 to enable");
        return;
    }
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let h = 1e-2f32;
    let mut failures = Vec::new();
    for case in cases() {
        let (_, n_out) = loss(&ctx, &engine, &case, &case.inputs);
        let w = values(n_out, 99, false);
        let grads = analytic(&ctx, &engine, &case, &w, false);
        for (i, (data, shape)) in case.inputs.iter().enumerate() {
            let wide_dim =
                (case.name.starts_with("flash_attention_") && shape.len() == 4 && shape[3] > 128)
                    .then(|| shape[3]);
            let (mut base_failed, mut tail_failed, mut tail_nonzero) = (false, false, false);
            for (j, &got) in grads[i].iter().enumerate().take(data.len()) {
                let in_tail = wide_dim.is_some_and(|d| j % d >= 128);
                if (in_tail && tail_failed) || (!in_tail && base_failed) {
                    continue;
                }
                let eval = |delta: f32| {
                    let mut inputs = case.inputs.clone();
                    inputs[i].0[j] += delta;
                    loss(&ctx, &engine, &case, &inputs).0
                };
                let numeric = (eval(h) - eval(-h)) / (2.0 * h as f64);
                let got = got as f64;
                if in_tail && (got != 0.0 || numeric != 0.0) {
                    tail_nonzero = true;
                }
                if (got - numeric).abs() > 5e-3 + 2e-2 * numeric.abs() {
                    if let Some(d) = wide_dim.filter(|_| in_tail) {
                        failures.push(format!(
                            "{} dims 128..{d} input {i} {shape:?}[{j}]: analytic {got:.5} vs numeric {numeric:.5}",
                            case.name
                        ));
                        tail_failed = true;
                    } else {
                        failures.push(format!(
                            "{} input {i} {shape:?}[{j}]: analytic {got:.5} vs numeric {numeric:.5}",
                            case.name
                        ));
                        base_failed = true;
                    }
                    if wide_dim.is_none() || (base_failed && tail_failed) {
                        break;
                    }
                }
            }
            if let Some(d) = wide_dim.filter(|_| !tail_nonzero) {
                failures.push(format!(
                    "{} dims 128..{d} input {i} {shape:?}: all gradients are zero",
                    case.name
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "gradient mismatches:\n{}",
        failures.join("\n")
    );
}

#[test]
fn releasing_the_graph_gives_the_same_bits_for_every_op() {
    if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping GPU grad checks; set FERROTENSOR_RUN_GPU_TESTS=1 to enable");
        return;
    }
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    for case in cases() {
        let (_, n_out) = loss(&ctx, &engine, &case, &case.inputs);
        let w = values(n_out, 99, false);
        let [kept, released] = [false, true].map(|release| {
            let grads = analytic(&ctx, &engine, &case, &w, release);
            let bits = |g: &Vec<f32>| g.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            grads.iter().map(bits).collect::<Vec<_>>()
        });
        assert!(
            kept.iter().flatten().any(|&b| f32::from_bits(b) != 0.0),
            "{}: no gradient at all",
            case.name
        );
        assert_eq!(kept, released, "{}", case.name);
    }
}

#[test]
fn scaling_one_gradient_in_place_leaves_others_alone() {
    if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping GPU in-place gradient test; set FERROTENSOR_RUN_GPU_TESTS=1 to enable");
        return;
    }
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let p = Tensor::new(
        ctx.clone(),
        UnifiedTensor::new(&ctx, &values(6, 1, true), &[2, 3]),
    );
    let q = Tensor::new(
        ctx.clone(),
        UnifiedTensor::new(&ctx, &values(6, 2, true), &[6]),
    );
    let out = Tensor::add(&Tensor::reshape(&p, &[6]), &q, &engine);
    out.backward(&engine);

    let grad_of = |t: &Tensor| read(&ctx, t.grad.borrow().as_ref().expect("grad"));
    for g in grad_of(&p).iter().chain(grad_of(&q).iter()) {
        assert!(
            (g - 1.0).abs() < 1e-6,
            "expected a gradient of ones, got {g}"
        );
    }

    engine.gradient_scale(&ctx, p.grad.borrow().as_ref().expect("grad"), 0.5);

    for g in grad_of(&p) {
        assert!(
            (g - 0.5).abs() < 1e-6,
            "p's gradient should be scaled to 0.5, got {g}"
        );
    }
    for g in grad_of(&q) {
        assert!(
            (g - 1.0).abs() < 1e-6,
            "q's gradient should stay 1.0, got {g}"
        );
    }
}

#[test]
fn backward_releases_intermediate_gradients() {
    if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping GPU gradient release test; set FERROTENSOR_RUN_GPU_TESTS=1 to enable");
        return;
    }
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    let a = Tensor::new(
        ctx.clone(),
        UnifiedTensor::new(&ctx, &values(6, 1, true), &[2, 3]),
    );
    let b = Tensor::new(
        ctx.clone(),
        UnifiedTensor::new(&ctx, &values(6, 2, true), &[3, 2]),
    );
    let mid = Tensor::matmul(&a, &b, &engine);
    let out = Tensor::silu(&mid, &engine);
    out.backward(&engine);

    assert!(
        mid.grad.borrow().is_none(),
        "the intermediate gradient should be released"
    );
    assert!(
        out.grad.borrow().is_none(),
        "the root gradient should be released"
    );
    let grad_of = |t: &Tensor| read(&ctx, t.grad.borrow().as_ref().expect("leaf grad"));
    let g1a = grad_of(&a);
    let g1b = grad_of(&b);

    out.backward(&engine);
    let g2a = grad_of(&a);
    let g2b = grad_of(&b);

    for (g1, g2) in g1a.iter().zip(&g2a).chain(g1b.iter().zip(&g2b)) {
        assert!(
            (g2 - 2.0 * g1).abs() <= 1e-5 + 1e-5 * g1.abs(),
            "a second backward should add exactly one more gradient: {g1} then {g2}"
        );
    }
    assert!(
        g1a.iter().any(|g| *g != 0.0),
        "a's gradient should not be all zeros"
    );
}
