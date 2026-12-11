//! `Tensor::matmul_bt`: `a @ b^T` with `b` read in the order it is stored, as
//! the tied `lm_head` reads the embedding table. Forward and backward are
//! compared with an f64 product made on the host.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test matmul_bt -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic, clippy::arc_with_non_send_sync)]

use std::sync::{Arc, OnceLock};

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, DType, UnifiedTensor, WgpuContext};

/// One device for every run: creating several is unreliable on some drivers.
fn gpu() -> &'static (Arc<WgpuContext>, ComputeEngine) {
    static GPU: OnceLock<(Arc<WgpuContext>, ComputeEngine)> = OnceLock::new();
    GPU.get_or_init(|| {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        (ctx, engine)
    })
}

/// `n` values `k / 8` with `k` in `-16..16`: exact in f16, and their
/// products and short sums are exact in f32.
fn exact_values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7 + seed * 5) % 32) as f32 / 8.0 - 2.0)
        .collect()
}

fn to_host(t: &UnifiedTensor) -> Vec<f32> {
    let (ctx, _) = gpu();
    pollster::block_on(t.to_vec(ctx)).expect("GPU readback")
}

fn close(got: &[f32], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let tolerance = 1e-6 * w.abs().max(1.0);
        assert!(
            (f64::from(*g) - w).abs() <= tolerance,
            "{what}[{i}]: {g} vs {w}"
        );
    }
}

/// Runs `y = a @ b^T` and backward from `grad`, for `a` `[m, k]` and `b`
/// `[n, k]`, with `b` stored as f16 (frozen) or as f32 (trained), and checks
/// `y`, `dA` and, for f32, `dB` against f64 products.
fn check(m: usize, k: usize, n: usize, half: bool) {
    let (ctx, engine) = gpu();
    let a_host = exact_values(m * k, 1);
    let b_host = exact_values(n * k, 2);
    let g_host = exact_values(m * n, 3);

    let a = Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, &a_host, &[m, k]));
    let b = if half {
        let table = UnifiedTensor::from_f32_as_f16(ctx, &b_host, &[n, k]);
        assert_eq!(table.dtype, DType::FP16);
        Tensor::frozen(ctx.clone(), table)
    } else {
        Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, &b_host, &[n, k]))
    };
    let y = Tensor::matmul_bt(&a, &b, engine);
    assert_eq!(y.data.shape, vec![m, n]);
    let seed = UnifiedTensor::new(ctx, &g_host, &[m, n]);
    y.accumulate_grad(engine, &seed);
    y.backward(engine);

    let mut want_y = vec![0.0f64; m * n];
    let mut want_da = vec![0.0f64; m * k];
    let mut want_db = vec![0.0f64; n * k];
    for i in 0..m {
        for j in 0..n {
            let g = f64::from(g_host[i * n + j]);
            for p in 0..k {
                let (av, bv) = (f64::from(a_host[i * k + p]), f64::from(b_host[j * k + p]));
                want_y[i * n + j] += av * bv;
                want_da[i * k + p] += g * bv;
                want_db[j * k + p] += g * av;
            }
        }
    }
    let tag = if half { "f16" } else { "f32" };
    close(&to_host(&y.data), &want_y, &format!("{tag} y"));
    let da = a.grad.borrow();
    close(
        &to_host(da.as_ref().expect("input gradient")),
        &want_da,
        &format!("{tag} dA"),
    );
    if half {
        assert!(b.grad.borrow().is_none(), "a frozen f16 b got a gradient");
    } else {
        let db = b.grad.borrow();
        close(
            &to_host(db.as_ref().expect("weight gradient")),
            &want_db,
            &format!("{tag} dB"),
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_bt_f16b_node_matches_f64() {
    // The small case of the design, then a table wider than one tile and a
    // single row, which takes the few-row kernel.
    check(3, 4, 5, true);
    check(3, 64, 200, true);
    check(1, 96, 130, true);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_bt_f32_node_matches_f64() {
    check(3, 4, 5, false);
    check(7, 64, 200, false);
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn matmul_bt_accumulates_into_existing_grad_slots() {
    let (ctx, engine) = gpu();
    let (m, k, n) = (5, 16, 24);
    let a_host = exact_values(m * k, 11);
    let b_host = exact_values(n * k, 12);
    let g1_host = exact_values(m * n, 13);
    let g2_host = exact_values(m * n, 14);

    let a = Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, &a_host, &[m, k]));
    let b = Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, &b_host, &[n, k]));

    // Two consecutive backward passes accumulate directly into a.grad and b.grad.
    for g_host in [&g1_host, &g2_host] {
        let y = Tensor::matmul_bt(&a, &b, engine);
        let seed = UnifiedTensor::new(ctx, g_host, &[m, n]);
        y.accumulate_grad(engine, &seed);
        y.backward(engine);
    }

    let mut want_da = vec![0.0f64; m * k];
    let mut want_db = vec![0.0f64; n * k];
    for g_host in [&g1_host, &g2_host] {
        for i in 0..m {
            for j in 0..n {
                let g = f64::from(g_host[i * n + j]);
                for p in 0..k {
                    want_da[i * k + p] += g * f64::from(b_host[j * k + p]);
                    want_db[j * k + p] += g * f64::from(a_host[i * k + p]);
                }
            }
        }
    }
    close(
        &to_host(a.grad.borrow().as_ref().expect("accumulated dA")),
        &want_da,
        "accumulated dA",
    );
    close(
        &to_host(b.grad.borrow().as_ref().expect("accumulated dB")),
        &want_db,
        "accumulated dB",
    );
}
