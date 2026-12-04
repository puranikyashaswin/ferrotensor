//! `Tensor::scatter_rows`, the inverse of `gather_rows`: each row lands at
//! its index and the other rows are zero, gathering the same indices gives
//! the input back, and the gradient of an input row is the gradient of the
//! row it went to.
//!
//! These need a real GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-autograd --test scatter_rows -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic, clippy::arc_with_non_send_sync)]

use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

const TOTAL: usize = 7;
const HIDDEN: usize = 5;
/// Four of the seven rows, with gaps between them.
const ROWS: [u32; 4] = [0, 1, 3, 6];

/// One device for every run: creating several is unreliable on some drivers.
/// The lock goes with it: the tests share the device's pool and counters, so
/// each holds the guard for its whole body and they run one at a time.
fn gpu() -> (
    MutexGuard<'static, ()>,
    &'static (Arc<WgpuContext>, ComputeEngine),
) {
    static LOCK: Mutex<()> = Mutex::new(());
    static GPU: OnceLock<(Arc<WgpuContext>, ComputeEngine)> = OnceLock::new();
    // A test that panicked while holding the lock does not stop the other.
    let lock = LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let gpu = GPU.get_or_init(|| {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        (ctx, engine)
    });
    (lock, gpu)
}

fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn host(ctx: &WgpuContext, t: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(t.to_vec(ctx)).expect("GPU readback")
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn scattered_rows_land_at_their_indices_and_their_gradient_comes_back() {
    let (_lock, (ctx, engine)) = gpu();
    let input = rand_vec(ROWS.len() * HIDDEN, 1);
    let x = Tensor::new(
        ctx.clone(),
        UnifiedTensor::new(ctx, &input, &[ROWS.len(), HIDDEN]),
    );
    let out = Tensor::scatter_rows(&x, &ROWS, TOTAL, engine).expect("f32 rows");
    assert_eq!(out.data.shape, vec![TOTAL, HIDDEN]);
    let got = host(ctx, &out.data);
    for row in 0..TOTAL {
        let want = match ROWS.iter().position(|&r| r as usize == row) {
            Some(i) => input[i * HIDDEN..(i + 1) * HIDDEN].to_vec(),
            None => vec![0.0; HIDDEN],
        };
        assert_eq!(got[row * HIDDEN..(row + 1) * HIDDEN], want[..], "row {row}");
    }
    let back = Tensor::gather_rows(&out, &ROWS, engine).expect("f32 rows");
    assert_eq!(host(ctx, &back.data), input, "gathered back");

    // The gradient of input row i is the seed's row ROWS[i].
    let seed = rand_vec(TOTAL * HIDDEN, 2);
    out.accumulate_grad(engine, &UnifiedTensor::new(ctx, &seed, &[TOTAL, HIDDEN]));
    out.backward(engine);
    let grad = x
        .grad
        .borrow()
        .as_ref()
        .map(|g| host(ctx, g))
        .expect("input gradient");
    for (i, &row) in ROWS.iter().enumerate() {
        let row = row as usize;
        assert_eq!(
            grad[i * HIDDEN..(i + 1) * HIDDEN],
            seed[row * HIDDEN..(row + 1) * HIDDEN],
            "gradient of input row {i}"
        );
    }
}

#[test]
#[ignore = "needs a GPU; run with --ignored --test-threads=1"]
fn rows_that_do_not_fit_are_not_scattered() {
    let (_lock, (ctx, engine)) = gpu();
    let leaf = |shape: &[usize]| {
        let n = shape.iter().product();
        Tensor::new(ctx.clone(), UnifiedTensor::new(ctx, &rand_vec(n, 3), shape))
    };
    let x = leaf(&[3, HIDDEN]);
    assert!(
        Tensor::scatter_rows(&x, &[], TOTAL, engine).is_none(),
        "no rows"
    );
    assert!(
        Tensor::scatter_rows(&x, &[0, 1], TOTAL, engine).is_none(),
        "fewer indices than input rows"
    );
    assert!(
        Tensor::scatter_rows(&leaf(&[1, 3, HIDDEN]), &[0, 1, 2], TOTAL, engine).is_none(),
        "a 3-D input"
    );
}
