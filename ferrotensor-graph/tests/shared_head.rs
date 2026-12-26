//! Value and gradient checks for a head that shares the embedding table
//! ([`Linear::shared`]) against an f64 computation on the host that calls no
//! Ferrotensor op.
//!
//! The graph is `h = table[ids] @ w`, `logits = h @ table^T` and the loss
//! `sum(c * logits)` for a fixed `c`, so `d loss / d logits = c` and every
//! gradient has a closed form.
//!
//! These need a GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! cargo test -p ferrotensor-graph --test shared_head -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used)]

use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
use ferrotensor_graph::Linear;
use std::sync::Arc;

const VOCAB: usize = 6;
const HIDDEN: usize = 4;
/// Id 2 comes twice, so its row of the lookup gradient is a sum.
const IDS: [u32; 3] = [2, 5, 2];
const ROWS: usize = IDS.len();
/// Absolute error allowed against the f64 reference (f32 rounding only).
const TOL: f64 = 1e-5;

struct Gpu {
    ctx: Arc<WgpuContext>,
    engine: ComputeEngine,
}

fn gpu() -> Gpu {
    let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
    let engine = ComputeEngine::new(&ctx);
    Gpu { ctx, engine }
}

fn leaf(gpu: &Gpu, data: &[f32], shape: &[usize], trainable: bool) -> Tensor {
    let data = UnifiedTensor::new(&gpu.ctx, data, shape);
    if trainable {
        Tensor::new(gpu.ctx.clone(), data)
    } else {
        Tensor::frozen(gpu.ctx.clone(), data)
    }
}

fn read(gpu: &Gpu, data: &UnifiedTensor) -> Vec<f32> {
    pollster::block_on(data.to_vec(&gpu.ctx)).expect("GPU readback")
}

fn grad(gpu: &Gpu, t: &Tensor) -> Vec<f32> {
    read(gpu, t.grad.borrow().as_ref().expect("a gradient"))
}

fn table_values() -> Vec<f32> {
    (0..VOCAB * HIDDEN).map(|i| 0.07 * i as f32 - 0.8).collect()
}

fn w_values() -> Vec<f32> {
    (0..HIDDEN * HIDDEN)
        .map(|i| 0.3 - 0.04 * i as f32)
        .collect()
}

fn coefficients() -> Vec<f32> {
    (0..ROWS * VOCAB)
        .map(|i| ((i * 5 + 1) % 7) as f32 * 0.25 - 0.6)
        .collect()
}

/// Coefficients f16 holds exactly, so a route that rounds an operand to f16
/// still gives the f64 answer.
fn exact_coefficients() -> Vec<f32> {
    (0..ROWS * VOCAB)
        .map(|i| ((i * 5 + 1) % 7) as f32 * 0.25 - 0.75)
        .collect()
}

/// Row-major `[m, k] x [k, n]` in f64.
fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..k).map(|x| a[i * k + x] * b[x * n + j]).sum();
        }
    }
    out
}

fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..cols * rows)
        .map(|i| a[(i % rows) * cols + i / rows])
        .collect()
}

fn wide(a: &[f32]) -> Vec<f64> {
    a.iter().map(|&v| f64::from(v)).collect()
}

/// The two gradients of the table, apart: through the head (`c^T @ h`) and
/// through the lookup (`(c @ table) @ w^T`, added to the looked-up rows).
struct HostGrads {
    logits: Vec<f64>,
    head: Vec<f64>,
    lookup: Vec<f64>,
}

fn host() -> HostGrads {
    let (table, w, c) = (
        wide(&table_values()),
        wide(&w_values()),
        wide(&coefficients()),
    );
    let looked_up: Vec<f64> = IDS
        .iter()
        .flat_map(|&id| table[id as usize * HIDDEN..(id as usize + 1) * HIDDEN].to_vec())
        .collect();
    let h = matmul(&looked_up, &w, ROWS, HIDDEN, HIDDEN);
    let table_t = transpose(&table, VOCAB, HIDDEN);
    let logits = matmul(&h, &table_t, ROWS, HIDDEN, VOCAB);
    let head = matmul(&transpose(&c, ROWS, VOCAB), &h, VOCAB, ROWS, HIDDEN);
    let d_h = matmul(&c, &table, ROWS, VOCAB, HIDDEN);
    let d_looked_up = matmul(&d_h, &transpose(&w, HIDDEN, HIDDEN), ROWS, HIDDEN, HIDDEN);
    let mut lookup = vec![0.0; VOCAB * HIDDEN];
    for (row, &id) in IDS.iter().enumerate() {
        for k in 0..HIDDEN {
            lookup[id as usize * HIDDEN + k] += d_looked_up[row * HIDDEN + k];
        }
    }
    HostGrads {
        logits,
        head,
        lookup,
    }
}

fn assert_close(got: &[f32], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: size");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!((f64::from(g) - w).abs() <= TOL, "{what}[{i}]: {g} vs {w}");
    }
}

/// The logits of the graph, after backward from `sum(c * logits)`.
fn run(gpu: &Gpu, table: &Tensor, head: &Linear) -> Vec<f32> {
    let looked_up = Tensor::embedding_gpu(table, &[&IDS], &gpu.engine);
    let looked_up = Tensor::reshape(&looked_up, &[ROWS, HIDDEN]);
    let w = leaf(gpu, &w_values(), &[HIDDEN, HIDDEN], false);
    let h = Tensor::matmul(&looked_up, &w, &gpu.engine);
    let logits = head.forward(&gpu.engine, &h);
    let values = read(gpu, &logits.data);
    let c = leaf(gpu, &coefficients(), &[ROWS, VOCAB], false);
    Tensor::mul(&logits, &c, &gpu.engine).backward(&gpu.engine);
    values
}

#[test]
#[ignore = "needs a GPU"]
fn the_shared_table_gets_the_sum_of_the_head_and_the_lookup_gradient() {
    let gpu = gpu();
    let table = leaf(&gpu, &table_values(), &[VOCAB, HIDDEN], true);
    let head = Linear::shared(&table).expect("a 2-D f32 table");
    assert_eq!((head.in_features(), head.out_features()), (HIDDEN, VOCAB));
    let logits = run(&gpu, &table, &head);
    let want = host();
    assert_close(&logits, &want.logits, "logits");
    let sum: Vec<f64> = want
        .head
        .iter()
        .zip(&want.lookup)
        .map(|(a, b)| a + b)
        .collect();
    assert_close(&grad(&gpu, &table), &sum, "table gradient");

    // The same graph with a table and a head of their own, from equal
    // values: each holds its half, and the halves add up to the shared one.
    let embed = leaf(&gpu, &table_values(), &[VOCAB, HIDDEN], true);
    let head_values: Vec<f32> = transpose(&wide(&table_values()), VOCAB, HIDDEN)
        .iter()
        .map(|&v| v as f32)
        .collect();
    let untied = Linear::new(leaf(&gpu, &head_values, &[HIDDEN, VOCAB], true));
    assert_close(&run(&gpu, &embed, &untied), &want.logits, "untied logits");
    assert_close(&grad(&gpu, &embed), &want.lookup, "lookup gradient");
    assert_close(
        &grad(&gpu, &untied.weight),
        &transpose(&want.head, VOCAB, HIDDEN),
        "head gradient",
    );
}

#[test]
#[ignore = "needs a GPU"]
fn a_shared_head_is_one_tensor_with_the_table_and_lists_no_parameter() {
    let gpu = gpu();
    let table = leaf(&gpu, &table_values(), &[VOCAB, HIDDEN], true);
    let head = Linear::shared(&table).expect("a 2-D f32 table");
    assert!(Arc::ptr_eq(&head.weight.data, &table.data));
    assert!(Arc::ptr_eq(&head.weight.grad, &table.grad));
    assert!(head.params().is_empty());
    assert!(head.named_params("lm_head").is_empty());
    let flat = leaf(&gpu, &[1.0; HIDDEN], &[HIDDEN], true);
    assert!(Linear::shared(&flat).is_none());
}

/// A table entry of `1 + 2^-12` rounds to 1 in f16, so the reference tells a
/// read of the f16 copy from a read of the f32 table.
#[test]
#[ignore = "needs a GPU"]
fn a_shared_head_with_an_f16_copy_reads_it_and_sends_the_gradient_to_the_table() {
    let gpu = gpu();
    let rounded: Vec<f32> = (0..VOCAB * HIDDEN)
        .map(|i| 1.0 + (i % 8) as f32 * 0.125)
        .collect();
    let exact: Vec<f32> = rounded.iter().map(|v| v + 1.0 / 4096.0).collect();
    let x_values: Vec<f32> = (0..ROWS * HIDDEN).map(|i| 0.5 + i as f32 * 0.25).collect();
    let table = leaf(&gpu, &exact, &[VOCAB, HIDDEN], true);
    let mut head = Linear::shared(&table).expect("a 2-D f32 table");
    let half = UnifiedTensor::zeros_f16(&gpu.ctx, &[VOCAB, HIDDEN]);
    gpu.engine
        .kv_store_f16(&gpu.ctx, &table.data, &half, 0)
        .expect("the f16 store kernel");
    head.half = Some(half);

    let x = leaf(&gpu, &x_values, &[ROWS, HIDDEN], true);
    let logits = head.forward(&gpu.engine, &x);
    let half_t = transpose(&wide(&rounded), VOCAB, HIDDEN);
    assert_close(
        &read(&gpu, &logits.data),
        &matmul(&wide(&x_values), &half_t, ROWS, HIDDEN, VOCAB),
        "logits",
    );
    let c = wide(&exact_coefficients());
    let seed = leaf(&gpu, &exact_coefficients(), &[ROWS, VOCAB], false);
    Tensor::mul(&logits, &seed, &gpu.engine).backward(&gpu.engine);
    assert_close(
        &grad(&gpu, &x),
        &matmul(&c, &wide(&rounded), ROWS, VOCAB, HIDDEN),
        "input gradient",
    );
    assert_close(
        &grad(&gpu, &table),
        &matmul(
            &transpose(&c, ROWS, VOCAB),
            &wide(&x_values),
            VOCAB,
            ROWS,
            HIDDEN,
        ),
        "table gradient",
    );
}

/// The node's `backward`, which a graph uses when the node does not add into
/// the slots itself: it returns both gradients and writes neither slot. An
/// input that needs none gets a one-element placeholder.
#[test]
#[ignore = "needs a GPU"]
fn the_half_node_backward_returns_the_gradients_and_accumulates_nothing() {
    let gpu = gpu();
    let values: Vec<f32> = (0..VOCAB * HIDDEN)
        .map(|i| 1.0 + (i % 8) as f32 * 0.125)
        .collect();
    let x_values: Vec<f32> = (0..ROWS * HIDDEN).map(|i| 0.5 + i as f32 * 0.25).collect();
    let table = leaf(&gpu, &values, &[VOCAB, HIDDEN], true);
    let mut head = Linear::shared(&table).expect("a 2-D f32 table");
    let half = UnifiedTensor::zeros_f16(&gpu.ctx, &[VOCAB, HIDDEN]);
    gpu.engine
        .kv_store_f16(&gpu.ctx, &table.data, &half, 0)
        .expect("the f16 store kernel");
    head.half = Some(half);

    let c = wide(&exact_coefficients());
    let seed = leaf(&gpu, &exact_coefficients(), &[ROWS, VOCAB], false);
    for x_trains in [true, false] {
        let x = leaf(&gpu, &x_values, &[ROWS, HIDDEN], x_trains);
        let logits = head.forward(&gpu.engine, &x);
        let node = logits.creator.clone().expect("the node of the head");
        let grads = node.backward(&seed.data, &gpu.engine);
        assert_eq!(grads.len(), 2);
        assert!(x.grad.borrow().is_none() && table.grad.borrow().is_none());
        if x_trains {
            assert_close(
                &read(&gpu, &grads[0]),
                &matmul(&c, &wide(&values), ROWS, VOCAB, HIDDEN),
                "input gradient",
            );
        } else {
            assert_eq!(grads[0].shape, [1]);
        }
        assert_close(
            &read(&gpu, &grads[1]),
            &matmul(
                &transpose(&c, ROWS, VOCAB),
                &wide(&x_values),
                VOCAB,
                ROWS,
                HIDDEN,
            ),
            "table gradient",
        );
    }
}
