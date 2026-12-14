//! Attention over both directions (`Attention::forward_bidirectional`) against
//! a host reference, and the decoder path against the causal form of the same
//! reference.
//!
//! The reference below is written from the math in f64 (projections with
//! biases, softmax with the maximum taken out, the output projection) and
//! calls no Ferrotensor op.
//!
//! These need a GPU, so they are `#[ignore]`d by default. Run them with:
//!
//! ```text
//! FERROTENSOR_RUN_GPU_TESTS=1 cargo test -p ferrotensor-graph --test bidirectional_attention -- --ignored --test-threads=1
//! ```

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use common::{gpu, pseudo_random, Gpu};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::UnifiedTensor;
use ferrotensor_graph::{create_padding_mask, Attention, FusedSlot, Linear};

/// The four projections of one layer on the host: weights `[in, out]` and
/// biases `[out]`, in the order q, k, v, o.
struct HostLayer {
    weights: [Vec<f32>; 4],
    biases: [Vec<f32>; 4],
}

/// A layer with random weights and biases (all four projections have a bias,
/// as in an encoder), and the same numbers on the host.
fn make_layer(gpu: &Gpu, heads: usize, head_dim: usize, seed: u64) -> (Attention, HostLayer) {
    let hidden = heads * head_dim;
    let weights: [Vec<f32>; 4] =
        std::array::from_fn(|i| pseudo_random(hidden * hidden, seed + i as u64, 0.3));
    let biases: [Vec<f32>; 4] =
        std::array::from_fn(|i| pseudo_random(hidden, seed + 10 + i as u64, 0.2));
    let tensor = |data: &[f32], shape: &[usize]| {
        Tensor::new(gpu.ctx.clone(), UnifiedTensor::new(&gpu.ctx, data, shape))
    };
    let linear = |i: usize| Linear {
        bias: Some(tensor(&biases[i], &[hidden])),
        ..Linear::new(tensor(&weights[i], &[hidden, hidden]))
    };
    let attention = Attention {
        q_proj: linear(0),
        k_proj: linear(1),
        v_proj: linear(2),
        o_proj: linear(3),
        n_heads: heads,
        head_dim,
        num_kv_heads: heads,
        dropout_prob: 0.0,
        rope_theta: 10000.0,
        rope_inv_freq: None,
        q_norm: None,
        k_norm: None,
        window: None,
        rope: false,
        fused: FusedSlot::default(),
    };
    (attention, HostLayer { weights, biases })
}

/// `rows @ w + bias` in f64, with `rows` of `n` values each.
fn project(rows: &[f64], n: usize, w: &[f32], bias: &[f32]) -> Vec<f64> {
    rows.chunks(n)
        .flat_map(|row| {
            (0..n).map(move |o| {
                let sum: f64 = (0..n).map(|i| row[i] * f64::from(w[i * n + o])).sum();
                sum + f64::from(bias[o])
            })
        })
        .collect()
}

/// The attention output `[batch, seq, hidden]` in f64. A key is visible when
/// it is real (`lengths`, if given) and, for `causal`, not after the query.
fn reference(
    layer: &HostLayer,
    x: &[f32],
    shape: (usize, usize, usize, usize),
    lengths: Option<&[usize]>,
    causal: bool,
) -> Vec<f64> {
    let (batch, seq, heads, head_dim) = shape;
    let hidden = heads * head_dim;
    let x: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
    let [q, k, v] = [0, 1, 2].map(|i| project(&x, hidden, &layer.weights[i], &layer.biases[i]));
    let scale = 1.0 / (head_dim as f64).sqrt();
    let mut attended = vec![0.0f64; batch * seq * hidden];
    for b in 0..batch {
        let real = lengths.map_or(seq, |l| l[b]);
        for h in 0..heads {
            for s in 0..seq {
                let at = |t: &[f64], pos: usize, d: usize| {
                    t[(b * seq + pos) * hidden + h * head_dim + d]
                };
                let visible: Vec<usize> = (0..real).filter(|j| !causal || *j <= s).collect();
                let scores: Vec<f64> = visible
                    .iter()
                    .map(|&j| {
                        (0..head_dim)
                            .map(|d| at(&q, s, d) * at(&k, j, d))
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                for d in 0..head_dim {
                    let value: f64 = visible
                        .iter()
                        .zip(&weights)
                        .map(|(&j, w)| w / total * at(&v, j, d))
                        .sum();
                    attended[(b * seq + s) * hidden + h * head_dim + d] = value;
                }
            }
        }
    }
    project(&attended, hidden, &layer.weights[3], &layer.biases[3])
}

fn to_host(gpu: &Gpu, t: &Tensor) -> Vec<f32> {
    pollster::block_on(t.data.to_vec(&gpu.ctx)).expect("GPU readback")
}

/// Fails with the batch row, position, column and both values of the first
/// element of a position `real` accepts that is farther than `tol`.
fn assert_rows_close(
    what: &str,
    actual: &[f32],
    expected: &[f64],
    (seq, hidden): (usize, usize),
    real: impl Fn(usize, usize) -> bool,
    tol: f64,
) {
    assert_eq!(actual.len(), expected.len(), "{what}: length");
    let mut worst = 0.0f64;
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        let (row, col) = (i / hidden, i % hidden);
        let (b, s) = (row / seq, row % seq);
        if !real(b, s) {
            continue;
        }
        assert!(
            a.is_finite(),
            "{what}: row {b} position {s} column {col} is {a}"
        );
        let diff = (f64::from(*a) - e).abs();
        assert!(
            diff <= tol,
            "{what}: row {b} position {s} column {col}: got {a}, want {e} (diff {diff} > {tol})"
        );
        worst = worst.max(diff);
    }
    println!("{what}: max abs error {worst:e} over the real rows");
}

/// The tolerance: f32 arithmetic, or f16 rounding when the adapter can run the
/// cooperative-matrix kernel, which serves the unmasked head size 64.
fn tolerance(gpu: &Gpu, head_dim: usize, masked: bool) -> f64 {
    if head_dim == 64 && !masked && !gpu.ctx.cooperative_matrix().is_empty() {
        1e-2
    } else {
        1e-5
    }
}

/// Runs one bidirectional case against the reference. `lengths` are the real
/// lengths of the rows; with `masked` they hide the padded keys, without it
/// every key is real.
fn run_case(
    what: &str,
    shape: (usize, usize, usize, usize),
    lengths: &[usize],
    masked: bool,
    seed: u64,
) {
    let gpu = gpu();
    let (batch, seq, heads, head_dim) = shape;
    let hidden = heads * head_dim;
    assert_eq!(lengths.len(), batch);
    let (layer, host) = make_layer(&gpu, heads, head_dim, seed);
    let x = pseudo_random(batch * seq * hidden, seed + 99, 1.0);
    let input = Tensor::new(
        gpu.ctx.clone(),
        UnifiedTensor::new(&gpu.ctx, &x, &[batch, seq, hidden]),
    );
    let mask = masked.then(|| create_padding_mask(&gpu.ctx, lengths, seq));

    let out = layer.forward_bidirectional(&gpu.engine, &input, mask.as_ref());
    assert_eq!(out.data.shape, vec![batch, seq, hidden], "{what}: shape");
    let want = reference(&host, &x, shape, masked.then_some(lengths), false);
    assert_rows_close(
        what,
        &to_host(&gpu, &out),
        &want,
        (seq, hidden),
        |b, s| !masked || s < lengths[b],
        tolerance(&gpu, head_dim, masked),
    );
}

#[test]
#[ignore = "needs a GPU"]
fn padded_batch_matches_the_host_softmax_on_real_rows() {
    // Batch 3, lengths 5, 3 and 1 padded to 5, 4 heads of size 8.
    run_case("masked 5/3/1", (3, 5, 4, 8), &[5, 3, 1], true, 1);
}

#[test]
#[ignore = "needs a GPU"]
fn no_mask_matches_the_host_softmax_on_every_row() {
    run_case("no mask", (3, 5, 4, 8), &[5, 5, 5], false, 2);
}

#[test]
#[ignore = "needs a GPU"]
fn head_size_64_at_length_64_without_a_mask() {
    // The only shape the cooperative kernel takes; on an adapter without
    // cooperative matrices the same call runs the flash v2 rows kernel.
    run_case("head 64, length 64", (2, 64, 2, 64), &[64, 64], false, 3);
}

#[test]
#[ignore = "needs a GPU"]
fn length_512_with_batch_2_with_and_without_a_mask() {
    run_case("length 512 masked", (2, 512, 4, 8), &[512, 300], true, 4);
    run_case("length 512 no mask", (2, 512, 4, 8), &[512, 512], false, 5);
}

#[test]
#[ignore = "needs a GPU"]
fn the_decoder_path_stays_causal_and_the_encoder_path_is_not() {
    let gpu = gpu();
    let shape = (3, 5, 4, 8);
    let (batch, seq, heads, head_dim) = shape;
    let hidden = heads * head_dim;
    let (layer, host) = make_layer(&gpu, heads, head_dim, 7);
    let x = pseudo_random(batch * seq * hidden, 8, 1.0);
    let input = Tensor::new(
        gpu.ctx.clone(),
        UnifiedTensor::new(&gpu.ctx, &x, &[batch, seq, hidden]),
    );

    let decoder = layer.forward_with_dropout(&gpu.engine, &input, 0, None, None, None);
    let encoder = layer.forward_bidirectional(&gpu.engine, &input, None);
    let (decoder, encoder) = (to_host(&gpu, &decoder), to_host(&gpu, &encoder));

    // The decoder matches the causal reference, as before the change.
    let causal = reference(&host, &x, shape, None, true);
    assert_rows_close(
        "decoder",
        &decoder,
        &causal,
        (seq, hidden),
        |_, _| true,
        1e-5,
    );
    // Position 0 of the first row: causal attention sees one key, the
    // encoder sees five, so the outputs must differ.
    let diff = decoder[..hidden]
        .iter()
        .zip(&encoder[..hidden])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff > 1e-2, "causal and bidirectional rows agree: {diff}");
    // The encoder matches the reference with every key visible.
    let both = reference(&host, &x, shape, None, false);
    assert_rows_close("encoder", &encoder, &both, (seq, hidden), |_, _| true, 1e-5);
}
