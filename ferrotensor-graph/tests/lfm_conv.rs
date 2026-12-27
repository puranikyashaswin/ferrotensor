//! Backward through the LFM2 short convolution.
//!
//! Needs a GPU, so it is `#[ignore]`d by default. Run it with:
//!
//! ```text
//! cargo test --release -p ferrotensor-graph --test lfm_conv -- --ignored
//! ```

#![allow(clippy::panic, clippy::expect_used)]

mod common;

use common::{gpu, pseudo_random};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::{DType, UnifiedTensor};
use ferrotensor_graph::lfm::Lfm2Conv;
use ferrotensor_graph::Linear;

#[test]
#[ignore = "needs a GPU"]
fn conv_block_backward_reaches_conv_and_input_projection() {
    // The conv kernel reads the projection as `[dim, seq_len]` with
    // `seq_len` its last dimension, so a square input keeps it in range.
    const DIM: usize = 4;
    let gpu = gpu();
    let tensor = |shape: &[usize], seed| {
        let values = pseudo_random(shape.iter().product(), seed, 1.0);
        UnifiedTensor::new(&gpu.ctx, &values, shape)
    };
    let param = |shape: &[usize], seed| Tensor::new(gpu.ctx.clone(), tensor(shape, seed));
    let conv = Lfm2Conv {
        in_proj: Linear::new(param(&[DIM, DIM], 1)),
        conv_weight: param(&[DIM, 3], 2),
        conv_bias: param(&[DIM], 3),
        out_proj: Linear::new(param(&[DIM, DIM], 4)),
    };
    let x = Tensor::frozen(gpu.ctx.clone(), tensor(&[DIM, DIM], 5));

    conv.forward(&gpu.engine, &x).backward(&gpu.engine);

    for (name, t) in [
        ("in_proj weight", &conv.in_proj.weight),
        ("conv weight", &conv.conv_weight),
        ("conv bias", &conv.conv_bias),
    ] {
        let grad = t.grad.borrow();
        let grad = grad
            .as_ref()
            .unwrap_or_else(|| panic!("{name} received no gradient"));
        let values = pollster::block_on(grad.to_vec(&gpu.ctx)).expect("GPU readback");
        assert!(
            values.iter().any(|g| *g != 0.0),
            "{name} gradient is all zeros"
        );
    }
}

/// The conv block on an f16 input gives the f32 output and the f32 gradients
/// of its parameters, which stay f32.
#[test]
#[ignore = "needs a GPU"]
fn conv_block_on_f16_activations_matches_f32() {
    const DIM: usize = 4;
    let gpu = gpu();
    if !gpu.engine.has_act16() {
        assert!(
            std::env::var("FERROTENSOR_REQUIRE_SHADER_F16").as_deref() != Ok("1"),
            "FERROTENSOR_REQUIRE_SHADER_F16=1 and the device has no SHADER_F16"
        );
        eprintln!("skipped: the device has no SHADER_F16");
        return;
    }
    let tensor = |shape: &[usize], seed| {
        let values = pseudo_random(shape.iter().product(), seed, 1.0);
        UnifiedTensor::new(&gpu.ctx, &values, shape)
    };
    let read = |t: &UnifiedTensor| pollster::block_on(t.to_vec(&gpu.ctx)).expect("GPU readback");
    let run = |dtype: DType| {
        let param = |shape: &[usize], seed| Tensor::new(gpu.ctx.clone(), tensor(shape, seed));
        let conv = Lfm2Conv {
            in_proj: Linear::new(param(&[DIM, DIM], 1)),
            conv_weight: param(&[DIM, 3], 2),
            conv_bias: param(&[DIM], 3),
            out_proj: Linear::new(param(&[DIM, DIM], 4)),
        };
        let x = Tensor::frozen(gpu.ctx.clone(), tensor(&[DIM, DIM], 5));
        let x = Tensor::cast(&x, dtype, &gpu.engine);
        let out = conv.forward(&gpu.engine, &x);
        assert_eq!(out.data.dtype, dtype, "the block's output dtype");
        let out = Tensor::cast(&out, DType::FP32, &gpu.engine);
        out.backward(&gpu.engine);
        let mut values = vec![read(&out.data)];
        for t in [
            &conv.in_proj.weight,
            &conv.conv_weight,
            &conv.conv_bias,
            &conv.out_proj.weight,
        ] {
            let grad = t.grad.borrow();
            let grad = grad.as_ref().expect("a parameter gradient");
            assert_eq!(grad.dtype, DType::FP32);
            values.push(read(grad));
        }
        values
    };
    let names = ["output", "in_proj", "conv weight", "conv bias", "out_proj"];
    for ((half, full), name) in run(DType::FP16).iter().zip(run(DType::FP32)).zip(names) {
        for (a, b) in half.iter().zip(&full) {
            assert!((a - b).abs() <= 1e-2, "{name}: {a} with f16, {b} with f32");
        }
        assert!(full.iter().any(|v| *v != 0.0), "{name} is all zeros");
    }
}
