//! Measurement only. With `FERROTENSOR_INT8_SCREEN=1` a q8-train step rounds
//! the activations and output gradients its three products read to the int8
//! blocks an int8-by-int8 product would use, and decodes them on the host
//! before the products run as before. Such a run tells what that rounding does
//! to training before there are kernels for it. It is slow: every operand
//! crosses to the host and back.

use ferrotensor_backend::{par, DType, UnifiedTensor, WgpuContext};

/// The environment variable that turns the rounding on.
const SWITCH: &str = "FERROTENSOR_INT8_SCREEN";

/// Values that share one scale: the reduction block of an int8 dot product.
const BLOCK: usize = 32;

/// Adding 1.5 * 2^23 to an f32 below 2^22 and taking it away again rounds it to
/// an integer, ties to even. Unlike `round_ties_even` this needs no libm call
/// on a target without SSE4.1.
const TO_INTEGER: f32 = 12_582_912.0;

/// Whether the run asked for the rounding.
pub(super) fn requested() -> bool {
    std::env::var_os(SWITCH).is_some_and(|v| v == "1")
}

/// Which way the values of one block run in a `[rows, cols]` matrix.
#[derive(Debug, Clone, Copy)]
pub(super) enum Along {
    Cols,
    Rows,
}

/// Copies of the f32 matrices in `parts`, each rounded in blocks along its
/// axis, read from the GPU together.
pub(super) fn rounded<const N: usize>(
    ctx: &WgpuContext,
    parts: [(&UnifiedTensor, Along); N],
) -> Result<[UnifiedTensor; N], String> {
    for (part, _) in parts {
        if part.dtype != DType::FP32 || part.shape.len() != 2 {
            return Err(format!(
                "the int8 screen needs f32 matrices, not {:?} {:?}",
                part.dtype, part.shape
            ));
        }
    }
    let tensors = parts.map(|(part, _)| part);
    let mut values = pollster::block_on(UnifiedTensor::to_vec_joined(ctx, &tensors))
        .map_err(|e| e.to_string())?;
    let mut rest = values.as_mut_slice();
    Ok(parts.map(|(part, along)| {
        let len = part.shape.iter().product();
        let (matrix, tail) = std::mem::take(&mut rest).split_at_mut(len);
        rest = tail;
        round_blocks(matrix, part.shape[1], along);
        UnifiedTensor::new(ctx, matrix, &part.shape)
    }))
}

/// Every [`BLOCK`] neighbouring values along `along` of the row-major matrix
/// `values` with `cols` columns become int8 codes times the block's f32 scale,
/// max|x| / 127, and are decoded again. A block with a value that is not finite
/// becomes NaN, so that the step is still seen to overflow.
fn round_blocks(values: &mut [f32], cols: usize, along: Along) {
    if values.is_empty() {
        return;
    }
    // A slab holds whole blocks along either axis, so slabs are independent.
    let slabs: Vec<&mut [f32]> = values.chunks_mut(cols * BLOCK).collect();
    par::map(slabs, |slab| match along {
        Along::Cols => {
            for row in slab.chunks_mut(cols) {
                for block in row.chunks_mut(BLOCK) {
                    let largest = block.iter().fold(0, |m, &v| m.max(magnitude(v)));
                    let scale = Scale::of(largest);
                    for v in block {
                        *v = scale.round(*v);
                    }
                }
            }
        }
        Along::Rows => {
            let mut largest = vec![0; cols];
            for row in slab.chunks(cols) {
                for (m, &v) in largest.iter_mut().zip(row) {
                    *m = magnitude(v).max(*m);
                }
            }
            let scales: Vec<Scale> = largest.into_iter().map(Scale::of).collect();
            for row in slab.chunks_mut(cols) {
                for (v, scale) in row.iter_mut().zip(&scales) {
                    *v = scale.round(*v);
                }
            }
        }
    });
}

/// The bits of |v|. They order as |v| does, with infinities and NaNs above
/// every finite value.
fn magnitude(v: f32) -> u32 {
    v.to_bits() & 0x7fff_ffff
}

/// What a block's values are divided by before rounding and multiplied by
/// after it.
#[derive(Clone, Copy)]
struct Scale {
    divisor: f32,
    factor: f32,
}

impl Scale {
    /// The scale of a block whose largest [`magnitude`] is `largest`.
    fn of(largest: u32) -> Self {
        let largest = f32::from_bits(largest);
        if !largest.is_finite() {
            return Self {
                divisor: f32::NAN,
                factor: f32::NAN,
            };
        }
        let scale = largest / 127.0;
        if scale > 0.0 {
            Self {
                divisor: scale,
                factor: scale,
            }
        } else {
            Self {
                divisor: 1.0,
                factor: 0.0,
            }
        }
    }

    fn round(self, v: f32) -> f32 {
        let code = (v / self.divisor + TO_INTEGER) - TO_INTEGER;
        code.clamp(-127.0, 127.0) * self.factor
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::arc_with_non_send_sync)]

    use std::sync::{Arc, OnceLock};

    use ferrotensor_backend::{ComputeEngine, Epilogue, Q8Order, Q8Train};

    use super::*;
    use crate::{Int8Weights, Tensor};

    /// Rows and widths that leave partial blocks along both axes.
    const M: usize = 40;
    const K: usize = 72;
    const N: usize = 48;

    fn gpu() -> &'static (Arc<WgpuContext>, ComputeEngine) {
        static GPU: OnceLock<(Arc<WgpuContext>, ComputeEngine)> = OnceLock::new();
        GPU.get_or_init(|| {
            let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
            let engine = ComputeEngine::new(&ctx);
            (ctx, engine)
        })
    }

    /// Values in (-1, 1) whose size changes from value to value.
    fn values(n: usize, seed: u32) -> Vec<f32> {
        (0..n as u32)
            .map(|i| {
                let h = (i + 1).wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
                let h = (h ^ (h >> 15)).wrapping_mul(0x2C1B_3C6D);
                let unit = (h >> 8) as f32 / (1 << 24) as f32;
                (unit * 2.0 - 1.0) / (1 + h % 7) as f32
            })
            .collect()
    }

    /// The contract written out value by value.
    fn reference(values: &[f32], cols: usize, along: Along) -> Vec<f32> {
        let rows = values.len() / cols;
        (0..values.len())
            .map(|i| {
                let (row, col) = (i / cols, i % cols);
                let block: Vec<f32> = match along {
                    Along::Cols => (col / 32 * 32..cols.min(col / 32 * 32 + 32))
                        .map(|c| values[row * cols + c])
                        .collect(),
                    Along::Rows => (row / 32 * 32..rows.min(row / 32 * 32 + 32))
                        .map(|r| values[r * cols + col])
                        .collect(),
                };
                if block.iter().any(|v| !v.is_finite()) {
                    return f32::NAN;
                }
                let scale = block.iter().fold(0.0f32, |m, v| m.max(v.abs())) / 127.0;
                if scale == 0.0 {
                    return 0.0;
                }
                (values[i] / scale).round_ties_even().clamp(-127.0, 127.0) * scale
            })
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// Bits, with one pattern for every NaN and for both zeros.
    fn same(got: &[f32], want: &[f32]) -> bool {
        let one = |v: &f32| match v {
            v if v.is_nan() => u32::MAX,
            v if *v == 0.0 => 0,
            v => v.to_bits(),
        };
        got.iter().map(one).eq(want.iter().map(one))
    }

    #[test]
    fn blocks_follow_the_contract_along_both_axes() {
        // A scale of exactly one, so that halves are ties.
        let mut ties = vec![127.0, 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127.0];
        round_blocks(&mut ties, 8, Along::Cols);
        assert_eq!(ties, [127.0, 0.0, 2.0, 2.0, 0.0, -2.0, -2.0, -127.0]);

        for along in [Along::Cols, Along::Rows] {
            let mut data = values(M * K, 1);
            // A block of zeros and two blocks that overflowed, along each axis.
            for i in 0..32 {
                data[i] = 0.0;
                data[i * K + 40] = 0.0;
            }
            data[5 * K + 33] = f32::INFINITY;
            data[36 * K + 2] = f32::NAN;
            let mut got = data.clone();
            round_blocks(&mut got, K, along);
            let want = reference(&data, K, along);
            assert!(same(&got, &want), "{along:?}");
            assert!(!same(&got, &data), "{along:?} rounded nothing");
        }
    }

    /// With the switch off, the output and both gradients are bit for bit what
    /// the q8-train kernels give for the operands as they are. With it on they
    /// are what the kernels give for the operands rounded as an int8-by-int8
    /// product would read them.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_switch_rounds_the_three_products_and_off_leaves_them_alone() {
        let (ctx, engine) = gpu();
        let kernels = Q8Train::new(ctx, engine).expect("kernels");
        let host = |t: &UnifiedTensor| pollster::block_on(t.to_vec(ctx)).expect("readback");
        let tensor = |data: &[f32], shape: &[usize]| UnifiedTensor::new(ctx, data, shape);
        let (x, seed) = (values(M * K, 2), values(M * N, 3));
        for (order, scaled, on) in [Q8Order::InputsFirst, Q8Order::OutputsFirst]
            .into_iter()
            .flat_map(|order| [false, true].map(|scaled| (order, scaled)))
            .flat_map(|(order, scaled)| [false, true].map(|on| (order, scaled, on)))
        {
            let (shape, flipped) = match order {
                Q8Order::InputsFirst => ([K, N], Q8Order::OutputsFirst),
                Q8Order::OutputsFirst => ([N, K], Q8Order::InputsFirst),
            };
            let mut weights = Int8Weights::new(ctx, engine, 11).expect("kernels");
            Arc::get_mut(&mut weights).expect("new").screen = on;
            let input = Tensor::new(ctx.clone(), tensor(&x, &[M, K]));
            let weight = Tensor::new(ctx.clone(), tensor(&values(K * N, 4), &shape));
            let out = {
                let _scope = weights
                    .enter_training(ctx, engine, std::slice::from_ref(&weight), 3, scaled)
                    .expect("enter");
                let out = match order {
                    Q8Order::InputsFirst => Tensor::matmul(&input, &weight, engine),
                    Q8Order::OutputsFirst => Tensor::matmul_bt(&input, &weight, engine),
                };
                out.accumulate_grad(engine, &tensor(&seed, &[M, N]));
                out.backward(engine);
                out
            };
            assert_eq!(weights.take_error(), None);
            let (codes, _) = weights.copy_of(&weight).expect("a copy");
            let round = |data: &[f32], cols: usize, along| {
                if on {
                    reference(data, cols, along)
                } else {
                    data.to_vec()
                }
            };

            let forward = UnifiedTensor::empty(ctx, &[M, N]);
            let xs = tensor(&round(&x, K, Along::Cols), &[M, K]);
            kernels
                .train_product(
                    ctx,
                    engine,
                    [&xs, &codes, &forward],
                    false,
                    scaled,
                    Epilogue::STORE,
                )
                .expect("forward");

            let input_grad = UnifiedTensor::empty(ctx, &[M, K]);
            let dy = tensor(&round(&seed, N, Along::Cols), &[M, N]);
            let (read, transposed) = if on {
                let dense = UnifiedTensor::empty(ctx, &shape);
                kernels
                    .dequantize(ctx, engine, &codes, &dense, order)
                    .expect("dequantize");
                let blocked = Q8Train::empty_copy(ctx, N, K).expect("copy");
                kernels
                    .quantize_nearest(ctx, engine, &dense, &blocked, flipped)
                    .expect("quantize");
                (Arc::new(blocked), false)
            } else {
                (codes, true)
            };
            kernels
                .train_product(
                    ctx,
                    engine,
                    [&dy, &read, &input_grad],
                    transposed,
                    scaled,
                    Epilogue::STORE,
                )
                .expect("input gradient");

            let weight_grad = UnifiedTensor::empty(ctx, &shape);
            let xs = tensor(&round(&x, K, Along::Rows), &[M, K]);
            let dy = tensor(&round(&seed, N, Along::Rows), &[M, N]);
            kernels
                .train_weight_grad(
                    ctx,
                    engine,
                    [&xs, &dy, &weight_grad],
                    order,
                    scaled,
                    Epilogue::STORE,
                )
                .expect("weight gradient");

            let case = format!("{order:?}, scaled {scaled}, switch {on}");
            let grad = |t: &Tensor| host(t.grad.borrow().as_ref().expect("a gradient"));
            assert_eq!(
                bits(&host(&out.data)),
                bits(&host(&forward)),
                "{case}: output"
            );
            assert_eq!(
                bits(&grad(&input)),
                bits(&host(&input_grad)),
                "{case}: input gradient"
            );
            assert_eq!(
                bits(&grad(&weight)),
                bits(&host(&weight_grad)),
                "{case}: weight gradient"
            );
        }
    }
}
