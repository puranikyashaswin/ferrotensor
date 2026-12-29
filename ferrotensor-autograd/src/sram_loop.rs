//! The persistent loop on the tape: [`Tensor::sram_loop`] runs K steps of a
//! norm, linear or gated update and activation in one kernel where that was
//! measured faster, and as the ordinary ops everywhere else.

use std::sync::Arc;

use ferrotensor_backend::{
    ComputeEngine, LoopAct, LoopSaved, LoopSpec, LoopWeights, SramLoopError, UnifiedTensor,
};

use crate::{grad_enabled, AutogradNode, Tensor, GRAD_ENABLED};

/// The tape node of a loop that ran as a kernel. Besides the inputs it keeps
/// what the forward saved for the backward, whose size does not grow with the
/// steps.
pub struct SramLoopOp {
    spec: LoopSpec,
    /// h, norm, linear, bias and, for a gated loop, gate and gate bias.
    inputs: Vec<Tensor>,
    /// `None` when the loop ran with no backward to come.
    saved: Option<LoopSaved>,
}

impl AutogradNode for SramLoopOp {
    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        let h = &self.inputs[0];
        let weights = weights(&self.inputs);
        let grads = match &self.saved {
            Some(saved) => engine.sram_loop_backward_train(&h.ctx, &h.data, grad, &weights, saved),
            None => engine.sram_loop_backward(&h.ctx, &h.data, grad, &weights, self.spec),
        };
        match grads {
            Ok(grads) => {
                let mut out = vec![grads.hidden, grads.norm, grads.linear, grads.bias];
                if let Some((gate, gate_bias)) = grads.gate {
                    out.extend([gate, gate_bias]);
                }
                out
            }
            // The forward checked that the backward kernel runs these shapes,
            // so this is not expected; the ordinary ops give the same values.
            Err(_) => chain_gradients(&self.inputs, self.spec, grad, engine),
        }
    }

    fn inputs(&self) -> Vec<Tensor> {
        self.inputs.clone()
    }

    fn visit_inputs(&self, f: &mut dyn FnMut(&Tensor)) {
        for input in &self.inputs {
            f(input);
        }
    }
}

impl Tensor {
    /// `spec.steps` steps of the persistent loop on the state `h [..., H]`.
    /// One step, for each row: `n = rms_norm(h, norm)`,
    /// `a = n @ linear + bias`, then, with a gate,
    /// `u = silu(n @ gate + gate_bias) * a`, else `u = a`, and `h = act(u)`,
    /// or `h + act(u)` when residual. All steps share the weights, and the
    /// result has the shape of `h`.
    ///
    /// The kernels run the steps only for shapes where they were measured
    /// faster, as [`ComputeEngine::sram_loop_takes_kernels`] says: rows of at
    /// most 64 values, at most 64 rows and 4 to 8 steps, on a device that can
    /// run them.
    /// One kernel then runs every step forward and one the backward, both in
    /// memory that does not grow with the steps. When a backward is to come,
    /// the forward also saves the state and linear outputs of up to eight steps
    /// for it, in one buffer whose size grows with the rows and not with the
    /// steps. Every other call runs the same steps as the ordinary ops, which
    /// keep every state.
    ///
    /// The bounds come from an NVIDIA L4 (Vulkan) with a gated SiLU step,
    /// timing the [`ComputeEngine`] calls against the ordinary kernels at 1 and
    /// 64 rows. At K = 8 and 64 values a row, forward ran 3.50 to 4.23 times as
    /// fast as those and forward and backward together 2.87 to 3.10 times;
    /// wider states (256 and 1024 values), and one step at 64 values, were
    /// slower in direct engine calls, and the op runs those as the ordinary
    /// ops. Metal and DX12 are not measured.
    ///
    /// # Errors
    ///
    /// [`SramLoopError::Input`] for shapes, types or a spec the loop does not
    /// take.
    pub fn sram_loop(
        h: &Tensor,
        norm: &Tensor,
        linear: &Tensor,
        bias: &Tensor,
        gate: Option<(&Tensor, &Tensor)>,
        spec: LoopSpec,
        engine: &ComputeEngine,
    ) -> Result<Tensor, SramLoopError> {
        let mut inputs = vec![h.clone(), norm.clone(), linear.clone(), bias.clone()];
        if let Some((gate, gate_bias)) = gate {
            inputs.extend([gate.clone(), gate_bias.clone()]);
        }
        let train = grad_enabled() && inputs.iter().any(|t| t.requires_grad);
        let weights = weights(&inputs);
        if !engine.sram_loop_takes_kernels(&h.ctx, &h.data, &weights, spec, train)? {
            return Ok(chain(&inputs, spec, engine));
        }
        let out = UnifiedTensor::empty(&h.ctx, &h.data.shape);
        let saved = if train {
            let saved = engine.sram_loop_forward_train(&h.ctx, &h.data, &weights, spec, &out)?;
            Some(saved)
        } else {
            engine.sram_loop_forward(&h.ctx, &h.data, &weights, spec, &out)?;
            None
        };
        let node = Arc::new(SramLoopOp {
            spec,
            inputs,
            saved,
        });
        Ok(Tensor::from_op(h.ctx.clone(), out, node))
    }
}

fn weights(inputs: &[Tensor]) -> LoopWeights<'_> {
    LoopWeights {
        norm: &inputs[1].data,
        linear: &inputs[2].data,
        bias: &inputs[3].data,
        gate: inputs
            .get(4..6)
            .map(|gate| (&*gate[0].data, &*gate[1].data)),
    }
}

/// The loop as ordinary ops, one tape node each, for shapes that have passed
/// the loop's input checks.
fn chain(inputs: &[Tensor], spec: LoopSpec, engine: &ComputeEngine) -> Tensor {
    let h = &inputs[0];
    let width = inputs[3].data.shape.iter().product::<usize>();
    let rows = h.data.shape.iter().product::<usize>() / width;
    let ones = UnifiedTensor::new(&h.ctx, &vec![1.0; rows], &[rows, 1]);
    let ones = Tensor::frozen(h.ctx.clone(), ones);
    // A bias in every row: the matmul by ones also sums its gradient.
    let repeat = |bias: &Tensor| {
        let row = Tensor::reshape(bias, &[1, width]);
        Tensor::matmul(&ones, &row, engine)
    };
    let linear = |n: &Tensor, weight: &Tensor, bias: &Tensor| {
        Tensor::add(&Tensor::matmul(n, weight, engine), bias, engine)
    };
    let bias = repeat(&inputs[3]);
    let gate = inputs.get(4..6).map(|g| (&g[0], repeat(&g[1])));

    let mut x = Tensor::reshape(h, &[rows, width]);
    for _ in 0..spec.steps {
        let n = Tensor::rms_norm(&x, &inputs[1], spec.eps, engine);
        let mut u = linear(&n, &inputs[2], &bias);
        if let Some((weight, gate_bias)) = &gate {
            u = Tensor::silu_gate_fused(&linear(&n, weight, gate_bias), &u, engine);
        }
        let v = match spec.act {
            LoopAct::Identity => u,
            LoopAct::Relu => Tensor::relu(&u, engine),
            LoopAct::Silu => Tensor::silu(&u, engine),
            LoopAct::GeluTanh => Tensor::gelu_tanh(&u, engine),
            LoopAct::GeluErf => Tensor::gelu_erf(&u, engine),
        };
        x = if spec.residual {
            Tensor::add(&x, &v, engine)
        } else {
            v
        };
    }
    Tensor::reshape(&x, &h.data.shape)
}

/// The loop's gradients through [`chain`]. It runs on new leaves with the same
/// values, so no gradient slot of the caller's graph is touched.
fn chain_gradients(
    inputs: &[Tensor],
    spec: LoopSpec,
    grad: &UnifiedTensor,
    engine: &ComputeEngine,
) -> Vec<UnifiedTensor> {
    let leaves: Vec<Tensor> = inputs
        .iter()
        .map(|t| Tensor::new(t.ctx.clone(), (*t.data).clone()))
        .collect();
    let recording = GRAD_ENABLED.with(|on| on.replace(true));
    let out = chain(&leaves, spec, engine);
    *out.grad.borrow_mut() = Some(grad.reshaped(&out.data.shape));
    out.backward(engine);
    GRAD_ENABLED.with(|on| on.set(recording));
    leaves
        .iter()
        .map(|leaf| match leaf.grad.borrow_mut().take() {
            Some(grad) => grad,
            None => UnifiedTensor::zeros(&leaf.ctx, &leaf.data.shape),
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::arc_with_non_send_sync)]
mod tests {
    use std::sync::Arc;

    use ferrotensor_backend::{
        ComputeEngine, LoopAct, LoopGrads, LoopSpec, UnifiedTensor, WgpuContext,
    };

    use super::{chain_gradients, weights};
    use crate::{no_grad, Tensor};

    /// The gradients of both backward kernels and those of the ordinary ops,
    /// which the node falls back to, agree; also when the backward runs where
    /// nothing is recorded.
    #[test]
    #[ignore = "needs a GPU"]
    fn chain_gradients_match_the_kernel() {
        const H: usize = 16;
        const ROWS: usize = 3;
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let engine = ComputeEngine::new(&ctx);
        let leaf = |len: usize, shape: &[usize], phase: usize| {
            let data: Vec<f32> = (0..len)
                .map(|i| ((i * 37 + phase) % 101) as f32 / 101.0 - 0.45)
                .collect();
            Tensor::new(ctx.clone(), UnifiedTensor::new(&ctx, &data, shape))
        };
        let inputs = [
            leaf(ROWS * H, &[ROWS, H], 1),
            leaf(H, &[H], 2),
            leaf(H * H, &[H, H], 3),
            leaf(H, &[H], 4),
            leaf(H * H, &[H, H], 5),
            leaf(H, &[H], 6),
        ];
        let spec = LoopSpec {
            steps: 4,
            eps: 1e-5,
            act: LoopAct::Silu,
            residual: true,
        };
        let grad: Vec<f32> = (0..ROWS * H).map(|i| (i % 7) as f32 / 7.0 - 0.4).collect();
        let grad = UnifiedTensor::new(&ctx, &grad, &[ROWS, H]);
        let six = |grads: LoopGrads| {
            let (gate, gate_bias) = grads.gate.expect("gate gradients");
            [
                grads.hidden,
                grads.norm,
                grads.linear,
                grads.bias,
                gate,
                gate_bias,
            ]
        };
        let replayed = engine
            .sram_loop_backward(&ctx, &inputs[0].data, &grad, &weights(&inputs), spec)
            .expect("the kernel runs these shapes");
        let out = UnifiedTensor::empty(&ctx, &[ROWS, H]);
        let saved = engine
            .sram_loop_forward_train(&ctx, &inputs[0].data, &weights(&inputs), spec, &out)
            .expect("the kernel runs these shapes");
        assert!(saved.reads_saved_steps());
        let trained = engine
            .sram_loop_backward_train(&ctx, &inputs[0].data, &grad, &weights(&inputs), &saved)
            .expect("the kernel runs these shapes");
        let chain = no_grad(|| chain_gradients(&inputs, spec, &grad, &engine));
        for (name, kernel) in [("replayed", six(replayed)), ("saved", six(trained))] {
            assert_eq!(chain.len(), kernel.len(), "{name}");
            for (at, (chain, kernel)) in chain.iter().zip(&kernel).enumerate() {
                let chain = pollster::block_on(chain.to_vec(&ctx)).expect("readback");
                let kernel = pollster::block_on(kernel.to_vec(&ctx)).expect("readback");
                assert_eq!(chain.len(), kernel.len(), "{name} input {at}");
                assert!(chain.iter().any(|&g| g != 0.0), "input {at}: all zero");
                for (i, (c, k)) in chain.iter().zip(&kernel).enumerate() {
                    assert!(
                        (c - k).abs() <= 1e-4 * c.abs().max(1.0),
                        "{name} input {at} element {i}: chain {c}, kernel {k}"
                    );
                }
            }
        }
        assert!(inputs.iter().all(|t| t.grad.borrow().is_none()));
    }
}
