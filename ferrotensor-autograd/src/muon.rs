//! The Muon optimizer for the 2-D hidden weights of a model, with AdamW for
//! every other parameter.
//!
//! Muon (Keller Jordan, "Muon: An optimizer for hidden layers in neural
//! networks", 2024) keeps one momentum buffer per matrix, forms the Nesterov
//! update `u = g + mu * m`, divides it by its Frobenius norm and replaces it
//! by an approximation of the nearest orthogonal matrix with five
//! Newton-Schulz iterations. The step is the one of the author's
//! implementation (<https://github.com/KellerJordan/Muon>, `muon.py`): a
//! decoupled weight decay, then the result times `sqrt(max(1, out / in))` at
//! Muon's own learning rate, 0.02 by default. A step reads nothing back from
//! the device: the norm is computed and applied on the GPU, and the iteration
//! runs in f32 on the engine's matmul kernels.

use crate::{
    AdamW, AdamWCheckpoint, Optimizer, OptimizerCheckpoint, OptimizerLoad, OptimizerTensorState,
    Tensor,
};
use ferrotensor_backend::{
    ComputeEngine, DType, Epilogue, MuonKernels, UnifiedTensor, WgpuContext,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Decay of the momentum buffers of the hidden matrices.
pub const MUON_MOMENTUM: f32 = 0.95;

/// The learning rate of the hidden matrices in the author's implementation.
pub const MUON_LR: f32 = 0.02;

/// Newton-Schulz iterations per step.
const NS_STEPS: usize = 5;

/// The quintic `a*x + b*x^3 + c*x^5` of the iteration, as tuned by Keller
/// Jordan: five steps take any singular value from 0.003 to 1 into the range
/// 0.68 to 1.2.
const NS_COEFFS: (f32, f32, f32) = (3.4445, -4.775, 2.0315);

/// Added to the Frobenius norm before the update is divided by it.
const NS_EPS: f32 = 1e-7;

/// Whether Muon updates the parameter `name` of shape `shape`: a 2-D weight
/// with at least two rows and two columns that is a hidden projection, so not
/// an embedding, a normalisation, a router gate, an output head, a LoRA factor
/// or a depthwise convolution. The `gate_proj` of a gated MLP is a projection.
pub fn is_muon_param(name: &str, shape: &[usize]) -> bool {
    let [rows, cols] = *shape else {
        return false;
    };
    if rows < 2 || cols < 2 {
        return false;
    }
    // A convolution is told by the module that holds the tensor only: the
    // projections beside its filters (LFM2's `conv.in_proj`) are hidden
    // matrices.
    let module = name.rsplit('.').nth(1).unwrap_or("");
    let convolution = module == "conv" || module.starts_with("conv1d");
    // Every other kind is told by any part of the name: the module that holds
    // the weight of `classifier.heads.5.weight` is only its number.
    !convolution
        && !name.split('.').any(|part| {
            matches!(part, "gate" | "head" | "score" | "classifier")
                || part.ends_with("_gate")
                || part.ends_with("_head")
                || part.contains("embed")
                || part.contains("norm")
                || part.contains("router")
                || part.starts_with("lora_")
        })
}

/// The factor on the orthogonalised update of a weight stored as `[inputs,
/// outputs]`, as the engine stores them: `sqrt(max(1, outputs / inputs))`.
pub fn muon_scale(inputs: usize, outputs: usize) -> f32 {
    (outputs as f32 / inputs as f32).max(1.0).sqrt()
}

/// Serialized [`Muon`] state for resuming training.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct MuonCheckpoint {
    /// Decay of the momentum buffers.
    pub momentum: f32,
    /// Momentum buffers of the hidden matrices by parameter name.
    pub buffers: HashMap<String, OptimizerTensorState>,
    /// State of the AdamW that updates every other parameter; it also
    /// holds the learning rate, the weight decay and the step count.
    pub adamw: AdamWCheckpoint,
    /// The rate that the AdamW rate is read against as the schedule's share.
    /// A state saved without it is read against the rate of the [`Muon`]
    /// that loads it.
    #[serde(default)]
    pub base_lr: Option<f32>,
}

/// Buffers for the Newton-Schulz iteration on one matrix, drawn from the
/// buffer pool and returned to it when dropped.
struct Scratch {
    /// Whether the matrix has more rows than columns, so that the Gram matrix
    /// is taken on the column side.
    tall: bool,
    /// The iterate after one step; the other copy is the input itself.
    next: UnifiedTensor,
    /// `X X^T` (or `X^T X`), on the shorter side.
    gram: UnifiedTensor,
    /// `b * A + c * A A`.
    poly: UnifiedTensor,
}

impl Scratch {
    fn new(ctx: &WgpuContext, rows: usize, cols: usize) -> Self {
        let side = rows.min(cols);
        Self {
            tall: rows > cols,
            next: UnifiedTensor::empty(ctx, &[rows, cols]),
            gram: UnifiedTensor::empty(ctx, &[side, side]),
            poly: UnifiedTensor::empty(ctx, &[side, side]),
        }
    }
}

/// The compiled norm kernels in `slot`, compiled now if it is empty.
fn compiled<'a>(
    slot: &'a mut Option<MuonKernels>,
    engine: &ComputeEngine,
    ctx: &WgpuContext,
) -> Result<&'a MuonKernels, String> {
    Ok(match slot {
        Some(kernels) => kernels,
        empty => empty.insert(MuonKernels::new(engine, ctx)?),
    })
}

/// Muon on the hidden matrices and AdamW on everything else.
pub struct Muon {
    adamw: AdamW,
    /// Decay of the momentum buffers.
    pub momentum: f32,
    /// Learning rate of the hidden matrices before the schedule.
    muon_lr: f32,
    /// The AdamW rate given to [`new`](Self::new), on which the schedule of
    /// [`set_lr`](Optimizer::set_lr) is built.
    own_base_lr: f32,
    /// The rate the AdamW rate in force is read against: `own_base_lr`, or
    /// that of a loaded state until the schedule sets a rate.
    base_lr: f32,
    /// Addresses of the data of the tensors Muon updates.
    matrices: HashSet<usize>,
    buffers: HashMap<usize, UnifiedTensor>,
    /// Compiled on the first step.
    kernels: Option<MuonKernels>,
}

impl Muon {
    /// Muon for the parameters of `params` that [`is_muon_param`] selects, and
    /// AdamW at the learning rate `lr` (betas 0.9 and 0.999, weight decay
    /// 0.01) for the others. The matrices start at [`MUON_LR`] and take the
    /// same weight decay; their rate follows the schedule as a share of `lr`,
    /// so a step that has matrices to update refuses an `lr` that is not above 0.
    pub fn new(engine: Arc<ComputeEngine>, lr: f32, params: &HashMap<String, Tensor>) -> Self {
        let matrices = params
            .iter()
            .filter(|(name, tensor)| is_muon_param(name, &tensor.data.shape))
            .map(|(_, tensor)| Arc::as_ptr(&tensor.data) as usize)
            .collect();
        Self {
            adamw: AdamW::new(engine, lr),
            momentum: MUON_MOMENTUM,
            muon_lr: MUON_LR,
            own_base_lr: lr,
            base_lr: lr,
            matrices,
            buffers: HashMap::new(),
            kernels: None,
        }
    }

    /// How many parameters Muon updates.
    pub fn matrix_count(&self) -> usize {
        self.matrices.len()
    }

    /// Sets the learning rate of the hidden matrices. A schedule that changes
    /// the AdamW rate with [`set_lr`](Optimizer::set_lr) scales it by the same
    /// factor.
    pub fn set_muon_lr(&mut self, lr: f32) {
        self.muon_lr = lr;
    }

    /// Sets the decoupled weight decay of both optimizers.
    // The matrices that Muon updates decay; AdamW decays only the other parameters of two or more
    // dimensions (the embedding, the output head), not norm gains.
    pub fn set_weight_decay(&mut self, weight_decay: f32) {
        self.adamw.weight_decay = weight_decay;
    }

    /// Sets beta2 of the AdamW that updates the parameters Muon does not.
    pub fn set_adam_beta2(&mut self, beta2: f32) {
        self.adamw.beta2 = beta2;
    }

    /// The Newton-Schulz orthogonalisation of `update`, a 2-D f32 tensor:
    /// the matrix is divided by its Frobenius norm and passed through the
    /// five iterations. `update` itself is left as it is.
    ///
    /// # Errors
    ///
    /// When `update` is not a non-empty 2-D f32 tensor, or the device refuses
    /// the norm kernels.
    pub fn orthogonalize(
        &mut self,
        ctx: &WgpuContext,
        update: &UnifiedTensor,
    ) -> Result<UnifiedTensor, String> {
        let [rows, cols] = *update.shape.as_slice() else {
            return Err(format!(
                "Muon orthogonalises a 2-D matrix, not shape {:?}",
                update.shape
            ));
        };
        if rows == 0 || cols == 0 || update.dtype != DType::FP32 {
            return Err("Muon orthogonalises a non-empty f32 matrix".to_string());
        }
        let engine = Arc::clone(&self.adamw.engine);
        let work = UnifiedTensor::empty(ctx, &update.shape);
        engine.copy_tensor(ctx, update, &work, 0);
        compiled(&mut self.kernels, &engine, ctx)?.normalize(&engine, ctx, &work, NS_EPS)?;
        let scratch = Scratch::new(ctx, rows, cols);
        let done = newton_schulz(&engine, ctx, &work, &scratch);
        let result = UnifiedTensor::empty(ctx, &update.shape);
        engine.copy_tensor(ctx, done, &result, 0);
        Ok(result)
    }

    /// One step: Muon on the matrices that hold a gradient and AdamW on the
    /// other parameters that do. The gradients of the matrices are
    /// overwritten with the update that went into the iteration.
    fn apply_step(&mut self, params: &[Tensor]) -> Result<(), String> {
        let mut mats: Vec<(&Tensor, UnifiedTensor)> = Vec::new();
        let mut others: Vec<Tensor> = Vec::new();
        for param in params {
            let Some(grad) = param.grad.borrow().clone() else {
                continue;
            };
            if self.matrices.contains(&(Arc::as_ptr(&param.data) as usize)) {
                if param.data.dtype != DType::FP32 || grad.dtype != DType::FP32 {
                    return Err(format!(
                        "Muon needs f32 weights, but a matrix of shape {:?} is {:?}",
                        param.data.shape, param.data.dtype
                    ));
                }
                mats.push((param, grad));
            } else {
                others.push(param.clone());
            }
        }
        // The rate is checked and the kernels are compiled before anything
        // changes, so that a refused step leaves every parameter as it was.
        if let Some((first, _)) = mats.first() {
            let has_share = self.base_lr > 0.0 && self.base_lr.is_finite();
            if !has_share {
                return Err(format!(
                    "the matrices follow the schedule as a share of the learning rate \
                     Muon was made with, which is {} and not above 0",
                    self.base_lr
                ));
            }
            compiled(&mut self.kernels, &self.adamw.engine, &first.ctx)?;
        }
        if !others.is_empty() {
            self.adamw.try_step(&others)?;
        }
        self.muon_step(&mats)
    }

    /// The Muon update of `mats`, each a matrix with its gradient.
    fn muon_step(&mut self, mats: &[(&Tensor, UnifiedTensor)]) -> Result<(), String> {
        let Some((first, _)) = mats.first() else {
            return Ok(());
        };
        let ctx = Arc::clone(&first.ctx);
        let engine = Arc::clone(&self.adamw.engine);
        let mu = self.momentum;
        // The schedule's factor is the AdamW rate over the rate it started at,
        // which `apply_step` has checked.
        let rate = self.muon_lr * (self.adamw.lr / self.base_lr);
        let weight_decay = self.adamw.weight_decay;
        let kernels = compiled(&mut self.kernels, &engine, &ctx)?;
        for (param, grad) in mats {
            let [rows, cols] = *param.data.shape.as_slice() else {
                return Err(format!(
                    "Muon updates 2-D matrices, not shape {:?}",
                    param.data.shape
                ));
            };
            let buffer = self
                .buffers
                .entry(Arc::as_ptr(&param.data) as usize)
                .or_insert_with(|| UnifiedTensor::zeros_on_gpu(&param.ctx, &param.data.shape));
            // m = mu * m + g, then u = g + mu * m, written over the gradient:
            // `sgd_update` is `x -= rate * y`.
            engine.gradient_scale(&ctx, buffer, mu);
            engine.sgd_update(&ctx, buffer, grad, -1.0);
            engine.sgd_update(&ctx, grad, buffer, -mu);
            kernels.normalize(&engine, &ctx, grad, NS_EPS)?;
            let scratch = Scratch::new(&ctx, rows, cols);
            let orthogonal = newton_schulz(&engine, &ctx, grad, &scratch);
            if weight_decay > 0.0 {
                engine.gradient_scale(&ctx, &param.data, 1.0 - rate * weight_decay);
            }
            engine.sgd_update(&ctx, &param.data, orthogonal, rate * muon_scale(rows, cols));
        }
        Ok(())
    }
}

/// Runs the Newton-Schulz iterations on `x`, which holds the matrix divided
/// by its norm, and returns the buffer that holds the result: `x` or the
/// scratch copy, depending on the parity of [`NS_STEPS`]. `x` is overwritten.
///
/// Per step, with `A = X X^T`: `B = b A + c A A` and `X = a X + B X`. A tall
/// matrix takes `A = X^T X` and `X = a X + X B`, which is the same iteration
/// on the transpose (`B` is symmetric), so no transpose is ever written.
/// The two matmuls use the epilogue `out = alpha * product + beta * out`
/// on an `out` that starts as a copy of `A` and of `X`.
fn newton_schulz<'a>(
    engine: &ComputeEngine,
    ctx: &WgpuContext,
    x: &'a UnifiedTensor,
    scratch: &'a Scratch,
) -> &'a UnifiedTensor {
    let (a, b, c) = NS_COEFFS;
    let (mut cur, mut other) = (x, &scratch.next);
    for _ in 0..NS_STEPS {
        if scratch.tall {
            engine.matmul_at(ctx, cur, cur, &scratch.gram);
        } else {
            engine.matmul_bt(ctx, cur, cur, &scratch.gram);
        }
        engine.copy_tensor(ctx, &scratch.gram, &scratch.poly, 0);
        engine.matmul_into(
            ctx,
            &scratch.gram,
            &scratch.gram,
            &scratch.poly,
            Epilogue { alpha: c, beta: b },
        );
        engine.copy_tensor(ctx, cur, other, 0);
        let ep = Epilogue {
            alpha: 1.0,
            beta: a,
        };
        if scratch.tall {
            engine.matmul_into(ctx, cur, &scratch.poly, other, ep);
        } else {
            engine.matmul_into(ctx, &scratch.poly, cur, other, ep);
        }
        std::mem::swap(&mut cur, &mut other);
    }
    cur
}

impl Optimizer for Muon {
    fn step(&mut self, params: &[Tensor]) {
        if let Err(message) = self.apply_step(params) {
            eprintln!("Muon: {message}; no parameter was updated");
        }
    }

    fn try_step(&mut self, params: &[Tensor]) -> Result<(), String> {
        self.apply_step(params)
    }

    fn zero_grad(&mut self, params: &[Tensor]) {
        self.adamw.zero_grad(params);
    }

    fn set_lr(&mut self, lr: f32) {
        self.adamw.lr = lr;
        // The caller's schedule is built on the rate given to `new`, not on
        // that of a state it loaded.
        self.base_lr = self.own_base_lr;
    }

    /// Serialize the momentum buffers and the AdamW state by parameter name.
    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    fn save_state(
        &self,
        ctx: &Arc<WgpuContext>,
        named_params: &HashMap<String, Tensor>,
    ) -> Option<OptimizerCheckpoint> {
        let OptimizerCheckpoint::AdamW(adamw) = self.adamw.save_state(ctx, named_params)? else {
            return None;
        };
        let mut entries: Vec<(&str, &UnifiedTensor)> = Vec::new();
        for (name, tensor) in named_params {
            let key = Arc::as_ptr(&tensor.data) as usize;
            if let Some(buffer) = self.buffers.get(&key) {
                entries.push((name.as_str(), buffer));
            }
        }
        let tensors: Vec<&UnifiedTensor> = entries.iter().map(|&(_, b)| b).collect();
        let datas = pollster::block_on(UnifiedTensor::read_many(ctx, &tensors))
            .expect("GPU device lost during readback");
        let buffers = entries
            .into_iter()
            .zip(datas)
            .map(|((name, buffer), data)| {
                (
                    name.to_owned(),
                    OptimizerTensorState {
                        shape: buffer.shape.clone(),
                        data,
                    },
                )
            })
            .collect();
        Some(OptimizerCheckpoint::Muon(MuonCheckpoint {
            momentum: self.momentum,
            buffers,
            adamw,
            base_lr: Some(self.base_lr),
        }))
    }

    /// Restore state saved by [`save_state`](Optimizer::save_state).
    ///
    /// Each matrix takes the saved buffer of its name and each other
    /// parameter its saved AdamW moments, as [`AdamW`] does. A buffer of
    /// the wrong shape is an error and nothing is changed.
    fn load_state(
        &mut self,
        ctx: &Arc<WgpuContext>,
        named_params: &HashMap<String, Tensor>,
        state: &OptimizerCheckpoint,
    ) -> Result<OptimizerLoad, String> {
        let OptimizerCheckpoint::Muon(saved) = state else {
            return Err(format!(
                "the saved state is {}'s, and this run uses Muon",
                state.kind()
            ));
        };
        let mut found = Vec::new();
        let mut missing = 0;
        let mut others = HashMap::new();
        for (name, tensor) in named_params {
            if !self
                .matrices
                .contains(&(Arc::as_ptr(&tensor.data) as usize))
            {
                others.insert(name.clone(), tensor.clone());
                continue;
            }
            let Some(buffer) = saved.buffers.get(name) else {
                missing += 1;
                continue;
            };
            let want: usize = tensor.data.shape.iter().product();
            if buffer.shape != tensor.data.shape || buffer.data.len() != want {
                return Err(format!(
                    "saved momentum of {name} has shape {:?} ({} values), the parameter has shape {:?}",
                    buffer.shape,
                    buffer.data.len(),
                    tensor.data.shape
                ));
            }
            found.push((tensor, buffer));
        }
        let unused = saved
            .buffers
            .keys()
            .filter(|name| {
                !named_params
                    .get(*name)
                    .is_some_and(|t| self.matrices.contains(&(Arc::as_ptr(&t.data) as usize)))
            })
            .count();
        let rest = self.adamw.load_state(
            ctx,
            &others,
            &OptimizerCheckpoint::AdamW(saved.adamw.clone()),
        )?;
        self.momentum = saved.momentum;
        let matched = found.len();
        // The two rates are restored together. AdamW takes its rate back only
        // when one of its own parameters matched, and with matrices only none does.
        if matched + rest.matched > 0 {
            self.adamw.lr = saved.adamw.lr;
            self.base_lr = saved.base_lr.unwrap_or(self.own_base_lr);
        }
        self.buffers.clear();
        for (tensor, buffer) in found {
            self.buffers.insert(
                Arc::as_ptr(&tensor.data) as usize,
                UnifiedTensor::new(ctx, &buffer.data, &buffer.shape),
            );
        }
        Ok(OptimizerLoad {
            matched: matched + rest.matched,
            missing: missing + rest.missing,
            unused: unused + rest.unused,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{is_muon_param, muon_scale};

    #[test]
    fn muon_takes_the_hidden_matrices_only() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.3.self_attn.k_proj.weight",
            "model.layers.3.self_attn.v_proj.weight",
            "model.layers.3.self_attn.o_proj.weight",
            "model.layers.11.mlp.gate_proj.weight",
            "model.layers.11.mlp.up_proj.weight",
            "model.layers.11.mlp.down_proj.weight",
            // The GPT-2 MLP and the projections of an LFM2 convolution block.
            "model.layers.0.mlp.c_fc.weight",
            "model.layers.0.mlp.c_proj.weight",
            "model.layers.0.conv.in_proj.weight",
            "model.layers.0.conv.out_proj.weight",
            // The gates of expert MLPs are projections, not router gates.
            "model.layers.0.mlp.experts.3.gate_proj.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            // No model name decides: any other hidden weight is taken too.
            "encoder.blocks.4.ffn.w1.weight",
        ] {
            assert!(is_muon_param(name, &[64, 256]), "{name}");
        }
        // Output heads and router gates say what they are further up than the
        // module that holds the tensor: the heads of `ClassifierHead`, and any
        // head or gate that is built of layers.
        for name in [
            "classifier.heads.5.weight",
            "classifier.dense.weight",
            "score.dense.weight",
            "qa_head.dense.weight",
            "model.layers.0.mlp.expert_gate.proj.weight",
        ] {
            assert!(!is_muon_param(name, &[64, 8]), "{name}");
        }
        for (name, shape) in [
            ("model.embed_tokens.weight", vec![259, 64]),
            ("model.embed_positions.weight", vec![128, 64]),
            ("lm_head.weight", vec![64, 259]),
            ("score.weight", vec![64, 4]),
            ("model.norm.weight", vec![64]),
            ("model.layers.0.input_layernorm.weight", vec![64]),
            ("model.layers.0.post_attention_layernorm.weight", vec![64]),
            ("model.layers.0.self_attn.q_proj.bias", vec![64]),
            ("model.layers.0.self_attn.q_norm.weight", vec![16]),
            ("model.layers.0.self_attn.q_proj.lora_A.weight", vec![64, 8]),
            ("model.layers.0.self_attn.q_proj.lora_B.weight", vec![8, 64]),
            // Router gates and the depthwise filters of a convolution.
            ("model.layers.0.mlp.gate.weight", vec![64, 8]),
            ("model.layers.0.mlp.shared_expert_gate.weight", vec![64, 4]),
            ("model.layers.0.mlp.expert_router.weight", vec![64, 8]),
            ("model.layers.0.conv.conv.weight", vec![64, 3]),
            // A projection name with the wrong rank is not a matrix, and a
            // single row or column is a vector.
            ("model.layers.0.self_attn.q_proj.weight", vec![64]),
            ("model.layers.0.self_attn.q_proj.weight", vec![1, 64]),
            ("model.layers.0.self_attn.q_proj.weight", vec![64, 1]),
        ] {
            assert!(!is_muon_param(name, &shape), "{name}");
        }
    }

    #[test]
    fn the_shape_factor_is_the_one_of_the_reference() {
        // `muon.py` multiplies by sqrt(max(1, out / in)) for a PyTorch weight
        // `[out, in]`; here the stored shape is `[in, out]`.
        for (inputs, outputs, want) in [
            (576, 1536, (1536.0f32 / 576.0).sqrt()),
            (1536, 576, 1.0),
            (64, 64, 1.0),
            (64, 256, 2.0),
        ] {
            assert_eq!(muon_scale(inputs, outputs), want);
        }
    }
}
