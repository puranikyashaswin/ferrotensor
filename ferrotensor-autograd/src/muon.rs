//! The Muon optimizer for the 2-D hidden weights of a transformer, with AdamW
//! for every other parameter.
//!
//! Muon (Keller Jordan, "Muon: An optimizer for hidden layers in neural
//! networks", 2024) keeps one momentum buffer per matrix, forms the Nesterov
//! update `u = g + mu * m`, and replaces `u` by an approximation of its
//! nearest orthogonal matrix with five Newton-Schulz iterations before the
//! step. The step is scaled by `0.2 * sqrt(max(rows, cols))` as in "Muon is
//! Scalable for LLM Training" (Moonshot AI, arXiv 2502.16982), which gives
//! the update the root-mean-square size an AdamW update has, whatever the
//! shape, so one learning rate and one weight decay serve both optimizers.
//! The iteration runs on the GPU in f32 with the engine's matmul kernels.

use crate::{
    AdamW, AdamWCheckpoint, Optimizer, OptimizerCheckpoint, OptimizerLoad, OptimizerTensorState,
    PendingOptimizerState, Tensor,
};
use ferrotensor_backend::{
    ComputeEngine, DType, Epilogue, StagingPool, UnifiedTensor, WgpuContext, SUM_SQUARES_CHUNK,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Decay of the momentum buffers of the hidden matrices.
pub const MUON_MOMENTUM: f32 = 0.95;

/// Newton-Schulz iterations per step.
const NS_STEPS: usize = 5;

/// The quintic `a*x + b*x^3 + c*x^5` of the iteration, as tuned by Keller
/// Jordan so that singular values of 0.003 and more end near 1 after five
/// steps (between about 0.68 and 1.16).
const NS_COEFFS: (f32, f32, f32) = (3.4445, -4.775, 2.0315);

/// Added to the Frobenius norm before the update is divided by it.
const NS_EPS: f64 = 1e-7;

/// The root-mean-square size of an AdamW update, which Muon matches.
const UPDATE_RMS: f32 = 0.2;

/// Whether Muon updates the parameter `name` of shape `shape`: a 2-D
/// projection weight of a decoder block (`model.layers.N.….*_proj.weight`).
/// Embeddings, the output head, norm scales, biases and LoRA tensors stay
/// with AdamW.
pub fn is_muon_param(name: &str, shape: &[usize]) -> bool {
    shape.len() == 2 && name.starts_with("model.layers.") && name.ends_with("_proj.weight")
}

/// The factor on the orthogonalised update of a `rows` x `cols` matrix:
/// `0.2 * sqrt(max(rows, cols))`. It does not depend on which side is the
/// input, so it holds for weights stored as `[in, out]` or as `[out, in]`.
pub fn muon_scale(rows: usize, cols: usize) -> f32 {
    UPDATE_RMS * (rows.max(cols) as f32).sqrt()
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
}

/// Buffers for the Newton-Schulz iteration on matrices of one shape.
struct Scratch {
    /// Whether the matrices have more rows than columns, so that the Gram
    /// matrix is taken on the column side.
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

/// Muon on the hidden projection matrices and AdamW on everything else.
pub struct Muon {
    adamw: AdamW,
    /// Decay of the momentum buffers.
    pub momentum: f32,
    /// Addresses of the data of the tensors Muon updates.
    matrices: HashSet<usize>,
    buffers: HashMap<usize, UnifiedTensor>,
    scratch: HashMap<(usize, usize), Scratch>,
}

impl Muon {
    /// Muon for the parameters of `params` that [`is_muon_param`] selects,
    /// and AdamW (betas 0.9 and 0.999, weight decay 0.01) for the others.
    pub fn new(engine: Arc<ComputeEngine>, lr: f32, params: &HashMap<String, Tensor>) -> Self {
        let matrices = params
            .iter()
            .filter(|(name, tensor)| is_muon_param(name, &tensor.data.shape))
            .map(|(_, tensor)| Arc::as_ptr(&tensor.data) as usize)
            .collect();
        Self {
            adamw: AdamW::new(engine, lr),
            momentum: MUON_MOMENTUM,
            matrices,
            buffers: HashMap::new(),
            scratch: HashMap::new(),
        }
    }

    /// How many parameters Muon updates.
    pub fn matrix_count(&self) -> usize {
        self.matrices.len()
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
    /// When `update` is not a non-empty 2-D f32 tensor, or the norm cannot
    /// be read back from the device.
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
        let norms = frobenius_norms(&engine, ctx, &[&work])?;
        let norm = norms.first().copied().unwrap_or(0.0);
        engine.gradient_scale(ctx, &work, (1.0 / (norm + NS_EPS)) as f32);
        let scratch = self
            .scratch
            .entry((rows, cols))
            .or_insert_with(|| Scratch::new(ctx, rows, cols));
        let done = newton_schulz(&engine, ctx, &work, scratch);
        let result = UnifiedTensor::empty(ctx, &update.shape);
        engine.copy_tensor(ctx, done, &result, 0);
        Ok(result)
    }

    /// One step: Muon on the matrices that hold a gradient, then AdamW on
    /// the other parameters that do. The gradients of the matrices are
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
        self.muon_step(&mats)?;
        if !others.is_empty() {
            self.adamw.step(&others);
        }
        Ok(())
    }

    /// The Muon update of `mats`, each a matrix with its gradient.
    fn muon_step(&mut self, mats: &[(&Tensor, UnifiedTensor)]) -> Result<(), String> {
        let Some((first, _)) = mats.first() else {
            return Ok(());
        };
        let ctx = Arc::clone(&first.ctx);
        let engine = Arc::clone(&self.adamw.engine);
        let mu = self.momentum;
        // m = mu * m + g, then u = g + mu * m, written over the gradient:
        // `sgd_update` is `x -= rate * y`.
        for (param, grad) in mats {
            let key = Arc::as_ptr(&param.data) as usize;
            let buffer = self
                .buffers
                .entry(key)
                .or_insert_with(|| UnifiedTensor::zeros(&param.ctx, &param.data.shape));
            engine.gradient_scale(&ctx, buffer, mu);
            engine.sgd_update(&ctx, buffer, grad, -1.0);
            engine.sgd_update(&ctx, grad, buffer, -mu);
        }
        let updates: Vec<&UnifiedTensor> = mats.iter().map(|(_, grad)| grad).collect();
        let norms = frobenius_norms(&engine, &ctx, &updates)?;
        let lr = self.adamw.lr;
        let decay = 1.0 - lr * self.adamw.weight_decay;
        for ((param, grad), norm) in mats.iter().zip(norms) {
            let [rows, cols] = *param.data.shape.as_slice() else {
                return Err(format!(
                    "Muon updates 2-D matrices, not shape {:?}",
                    param.data.shape
                ));
            };
            engine.gradient_scale(&ctx, grad, (1.0 / (norm + NS_EPS)) as f32);
            let scratch = self
                .scratch
                .entry((rows, cols))
                .or_insert_with(|| Scratch::new(&ctx, rows, cols));
            let orthogonal = newton_schulz(&engine, &ctx, grad, scratch);
            if self.adamw.weight_decay > 0.0 {
                engine.gradient_scale(&ctx, &param.data, decay);
            }
            engine.sgd_update(&ctx, &param.data, orthogonal, lr * muon_scale(rows, cols));
        }
        Ok(())
    }
}

/// The Frobenius norm of each of `tensors`: the squares are summed on the
/// GPU in chunks, and one readback serves all of them.
fn frobenius_norms(
    engine: &ComputeEngine,
    ctx: &WgpuContext,
    tensors: &[&UnifiedTensor],
) -> Result<Vec<f64>, String> {
    let counts: Vec<usize> = tensors
        .iter()
        .map(|t| {
            t.shape
                .iter()
                .product::<usize>()
                .div_ceil(SUM_SQUARES_CHUNK)
        })
        .collect();
    let total: usize = counts.iter().sum();
    if total == 0 {
        return Ok(vec![0.0; tensors.len()]);
    }
    let partials = UnifiedTensor::empty(ctx, &[total]);
    let mut offset = 0;
    for tensor in tensors {
        offset += engine.sum_squares_partial(ctx, tensor, &partials, offset);
    }
    let sums = pollster::block_on(partials.to_vec(ctx))
        .map_err(|e| format!("reading the update norms failed: {e}"))?;
    let mut norms = Vec::with_capacity(counts.len());
    let mut start = 0;
    for count in counts {
        let chunk = sums
            .get(start..start + count)
            .ok_or("the update norms came back short")?;
        norms.push(chunk.iter().map(|&x| f64::from(x)).sum::<f64>().sqrt());
        start += count;
    }
    Ok(norms)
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
        let pending = self.start_save_state(ctx, named_params, None)?;
        Some(
            pending
                .finish(ctx)
                .expect("GPU device lost during readback"),
        )
    }

    fn start_save_state(
        &self,
        ctx: &Arc<WgpuContext>,
        named_params: &HashMap<String, Tensor>,
        pool: Option<&StagingPool>,
    ) -> Option<PendingOptimizerState> {
        // The momentum buffers follow the AdamW moments in one readback.
        let mut parts = Vec::new();
        let adamw = self.adamw.state_parts(named_params, &mut parts);
        let moments = parts.len();
        let mut entries: Vec<(String, Vec<usize>)> = Vec::new();
        for (name, tensor) in named_params {
            let key = Arc::as_ptr(&tensor.data) as usize;
            if let Some(buffer) = self.buffers.get(&key) {
                parts.push((buffer, 0..(buffer.size_in_bytes() / 4) as usize));
                entries.push((name.clone(), buffer.shape.clone()));
            }
        }
        let copies = UnifiedTensor::start_readback_parts(ctx, &parts, pool);
        let momentum = self.momentum;
        Some(PendingOptimizerState::new(copies, move |mut values| {
            let buffers = entries
                .into_iter()
                .zip(values.split_off(moments))
                .map(|((name, shape), data)| (name, OptimizerTensorState { shape, data }))
                .collect();
            OptimizerCheckpoint::Muon(MuonCheckpoint {
                momentum,
                buffers,
                adamw: adamw(values),
            })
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
        self.buffers.clear();
        let matched = found.len();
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
    fn muon_takes_the_projection_matrices_of_the_blocks_only() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.3.self_attn.k_proj.weight",
            "model.layers.3.self_attn.v_proj.weight",
            "model.layers.3.self_attn.o_proj.weight",
            "model.layers.11.mlp.gate_proj.weight",
            "model.layers.11.mlp.up_proj.weight",
            "model.layers.11.mlp.down_proj.weight",
        ] {
            assert!(is_muon_param(name, &[64, 256]), "{name}");
        }
        for (name, shape) in [
            ("model.embed_tokens.weight", vec![259, 64]),
            ("lm_head.weight", vec![259, 64]),
            ("model.norm.weight", vec![64]),
            ("model.layers.0.input_layernorm.weight", vec![64]),
            ("model.layers.0.post_attention_layernorm.weight", vec![64]),
            ("model.layers.0.self_attn.q_proj.bias", vec![64]),
            ("model.layers.0.self_attn.q_norm.weight", vec![16]),
            ("model.layers.0.self_attn.q_proj.lora_A.weight", vec![64, 8]),
            ("model.layers.0.conv.conv.weight", vec![64, 3]),
            // A projection name with the wrong rank is not a matrix.
            ("model.layers.0.self_attn.q_proj.weight", vec![64]),
        ] {
            assert!(!is_muon_param(name, &shape), "{name}");
        }
    }

    #[test]
    fn the_scale_matches_the_adamw_update_size_and_ignores_the_orientation() {
        // An update of singular values 1 has RMS 1 / sqrt(max(rows, cols));
        // the scale turns that into 0.2.
        for (rows, cols) in [(576usize, 1536usize), (1536, 576), (64, 64), (64, 256)] {
            let rms = 1.0 / (rows.max(cols) as f32).sqrt();
            assert!((muon_scale(rows, cols) * rms - 0.2).abs() < 1e-6);
            assert_eq!(muon_scale(rows, cols), muon_scale(cols, rows));
        }
    }
}
