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
//! runs in f32 on [`MuonKernels`], which compute the symmetric products of the
//! iteration as such and run the matrices of one shape together. A matrix at
//! least twice as long as it is wide is iterated through the Gram matrix of its
//! shorter side.

use crate::{
    AdamW, AdamWCheckpoint, Optimizer, OptimizerCheckpoint, OptimizerLoad, OptimizerTensorState,
    PendingOptimizerState, Tensor,
};
use ferrotensor_backend::{
    ComputeEngine, DType, Epilogue, MuonKernels, StagingPool, UnifiedTensor, WgpuContext,
    SUM_SQUARES_CHUNK,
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

/// The bytes of scratch the matrices of one shape that iterate together may
/// hold. Their products share a dispatch, so that a GPU has work for all its
/// cores; a matrix that needs more than this on its own iterates alone.
const NS_BATCH_BYTES: usize = 64 << 20;

/// The iterations of each part of a run on the Gram matrix (see
/// [`on_gram`]). The factor a part collects is applied to the matrix, and the
/// next part starts from the result, so the rounding of the first iterations
/// does not grow through all of them.
const GRAM_PARTS: [usize; 2] = [3, NS_STEPS - 3];

/// Whether a matrix of this shape is orthogonalised through the Gram matrix of
/// its shorter side: when its longer side is at least twice the shorter one.
/// Every iteration then stays on the shorter side and the matrix itself is
/// multiplied only once per part, which takes fewer multiply-adds. The saving
/// shrinks as the shape nears a square, so the limit keeps a margin.
fn on_gram(rows: usize, cols: usize) -> bool {
    rows.max(cols) >= 2 * rows.min(cols)
}

/// The matrices of one shape in a step: the shape and their places in it.
type ShapeGroup = ([usize; 2], Vec<usize>);

/// The matrices of each shape, as places in `mats`, in the order the shapes
/// first appear.
fn by_shape(mats: &[(&Tensor, UnifiedTensor)]) -> Result<Vec<ShapeGroup>, String> {
    let mut shapes: Vec<ShapeGroup> = Vec::new();
    for (at, (param, _)) in mats.iter().enumerate() {
        let [rows, cols] = *param.data.shape.as_slice() else {
            return Err(format!(
                "Muon updates 2-D matrices, not shape {:?}",
                param.data.shape
            ));
        };
        match shapes.iter_mut().find(|(shape, _)| *shape == [rows, cols]) {
            Some((_, members)) => members.push(at),
            None => shapes.push(([rows, cols], vec![at])),
        }
    }
    Ok(shapes)
}

/// How many matrices of shape `[rows, cols]` iterate together in `bytes` of
/// scratch: each needs its iterate twice and two products on its shorter side,
/// or five of them when it goes through the Gram matrix.
fn batch_len(rows: usize, cols: usize, bytes: usize) -> usize {
    let side = rows.min(cols);
    let products = if on_gram(rows, cols) { 5 } else { 2 };
    let each = 4 * (2 * rows * cols + products * side * side);
    (bytes / each.max(1)).max(1)
}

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

/// Buffers for the Newton-Schulz iteration on a stack of `count` matrices of
/// one shape, drawn from the buffer pool and returned to it when dropped.
struct Scratch {
    /// The matrices, each divided by its norm, `[count, rows, cols]`.
    x: UnifiedTensor,
    /// The iterate after one step; the other copy is `x`.
    next: UnifiedTensor,
    /// `X X^T` (or `X^T X`), on the shorter side.
    gram: UnifiedTensor,
    /// `b * A + c * A A`.
    poly: UnifiedTensor,
    /// For a shape that goes through the Gram matrix: the product `P A`, the
    /// factor the iterations collect and its next value.
    factor: Option<[UnifiedTensor; 3]>,
}

impl Scratch {
    fn new(ctx: &WgpuContext, count: usize, rows: usize, cols: usize) -> Self {
        let side = rows.min(cols);
        Self {
            x: UnifiedTensor::empty(ctx, &[count, rows, cols]),
            next: UnifiedTensor::empty(ctx, &[count, rows, cols]),
            gram: UnifiedTensor::empty(ctx, &[count, side, side]),
            poly: UnifiedTensor::empty(ctx, &[count, side, side]),
            factor: on_gram(rows, cols)
                .then(|| [(); 3].map(|()| UnifiedTensor::empty(ctx, &[count, side, side]))),
        }
    }
}

/// The compiled kernels in `slot`, compiled now if it is empty.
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
    /// Whether the update looks ahead along the momentum (Nesterov), as the
    /// reference does.
    pub nesterov: bool,
    /// Learning rate of the hidden matrices before the schedule.
    muon_lr: f32,
    /// Weight decay of the matrices when it is not that of the AdamW.
    muon_weight_decay: Option<f32>,
    /// The AdamW rate given to [`new`](Self::new), on which the schedule of
    /// [`set_lr`](Optimizer::set_lr) is built.
    own_base_lr: f32,
    /// The rate the AdamW rate in force is read against: `own_base_lr`, or
    /// that of a loaded state until the schedule sets a rate.
    base_lr: f32,
    /// Addresses of the data of the tensors Muon updates.
    matrices: HashSet<usize>,
    buffers: HashMap<usize, UnifiedTensor>,
    /// The scratch that the matrices of one shape iterating together may
    /// hold.
    batch_bytes: usize,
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
            nesterov: true,
            muon_lr: MUON_LR,
            muon_weight_decay: None,
            own_base_lr: lr,
            base_lr: lr,
            matrices,
            buffers: HashMap::new(),
            batch_bytes: NS_BATCH_BYTES,
            kernels: None,
        }
    }

    /// The scratch in bytes that the matrices of one shape iterating together
    /// may hold, 64 MiB by default. The result of a step does not depend on
    /// it. For tests and measurements.
    #[doc(hidden)]
    pub fn set_batch_bytes(&mut self, bytes: usize) {
        self.batch_bytes = bytes;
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

    /// Sets the decoupled weight decay of both optimizers; the matrices keep
    /// the one given to [`set_muon_weight_decay`](Self::set_muon_weight_decay).
    // The matrices that Muon updates decay; AdamW decays only the other parameters of two or more
    // dimensions (the embedding, the output head), not norm gains.
    pub fn set_weight_decay(&mut self, weight_decay: f32) {
        self.adamw.weight_decay = weight_decay;
    }

    /// Sets the decoupled weight decay of the hidden matrices alone.
    pub fn set_muon_weight_decay(&mut self, weight_decay: f32) {
        self.muon_weight_decay = Some(weight_decay);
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
    /// Muon's kernels.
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
        let kernels = compiled(&mut self.kernels, &engine, ctx)?;
        let scratch = Scratch::new(ctx, 1, rows, cols);
        kernels.normalize_into(&engine, ctx, update, &scratch.x, 0, NS_EPS)?;
        let done = newton_schulz(kernels, &engine, ctx, &scratch)?;
        let result = UnifiedTensor::empty(ctx, &update.shape);
        engine.copy_tensor(ctx, &done.reshaped(&update.shape), &result, 0);
        Ok(result)
    }

    /// One step: Muon on the matrices that hold a gradient and AdamW on the
    /// other parameters that do. The gradients of the matrices are
    /// overwritten with `u`, the update before the division by its norm.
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
                if grad.shape != param.data.shape {
                    return Err(format!(
                        "a gradient of shape {:?} is on a matrix of shape {:?}",
                        grad.shape, param.data.shape
                    ));
                }
                mats.push((param, grad));
            } else {
                others.push(param.clone());
            }
        }
        let shapes = by_shape(&mats)?;
        // The rate and the device's limits are checked and the kernels are
        // compiled before anything changes, so that a refused step leaves
        // every parameter as it was.
        if let Some((first, _)) = mats.first() {
            let has_share = self.base_lr > 0.0 && self.base_lr.is_finite();
            if !has_share {
                return Err(format!(
                    "the matrices follow the schedule as a share of the learning rate \
                     Muon was made with, which is {} and not above 0",
                    self.base_lr
                ));
            }
            let limits = first.ctx.device.limits();
            for (shape, members) in &shapes {
                MuonKernels::check_limits(&limits, *shape, members.len())
                    .map_err(|refused| refused.to_string())?;
            }
            compiled(&mut self.kernels, &self.adamw.engine, &first.ctx)?;
        }
        // Nothing in a step is read back, so no pass of it has to wait for
        // another: the whole step goes to the device in one submission, or
        // with the caller's hold if there is one. Kernel timing has too few
        // timestamp slots for that and submits as the recording fills.
        let ctx = mats.first().map(|(param, _)| Arc::clone(&param.ctx));
        let held = ctx
            .as_ref()
            .filter(|ctx| ctx.kernel_timing_mode().is_none())
            .and_then(|ctx| ctx.hold().ok());
        if !others.is_empty() {
            self.adamw.try_step(&others)?;
        }
        self.muon_step(&mats, shapes)?;
        if let (Some(held), Some(ctx)) = (held, &ctx) {
            drop(held);
            ctx.flush();
        }
        Ok(())
    }

    /// The Muon update of `mats`, each a matrix with its gradient, grouped
    /// [`by_shape`]. The norms of the updates of one shape are finished in one
    /// dispatch, and their matrices go through the iteration together, up to
    /// [`batch_len`] at a time.
    fn muon_step(
        &mut self,
        mats: &[(&Tensor, UnifiedTensor)],
        shapes: Vec<ShapeGroup>,
    ) -> Result<(), String> {
        let Some((first, _)) = mats.first() else {
            return Ok(());
        };
        let ctx = Arc::clone(&first.ctx);
        let engine = Arc::clone(&self.adamw.engine);
        let (mu, nesterov) = (self.momentum, self.nesterov);
        // The schedule's factor is the AdamW rate over the rate it started at,
        // which `apply_step` has checked.
        let rate = self.muon_lr * (self.adamw.lr / self.base_lr);
        let weight_decay = self.muon_weight_decay.unwrap_or(self.adamw.weight_decay);
        let keep = if weight_decay > 0.0 {
            1.0 - rate * weight_decay
        } else {
            1.0
        };
        let kernels = compiled(&mut self.kernels, &engine, &ctx)?;
        // The chunk sums of the updates of one shape, matrix after matrix, and
        // their inverse norms, in two buffers that every shape uses again.
        let partials_len = shapes.iter().map(|([rows, cols], members)| {
            members.len() * (rows * cols).div_ceil(SUM_SQUARES_CHUNK)
        });
        let partials = UnifiedTensor::empty(&ctx, &[partials_len.max().unwrap_or(0)]);
        let inverses_len = shapes.iter().map(|(_, members)| members.len());
        let inverses = UnifiedTensor::empty(&ctx, &[inverses_len.max().unwrap_or(0)]);
        for ([rows, cols], members) in shapes {
            let elements = rows * cols;
            let chunks = elements.div_ceil(SUM_SQUARES_CHUNK);
            let step = rate * muon_scale(rows, cols);
            for (matrix, &at) in members.iter().enumerate() {
                let (param, grad) = &mats[at];
                let buffer = self
                    .buffers
                    .entry(Arc::as_ptr(&param.data) as usize)
                    .or_insert_with(|| UnifiedTensor::zeros_on_gpu(&param.ctx, &param.data.shape));
                // m = mu * m + g, then u = g + mu * m (u = m without
                // Nesterov), written over the gradient, and the chunk sums
                // of u * u into the matrix's row of `partials`.
                let row = matrix * chunks;
                kernels.momentum(&engine, &ctx, buffer, grad, mu, nesterov, &partials, row)?;
            }
            let count = members.len();
            kernels.finish_norms(&engine, &ctx, &partials, &inverses, chunks, count, NS_EPS)?;
            let together = batch_len(rows, cols, self.batch_bytes);
            for (nth, batch) in members.chunks(together).enumerate() {
                let scratch = Scratch::new(&ctx, batch.len(), rows, cols);
                for (slot, &at) in batch.iter().enumerate() {
                    let (_, grad) = &mats[at];
                    let matrix = nth * together + slot;
                    let first = slot * elements;
                    kernels
                        .scale_into(&engine, &ctx, grad, &inverses, matrix, &scratch.x, first)?;
                }
                let done = newton_schulz(kernels, &engine, &ctx, &scratch)?;
                for (slot, &at) in batch.iter().enumerate() {
                    let (param, _) = &mats[at];
                    let first = slot * elements;
                    let ep = Epilogue {
                        alpha: -step,
                        beta: keep,
                    };
                    kernels.update(&engine, &ctx, &param.data, done, first, ep)?;
                }
            }
        }
        Ok(())
    }
}

/// Runs the Newton-Schulz iterations on the matrices of `scratch.x`, each
/// divided by its norm, and returns the buffer that holds the results: `x` or
/// the other copy. `x` is overwritten.
///
/// Per step, with `A = X X^T`: `B = b A + c A A` and `X = a X + B X`. A tall
/// matrix takes `A = X^T X` and `X = a X + X B`, which is the same iteration
/// on the transpose (`B` is symmetric), so no transpose is ever written.
/// `A` and `A A` are symmetric and only their lower tiles are computed.
/// Matrices of a shape [`on_gram`] picks go through
/// [`newton_schulz_on_gram`] instead.
fn newton_schulz<'a>(
    kernels: &MuonKernels,
    engine: &ComputeEngine,
    ctx: &WgpuContext,
    scratch: &'a Scratch,
) -> Result<&'a UnifiedTensor, String> {
    if let Some(factor) = &scratch.factor {
        return newton_schulz_on_gram(kernels, engine, ctx, scratch, factor);
    }
    let (a, b, c) = NS_COEFFS;
    let (mut cur, mut other) = (&scratch.x, &scratch.next);
    for _ in 0..NS_STEPS {
        kernels.gram(engine, ctx, cur, &scratch.gram)?;
        let poly = Epilogue { alpha: c, beta: b };
        kernels.square(engine, ctx, &scratch.gram, &scratch.poly, poly, 0.0)?;
        let ep = Epilogue {
            alpha: 1.0,
            beta: a,
        };
        kernels.apply(engine, ctx, &scratch.poly, cur, other, ep)?;
        std::mem::swap(&mut cur, &mut other);
    }
    Ok(cur)
}

/// The same iterations without the matrix in them. Each step multiplies `X`
/// by `P = a I + B` from the left, so `A = X X^T` becomes `P A P` and the
/// product `Q` of the factors becomes `P Q`. All of them are polynomials of
/// the first `A`: they are symmetric and commute, so every product here has
/// the shorter side of the matrix and only its lower tiles are computed. After
/// the steps of a part of [`GRAM_PARTS`], `X = Q X`. A tall matrix takes
/// `A = X^T X` and `X = X Q`.
fn newton_schulz_on_gram<'a>(
    kernels: &MuonKernels,
    engine: &ComputeEngine,
    ctx: &WgpuContext,
    scratch: &'a Scratch,
    factor: &[UnifiedTensor; 3],
) -> Result<&'a UnifiedTensor, String> {
    let (a, b, c) = NS_COEFFS;
    let [product, first_q, first_next_q] = factor;
    let (gram, poly) = (&scratch.gram, &scratch.poly);
    let (mut cur, mut other) = (&scratch.x, &scratch.next);
    // `a * right + poly @ right`, which is `P @ right`.
    let by_p = Epilogue {
        alpha: 1.0,
        beta: a,
    };
    for steps in GRAM_PARTS {
        let (mut q, mut next_q) = (first_q, first_next_q);
        kernels.gram(engine, ctx, cur, gram)?;
        // The first factor is the whole of `P = a I + b A + c A A`.
        let in_full = Epilogue { alpha: c, beta: b };
        kernels.square(engine, ctx, gram, q, in_full, a)?;
        for step in 1..steps {
            // `A = P A P` with the `P` of the step before.
            if step == 1 {
                kernels.apply_commuting(engine, ctx, q, gram, product, Epilogue::STORE)?;
                kernels.apply_commuting(engine, ctx, q, product, gram, Epilogue::STORE)?;
            } else {
                kernels.apply_commuting(engine, ctx, poly, gram, product, by_p)?;
                kernels.apply_commuting(engine, ctx, poly, product, gram, by_p)?;
            }
            kernels.square(engine, ctx, gram, poly, in_full, 0.0)?;
            kernels.apply_commuting(engine, ctx, poly, q, next_q, by_p)?;
            std::mem::swap(&mut q, &mut next_q);
        }
        kernels.apply(engine, ctx, q, cur, other, Epilogue::STORE)?;
        std::mem::swap(&mut cur, &mut other);
    }
    Ok(cur)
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
        let base_lr = Some(self.base_lr);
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
                base_lr,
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
    use super::{batch_len, is_muon_param, muon_scale, on_gram, GRAM_PARTS};
    use super::{NS_BATCH_BYTES, NS_STEPS};

    #[test]
    fn only_a_matrix_twice_as_long_as_it_is_wide_goes_through_the_gram_matrix() {
        for (rows, cols, through) in [
            (576, 576, false),
            (576, 1151, false),
            (576, 1152, true),
            (1152, 576, true),
            (576, 192, true),
            (576, 1536, true),
            (1536, 576, true),
            (1, 1, false),
            (1, 2, true),
        ] {
            assert_eq!(on_gram(rows, cols), through, "{rows} x {cols}");
        }
        assert_eq!(GRAM_PARTS.iter().sum::<usize>(), NS_STEPS);
        assert!(GRAM_PARTS.iter().all(|&steps| steps > 0));
    }

    #[test]
    fn a_batch_holds_at_most_its_bytes_and_at_least_one_matrix() {
        for (rows, cols) in [(576, 576), (576, 192), (576, 1536), (8, 8192), (1, 1)] {
            let side: usize = rows.min(cols);
            let products = if rows.max(cols) >= 2 * side { 5 } else { 2 };
            let each = 4 * (2 * rows * cols + products * side * side);
            let len = batch_len(rows, cols, NS_BATCH_BYTES);
            assert!(len * each <= NS_BATCH_BYTES, "{rows} x {cols}");
            assert!((len + 1) * each > NS_BATCH_BYTES, "{rows} x {cols}");
        }
        assert_eq!(batch_len(8192, 8192, NS_BATCH_BYTES), 1);
        assert_eq!(batch_len(4, 4, 0), 1);
    }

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
