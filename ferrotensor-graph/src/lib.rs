//! Model building blocks on top of `ferrotensor-autograd`: linear layers with
//! LoRA, RMSNorm, RoPE grouped-query attention, SwiGLU MLPs, Llama and LFM2
//! decoders, a sequence [`classifier`] head, and the fused attention layers in
//! [`flash_attention`].

use crate::family::Act;
use ferrotensor_autograd::{adapters_enabled, AutogradNode, Tensor};
use ferrotensor_backend::{ComputeEngine, DType, Epilogue, RopeFreqs, UnifiedTensor, WgpuContext};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

pub mod classifier;
pub mod dropout;
pub mod family;
pub mod flash_attention;
pub mod fused;
pub mod fused_decode;
/// LFM2 (Liquid foundation model) blocks.
pub mod lfm;
pub mod model_builder;
pub mod muse;
pub mod muse_draft;
pub mod paged;
pub mod qwen35;
/// Qwen4 layers: Gated DeltaNet, hyper-connections and the n-gram embedding.
pub mod qwen4;
/// Host-side RoPE frequency tables.
pub mod rope;

pub use classifier::{mean_pool_matrix, ClassifierHead};
pub use flash_attention::{
    AttentionMask, FlashAttention, FlashAttentionGrads, GroupedQueryAttention,
    KVCache as FlashKVCache, MultiQueryAttention, SlidingWindowAttention,
};
pub use fused::{
    FuseChoice, FuseKind, FuseShape, FuseSwitch, FusedMode, FusedSlot, FUSE_GATEUP_ENV,
    FUSE_QKV_ENV,
};
pub use lfm::Lfm2Model;

// --- LoRA Adapter ---
/// Low-rank adapter added to a [`Linear`]: `x @ a @ b * alpha / rank`.
#[derive(Debug, Clone)]
pub struct LoRAAdapter {
    /// Down projection `[in, rank]`.
    pub a: Tensor, // [In, Rank]
    /// Up projection `[rank, out]` (zero-initialised, so training starts
    /// from the base model).
    pub b: Tensor, // [Rank, Out]
    /// Scale numerator; the update is scaled by `alpha / rank`.
    pub alpha: f32,
    /// Adapter rank.
    pub rank: usize,
}

impl LoRAAdapter {
    /// An adapter for an `in_dim -> out_dim` projection. `a` is drawn
    /// uniformly from `±1/sqrt(in_dim)` (Kaiming-uniform, as in PEFT) with a
    /// deterministic generator seeded from the shape, and `b` is zero.
    ///
    /// A constant `a` would make every rank component identical, so the
    /// adapter could never learn more than a rank-1 update.
    pub fn new(
        ctx: Arc<WgpuContext>,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
    ) -> Self {
        Self::new_seeded(ctx, in_dim, out_dim, rank, alpha, 0)
    }

    /// [`new`](Self::new) with an extra `seed`, so adapters of equal shape
    /// (e.g. every layer's `q_proj`) start from different matrices.
    pub fn new_seeded(
        ctx: Arc<WgpuContext>,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        alpha: f32,
        seed: u64,
    ) -> Self {
        let bound = 1.0 / (in_dim.max(1) as f32).sqrt();
        let mut state = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((in_dim as u64) << 32 | (out_dim as u64) << 8 | rank as u64)
            | 1;
        let a_data: Vec<f32> = (0..in_dim * rank)
            .map(|_| {
                // xorshift64*
                state ^= state >> 12;
                state ^= state << 25;
                state ^= state >> 27;
                let bits = state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
                let unit = bits as f32 / (1u64 << 24) as f32;
                (unit * 2.0 - 1.0) * bound
            })
            .collect();
        Self {
            a: Tensor::new(
                ctx.clone(),
                UnifiedTensor::new(&ctx, &a_data, &[in_dim, rank]),
            ),
            b: Tensor::new(ctx.clone(), UnifiedTensor::zeros(&ctx, &[rank, out_dim])),
            alpha,
            rank,
        }
    }

    /// The adapter tensors `[a, b]`.
    pub fn params(&self) -> Vec<Tensor> {
        vec![self.a.clone(), self.b.clone()]
    }
}

/// Linear layer `y = x @ weight + bias` with an optional bias and LoRA adapter.
#[derive(Debug, Clone)]
pub struct Linear {
    /// Weight `[in, out]` (already transposed from the PyTorch `[out, in]`).
    pub weight: Tensor,
    /// Optional bias `[out]` (Qwen2 query, key and value projections).
    pub bias: Option<Tensor>,
    /// Optional low-rank adapter added to the output.
    pub lora: Option<LoRAAdapter>,
    /// An f16 copy of `weight` for mixed-precision training, given by
    /// [`Lfm2Model::enable_half_weights`](crate::lfm::Lfm2Model::enable_half_weights)
    /// and rewritten in place by `refresh_half_weights`. Forward and the
    /// input gradient read it; `weight` stays the f32 master that the
    /// optimizer updates. Clones of the layer share its buffer.
    pub half: Option<UnifiedTensor>,
    /// Whether `weight` is stored `[out, in]`, as the embedding table a tied
    /// `lm_head` reads, instead of `[in, out]`. Only [`Linear::tied`] and
    /// [`Linear::shared`] set it. Read the sizes through
    /// [`in_features`](Self::in_features) and
    /// [`out_features`](Self::out_features), which know the layout.
    pub transposed: bool,
}

impl Linear {
    fn project_2d(&self, engine: &ComputeEngine, x: &Tensor) -> Tensor {
        // Inside `without_adapters` the layer is its base weight alone.
        let adapter = self.lora.as_ref().filter(|_| adapters_enabled());
        let mut out = match adapter {
            Some(lora) => {
                // The scale goes on (x @ A), which is [rows, rank]. A scale
                // within an epsilon of 1 is taken as exactly 1.
                let mut scale = lora.alpha / lora.rank as f32;
                if (scale - 1.0).abs() <= f32::EPSILON {
                    scale = 1.0;
                }
                Tensor::lora_matmul(x, &self.weight, (&lora.a, &lora.b), scale, engine)
            }
            // The head of a tied model reads the embedding table as it is
            // stored. Only a table that trains gets an f16 copy.
            None if self.transposed => match &self.half {
                Some(half) => matmul_bt_half(x, &self.weight, half, engine),
                None => Tensor::matmul_bt(x, &self.weight, engine),
            },
            None => match &self.half {
                Some(half) => Tensor::matmul_half(x, &self.weight, half, engine),
                None => Tensor::matmul(x, &self.weight, engine),
            },
        };

        if let Some(bias) = &self.bias {
            // The autograd ops have no broadcasting add: `ones[rows, 1] @
            // bias[1, out]` repeats the bias on every row exactly, and its
            // backward sums the output gradient over rows into the bias.
            let rows = x.data.shape[0];
            let ones = Tensor::frozen(
                x.ctx.clone(),
                UnifiedTensor::new(&x.ctx, &vec![1.0; rows], &[rows, 1]),
            );
            let bias_row = Tensor::reshape(bias, &[1, bias.data.shape[0]]);
            out = Tensor::add(&out, &Tensor::matmul(&ones, &bias_row, engine), engine);
        }

        out
    }

    /// Whether [`accumulate_decode`](Self::accumulate_decode) gives this layer's
    /// output: an f32 or f16 weight, no bias and no f16 training copy, and an
    /// f32 adapter when one is applied (see [`without_adapters`](ferrotensor_autograd::without_adapters)).
    pub(crate) fn can_accumulate(&self) -> bool {
        let adapter_fits = self
            .lora
            .as_ref()
            .filter(|_| adapters_enabled())
            .is_none_or(|lora| {
                lora.rank > 0
                    && lora.a.data.dtype == DType::FP32
                    && lora.b.data.dtype == DType::FP32
            });
        // The decode kernels read a `[in, out]` weight.
        !self.transposed
            && self.bias.is_none()
            && self.half.is_none()
            && matches!(self.weight.data.dtype, DType::FP32 | DType::FP16)
            && adapter_fits
    }

    /// Adds the output of this layer for the one row `x` (`[1, .., in]`) to
    /// `out` (`[1, .., out]`) in place, with no tensor of the projection and no
    /// gradient: the matrix-vector product accumulates into `out`, and the
    /// adapter's delta follows into the same buffer. `out` must not be a buffer
    /// that `x` was computed from or still reads, and the layer must pass
    /// [`can_accumulate`](Self::can_accumulate).
    ///
    /// The base product is added to `out` as [`Tensor::add`] would add the
    /// separate product, bit for bit. With an adapter the order is
    /// `(out + x @ W) + delta` where the layer alone gives `out + (x @ W +
    /// delta)`, so the two can differ by one f32 rounding.
    pub(crate) fn accumulate_decode(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        out: &UnifiedTensor,
    ) {
        let ctx = &x.ctx;
        let inputs = x.data.shape.last().copied().unwrap_or(0);
        let outputs = self.out_features();
        let x2 = x.data.reshaped(&[1, inputs]);
        let out2 = out.reshaped(&[1, outputs]);
        engine.matmul_into(ctx, &x2, &self.weight.data, &out2, Epilogue::ACCUMULATE);
        if let Some(lora) = self.lora.as_ref().filter(|_| adapters_enabled()) {
            let xa = UnifiedTensor::empty(ctx, &[1, lora.rank]);
            let scale = fused_decode::lora_scale(lora.alpha, lora.rank);
            engine.matmul_into(ctx, &x2, &lora.a.data, &xa, Epilogue::scaled(scale));
            engine.matmul_into(ctx, &xa, &lora.b.data, &out2, Epilogue::ACCUMULATE);
        }
    }

    /// A layer without bias or LoRA.
    pub fn new(weight: Tensor) -> Self {
        Self {
            weight,
            bias: None,
            lora: None,
            half: None,
            transposed: false,
        }
    }

    /// The head of a tied model: a layer that reads the frozen f16 embedding
    /// `table` (`[vocab, hidden]`) as its `[out, in]` weight, so the model
    /// keeps one copy of it.
    ///
    /// Returns `None` unless `table` is a 2-D f16 tensor that needs no
    /// gradient; any other head keeps a `[in, out]` copy of its own.
    #[expect(
        clippy::arc_with_non_send_sync,
        reason = "tensors are single-threaded handles (the autograd crate allows the same)"
    )]
    pub fn tied(table: &Tensor) -> Option<Self> {
        if table.data.dtype != DType::FP16 || table.requires_grad || table.data.shape.len() != 2 {
            return None;
        }
        // A new leaf over the same buffer: it has a gradient slot of its own,
        // and `requires_grad` does not follow the table when that trains.
        let weight = Tensor {
            data: Arc::clone(&table.data),
            grad: Arc::new(RefCell::new(None)),
            ctx: table.ctx.clone(),
            creator: None,
            requires_grad: false,
        };
        Some(Self {
            transposed: true,
            ..Self::new(weight)
        })
    }

    /// A head that trains as one tensor with the embedding `table`
    /// (`[vocab, hidden]`, f32): `weight` is a clone of it, so the lookup and
    /// the head add into one gradient slot and one optimizer step moves both.
    /// The layer lists no parameter of its own, because the table's owner
    /// lists it. Whoever changes `requires_grad` of the table has to change
    /// it on `weight` too.
    ///
    /// Returns `None` unless `table` is a 2-D f32 tensor.
    pub fn shared(table: &Tensor) -> Option<Self> {
        if table.data.dtype != DType::FP32 || table.data.shape.len() != 2 {
            return None;
        }
        Some(Self {
            transposed: true,
            ..Self::new(table.clone())
        })
    }

    /// Whether `weight` is another layer's trainable table, as
    /// [`shared`](Self::shared) makes it. A frozen tied head is always f16.
    fn borrows_table(&self) -> bool {
        self.transposed && self.weight.data.dtype == DType::FP32
    }

    /// The width of the input: `weight` rows, or its columns when
    /// [`transposed`](Self::transposed).
    pub fn in_features(&self) -> usize {
        self.weight_dim(usize::from(self.transposed))
    }

    /// The width of the output: `weight` columns, or its rows when
    /// [`transposed`](Self::transposed).
    pub fn out_features(&self) -> usize {
        self.weight_dim(usize::from(!self.transposed))
    }

    /// Size `axis` of the weight, 0 for a weight that is not 2-D.
    fn weight_dim(&self, axis: usize) -> usize {
        self.weight.data.shape.get(axis).copied().unwrap_or(0)
    }

    /// A layer with a LoRA adapter and no bias.
    pub fn with_lora(weight: Tensor, lora: LoRAAdapter) -> Self {
        Self {
            weight,
            bias: None,
            lora: Some(lora),
            half: None,
            transposed: false,
        }
    }

    /// Projects `[tokens, in]` or `[batch, seq, in]` to the same leading
    /// shape with `out` features.
    #[expect(
        clippy::panic,
        reason = "shape precondition of an op that returns Tensor"
    )]
    pub fn forward(&self, engine: &ComputeEngine, x: &Tensor) -> Tensor {
        match x.data.shape.as_slice() {
            [_, _] => self.project_2d(engine, x),
            [batch, seq, _hidden] => {
                let flat = Tensor::reshape_2d(x);
                let projected = self.project_2d(engine, &flat);
                Tensor::unflatten_last(&projected, *batch, *seq)
            }
            shape => panic!("Linear::forward expects 2D or 3D tensor, got {shape:?}"),
        }
    }

    /// Trainable tensors (weight, bias, then any LoRA adapters), without
    /// the weight of a [`shared`](Self::shared) head.
    pub fn params(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        if !self.borrows_table() {
            p.push(self.weight.clone());
        }
        p.extend(self.bias.clone());
        if let Some(lora) = &self.lora {
            p.extend(lora.params());
        }
        p
    }

    /// Parameters keyed by Hugging Face-style names under `prefix`.
    pub fn named_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        if !self.borrows_table() {
            map.insert(format!("{}.weight", prefix), self.weight.clone());
        }
        if let Some(bias) = &self.bias {
            map.insert(format!("{prefix}.bias"), bias.clone());
        }
        if let Some(lora) = &self.lora {
            map.insert(format!("{}.lora_A.weight", prefix), lora.a.clone());
            map.insert(format!("{}.lora_B.weight", prefix), lora.b.clone());
        }
        map
    }

    /// Only the LoRA adapter tensors (what LoRA fine-tuning updates).
    pub fn lora_params(&self) -> Vec<Tensor> {
        if let Some(lora) = &self.lora {
            lora.params()
        } else {
            vec![]
        }
    }
}

/// Token embedding table.
pub struct Embedding {
    /// Embedding table `[vocab, hidden]`.
    pub weight: Tensor,
}

impl Embedding {
    /// Wraps an embedding table.
    pub fn new(weight: Tensor) -> Self {
        Self { weight }
    }

    /// Looks up `input_ids` and returns `[1, seq, hidden]`. The lookup runs
    /// on the CPU (the table is read back from the GPU) and records no op,
    /// so its output is a constant and `weight` gets no gradient from it.
    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    pub fn forward(&self, ctx: &WgpuContext, _engine: &ComputeEngine, input_ids: &[u32]) -> Tensor {
        let hidden_dim = self.weight.data.shape[1];
        let seq_len = input_ids.len();
        let mut out_data = Vec::with_capacity(seq_len * hidden_dim);
        let w_data = pollster::block_on(self.weight.data.to_vec(ctx))
            .expect("GPU device lost during readback");
        for &id in input_ids {
            let start = (id as usize) * hidden_dim;
            let end = start + hidden_dim;
            out_data.extend_from_slice(&w_data[start..end]);
        }
        Tensor::frozen(
            self.weight.ctx.clone(),
            UnifiedTensor::new(ctx, &out_data, &[1, seq_len, hidden_dim]),
        )
    }

    /// Trainable tensors (weights, then any LoRA adapters).
    pub fn params(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    /// Parameters keyed by Hugging Face-style names under `prefix`.
    pub fn named_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        map.insert(format!("{}.weight", prefix), self.weight.clone());
        map
    }
}

/// `x @ half(table)^T` for a [`Linear::shared`] head under mixed precision:
/// forward and the input gradient read the f16 copy `half`, and the gradient
/// of the f32 `table` is `grad^T @ x`, in the table's own `[vocab, hidden]`
/// layout. It runs on the kernel of an ordinary linear's weight gradient with
/// the operands swapped (no transpose). On the cooperative route both
/// operands are rounded to f16, as for a head of its own: `x` is copied to
/// f16 and the staging loader casts the logit gradient. On other routes the
/// product is f32.
#[expect(
    clippy::arc_with_non_send_sync,
    reason = "tensors are single-threaded handles (the autograd crate allows the same)"
)]
fn matmul_bt_half(
    x: &Tensor,
    table: &Tensor,
    half: &UnifiedTensor,
    engine: &ComputeEngine,
) -> Tensor {
    let out = UnifiedTensor::empty(&x.ctx, &[x.data.shape[0], half.shape[0]]);
    engine.matmul_bt_f16b(&x.ctx, &x.data, half, &out);
    let node = Arc::new(MatMulBtHalfNode {
        x: x.clone(),
        table: table.clone(),
        half: half.clone(),
    });
    Tensor::with_creator(x.ctx.clone(), out, node)
}

/// Backward node of [`matmul_bt_half`].
struct MatMulBtHalfNode {
    x: Tensor,
    table: Tensor,
    half: UnifiedTensor,
}

impl AutogradNode for MatMulBtHalfNode {
    fn inputs(&self) -> Vec<Tensor> {
        vec![self.x.clone(), self.table.clone()]
    }

    fn backward(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> Vec<UnifiedTensor> {
        // An input that needs no gradient gets a placeholder that backward
        // never reads.
        let ctx = &self.x.ctx;
        let grad_x = if self.x.requires_grad {
            let g = UnifiedTensor::empty(ctx, &self.x.data.shape);
            engine.matmul_f16b(ctx, grad, &self.half, &g);
            g
        } else {
            UnifiedTensor::empty(ctx, &[1])
        };
        let grad_table = if self.table.requires_grad {
            let g = UnifiedTensor::empty(ctx, &self.table.data.shape);
            engine.matmul_at_mixed_into(ctx, grad, &self.x.data, &g, Epilogue::STORE);
            g
        } else {
            UnifiedTensor::empty(ctx, &[1])
        };
        vec![grad_x, grad_table]
    }

    fn backward_accumulate(&self, grad: &UnifiedTensor, engine: &ComputeEngine) -> bool {
        let ctx = &self.x.ctx;
        if self.x.requires_grad {
            self.x.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_into(ctx, grad, &self.half, out, ep);
            });
        }
        if self.table.requires_grad {
            self.table.accumulate_grad_with(engine, |out, ep| {
                engine.matmul_at_mixed_into(ctx, grad, &self.x.data, out, ep);
            });
        }
        true
    }
}

/// Root-mean-square norm over the last dimension, or a LayerNorm (subtract
/// the mean, divide by the standard deviation, scale and shift) when
/// [`bias`](Self::bias) is set, as in GPT-2.
#[derive(Clone)]
pub struct RMSNorm {
    /// Per-feature scale `[hidden]`.
    pub weight: Tensor,
    /// Epsilon added to the mean square (the variance of a LayerNorm).
    pub eps: f32,
    /// Per-feature shift `[hidden]` of a LayerNorm; `None` for an RMSNorm.
    pub bias: Option<Tensor>,
}

impl RMSNorm {
    /// Wraps a scale vector and epsilon.
    pub fn new(weight: Tensor, eps: f32) -> Self {
        Self {
            weight,
            eps,
            bias: None,
        }
    }

    /// A LayerNorm with scale `weight`, shift `bias` (both `[hidden]`) and
    /// epsilon `eps`.
    pub fn layer_norm(weight: Tensor, bias: Tensor, eps: f32) -> Self {
        Self {
            weight,
            eps,
            bias: Some(bias),
        }
    }

    /// Normalises `input` over its last dimension.
    #[expect(
        clippy::expect_used,
        reason = "the model builder checks that weight and bias have the hidden size, the width of every input"
    )]
    pub fn forward(&self, engine: &ComputeEngine, input: &Tensor) -> Tensor {
        match &self.bias {
            None => Tensor::rms_norm(input, &self.weight, self.eps, engine),
            Some(bias) => Tensor::layer_norm(input, &self.weight, bias, self.eps, engine)
                .expect("a LayerNorm whose weight and bias have the width of its input"),
        }
    }

    /// Trainable tensors (weights, then any LoRA adapters).
    pub fn params(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight.clone()];
        p.extend(self.bias.iter().cloned());
        p
    }

    /// Parameters keyed by Hugging Face-style names under `prefix`.
    pub fn named_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        map.insert(format!("{}.weight", prefix), self.weight.clone());
        if let Some(bias) = &self.bias {
            map.insert(format!("{}.bias", prefix), bias.clone());
        }
        map
    }
}

/// Default number of positions stored in an [`Alibi`] bias table at load
/// time. Longer key sequences grow the shared table to the next power of two
/// and keep it.
pub const ALIBI_DEFAULT_POSITIONS: usize = 2048;

/// ALiBi (Attention with Linear Biases) slopes and shared additive bias table
/// of shape `[1, heads, 1, positions]`, where entry `(h, k)` is
/// `slope[h] * k`.
///
/// Cloning shares the slopes and the stored table, so growth is seen by all
/// clones.
#[derive(Clone)]
pub struct Alibi {
    slopes: Arc<[f32]>,
    table: Arc<Mutex<UnifiedTensor>>,
}

impl Alibi {
    /// Builds slopes for `heads` attention heads and uploads a bias table for
    /// `positions` key positions.
    #[must_use]
    pub fn new(ctx: &WgpuContext, heads: usize, positions: usize) -> Self {
        let slopes = alibi_slopes(heads);
        let data = alibi_table(&slopes, positions);
        let table = UnifiedTensor::new(ctx, &data, &[1, heads, 1, positions]);
        Self {
            slopes: Arc::from(slopes),
            table: Arc::new(Mutex::new(table)),
        }
    }

    /// Per-head slopes, computed in f64 and rounded to f32.
    #[must_use]
    pub fn slopes(&self) -> &[f32] {
        &self.slopes
    }

    /// A `[1, heads, 1, len]` additive bias table covering at least `keys` key
    /// positions. When the stored table is shorter than `keys`, it is replaced
    /// with one of length `keys.next_power_of_two()` and kept for later calls.
    /// Returns a cheap clone of the stored table.
    #[must_use]
    pub fn table_for(&self, ctx: &WgpuContext, keys: usize) -> UnifiedTensor {
        let mut table = self.table.lock().unwrap_or_else(PoisonError::into_inner);
        if table.shape[3] < keys {
            let len = keys.next_power_of_two();
            let data = alibi_table(&self.slopes, len);
            *table = UnifiedTensor::new(ctx, &data, &[1, self.slopes.len(), 1, len]);
        }
        table.clone()
    }
}

/// ALiBi slopes matching `transformers` (`build_alibi_tensor`): computed in
/// `f64`, then cast to `f32`.
#[must_use]
pub fn alibi_slopes(heads: usize) -> Vec<f32> {
    if heads == 0 {
        return Vec::new();
    }
    let closest_pow2 = 1usize << (usize::BITS - 1 - heads.leading_zeros());
    let base = 2f64.powf(-(2f64.powf(-((closest_pow2 as f64).log2() - 3.0))));
    let mut slopes = Vec::with_capacity(heads);
    for i in 1..=closest_pow2 {
        slopes.push(base.powi(i as i32) as f32);
    }
    if closest_pow2 != heads {
        let extra_base = 2f64.powf(-(2f64.powf(-(((2 * closest_pow2) as f64).log2() - 3.0))));
        let remaining = (heads - closest_pow2).min(closest_pow2);
        for i in 0..remaining {
            slopes.push(extra_base.powi((2 * i + 1) as i32) as f32);
        }
    }
    slopes
}

/// Row-major `[1, heads, 1, positions]` additive bias table with value
/// `slopes[h] * k`.
fn alibi_table(slopes: &[f32], positions: usize) -> Vec<f32> {
    let mut data = Vec::with_capacity(slopes.len() * positions);
    for &slope in slopes {
        for k in 0..positions {
            data.push(slope * k as f32);
        }
    }
    data
}

#[expect(
    clippy::panic,
    reason = "the forward pass returns no Result, and adding or dropping a caller mask with ALiBi would give wrong logits"
)]
fn check_alibi_mask(alibi: Option<&Alibi>, mask: Option<&UnifiedTensor>) {
    if alibi.is_some() && mask.is_some() {
        panic!("cannot pass an attention mask together with ALiBi position biases");
    }
}

/// Causal grouped-query self-attention with RoPE (Llama style), with the
/// optional per-head query/key norms of Qwen3.
#[derive(Clone)]
pub struct Attention {
    /// Query projection `[hidden, n_heads * head_dim]`.
    pub q_proj: Linear,
    /// Key projection `[hidden, num_kv_heads * head_dim]`.
    pub k_proj: Linear,
    /// Value projection `[hidden, num_kv_heads * head_dim]`.
    pub v_proj: Linear,
    /// Output projection `[n_heads * head_dim, hidden]`.
    pub o_proj: Linear,
    /// Number of query heads.
    pub n_heads: usize,
    /// Dimension of each head (at most 128).
    pub head_dim: usize,
    /// Leading dimensions of each head rotated by RoPE (`head_dim` for full RoPE).
    pub rotary_dim: usize,
    /// Number of key/value heads; divides `n_heads`.
    pub num_kv_heads: usize,
    /// Attention dropout probability.
    pub dropout_prob: f32,
    /// RoPE base frequency (`rope_theta` in Hugging Face configs).
    pub rope_theta: f32,
    /// Inverse frequency of each rotation pair (`[head_dim / 2]`) for scaled
    /// RoPE such as Llama 3; `None` derives them from `rope_theta`.
    pub rope_inv_freq: Option<RopeFreqs>,
    /// RMSNorm over `head_dim` applied to every query head before RoPE, one
    /// weight vector `[head_dim]` shared by all heads (Qwen3 `q_norm`).
    /// `None` for Llama-style attention.
    pub q_norm: Option<RMSNorm>,
    /// The same for every key head (Qwen3 `k_norm`).
    pub k_norm: Option<RMSNorm>,
    /// How many positions a token attends to, itself included (Mistral and
    /// Qwen2 sliding-window layers); `None` attends to the whole sequence.
    pub window: Option<u32>,
    /// Attention score scale (`None` keeps `1 / sqrt(head_dim)`).
    pub attention_scale: Option<f32>,
    /// Whether q and k are rotated by RoPE. `false` for a family with learned
    /// position embeddings (GPT-2): the fused path, which rotates inside its
    /// kernel, refuses such a layer.
    pub rope: bool,
    /// ALiBi additive position biases (BLOOM). Passing a caller `mask`
    /// together with `Some(alibi)` panics instead of combining or dropping
    /// either bias.
    pub alibi: Option<Alibi>,
    /// The fused q, k and v group of a training run, empty unless
    /// [`Lfm2Model::enable_fused_projections`] gave the layer one.
    pub fused: FusedSlot,
}

/// Applies `norm` to each `head_dim`-wide head vector of `x`
/// (`[.., heads * head_dim]`), or returns `x` unchanged without a norm.
///
/// Heads are contiguous in the last dimension, so viewing `x` as
/// `[tokens * heads, head_dim]` turns the per-head norm into the row-wise
/// [`Tensor::rms_norm`]. Both reshapes are views whose backward reshapes the
/// gradient back, so the projection (and its LoRA adapter) upstream gets
/// the gradient in its own layout.
fn per_head_norm(
    norm: Option<&RMSNorm>,
    engine: &ComputeEngine,
    x: Tensor,
    head_dim: usize,
) -> Tensor {
    let Some(norm) = norm else {
        return x;
    };
    let shape = x.data.shape.clone();
    let rows = shape.iter().product::<usize>() / head_dim;
    let heads = Tensor::reshape(&x, &[rows, head_dim]);
    Tensor::reshape(&norm.forward(engine, &heads), &shape)
}

/// Writes the f32 rows `src` into `cache` starting at value `offset`, as
/// a byte copy for an f32 cache and as rounded f16 for an f16 cache.
#[expect(
    clippy::panic,
    reason = "a cache that cannot take the rows is a caller error; the forward pass returns no Result"
)]
fn write_cache_rows(
    engine: &ComputeEngine,
    ctx: &WgpuContext,
    (src, cache): (&UnifiedTensor, &UnifiedTensor),
    offset: usize,
) {
    if cache.dtype == DType::FP16 {
        if let Err(e) = engine.kv_store_f16(ctx, src, cache, offset) {
            panic!("cannot write the f16 KV cache: {e}");
        }
    } else {
        engine.copy_tensor(ctx, src, cache, offset * 4);
    }
}

impl Attention {
    /// Attends over `x` (`[batch, seq, hidden]`) whose first token is at
    /// position `pos`. With `cache`, the new keys/values are written at `pos`
    /// and the queries attend to the whole cache up to their own position.
    ///
    /// Evaluation: no attention dropout is applied. Training goes through
    /// [`forward_with_dropout`](Self::forward_with_dropout).
    pub fn forward(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        pos: usize,
        cache: Option<&KVCacheLayer>,
        mask: Option<&UnifiedTensor>,
    ) -> Tensor {
        self.forward_with_dropout(engine, x, pos, cache, mask, None)
    }

    /// [`forward`](Self::forward) with attention dropout at
    /// [`dropout_prob`](Self::dropout_prob) when `dropout_seed` is `Some`
    /// (training). The mask is a pure function of the seed, so the same seed
    /// gives the same mask, including in the backward pass. `None`, and the
    /// KV-cache path (inference only), apply no dropout.
    pub fn forward_with_dropout(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        pos: usize,
        cache: Option<&KVCacheLayer>,
        mask: Option<&UnifiedTensor>,
        dropout_seed: Option<u64>,
    ) -> Tensor {
        if cache.is_none() && mask.is_none() {
            if let Some(group) = self.fused_for(x) {
                return self.forward_fused(engine, &group, x, pos, dropout_seed);
            }
        }
        if let Some(c) = cache {
            // Decoding with frozen weights: one matvec for q, k and v, and the
            // split folded into the rotation.
            if let Some(attended) = self.decode_attention(engine, x, pos, (c, mask)) {
                return self.o_proj.forward(engine, &attended);
            }
        }
        // A layer whose weights moved into a fused group gets them back here.
        let restored = self
            .unfused_qkv(&x.ctx)
            .or_else(|| self.decode_unfused_qkv(&x.ctx));
        let [q_proj, k_proj, v_proj] = match &restored {
            Some([q, k, v]) => [q, k, v],
            None => [&self.q_proj, &self.k_proj, &self.v_proj],
        };
        let q = q_proj.forward(engine, x);
        let k = k_proj.forward(engine, x);
        let v = v_proj.forward(engine, x);

        // Before RoPE, as in Hugging Face Qwen3; every path below (training,
        // batched, KV-cache decoding) starts from these q and k.
        let q = per_head_norm(self.q_norm.as_ref(), engine, q, self.head_dim);
        let k = per_head_norm(self.k_norm.as_ref(), engine, k, self.head_dim);

        let (q, k) = if self.rope {
            let dims = (self.head_dim, self.rotary_dim);
            let freqs = (self.rope_theta, self.rope_inv_freq.as_ref());
            (
                Tensor::rope_freqs_partial(&q, dims, pos, freqs, engine),
                Tensor::rope_freqs_partial(&k, dims, pos, freqs, engine),
            )
        } else {
            (q, k)
        };

        // Reshape for GQA [batch, seq, n_heads, head_dim]
        let batch = q.data.shape[0];
        let seq_len = q.data.shape[1];

        let Some(c) = cache else {
            // Differentiable path (training and full-sequence evaluation).
            check_alibi_mask(self.alibi.as_ref(), mask);
            let q_4d = Tensor::reshape(&q, &[batch, seq_len, self.n_heads, self.head_dim]);
            let k_4d = Tensor::reshape(&k, &[batch, seq_len, self.num_kv_heads, self.head_dim]);
            let v_4d = Tensor::reshape(&v, &[batch, seq_len, self.num_kv_heads, self.head_dim]);
            let mask = match (mask, &self.alibi) {
                (Some(m), _) => Some(Tensor::frozen(x.ctx.clone(), m.clone())),
                (None, Some(alibi)) => Some(Tensor::frozen(
                    x.ctx.clone(),
                    alibi.table_for(&x.ctx, seq_len),
                )),
                (None, None) => None,
            };
            let (dropout_prob, seed) = match dropout_seed {
                Some(seed) => (self.dropout_prob, seed),
                None => (0.0, 0),
            };
            let out = Tensor::flash_attention_windowed_scaled(
                &q_4d,
                &k_4d,
                &v_4d,
                mask.as_ref(),
                (true, self.window.unwrap_or(0), self.attention_scale),
                dropout_prob,
                seed,
                engine,
            );
            let out = Tensor::reshape(&out, &[batch, seq_len, self.n_heads * self.head_dim]);
            return self.o_proj.forward(engine, &out);
        };

        self.attend_cached(engine, x, [&*q.data, &*k.data, &*v.data], (pos, c, mask))
    }

    /// [`forward_with_dropout`](Self::forward_with_dropout) at position 0,
    /// without a cache or mask, of a batch padded on the right, from its real
    /// rows `x` (`[rows.len(), hidden]`) only: `rows` are their places among
    /// the `batch * seq` padded rows, ascending. The q, k, v and output
    /// projections, their adapters and any per-head norms run on the real
    /// rows; RoPE and flash attention run on the padded `[batch, seq]` layout
    /// with zeros at the pads, which no real row attends to (the attention is
    /// causal and the padding on the right). Returns `[rows.len(), hidden]`,
    /// the padded pass's rows `rows` up to rounding; `None` when `x` and
    /// `rows` do not fit.
    pub(crate) fn forward_rows(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        (batch, seq, rows): (usize, usize, &[u32]),
        dropout_seed: Option<u64>,
    ) -> Option<Tensor> {
        if let Some(group) = self.fused_for_rank(x, 2) {
            return self.forward_fused_rows(engine, &group, x, (batch, seq, rows), dropout_seed);
        }
        let restored = self
            .unfused_qkv(&x.ctx)
            .or_else(|| self.decode_unfused_qkv(&x.ctx));
        let [q_proj, k_proj, v_proj] = match &restored {
            Some([q, k, v]) => [q, k, v],
            None => [&self.q_proj, &self.k_proj, &self.v_proj],
        };
        let q = q_proj.forward(engine, x);
        let k = k_proj.forward(engine, x);
        let v = v_proj.forward(engine, x);
        let q = per_head_norm(self.q_norm.as_ref(), engine, q, self.head_dim);
        let k = per_head_norm(self.k_norm.as_ref(), engine, k, self.head_dim);

        // To the padded layout, where RoPE reads each row's position.
        let padded = |t: &Tensor| {
            Tensor::scatter_rows(t, rows, batch * seq, engine)
                .map(|p| Tensor::unflatten_last(&p, batch, seq))
        };
        let (q, k, v) = (padded(&q)?, padded(&k)?, padded(&v)?);
        let (q, k) = if self.rope {
            let dims = (self.head_dim, self.rotary_dim);
            let freqs = (self.rope_theta, self.rope_inv_freq.as_ref());
            (
                Tensor::rope_freqs_partial(&q, dims, 0, freqs, engine),
                Tensor::rope_freqs_partial(&k, dims, 0, freqs, engine),
            )
        } else {
            (q, k)
        };
        let q_4d = Tensor::reshape(&q, &[batch, seq, self.n_heads, self.head_dim]);
        let k_4d = Tensor::reshape(&k, &[batch, seq, self.num_kv_heads, self.head_dim]);
        let v_4d = Tensor::reshape(&v, &[batch, seq, self.num_kv_heads, self.head_dim]);
        let (dropout_prob, seed) = match dropout_seed {
            Some(seed) => (self.dropout_prob, seed),
            None => (0.0, 0),
        };
        let alibi_mask = self
            .alibi
            .as_ref()
            .map(|alibi| Tensor::frozen(x.ctx.clone(), alibi.table_for(&x.ctx, seq)));
        let out = Tensor::flash_attention_windowed_scaled(
            &q_4d,
            &k_4d,
            &v_4d,
            alibi_mask.as_ref(),
            (true, self.window.unwrap_or(0), self.attention_scale),
            dropout_prob,
            seed,
            engine,
        );
        let out = Tensor::reshape(&out, &[batch * seq, self.n_heads * self.head_dim]);
        let out = Tensor::gather_rows(&out, rows, engine)?;
        Some(self.o_proj.forward(engine, &out))
    }

    /// What the layer needs from a cache in pages.
    pub(crate) fn shape(&self) -> paged::LayerShape {
        // Every field by name: a new one does not compile until `forward_paged` applies
        // it or this refuses it.
        let Self {
            q_proj: _,
            k_proj: _,
            v_proj: _,
            o_proj: _,
            n_heads,
            head_dim,
            num_kv_heads,
            dropout_prob: _,
            rope_theta: _,
            rope_inv_freq: _,
            q_norm: _,
            k_norm: _,
            window,
            // `Lfm2Model::layer_shapes` refuses a layer that sets one of these three.
            attention_scale: _,
            rotary_dim: _,
            alibi: _,
            rope: _,
            fused: _,
        } = self;
        paged::LayerShape {
            heads: *n_heads,
            kv_heads: *num_kv_heads,
            head_dim: *head_dim,
            window: *window,
            device: 0,
            draft: false,
            page_aux_f32: 0,
        }
    }

    /// Attention of the rows `x` (`[1, rows, hidden]`) of a step over a cache in
    /// pages, whose keys and values join the cache first. For inference: the result
    /// carries no gradient, and there is no dropout.
    ///
    /// # Errors
    /// Returns an error if paged RoPE, store, or attention fails on the GPU backend.
    pub(crate) fn forward_paged(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        step: paged::LayerStep<'_>,
    ) -> Result<Tensor, String> {
        let attended = self.attend_paged(engine, x, step)?;
        Ok(self.o_proj.forward(engine, &attended))
    }

    /// [`forward_paged`](Self::forward_paged) up to the output projection, for a layer
    /// that gates what goes into it.
    pub(crate) fn attend_paged(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        step: paged::LayerStep<'_>,
    ) -> Result<Tensor, String> {
        let q = self.store_paged(engine, x, step)?;
        let out = UnifiedTensor::empty(&x.ctx, &q.data.shape);
        let layer = (&step.cache.key, &step.cache.value, self.num_kv_heads);
        engine
            .paged_attention(&x.ctx, step.rows, &q.data, layer, &out)
            .map_err(|e| format!("the attention over pages: {e}"))?;
        Ok(Tensor::frozen(x.ctx.clone(), out))
    }

    /// Puts the keys and values of the rows `x` into the cache and gives their queries,
    /// for a layer that chooses the keys that a row sees.
    pub(crate) fn store_paged(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        paged::LayerStep { rows, cache, .. }: paged::LayerStep<'_>,
    ) -> Result<Tensor, String> {
        let ctx = &x.ctx;
        // Made here, where a refusal has a way out; the lines below find them made.
        self.fused.decode.try_restored(ctx)?;
        let restored = self
            .unfused_qkv(ctx)
            .or_else(|| self.decode_unfused_qkv(ctx));
        let [q_proj, k_proj, v_proj] = match &restored {
            Some([q, k, v]) => [q, k, v],
            None => [&self.q_proj, &self.k_proj, &self.v_proj],
        };
        let q = per_head_norm(
            self.q_norm.as_ref(),
            engine,
            q_proj.forward(engine, x),
            self.head_dim,
        );
        let k = per_head_norm(
            self.k_norm.as_ref(),
            engine,
            k_proj.forward(engine, x),
            self.head_dim,
        );
        let v = v_proj.forward(engine, x);
        let turned = |t: Tensor| -> Result<Tensor, String> {
            if !self.rope {
                return Ok(t);
            }
            let out = UnifiedTensor::empty(ctx, &t.data.shape);
            let freqs = (self.rope_theta, self.rope_inv_freq.as_ref());
            engine
                .paged_rope(ctx, rows, (&t.data, &out), freqs)
                .map_err(|e| format!("the rotation of a step's rows: {e}"))?;
            Ok(Tensor::frozen(ctx.clone(), out))
        };
        let (q, k) = (turned(q)?, turned(k)?);
        let layer = (&cache.key, &cache.value, self.num_kv_heads);
        engine
            .paged_store(ctx, rows, (&k.data, &v.data), layer)
            .map_err(|e| format!("the keys and values of a step's rows: {e}"))?;
        Ok(q)
    }

    /// Attention of the rotated `q` and the new `k` and `v` (`[batch, seq,
    /// width]`) against the KV cache, after writing `k` and `v` at `pos`, and
    /// the output projection of the result.
    fn attend_cached(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        [q, k, v]: [&UnifiedTensor; 3],
        (pos, c, mask): (usize, &KVCacheLayer, Option<&UnifiedTensor>),
    ) -> Tensor {
        let attended = self.attend_written(engine, x, [q, k, v], (pos, c, mask));
        self.o_proj.forward(engine, &attended)
    }

    /// [`attend_cached`](Self::attend_cached) up to the output projection: the
    /// attention output `[batch, seq, n_heads * head_dim]`, as a tensor that
    /// carries no gradient.
    fn attend_written(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        [q, k, v]: [&UnifiedTensor; 3],
        (pos, c, mask): (usize, &KVCacheLayer, Option<&UnifiedTensor>),
    ) -> Tensor {
        // Write the new keys/values at `pos` (cache is `[1, max_seq, kv * head_dim]`).
        let width = self.num_kv_heads * self.head_dim;
        write_cache_rows(engine, &x.ctx, (k, &c.key), pos * width);
        write_cache_rows(engine, &x.ctx, (v, &c.value), pos * width);
        self.attend_rows(engine, x, q, (pos, c, mask))
    }

    /// Attention of the rotated `q` against the cache, whose rows up to the
    /// last of `q` are already written.
    fn attend_rows(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        q: &UnifiedTensor,
        (pos, c, mask): (usize, &KVCacheLayer, Option<&UnifiedTensor>),
    ) -> Tensor {
        let batch = q.shape[0];
        let seq_len = q.shape[1];
        // Incremental decoding against a KV cache (inference only, no autograd).
        let q_4d = q.reshaped(&[batch, seq_len, self.n_heads, self.head_dim]);
        let gqa = GroupedQueryAttention::new(
            self.n_heads * self.head_dim,
            self.n_heads,
            self.num_kv_heads,
            true, // causal
            0.0,  // no dropout at inference
        )
        .with_window(self.window.unwrap_or(0))
        .with_scale(self.attention_scale);

        let cache_shape = &c.key.shape;
        let kv_shape = [
            cache_shape[0],
            cache_shape[1],
            self.num_kv_heads,
            self.head_dim,
        ];
        let c_k_4d = c.key.reshaped(&kv_shape);
        let c_v_4d = c.value.reshaped(&kv_shape);

        // Queries sit at positions pos..pos + seq_len; causal masking
        // hides the cache slots that have not been written yet.
        check_alibi_mask(self.alibi.as_ref(), mask);
        let alibi_buf = self
            .alibi
            .as_ref()
            .map(|alibi| alibi.table_for(&x.ctx, cache_shape[1]));
        let attn_mask = mask.or(alibi_buf.as_ref());
        let attn_out_4d = gqa.forward_at(&q_4d, &c_k_4d, &c_v_4d, attn_mask, pos, &x.ctx, engine);
        let attn_out = attn_out_4d.reshaped(&[batch, seq_len, self.n_heads * self.head_dim]);
        Tensor::frozen(x.ctx.clone(), attn_out)
    }

    /// The attention output of `x` (see [`attend_written`](Self::attend_written))
    /// through the fused decode group, or `None` when the layer has no group
    /// that can serve `x` or the split kernel refuses it. Nothing has been
    /// written to the cache then. When the layer's key and value fold is on
    /// and the cache is f32 or f16 of shape `[1, positions, kv_width]`, the
    /// split kernel writes the cache and no copy or packing runs.
    pub(crate) fn decode_attention(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        pos: usize,
        (c, mask): (&KVCacheLayer, Option<&UnifiedTensor>),
    ) -> Option<Tensor> {
        let group = self.decode_group_for(x)?;
        if self.fused.decode.kv_fold() {
            // The split kernel writes the keys and values into the cache. A
            // cache or device it cannot write falls through to the old write.
            if let Some(q) = self.decode_qkv_cached(engine, &group, x, pos, (&c.key, &c.value)) {
                return Some(self.attend_rows(engine, x, &q, (pos, c, mask)));
            }
        }
        let [q, k, v] = self.decode_qkv(engine, &group, x, pos)?;
        Some(self.attend_written(engine, x, [&q, &k, &v], (pos, c, mask)))
    }

    /// `residual + attention(normed)`, where `normed` is the normalized
    /// `residual` and the layer's input.
    ///
    /// With `in_place` the output projection of a decode step adds its product
    /// into the buffer of `residual` and the result is `residual` itself: no
    /// tensor of the projection and no add. The caller promises that nothing
    /// else uses `residual` afterwards and that no gradient is recorded. The
    /// fold runs only for one token against a cache, through the fused decode
    /// group, with an output projection [`Linear::can_accumulate`] accepts;
    /// otherwise this is the plain projection followed by [`Tensor::add`].
    pub(crate) fn forward_residual(
        &self,
        engine: &ComputeEngine,
        (normed, residual): (&Tensor, &Tensor),
        (pos, cache, mask): (usize, Option<&KVCacheLayer>, Option<&UnifiedTensor>),
        dropout_seed: Option<u64>,
        in_place: bool,
    ) -> Tensor {
        if let (true, Some(c)) = (in_place, cache) {
            let one_token = matches!(normed.data.shape.as_slice(), [1, 1, _]);
            if one_token && self.fused.decode.residual_fold() && self.o_proj.can_accumulate() {
                if let Some(attended) = self.decode_attention(engine, normed, pos, (c, mask)) {
                    self.o_proj
                        .accumulate_decode(engine, &attended, &residual.data);
                    return residual.clone();
                }
            }
        }
        let out = self.forward_with_dropout(engine, normed, pos, cache, mask, dropout_seed);
        Tensor::add(residual, &out, engine)
    }

    /// Trainable tensors (weights, then any LoRA adapters).
    pub fn params(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        p.extend(self.q_proj.params());
        p.extend(self.k_proj.params());
        p.extend(self.v_proj.params());
        p.extend(self.o_proj.params());
        for norm in [&self.q_norm, &self.k_norm].into_iter().flatten() {
            p.extend(norm.params());
        }
        p
    }

    /// Parameters keyed by Hugging Face-style names under `prefix`.
    pub fn named_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        self.named_params_as(prefix, ["q_proj", "k_proj", "v_proj", "o_proj"])
    }

    /// [`named_params`](Self::named_params) with `names` for the query, key,
    /// value and output projections.
    pub fn named_params_as(&self, prefix: &str, names: [&str; 4]) -> HashMap<String, Tensor> {
        let [q, k, v, o] = names;
        let mut map = HashMap::new();
        map.extend(self.q_proj.named_params(&format!("{}.{q}", prefix)));
        map.extend(self.k_proj.named_params(&format!("{}.{k}", prefix)));
        map.extend(self.v_proj.named_params(&format!("{}.{v}", prefix)));
        map.extend(self.o_proj.named_params(&format!("{}.{o}", prefix)));
        if let Some(norm) = &self.q_norm {
            map.extend(norm.named_params(&format!("{}.q_norm", prefix)));
        }
        if let Some(norm) = &self.k_norm {
            map.extend(norm.named_params(&format!("{}.k_norm", prefix)));
        }
        map
    }

    /// Only the LoRA adapter tensors (what LoRA fine-tuning updates).
    pub fn lora_params(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        p.extend(self.q_proj.lora_params());
        p.extend(self.k_proj.lora_params());
        p.extend(self.v_proj.lora_params());
        p.extend(self.o_proj.lora_params());
        p
    }
}

/// Feed-forward: SwiGLU, `down(silu(gate(x)) * up(x))`, or, without a gate
/// (GPT-2), `down(act(up(x)))`.
#[derive(Clone)]
pub struct MLP {
    /// Gate projection; `None` for a plain MLP.
    pub gate_proj: Option<Linear>,
    /// Up projection.
    pub up_proj: Linear,
    /// Down projection back to the hidden size.
    pub down_proj: Linear,
    /// The activation of both plain and gated MLPs (SiLU for SwiGLU, GELU for
    /// GeGLU, ReLU for ReGLU).
    pub act: Act,
    /// The fused gate and up group of a training run, empty unless
    /// [`Lfm2Model::enable_fused_projections`] gave the layer one. A plain
    /// MLP or non-SiLU gated MLP never has one.
    pub fused: FusedSlot,
}

impl MLP {
    /// Applies the feed-forward to `[tokens, hidden]` or `[batch, seq, hidden]`.
    pub fn forward(&self, engine: &ComputeEngine, input: &Tensor) -> Tensor {
        let Some(gate_proj) = &self.gate_proj else {
            let hidden = self.up_proj.forward(engine, input);
            let hidden = self.act.apply(engine, &hidden);
            return self.down_proj.forward(engine, &hidden);
        };
        if self.act == Act::Silu {
            if let Some(group) = self.fused_for(input) {
                let fused = Tensor::fused_gate_up_silu(input, &group, engine);
                return self.down_proj.forward(engine, &fused);
            }
            if let Some(out) = self.forward_decode_fused(engine, input) {
                return out;
            }
        }
        let restored = self
            .unfused_gate_up(&input.ctx)
            .or_else(|| self.decode_unfused_gate_up(&input.ctx));
        let [gate_proj, up_proj] = match &restored {
            Some([gate, up]) => [gate, up],
            None => [gate_proj, &self.up_proj],
        };
        let up = up_proj.forward(engine, input);
        let gate = gate_proj.forward(engine, input);
        let fused = if self.act == Act::Silu {
            // silu_gate_fused(a, b) = silu(a) * b; SwiGLU applies SiLU to the gate.
            Tensor::silu_gate_fused(&gate, &up, engine)
        } else {
            // Generalized gated MLP (GeGLU / ReGLU): act(gate) * up.
            let activated = self.act.apply(engine, &gate);
            Tensor::mul(&activated, &up, engine)
        };
        self.down_proj.forward(engine, &fused)
    }

    /// Trainable tensors (weights, then any LoRA adapters).
    pub fn params(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        if let Some(gate) = &self.gate_proj {
            p.extend(gate.params());
        }
        p.extend(self.up_proj.params());
        p.extend(self.down_proj.params());
        p
    }

    /// Parameters keyed by Hugging Face-style names under `prefix`.
    pub fn named_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        self.named_params_as(prefix, ["gate_proj", "up_proj", "down_proj"])
    }

    /// [`named_params`](Self::named_params) with `names` for the gate, up and
    /// down projections (the gate name is unused without a gate).
    pub fn named_params_as(&self, prefix: &str, names: [&str; 3]) -> HashMap<String, Tensor> {
        let [gate, up, down] = names;
        let mut map = HashMap::new();
        if let Some(gate_proj) = &self.gate_proj {
            map.extend(gate_proj.named_params(&format!("{}.{gate}", prefix)));
        }
        map.extend(self.up_proj.named_params(&format!("{}.{up}", prefix)));
        map.extend(self.down_proj.named_params(&format!("{}.{down}", prefix)));
        map
    }

    /// Widest per-row `f32` activation tensor bound in a single storage buffer
    /// during [`forward`](Self::forward) or [`forward_residual`](Self::forward_residual).
    pub(crate) fn widest_row(&self) -> usize {
        let mut width = self
            .up_proj
            .out_features()
            .max(self.down_proj.in_features())
            .max(self.down_proj.out_features());
        if let Some(gate) = &self.gate_proj {
            width = width.max(gate.out_features());
        }
        if let Some(group) = self.fused.decode.get() {
            width = width.max(group.widths.iter().sum());
        }
        if let Some(group) = self.fused.get() {
            width = width.max(group.widths().iter().sum());
        }
        width
    }

    /// Only the LoRA adapter tensors (what LoRA fine-tuning updates).
    pub fn lora_params(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        if let Some(gate) = &self.gate_proj {
            p.extend(gate.lora_params());
        }
        p.extend(self.up_proj.lora_params());
        p.extend(self.down_proj.lora_params());
        p
    }
}

/// Pre-norm Llama decoder block: attention and MLP with residuals.
pub struct LlamaBlock {
    /// Norm before attention (`input_layernorm`).
    pub norm1: RMSNorm,
    /// Self-attention.
    pub attn: Attention,
    /// Norm before the MLP (`post_attention_layernorm`).
    pub norm2: RMSNorm,
    /// Feed-forward.
    pub mlp: MLP,
}

impl LlamaBlock {
    /// Runs the block on `input` (`[batch, seq, hidden]`); see
    /// [`Attention::forward`] for `pos`, `cache` and `mask`.
    pub fn forward(
        &self,
        engine: &ComputeEngine,
        input: &Tensor,
        pos: usize,
        cache: Option<&KVCacheLayer>,
        mask: Option<&UnifiedTensor>,
    ) -> Tensor {
        let normalized1 = self.norm1.forward(engine, input);
        let attn_out = self.attn.forward(engine, &normalized1, pos, cache, mask);
        let h = Tensor::add(input, &attn_out, engine);
        let normalized2 = self.norm2.forward(engine, &h);
        let mlp_out = self.mlp.forward(engine, &normalized2);
        Tensor::add(&h, &mlp_out, engine)
    }

    /// Trainable tensors (weights, then any LoRA adapters).
    pub fn params(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        p.extend(self.norm1.params());
        p.extend(self.attn.params());
        p.extend(self.norm2.params());
        p.extend(self.mlp.params());
        p
    }

    /// Parameters keyed by Hugging Face-style names under `prefix`.
    pub fn named_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        map.extend(
            self.norm1
                .named_params(&format!("{}.input_layernorm", prefix)),
        );
        map.extend(self.attn.named_params(&format!("{}.self_attn", prefix)));
        map.extend(
            self.norm2
                .named_params(&format!("{}.post_attention_layernorm", prefix)),
        );
        map.extend(self.mlp.named_params(&format!("{}.mlp", prefix)));
        map
    }

    /// Only the LoRA adapter tensors (what LoRA fine-tuning updates).
    pub fn lora_params(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        p.extend(self.attn.lora_params());
        p.extend(self.mlp.lora_params());
        p
    }
}

/// A Llama-style decoder: embedding, blocks, final norm and LM head.
pub struct LlamaModel {
    /// Token embeddings.
    pub embed_tokens: Embedding,
    /// Decoder blocks.
    pub layers: Vec<LlamaBlock>,
    /// Final norm.
    pub norm: RMSNorm,
    /// Projection to vocabulary logits.
    pub lm_head: Linear,
}

impl LlamaModel {
    /// Logits `[1, seq, vocab]` for `input_ids`, the first of which is at
    /// `start_pos`.
    pub fn forward(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        input_ids: &[u32],
        start_pos: usize,
        cache: Option<&mut KVCache>,
        mask: Option<&UnifiedTensor>,
    ) -> Tensor {
        let mut x = self.embed_tokens.forward(ctx, engine, input_ids);
        for (i, layer) in self.layers.iter().enumerate() {
            let layer_cache = cache.as_ref().map(|c| &c.layers[i]);
            x = layer.forward(engine, &x, start_pos, layer_cache, mask);
        }
        let x_norm = self.norm.forward(engine, &x);
        self.lm_head.forward(engine, &x_norm)
    }

    /// Trainable tensors (weights, then any LoRA adapters).
    pub fn params(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        p.extend(self.embed_tokens.params());
        for layer in &self.layers {
            p.extend(layer.params());
        }
        p.extend(self.norm.params());
        p.extend(self.lm_head.params());
        p
    }

    /// Parameters keyed by Hugging Face-style names under `prefix`.
    pub fn named_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        map.extend(
            self.embed_tokens
                .named_params(&format!("{}.embed_tokens", prefix)),
        );
        for (i, layer) in self.layers.iter().enumerate() {
            map.extend(layer.named_params(&format!("{}.layers.{}", prefix, i)));
        }
        map.extend(self.norm.named_params(&format!("{}.norm", prefix)));
        map.extend(self.lm_head.named_params("lm_head"));
        map
    }

    /// Only the LoRA adapter tensors (what LoRA fine-tuning updates).
    pub fn lora_params(&self) -> Vec<Tensor> {
        let mut p = Vec::new();
        for layer in &self.layers {
            p.extend(layer.lora_params());
        }
        p.extend(self.lm_head.lora_params());
        p
    }
}

/// How a KV cache stores its keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheDtype {
    /// `f32`, written by a byte copy.
    #[default]
    F32,
    /// `f16`, rounded to nearest even on the GPU as the rows are written, and
    /// read back as `f32` values (attention still adds in `f32`). Half the
    /// bytes of [`F32`](Self::F32). A stored value differs from the `f32`
    /// one by at most 2^-11 of its size when that size is from 2^-14 to 65504.
    /// Smaller values are f16 subnormals with a fixed step of 2^-24 and lose
    /// more, and a finite value above 65504 is stored as 65504 with its sign
    /// (an infinity stays one).
    F16,
}

/// Cached keys and values of one layer for incremental decoding.
pub struct KVCacheLayer {
    /// Keys `[batch, max_seq, num_kv_heads * head_dim]`, `f32` or `f16`.
    pub key: UnifiedTensor,
    /// Values, same shape and type as `key`.
    pub value: UnifiedTensor,
}
/// Per-layer KV caches of a model.
pub struct KVCache {
    /// One cache per decoder layer.
    pub layers: Vec<KVCacheLayer>,
}

/// Helper to create a padding mask for Flash Attention V2 (additive mask)
///
/// Returns a tensor of shape [batch_size, 1, 1, max_seq_len] (or broadcastable).
/// - 0.0 for valid positions
/// - -1e9 for padded positions
pub fn create_padding_mask(
    ctx: &WgpuContext,
    lengths: &[usize],
    max_seq_len: usize,
) -> UnifiedTensor {
    let batch_size = lengths.len();
    let mut mask_data = vec![0.0f32; batch_size * max_seq_len];

    for (b, &len) in lengths.iter().enumerate() {
        for s in 0..max_seq_len {
            if s >= len {
                mask_data[b * max_seq_len + s] = -1e9;
            }
        }
    }

    UnifiedTensor::new(ctx, &mask_data, &[batch_size, 1, 1, max_seq_len])
}

#[cfg(test)]
mod alibi_tests {
    use super::*;

    #[test]
    fn alibi_slopes_match_transformers() {
        let s8 = alibi_slopes(8);
        assert_eq!(s8.len(), 8);
        for (i, &got) in s8.iter().enumerate() {
            let want = 0.5f32.powi((i + 1) as i32);
            assert_eq!(got, want, "head {i}");
        }

        let s16 = alibi_slopes(16);
        assert_eq!(s16.len(), 16);
        assert_eq!(s16[0], 2f64.powf(-0.5) as f32);

        let s12 = alibi_slopes(12);
        assert_eq!(s12.len(), 12);
        assert_eq!(&s12[..8], &s8[..]);
        for (i, exp) in [-0.5f64, -1.5, -2.5, -3.5].iter().enumerate() {
            let want = 2f64.powf(*exp) as f32;
            assert!(
                (s12[8 + i] - want).abs() <= 1e-7,
                "head {}: {}",
                8 + i,
                s12[8 + i]
            );
        }

        assert!(alibi_slopes(0).is_empty());
    }

    #[test]
    fn alibi_table_holds_slope_times_key_position() {
        let slopes = alibi_slopes(4);
        let table = alibi_table(&slopes, 3);
        assert_eq!(table.len(), 12);
        for (h, &slope) in slopes.iter().enumerate() {
            for k in 0..3 {
                assert_eq!(table[h * 3 + k], slope * k as f32);
            }
        }
    }
}

#[cfg(test)]
mod load_tests;
