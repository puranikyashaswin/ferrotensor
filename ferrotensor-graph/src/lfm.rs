use crate::model_builder::Architecture;
use crate::paged::{LayerShape, LayerStep, PagedModel, Step};
use crate::{Attention, FuseChoice, FusedMode, KVCacheLayer, Linear, RMSNorm, Tensor, MLP};
use ferrotensor_backend::{ComputeEngine, DType, MemoryCategory, UnifiedTensor};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// LFM2 short-convolution operator: projection, depthwise conv, projection.
#[derive(Clone)]
pub struct Lfm2Conv {
    /// Input projection.
    pub in_proj: Linear,
    /// Depthwise kernel `[dim, 3]`.
    pub conv_weight: Tensor, // [dim, 3]
    /// Bias `[dim]`.
    pub conv_bias: Tensor, // [dim]
    /// Output projection.
    pub out_proj: Linear,
}

impl Lfm2Conv {
    /// Applies the operator to `x`.
    pub fn forward(&self, engine: &ComputeEngine, x: &Tensor) -> Tensor {
        let projected = self.in_proj.forward(engine, x);
        let conv_out = Tensor::conv1d(&projected, &self.conv_weight, &self.conv_bias, engine);
        self.out_proj.forward(engine, &conv_out)
    }

    /// Trainable tensors (weights, then any LoRA adapters).
    pub fn params(&self) -> Vec<Tensor> {
        let mut p = self.in_proj.params();
        p.push(self.conv_weight.clone());
        p.push(self.conv_bias.clone());
        p.extend(self.out_proj.params());
        p
    }

    /// Only the LoRA adapter tensors (what LoRA fine-tuning updates).
    pub fn lora_params(&self) -> Vec<Tensor> {
        let mut p = self.in_proj.lora_params();
        p.extend(self.out_proj.lora_params());
        p
    }

    /// Parameters keyed by Hugging Face-style names under `prefix`.
    pub fn named_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        map.extend(self.in_proj.named_params(&format!("{}.in_proj", prefix)));
        map.insert(format!("{}.conv.weight", prefix), self.conv_weight.clone());
        map.insert(format!("{}.conv.bias", prefix), self.conv_bias.clone());
        map.extend(self.out_proj.named_params(&format!("{}.out_proj", prefix)));
        map
    }

    /// LoRA tensors keyed by name under `prefix`.
    pub fn named_lora_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        map.extend(
            self.in_proj
                .named_params(&format!("{}.in_proj", prefix))
                .into_iter()
                .filter(|(name, _)| name.contains("lora_")),
        );
        map.extend(
            self.out_proj
                .named_params(&format!("{}.out_proj", prefix))
                .into_iter()
                .filter(|(name, _)| name.contains("lora_")),
        );
        map
    }
}

/// The token-mixing operator of an LFM2 block.
#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
pub enum Lfm2LayerOp {
    /// Short convolution.
    Conv(Lfm2Conv),
    /// Grouped-query attention.
    Attention(Attention),
}

/// LFM2 block: `x + op(norm(x))` then `h + mlp(norm(h))`.
///
/// Cloning is cheap and shares every tensor (including gradient slots)
/// with the original.
#[derive(Clone)]
pub struct Lfm2Block {
    /// Norm before the operator.
    pub operator_norm: RMSNorm,
    /// Convolution or attention.
    pub op: Lfm2LayerOp,
    /// Norm before the MLP, or `None` to reuse `operator_norm` when
    /// `parallel_residual` is `true` (Phi).
    pub ffn_norm: Option<RMSNorm>,
    /// Feed-forward.
    pub mlp: MLP,
    /// Multiplier applied to attention and MLP outputs before adding to the
    /// residual stream (`1.0` skips the op).
    pub residual_scale: f32,
    /// When `true` (GPT-NeoX), compute `x + attn(ln1(x)) + mlp(ln2(x))` from
    /// the same residual input instead of sequentially.
    pub parallel_residual: bool,
    /// When `true`, `operator_norm` runs after the operator and `ffn_norm`
    /// after the MLP, both before the residual add (OLMo 2).
    pub post_norm: bool,
}

/// Where the real rows of a batch padded on the right sit in its flattened
/// `[batch * seq]` rows: sequence `s` of length `len_s` holds rows
/// `s * seq + p` for `p < len_s`, in ascending order.
#[derive(Clone)]
struct PackedRows {
    batch: usize,
    seq: usize,
    rows: Arc<[u32]>,
}

impl PackedRows {
    /// The layout of sequences of `lens` real tokens padded to `seq`; `None`
    /// when a length is zero or past `seq`, or when no sequence is padded
    /// (the padded pass then does the same work).
    fn new(seq: usize, lens: &[usize]) -> Option<Self> {
        if lens.iter().any(|&len| len == 0 || len > seq) || lens.iter().all(|&len| len == seq) {
            return None;
        }
        let rows = lens
            .iter()
            .enumerate()
            .flat_map(|(s, &len)| (0..len).map(move |p| u32::try_from(s * seq + p).ok()))
            .collect::<Option<Vec<u32>>>()?;
        Some(Self {
            batch: lens.len(),
            seq,
            rows: rows.into(),
        })
    }

    /// The real row of each of `head_rows`, rows of the padded batch as
    /// [`Lfm2Model::forward_batch_head_rows`] takes them; `None` if one is a
    /// pad.
    fn head_rows(&self, head_rows: &[u32]) -> Option<Vec<u32>> {
        head_rows
            .iter()
            .map(|row| u32::try_from(self.rows.binary_search(row).ok()?).ok())
            .collect()
    }
}

/// Scales `x` by `factor`, returning `x` untouched when `factor == 1.0`.
fn maybe_scale(engine: &ComputeEngine, x: Tensor, factor: f32) -> Tensor {
    if factor == 1.0 {
        x
    } else {
        Tensor::scale(&x, factor, engine)
    }
}

/// `h = x + delta` and the norm of `h`: one kernel for an RMSNorm, two for a
/// LayerNorm (its bias keeps it out of the fused kernel).
fn add_then_norm(
    engine: &ComputeEngine,
    x: &Tensor,
    delta: &Tensor,
    norm: &RMSNorm,
) -> (Tensor, Tensor) {
    if norm.bias.is_none() {
        return Tensor::add_rms_norm(x, delta, &norm.weight, norm.eps, engine);
    }
    let h = Tensor::add(x, delta, engine);
    let normed = norm.forward(engine, &h);
    (h, normed)
}

impl Lfm2Block {
    /// Runs the block; `pos`, `cache` and `mask` are used by attention layers.
    /// No attention dropout (evaluation).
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

    /// [`forward`](Self::forward) with attention dropout seeded by
    /// `dropout_seed` (see [`Attention::forward_with_dropout`]).
    pub fn forward_with_dropout(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        pos: usize,
        cache: Option<&KVCacheLayer>,
        mask: Option<&UnifiedTensor>,
        dropout_seed: Option<u64>,
    ) -> Tensor {
        self.forward_residuals(engine, x, (pos, cache, mask), dropout_seed, false)
    }

    /// [`forward`](Self::forward) that consumes `x`, the input of a decode
    /// step. When `x` is one token against a cache, nothing else holds it and
    /// no gradient is recorded, the output projections add into its buffer
    /// (see [`Attention::forward_residual`]) and the block returns it; any
    /// other call is [`forward`](Self::forward).
    pub(crate) fn forward_owned(
        &self,
        engine: &ComputeEngine,
        x: Tensor,
        (pos, cache, mask): (usize, Option<&KVCacheLayer>, Option<&UnifiedTensor>),
    ) -> Tensor {
        // Nothing else holds the tensor when the caller's handle is the only
        // one; a view of its buffer made earlier would still alias it, so the
        // callers of this method hand over a tensor made for this pass.
        let in_place = cache.is_some()
            && self.residual_scale == 1.0
            && !self.parallel_residual
            && !self.post_norm
            && !ferrotensor_autograd::grad_enabled()
            && !x.requires_grad
            && Arc::strong_count(&x.data) == 1
            && x.data.dtype == DType::FP32
            && matches!(x.data.shape.as_slice(), [1, 1, _]);
        self.forward_residuals(engine, &x, (pos, cache, mask), None, in_place)
    }

    /// Returns the MLP norm for a sequential block.
    #[expect(
        clippy::expect_used,
        reason = "a block without ffn_norm is only allowed with parallel_residual"
    )]
    fn require_ffn_norm(&self) -> &RMSNorm {
        self.ffn_norm
            .as_ref()
            .expect("Lfm2Block without ffn_norm requires parallel_residual")
    }

    /// The block on the rows of a step over a cache in pages (see
    /// [`Attention::forward_paged`]).
    fn forward_paged(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        step: LayerStep<'_>,
    ) -> Result<Tensor, String> {
        if self.post_norm {
            return Err(
                "the cache in pages does not support norms after attention and MLP (OLMo 2)"
                    .to_string(),
            );
        }
        let Lfm2LayerOp::Attention(attn) = &self.op else {
            return Err("a conv block has no key-value cache".to_string());
        };
        let Some(ffn_norm) = &self.ffn_norm else {
            return Err("the cache in pages does not support a block without ffn_norm".to_string());
        };
        let normed = self.operator_norm.forward(engine, x);
        let h = Tensor::add(x, &attn.forward_paged(engine, &normed, step)?, engine);
        let m = ffn_norm.forward(engine, &h);
        Ok(self.mlp.forward_residual(engine, (&m, &h), false))
    }

    /// The block, with the residual adds folded into the output projections
    /// when `in_place` (see [`forward_owned`](Self::forward_owned)).
    fn forward_residuals(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        (pos, cache, mask): (usize, Option<&KVCacheLayer>, Option<&UnifiedTensor>),
        dropout_seed: Option<u64>,
        in_place: bool,
    ) -> Tensor {
        if self.parallel_residual {
            let n = self.operator_norm.forward(engine, x);
            let attn_out = match &self.op {
                Lfm2LayerOp::Conv(conv) => conv.forward(engine, &n),
                Lfm2LayerOp::Attention(attn) => {
                    attn.forward_with_dropout(engine, &n, pos, cache, mask, dropout_seed)
                }
            };
            let mlp_out = match &self.ffn_norm {
                Some(ffn_norm) => {
                    let m = ffn_norm.forward(engine, x);
                    self.mlp.forward(engine, &m)
                }
                None => self.mlp.forward(engine, &n),
            };
            let attn_out = maybe_scale(engine, attn_out, self.residual_scale);
            let mlp_out = maybe_scale(engine, mlp_out, self.residual_scale);
            return Tensor::add(&Tensor::add(&mlp_out, &attn_out, engine), x, engine);
        }
        let ffn_norm = self.require_ffn_norm();
        if self.post_norm {
            let raw_attn = match &self.op {
                Lfm2LayerOp::Conv(conv) => conv.forward(engine, x),
                Lfm2LayerOp::Attention(attn) => {
                    attn.forward_with_dropout(engine, x, pos, cache, mask, dropout_seed)
                }
            };
            let attn_out = self.operator_norm.forward(engine, &raw_attn);
            let attn_out = maybe_scale(engine, attn_out, self.residual_scale);
            let h = Tensor::add(x, &attn_out, engine);
            let raw_mlp = self.mlp.forward(engine, &h);
            let mlp_out = ffn_norm.forward(engine, &raw_mlp);
            let mlp_out = maybe_scale(engine, mlp_out, self.residual_scale);
            return Tensor::add(&h, &mlp_out, engine);
        }
        // Residual 1: x + Op(Norm(x))
        let n = self.operator_norm.forward(engine, x);
        if self.residual_scale == 1.0 {
            let h = match &self.op {
                Lfm2LayerOp::Conv(conv) => Tensor::add(x, &conv.forward(engine, &n), engine),
                Lfm2LayerOp::Attention(attn) => attn.forward_residual(
                    engine,
                    (&n, x),
                    (pos, cache, mask),
                    dropout_seed,
                    in_place,
                ),
            };

            // Residual 2: h + MLP(Norm(h))
            let m = ffn_norm.forward(engine, &h);
            return self.mlp.forward_residual(engine, (&m, &h), in_place);
        }
        let delta = match &self.op {
            Lfm2LayerOp::Conv(conv) => conv.forward(engine, &n),
            Lfm2LayerOp::Attention(attn) => {
                attn.forward_with_dropout(engine, &n, pos, cache, mask, dropout_seed)
            }
        };
        let h = Tensor::add(
            x,
            &Tensor::scale(&delta, self.residual_scale, engine),
            engine,
        );
        let m = ffn_norm.forward(engine, &h);
        let mlp_out = self.mlp.forward(engine, &m);
        Tensor::add(
            &h,
            &Tensor::scale(&mlp_out, self.residual_scale, engine),
            engine,
        )
    }

    /// The block of a pass without a cache, with its two residual adds
    /// folded into the norms that follow them.
    ///
    /// `normed` is `operator_norm(x)` when the previous block already
    /// computed it (`None` computes it here). With `next`, the operator norm
    /// of the following block, the second residual add and that norm run in
    /// one kernel and the second returned tensor is the norm's output, to be
    /// passed as `normed` to the next block. Every value has the bits of
    /// [`forward_with_dropout`](Self::forward_with_dropout) and the autograd
    /// graph is the same; a norm with a bias (LayerNorm) is run apart.
    fn forward_chained(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        normed: Option<Tensor>,
        (pos, mask): (usize, Option<&UnifiedTensor>),
        dropout_seed: Option<u64>,
        next: Option<&RMSNorm>,
    ) -> (Tensor, Option<Tensor>) {
        if self.parallel_residual {
            return (
                self.forward_with_dropout(engine, x, pos, None, mask, dropout_seed),
                None,
            );
        }
        if self.post_norm {
            return (
                self.forward_with_dropout(engine, x, pos, None, mask, dropout_seed),
                None,
            );
        }
        let _ = self.require_ffn_norm();
        let n = normed.unwrap_or_else(|| self.operator_norm.forward(engine, x));
        let delta = match &self.op {
            Lfm2LayerOp::Conv(conv) => conv.forward(engine, &n),
            Lfm2LayerOp::Attention(attn) => {
                attn.forward_with_dropout(engine, &n, pos, None, mask, dropout_seed)
            }
        };
        self.mlp_residual(engine, x, &delta, next)
    }

    /// `h = x + delta`, the MLP of `norm(h)` and `h + mlp`, with each add and
    /// the norm after it in one kernel: see [`forward_chained`](Self::forward_chained).
    fn mlp_residual(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        delta: &Tensor,
        next: Option<&RMSNorm>,
    ) -> (Tensor, Option<Tensor>) {
        let scaled_delta;
        let delta = if self.residual_scale == 1.0 {
            delta
        } else {
            scaled_delta = Tensor::scale(delta, self.residual_scale, engine);
            &scaled_delta
        };
        let (h, m) = add_then_norm(engine, x, delta, self.require_ffn_norm());
        let mlp_out = maybe_scale(engine, self.mlp.forward(engine, &m), self.residual_scale);
        match next {
            Some(next) if next.bias.is_none() => {
                let (out, normed) =
                    Tensor::add_rms_norm(&h, &mlp_out, &next.weight, next.eps, engine);
                (out, Some(normed))
            }
            _ => (Tensor::add(&h, &mlp_out, engine), None),
        }
    }

    /// The block on the real rows `x` (`[rows, hidden]`) of a batch padded
    /// on the right, laid out as `packed` says. Every op runs on the real
    /// rows but RoPE and flash attention, which run on the padded `[batch,
    /// seq]` layout with zeros at the pads (attention is causal, so no real
    /// row attends to a pad; see [`Attention::forward_rows`]). `None` for a
    /// conv block, or for rows that are not `f32`.
    fn forward_packed(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        packed: &PackedRows,
        dropout_seed: Option<u64>,
    ) -> Option<Tensor> {
        Some(
            self.forward_packed_chained(engine, x, (None, None), packed, dropout_seed)?
                .0,
        )
    }

    /// [`forward_packed`](Self::forward_packed) with the residual adds folded
    /// into the norms that follow them, as in
    /// [`forward_chained`](Self::forward_chained): `normed` and `next` are
    /// the block's own operator norm already computed and the next block's
    /// norm, in that order.
    fn forward_packed_chained(
        &self,
        engine: &ComputeEngine,
        x: &Tensor,
        (normed, next): (Option<Tensor>, Option<&RMSNorm>),
        packed: &PackedRows,
        dropout_seed: Option<u64>,
    ) -> Option<(Tensor, Option<Tensor>)> {
        if self.parallel_residual || self.ffn_norm.is_none() || self.post_norm {
            return None;
        }
        let Lfm2LayerOp::Attention(attn) = &self.op else {
            return None;
        };
        let n = normed.unwrap_or_else(|| self.operator_norm.forward(engine, x));
        let layout = (packed.batch, packed.seq, &packed.rows[..]);
        let delta = attn.forward_rows(engine, &n, layout, dropout_seed)?;
        Some(self.mlp_residual(engine, x, &delta, next))
    }

    /// Trainable tensors (weights, then any LoRA adapters).
    pub fn params(&self) -> Vec<Tensor> {
        let mut p = self.operator_norm.params();
        match &self.op {
            Lfm2LayerOp::Conv(c) => p.extend(c.params()),
            Lfm2LayerOp::Attention(a) => p.extend(a.params()),
        }
        if let Some(ffn_norm) = &self.ffn_norm {
            p.extend(ffn_norm.params());
        }
        p.extend(self.mlp.params());
        p
    }

    /// Only the LoRA adapter tensors (what LoRA fine-tuning updates).
    pub fn lora_params(&self) -> Vec<Tensor> {
        let mut p = match &self.op {
            Lfm2LayerOp::Conv(c) => c.lora_params(),
            Lfm2LayerOp::Attention(a) => a.lora_params(),
        };
        p.extend(self.mlp.lora_params());
        p
    }

    /// Parameters keyed by LFM2 names under `prefix` (`operator_norm`,
    /// `ffn_norm`, `feed_forward`); see [`named_params_as`](Self::named_params_as).
    pub fn named_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        self.named_params_as(prefix, Architecture::Lfm2)
    }

    /// Parameters keyed by the names of `arch` under `prefix`. For
    /// [`Architecture::Llama`] these are the Hugging Face Llama names
    /// (`input_layernorm`, `post_attention_layernorm`, `mlp.*`).
    pub fn named_params_as(&self, prefix: &str, arch: Architecture) -> HashMap<String, Tensor> {
        let [op_norm, mlp_norm, mlp] = block_names(arch);
        let mut map = HashMap::new();
        map.extend(
            self.operator_norm
                .named_params(&format!("{}.{op_norm}", prefix)),
        );
        match &self.op {
            Lfm2LayerOp::Conv(c) => map.extend(c.named_params(&format!("{}.conv", prefix))),
            Lfm2LayerOp::Attention(a) => {
                map.extend(a.named_params_as(&format!("{}.self_attn", prefix), attn_names(arch)))
            }
        }
        if let Some(ffn_norm) = &self.ffn_norm {
            map.extend(ffn_norm.named_params(&format!("{}.{mlp_norm}", prefix)));
        }
        map.extend(
            self.mlp
                .named_params_as(&mlp_prefix(prefix, mlp), mlp_names(arch)),
        );
        map
    }

    /// LoRA tensors keyed by LFM2 names under `prefix`; see
    /// [`named_lora_params_as`](Self::named_lora_params_as).
    pub fn named_lora_params(&self, prefix: &str) -> HashMap<String, Tensor> {
        self.named_lora_params_as(prefix, Architecture::Lfm2)
    }

    /// LoRA tensors keyed by the names of `arch` under `prefix`.
    pub fn named_lora_params_as(
        &self,
        prefix: &str,
        arch: Architecture,
    ) -> HashMap<String, Tensor> {
        let [_, _, mlp] = block_names(arch);
        let mut map = match &self.op {
            Lfm2LayerOp::Conv(c) => c.named_lora_params(&format!("{}.conv", prefix)),
            Lfm2LayerOp::Attention(a) => a
                .named_params_as(&format!("{}.self_attn", prefix), attn_names(arch))
                .into_iter()
                .filter(|(name, _)| name.contains("lora_"))
                .collect(),
        };
        map.extend(
            self.mlp
                .named_params_as(&mlp_prefix(prefix, mlp), mlp_names(arch))
                .into_iter()
                .filter(|(name, _)| name.contains("lora_")),
        );
        map
    }
}

/// Block-level module names of `arch`: operator norm, MLP norm, MLP.
fn block_names(arch: Architecture) -> [&'static str; 3] {
    let names = arch.names();
    [names.operator_norm, names.ffn_norm, names.mlp]
}

fn mlp_prefix(prefix: &str, mlp: &str) -> String {
    if mlp.is_empty() {
        prefix.to_string()
    } else {
        format!("{prefix}.{mlp}")
    }
}

/// The names the model gives the query, key, value and output projections of
/// an attention layer of `arch`. Llama and LFM2 models have always used the
/// Llama names here; GPT-2 names the output projection `c_proj`, and the
/// checkpoint's single `c_attn` is already split into the three others.
pub(crate) fn attn_names(arch: Architecture) -> [&'static str; 4] {
    match arch {
        Architecture::Gpt2 => ["q_proj", "k_proj", "v_proj", "c_proj"],
        Architecture::Bloom | Architecture::Falcon | Architecture::GptNeoX | Architecture::Phi => {
            ["q_proj", "k_proj", "v_proj", "dense"]
        }
        Architecture::GptNeo | Architecture::Opt => arch.names().attn_proj,
        Architecture::Llama
        | Architecture::Lfm2
        | Architecture::Olmo2
        | Architecture::StableLm
        | Architecture::Starcoder2 => ["q_proj", "k_proj", "v_proj", "o_proj"],
    }
}

/// The names the model gives the gate, up and down projections of an MLP of
/// `arch`: the Llama names for Llama and LFM2 models (as always), and the
/// names of the family table for BLOOM, Falcon, GPT-2, GPT-Neo, GPT-NeoX, OPT,
/// Phi and StarCoder2, whose gate name is empty and unused.
pub(crate) fn mlp_names(arch: Architecture) -> [&'static str; 3] {
    match arch {
        Architecture::Bloom
        | Architecture::Falcon
        | Architecture::Gpt2
        | Architecture::GptNeo
        | Architecture::GptNeoX
        | Architecture::Opt
        | Architecture::Phi
        | Architecture::Starcoder2 => arch.names().mlp_proj,
        Architecture::Llama | Architecture::Lfm2 | Architecture::Olmo2 | Architecture::StableLm => {
            ["gate_proj", "up_proj", "down_proj"]
        }
    }
}

/// Pairs of (Hugging Face Llama name, name earlier releases used) for the
/// block modules whose names changed for Llama-style models.
const LLAMA_RENAMES: [(&str, &str); 3] = [
    (".input_layernorm.", ".operator_norm."),
    (".post_attention_layernorm.", ".ffn_norm."),
    (".mlp.", ".feed_forward."),
];

/// The name a Llama-style parameter had before Ferrotensor used Hugging
/// Face names for Llama blocks, or `None` when the name did not change
/// (attention projections, `lm_head`, embeddings, the final norm, and every
/// LFM2 name).
///
/// `model.layers.0.mlp.gate_proj.lora_A.weight` was
/// `model.layers.0.feed_forward.gate_proj.lora_A.weight`.
pub fn legacy_llama_name(name: &str) -> Option<String> {
    if !name.starts_with("model.layers.") {
        return None;
    }
    LLAMA_RENAMES
        .iter()
        .find(|(new, _)| name.contains(new))
        .map(|(new, old)| name.replacen(new, old, 1))
}

/// The inverse of [`legacy_llama_name`]: the Hugging Face Llama name of a
/// parameter named the old way, or `None` when `name` is not an old
/// Llama-block name.
pub fn llama_name_from_legacy(name: &str) -> Option<String> {
    if !name.starts_with("model.layers.") {
        return None;
    }
    LLAMA_RENAMES
        .iter()
        .find(|(_, old)| name.contains(old))
        .map(|(new, old)| name.replacen(old, new, 1))
}

impl Lfm2Block {
    /// The block's projections: the operator's, then the MLP's.
    fn linears(&self) -> Vec<&Linear> {
        let mut found: Vec<&Linear> = match &self.op {
            Lfm2LayerOp::Attention(a) => vec![&a.q_proj, &a.k_proj, &a.v_proj, &a.o_proj],
            Lfm2LayerOp::Conv(c) => vec![&c.in_proj, &c.out_proj],
        };
        found.extend(self.mlp.gate_proj.iter());
        found.push(&self.mlp.up_proj);
        found.push(&self.mlp.down_proj);
        found
    }

    /// [`linears`](Self::linears), mutable.
    fn linears_mut(&mut self) -> Vec<&mut Linear> {
        let mut found: Vec<&mut Linear> = match &mut self.op {
            Lfm2LayerOp::Attention(a) => {
                vec![&mut a.q_proj, &mut a.k_proj, &mut a.v_proj, &mut a.o_proj]
            }
            Lfm2LayerOp::Conv(c) => vec![&mut c.in_proj, &mut c.out_proj],
        };
        found.extend(self.mlp.gate_proj.iter_mut());
        found.push(&mut self.mlp.up_proj);
        found.push(&mut self.mlp.down_proj);
        found
    }
}

/// Whether `linear` gets an f16 copy of its weight: a trainable f32 matrix
/// without an adapter and with an even number of values (the f16 store
/// packs pairs).
fn wants_half_copy(linear: &Linear) -> bool {
    let values: usize = linear.weight.data.shape.iter().product();
    linear.weight.requires_grad
        && linear.lora.is_none()
        && linear.weight.data.dtype == DType::FP32
        && linear.weight.data.shape.len() == 2
        && values > 0
        && values.is_multiple_of(2)
}

/// A decoder-only language model: LFM2 (mixed conv/attention blocks) or
/// Llama-style (every block is attention), as built by
/// [`Lfm2ModelBuilder`](crate::model_builder::Lfm2ModelBuilder).
pub struct Lfm2Model {
    /// Embedding table `[vocab, hidden]`. Frozen unless
    /// [`with_trainable_embedding`](Self::with_trainable_embedding) is set.
    pub embed_tokens: Tensor,
    /// Optional norm applied right after the embedding (neither Llama nor
    /// Hugging Face LFM2 use one; LFM2's `embedding_norm` is its final norm).
    pub embedding_norm: Option<RMSNorm>,
    /// Learned position embeddings `[positions, hidden]`, added to the token
    /// embeddings (GPT-2, OPT); `None` for a model that rotates q and k with RoPE.
    /// Frozen unless a call of
    /// [`with_trainable_base_weights`](Self::with_trainable_base_weights)
    /// selects it.
    pub embed_positions: Option<Tensor>,
    /// Offset added to each position index before reading
    /// [`embed_positions`](Self::embed_positions) (0 for GPT-2, 2 for OPT).
    pub embed_positions_offset: usize,
    /// Blocks.
    pub layers: Vec<Lfm2Block>,
    /// Final norm.
    pub norm_f: RMSNorm,
    /// Projection to vocabulary logits.
    pub lm_head: Linear,
    /// Multiplier applied to token embeddings (`1.0` skips the op).
    pub embedding_scale: f32,
    /// Multiplier applied to `lm_head` logits (`1.0` skips the op).
    pub logits_scale: f32,
    /// Host copy of `embed_tokens` for the embedding lookup, which runs on
    /// the CPU: given by the model builder from the checkpoint (rounded to f16
    /// when the GPU table is f16), or else read back from the GPU once on
    /// first use. It equals the GPU table, widened. Unused while the table
    /// trains.
    embed_host: RefCell<Option<Vec<f32>>>,
    /// Naming family of [`named_params`](Self::named_params).
    architecture: Architecture,
    /// Recompute each block in backward instead of keeping its activations
    /// (see [`with_block_checkpointing`](Self::with_block_checkpointing)).
    checkpoint_blocks: bool,
}

impl Lfm2Model {
    /// Bytes that the first paged step will copy out of fused QKV decode groups
    /// and keep on the GPU (zero when decode fusion is off or already restored).
    #[must_use]
    pub fn paged_split_copy_bytes(&self) -> u64 {
        self.layers
            .iter()
            .filter_map(|l| match &l.op {
                Lfm2LayerOp::Attention(a) => a.fused.decode.pending_restore_bytes(),
                Lfm2LayerOp::Conv(_) => None,
            })
            .sum()
    }

    /// Assemble a model from its parts. Parameters get LFM2 names until
    /// [`with_architecture`](Self::with_architecture) says otherwise, and
    /// `embed_tokens` is frozen until
    /// [`with_trainable_embedding`](Self::with_trainable_embedding).
    pub fn new(
        embed_tokens: Tensor,
        embedding_norm: Option<RMSNorm>,
        layers: Vec<Lfm2Block>,
        norm_f: RMSNorm,
        lm_head: Linear,
    ) -> Self {
        Self {
            embed_tokens: Tensor {
                requires_grad: false,
                ..embed_tokens
            },
            embedding_norm,
            embed_positions: None,
            embed_positions_offset: 0,
            layers,
            norm_f,
            lm_head,
            embedding_scale: 1.0,
            logits_scale: 1.0,
            embed_host: RefCell::new(None),
            architecture: Architecture::Lfm2,
            checkpoint_blocks: false,
        }
    }

    /// Sets the multiplier applied to token embeddings (`1.0` skips the op).
    pub fn with_embedding_scale(mut self, scale: f32) -> Self {
        self.embedding_scale = scale;
        self
    }

    /// Sets the multiplier applied to `lm_head` logits (`1.0` skips the op).
    pub fn with_logits_scale(mut self, scale: f32) -> Self {
        self.logits_scale = scale;
        self
    }

    /// Applies any post-head logit scaling (`logits * logits_scale`), leaving
    /// `logits` untouched when `logits_scale == 1.0`.
    pub fn finish_logits(&self, engine: &ComputeEngine, logits: Tensor) -> Tensor {
        maybe_scale(engine, logits, self.logits_scale)
    }

    /// Adds learned position embeddings `table` (`[positions, hidden]`), which
    /// the model adds to the token embeddings at positions `start..start + seq`
    /// of each pass, as GPT-2 does. The table is frozen.
    pub fn with_learned_positions(self, table: Tensor) -> Self {
        self.with_learned_positions_offset(table, 0)
    }

    /// Adds learned position embeddings `table` (`[usable + offset, hidden]`)
    /// with row `p + offset` for position `p` (2 for OPT). The table is frozen.
    pub fn with_learned_positions_offset(mut self, table: Tensor, offset: usize) -> Self {
        self.embed_positions = Some(Tensor {
            requires_grad: false,
            ..table
        });
        self.embed_positions_offset = offset;
        self
    }

    /// Set the family whose parameter names [`named_params`](Self::named_params)
    /// and [`named_lora_params`](Self::named_lora_params) use: Hugging Face
    /// Llama names for [`Architecture::Llama`], LFM2 names otherwise.
    /// [`Lfm2ModelBuilder`](crate::model_builder::Lfm2ModelBuilder) sets it
    /// from the checkpoint's config.
    pub fn with_architecture(mut self, architecture: Architecture) -> Self {
        self.architecture = architecture;
        self
    }

    /// The naming family set by [`with_architecture`](Self::with_architecture).
    pub fn architecture(&self) -> Architecture {
        self.architecture
    }

    /// Keep only each block's input during training and recompute the block
    /// in backward (gradient checkpointing per block). The activations kept
    /// for backward shrink from every block's internals to one tensor per
    /// block plus the internals of the one block being recomputed; the cost
    /// is a second forward pass through every block during backward.
    /// Printed losses and gradient norms are unchanged in the measured runs.
    /// Applies to [`forward`](Self::forward) without a
    /// KV cache and to [`forward_batch`](Self::forward_batch). Off by default.
    pub fn with_block_checkpointing(mut self, on: bool) -> Self {
        self.checkpoint_blocks = on;
        self
    }

    /// Whether [`with_block_checkpointing`](Self::with_block_checkpointing) is on.
    pub fn block_checkpointing(&self) -> bool {
        self.checkpoint_blocks
    }

    /// Let `embed_tokens` receive a gradient (it is frozen otherwise, even
    /// when the other base weights train). While it trains, every lookup
    /// gathers its rows on the GPU, so it sees each optimizer step; the host
    /// copy is dropped. A tied `lm_head` that read the table does not
    /// follow it from then on: it keeps the f16 values it had.
    ///
    /// A frozen table the builder stored as f16 is uploaded again as f32
    /// from the host copy, so `embed_tokens.data` is a new buffer: take the
    /// parameters to train after this call, not before.
    ///
    /// # Errors
    /// When that upload needs a readback of the table and the readback fails.
    pub fn with_trainable_embedding(mut self, on: bool) -> Result<Self, String> {
        if on {
            self.widen_embedding_table()?;
        }
        self.embed_tokens.requires_grad = on;
        if on {
            self.clear_host_embeddings();
        }
        Ok(self)
    }

    /// Replaces an f16 `embed_tokens` by an f32 upload of the same values,
    /// the type the gather kernel and the optimizer need.
    ///
    /// # Errors
    /// When the table has to be read back from the GPU and the readback fails.
    fn widen_embedding_table(&mut self) -> Result<(), String> {
        if self.embed_tokens.data.dtype != DType::FP16 {
            return Ok(());
        }
        let ctx = self.embed_tokens.ctx.clone();
        let host = self.embed_host.borrow().clone();
        let values = match host {
            Some(host) => host,
            None => self.read_table(&ctx)?,
        };
        let shape = self.embed_tokens.data.shape.clone();
        self.embed_tokens.data = Arc::new(UnifiedTensor::new(&ctx, &values, &shape));
        Ok(())
    }

    /// Let only the base weights whose [`named_params`](Self::named_params)
    /// name `trains` accepts receive a gradient, and freeze the others; LoRA
    /// adapters keep their setting. A selected embedding trains as with
    /// [`with_trainable_embedding`](Self::with_trainable_embedding), which
    /// replaces an f16 table by a new f32 buffer: take the parameters to train
    /// (`named_params`) after this call, not before, or they point at the old
    /// buffer, which an optimizer refuses.
    ///
    /// # Errors
    /// As [`with_trainable_embedding`](Self::with_trainable_embedding).
    pub fn with_trainable_base_weights(
        mut self,
        trains: impl Fn(&str) -> bool,
    ) -> Result<Self, String> {
        // A frozen tied head shares the embedding table's buffer, which would
        // make the two train together: the head gets a copy of its own first,
        // when either of them is selected. A head built shared stays.
        if trains("lm_head.weight") || trains("model.embed_tokens.weight") {
            self.untie_head()?;
        }
        // Matched by buffer, so the names are those of `named_params` alone.
        let trainable: HashSet<*const UnifiedTensor> = self
            .named_params()
            .iter()
            .filter(|(name, _)| trains(name))
            .map(|(_, tensor)| Arc::as_ptr(&tensor.data))
            .collect();
        let mut weights = vec![
            &mut self.embed_tokens,
            &mut self.norm_f.weight,
            &mut self.lm_head.weight,
        ];
        // One borrow of the norm gives both its weight and its bias.
        if let Some(norm) = &mut self.embedding_norm {
            weights.push(&mut norm.weight);
            weights.extend(norm.bias.iter_mut());
        }
        weights.extend(self.norm_f.bias.iter_mut());
        weights.extend(self.embed_positions.iter_mut());
        weights.extend(self.lm_head.bias.iter_mut());
        for layer in &mut self.layers {
            let mlp = &mut layer.mlp;
            weights.extend([
                &mut layer.operator_norm.weight,
                &mut mlp.up_proj.weight,
                &mut mlp.down_proj.weight,
            ]);
            let mut biases = vec![
                &mut layer.operator_norm.bias,
                &mut mlp.up_proj.bias,
                &mut mlp.down_proj.bias,
            ];
            if let Some(ffn_norm) = &mut layer.ffn_norm {
                weights.push(&mut ffn_norm.weight);
                biases.push(&mut ffn_norm.bias);
            }
            if let Some(gate) = &mut mlp.gate_proj {
                weights.push(&mut gate.weight);
                biases.push(&mut gate.bias);
            }
            match &mut layer.op {
                Lfm2LayerOp::Attention(a) => {
                    weights.extend([
                        &mut a.q_proj.weight,
                        &mut a.k_proj.weight,
                        &mut a.v_proj.weight,
                        &mut a.o_proj.weight,
                    ]);
                    weights.extend(
                        [&mut a.q_norm, &mut a.k_norm]
                            .into_iter()
                            .flatten()
                            .map(|n| &mut n.weight),
                    );
                    biases.extend([
                        &mut a.q_proj.bias,
                        &mut a.k_proj.bias,
                        &mut a.v_proj.bias,
                        &mut a.o_proj.bias,
                    ]);
                }
                Lfm2LayerOp::Conv(c) => {
                    weights.extend([
                        &mut c.in_proj.weight,
                        &mut c.conv_weight,
                        &mut c.conv_bias,
                        &mut c.out_proj.weight,
                    ]);
                    biases.extend([&mut c.in_proj.bias, &mut c.out_proj.bias]);
                }
            }
            weights.extend(biases.into_iter().flatten());
        }
        for weight in weights {
            weight.requires_grad = trainable.contains(&Arc::as_ptr(&weight.data));
        }
        let embedding = self.embed_tokens.requires_grad;
        self.with_trainable_embedding(embedding)
    }

    /// Gives a tied head a `[hidden, vocab]` f16 copy of its own, as a model
    /// built with a trainable or quantized head has one. The head of a frozen
    /// f16 tied model reads the embedding table instead, and the steps that
    /// train or replace the head's weight need it as its own tensor. A head
    /// that is not tied is left as it is, and so is a head that shares the
    /// table's gradient ([`Linear::shared`]): it is meant to train as one
    /// tensor with the table.
    ///
    /// # Errors
    /// When the head's table cannot be read back from the GPU.
    pub fn untie_head(&mut self) -> Result<(), String> {
        // A frozen tied head has a gradient slot of its own, so only a
        // shared head matches the table's.
        let shared = Arc::ptr_eq(&self.lm_head.weight.grad, &self.embed_tokens.grad);
        if !self.lm_head.transposed || shared {
            return Ok(());
        }
        let ctx = self.embed_tokens.ctx.clone();
        let _tag = ctx.memory().scope(MemoryCategory::BaseWeights);
        let table = self.lm_head.weight.data.clone();
        let values = pollster::block_on(table.to_vec_widened(&ctx))
            .map_err(|e| format!("reading the tied head back: {e}"))?;
        let [vocab, hidden] = table.shape[..] else {
            return Err(format!("the tied head is not 2-D: {:?}", table.shape));
        };
        let copy = UnifiedTensor::from_f32_transposed(&ctx, &values, vocab, hidden, table.dtype);
        self.lm_head.weight = Tensor::frozen(ctx.clone(), copy);
        self.lm_head.transposed = false;
        Ok(())
    }

    /// Drop the host copy of `embed_tokens`, so the next lookup reads the
    /// table back from the GPU. Call it after writing new values into
    /// `embed_tokens`, such as trained weights loaded from a file.
    pub fn clear_host_embeddings(&self) {
        *self.embed_host.borrow_mut() = None;
    }

    /// Runs `layer` on `x`, checkpointed when enabled and no cache is used.
    ///
    /// The replay in backward runs the same block (a clone sharing every
    /// weight and gradient slot) on the same input, position and mask, and
    /// attention dropout uses the same seed: `dropout_seed` is a value
    /// computed once by the caller before the first pass and moved into the
    /// replay closure, so the replay draws exactly the first pass's masks and
    /// recomputes exactly what the first pass computed.
    #[allow(clippy::too_many_arguments)]
    #[expect(
        clippy::expect_used,
        reason = "the closure passed to checkpoint_with_params returns exactly one tensor"
    )]
    fn run_block(
        &self,
        layer: &Lfm2Block,
        engine: &ComputeEngine,
        x: &Tensor,
        pos: usize,
        cache: Option<&KVCacheLayer>,
        mask: Option<&UnifiedTensor>,
        dropout_seed: Option<u64>,
    ) -> Tensor {
        if !self.checkpoint_blocks || cache.is_some() {
            return layer.forward_with_dropout(engine, x, pos, cache, mask, dropout_seed);
        }
        let block = layer.clone();
        let params = block.params();
        let mask = mask.cloned();
        ferrotensor_autograd::checkpoint_with_params(
            vec![x.clone()],
            &params,
            move |inputs, eng| {
                vec![block.forward_with_dropout(
                    eng,
                    &inputs[0],
                    pos,
                    None,
                    mask.as_ref(),
                    dropout_seed,
                )]
            },
            engine,
        )
        .pop()
        .expect("a checkpointed block returns one tensor")
    }

    /// Whether every block is attention, so incremental decoding with a
    /// [`KVCache`](crate::KVCache) is exact (conv blocks keep no state).
    pub fn supports_kv_cache(&self) -> bool {
        self.layers
            .iter()
            .all(|l| matches!(l.op, Lfm2LayerOp::Attention(_)))
    }

    /// Whether the linear weights are stored at 8 bits
    /// ([`Lfm2ModelBuilder::with_q8_weights`](crate::model_builder::Lfm2ModelBuilder::with_q8_weights)
    /// stores every one, `lm_head` included, so the head tells).
    pub fn has_q8_weights(&self) -> bool {
        self.lm_head.weight.data.dtype == DType::Q8
    }

    /// An empty KV cache for sequences of up to `max_seq` tokens, or `None`
    /// when [`supports_kv_cache`](Self::supports_kv_cache) is false.
    pub fn new_kv_cache(&self, max_seq: usize) -> Option<crate::KVCache> {
        self.kv_cache_layers(max_seq, |_| false)
    }

    /// [`new_kv_cache`](Self::new_kv_cache) with the stored type of `dtype`.
    ///
    /// With [`KvCacheDtype::F16`](crate::KvCacheDtype::F16) a layer is kept in
    /// f16 when the split decode kernel can read its shape and this device
    /// can build the kernels
    /// ([`kv_cache_f16_ready`](ComputeEngine::kv_cache_f16_ready)); any other
    /// layer stays f32, so the cache is still correct on every device.
    pub fn new_kv_cache_with(
        &self,
        engine: &ComputeEngine,
        max_seq: usize,
        dtype: crate::KvCacheDtype,
    ) -> Option<crate::KVCache> {
        let ctx = &self.embed_tokens.ctx;
        self.kv_cache_layers(max_seq, |a| {
            dtype == crate::KvCacheDtype::F16
                && engine.kv_cache_f16_ready(ctx, (a.n_heads, a.num_kv_heads, a.head_dim))
        })
    }

    /// The layers of a cache; `half` says per attention layer whether it is f16.
    fn kv_cache_layers(
        &self,
        max_seq: usize,
        half: impl Fn(&Attention) -> bool,
    ) -> Option<crate::KVCache> {
        if !self.supports_kv_cache() {
            return None;
        }
        let ctx = &self.embed_tokens.ctx;
        let layers = self
            .layers
            .iter()
            .filter_map(|l| match &l.op {
                Lfm2LayerOp::Attention(a) => {
                    let shape = [1, max_seq, a.num_kv_heads * a.head_dim];
                    let make = |f16: bool| {
                        if f16 {
                            UnifiedTensor::zeros_f16(ctx, &shape)
                        } else {
                            UnifiedTensor::zeros(ctx, &shape)
                        }
                    };
                    let f16 = half(a);
                    Some(crate::KVCacheLayer {
                        key: make(f16),
                        value: make(f16),
                    })
                }
                Lfm2LayerOp::Conv(_) => None,
            })
            .collect();
        Some(crate::KVCache { layers })
    }

    /// Logits `[1, seq, vocab]` for `input_ids`, the first of which is at `pos`.
    /// No attention dropout (evaluation and generation).
    pub fn forward(
        &self,
        engine: &ComputeEngine,
        input_ids: &[u32],
        pos: usize,
        cache: Option<&mut crate::KVCache>,
        mask: Option<&UnifiedTensor>,
    ) -> Tensor {
        self.forward_with_dropout(engine, input_ids, pos, cache, mask, None)
    }

    /// [`forward`](Self::forward) for training: with `Some(step_seed)`, layer
    /// `i` applies attention dropout with seed
    /// [`layer_seed`](crate::dropout::layer_seed)`(step_seed, i)`, so the
    /// masks are a pure function of the step seed and the layer index.
    pub fn forward_with_dropout(
        &self,
        engine: &ComputeEngine,
        input_ids: &[u32],
        pos: usize,
        cache: Option<&mut crate::KVCache>,
        mask: Option<&UnifiedTensor>,
        dropout_seed: Option<u64>,
    ) -> Tensor {
        let x = self.blocks_output(engine, input_ids, pos, cache, mask, dropout_seed);
        // Final norm and head.
        let x = self.norm_f.forward(engine, &x);
        let logits = self.lm_head.forward(engine, &x);
        self.finish_logits(engine, logits)
    }

    /// [`forward_with_dropout`](Self::forward_with_dropout) at position 0
    /// without a cache, with the final norm and `lm_head` run only on the
    /// positions `head_rows`: logits `[head_rows.len(), vocab]`, row `i` the
    /// logits of position `head_rows[i]`. The vocab-sized matmul of the other
    /// positions, forward and backward, is skipped, and they get no gradient
    /// from the head, as when their loss is zero. `head_rows` must not be
    /// empty.
    pub fn forward_head_rows(
        &self,
        engine: &ComputeEngine,
        input_ids: &[u32],
        dropout_seed: Option<u64>,
        head_rows: &[u32],
    ) -> Tensor {
        let x = self.blocks_output(engine, input_ids, 0, None, None, dropout_seed);
        self.head_on_rows(engine, x, head_rows)
    }

    /// The logits of the last of `input_ids` (one row of `vocab` values), the
    /// first of which is at `pos`, with the final norm and `lm_head` run on
    /// that position alone: a cached prefill skips the vocab-sized matmul and
    /// the logits buffer of every other prompt row. The keys and values of all
    /// of `input_ids` still join `cache`. A single id has no other row to
    /// skip and takes the plain head, which saves the gather on every decode
    /// step. `input_ids` must not be empty.
    pub fn forward_last_row(
        &self,
        engine: &ComputeEngine,
        input_ids: &[u32],
        pos: usize,
        cache: Option<&mut crate::KVCache>,
    ) -> Tensor {
        let x = self.blocks_output(engine, input_ids, pos, cache, None, None);
        match input_ids.len() {
            0 | 1 => {
                let logits = self
                    .lm_head
                    .forward(engine, &self.norm_f.forward(engine, &x));
                self.finish_logits(engine, logits)
            }
            n => self.head_on_rows(engine, x, &[(n - 1) as u32]),
        }
    }

    /// The embedding and every block: hidden states `[1, seq, hidden]`.
    fn blocks_output(
        &self,
        engine: &ComputeEngine,
        input_ids: &[u32],
        pos: usize,
        cache: Option<&mut crate::KVCache>,
        mask: Option<&UnifiedTensor>,
        dropout_seed: Option<u64>,
    ) -> Tensor {
        let ctx = self.embed_tokens.ctx.clone();

        // 1. Embedding
        // Note: Generic Embedding.forward usually handles this, manual here for LFM specific
        let x = self.embed(engine, &ctx, &[input_ids], pos);

        // 2. Layers
        self.run_blocks(engine, x, pos, cache, mask, dropout_seed)
    }

    /// Every block, from the embedding output `x` whose first position is `pos`.
    fn run_blocks(
        &self,
        engine: &ComputeEngine,
        mut x: Tensor,
        pos: usize,
        cache: Option<&mut crate::KVCache>,
        mask: Option<&UnifiedTensor>,
        dropout_seed: Option<u64>,
    ) -> Tensor {
        let mut normed = None;
        for (i, layer) in self.layers.iter().enumerate() {
            let layer_cache = cache.as_ref().map(|c| &c.layers[i]);
            let seed = dropout_seed.map(|s| crate::dropout::layer_seed(s, i));
            x = match layer_cache {
                // Decoding: the hidden state is this pass's own, so the block
                // may add into it. `run_block` does no more than the block
                // for a pass with a cache.
                Some(c) => layer.forward_owned(engine, x, (pos, Some(c), mask)),
                None => {
                    let (out, next) =
                        self.run_block_chained(i, engine, &x, normed.take(), (pos, mask), seed);
                    normed = next;
                    out
                }
            };
        }
        x
    }

    /// [`run_block`](Self::run_block) for block `i` of a pass without a cache,
    /// with the residual add that ends the block folded into the operator
    /// norm of block `i + 1`: `normed` is that norm for this block's input,
    /// when the block before it computed it, and the second value is the
    /// norm for the next block's input. A checkpointed block keeps its own
    /// boundary and computes both norms apart.
    fn run_block_chained(
        &self,
        i: usize,
        engine: &ComputeEngine,
        x: &Tensor,
        normed: Option<Tensor>,
        (pos, mask): (usize, Option<&UnifiedTensor>),
        dropout_seed: Option<u64>,
    ) -> (Tensor, Option<Tensor>) {
        let layer = &self.layers[i];
        if self.checkpoint_blocks {
            return (
                self.run_block(layer, engine, x, pos, None, mask, dropout_seed),
                None,
            );
        }
        let next = self
            .layers
            .get(i + 1)
            .filter(|l| !l.post_norm)
            .map(|l| &l.operator_norm);
        layer.forward_chained(engine, x, normed, (pos, mask), dropout_seed, next)
    }

    /// Whether [`forward_token_buffer`](Self::forward_token_buffer) can run
    /// here: the embedding table is f32 or f16 and this device can gather
    /// from it (an f16 table needs a kernel that is compiled on the first
    /// call), and the model has no learned position embeddings (GPT-2), whose
    /// rows the host would have to look up.
    pub fn supports_token_buffer(&self, engine: &ComputeEngine) -> bool {
        self.embed_positions.is_none()
            && self.embed_tokens.data.shape.len() == 2
            && engine.embedding_gather_ready(&self.embed_tokens.ctx, self.embed_tokens.data.dtype)
    }

    /// The logits `[1, vocab]` of the one token whose id is the first `u32` of
    /// `token`, a GPU buffer such as the output of
    /// [`argmax_rows`](ComputeEngine::argmax_rows), at position `pos`. The row
    /// of the embedding table is gathered on the GPU, so the id never reaches
    /// the host and the pass can be recorded before the step that produced
    /// the id has finished. The values equal those of
    /// [`forward_last_row`](Self::forward_last_row) with that id.
    ///
    /// # Errors
    /// When the gather cannot run: see
    /// [`supports_token_buffer`](Self::supports_token_buffer).
    pub fn forward_token_buffer(
        &self,
        engine: &ComputeEngine,
        token: &UnifiedTensor,
        pos: usize,
        cache: Option<&mut crate::KVCache>,
    ) -> Result<Tensor, String> {
        if self.embed_positions.is_some() || self.embed_tokens.data.shape.len() != 2 {
            return Err("this model cannot take its token id from a GPU buffer".to_string());
        }
        let ctx = self.embed_tokens.ctx.clone();
        let hidden = self.embed_tokens.data.shape[1];
        let gathered = UnifiedTensor::empty(&ctx, &[1, 1, hidden]);
        engine.embedding_gather_table(&ctx, &self.embed_tokens.data, token, &gathered)?;
        let mut x = Tensor::frozen(ctx, gathered);
        x = maybe_scale(engine, x, self.embedding_scale);
        if let Some(norm) = &self.embedding_norm {
            x = norm.forward(engine, &x);
        }
        let x = self.run_blocks(engine, x, pos, cache, None, None);
        let logits = self
            .lm_head
            .forward(engine, &self.norm_f.forward(engine, &x));
        Ok(self.finish_logits(engine, logits))
    }

    /// Logits `[head_rows.len(), vocab]` of the positions `head_rows` of the
    /// flattened hidden states `x`. Positions are gathered before the final
    /// norm, which works on each row alone, so the values are those of the
    /// full computation. An `x` that is not `f32` is normed and projected
    /// whole and its logits, which are `f32`, are gathered instead.
    fn head_on_rows(&self, engine: &ComputeEngine, x: Tensor, head_rows: &[u32]) -> Tensor {
        if let Some(rows) = Tensor::gather_rows(&x, head_rows, engine) {
            let rows = self.norm_f.forward(engine, &rows);
            let logits = self.lm_head.forward(engine, &rows);
            return self.finish_logits(engine, logits);
        }
        let logits = self
            .lm_head
            .forward(engine, &self.norm_f.forward(engine, &x));
        let logits = self.finish_logits(engine, logits);
        Tensor::gather_rows(&logits, head_rows, engine).unwrap_or(logits)
    }

    /// Whether [`forward_head_input`](Self::forward_head_input) can give the
    /// hidden states of a non-empty pass: they are always `f32` (an `f16`
    /// table or weight is only a storage format, see
    /// [`DType`](ferrotensor_backend::DType)), so this is true unless the
    /// model has no hidden size. A caller that picks the chunked head asks
    /// this before it runs the blocks, so the blocks run once.
    pub fn supports_head_input(&self) -> bool {
        self.embed_tokens
            .data
            .shape
            .last()
            .is_some_and(|&hidden| hidden > 0)
    }

    /// What `lm_head` projects in [`forward_with_dropout`](Self::forward_with_dropout)
    /// (or in [`forward_head_rows`](Self::forward_head_rows) with `Some`
    /// `head_rows`): the final-normed hidden states `[rows, hidden]`, before
    /// the vocab-sized matmul. A loss that runs the head over chunks of rows
    /// projects them itself and never forms all the logits at once.
    ///
    /// `None` when the rows cannot be gathered: an empty `head_rows`, or
    /// hidden states that are not `f32` (see
    /// [`supports_head_input`](Self::supports_head_input)).
    pub fn forward_head_input(
        &self,
        engine: &ComputeEngine,
        input_ids: &[u32],
        dropout_seed: Option<u64>,
        head_rows: Option<&[u32]>,
    ) -> Option<Tensor> {
        let x = self.blocks_output(engine, input_ids, 0, None, None, dropout_seed);
        self.head_input(engine, x, head_rows)
    }

    /// [`forward_head_input`](Self::forward_head_input) for the equally long
    /// `rows` of [`forward_batch_with_dropout`](Self::forward_batch_with_dropout).
    ///
    /// # Panics
    /// As [`forward_batch`](Self::forward_batch).
    pub fn forward_batch_head_input(
        &self,
        engine: &ComputeEngine,
        rows: &[&[u32]],
        dropout_seed: Option<u64>,
        head_rows: Option<&[u32]>,
    ) -> Option<Tensor> {
        let x = self.batch_blocks_output(engine, rows, dropout_seed);
        self.head_input(engine, x, head_rows)
    }

    /// The flattened hidden states `x` (or its `head_rows`), normed, as
    /// `[rows, hidden]`; see [`forward_head_input`](Self::forward_head_input).
    fn head_input(
        &self,
        engine: &ComputeEngine,
        x: Tensor,
        head_rows: Option<&[u32]>,
    ) -> Option<Tensor> {
        let rows = match head_rows {
            Some(rows) => Tensor::gather_rows(&x, rows, engine)?,
            None if x.data.dtype == ferrotensor_backend::DType::FP32 => Tensor::reshape_2d(&x),
            None => return None,
        };
        Some(self.norm_f.forward(engine, &rows))
    }

    /// Whether [`forward_batch`](Self::forward_batch) can run: every block is
    /// attention (conv blocks would mix the sequences of a batch).
    pub fn supports_batching(&self) -> bool {
        self.supports_kv_cache()
    }

    /// Logits `[batch, seq, vocab]` for equally long `rows` of token ids,
    /// each starting at position 0, in one pass. Pad shorter sequences on
    /// the right: attention is causal, so real tokens never see the padding.
    ///
    /// # Panics
    /// If the rows differ in length, or if
    /// [`supports_batching`](Self::supports_batching) is false.
    pub fn forward_batch(&self, engine: &ComputeEngine, rows: &[&[u32]]) -> Tensor {
        self.forward_batch_with_dropout(engine, rows, None)
    }

    /// [`forward_batch`](Self::forward_batch) with attention dropout, seeded
    /// as in [`forward_with_dropout`](Self::forward_with_dropout). Each row
    /// of the batch gets its own mask.
    pub fn forward_batch_with_dropout(
        &self,
        engine: &ComputeEngine,
        rows: &[&[u32]],
        dropout_seed: Option<u64>,
    ) -> Tensor {
        let x = self.batch_blocks_output(engine, rows, dropout_seed);
        let x = self.norm_f.forward(engine, &x);
        let logits = self.lm_head.forward(engine, &x);
        self.finish_logits(engine, logits)
    }

    /// [`forward_batch_with_dropout`](Self::forward_batch_with_dropout) with
    /// the final norm and `lm_head` run only on the positions `head_rows`
    /// of the batch's flattened `[batch * seq]` rows (sequence `s`, position
    /// `p` is row `s * seq + p`): logits `[head_rows.len(), vocab]`, as
    /// [`forward_head_rows`](Self::forward_head_rows).
    ///
    /// # Panics
    /// As [`forward_batch`](Self::forward_batch).
    pub fn forward_batch_head_rows(
        &self,
        engine: &ComputeEngine,
        rows: &[&[u32]],
        dropout_seed: Option<u64>,
        head_rows: &[u32],
    ) -> Tensor {
        let x = self.batch_blocks_output(engine, rows, dropout_seed);
        self.head_on_rows(engine, x, head_rows)
    }

    /// [`forward_batch_head_input`](Self::forward_batch_head_input) with the
    /// blocks run on the real rows only: `lens` are the real lengths of
    /// `rows`, each padded on the right, and `head_rows` index the padded
    /// batch as there. Every op but attention works per row, so the result
    /// is the padded pass's (up to rounding) with less work in every
    /// projection, the MLP and the norms; RoPE and flash attention still run
    /// on the padded layout, with zeros at the pads. `None`, before any GPU
    /// work, when the batch cannot be packed: a conv block, a length of zero
    /// or past the rows, a head row on a pad, or no padding at all.
    pub fn forward_batch_head_input_packed(
        &self,
        engine: &ComputeEngine,
        (rows, lens): (&[&[u32]], &[usize]),
        dropout_seed: Option<u64>,
        head_rows: &[u32],
    ) -> Option<Tensor> {
        let (x, head) = self.packed_blocks_output(engine, (rows, lens), dropout_seed, head_rows)?;
        self.head_input(engine, x, Some(&head))
    }

    /// [`forward_batch_head_rows`](Self::forward_batch_head_rows) with the
    /// blocks run on the real rows only, as
    /// [`forward_batch_head_input_packed`](Self::forward_batch_head_input_packed).
    pub fn forward_batch_head_rows_packed(
        &self,
        engine: &ComputeEngine,
        (rows, lens): (&[&[u32]], &[usize]),
        dropout_seed: Option<u64>,
        head_rows: &[u32],
    ) -> Option<Tensor> {
        let (x, head) = self.packed_blocks_output(engine, (rows, lens), dropout_seed, head_rows)?;
        Some(self.head_on_rows(engine, x, &head))
    }

    /// The real rows `[rows, hidden]` after every block, and `head_rows` as
    /// rows of them. Every check runs before the first GPU op.
    fn packed_blocks_output(
        &self,
        engine: &ComputeEngine,
        (rows, lens): (&[&[u32]], &[usize]),
        dropout_seed: Option<u64>,
        head_rows: &[u32],
    ) -> Option<(Tensor, Vec<u32>)> {
        let seq = rows.first().map_or(0, |r| r.len());
        if !self.supports_batching()
            || !self.supports_head_input()
            || self
                .layers
                .iter()
                .any(|l| l.parallel_residual || l.ffn_norm.is_none() || l.post_norm)
            || head_rows.is_empty()
            || rows.len() != lens.len()
            || rows.iter().any(|r| r.len() != seq)
        {
            return None;
        }
        let packed = PackedRows::new(seq, lens)?;
        let head = packed.head_rows(head_rows)?;
        let ctx = self.embed_tokens.ctx.clone();
        let x = self.embed(engine, &ctx, rows, 0);
        let mut x = Tensor::gather_rows(&x, &packed.rows, engine)?;
        let mut normed = None;
        for (i, layer) in self.layers.iter().enumerate() {
            let seed = dropout_seed.map(|s| crate::dropout::layer_seed(s, i));
            let next = self
                .layers
                .get(i + 1)
                .filter(|l| !l.post_norm)
                .map(|l| &l.operator_norm);
            let (out, next_normed) =
                self.run_block_packed(layer, engine, (&x, normed.take()), (&packed, next), seed)?;
            x = out;
            normed = next_normed;
        }
        Some((x, head))
    }

    /// [`run_block`](Self::run_block) for [`Lfm2Block::forward_packed_chained`]:
    /// `normed` is the block's operator norm when the block before it
    /// computed it, and `next` the operator norm of the block after it, whose
    /// output comes back as the second value. A checkpointed block keeps its
    /// boundary and returns no norm.
    #[expect(
        clippy::expect_used,
        reason = "the replay runs the attention block of the first pass on the same f32 rows"
    )]
    fn run_block_packed(
        &self,
        layer: &Lfm2Block,
        engine: &ComputeEngine,
        (x, normed): (&Tensor, Option<Tensor>),
        (packed, next): (&PackedRows, Option<&RMSNorm>),
        dropout_seed: Option<u64>,
    ) -> Option<(Tensor, Option<Tensor>)> {
        if !self.checkpoint_blocks || !matches!(layer.op, Lfm2LayerOp::Attention(_)) {
            let next = if self.checkpoint_blocks { None } else { next };
            return layer.forward_packed_chained(engine, x, (normed, next), packed, dropout_seed);
        }
        let block = layer.clone();
        let params = block.params();
        let packed = packed.clone();
        let out = ferrotensor_autograd::checkpoint_with_params(
            vec![x.clone()],
            &params,
            move |inputs, eng| {
                vec![block
                    .forward_packed(eng, &inputs[0], &packed, dropout_seed)
                    .expect("an attention block on f32 rows")]
            },
            engine,
        )
        .pop()?;
        Some((out, None))
    }

    /// The embedding and every block for a batch: `[batch, seq, hidden]`.
    fn batch_blocks_output(
        &self,
        engine: &ComputeEngine,
        rows: &[&[u32]],
        dropout_seed: Option<u64>,
    ) -> Tensor {
        assert!(
            self.supports_batching(),
            "forward_batch needs an all-attention model"
        );
        let seq_len = rows.first().map_or(0, |r| r.len());
        assert!(
            rows.iter().all(|r| r.len() == seq_len),
            "forward_batch: rows must have the same length"
        );
        let ctx = self.embed_tokens.ctx.clone();
        let mut x = self.embed(engine, &ctx, rows, 0);
        let mut normed = None;
        for i in 0..self.layers.len() {
            let seed = dropout_seed.map(|s| crate::dropout::layer_seed(s, i));
            let (out, next) = self.run_block_chained(i, engine, &x, normed.take(), (0, None), seed);
            x = out;
            normed = next;
        }
        x
    }

    /// Hidden states `[batch, seq, hidden]` after the blocks listed in
    /// `taps`, in that order, for equally long `rows` of token ids starting
    /// at position 0. Tap `l` is the output of block `l` (1-based), before
    /// the final norm; tap 0 is the embedding output. Blocks after the
    /// deepest tap are not run, so tapping only early blocks also truncates
    /// the model.
    ///
    /// Pad shorter sequences on the right, as for
    /// [`forward_batch`](Self::forward_batch).
    ///
    /// # Panics
    /// If the rows differ in length, a tap exceeds the number of blocks, or
    /// [`supports_batching`](Self::supports_batching) is false.
    pub fn hidden_states_batch(
        &self,
        engine: &ComputeEngine,
        rows: &[&[u32]],
        taps: &[usize],
    ) -> Vec<Tensor> {
        assert!(
            self.supports_batching(),
            "hidden_states_batch needs an all-attention model"
        );
        let seq_len = rows.first().map_or(0, |r| r.len());
        assert!(
            rows.iter().all(|r| r.len() == seq_len),
            "hidden_states_batch: rows must have the same length"
        );
        let deepest = taps.iter().copied().max().unwrap_or(0);
        assert!(
            deepest <= self.layers.len(),
            "hidden_states_batch: tap {deepest} exceeds {} blocks",
            self.layers.len()
        );
        let ctx = self.embed_tokens.ctx.clone();
        let mut x = self.embed(engine, &ctx, rows, 0);
        let mut states = Vec::with_capacity(deepest + 1);
        states.push(x.clone());
        for layer in &self.layers[..deepest] {
            x = layer.forward(engine, &x, 0, None, None);
            states.push(x.clone());
        }
        taps.iter().map(|&tap| states[tap].clone()).collect()
    }

    /// The input of the first block for equally long rows of ids that start
    /// at position `pos`: the token embeddings, plus the learned position
    /// embeddings of positions `pos..pos + seq` when the model has them
    /// (GPT-2), then the embedding norm if there is one.
    ///
    /// # Panics
    /// When the positions run past the end of the position table.
    fn embed(
        &self,
        engine: &ComputeEngine,
        ctx: &Arc<ferrotensor_backend::WgpuContext>,
        rows: &[&[u32]],
        pos: usize,
    ) -> Tensor {
        let seq_len = rows.first().map_or(0, |r| r.len());
        let ids: Vec<u32> = (pos..pos + seq_len).map(|p| p as u32).collect();
        self.embed_at(engine, ctx, rows, &vec![ids.as_slice(); rows.len()])
    }

    /// [`embed`](Self::embed) with the position of every id, shaped like `rows`.
    fn embed_at(
        &self,
        engine: &ComputeEngine,
        ctx: &Arc<ferrotensor_backend::WgpuContext>,
        rows: &[&[u32]],
        at: &[&[u32]],
    ) -> Tensor {
        let mut x = self.lookup_embeddings(engine, ctx, rows);
        x = maybe_scale(engine, x, self.embedding_scale);
        if let Some(table) = &self.embed_positions {
            let positions = table.data.shape.first().copied().unwrap_or(0);
            let offset = self.embed_positions_offset;
            let usable = positions.saturating_sub(offset);
            let last = at.iter().flat_map(|row| row.iter()).max();
            assert!(
                last.is_none_or(|&last| (last as usize) < usable),
                "position {} runs past the {usable} learned position embeddings of the model",
                last.copied().unwrap_or(0)
            );
            let learned = if offset == 0 {
                Tensor::embedding_gpu(table, at, engine)
            } else {
                let shifted: Vec<Vec<u32>> = at
                    .iter()
                    .map(|row| row.iter().map(|&p| p + offset as u32).collect())
                    .collect();
                let shifted: Vec<&[u32]> = shifted.iter().map(Vec::as_slice).collect();
                Tensor::embedding_gpu(table, &shifted, engine)
            };
            x = Tensor::add(&x, &learned, engine);
        }
        if let Some(norm) = &self.embedding_norm {
            x = norm.forward(engine, &x);
        }
        x
    }

    /// Embeddings `[rows, seq, hidden]` for equally long rows of ids.
    #[expect(
        clippy::expect_used,
        reason = "a readback fails only on device loss, and the caller has no error path"
    )]
    fn lookup_embeddings(
        &self,
        engine: &ComputeEngine,
        ctx: &Arc<ferrotensor_backend::WgpuContext>,
        rows: &[&[u32]],
    ) -> Tensor {
        // A training table changes every optimizer step, so its rows are
        // gathered on the GPU rather than read back and gathered on the host,
        // which would wait for the GPU on every forward. A frozen table keeps
        // the host lookup from a cached copy: one upload and no dispatch.
        if self.embed_tokens.requires_grad {
            return Tensor::embedding_gpu(&self.embed_tokens, rows, engine);
        }
        let mut cached = self.embed_host.borrow_mut();
        if cached.is_none() {
            let (table, arrived) = ctx.for_keeps(|| self.read_table(ctx));
            let table = match table {
                // The pass is lost already, and its words are never used.
                Err(_) if ctx.lost_work() => Vec::new(),
                table => table.expect("GPU device lost during readback"),
            };
            if !arrived {
                return Tensor::embedding(&self.embed_tokens, &table, rows);
            }
            *cached = Some(table);
        }
        Tensor::embedding(
            &self.embed_tokens,
            cached.as_deref().unwrap_or_default(),
            rows,
        )
    }

    /// The values of `embed_tokens` as f32, read back from the GPU (an f16
    /// table is widened).
    ///
    /// # Errors
    /// When the readback fails, which happens when the GPU device was lost.
    fn read_table(&self, ctx: &Arc<ferrotensor_backend::WgpuContext>) -> Result<Vec<f32>, String> {
        pollster::block_on(self.embed_tokens.data.to_vec_widened(ctx))
            .map_err(|e| format!("reading the embedding table back: {e}"))
    }

    /// Use `table`, the values uploaded as `embed_tokens`, as the host copy
    /// for the embedding lookup instead of reading it back from the GPU on
    /// first use. Like the copy read on first use, it is a snapshot: later
    /// writes to `embed_tokens` reach it only after
    /// [`clear_host_embeddings`](Self::clear_host_embeddings).
    pub(crate) fn with_host_embeddings(self, table: Vec<f32>) -> Self {
        debug_assert_eq!(
            table.len(),
            self.embed_tokens.data.shape.iter().product::<usize>()
        );
        *self.embed_host.borrow_mut() = Some(table);
        self
    }

    /// The host copy of the embedding table, if it has been filled.
    #[cfg(test)]
    pub(crate) fn host_embeddings(&self) -> Option<Vec<f32>> {
        self.embed_host.borrow().clone()
    }

    /// Gives every eligible layer its fused projections (see [`crate::fused`])
    /// for training and returns how many groups it built; a layer that does
    /// not qualify, or any layer when `mode` is [`FusedMode::Auto`] and the
    /// engine has no cooperative matmul, keeps the unfused path. Every kind
    /// of group is on; see
    /// [`enable_fused_projections_with`](Self::enable_fused_projections_with)
    /// to choose.
    ///
    /// # Errors
    ///
    /// When building a group fails, such as a failed GPU readback.
    pub fn enable_fused_projections(
        &mut self,
        engine: &ComputeEngine,
        mode: FusedMode,
    ) -> Result<usize, String> {
        let (qkv, gate_up) = self.enable_fused_projections_with(engine, mode, FuseChoice::ON, 0)?;
        Ok(qkv + gate_up)
    }

    /// [`enable_fused_projections`](Self::enable_fused_projections) for the
    /// kinds of group `choice` allows, where `rows` is the row count of one
    /// pass (batch size times sequence length) for its `auto` rule. Returns
    /// the number of q, k and v groups and of gate and up groups built.
    ///
    /// Each group keeps the only copy of its projections' weights, so the
    /// model holds them once. Call this after the adapters and the trainable
    /// set are final. The f16 mirror of each `A` is current on return; run
    /// [`refresh_lora_mirrors`](Self::refresh_lora_mirrors) after every
    /// optimizer step, adapter load and resume.
    ///
    /// # Errors
    ///
    /// When building a group fails, such as a failed GPU readback.
    pub fn enable_fused_projections_with(
        &mut self,
        engine: &ComputeEngine,
        mode: FusedMode,
        choice: FuseChoice,
        rows: usize,
    ) -> Result<(usize, usize), String> {
        let ctx = self.embed_tokens.ctx.clone();
        // The groups hold the frozen weights now, so the memory report counts
        // them with the base weights.
        let _tag = ctx.memory().scope(MemoryCategory::BaseWeights);
        let (mut qkv, mut gate_up) = (0, 0);
        for layer in &mut self.layers {
            if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
                qkv += usize::from(attn.enable_fused(&ctx, engine, mode, choice, rows)?);
            }
            gate_up += usize::from(layer.mlp.enable_fused(&ctx, engine, mode, choice, rows)?);
        }
        Ok((qkv, gate_up))
    }

    /// Gives every eligible layer fused q, k and v and gate and up weights for
    /// decoding (see [`crate::fused_decode`]) and returns how many groups of
    /// each kind it built. A layer that does not qualify keeps its separate
    /// weights.
    ///
    /// Each group keeps the only copy of its projections' weights and a copy
    /// of their adapters, so call this once the adapters and the weights are
    /// final, and only on a model that will not train, merge or export: those
    /// need the separate weights, which this takes away.
    ///
    /// # Errors
    ///
    /// When building a group fails, such as a failed GPU readback.
    pub fn enable_fused_decode(
        &mut self,
        engine: &ComputeEngine,
    ) -> Result<(usize, usize), String> {
        let ctx = self.embed_tokens.ctx.clone();
        // The groups hold the frozen weights now, so the memory report counts
        // them with the base weights.
        let _tag = ctx.memory().scope(MemoryCategory::BaseWeights);
        let (mut qkv, mut gate_up) = (0, 0);
        for layer in &mut self.layers {
            if let Lfm2LayerOp::Attention(attn) = &mut layer.op {
                qkv += usize::from(attn.enable_fused_decode(&ctx, engine)?);
            }
            gate_up += usize::from(layer.mlp.enable_fused_decode(&ctx, engine)?);
        }
        Ok((qkv, gate_up))
    }

    /// Turns the folds of the fused decode path on or off in every layer that
    /// has a group (see [`crate::fused_decode`]); both are on after
    /// [`enable_fused_decode`](Self::enable_fused_decode).
    ///
    /// `residual` is the first fold. On, the output projections of a decode
    /// step (attention `o_proj`, feed-forward `down_proj`) add their product
    /// into the hidden state in place, which removes the `add` of each
    /// residual. Off, the step runs the
    /// kernels it ran before, which is what `--profile` asks for and what a
    /// test compares against. A layer without a group is unaffected.
    ///
    /// `kv` is the second fold: the split kernel writes the rotated keys and
    /// the values into the KV cache, which removes the copy (f32 cache) or the
    /// two packing dispatches (f16 cache) of each attention layer.
    pub fn set_decode_folds(&self, residual: bool, kv: bool) {
        for layer in &self.layers {
            if let Lfm2LayerOp::Attention(attn) = &layer.op {
                attn.fused.decode.set_folds(residual, kv);
            }
            layer.mlp.fused.decode.set_folds(residual, kv);
        }
    }

    /// Rewrites the f16 mirror of every fused group's LoRA `A` matrices from
    /// the f32 tensors. A model without fused groups does nothing.
    ///
    /// # Errors
    ///
    /// When a kernel refuses the call.
    pub fn refresh_lora_mirrors(&self, engine: &ComputeEngine) -> Result<(), String> {
        let ctx = &self.embed_tokens.ctx;
        for layer in &self.layers {
            if let Lfm2LayerOp::Attention(attn) = &layer.op {
                attn.refresh_fused(ctx, engine)?;
            }
            layer.mlp.refresh_fused(ctx, engine)?;
        }
        Ok(())
    }

    /// Gives every trainable f32 projection (and `lm_head`) an f16 copy of its
    /// weight, filled from the f32 master, so that forward and backward read
    /// the f16 copy. Returns how many weights got a copy. The copy is rounded
    /// to nearest even; a finite weight above 65504 is stored as 65504 with its
    /// sign, an infinity stays an infinity and a NaN stays a NaN.
    ///
    /// The embedding table, the norms, the biases and any weight with an
    /// adapter, an odd number of values or a type other than f32 stay as
    /// they are. Call this after the trainable set is final, and
    /// [`refresh_half_weights`](Self::refresh_half_weights) after every
    /// optimizer step, weight load and resume.
    ///
    /// # Errors
    ///
    /// When the device cannot build the f16 store kernel.
    pub fn enable_half_weights(&mut self, engine: &ComputeEngine) -> Result<usize, String> {
        let ctx = self.embed_tokens.ctx.clone();
        let _tag = ctx.memory().scope(MemoryCategory::BaseWeights);
        let mut linears: Vec<&mut Linear> = self
            .layers
            .iter_mut()
            .flat_map(Lfm2Block::linears_mut)
            .collect();
        linears.push(&mut self.lm_head);
        let mut made = 0;
        for linear in linears {
            if !wants_half_copy(linear) {
                linear.half = None;
                continue;
            }
            let half = UnifiedTensor::zeros_f16(&ctx, &linear.weight.data.shape);
            engine.kv_store_f16(&ctx, &linear.weight.data, &half, 0)?;
            linear.half = Some(half);
            made += 1;
        }
        Ok(made)
    }

    /// Rewrites every f16 weight copy from its f32 master, in place. A model
    /// without copies does nothing.
    ///
    /// # Errors
    ///
    /// When the device cannot build the f16 store kernel.
    pub fn refresh_half_weights(&self, engine: &ComputeEngine) -> Result<(), String> {
        let ctx = &self.embed_tokens.ctx;
        let layer_linears = self.layers.iter().flat_map(Lfm2Block::linears);
        for linear in layer_linears.chain(std::iter::once(&self.lm_head)) {
            if let Some(half) = &linear.half {
                engine.kv_store_f16(ctx, &linear.weight.data, half, 0)?;
            }
        }
        Ok(())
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

    /// All trainable tensors.
    pub fn params(&self) -> Vec<Tensor> {
        let mut p = vec![self.embed_tokens.clone()];
        p.extend(self.embed_positions.iter().cloned());
        if let Some(norm) = &self.embedding_norm {
            p.extend(norm.params());
        }
        for layer in &self.layers {
            p.extend(layer.params());
        }
        p.extend(self.norm_f.params());
        p.extend(self.lm_head.params());
        p
    }

    /// All parameters keyed by Hugging Face-style names.
    pub fn named_params(&self) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        map.insert(
            "model.embed_tokens.weight".to_string(),
            self.embed_tokens.clone(),
        );
        if let Some(table) = &self.embed_positions {
            map.insert("model.embed_positions.weight".to_string(), table.clone());
        }
        if let Some(norm) = &self.embedding_norm {
            map.extend(norm.named_params("model.embedding_norm"));
        }
        for (idx, layer) in self.layers.iter().enumerate() {
            map.extend(layer.named_params_as(&format!("model.layers.{}", idx), self.architecture));
        }
        map.extend(self.norm_f.named_params("model.norm"));
        map.extend(self.lm_head.named_params("lm_head"));
        map
    }

    /// LoRA tensors keyed by name.
    pub fn named_lora_params(&self) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        for (idx, layer) in self.layers.iter().enumerate() {
            map.extend(
                layer.named_lora_params_as(&format!("model.layers.{}", idx), self.architecture),
            );
        }
        map.extend(
            self.lm_head
                .named_params("lm_head")
                .into_iter()
                .filter(|(name, _)| name.contains("lora_")),
        );
        map
    }
}

impl PagedModel for Lfm2Model {
    fn device(&self) -> &Arc<ferrotensor_backend::WgpuContext> {
        &self.embed_tokens.ctx
    }

    fn layer_shapes(&self) -> Result<Vec<LayerShape>, String> {
        // Every field by name: a new one does not compile until `forward_step` applies it
        // or this refuses it.
        let Self {
            embed_tokens: _,
            embedding_norm: _,
            embed_positions: _,
            embed_positions_offset: _,
            layers,
            norm_f: _,
            lm_head: _,
            embedding_scale,
            logits_scale,
            embed_host: _,
            architecture: _,
            checkpoint_blocks: _,
        } = self;
        // `forward_step` leaves out some multipliers of a Granite config, the
        // attention scale of GPT-Neo, and the partial RoPE and parallel residual
        // of GPT-NeoX, so a model with any of them is refused.
        let refused = |name: &str| format!("the cache in pages does not support {name}");
        if *embedding_scale != 1.0 {
            return Err(refused("embedding_multiplier"));
        }
        if *logits_scale != 1.0 {
            return Err(refused("logits_scaling"));
        }
        layers
            .iter()
            .map(|block| {
                let Lfm2Block {
                    operator_norm: _,
                    op,
                    ffn_norm,
                    mlp: _,
                    residual_scale,
                    parallel_residual,
                    post_norm,
                } = block;
                if *residual_scale != 1.0 {
                    return Err(refused("residual_multiplier"));
                }
                if *parallel_residual {
                    return Err(refused("use_parallel_residual"));
                }
                if *post_norm {
                    return Err(refused("norms after attention and MLP (OLMo 2)"));
                }
                if ffn_norm.is_none() {
                    return Err(refused("a block without ffn_norm"));
                }
                match op {
                    Lfm2LayerOp::Attention(attn) if attn.attention_scale.is_some() => Err(refused(
                        "an attention scale of its own (attention_multiplier, or GPT-Neo)",
                    )),
                    Lfm2LayerOp::Attention(attn) if attn.rotary_dim != attn.head_dim => {
                        Err(refused("RoPE on a part of each head (rotary_pct)"))
                    }
                    Lfm2LayerOp::Attention(attn) if attn.alibi.is_some() => {
                        Err(refused("ALiBi position biases"))
                    }
                    Lfm2LayerOp::Attention(attn) => Ok(attn.shape()),
                    Lfm2LayerOp::Conv(_) => {
                        Err("the model has convolution blocks, which keep no cache".to_string())
                    }
                }
            })
            .collect()
    }

    fn max_positions(&self) -> Option<usize> {
        self.embed_positions
            .as_ref()
            .and_then(|t| t.data.shape.first().copied())
            .map(|rows| rows.saturating_sub(self.embed_positions_offset))
    }

    fn vocab_size(&self) -> Option<usize> {
        self.embed_tokens.data.shape.first().copied()
    }

    fn logits_width(&self) -> Option<usize> {
        Some(self.lm_head.out_features())
    }

    fn widest_row(&self) -> Option<usize> {
        let mut width = self
            .embed_tokens
            .data
            .shape
            .last()
            .copied()
            .unwrap_or(0)
            .max(self.lm_head.in_features());
        for layer in &self.layers {
            if let Lfm2LayerOp::Attention(attn) = &layer.op {
                width = width
                    .max(attn.n_heads * attn.head_dim)
                    .max(attn.num_kv_heads * attn.head_dim)
                    .max(attn.q_proj.out_features())
                    .max(attn.k_proj.out_features())
                    .max(attn.v_proj.out_features())
                    .max(attn.o_proj.in_features())
                    .max(attn.o_proj.out_features());
            }
            width = width.max(layer.mlp.widest_row());
        }
        Some(width)
    }

    fn forward_step(
        &self,
        engine: &ComputeEngine,
        ids: &[u32],
        step: Step<'_>,
        outputs: &[u32],
    ) -> Result<Tensor, String> {
        let ctx = self.embed_tokens.ctx.clone();
        let mut x = self.embed_at(engine, &ctx, &[ids], &[step.positions]);
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward_paged(engine, &x, step.layer(i)?)?;
        }
        Ok(if outputs.is_empty() {
            x
        } else if outputs.len() == ids.len() {
            let normed = self.norm_f.forward(engine, &x);
            self.lm_head.forward(engine, &normed)
        } else {
            self.head_on_rows(engine, x, outputs)
        })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::{
        block_names, legacy_llama_name, llama_name_from_legacy, PackedRows, LLAMA_RENAMES,
    };
    use crate::model_builder::Architecture;

    /// The block names `named_params_as` writes and the legacy renames are
    /// two views of the family tables in `family.rs`; they must agree.
    #[test]
    fn block_names_and_legacy_renames_agree_with_the_family_tables() {
        use crate::family::{LFM2_NAMES, LLAMA_NAMES};
        assert_eq!(
            block_names(Architecture::Llama),
            [
                LLAMA_NAMES.operator_norm,
                LLAMA_NAMES.ffn_norm,
                LLAMA_NAMES.mlp
            ]
        );
        assert_eq!(
            block_names(Architecture::Lfm2),
            [
                LFM2_NAMES.operator_norm,
                LFM2_NAMES.ffn_norm,
                LFM2_NAMES.mlp
            ]
        );
        let renames = [
            (LLAMA_NAMES.operator_norm, LFM2_NAMES.operator_norm),
            (LLAMA_NAMES.ffn_norm, LFM2_NAMES.ffn_norm),
            (LLAMA_NAMES.mlp, LFM2_NAMES.mlp),
        ]
        .map(|(new, old)| (format!(".{new}."), format!(".{old}.")));
        for ((new, old), (want_new, want_old)) in LLAMA_RENAMES.iter().zip(&renames) {
            assert_eq!((*new, *old), (want_new.as_str(), want_old.as_str()));
        }
    }

    #[test]
    fn llama_block_names_map_to_and_from_the_old_names() {
        let pairs = [
            (
                "model.layers.3.input_layernorm.weight",
                "model.layers.3.operator_norm.weight",
            ),
            (
                "model.layers.3.post_attention_layernorm.weight",
                "model.layers.3.ffn_norm.weight",
            ),
            (
                "model.layers.0.mlp.gate_proj.lora_A.weight",
                "model.layers.0.feed_forward.gate_proj.lora_A.weight",
            ),
            (
                "model.layers.11.mlp.down_proj.weight",
                "model.layers.11.feed_forward.down_proj.weight",
            ),
        ];
        for (new, old) in pairs {
            assert_eq!(legacy_llama_name(new).as_deref(), Some(old));
            assert_eq!(llama_name_from_legacy(old).as_deref(), Some(new));
        }
    }

    #[test]
    fn unchanged_names_have_no_legacy_form() {
        for name in [
            "model.layers.0.self_attn.q_proj.lora_A.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "lm_head.lora_B.weight",
            "model.norm.weight",
            "model.embed_tokens.weight",
        ] {
            assert_eq!(legacy_llama_name(name), None, "{name}");
            assert_eq!(llama_name_from_legacy(name), None, "{name}");
        }
    }

    #[test]
    fn packed_rows_list_the_real_rows_and_map_head_rows_onto_them() {
        let packed = PackedRows::new(4, &[3, 1, 4]).expect("two sequences are padded");
        assert_eq!(&packed.rows[..], &[0, 1, 2, 4, 8, 9, 10, 11]);
        assert_eq!((packed.batch, packed.seq), (3, 4));
        assert_eq!(packed.head_rows(&[1, 4, 11]), Some(vec![1, 3, 7]));
        assert_eq!(packed.head_rows(&[2, 3]), None, "row 3 is a pad");
        assert!(PackedRows::new(4, &[4, 4]).is_none(), "nothing is padded");
        assert!(PackedRows::new(4, &[0, 4]).is_none(), "an empty sequence");
        assert!(PackedRows::new(4, &[5, 1]).is_none(), "longer than its row");
    }

    #[test]
    fn opt_names_and_mlp_prefix_omit_empty_module() {
        use super::{attn_names, mlp_names, mlp_prefix};
        use crate::family::OPT_NAMES;
        assert_eq!(
            block_names(Architecture::Opt),
            [OPT_NAMES.operator_norm, OPT_NAMES.ffn_norm, OPT_NAMES.mlp]
        );
        assert_eq!(
            attn_names(Architecture::Opt),
            ["q_proj", "k_proj", "v_proj", "out_proj"]
        );
        assert_eq!(mlp_names(Architecture::Opt), ["", "fc1", "fc2"]);
        assert_eq!(mlp_prefix("model.layers.0", ""), "model.layers.0");
        assert_eq!(mlp_prefix("model.layers.0", "mlp"), "model.layers.0.mlp");
    }

    #[test]
    fn gpt_neo_names_match_family_table() {
        use super::{attn_names, mlp_names};
        use crate::family::GPT_NEO_NAMES;
        assert_eq!(
            block_names(Architecture::GptNeo),
            [
                GPT_NEO_NAMES.operator_norm,
                GPT_NEO_NAMES.ffn_norm,
                GPT_NEO_NAMES.mlp
            ]
        );
        assert_eq!(
            attn_names(Architecture::GptNeo),
            ["q_proj", "k_proj", "v_proj", "out_proj"]
        );
        assert_eq!(mlp_names(Architecture::GptNeo), ["", "c_fc", "c_proj"]);
    }

    #[test]
    fn gpt_neox_names_match_family_table() {
        use super::{attn_names, mlp_names};
        use crate::family::GPT_NEOX_NAMES;
        assert_eq!(
            block_names(Architecture::GptNeoX),
            [
                GPT_NEOX_NAMES.operator_norm,
                GPT_NEOX_NAMES.ffn_norm,
                GPT_NEOX_NAMES.mlp
            ]
        );
        assert_eq!(
            attn_names(Architecture::GptNeoX),
            ["q_proj", "k_proj", "v_proj", "dense"]
        );
        assert_eq!(
            mlp_names(Architecture::GptNeoX),
            ["", "dense_h_to_4h", "dense_4h_to_h"]
        );
    }

    #[test]
    fn bloom_names_match_family_table() {
        use super::{attn_names, mlp_names};
        use crate::family::BLOOM_NAMES;
        assert_eq!(
            block_names(Architecture::Bloom),
            [
                BLOOM_NAMES.operator_norm,
                BLOOM_NAMES.ffn_norm,
                BLOOM_NAMES.mlp
            ]
        );
        assert_eq!(
            attn_names(Architecture::Bloom),
            ["q_proj", "k_proj", "v_proj", "dense"]
        );
        assert_eq!(
            mlp_names(Architecture::Bloom),
            ["", "dense_h_to_4h", "dense_4h_to_h"]
        );
    }

    #[test]
    fn starcoder2_names_match_family_table() {
        use super::{attn_names, mlp_names};
        use crate::family::STARCODER2_NAMES;
        assert_eq!(
            block_names(Architecture::Starcoder2),
            [
                STARCODER2_NAMES.operator_norm,
                STARCODER2_NAMES.ffn_norm,
                STARCODER2_NAMES.mlp
            ]
        );
        assert_eq!(
            attn_names(Architecture::Starcoder2),
            ["q_proj", "k_proj", "v_proj", "o_proj"]
        );
        assert_eq!(mlp_names(Architecture::Starcoder2), ["", "c_fc", "c_proj"]);
    }

    #[test]
    fn phi_names_match_family_table() {
        use super::{attn_names, mlp_names};
        use crate::family::PHI_NAMES;
        assert_eq!(
            block_names(Architecture::Phi),
            [PHI_NAMES.operator_norm, PHI_NAMES.ffn_norm, PHI_NAMES.mlp]
        );
        assert_eq!(PHI_NAMES.ffn_norm, "");
        assert_eq!(
            attn_names(Architecture::Phi),
            ["q_proj", "k_proj", "v_proj", "dense"]
        );
        assert_eq!(mlp_names(Architecture::Phi), ["", "fc1", "fc2"]);
    }

    #[test]
    fn falcon_names_match_family_table() {
        use super::{attn_names, mlp_names};
        use crate::family::FALCON_NAMES;
        assert_eq!(
            block_names(Architecture::Falcon),
            [
                FALCON_NAMES.operator_norm,
                FALCON_NAMES.ffn_norm,
                FALCON_NAMES.mlp
            ]
        );
        assert_eq!(FALCON_NAMES.ffn_norm, "");
        assert_eq!(
            attn_names(Architecture::Falcon),
            ["q_proj", "k_proj", "v_proj", "dense"]
        );
        assert_eq!(
            mlp_names(Architecture::Falcon),
            ["", "dense_h_to_4h", "dense_4h_to_h"]
        );
    }

    #[test]
    fn stablelm_names_match_family_table() {
        use super::{attn_names, mlp_names};
        use crate::family::STABLELM_NAMES;
        assert_eq!(
            block_names(Architecture::StableLm),
            [
                STABLELM_NAMES.operator_norm,
                STABLELM_NAMES.ffn_norm,
                STABLELM_NAMES.mlp
            ]
        );
        assert_eq!(
            attn_names(Architecture::StableLm),
            ["q_proj", "k_proj", "v_proj", "o_proj"]
        );
        assert_eq!(
            mlp_names(Architecture::StableLm),
            ["gate_proj", "up_proj", "down_proj"]
        );
    }

    #[test]
    fn olmo2_names_match_family_table() {
        use super::{attn_names, mlp_names};
        use crate::family::OLMO2_NAMES;
        assert_eq!(
            block_names(Architecture::Olmo2),
            [
                OLMO2_NAMES.operator_norm,
                OLMO2_NAMES.ffn_norm,
                OLMO2_NAMES.mlp
            ]
        );
        assert_eq!(
            attn_names(Architecture::Olmo2),
            ["q_proj", "k_proj", "v_proj", "o_proj"]
        );
        assert_eq!(
            mlp_names(Architecture::Olmo2),
            ["gate_proj", "up_proj", "down_proj"]
        );
    }
}
