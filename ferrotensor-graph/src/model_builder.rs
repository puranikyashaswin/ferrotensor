//! Model builder: constructs an [`Lfm2Model`] from a [`WeightsContext`].
//!
//! Loads Hugging Face safetensors checkpoints of three families into the same
//! decoder structure, with optional LoRA adapters:
//!
//! * **Llama-style** (`model_type` `granite`, `llama`, `mistral`, `phi3`, `qwen2`,
//!   `qwen3`, `smollm3`, such as SmolLM2, SmolLM3, TinyLlama, Qwen2.5, Qwen3, Granite): every block
//!   is RoPE grouped-query attention plus a SwiGLU MLP; weights named
//!   `self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`, `input_layernorm`,
//!   `post_attention_layernorm` and `model.norm`. A projection with a
//!   `<name>.bias` tensor (Qwen2) gets that bias. When a checkpoint has
//!   `self_attn.q_norm` / `self_attn.k_norm` (Qwen3), they are loaded as
//!   per-head query/key norms ([`Attention::q_norm`]). Mistral, Phi-3 and
//!   Qwen2 sliding-window attention is applied per layer
//!   ([`Attention::window`]). Granite applies `embedding_multiplier`,
//!   `residual_multiplier`, `attention_multiplier` and `logits_scaling`. SmolLM3
//!   has layers without RoPE ([`Attention::rope`]). Config
//!   features the forward pass lacks are refused ([`family_spec`]).
//! * **LFM2** (see [`family_spec`]): blocks are short convolutions or
//!   attention, named `operator_norm`, `ffn_norm`, `feed_forward.w{1,2,3}`,
//!   with the final norm stored as `model.embedding_norm`.
//! * **GPT-2** (`model_type` `gpt2`, see [`family_spec`]): LayerNorm with a
//!   bias, learned position embeddings instead of RoPE, a plain two-matrix
//!   MLP and a bias on every projection. The checkpoint's `Conv1D` weights
//!   are stored `[in, out]`, so they are not transposed, and its `c_attn`
//!   (q, k and v side by side) is split into three projections. The model
//!   names them `model.layers.N.self_attn.{q,k,v}_proj`, `.self_attn.c_proj`,
//!   `.mlp.c_fc` and `.mlp.c_proj`, never the checkpoint's names, so that
//!   code that matches adapter names to checkpoint tensors (`merge`) does
//!   not find a weight with the wrong layout. The `attn.bias` and
//!   `attn.masked_bias` buffers of old checkpoints are never read.
//! * **GPT-Neo** (`model_type` `gpt_neo`, see [`family_spec`]): LayerNorm with
//!   a bias, learned position embeddings, no RoPE, unscaled attention scores
//!   (`1.0`), per-layer global or local causal attention, standard `[out, in]`
//!   weights named `attn.attention.{q_proj,k_proj,v_proj}` (no bias),
//!   `attn.attention.out_proj` (with bias) and `mlp.{c_fc,c_proj}` (with bias),
//!   and optional `transformer.` prefix. The `attn.attention.bias` and
//!   `attn.attention.masked_bias` buffers are never read.
//! * **GPT-NeoX** (`model_type` `gpt_neox`, see [`family_spec`]): LayerNorm
//!   with a bias, partial RoPE, optional parallel attention and MLP residuals,
//!   head-interleaved `attention.query_key_value` split into `q_proj`, `k_proj`
//!   and `v_proj` at load time, `attention.dense`, plain `mlp.{dense_h_to_4h,
//!   dense_4h_to_h}`, optional `gpt_neox.` prefix, and `embed_out.weight` or
//!   `lm_head.weight` head (untied by default). The `attention.bias`,
//!   `attention.masked_bias` and `attention.rotary_emb.inv_freq` buffers are
//!   never read.
//! * **BLOOM** (`model_type` `bloom`, see [`family_spec`]): LayerNorm with a
//!   bias (including `word_embeddings_layernorm`), ALiBi position biases, no
//!   RoPE, sequential residuals, head-interleaved
//!   `self_attention.query_key_value` split into `q_proj`, `k_proj` and
//!   `v_proj` at load time, `self_attention.dense`, plain
//!   `mlp.{dense_h_to_4h,dense_4h_to_h}` of width `4 * hidden_size`, optional
//!   `transformer.` prefix, and tied head unless `tie_word_embeddings` is
//!   false or `lm_head.weight` is present.
//! * **Falcon** (`model_type` `falcon`, 7b form only, see [`family_spec`]):
//!   single shared LayerNorm with a bias, full RoPE, parallel attention and
//!   MLP residuals, contiguous MQA `self_attention.query_key_value` split into
//!   `q_proj`, `k_proj` and `v_proj` at load time (`num_kv_heads = 1`),
//!   `self_attention.dense`, plain `mlp.{dense_h_to_4h,dense_4h_to_h}`, no
//!   linear biases, optional `transformer.` prefix, and tied head unless
//!   `tie_word_embeddings` is false or `lm_head.weight` is present.
//! * **OPT** (`model_type` `opt`, see [`family_spec`]): LayerNorm with a bias,
//!   learned position embeddings with fixed offset 2 (`max_position_embeddings + 2`
//!   rows), no RoPE, separate `self_attn.{q,k,v,out}_proj` and plain
//!   `{fc1,fc2}` projections with optional biases, and optional `model.` prefix.
//! * **StarCoder2** (`model_type` `starcoder2`, see [`family_spec`]): LayerNorm
//!   with a bias, GQA, full RoPE, optional sliding window on every layer,
//!   separate `self_attn.{q,k,v,o}_proj` and plain `mlp.{c_fc,c_proj}`
//!   projections with biases governed by `use_bias` (default true), and a tied
//!   head unless `tie_word_embeddings` is false or `lm_head.weight` is present.
//!
//! Base weights are frozen ([`Tensor::frozen`]) unless
//! [`Lfm2ModelBuilder::with_trainable_base`] is set, so LoRA training skips
//! their gradients. Frozen linear-layer weights can be stored as f16
//! ([`Lfm2ModelBuilder::with_f16_weights`]), and those of the decoder blocks,
//! or any [`Q4Selection`] of linear weights, at 4 bits
//! ([`Lfm2ModelBuilder::with_q4_weights`], which changes the model's
//! outputs), or every one of them, the `lm_head` included, at 8 bits
//! ([`Lfm2ModelBuilder::with_q8_weights`]). Pre-quantized checkpoints (`<name>.scales` tensors) are
//! rejected.

use crate::family::{family_spec, FamilySpec, LayerKind, NormKind, Positions};
use crate::lfm::{Lfm2Block, Lfm2Conv, Lfm2LayerOp, Lfm2Model};
use crate::{
    Alibi, Attention, FusedSlot, Linear, LoRAAdapter, RMSNorm, ALIBI_DEFAULT_POSITIONS, MLP,
};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::q4::Q4Group;
use ferrotensor_backend::{
    ComputeEngine, DType, RopeFreqs, StoredFloat, UnifiedTensor, WgpuContext,
};
use ferrotensor_loader::{Lfm2Config, WeightsContext};
use safetensors::Dtype;
use std::ops::RangeInclusive;
use std::sync::Arc;

mod muse;

pub use crate::family::Architecture;

/// Whether the parameter `name` (a Hugging Face name such as
/// `model.layers.3.mlp.up_proj.weight`) belongs to the module group `key`.
///
/// `key` is case-insensitive: `all` is every weight but the token
/// embedding, `full` every weight, `embed` (or `embedding`) the token
/// embedding and the learned position embedding of GPT-2, `attn` (or `attention`) the attention or LFM2 attention
/// blocks, `mlp` the MLPs (`mlp` in Llama blocks, `feed_forward` in LFM2),
/// `head` the `lm_head`, `layers` every block, `layers.N` the blocks of layer
/// `N` and `layers.A-B` those of layers `A` to `B` inclusive, also where a
/// checkpoint calls block `N` `h.N`. Any other key matches the names that
/// contain it, such as `q_proj` or `norm`.
pub fn module_matches(key: &str, name: &str) -> bool {
    let key = key.to_ascii_lowercase();
    if let Some(layers) = layer_range(&key) {
        return layer_index(name).is_some_and(|i| layers.contains(&i));
    }
    let parts: &[&str] = match key.as_str() {
        "all" => return !name.contains("embed_tokens"),
        "full" => return true,
        "embed" | "embedding" => &["embed_tokens", "embed_positions"],
        "attn" | "attention" => &["self_attn", "self_attention.", ".attention.", ".attn."],
        "mlp" => &[".mlp.", ".feed_forward.", ".fc1.", ".fc2."],
        "head" => &["lm_head"],
        "layers" if layer_index(name).is_some() => return true,
        other => return name.contains(other),
    };
    parts.iter().any(|p| name.contains(p))
}

/// The layers `layers.N` or `layers.A-B` names, or `None` for other keys.
fn layer_range(key: &str) -> Option<RangeInclusive<usize>> {
    let spec = key.strip_prefix("layers.")?;
    let (first, last) = spec.split_once('-').unwrap_or((spec, spec));
    Some(first.parse().ok()?..=last.parse().ok()?)
}

/// The block index in a `...layers.N....` parameter name, or in the
/// `...h.N....` of BLOOM, GPT-2 and GPT-Neo checkpoints.
fn layer_index(name: &str) -> Option<usize> {
    let mut parts = name.split('.');
    parts.find(|p| matches!(*p, "layers" | "h"))?;
    parts.next()?.parse().ok()
}

/// One more than the highest block index in `names`, 0 when no name has one.
fn stored_layers<'n>(names: impl Iterator<Item = &'n str>) -> usize {
    names
        .filter_map(layer_index)
        .map(|index| index.saturating_add(1))
        .max()
        .unwrap_or(0)
}

/// Which frozen linear weights [`Lfm2ModelBuilder::with_q4_selection`]
/// stores at 4 bits, and how many weights share a scale.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q4Selection {
    /// [`module_matches`] keys; a weight matching any of them is quantised.
    pub modules: Vec<String>,
    /// Keys that keep a weight out even when `modules` matches it.
    pub skip: Vec<String>,
    /// Weights per scale and minimum.
    pub group: Q4Group,
}

impl Default for Q4Selection {
    /// Every decoder-block projection in groups of 64: what
    /// [`Lfm2ModelBuilder::with_q4_weights`] stores at 4 bits.
    fn default() -> Self {
        Self {
            modules: vec!["layers".to_string()],
            skip: Vec::new(),
            group: Q4Group::DEFAULT,
        }
    }
}

impl Q4Selection {
    /// Whether the linear weight `name` (e.g. `lm_head.weight`) is selected.
    pub fn selects(&self, name: &str) -> bool {
        self.modules.iter().any(|k| module_matches(k, name))
            && !self.skip.iter().any(|k| module_matches(k, name))
    }
}

/// Configuration for LoRA adapters
pub struct LoRaConfig {
    /// Adapter rank.
    pub rank: usize,
    /// Scale numerator (`alpha / rank`).
    pub alpha: f32,
    /// Projection names that get adapters, e.g. `["q_proj", "v_proj"]`.
    pub target_modules: Vec<String>, // e.g., ["q_proj", "v_proj"]
}

impl Default for LoRaConfig {
    fn default() -> Self {
        Self {
            rank: 8,
            alpha: 1.0,
            target_modules: vec![
                "q_proj".to_string(),
                "k_proj".to_string(),
                "v_proj".to_string(),
                "o_proj".to_string(),
                "in_proj".to_string(),
                "out_proj".to_string(),
            ],
        }
    }
}

/// Error returned when a checkpoint cannot be built.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum BuildError {
    /// `config.json` names a `model_type` not in
    /// [`crate::family::SUPPORTED_MODEL_TYPES`].
    UnsupportedModelType {
        /// The rejected `model_type` string from `config.json`.
        model_type: String,
    },
    /// Any other missing weight, shape mismatch or unsupported config option.
    Other(String),
}

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedModelType { model_type } => write!(
                f,
                "unsupported model_type {model_type:?}; supported model_type values: {}",
                crate::family::SUPPORTED_MODEL_TYPES.join(", ")
            ),
            Self::Other(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for BuildError {}

type Result<T> = std::result::Result<T, BuildError>;

/// Builds an [`Lfm2Model`] from loaded weights.
pub struct Lfm2ModelBuilder<'a> {
    ctx: Arc<WgpuContext>,
    // Asked whether the device runs 8-bit weights.
    engine: Arc<ComputeEngine>,
    weights: &'a WeightsContext,
    config: Lfm2Config,
    lora_config: Option<LoRaConfig>,
    trainable_base: bool,
    shared_head: bool,
    f16_weights: bool,
    q4: Option<Q4Selection>,
    q8: bool,
}

impl<'a> Lfm2ModelBuilder<'a> {
    /// A builder for `config` reading tensors from `weights`.
    pub fn new(
        ctx: Arc<WgpuContext>,
        engine: Arc<ComputeEngine>,
        weights: &'a WeightsContext,
        config: Lfm2Config,
    ) -> Self {
        Self {
            ctx,
            engine,
            weights,
            config,
            lora_config: None,
            trainable_base: false,
            shared_head: false,
            f16_weights: false,
            q4: None,
            q8: false,
        }
    }

    /// Attach LoRA adapters to the projections named in `lora_config`.
    pub fn with_lora(mut self, lora_config: LoRaConfig) -> Self {
        self.lora_config = Some(lora_config);
        self
    }

    /// Store frozen linear-layer weights (attention, MLP and `lm_head`) as
    /// f16, half the memory; activations, products and LoRA adapters stay
    /// f32. Ignored when the base weights are trainable. The frozen embedding
    /// table is stored as f16 too, since it is looked up from a host copy;
    /// norms stay f32.
    pub fn with_f16_weights(mut self, f16: bool) -> Self {
        self.f16_weights = f16;
        self
    }

    /// Store the frozen weights of every decoder-block projection
    /// (`q/k/v/o_proj`, `gate/up/down_proj`, LFM2 `in_proj`/`out_proj` and
    /// `w1`/`w2`/`w3`) at 4 bits ([`UnifiedTensor::from_f32_as_q4`]: affine
    /// codes in groups of 64 along the input dimension, with an f16 scale
    /// and minimum per group, about 4.5 bits per weight). The matmul decodes
    /// them and computes in f32.
    ///
    /// Unlike f16 storage, this changes the model: it computes with the
    /// decoded weights, which differ from the checkpoint's. `lm_head` is not
    /// quantised (it follows [`with_f16_weights`](Self::with_f16_weights), as
    /// does the frozen embedding table); norms and LoRA adapters stay f32.
    /// Quantisation runs on the host while the model is built.
    ///
    /// [`build`](Self::build) fails when this is combined with
    /// [`with_trainable_base`](Self::with_trainable_base) (4-bit weights
    /// cannot train) and when a weight cannot be quantised (NaN, infinite or
    /// beyond the f16 range). Off by default; the same as
    /// [`with_q4_selection`](Self::with_q4_selection) with
    /// [`Q4Selection::default`].
    pub fn with_q4_weights(mut self, q4: bool) -> Self {
        self.q4 = q4.then(Q4Selection::default);
        self
    }

    /// Store the frozen linear weights `selection` picks at 4 bits, in its
    /// group size, including `lm_head` (tied or not) when selected. As
    /// [`with_q4_weights`](Self::with_q4_weights) otherwise; the token
    /// embedding is a host lookup table and never quantised.
    pub fn with_q4_selection(mut self, selection: Q4Selection) -> Self {
        self.q4 = Some(selection);
        self
    }

    /// Store every frozen linear weight, `lm_head` (tied or not) included, at
    /// 8 bits ([`UnifiedTensor::from_f32_as_q8`]: symmetric int8 codes with
    /// one f16 scale per 32 weights along the input dimension, about 8.5
    /// bits per weight). The matmul decodes them and computes in f32. As for
    /// 4-bit weights, the model computes with the decoded weights, not the
    /// checkpoint's; the token embedding is a host lookup table and stays as
    /// [`with_f16_weights`](Self::with_f16_weights) leaves it. LoRA adapters
    /// train on the frozen 8-bit weights: the backward pass reads them
    /// transposed to get the gradient of the input, and no gradient is made
    /// for the weights.
    ///
    /// [`build`](Self::build) fails when this is combined with
    /// [`with_trainable_base`](Self::with_trainable_base) (8-bit weights
    /// cannot train), with 4-bit weights, when the device cannot run 8-bit
    /// weights, and when a weight cannot be quantised (NaN, infinite or
    /// beyond the f16 range). Off by default.
    pub fn with_q8_weights(mut self, q8: bool) -> Self {
        self.q8 = q8;
        self
    }

    /// Whether the 8-bit setting stores the linear weight `shape`.
    fn q8_for(&self, shape: &[usize]) -> bool {
        self.q8 && shape.len() == 2
    }

    /// The 4-bit settings for the linear weight `name` of `shape`, if
    /// [`with_q4_selection`](Self::with_q4_selection) selects it.
    fn q4_for(&self, name: &str, shape: &[usize]) -> Option<&Q4Selection> {
        self.q4
            .as_ref()
            .filter(|q4| shape.len() == 2 && q4.selects(name))
    }

    /// Uploads the linear-layer weight `name`: f32 when the base trains,
    /// 8-bit when [`with_q8_weights`](Self::with_q8_weights) is on, 4-bit when
    /// the 4-bit selection picks it, else f16 when
    /// [`with_f16_weights`](Self::with_f16_weights) applies, else f32.
    fn upload_linear(&self, name: &str, data: &[f32], shape: &[usize]) -> Result<UnifiedTensor> {
        Ok(if self.trainable_base {
            UnifiedTensor::new(&self.ctx, data, shape)
        } else if self.q8_for(shape) {
            UnifiedTensor::from_f32_as_q8(&self.ctx, data, shape)
                .map_err(|e| BuildError::Other(format!("{name}: {e}")))?
        } else if let Some(q4) = self.q4_for(name, shape) {
            UnifiedTensor::from_f32_as_q4(&self.ctx, data, shape, q4.group)
                .map_err(|e| BuildError::Other(format!("{name}: {e}")))?
        } else if self.f16_weights {
            UnifiedTensor::from_f32_as_f16(&self.ctx, data, shape)
        } else {
            UnifiedTensor::new(&self.ctx, data, shape)
        })
    }

    /// Uploads the transpose of the PyTorch `[out, in]` weight `name`, held
    /// row-major in `data` as `rows` x `cols`, as an `[in, out]` tensor of
    /// the type [`upload_linear`](Self::upload_linear) would choose.
    ///
    /// The weight is transposed and converted while it is written to the
    /// upload bytes, so the host holds no transposed f32 copy of it. An
    /// 8-bit or 4-bit weight is quantised straight from the `[out, in]`
    /// order, which is the order those formats store, so nothing is
    /// transposed for it either.
    fn upload_linear_transposed(
        &self,
        name: &str,
        data: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<UnifiedTensor> {
        let logical = [cols, rows];
        if !self.trainable_base {
            if self.q8_for(&logical) {
                return UnifiedTensor::from_f32_transposed_as_q8(&self.ctx, data, rows, cols)
                    .map_err(|e| BuildError::Other(format!("{name}: {e}")));
            }
            if let Some(q4) = self.q4_for(name, &logical) {
                return UnifiedTensor::from_f32_transposed_as_q4(
                    &self.ctx, data, rows, cols, q4.group,
                )
                .map_err(|e| BuildError::Other(format!("{name}: {e}")));
            }
        }
        Ok(UnifiedTensor::from_f32_transposed(
            &self.ctx,
            data,
            rows,
            cols,
            self.linear_dtype(),
        ))
    }

    /// The element type [`upload_linear`](Self::upload_linear) stores for a
    /// weight the 4-bit selection leaves out.
    fn linear_dtype(&self) -> DType {
        if self.f16_weights && !self.trainable_base {
            DType::FP16
        } else {
            DType::FP32
        }
    }

    /// Let the base weights receive gradients (full or partial fine-tuning).
    /// By default they are frozen and only LoRA adapters train.
    pub fn with_trainable_base(mut self, trainable: bool) -> Self {
        self.trainable_base = trainable;
        self
    }

    /// For a checkpoint with no `lm_head.weight`, make the head one tensor
    /// with the f32 embedding table ([`Linear::shared`]), so that the two
    /// train together and the table is held once. Off by default: a tied
    /// head then is, or becomes for training, a copy of its own.
    pub fn with_shared_head(mut self, shared: bool) -> Self {
        self.shared_head = shared;
        self
    }

    /// The head that shares the table `embed`, when
    /// [`with_shared_head`](Self::with_shared_head) asks for it; `None` when a
    /// LoRA adapter or a quantized setting takes the head, or the table is not
    /// f32.
    fn borrowed_head(&self, embed: &Tensor) -> Option<Linear> {
        let &[vocab, hidden] = embed.data.shape.as_slice() else {
            return None;
        };
        let has_lora = self.lora_config.as_ref().is_some_and(|cfg| {
            cfg.target_modules
                .iter()
                .any(|m| lora_target_matches(m, "lm_head"))
        });
        if !self.shared_head
            || has_lora
            || self.q8_for(&[hidden, vocab])
            || self.q4_for("lm_head.weight", &[hidden, vocab]).is_some()
        {
            return None;
        }
        Linear::shared(embed)
    }

    fn wrap(&self, data: UnifiedTensor) -> Tensor {
        if self.trainable_base {
            Tensor::new(self.ctx.clone(), data)
        } else {
            Tensor::frozen(self.ctx.clone(), data)
        }
    }

    fn has(&self, name: &str) -> Result<bool> {
        self.weights
            .get_tensor_info(name)
            .map(|meta| meta.is_some())
            .map_err(|e| BuildError::Other(format!("cannot read {name} from the checkpoint: {e}")))
    }

    fn read(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        self.weights
            .read_f32_tensor(name)
            .map_err(|e| BuildError::Other(format!("failed to load weight {name}: {e}")))
    }

    /// Fails if `name` is stored pre-quantized (a `<name>.scales` tensor).
    fn reject_pre_quantized(&self, name: &str) -> Result<()> {
        if self.has(&format!("{name}.scales"))? {
            return Err(BuildError::Other(format!(
                "this model is already quantized ({name}.scales found); pre-quantized checkpoints are not supported. Load an F16 or BF16 checkpoint (and pass --q4-weights or --q8-weights if you want quantized base weights)"
            )));
        }
        Ok(())
    }

    /// Rejects checkpoints that declare quantization metadata or carry
    /// pre-quantized weight tensors before looking up layer projections.
    fn check_not_pre_quantized(&self) -> Result<()> {
        if let Some(desc) = self.config.pre_quantized_description() {
            return Err(BuildError::Other(format!(
                "this model is already quantized (pre-quantized {desc}); pre-quantized checkpoints are not supported. Load an F16 or BF16 checkpoint (and pass --q4-weights or --q8-weights if you want quantized base weights)"
            )));
        }
        if let Some(tensor) = self.weights.tensor_names().find(|name| {
            name.ends_with(".scales")
                || name.ends_with(".qweight")
                || name.ends_with(".absmax")
                || name.contains(".quant_state.bitsandbytes")
        }) {
            return Err(BuildError::Other(format!(
                "this model is already quantized ({tensor} found); pre-quantized checkpoints are not supported. Load an F16 or BF16 checkpoint (and pass --q4-weights or --q8-weights if you want quantized base weights)"
            )));
        }
        Ok(())
    }

    /// Load `<name>.weight` unchanged.
    fn load_tensor(&self, name: &str) -> Result<Tensor> {
        self.reject_pre_quantized(name)?;
        self.load_raw_tensor(&format!("{name}.weight"))
    }

    /// The token embeddings `{name}.weight`, and, unless they are stored quantized, the f32
    /// values and shape read for them: the model keeps those as its host
    /// lookup table, and a tied `lm_head` is made from them, so the
    /// checkpoint's table is read once and never read back from the GPU.
    ///
    /// A frozen table is looked up from that host copy only, so its GPU copy
    /// is stored at the linear weight type ([`linear_dtype`](Self::linear_dtype)):
    /// half the memory with f16 weights. A table that trains stays f32.
    /// With an f16 GPU table the host copy holds the values rounded to f16,
    /// the ones the GPU table holds, so the lookup on the host and the gather
    /// on the GPU read the same numbers (as `transformers` does in float16).
    #[allow(clippy::type_complexity)]
    fn load_embeddings(&self, name: &str) -> Result<(Tensor, Option<(Vec<f32>, Vec<usize>)>)> {
        if self.has(&format!("{name}.scales"))? {
            return Ok((self.load_tensor(name)?, None));
        }
        let (data, shape) = self.read(&format!("{name}.weight"))?;
        let mut data = data;
        let table = match self.linear_dtype() {
            DType::FP16 => {
                let table = UnifiedTensor::from_f32_as_f16(&self.ctx, &data, &shape);
                // The rounding of `from_f32_as_f16`, so the host copy is the
                // widened GPU table. A tied head made from it later rounds to
                // the same f16 values, since rounding twice changes nothing.
                UnifiedTensor::round_through_f16(&mut data);
                table
            }
            _ => UnifiedTensor::new(&self.ctx, &data, &shape),
        };
        Ok((self.wrap(table), Some((data, shape))))
    }

    fn load_raw_tensor(&self, name: &str) -> Result<Tensor> {
        let (data, shape) = self.read(name)?;
        Ok(self.wrap(UnifiedTensor::new(&self.ctx, &data, &shape)))
    }

    /// The head of a tied model as a layer over the f16 embedding table
    /// `embed`, or `None` when the head needs a copy of its own: the weights
    /// are not frozen f16, the 8-bit or 4-bit setting takes the head, or a
    /// LoRA adapter is on it. Such a head is made from the host copy of the
    /// table, which holds the same f16 values, so both give the same logits.
    fn tied_head(&self, embed: &Tensor, table: Option<&(Vec<f32>, Vec<usize>)>) -> Option<Linear> {
        let [vocab, hidden] = table?.1[..] else {
            return None;
        };
        let taken_by_q4 = self.q4_for("lm_head.weight", &[hidden, vocab]).is_some();
        let has_lora = self.lora_config.as_ref().is_some_and(|cfg| {
            cfg.target_modules
                .iter()
                .any(|m| lora_target_matches(m, "lm_head"))
        });
        if self.trainable_base
            || self.linear_dtype() != DType::FP16
            || self.q8_for(&[hidden, vocab])
            || taken_by_q4
            || has_lora
        {
            return None;
        }
        Linear::tied(embed)
    }

    /// The frozen f16 weight `name` of a FerroPack file, uploaded from the
    /// `[in, out]` f16 bytes the file holds: one copy from the map to the GPU
    /// buffer, with no widening, transpose or rounding. `None` when the
    /// weight does not come from a pack or this build stores it another way
    /// (trainable, 8-bit, 4-bit or f32 weights), so the caller reads it as
    /// f32.
    fn upload_packed_linear(&self, name: &str) -> Result<Option<UnifiedTensor>> {
        if self.trainable_base
            || self.linear_dtype() != DType::FP16
            || self.weights.pack().is_none()
        {
            return Ok(None);
        }
        let Some(meta) = self.weights.get_tensor_info(name).map_err(|e| {
            BuildError::Other(format!("cannot read {name} from the checkpoint: {e}"))
        })?
        else {
            return Ok(None);
        };
        let logical: Vec<usize> = meta.shape.iter().rev().copied().collect();
        if self.q8_for(&logical) || self.q4_for(name, &logical).is_some() {
            return Ok(None);
        }
        let mut uploaded = None;
        let found = self
            .weights
            .read_packed_linear(name, |bytes, shape| {
                uploaded = Some(UnifiedTensor::from_f16_bytes(&self.ctx, bytes, shape));
            })
            .map_err(|e| BuildError::Other(format!("failed to load weight {name}: {e}")))?;
        match uploaded.filter(|_| found) {
            Some(result) => result
                .map(Some)
                .map_err(|e| BuildError::Other(format!("{name}: {e}"))),
            None => Ok(None),
        }
    }

    /// The frozen f16 weight `name` of a safetensors file, transposed and
    /// rounded straight from the bytes of the file. `None` when this build
    /// stores it another way or the file holds something else than a float
    /// matrix, so the caller reads it as f32.
    fn upload_stored_linear(&self, name: &str) -> Result<Option<UnifiedTensor>> {
        if self.linear_dtype() != DType::FP16 || self.weights.pack().is_some() {
            return Ok(None);
        }
        let Some(meta) = self.weights.get_tensor_info(name).map_err(|e| {
            BuildError::Other(format!("cannot read {name} from the checkpoint: {e}"))
        })?
        else {
            return Ok(None);
        };
        let stored = match meta.dtype {
            Dtype::F32 => StoredFloat::F32,
            Dtype::F16 => StoredFloat::F16,
            Dtype::BF16 => StoredFloat::BF16,
            _ => return Ok(None),
        };
        let [rows, cols] = meta.shape[..] else {
            return Ok(None);
        };
        let logical = [cols, rows];
        if self.q8_for(&logical) || self.q4_for(name, &logical).is_some() {
            return Ok(None);
        }
        let mut uploaded = None;
        self.weights
            .read_bytes(name, |bytes, _| {
                uploaded = Some(UnifiedTensor::from_stored_transposed(
                    &self.ctx, bytes, stored, rows, cols,
                ));
            })
            .map_err(|e| BuildError::Other(format!("failed to load weight {name}: {e}")))?;
        Ok(uploaded)
    }

    /// Load a PyTorch `[out, in]` weight transposed to `[in, out]`.
    fn load_linear_weight_tensor(&self, prefix: &str) -> Result<Tensor> {
        let name = format!("{prefix}.weight");
        if let Some(weight) = self.upload_packed_linear(&name)? {
            return Ok(self.wrap(weight));
        }
        if let Some(weight) = self.upload_stored_linear(&name)? {
            return Ok(self.wrap(weight));
        }
        let (data, shape) = self.read(&name)?;
        let weight = if let [rows, cols] = shape[..] {
            self.upload_linear_transposed(&name, &data, rows, cols)?
        } else {
            self.upload_linear(&name, &data, &shape)?
        };
        Ok(self.wrap(weight))
    }

    fn maybe_add_lora(&self, linear: Linear, module_name: &str, seed: u64) -> Linear {
        if let Some(lora_cfg) = &self.lora_config {
            if lora_cfg
                .target_modules
                .iter()
                .any(|m| lora_target_matches(m, module_name))
            {
                let shape = &linear.weight.data.shape;
                let lora = LoRAAdapter::new_seeded(
                    self.ctx.clone(),
                    shape[0],
                    shape[1],
                    lora_cfg.rank,
                    lora_cfg.alpha,
                    lora_seed(seed, module_name),
                );
                return Linear::with_lora(linear.weight, lora);
            }
        }
        linear
    }

    /// `module_name` is matched against the LoRA target modules; `seed` is
    /// the layer's seed. The adapter's own seed also depends on
    /// `module_name`, so adapters of equal shape within a layer differ too.
    fn build_linear(&self, prefix: &str, module_name: &str, seed: u64) -> Result<Linear> {
        self.reject_pre_quantized(prefix)?;
        let weight = self.load_linear_weight_tensor(prefix)?;
        let bias_name = format!("{prefix}.bias");
        let bias = if self.has(&bias_name)? {
            let bias = self.load_raw_tensor(&bias_name)?;
            let out_dim = weight.data.shape[1];
            if bias.data.shape != [out_dim] {
                return Err(BuildError::Other(format!(
                    "{bias_name} has shape {:?}, expected [{out_dim}]",
                    bias.data.shape
                )));
            }
            Some(bias)
        } else {
            None
        };
        let linear = self.maybe_add_lora(Linear::new(weight), module_name, seed);
        Ok(Linear { bias, ..linear })
    }

    fn build_rms_norm(&self, prefix: &str) -> Result<RMSNorm> {
        let weight = self.load_raw_tensor(&format!("{prefix}.weight"))?;
        Ok(RMSNorm::new(weight, self.config.norm_eps))
    }

    /// A LayerNorm from `{prefix}.weight` and `{prefix}.bias`, both of the
    /// hidden size.
    fn build_layer_norm(&self, prefix: &str) -> Result<RMSNorm> {
        let hidden = self.config.hidden_size;
        let weight = self.load_raw_tensor(&format!("{prefix}.weight"))?;
        let bias = self.load_raw_tensor(&format!("{prefix}.bias"))?;
        for (part, tensor) in [("weight", &weight), ("bias", &bias)] {
            if tensor.data.shape != [hidden] {
                return Err(BuildError::Other(format!(
                    "{prefix}.{part} has shape {:?}, expected [{hidden}]",
                    tensor.data.shape
                )));
            }
        }
        Ok(RMSNorm::layer_norm(weight, bias, self.config.norm_eps))
    }

    fn build_norm(&self, prefix: &str, kind: NormKind) -> Result<RMSNorm> {
        match kind {
            NormKind::Rms => self.build_rms_norm(prefix),
            NormKind::Layer => self.build_layer_norm(prefix),
        }
    }

    /// The per-head norm `{prefix}.weight` (`[head_dim]`) if the checkpoint
    /// has it.
    fn build_head_norm(&self, prefix: &str, head_dim: usize) -> Result<Option<RMSNorm>> {
        if !self.has(&format!("{prefix}.weight"))? {
            return Ok(None);
        }
        let norm = self.build_rms_norm(prefix)?;
        if norm.weight.data.shape != [head_dim] {
            return Err(BuildError::Other(format!(
                "{prefix}.weight has shape {:?}, expected [{head_dim}] (one weight per head dimension)",
                norm.weight.data.shape
            )));
        }
        Ok(Some(norm))
    }

    /// The full-width q or k norm `{prefix}.weight` (`[width]`) if the
    /// checkpoint has it.
    fn build_full_norm(&self, prefix: &str, width: usize) -> Result<Option<RMSNorm>> {
        if !self.has(&format!("{prefix}.weight"))? {
            return Ok(None);
        }
        let norm = self.build_rms_norm(prefix)?;
        if norm.weight.data.shape != [width] {
            return Err(BuildError::Other(format!(
                "{prefix}.weight has shape {:?}, expected [{width}] (one weight per value of the projection)",
                norm.weight.data.shape
            )));
        }
        Ok(Some(norm))
    }

    /// Builds a [`Linear`] from a row-major PyTorch `[rows, cols]` slice
    /// (transposed on upload to `[cols, rows]`) and optional `[rows]` bias.
    #[allow(clippy::too_many_arguments)]
    fn build_linear_from_rows(
        &self,
        weight_name: &str,
        data: &[f32],
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
        module_name: &str,
        seed: u64,
    ) -> Result<Linear> {
        let weight = self.wrap(self.upload_linear_transposed(weight_name, data, rows, cols)?);
        let linear = self.maybe_add_lora(Linear::new(weight), module_name, seed);
        let bias = bias.map(|b| self.wrap(UnifiedTensor::new(&self.ctx, b, &[rows])));
        Ok(Linear { bias, ..linear })
    }

    /// Reads an optional 1-D `{prefix}.bias` tensor and validates its length.
    fn read_optional_bias(&self, prefix: &str, expected: usize) -> Result<Option<Vec<f32>>> {
        let bias_name = format!("{prefix}.bias");
        if !self.has(&bias_name)? {
            return Ok(None);
        }
        let (bias, shape) = self.read(&bias_name)?;
        if shape != [expected] {
            return Err(BuildError::Other(format!(
                "{bias_name} has shape {shape:?}, expected [{expected}]"
            )));
        }
        Ok(Some(bias))
    }

    /// Loads a fused `gate_up_proj` (`[2 * inter, in]`, gate first then up, as
    /// in Phi-3/Phi-4) and splits it into separate gate and up [`Linear`]s.
    fn build_fused_gate_up(
        &self,
        prefix: &str,
        [gate, up]: [&str; 2],
        seed: u64,
    ) -> Result<(Linear, Linear)> {
        let fused_prefix = format!("{prefix}.gate_up_proj");
        self.reject_pre_quantized(&fused_prefix)?;
        let weight_name = format!("{fused_prefix}.weight");
        let (data, shape) = self.read(&weight_name)?;
        let [rows, cols] = shape[..] else {
            return Err(BuildError::Other(format!(
                "{weight_name} must be 2-D, got {shape:?}"
            )));
        };
        if rows == 0 || !rows.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "{weight_name} has {rows} rows, expected a positive even count (2 * intermediate_size)"
            )));
        }
        let inter = rows / 2;
        let bias = self.read_optional_bias(&fused_prefix, rows)?;
        let half_elems = inter * cols;
        let gate_proj = self.build_linear_from_rows(
            &format!("{prefix}.{gate}.weight"),
            &data[..half_elems],
            inter,
            cols,
            bias.as_deref().map(|b| &b[..inter]),
            &format!("gate_up_proj.{gate}"),
            seed,
        )?;
        let up_proj = self.build_linear_from_rows(
            &format!("{prefix}.{up}.weight"),
            &data[half_elems..],
            inter,
            cols,
            bias.as_deref().map(|b| &b[inter..]),
            &format!("gate_up_proj.{up}"),
            seed,
        )?;
        Ok((gate_proj, up_proj))
    }

    /// Loads a fused `qkv_proj` (`[q_out + 2 * kv_out, in]`, Q then K then V,
    /// as in Phi-3/Phi-4) and splits it into separate Q, K and V [`Linear`]s.
    fn build_fused_qkv(
        &self,
        prefix: &str,
        [q_name, k_name, v_name]: [&str; 3],
        q_out: usize,
        kv_out: usize,
        seed: u64,
    ) -> Result<[Linear; 3]> {
        let fused_prefix = format!("{prefix}.qkv_proj");
        self.reject_pre_quantized(&fused_prefix)?;
        let weight_name = format!("{fused_prefix}.weight");
        let (data, shape) = self.read(&weight_name)?;
        let total_out = q_out + 2 * kv_out;
        let [rows, cols] = shape[..] else {
            return Err(BuildError::Other(format!(
                "{weight_name} must be 2-D, got {shape:?}"
            )));
        };
        if rows != total_out {
            return Err(BuildError::Other(format!(
                "{weight_name} has {rows} rows, expected {total_out} (q={q_out} + k={kv_out} + v={kv_out})"
            )));
        }
        let bias = self.read_optional_bias(&fused_prefix, total_out)?;
        let [q_data, k_data, v_data] = split_contiguous_qkv(&data, q_out, kv_out, cols);
        let q_proj = self.build_linear_from_rows(
            &format!("{prefix}.{q_name}.weight"),
            q_data,
            q_out,
            cols,
            bias.as_deref().map(|b| &b[..q_out]),
            &format!("qkv_proj.{q_name}"),
            seed,
        )?;
        let k_proj = self.build_linear_from_rows(
            &format!("{prefix}.{k_name}.weight"),
            k_data,
            kv_out,
            cols,
            bias.as_deref().map(|b| &b[q_out..q_out + kv_out]),
            &format!("qkv_proj.{k_name}"),
            seed,
        )?;
        let v_proj = self.build_linear_from_rows(
            &format!("{prefix}.{v_name}.weight"),
            v_data,
            kv_out,
            cols,
            bias.as_deref().map(|b| &b[q_out + kv_out..]),
            &format!("qkv_proj.{v_name}"),
            seed,
        )?;
        Ok([q_proj, k_proj, v_proj])
    }

    fn build_mlp(&self, spec: &FamilySpec, prefix: &str, seed: u64) -> Result<MLP> {
        let [gate, up, down] = spec.names.mlp_proj;
        let (gate_proj, up_proj) = if !spec.gated_mlp {
            (
                None,
                self.build_linear(&format!("{prefix}.{up}"), up, seed)?,
            )
        } else if self.has(&format!("{prefix}.{gate}.weight"))? {
            (
                Some(self.build_linear(&format!("{prefix}.{gate}"), gate, seed)?),
                self.build_linear(&format!("{prefix}.{up}"), up, seed)?,
            )
        } else if self.has(&format!("{prefix}.gate_up_proj.weight"))? {
            let (gate_proj, up_proj) = self.build_fused_gate_up(prefix, [gate, up], seed)?;
            (Some(gate_proj), up_proj)
        } else {
            return Err(BuildError::Other(format!(
                "missing MLP projections: neither {prefix}.{gate}.weight nor {prefix}.gate_up_proj.weight found"
            )));
        };
        Ok(MLP {
            gate_proj,
            up_proj,
            down_proj: self.build_linear(&format!("{prefix}.{down}"), down, seed)?,
            act: spec.act,
            fused: FusedSlot::default(),
        })
    }

    fn build_attention(
        &self,
        spec: &FamilySpec,
        layer_idx: usize,
        prefix: &str,
        seed: u64,
    ) -> Result<Attention> {
        let n_heads = self.config.num_attention_heads;
        let num_kv_heads = self.config.num_key_value_heads.unwrap_or(n_heads);
        let head_dim = self
            .config
            .head_dim
            .unwrap_or(self.config.hidden_size / n_heads.max(1));
        if n_heads == 0 || num_kv_heads == 0 || !n_heads.is_multiple_of(num_kv_heads) {
            return Err(BuildError::Other(format!(
                "num_attention_heads ({n_heads}) must be a positive multiple of num_key_value_heads ({num_kv_heads})"
            )));
        }
        let rope = spec.positions == Positions::Rope;
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(2) {
            return Err(BuildError::Other(if rope {
                format!(
                    "head_dim {head_dim} is not supported (RoPE needs an even size, and the attention kernel handles at most 128)"
                )
            } else {
                format!(
                    "head_dim {head_dim} is not supported (the attention kernel needs an even size of at most 128)"
                )
            }));
        }
        if self.has(&format!("{prefix}.q_layernorm.weight"))? {
            return Err(BuildError::Other(
                "LFM2 per-head q/k layernorm is not supported yet".into(),
            ));
        }
        let [q_name, k_name, v_name, o_name] = spec.names.attn_proj;
        let [q_norm, k_norm] = spec.names.head_norms;

        let has_rope = spec.has_rope(layer_idx);
        let rope_theta = spec.rope_theta;
        let rotary_dim = spec.rotary_dim(head_dim);
        // The table is built once per layer; it is `rotary_dim / 2` floats.
        let rope_inv_freq = spec
            .rope
            .filter(|_| has_rope)
            .map(|scaling| {
                RopeFreqs::new(
                    &self.ctx,
                    &scaling.inv_freq(rotary_dim, rope_theta),
                    rotary_dim,
                )
            })
            .transpose()
            .map_err(|e| BuildError::Other(e.to_string()))?;

        let [q_proj, k_proj, v_proj] = if self.has(&format!("{prefix}.{q_name}.weight"))? {
            [
                self.build_linear(&format!("{prefix}.{q_name}"), q_name, seed)?,
                self.build_linear(&format!("{prefix}.{k_name}"), k_name, seed)?,
                self.build_linear(&format!("{prefix}.{v_name}"), v_name, seed)?,
            ]
        } else if self.has(&format!("{prefix}.qkv_proj.weight"))? {
            self.build_fused_qkv(
                prefix,
                [q_name, k_name, v_name],
                n_heads * head_dim,
                num_kv_heads * head_dim,
                seed,
            )?
        } else {
            return Err(BuildError::Other(format!(
                "missing attention projections: neither {prefix}.{q_name}.weight nor {prefix}.qkv_proj.weight found"
            )));
        };

        let o_proj = self.build_linear(&format!("{prefix}.{o_name}"), o_name, seed)?;
        let (q_width, kv_width) = (n_heads * head_dim, num_kv_heads * head_dim);
        for (name, found, wanted) in [
            (q_name, q_proj.out_features(), q_width),
            (k_name, k_proj.out_features(), kv_width),
            (v_name, v_proj.out_features(), kv_width),
            (o_name, o_proj.in_features(), q_width),
        ] {
            if found != wanted {
                return Err(BuildError::Other(format!(
                    "{prefix}.{name}.weight has {found} values for all heads, but config.json gives {wanted}: num_attention_heads {n_heads}, num_key_value_heads {num_kv_heads}, head_dim {head_dim}"
                )));
            }
        }

        let q_norm = if spec.architecture == Architecture::Olmo2 {
            self.build_full_norm(&format!("{prefix}.{q_norm}"), q_width)?
        } else {
            self.build_head_norm(&format!("{prefix}.{q_norm}"), head_dim)?
        };
        let k_norm = if spec.architecture == Architecture::Olmo2 {
            self.build_full_norm(&format!("{prefix}.{k_norm}"), kv_width)?
        } else {
            self.build_head_norm(&format!("{prefix}.{k_norm}"), head_dim)?
        };
        Ok(Attention {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            head_dim,
            rotary_dim,
            num_kv_heads,
            dropout_prob: self.config.attention_dropout.unwrap_or(0.0),
            rope_theta: rope_theta as f32,
            rope_inv_freq,
            q_norm,
            k_norm,
            window: spec.window(layer_idx),
            attention_scale: spec.attention_scale,
            rope: has_rope,
            alibi: None,
            fused: FusedSlot::default(),
        })
    }

    /// A projection of a GPT-2 block from a weight already read as
    /// `[in, out]` (the `Conv1D` layout, so no transpose) and its bias.
    /// `internal` names the weight for the 4-bit and f16 selection, and
    /// `module_name` is matched against the LoRA target modules.
    fn gpt2_linear(
        &self,
        internal: &str,
        data: &[f32],
        shape: [usize; 2],
        bias: &[f32],
        module_name: &str,
        seed: u64,
    ) -> Result<Linear> {
        let weight = self.wrap(self.upload_linear(&format!("{internal}.weight"), data, &shape)?);
        let linear = self.maybe_add_lora(Linear::new(weight), module_name, seed);
        let bias = self.wrap(UnifiedTensor::new(&self.ctx, bias, &[bias.len()]));
        Ok(Linear {
            bias: Some(bias),
            ..linear
        })
    }

    /// Reads the `Conv1D` weight `{prefix}.weight` and bias `{prefix}.bias`
    /// and checks that they are `[rows, cols]` and `[cols]`.
    fn read_conv1d(&self, prefix: &str, rows: usize, cols: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        self.reject_pre_quantized(prefix)?;
        let (data, shape) = self.read(&format!("{prefix}.weight"))?;
        if shape != [rows, cols] {
            return Err(BuildError::Other(format!(
                "{prefix}.weight has shape {shape:?}, expected [{rows}, {cols}] (GPT-2 stores a projection as [in, out])"
            )));
        }
        let (bias, bias_shape) = self.read(&format!("{prefix}.bias"))?;
        if bias_shape != [cols] {
            return Err(BuildError::Other(format!(
                "{prefix}.bias has shape {bias_shape:?}, expected [{cols}]"
            )));
        }
        Ok((data, bias))
    }

    /// One GPT-2 block. `ckpt_prefix` is `transformer.` or empty, and the
    /// weights are named `model.layers.N....` inside the model.
    fn build_gpt2_layer(
        &self,
        spec: &FamilySpec,
        ckpt_prefix: &str,
        layer_idx: usize,
    ) -> Result<Lfm2Block> {
        let names = &spec.names;
        let ckpt = format!("{ckpt_prefix}{}.{layer_idx}", names.layers);
        let own = format!("model.layers.{layer_idx}");
        let seed = layer_idx as u64 + 1;
        let hidden = self.config.hidden_size;
        let inner = self.config.intermediate_size;
        let n_heads = self.config.num_attention_heads;
        if n_heads == 0 || !hidden.is_multiple_of(n_heads) {
            return Err(BuildError::Other(format!(
                "n_embd ({hidden}) must be a positive multiple of n_head ({n_heads})"
            )));
        }
        let head_dim = hidden / n_heads;
        if head_dim > 128 || !head_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "head_dim {head_dim} is not supported (the attention kernel needs an even size of at most 128)"
            )));
        }

        // c_attn holds q, k and v side by side: [hidden, 3 * hidden], and a
        // bias of 3 * hidden.
        let attn = format!("{ckpt}.{}", names.attn);
        let (qkv, qkv_bias) = self.read_conv1d(&format!("{attn}.c_attn"), hidden, 3 * hidden)?;
        let [q_w, k_w, v_w] = split_columns(&qkv, hidden);
        let [q_b, k_b, v_b] = split_columns(&qkv_bias, 1);
        let own_attn = format!("{own}.self_attn");
        let square = [hidden, hidden];
        let (o_w, o_b) = self.read_conv1d(&format!("{attn}.c_proj"), hidden, hidden)?;
        // The module names hold "c_attn" so that a target of `c_attn` picks
        // all three, as it does in PEFT, and `q_proj` picks one.
        let attention = Attention {
            q_proj: self.gpt2_linear(
                &format!("{own_attn}.q_proj"),
                &q_w,
                square,
                &q_b,
                "c_attn.q_proj",
                seed,
            )?,
            k_proj: self.gpt2_linear(
                &format!("{own_attn}.k_proj"),
                &k_w,
                square,
                &k_b,
                "c_attn.k_proj",
                seed,
            )?,
            v_proj: self.gpt2_linear(
                &format!("{own_attn}.v_proj"),
                &v_w,
                square,
                &v_b,
                "c_attn.v_proj",
                seed,
            )?,
            o_proj: self.gpt2_linear(
                &format!("{own_attn}.c_proj"),
                &o_w,
                square,
                &o_b,
                "attn.c_proj",
                seed,
            )?,
            n_heads,
            head_dim,
            rotary_dim: head_dim,
            num_kv_heads: n_heads,
            dropout_prob: self.config.attention_dropout.unwrap_or(0.0),
            rope_theta: spec.rope_theta as f32,
            rope_inv_freq: None,
            q_norm: None,
            k_norm: None,
            window: None,
            attention_scale: None,
            rope: false,
            alibi: None,
            fused: FusedSlot::default(),
        };

        let [_, up, down] = names.mlp_proj;
        let mlp_ckpt = format!("{ckpt}.{}", names.mlp);
        let own_mlp = format!("{own}.mlp");
        let (up_w, up_b) = self.read_conv1d(&format!("{mlp_ckpt}.{up}"), hidden, inner)?;
        let (down_w, down_b) = self.read_conv1d(&format!("{mlp_ckpt}.{down}"), inner, hidden)?;
        let mlp = MLP {
            gate_proj: None,
            up_proj: self.gpt2_linear(
                &format!("{own_mlp}.{up}"),
                &up_w,
                [hidden, inner],
                &up_b,
                &format!("mlp.{up}"),
                seed,
            )?,
            down_proj: self.gpt2_linear(
                &format!("{own_mlp}.{down}"),
                &down_w,
                [inner, hidden],
                &down_b,
                &format!("mlp.{down}"),
                seed,
            )?,
            act: spec.act,
            fused: FusedSlot::default(),
        };
        Ok(Lfm2Block {
            operator_norm: self.build_layer_norm(&format!("{ckpt}.{}", names.operator_norm))?,
            op: Lfm2LayerOp::Attention(attention),
            ffn_norm: Some(self.build_layer_norm(&format!("{ckpt}.{}", names.ffn_norm))?),
            mlp,
            residual_scale: 1.0,
            parallel_residual: false,
            post_norm: false,
        })
    }

    /// One GPT-NeoX or BLOOM block. Both store `query_key_value` in the
    /// head-interleaved `[n_heads, 3, head_dim, ...]` layout, and the weights
    /// are named `model.layers.N....` inside the model.
    fn build_interleaved_qkv_layer(
        &self,
        spec: &FamilySpec,
        ckpt_prefix: &str,
        layer_idx: usize,
        alibi: Option<&Alibi>,
    ) -> Result<Lfm2Block> {
        let is_bloom = spec.architecture == Architecture::Bloom;
        let family_name = if is_bloom { "BLOOM" } else { "GPT-NeoX" };
        let rope = spec.positions == Positions::Rope;
        let names = &spec.names;
        let ckpt = format!("{ckpt_prefix}{}.{layer_idx}", names.layers);
        let own_attn = format!("model.layers.{layer_idx}.self_attn");
        let seed = layer_idx as u64 + 1;
        let hidden = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        if n_heads == 0 || !hidden.is_multiple_of(n_heads) {
            return Err(BuildError::Other(format!(
                "hidden_size ({hidden}) must be a positive multiple of num_attention_heads ({n_heads})"
            )));
        }
        let head_dim = self.config.head_dim.unwrap_or(hidden / n_heads);
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(2) {
            return Err(BuildError::Other(if rope {
                format!(
                    "head_dim {head_dim} is not supported (RoPE needs an even size, and the attention kernel handles at most 128)"
                )
            } else {
                format!(
                    "head_dim {head_dim} is not supported (the attention kernel needs an even size of at most 128)"
                )
            }));
        }
        if n_heads * head_dim != hidden {
            return Err(BuildError::Other(format!(
                "num_attention_heads ({n_heads}) * head_dim ({head_dim}) must equal hidden_size ({hidden}) for {family_name}"
            )));
        }
        let rotary_dim = spec.rotary_dim(head_dim);
        let use_attn_bias = is_bloom || self.config.attention_bias.unwrap_or(true);

        let attn_ckpt = format!("{ckpt}.{}", names.attn);
        let qkv_prefix = format!("{attn_ckpt}.query_key_value");
        self.reject_pre_quantized(&qkv_prefix)?;
        let qkv_weight_name = format!("{qkv_prefix}.weight");
        let (qkv_data, qkv_shape) = self.read(&qkv_weight_name)?;
        let [rows, cols] = qkv_shape[..] else {
            return Err(BuildError::Other(format!(
                "{qkv_weight_name} must be 2-D, got {qkv_shape:?}"
            )));
        };
        if rows != 3 * hidden || cols != hidden {
            return Err(BuildError::Other(format!(
                "{qkv_weight_name} has shape {qkv_shape:?}, expected [{}, {hidden}]",
                3 * hidden
            )));
        }
        let qkv_bias = if use_attn_bias {
            let bias = self.read_optional_bias(&qkv_prefix, 3 * hidden)?;
            if is_bloom && bias.is_none() {
                return Err(BuildError::Other(format!("{qkv_prefix}.bias is missing")));
            }
            bias
        } else {
            None
        };
        let [q_w, k_w, v_w] = split_head_interleaved_qkv(&qkv_data, n_heads, head_dim, hidden);
        let [q_b, k_b, v_b] = match qkv_bias {
            Some(ref bias) => {
                let [qb, kb, vb] = split_head_interleaved_qkv(bias, n_heads, head_dim, 1);
                [Some(qb), Some(kb), Some(vb)]
            }
            None => [None, None, None],
        };
        let q_proj = self.build_linear_from_rows(
            &format!("{own_attn}.q_proj.weight"),
            &q_w,
            hidden,
            hidden,
            q_b.as_deref(),
            "query_key_value.q_proj",
            seed,
        )?;
        let k_proj = self.build_linear_from_rows(
            &format!("{own_attn}.k_proj.weight"),
            &k_w,
            hidden,
            hidden,
            k_b.as_deref(),
            "query_key_value.k_proj",
            seed,
        )?;
        let v_proj = self.build_linear_from_rows(
            &format!("{own_attn}.v_proj.weight"),
            &v_w,
            hidden,
            hidden,
            v_b.as_deref(),
            "query_key_value.v_proj",
            seed,
        )?;

        let dense_prefix = format!("{attn_ckpt}.dense");
        self.reject_pre_quantized(&dense_prefix)?;
        let dense_weight = self.load_linear_weight_tensor(&dense_prefix)?;
        let dense_bias = if use_attn_bias {
            let bias = self.read_optional_bias(&dense_prefix, hidden)?;
            if is_bloom && bias.is_none() {
                return Err(BuildError::Other(format!("{dense_prefix}.bias is missing")));
            }
            bias.map(|b| self.wrap(UnifiedTensor::new(&self.ctx, &b, &[hidden])))
        } else {
            None
        };
        let dense_lora = format!("{}.dense", names.attn);
        let o_proj = Linear {
            bias: dense_bias,
            ..self.maybe_add_lora(Linear::new(dense_weight), &dense_lora, seed)
        };

        let rope_inv_freq = if rope {
            spec.rope
                .map(|scaling| {
                    RopeFreqs::new(
                        &self.ctx,
                        &scaling.inv_freq(rotary_dim, spec.rope_theta),
                        rotary_dim,
                    )
                })
                .transpose()
                .map_err(|e| BuildError::Other(e.to_string()))?
        } else {
            None
        };

        let attention = Attention {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            head_dim,
            rotary_dim,
            num_kv_heads: n_heads,
            dropout_prob: self.config.attention_dropout.unwrap_or(0.0),
            rope_theta: spec.rope_theta as f32,
            rope_inv_freq,
            q_norm: None,
            k_norm: None,
            window: None,
            attention_scale: None,
            rope,
            alibi: alibi.cloned(),
            fused: FusedSlot::default(),
        };

        let mlp_prefix = format!("{ckpt}.{}", names.mlp);
        let mlp = self.build_mlp(spec, &mlp_prefix, seed)?;
        if is_bloom {
            let [_, up, down] = names.mlp_proj;
            for (proj, linear) in [(up, &mlp.up_proj), (down, &mlp.down_proj)] {
                if linear.bias.is_none() {
                    return Err(BuildError::Other(format!(
                        "{mlp_prefix}.{proj}.bias is missing"
                    )));
                }
            }
        }

        Ok(Lfm2Block {
            operator_norm: self.build_layer_norm(&format!("{ckpt}.{}", names.operator_norm))?,
            op: Lfm2LayerOp::Attention(attention),
            ffn_norm: Some(self.build_layer_norm(&format!("{ckpt}.{}", names.ffn_norm))?),
            mlp,
            residual_scale: 1.0,
            parallel_residual: spec.parallel_residual,
            post_norm: false,
        })
    }

    /// One Falcon-7b block: single shared `input_layernorm`, parallel
    /// attention and MLP residuals, contiguous MQA `query_key_value`
    /// (`num_kv_heads = 1`), full RoPE, and no linear biases.
    fn build_falcon_layer(
        &self,
        spec: &FamilySpec,
        ckpt_prefix: &str,
        layer_idx: usize,
    ) -> Result<Lfm2Block> {
        let names = &spec.names;
        let ckpt = format!("{ckpt_prefix}{}.{layer_idx}", names.layers);
        check_falcon_biases(self.weights, names, &ckpt)?;
        let own_attn = format!("model.layers.{layer_idx}.self_attn");
        let seed = layer_idx as u64 + 1;
        let hidden = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        if n_heads == 0 || !hidden.is_multiple_of(n_heads) {
            return Err(BuildError::Other(format!(
                "hidden_size ({hidden}) must be a positive multiple of num_attention_heads ({n_heads})"
            )));
        }
        let head_dim = self.config.head_dim.unwrap_or(hidden / n_heads);
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "head_dim {head_dim} is not supported (RoPE needs an even size, and the attention kernel handles at most 128)"
            )));
        }
        if n_heads * head_dim != hidden {
            return Err(BuildError::Other(format!(
                "num_attention_heads ({n_heads}) * head_dim ({head_dim}) must equal hidden_size ({hidden}) for Falcon"
            )));
        }
        let num_kv_heads = 1;
        let q_out = n_heads * head_dim;
        let kv_out = num_kv_heads * head_dim;
        let total_out = q_out + 2 * kv_out;

        let attn_ckpt = format!("{ckpt}.{}", names.attn);
        let qkv_prefix = format!("{attn_ckpt}.query_key_value");
        self.reject_pre_quantized(&qkv_prefix)?;
        let qkv_weight_name = format!("{qkv_prefix}.weight");
        let (qkv_data, qkv_shape) = self.read(&qkv_weight_name)?;
        let [rows, cols] = qkv_shape[..] else {
            return Err(BuildError::Other(format!(
                "{qkv_weight_name} must be 2-D, got {qkv_shape:?}"
            )));
        };
        if rows != total_out || cols != hidden {
            return Err(BuildError::Other(format!(
                "{qkv_weight_name} has shape {qkv_shape:?}, expected [{total_out}, {hidden}]"
            )));
        }
        let [q_w, k_w, v_w] = split_contiguous_qkv(&qkv_data, q_out, kv_out, cols);
        let q_proj = self.build_linear_from_rows(
            &format!("{own_attn}.q_proj.weight"),
            q_w,
            q_out,
            cols,
            None,
            "query_key_value.q_proj",
            seed,
        )?;
        let k_proj = self.build_linear_from_rows(
            &format!("{own_attn}.k_proj.weight"),
            k_w,
            kv_out,
            cols,
            None,
            "query_key_value.k_proj",
            seed,
        )?;
        let v_proj = self.build_linear_from_rows(
            &format!("{own_attn}.v_proj.weight"),
            v_w,
            kv_out,
            cols,
            None,
            "query_key_value.v_proj",
            seed,
        )?;

        let dense_prefix = format!("{attn_ckpt}.dense");
        self.reject_pre_quantized(&dense_prefix)?;
        let dense_weight = self.load_linear_weight_tensor(&dense_prefix)?;
        let dense_lora = format!("{}.dense", names.attn);
        let o_proj = self.maybe_add_lora(Linear::new(dense_weight), &dense_lora, seed);

        let rotary_dim = spec.rotary_dim(head_dim);
        let rope_inv_freq = spec
            .rope
            .map(|scaling| {
                RopeFreqs::new(
                    &self.ctx,
                    &scaling.inv_freq(rotary_dim, spec.rope_theta),
                    rotary_dim,
                )
            })
            .transpose()
            .map_err(|e| BuildError::Other(e.to_string()))?;

        let attention = Attention {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            n_heads,
            head_dim,
            rotary_dim,
            num_kv_heads,
            dropout_prob: self.config.attention_dropout.unwrap_or(0.0),
            rope_theta: spec.rope_theta as f32,
            rope_inv_freq,
            q_norm: None,
            k_norm: None,
            window: None,
            attention_scale: None,
            rope: true,
            alibi: None,
            fused: FusedSlot::default(),
        };

        let mlp_prefix = format!("{ckpt}.{}", names.mlp);
        let mlp = self.build_mlp(spec, &mlp_prefix, seed)?;
        Ok(Lfm2Block {
            operator_norm: self.build_layer_norm(&format!("{ckpt}.{}", names.operator_norm))?,
            op: Lfm2LayerOp::Attention(attention),
            ffn_norm: None,
            mlp,
            residual_scale: 1.0,
            parallel_residual: spec.parallel_residual,
            post_norm: false,
        })
    }

    /// The learned position table (`{ckpt_prefix}wpe.weight` for GPT-2 and
    /// GPT-Neo, `{ckpt_prefix}decoder.embed_positions.weight` for OPT),
    /// `[max_positions + offset, hidden]`, as an f32 tensor.
    fn load_positions(&self, spec: &FamilySpec, ckpt_prefix: &str) -> Result<Tensor> {
        let offset = spec.position_offset();
        let (name, limit_key) = match spec.architecture {
            Architecture::GptNeo => (
                format!("{ckpt_prefix}wpe.weight"),
                "max_position_embeddings",
            ),
            Architecture::Opt => (
                format!("{ckpt_prefix}decoder.embed_positions.weight"),
                "max_position_embeddings",
            ),
            _ => (format!("{ckpt_prefix}wpe.weight"), "n_positions"),
        };
        let (data, shape) = self.read(&name)?;
        let hidden = self.config.hidden_size;
        let [positions, width] = shape[..] else {
            return Err(BuildError::Other(format!(
                "{name} must be 2-D, got {shape:?}"
            )));
        };
        if width != hidden || positions <= offset {
            return Err(BuildError::Other(if offset == 0 {
                format!("{name} has shape {shape:?}, expected [positions, {hidden}]")
            } else {
                format!(
                    "{name} has shape {shape:?}, expected [positions, {hidden}] with more than {offset} rows"
                )
            }));
        }
        if let Some(n) = spec.position_limit(&self.config) {
            let expected = n.saturating_add(offset);
            if expected != positions {
                return Err(BuildError::Other(if offset == 0 {
                    format!(
                        "{name} has {positions} positions but the config says {limit_key} is {n}"
                    )
                } else {
                    format!(
                        "{name} has {positions} rows but the config says {limit_key} is {n} (expected {expected} rows with offset {offset})"
                    )
                }));
            }
        }
        Ok(self.wrap(UnifiedTensor::new(&self.ctx, &data, &shape)))
    }

    /// The checkpoint's prefix for BLOOM, GPT-2 and GPT-Neo (`transformer.`
    /// or empty), GPT-NeoX (`gpt_neox.` or empty) or OPT (`model.` or empty).
    fn family_prefix(&self, arch: Architecture) -> Result<&'static str> {
        match arch {
            Architecture::Bloom => self.optional_prefix(
                "transformer.",
                "word_embeddings.weight",
                "no BLOOM token embedding (transformer.word_embeddings.weight or word_embeddings.weight)",
            ),
            Architecture::Falcon => self.optional_prefix(
                "transformer.",
                "word_embeddings.weight",
                "no Falcon token embedding (transformer.word_embeddings.weight or word_embeddings.weight)",
            ),
            Architecture::Gpt2 => self.optional_prefix(
                "transformer.",
                "wte.weight",
                "no GPT-2 token embedding (transformer.wte.weight or wte.weight)",
            ),
            Architecture::GptNeo => self.optional_prefix(
                "transformer.",
                "wte.weight",
                "no GPT-Neo token embedding (transformer.wte.weight or wte.weight)",
            ),
            Architecture::GptNeoX => self.optional_prefix(
                "gpt_neox.",
                "embed_in.weight",
                "no GPT-NeoX token embedding (gpt_neox.embed_in.weight or embed_in.weight)",
            ),
            Architecture::Opt => self.optional_prefix(
                "model.",
                "decoder.embed_tokens.weight",
                "no OPT token embedding (model.decoder.embed_tokens.weight or decoder.embed_tokens.weight)",
            ),
            Architecture::Llama
            | Architecture::Lfm2
            | Architecture::Olmo2
            | Architecture::Phi
            | Architecture::StableLm
            | Architecture::Starcoder2 => Ok(""),
        }
    }

    fn optional_prefix(
        &self,
        prefix: &'static str,
        tensor: &str,
        missing_msg: &str,
    ) -> Result<&'static str> {
        if self.has(&format!("{prefix}{tensor}"))? {
            Ok(prefix)
        } else if self.has(tensor)? {
            Ok("")
        } else {
            Err(BuildError::Other(missing_msg.into()))
        }
    }

    fn build_conv(&self, prefix: &str, seed: u64) -> Result<Lfm2Conv> {
        let conv_weight = self.load_raw_tensor(&format!("{prefix}.conv.weight"))?;
        // LFM uses no conv bias typically, create zero tensor
        let conv_bias = self.wrap(UnifiedTensor::zeros(&self.ctx, &[self.config.hidden_size]));

        Ok(Lfm2Conv {
            in_proj: self.build_linear(&format!("{prefix}.in_proj"), "in_proj", seed)?,
            conv_weight,
            conv_bias,
            out_proj: self.build_linear(&format!("{prefix}.out_proj"), "out_proj", seed)?,
        })
    }

    fn build_layer(
        &self,
        spec: &FamilySpec,
        ckpt_prefix: &str,
        layer_idx: usize,
    ) -> Result<Lfm2Block> {
        let names = &spec.names;
        let prefix = format!("{ckpt_prefix}{}.{layer_idx}", names.layers);
        if spec.architecture == Architecture::Phi {
            check_phi_biases(self.weights, names, &prefix)?;
        }
        if spec.architecture == Architecture::StableLm {
            check_stablelm_tensors(
                self.weights,
                self.config.use_qkv_bias.unwrap_or(false),
                spec.parallel_residual,
                names,
                &prefix,
            )?;
        }
        if spec.architecture == Architecture::Olmo2 {
            check_olmo2_tensors(
                self.weights,
                self.config.attention_bias.unwrap_or(false),
                names,
                &prefix,
            )?;
        }
        if spec.architecture == Architecture::Starcoder2 {
            check_starcoder2_biases(
                self.weights,
                self.config.use_bias.unwrap_or(true),
                names,
                &prefix,
            )?;
        }
        let seed = layer_idx as u64 + 1;
        let op = match spec.layer(layer_idx)? {
            LayerKind::Conv => Lfm2LayerOp::Conv(self.build_conv(&format!("{prefix}.conv"), seed)?),
            LayerKind::Attention => Lfm2LayerOp::Attention(self.build_attention(
                spec,
                layer_idx,
                &format!("{prefix}.{}", names.attn),
                seed,
            )?),
        };
        let mlp_prefix = if names.mlp.is_empty() {
            prefix.clone()
        } else {
            format!("{prefix}.{}", names.mlp)
        };
        Ok(Lfm2Block {
            operator_norm: self
                .build_norm(&format!("{prefix}.{}", names.operator_norm), spec.norm)?,
            op,
            ffn_norm: if names.ffn_norm.is_empty()
                || (spec.architecture == Architecture::StableLm && spec.parallel_residual)
            {
                None
            } else {
                Some(self.build_norm(&format!("{prefix}.{}", names.ffn_norm), spec.norm)?)
            },
            mlp: self.build_mlp(spec, &mlp_prefix, seed)?,
            residual_scale: spec.residual_scale,
            parallel_residual: spec.parallel_residual,
            post_norm: spec.post_norm,
        })
    }

    fn build_tied_head(
        &self,
        embed_tokens: &Tensor,
        embed_table: Option<&(Vec<f32>, Vec<usize>)>,
        embed_name: &str,
    ) -> Result<Linear> {
        if let Some(head) = self.borrowed_head(embed_tokens) {
            return Ok(head);
        }
        if let Some(head) = self.tied_head(embed_tokens, embed_table) {
            // Tied embeddings with a frozen f16 table: the head reads the
            // table as it is stored, so there is no second copy on the GPU.
            return Ok(head);
        }
        // Tied embeddings: the head is embed_tokens^T, `[hidden, vocab]`,
        // made from the table already in memory.
        let read_again;
        let (data, shape) = match embed_table {
            Some((data, shape)) => (data.as_slice(), shape.as_slice()),
            None => {
                read_again = self.read(&format!("{embed_name}.weight"))?;
                (read_again.0.as_slice(), read_again.1.as_slice())
            }
        };
        let [vocab, hidden] = shape[..] else {
            return Err(BuildError::Other(format!(
                "{embed_name}.weight must be 2-D, got {shape:?}"
            )));
        };
        let weight = self.upload_linear_transposed("lm_head.weight", data, vocab, hidden)?;
        Ok(self.maybe_add_lora(Linear::new(self.wrap(weight)), "lm_head", 0))
    }

    /// Fails unless `tensor` has one row per token of `vocab_size`. A larger
    /// vocab_size panicked in the forward, and a smaller one gave wrong text
    /// with exit code 0, since token ids and logits past it were cut.
    fn check_vocab_rows(&self, tensor: &str, rows: usize) -> Result<()> {
        let vocab = self.config.vocab_size;
        if rows != vocab {
            return Err(BuildError::Other(format!(
                "{tensor} has {rows} rows, one per token, but config.json gives vocab_size {vocab}"
            )));
        }
        Ok(())
    }

    /// Build the complete model, or explain which weight or setting is
    /// missing or unsupported.
    pub fn build(self) -> Result<Lfm2Model> {
        if self.q4.is_some() && self.trainable_base {
            return Err(BuildError::Other(
                "4-bit base weights (with_q4_weights / --q4-weights) cannot train: \
                 use them with LoRA adapters only, or load the base weights without 4-bit storage"
                    .into(),
            ));
        }
        if self.q8 && self.trainable_base {
            return Err(BuildError::Other(
                "8-bit base weights (with_q8_weights / --q8-weights) cannot train: \
                 use them with LoRA adapters only, or load the base weights without 8-bit storage"
                    .into(),
            ));
        }
        if self.q8 && self.q4.is_some() {
            return Err(BuildError::Other(
                "8-bit and 4-bit base weights cannot be combined: choose one of \
                 with_q8_weights and with_q4_weights"
                    .into(),
            ));
        }
        if self.q8 && !self.engine.q8_available(&self.ctx) {
            return Err(BuildError::Other(
                "8-bit base weights are not available on this device: its shader \
                 compiler refused the 8-bit kernel"
                    .into(),
            ));
        }
        self.check_not_pre_quantized()?;
        let spec = family_spec(&self.config)?;
        let arch = spec.architecture;
        let n_layers = self.config.num_hidden_layers;
        log::info!("building {arch:?} model with {n_layers} layers");

        let ckpt_prefix = self.family_prefix(arch)?;
        let embed_name = match arch {
            Architecture::Bloom | Architecture::Falcon => format!("{ckpt_prefix}word_embeddings"),
            Architecture::Gpt2 | Architecture::GptNeo => format!("{ckpt_prefix}wte"),
            Architecture::GptNeoX => format!("{ckpt_prefix}embed_in"),
            Architecture::Opt => format!("{ckpt_prefix}decoder.embed_tokens"),
            Architecture::Llama
            | Architecture::Lfm2
            | Architecture::Olmo2
            | Architecture::Phi
            | Architecture::StableLm
            | Architecture::Starcoder2 => "model.embed_tokens".to_string(),
        };
        let (embed_tokens, embed_table) = self.load_embeddings(&embed_name)?;
        self.check_vocab_rows(
            &format!("{embed_name}.weight"),
            embed_tokens.data.shape.first().copied().unwrap_or(0),
        )?;
        let in_file = stored_layers(self.weights.tensor_names());
        if in_file > n_layers {
            log::warn!(
                "the weights hold {in_file} layers, but config.json gives num_hidden_layers {n_layers}: layers {n_layers} to {} are not used",
                in_file - 1
            );
        }
        let embedding_norm = if arch == Architecture::Bloom {
            Some(self.build_layer_norm(&format!("{ckpt_prefix}word_embeddings_layernorm"))?)
        } else {
            None
        };
        let bloom_alibi = (arch == Architecture::Bloom).then(|| {
            Alibi::new(
                &self.ctx,
                self.config.num_attention_heads,
                ALIBI_DEFAULT_POSITIONS,
            )
        });
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            layers.push(match arch {
                Architecture::Gpt2 => self.build_gpt2_layer(&spec, ckpt_prefix, i)?,
                Architecture::GptNeoX => {
                    self.build_interleaved_qkv_layer(&spec, ckpt_prefix, i, None)?
                }
                Architecture::Bloom => {
                    self.build_interleaved_qkv_layer(&spec, ckpt_prefix, i, bloom_alibi.as_ref())?
                }
                Architecture::Falcon => self.build_falcon_layer(&spec, ckpt_prefix, i)?,
                Architecture::Llama
                | Architecture::Lfm2
                | Architecture::Olmo2
                | Architecture::GptNeo
                | Architecture::Opt
                | Architecture::Phi
                | Architecture::StableLm
                | Architecture::Starcoder2 => self.build_layer(&spec, ckpt_prefix, i)?,
            });
        }

        let mut final_norm = None;
        for name in spec.names.final_norms {
            let name = format!("{ckpt_prefix}{name}");
            if self.has(&format!("{name}.weight"))? {
                final_norm = Some(self.build_norm(&name, spec.norm)?);
                break;
            }
        }
        let norm_f = final_norm.ok_or_else(|| {
            let tried: Vec<String> = spec
                .names
                .final_norms
                .iter()
                .map(|name| format!("{ckpt_prefix}{name}.weight"))
                .collect();
            BuildError::Other(format!("no final norm ({})", tried.join(" or ")))
        })?;
        if arch == Architecture::Olmo2 && self.has(&format!("{ckpt_prefix}model.norm.bias"))? {
            return Err(BuildError::Other(format!(
                "{ckpt_prefix}model.norm.bias is present but OLMo 2 has no bias on this norm"
            )));
        }

        let lm_head = if arch == Architecture::GptNeoX {
            let has_embed_out = self.has("embed_out.weight")?;
            let has_lm_head = self.has("lm_head.weight")?;
            if has_embed_out && has_lm_head {
                return Err(BuildError::Other(
                    "GPT-NeoX checkpoint has both embed_out.weight and lm_head.weight; only one output head is supported"
                        .into(),
                ));
            }
            if has_embed_out {
                self.build_linear("embed_out", "lm_head", 0)?
            } else if has_lm_head {
                self.build_linear("lm_head", "lm_head", 0)?
            } else if self.config.tie_word_embeddings == Some(true) {
                self.build_tied_head(&embed_tokens, embed_table.as_ref(), &embed_name)?
            } else {
                return Err(BuildError::Other(
                    "GPT-NeoX checkpoint has no output head (embed_out.weight or lm_head.weight) and tie_word_embeddings is not true"
                        .into(),
                ));
            }
        } else if arch == Architecture::Bloom {
            if self.has("lm_head.weight")? {
                self.build_linear("lm_head", "lm_head", 0)?
            } else if self.config.tie_word_embeddings.unwrap_or(true) {
                self.build_tied_head(&embed_tokens, embed_table.as_ref(), &embed_name)?
            } else {
                return Err(BuildError::Other(
                    "BLOOM checkpoint has no lm_head.weight and tie_word_embeddings is false"
                        .into(),
                ));
            }
        } else if arch == Architecture::Falcon {
            if self.has("lm_head.bias")? {
                return Err(BuildError::Other(
                    "lm_head.bias is present but bias is false".into(),
                ));
            }
            if self.has("lm_head.weight")? {
                self.build_linear("lm_head", "lm_head", 0)?
            } else if self.config.tie_word_embeddings.unwrap_or(true) {
                self.build_tied_head(&embed_tokens, embed_table.as_ref(), &embed_name)?
            } else {
                return Err(BuildError::Other(
                    "Falcon checkpoint has no lm_head.weight and tie_word_embeddings is false"
                        .into(),
                ));
            }
        } else if arch == Architecture::Phi {
            if !self.has("lm_head.weight")? {
                return Err(BuildError::Other(
                    "Phi checkpoint is missing lm_head.weight".into(),
                ));
            }
            if !self.has("lm_head.bias")? {
                return Err(BuildError::Other(
                    "Phi checkpoint is missing lm_head.bias".into(),
                ));
            }
            self.build_linear("lm_head", "lm_head", 0)?
        } else if arch == Architecture::StableLm {
            if self.has("lm_head.bias")? {
                return Err(BuildError::Other(
                    "lm_head.bias is present but StableLM has no bias on this projection".into(),
                ));
            }
            if self.has("lm_head.weight")? {
                self.build_linear("lm_head", "lm_head", 0)?
            } else if self.config.tie_word_embeddings.unwrap_or(false) {
                self.build_tied_head(&embed_tokens, embed_table.as_ref(), &embed_name)?
            } else {
                return Err(BuildError::Other(
                    "StableLM checkpoint has no lm_head.weight and tie_word_embeddings is false"
                        .into(),
                ));
            }
        } else if arch == Architecture::Olmo2 {
            if self.has("lm_head.bias")? {
                return Err(BuildError::Other(
                    "lm_head.bias is present but OLMo 2 has no bias on this projection".into(),
                ));
            }
            if self.has("lm_head.weight")? {
                self.build_linear("lm_head", "lm_head", 0)?
            } else if self.config.tie_word_embeddings.unwrap_or(false) {
                self.build_tied_head(&embed_tokens, embed_table.as_ref(), &embed_name)?
            } else {
                return Err(BuildError::Other(
                    "OLMo 2 checkpoint has no lm_head.weight and tie_word_embeddings is false"
                        .into(),
                ));
            }
        } else if arch == Architecture::Starcoder2 {
            if self.has("lm_head.weight")? {
                self.build_linear("lm_head", "lm_head", 0)?
            } else if self.config.tie_word_embeddings.unwrap_or(true) {
                self.build_tied_head(&embed_tokens, embed_table.as_ref(), &embed_name)?
            } else {
                return Err(BuildError::Other(
                    "StarCoder2 checkpoint has no lm_head.weight and tie_word_embeddings is false"
                        .into(),
                ));
            }
        } else if self.has("lm_head.weight")? {
            self.build_linear("lm_head", "lm_head", 0)?
        } else {
            self.build_tied_head(&embed_tokens, embed_table.as_ref(), &embed_name)?
        };
        self.check_vocab_rows("the output head (lm_head)", lm_head.out_features())?;

        let mut model = Lfm2Model::new(embed_tokens, embedding_norm, layers, norm_f, lm_head)
            .with_architecture(arch)
            .with_embedding_scale(spec.embedding_scale)
            .with_logits_scale(spec.logits_scale);
        if spec.positions == Positions::Learned {
            let offset = spec.position_offset();
            model = model
                .with_learned_positions_offset(self.load_positions(&spec, ckpt_prefix)?, offset);
        }
        if let Some(q4) = &self.q4 {
            if !model
                .named_params()
                .values()
                .any(|t| t.data.dtype == DType::Q4)
            {
                return Err(BuildError::Other(format!(
                    "the 4-bit selection (modules {:?}, skip {:?}) matches no linear weight",
                    q4.modules, q4.skip
                )));
            }
        }
        if self.q8
            && !model
                .named_params()
                .values()
                .any(|t| t.data.dtype == DType::Q8)
        {
            return Err(BuildError::Other(
                "the 8-bit setting matches no linear weight".into(),
            ));
        }
        Ok(match embed_table {
            Some((table, _)) => model.with_host_embeddings(table),
            None => model,
        })
    }
}

/// Checks that none of the four Falcon-7b block projections carries a `.bias`
/// tensor.
fn check_falcon_biases(
    weights: &WeightsContext,
    names: &crate::family::Names,
    prefix: &str,
) -> Result<()> {
    let attn_prefix = format!("{prefix}.{}", names.attn);
    let mlp_prefix = format!("{prefix}.{}", names.mlp);
    let [qkv_name, _, _, dense_name] = names.attn_proj;
    let [_, up_name, down_name] = names.mlp_proj;
    for proj in [
        format!("{attn_prefix}.{qkv_name}"),
        format!("{attn_prefix}.{dense_name}"),
        format!("{mlp_prefix}.{up_name}"),
        format!("{mlp_prefix}.{down_name}"),
    ] {
        let bias_name = format!("{proj}.bias");
        let has_bias = weights
            .get_tensor_info(&bias_name)
            .map(|meta| meta.is_some())
            .map_err(|e| {
                BuildError::Other(format!("cannot read {bias_name} from the checkpoint: {e}"))
            })?;
        if has_bias {
            return Err(BuildError::Other(format!(
                "{bias_name} is present but bias is false"
            )));
        }
    }
    Ok(())
}

/// Checks that the six Phi block projections carry `.bias` and that no
/// unexpected `q_layernorm` or `k_layernorm` tensors are present.
fn check_phi_biases(
    weights: &WeightsContext,
    names: &crate::family::Names,
    prefix: &str,
) -> Result<()> {
    let attn_prefix = format!("{prefix}.{}", names.attn);
    let mlp_prefix = format!("{prefix}.{}", names.mlp);
    let [q_name, k_name, v_name, o_name] = names.attn_proj;
    let [_, up_name, down_name] = names.mlp_proj;
    let [q_norm, k_norm] = names.head_norms;
    for proj in [
        format!("{attn_prefix}.{q_name}"),
        format!("{attn_prefix}.{k_name}"),
        format!("{attn_prefix}.{v_name}"),
        format!("{attn_prefix}.{o_name}"),
        format!("{mlp_prefix}.{up_name}"),
        format!("{mlp_prefix}.{down_name}"),
    ] {
        let bias_name = format!("{proj}.bias");
        let has_bias = weights
            .get_tensor_info(&bias_name)
            .map(|meta| meta.is_some())
            .map_err(|e| {
                BuildError::Other(format!("cannot read {bias_name} from the checkpoint: {e}"))
            })?;
        if !has_bias {
            return Err(BuildError::Other(format!("{bias_name} is missing")));
        }
    }
    for norm in [q_norm, k_norm] {
        for part in ["weight", "bias"] {
            let name = format!("{attn_prefix}.{norm}.{part}");
            let has_norm = weights
                .get_tensor_info(&name)
                .map(|meta| meta.is_some())
                .map_err(|e| {
                    BuildError::Other(format!("cannot read {name} from the checkpoint: {e}"))
                })?;
            if has_norm {
                return Err(BuildError::Other(format!(
                    "{name} is present but qk_layernorm is false"
                )));
            }
        }
    }
    Ok(())
}

/// Checks StableLM per-layer tensor presence: QKV biases follow
/// `use_qkv_bias`, `o_proj` and MLP projections carry no bias,
/// `post_attention_layernorm` is absent when `parallel_residual` is true, and
/// no `q_layernorm` or `k_layernorm` tensors are present.
fn check_stablelm_tensors(
    weights: &WeightsContext,
    use_qkv_bias: bool,
    parallel_residual: bool,
    names: &crate::family::Names,
    prefix: &str,
) -> Result<()> {
    let has = |name: &str| -> Result<bool> {
        weights
            .get_tensor_info(name)
            .map(|meta| meta.is_some())
            .map_err(|e| BuildError::Other(format!("cannot read {name} from the checkpoint: {e}")))
    };
    let attn_prefix = format!("{prefix}.{}", names.attn);
    let mlp_prefix = format!("{prefix}.{}", names.mlp);
    let [q_name, k_name, v_name, o_name] = names.attn_proj;
    let [gate_name, up_name, down_name] = names.mlp_proj;
    let [q_norm, k_norm] = names.head_norms;
    for proj in [
        format!("{attn_prefix}.{q_name}"),
        format!("{attn_prefix}.{k_name}"),
        format!("{attn_prefix}.{v_name}"),
    ] {
        let bias_name = format!("{proj}.bias");
        let has_bias = has(&bias_name)?;
        if use_qkv_bias && !has_bias {
            return Err(BuildError::Other(format!("{bias_name} is missing")));
        }
        if !use_qkv_bias && has_bias {
            return Err(BuildError::Other(format!(
                "{bias_name} is present but use_qkv_bias is false"
            )));
        }
    }
    for proj in [
        format!("{attn_prefix}.{o_name}"),
        format!("{mlp_prefix}.{gate_name}"),
        format!("{mlp_prefix}.{up_name}"),
        format!("{mlp_prefix}.{down_name}"),
    ] {
        let bias_name = format!("{proj}.bias");
        if has(&bias_name)? {
            return Err(BuildError::Other(format!(
                "{bias_name} is present but StableLM has no bias on this projection"
            )));
        }
    }
    if parallel_residual {
        for part in ["weight", "bias"] {
            let name = format!("{prefix}.{}.{part}", names.ffn_norm);
            if has(&name)? {
                return Err(BuildError::Other(format!(
                    "{name} is present but use_parallel_residual is true"
                )));
            }
        }
    }
    for norm in [q_norm, k_norm] {
        for suffix in ["norms.0.weight", "weight", "bias"] {
            let name = format!("{attn_prefix}.{norm}.{suffix}");
            if has(&name)? {
                return Err(BuildError::Other(format!(
                    "{name} is present but qk_layernorm is false"
                )));
            }
        }
    }
    Ok(())
}

/// Checks OLMo 2 per-layer tensor presence: attention biases follow
/// `attention_bias`, MLP projections carry no bias, the four RMSNorms have
/// weights and no bias, and no input or pre-feed-forward norm is present.
fn check_olmo2_tensors(
    weights: &WeightsContext,
    attention_bias: bool,
    names: &crate::family::Names,
    prefix: &str,
) -> Result<()> {
    let has = |name: &str| -> Result<bool> {
        weights
            .get_tensor_info(name)
            .map(|meta| meta.is_some())
            .map_err(|e| BuildError::Other(format!("cannot read {name} from the checkpoint: {e}")))
    };
    let attn_prefix = format!("{prefix}.{}", names.attn);
    let mlp_prefix = format!("{prefix}.{}", names.mlp);
    let [q_name, k_name, v_name, o_name] = names.attn_proj;
    let [gate_name, up_name, down_name] = names.mlp_proj;
    let [q_norm, k_norm] = names.head_norms;
    for proj in [
        format!("{attn_prefix}.{q_name}"),
        format!("{attn_prefix}.{k_name}"),
        format!("{attn_prefix}.{v_name}"),
        format!("{attn_prefix}.{o_name}"),
    ] {
        let bias_name = format!("{proj}.bias");
        let has_bias = has(&bias_name)?;
        if attention_bias && !has_bias {
            return Err(BuildError::Other(format!("{bias_name} is missing")));
        }
        if !attention_bias && has_bias {
            return Err(BuildError::Other(format!(
                "{bias_name} is present but attention_bias is false"
            )));
        }
    }
    for proj in [
        format!("{mlp_prefix}.{gate_name}"),
        format!("{mlp_prefix}.{up_name}"),
        format!("{mlp_prefix}.{down_name}"),
    ] {
        let bias_name = format!("{proj}.bias");
        if has(&bias_name)? {
            return Err(BuildError::Other(format!(
                "{bias_name} is present but OLMo 2 has no bias on this projection"
            )));
        }
    }
    let norm_weights = [
        format!("{attn_prefix}.{q_norm}.weight"),
        format!("{attn_prefix}.{k_norm}.weight"),
        format!("{prefix}.{}.weight", names.operator_norm),
        format!("{prefix}.{}.weight", names.ffn_norm),
    ];
    for name in &norm_weights {
        if !has(name)? {
            return Err(BuildError::Other(format!("{name} is missing")));
        }
    }
    for name in [
        format!("{attn_prefix}.{q_norm}.bias"),
        format!("{attn_prefix}.{k_norm}.bias"),
        format!("{prefix}.{}.bias", names.operator_norm),
        format!("{prefix}.{}.bias", names.ffn_norm),
    ] {
        if has(&name)? {
            return Err(BuildError::Other(format!(
                "{name} is present but OLMo 2 has no bias on this norm"
            )));
        }
    }
    for part in ["weight", "bias"] {
        let name = format!("{prefix}.input_layernorm.{part}");
        if has(&name)? {
            return Err(BuildError::Other(format!(
                "{name} is present but OLMo 2 has no norm before attention"
            )));
        }
    }
    let name = format!("{prefix}.pre_feedforward_layernorm.weight");
    if has(&name)? {
        return Err(BuildError::Other(format!(
            "{name} is present but OLMo 2 has no norm before the MLP"
        )));
    }
    Ok(())
}

/// Checks that the six StarCoder2 block projections carry `.bias` if and only
/// if `use_bias` is true.
fn check_starcoder2_biases(
    weights: &WeightsContext,
    use_bias: bool,
    names: &crate::family::Names,
    prefix: &str,
) -> Result<()> {
    let attn_prefix = format!("{prefix}.{}", names.attn);
    let mlp_prefix = format!("{prefix}.{}", names.mlp);
    let [q_name, k_name, v_name, o_name] = names.attn_proj;
    let [_, up_name, down_name] = names.mlp_proj;
    for proj in [
        format!("{attn_prefix}.{q_name}"),
        format!("{attn_prefix}.{k_name}"),
        format!("{attn_prefix}.{v_name}"),
        format!("{attn_prefix}.{o_name}"),
        format!("{mlp_prefix}.{up_name}"),
        format!("{mlp_prefix}.{down_name}"),
    ] {
        let bias_name = format!("{proj}.bias");
        let has_bias = weights
            .get_tensor_info(&bias_name)
            .map(|meta| meta.is_some())
            .map_err(|e| {
                BuildError::Other(format!("cannot read {bias_name} from the checkpoint: {e}"))
            })?;
        if use_bias && !has_bias {
            return Err(BuildError::Other(format!("{bias_name} is missing")));
        }
        if !use_bias && has_bias {
            return Err(BuildError::Other(format!(
                "{bias_name} is present but use_bias is false"
            )));
        }
    }
    Ok(())
}

/// Splits the row-major matrix `data` of `rows` rows and `3 * width` columns
/// into three `[rows, width]` matrices by columns: the q, k and v of a GPT-2
/// `c_attn`. A bias is one row.
fn split_columns(data: &[f32], rows: usize) -> [Vec<f32>; 3] {
    let width = data.len() / (3 * rows.max(1));
    let mut parts = [
        Vec::with_capacity(rows * width),
        Vec::with_capacity(rows * width),
        Vec::with_capacity(rows * width),
    ];
    if width == 0 {
        return parts;
    }
    for row in data.chunks_exact(3 * width) {
        for (part, columns) in parts.iter_mut().zip(row.chunks_exact(width)) {
            part.extend_from_slice(columns);
        }
    }
    parts
}

/// Splits a contiguous `[q_out + 2 * kv_out, cols]` QKV tensor (Q then K then
/// V, as in Phi-3/Phi-4 and Falcon-7b MQA) into separate Q, K and V slices.
fn split_contiguous_qkv(data: &[f32], q_out: usize, kv_out: usize, cols: usize) -> [&[f32]; 3] {
    debug_assert_eq!(data.len(), (q_out + 2 * kv_out) * cols);
    let q_end = q_out * cols;
    let k_end = (q_out + kv_out) * cols;
    [&data[..q_end], &data[q_end..k_end], &data[k_end..]]
}

/// Splits a GPT-NeoX head-interleaved `query_key_value` weight
/// `[n_heads, 3, head_dim, cols]` (or bias with `cols == 1`) into separate Q,
/// K and V buffers of shape `[n_heads * head_dim, cols]`.
fn split_head_interleaved_qkv(
    data: &[f32],
    n_heads: usize,
    head_dim: usize,
    cols: usize,
) -> [Vec<f32>; 3] {
    debug_assert_eq!(data.len(), n_heads * 3 * head_dim * cols);
    let chunk = head_dim * cols;
    let per_proj = n_heads * chunk;
    let mut parts = [
        Vec::with_capacity(per_proj),
        Vec::with_capacity(per_proj),
        Vec::with_capacity(per_proj),
    ];
    for head in data.chunks_exact(3 * chunk) {
        for (part, slice) in parts.iter_mut().zip(head.chunks_exact(chunk)) {
            part.extend_from_slice(slice);
        }
    }
    parts
}

/// Load the model in `model_path` (`config.json` plus safetensors).
pub fn load_lfm2_model(
    model_path: &str,
    ctx: Arc<WgpuContext>,
    engine: Arc<ComputeEngine>,
    lora_config: Option<LoRaConfig>,
) -> std::result::Result<Lfm2Model, String> {
    use std::path::Path;

    let model_dir = Path::new(model_path);
    let config = ferrotensor_loader::ModelLoader::load_config(model_dir.join("config.json"))
        .map_err(|e| format!("Failed to load config: {}", e))?;
    family_spec(&config).map_err(|e| e.to_string())?;

    let mut weights = WeightsContext::new();
    weights
        .load_model_dir(model_dir)
        .map_err(|e| format!("Failed to load safetensors: {}", e))?;

    let mut builder = Lfm2ModelBuilder::new(ctx, engine, &weights, config);
    if let Some(lora) = lora_config {
        builder = builder.with_lora(lora);
    }

    builder.build().map_err(|e| e.to_string())
}

/// Whether the LoRA target `target` selects the module `module_name`.
///
/// A target is a substring of the module name, except for a part cut out of a
/// fused weight (`qkv_proj.k_proj`, `gate_up_proj.up_proj`), which a target
/// selects only by the whole fused name or as a substring of its own name,
/// because `v_proj` is inside `qkv_proj` and `up_proj` inside `gate_up_proj`.
fn lora_target_matches(target: &str, module_name: &str) -> bool {
    match module_name.split_once('.') {
        Some((fused @ ("qkv_proj" | "gate_up_proj"), own)) => {
            target == fused || own.contains(target)
        }
        _ => module_name.contains(target),
    }
}

/// The generator seed of the adapter on `module_name` in the layer with seed
/// `layer_seed` (`layer_idx + 1`; `0` for `lm_head`).
///
/// FNV-1a over the name bytes and then the layer seed's little-endian bytes,
/// followed by the splitmix64 finalizer so that nearby inputs give unrelated
/// seeds. It is written out by hand because `DefaultHasher` is not stable
/// across Rust versions, and adapters must initialise identically on every
/// build.
fn lora_seed(layer_seed: u64, module_name: &str) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = FNV_OFFSET;
    for byte in module_name.bytes().chain(layer_seed.to_le_bytes()) {
        h ^= u64::from(byte);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::{
        lora_seed, lora_target_matches, module_matches, split_columns, split_contiguous_qkv,
        split_head_interleaved_qkv, stored_layers, Q4Group, Q4Selection,
    };

    #[test]
    fn lora_seed_is_pinned() {
        // Fixed values: a change here changes every adapter's initial A.
        assert_eq!(lora_seed(1, "q_proj"), 0x5f28_d619_21d3_ddb3);
        assert_eq!(lora_seed(1, "o_proj"), 0xfabf_d797_7f14_3d7c);
        assert_eq!(lora_seed(2, "q_proj"), 0x4bae_9242_648e_2fc1);
        assert_eq!(lora_seed(0, "lm_head"), 0x6d1a_1dff_acc3_0def);
    }

    /// The modules of `names` that `targets` select.
    fn lora_selected<'a>(targets: &[&str], names: &[&'a str]) -> Vec<&'a str> {
        names
            .iter()
            .copied()
            .filter(|name| targets.iter().any(|t| lora_target_matches(t, name)))
            .collect()
    }

    #[test]
    fn lora_targets_pick_exactly_q_and_v_on_both_layouts() {
        // The names the builder passes: a fused qkv_proj is cut into
        // `qkv_proj.<own name>`, and a split checkpoint uses the own names.
        let fused = [
            "qkv_proj.q_proj",
            "qkv_proj.k_proj",
            "qkv_proj.v_proj",
            "o_proj",
            "gate_up_proj.gate_proj",
            "gate_up_proj.up_proj",
            "down_proj",
            "lm_head",
        ];
        let split = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "lm_head",
        ];
        assert_eq!(
            lora_selected(&["q_proj", "v_proj"], &fused),
            ["qkv_proj.q_proj", "qkv_proj.v_proj"]
        );
        assert_eq!(
            lora_selected(&["q_proj", "v_proj"], &split),
            ["q_proj", "v_proj"]
        );
        assert_eq!(
            lora_selected(&["up_proj"], &fused),
            ["gate_up_proj.up_proj"]
        );
        assert_eq!(lora_selected(&["up_proj"], &split), ["up_proj"]);
    }

    #[test]
    fn lora_target_names_the_fused_weight_whole_or_a_part_of_it() {
        let fused = [
            "qkv_proj.q_proj",
            "qkv_proj.k_proj",
            "qkv_proj.v_proj",
            "gate_up_proj.gate_proj",
            "gate_up_proj.up_proj",
        ];
        assert_eq!(lora_selected(&["qkv_proj"], &fused), &fused[..3]);
        assert_eq!(lora_selected(&["gate_up_proj"], &fused), &fused[3..]);
        // A shorter piece of the fused name selects nothing in it.
        assert!(lora_selected(&["kv_proj", "qkv"], &fused).is_empty());
        // GPT-2 names carry a dot too, and are matched by substring as before.
        let gpt2 = [
            "c_attn.q_proj",
            "c_attn.k_proj",
            "c_attn.v_proj",
            "attn.c_proj",
            "mlp.c_fc",
            "mlp.c_proj",
        ];
        assert_eq!(lora_selected(&["attn.c_proj"], &gpt2), ["attn.c_proj"]);
        assert_eq!(lora_selected(&["mlp.c_fc"], &gpt2), ["mlp.c_fc"]);
        assert_eq!(lora_selected(&["mlp.c_proj"], &gpt2), ["mlp.c_proj"]);
        assert_eq!(lora_selected(&["c_attn"], &gpt2), &gpt2[..3]);
        assert_eq!(lora_selected(&["v_proj"], &gpt2), ["c_attn.v_proj"]);
        // Substring targets of a split name keep working, as on develop.
        assert!(lora_target_matches("proj", "q_proj"));
        assert!(lora_target_matches("head", "lm_head"));
        assert!(!lora_target_matches("q_proj", "k_proj"));
    }

    #[test]
    fn lora_seed_differs_per_layer_and_projection() {
        let names = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "in_proj",
            "out_proj",
            "w1",
            "w2",
            "w3",
            "fc1",
            "fc2",
        ];
        let mut seeds = std::collections::HashSet::new();
        let mut count = 0;
        for layer in 1..=128u64 {
            for name in names {
                seeds.insert(lora_seed(layer, name));
                count += 1;
            }
        }
        seeds.insert(lora_seed(0, "lm_head"));
        count += 1;
        assert_eq!(seeds.len(), count, "two adapters would share a seed");
    }

    #[test]
    fn split_columns_cuts_q_k_and_v_out_of_each_row() {
        // Two rows of three columns of width 2: [q0 q1 k0 k1 v0 v1].
        let data = [
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let [q, k, v] = split_columns(&data, 2);
        assert_eq!(q, [1.0, 2.0, 7.0, 8.0]);
        assert_eq!(k, [3.0, 4.0, 9.0, 10.0]);
        assert_eq!(v, [5.0, 6.0, 11.0, 12.0]);
        // A bias is one row.
        let [q, k, v] = split_columns(&data[..6], 1);
        assert_eq!((q, k, v), (vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]));
    }

    #[test]
    fn split_head_interleaved_qkv_splits_distinct_values() {
        // 2 heads, head_dim 2, cols 2 -> shape [2, 3, 2, 2] = 24 distinct values.
        let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let [q, k, v] = split_head_interleaved_qkv(&data, 2, 2, 2);
        // Head 0: q=[0..4], k=[4..8], v=[8..12]
        // Head 1: q=[12..16], k=[16..20], v=[20..24]
        assert_eq!(q, vec![0.0, 1.0, 2.0, 3.0, 12.0, 13.0, 14.0, 15.0]);
        assert_eq!(k, vec![4.0, 5.0, 6.0, 7.0, 16.0, 17.0, 18.0, 19.0]);
        assert_eq!(v, vec![8.0, 9.0, 10.0, 11.0, 20.0, 21.0, 22.0, 23.0]);
        // Differs from contiguous Phi-3 split [3, hidden, cols].
        assert_ne!(q, data[..8]);

        // Bias shape [2, 3, 2] = 12 distinct values.
        let bias: Vec<f32> = (100..112).map(|i| i as f32).collect();
        let [qb, kb, vb] = split_head_interleaved_qkv(&bias, 2, 2, 1);
        assert_eq!(qb, vec![100.0, 101.0, 106.0, 107.0]);
        assert_eq!(kb, vec![102.0, 103.0, 108.0, 109.0]);
        assert_eq!(vb, vec![104.0, 105.0, 110.0, 111.0]);
    }

    #[test]
    fn stored_layers_counts_blocks_of_every_naming() {
        let llama = [
            "model.embed_tokens.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.29.self_attn.q_proj.weight",
            "model.norm.weight",
        ];
        assert_eq!(stored_layers(llama.into_iter()), 30);
        let gpt2 = ["wte.weight", "h.0.attn.c_attn.weight", "h.11.mlp.c_fc.bias"];
        assert_eq!(stored_layers(gpt2.into_iter()), 12);
        let opt = ["model.decoder.layers.3.fc1.weight"];
        assert_eq!(stored_layers(opt.into_iter()), 4);
        assert_eq!(stored_layers(["lm_head.weight"].into_iter()), 0);
        let huge = format!("model.layers.{}.x", usize::MAX);
        assert_eq!(stored_layers([huge.as_str()].into_iter()), usize::MAX);
    }

    #[test]
    fn the_embed_key_covers_the_position_table() {
        assert!(module_matches("embed", "model.embed_positions.weight"));
        assert!(module_matches("all", "model.embed_positions.weight"));
        assert!(!module_matches("attn", "model.layers.0.mlp.c_fc.weight"));
        assert!(module_matches("mlp", "model.layers.0.mlp.c_fc.weight"));
        assert!(module_matches(
            "attn",
            "model.layers.0.self_attn.c_proj.weight"
        ));
        assert!(module_matches(
            "layers",
            "model.layers.0.self_attn.q_proj.weight"
        ));
        assert!(module_matches("mlp", "model.layers.0.fc1.weight"));
        assert!(module_matches("mlp", "model.layers.0.fc2.weight"));
        assert!(module_matches("mlp", "model.decoder.layers.0.fc1.weight"));
        assert!(module_matches("mlp", "model.decoder.layers.0.fc2.weight"));
        assert!(module_matches(
            "attn",
            "model.decoder.layers.0.self_attn.out_proj.weight"
        ));
        assert!(module_matches(
            "layers",
            "model.decoder.layers.0.self_attn.out_proj.weight"
        ));
    }

    #[test]
    fn gpt_neo_internal_names_match_module_keys() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.out_proj.weight",
        ] {
            assert!(module_matches("attn", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("mlp", name), "{name}");
        }
        for name in [
            "model.layers.0.mlp.c_fc.weight",
            "model.layers.0.mlp.c_proj.weight",
        ] {
            assert!(module_matches("mlp", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("attn", name), "{name}");
        }
        assert!(module_matches("embed", "model.embed_positions.weight"));
    }

    #[test]
    fn gpt_neox_internal_names_match_module_keys() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.dense.weight",
        ] {
            assert!(module_matches("attn", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("mlp", name), "{name}");
        }
        for name in [
            "model.layers.0.mlp.dense_h_to_4h.weight",
            "model.layers.0.mlp.dense_4h_to_h.weight",
        ] {
            assert!(module_matches("mlp", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("attn", name), "{name}");
        }
        let neox_lora = [
            "query_key_value.q_proj",
            "query_key_value.k_proj",
            "query_key_value.v_proj",
            "attention.dense",
            "dense_h_to_4h",
            "dense_4h_to_h",
        ];
        assert_eq!(
            lora_selected(&["q_proj", "k_proj", "v_proj"], &neox_lora),
            [
                "query_key_value.q_proj",
                "query_key_value.k_proj",
                "query_key_value.v_proj"
            ]
        );
        assert_eq!(
            lora_selected(&["attention.dense"], &neox_lora),
            ["attention.dense"]
        );
        assert_eq!(
            lora_selected(&["dense"], &neox_lora),
            ["attention.dense", "dense_h_to_4h", "dense_4h_to_h"]
        );
    }

    #[test]
    fn bloom_internal_names_match_module_keys() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.dense.weight",
        ] {
            assert!(module_matches("attn", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("mlp", name), "{name}");
        }
        for name in [
            "model.layers.0.mlp.dense_h_to_4h.weight",
            "model.layers.0.mlp.dense_4h_to_h.weight",
        ] {
            assert!(module_matches("mlp", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("attn", name), "{name}");
        }
        let bloom_lora = [
            "query_key_value.q_proj",
            "query_key_value.k_proj",
            "query_key_value.v_proj",
            "self_attention.dense",
            "dense_h_to_4h",
            "dense_4h_to_h",
        ];
        assert_eq!(
            lora_selected(&["q_proj", "k_proj", "v_proj"], &bloom_lora),
            [
                "query_key_value.q_proj",
                "query_key_value.k_proj",
                "query_key_value.v_proj"
            ]
        );
        assert_eq!(
            lora_selected(&["self_attention.dense"], &bloom_lora),
            ["self_attention.dense"]
        );
        assert_eq!(
            lora_selected(&["dense"], &bloom_lora),
            ["self_attention.dense", "dense_h_to_4h", "dense_4h_to_h"]
        );
    }

    #[test]
    fn split_contiguous_qkv_splits_mqa_blocks_without_interleaving() {
        // 3 query heads, 1 kv head, head_dim 2, cols 4 -> [6 + 2 + 2, 4] = 40 values.
        let data: Vec<f32> = (0..40).map(|i| i as f32).collect();
        let [q, k, v] = split_contiguous_qkv(&data, 6, 2, 4);
        assert_eq!(q, &data[..24]);
        assert_eq!(k, &data[24..32]);
        assert_eq!(v, &data[32..40]);
    }

    #[test]
    fn falcon_internal_names_match_module_keys() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.dense.weight",
        ] {
            assert!(module_matches("attn", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("mlp", name), "{name}");
        }
        for name in [
            "model.layers.0.mlp.dense_h_to_4h.weight",
            "model.layers.0.mlp.dense_4h_to_h.weight",
        ] {
            assert!(module_matches("mlp", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("attn", name), "{name}");
        }
        let falcon_lora = [
            "query_key_value.q_proj",
            "query_key_value.k_proj",
            "query_key_value.v_proj",
            "self_attention.dense",
            "dense_h_to_4h",
            "dense_4h_to_h",
        ];
        assert_eq!(
            lora_selected(&["q_proj", "k_proj", "v_proj"], &falcon_lora),
            [
                "query_key_value.q_proj",
                "query_key_value.k_proj",
                "query_key_value.v_proj"
            ]
        );
        assert_eq!(
            lora_selected(&["self_attention.dense"], &falcon_lora),
            ["self_attention.dense"]
        );
        assert_eq!(
            lora_selected(&["dense"], &falcon_lora),
            ["self_attention.dense", "dense_h_to_4h", "dense_4h_to_h"]
        );
    }

    #[test]
    fn falcon_bias_check_refuses_unexpected_block_biases() {
        use super::{check_falcon_biases, BuildError};
        use crate::family::FALCON_NAMES;
        use ferrotensor_loader::WeightsContext;
        use safetensors::tensor::TensorView;
        use safetensors::Dtype;
        use std::collections::HashMap;

        let zero = 0.0f32.to_le_bytes();
        let path = std::env::temp_dir().join(format!(
            "ferrotensor-falcon-bias-check-{}.safetensors",
            std::process::id()
        ));
        let load = |names: &[&str]| -> WeightsContext {
            let views: HashMap<String, TensorView<'_>> = names
                .iter()
                .map(|&name| {
                    (
                        name.to_string(),
                        TensorView::new(Dtype::F32, vec![1], &zero).expect("view"),
                    )
                })
                .collect();
            let data = safetensors::tensor::serialize(views, &None).expect("serialize");
            std::fs::write(&path, data).expect("write");
            let mut weights = WeightsContext::new();
            weights.load_file(&path).expect("load");
            weights
        };

        for prefix in ["transformer.h.0", "h.0"] {
            let none = load(&[]);
            assert_eq!(check_falcon_biases(&none, &FALCON_NAMES, prefix), Ok(()));
            drop(none);

            for suffix in [
                "self_attention.query_key_value.bias",
                "self_attention.dense.bias",
                "mlp.dense_h_to_4h.bias",
                "mlp.dense_4h_to_h.bias",
            ] {
                let target = format!("{prefix}.{suffix}");
                let with_one = load(&[target.as_str()]);
                assert_eq!(
                    check_falcon_biases(&with_one, &FALCON_NAMES, prefix),
                    Err(BuildError::Other(format!(
                        "{target} is present but bias is false"
                    ))),
                    "{target}"
                );
                drop(with_one);
            }
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn starcoder2_internal_names_match_module_keys() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
        ] {
            assert!(module_matches("attn", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("mlp", name), "{name}");
        }
        for name in [
            "model.layers.0.mlp.c_fc.weight",
            "model.layers.0.mlp.c_proj.weight",
        ] {
            assert!(module_matches("mlp", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("attn", name), "{name}");
        }
    }

    #[test]
    fn starcoder2_bias_check_enforces_all_six_block_projections() {
        use super::{check_starcoder2_biases, BuildError};
        use crate::family::STARCODER2_NAMES;
        use ferrotensor_loader::WeightsContext;
        use safetensors::tensor::TensorView;
        use safetensors::Dtype;
        use std::collections::HashMap;

        let biases = [
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.k_proj.bias",
            "model.layers.0.self_attn.v_proj.bias",
            "model.layers.0.self_attn.o_proj.bias",
            "model.layers.0.mlp.c_fc.bias",
            "model.layers.0.mlp.c_proj.bias",
        ];
        let zero = 0.0f32.to_le_bytes();
        let path = std::env::temp_dir().join(format!(
            "ferrotensor-starcoder2-bias-check-{}.safetensors",
            std::process::id()
        ));
        let load = |names: &[&str]| -> WeightsContext {
            let views: HashMap<String, TensorView<'_>> = names
                .iter()
                .map(|&name| {
                    (
                        name.to_string(),
                        TensorView::new(Dtype::F32, vec![1], &zero).expect("view"),
                    )
                })
                .collect();
            let data = safetensors::tensor::serialize(views, &None).expect("serialize");
            std::fs::write(&path, data).expect("write");
            let mut weights = WeightsContext::new();
            weights.load_file(&path).expect("load");
            weights
        };

        let all = load(&biases);
        assert_eq!(
            check_starcoder2_biases(&all, true, &STARCODER2_NAMES, "model.layers.0"),
            Ok(())
        );
        drop(all);

        let none = load(&[]);
        assert_eq!(
            check_starcoder2_biases(&none, false, &STARCODER2_NAMES, "model.layers.0"),
            Ok(())
        );
        drop(none);

        for &target in &biases {
            let without: Vec<&str> = biases.iter().copied().filter(|&n| n != target).collect();
            let weights = load(&without);
            assert_eq!(
                check_starcoder2_biases(&weights, true, &STARCODER2_NAMES, "model.layers.0"),
                Err(BuildError::Other(format!("{target} is missing"))),
                "{target}"
            );
            drop(weights);

            let with_one = load(&[target]);
            assert_eq!(
                check_starcoder2_biases(&with_one, false, &STARCODER2_NAMES, "model.layers.0"),
                Err(BuildError::Other(format!(
                    "{target} is present but use_bias is false"
                ))),
                "{target}"
            );
            drop(with_one);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn phi_internal_names_match_module_keys() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.dense.weight",
        ] {
            assert!(module_matches("attn", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("mlp", name), "{name}");
        }
        for name in [
            "model.layers.0.mlp.fc1.weight",
            "model.layers.0.mlp.fc2.weight",
        ] {
            assert!(module_matches("mlp", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("attn", name), "{name}");
        }
    }

    #[test]
    fn phi_bias_check_enforces_required_biases_and_refuses_qk_layernorm() {
        use super::{check_phi_biases, BuildError};
        use crate::family::PHI_NAMES;
        use ferrotensor_loader::WeightsContext;
        use safetensors::tensor::TensorView;
        use safetensors::Dtype;
        use std::collections::HashMap;

        let biases = [
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.k_proj.bias",
            "model.layers.0.self_attn.v_proj.bias",
            "model.layers.0.self_attn.dense.bias",
            "model.layers.0.mlp.fc1.bias",
            "model.layers.0.mlp.fc2.bias",
        ];
        let zero = 0.0f32.to_le_bytes();
        let path = std::env::temp_dir().join(format!(
            "ferrotensor-phi-bias-check-{}.safetensors",
            std::process::id()
        ));
        let load = |names: &[&str]| -> WeightsContext {
            let views: HashMap<String, TensorView<'_>> = names
                .iter()
                .map(|&name| {
                    (
                        name.to_string(),
                        TensorView::new(Dtype::F32, vec![1], &zero).expect("view"),
                    )
                })
                .collect();
            let data = safetensors::tensor::serialize(views, &None).expect("serialize");
            std::fs::write(&path, data).expect("write");
            let mut weights = WeightsContext::new();
            weights.load_file(&path).expect("load");
            weights
        };

        let all = load(&biases);
        assert_eq!(check_phi_biases(&all, &PHI_NAMES, "model.layers.0"), Ok(()));
        drop(all);

        for &target in &biases {
            let without: Vec<&str> = biases.iter().copied().filter(|&n| n != target).collect();
            let weights = load(&without);
            assert_eq!(
                check_phi_biases(&weights, &PHI_NAMES, "model.layers.0"),
                Err(BuildError::Other(format!("{target} is missing"))),
                "{target}"
            );
            drop(weights);
        }

        for extra in [
            "model.layers.0.self_attn.q_layernorm.weight",
            "model.layers.0.self_attn.q_layernorm.bias",
            "model.layers.0.self_attn.k_layernorm.weight",
            "model.layers.0.self_attn.k_layernorm.bias",
        ] {
            let mut with_extra = biases.to_vec();
            with_extra.push(extra);
            let weights = load(&with_extra);
            assert_eq!(
                check_phi_biases(&weights, &PHI_NAMES, "model.layers.0"),
                Err(BuildError::Other(format!(
                    "{extra} is present but qk_layernorm is false"
                ))),
                "{extra}"
            );
            drop(weights);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn stablelm_internal_names_match_module_keys() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
        ] {
            assert!(module_matches("attn", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("mlp", name), "{name}");
        }
        for name in [
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        ] {
            assert!(module_matches("mlp", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("attn", name), "{name}");
        }
    }

    #[test]
    fn olmo2_internal_names_match_module_keys() {
        for name in [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
            "model.layers.0.self_attn.o_proj.weight",
        ] {
            assert!(module_matches("attn", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("mlp", name), "{name}");
        }
        for name in [
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
        ] {
            assert!(module_matches("mlp", name), "{name}");
            assert!(module_matches("layers", name), "{name}");
            assert!(!module_matches("attn", name), "{name}");
        }
    }

    #[test]
    fn stablelm_tensor_check_enforces_biases_parallel_norm_and_qk_layernorm() {
        use super::{check_stablelm_tensors, BuildError};
        use crate::family::STABLELM_NAMES;
        use ferrotensor_loader::WeightsContext;
        use safetensors::tensor::TensorView;
        use safetensors::Dtype;
        use std::collections::HashMap;

        let qkv_biases = [
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.k_proj.bias",
            "model.layers.0.self_attn.v_proj.bias",
        ];
        let forbidden_biases = [
            "model.layers.0.self_attn.o_proj.bias",
            "model.layers.0.mlp.gate_proj.bias",
            "model.layers.0.mlp.up_proj.bias",
            "model.layers.0.mlp.down_proj.bias",
        ];
        let zero = 0.0f32.to_le_bytes();
        let path = std::env::temp_dir().join(format!(
            "ferrotensor-stablelm-bias-check-{}.safetensors",
            std::process::id()
        ));
        let load = |names: &[&str]| -> WeightsContext {
            let views: HashMap<String, TensorView<'_>> = names
                .iter()
                .map(|&name| {
                    (
                        name.to_string(),
                        TensorView::new(Dtype::F32, vec![1], &zero).expect("view"),
                    )
                })
                .collect();
            let data = safetensors::tensor::serialize(views, &None).expect("serialize");
            std::fs::write(&path, data).expect("write");
            let mut weights = WeightsContext::new();
            weights.load_file(&path).expect("load");
            weights
        };

        let with_qkv = load(&qkv_biases);
        assert_eq!(
            check_stablelm_tensors(&with_qkv, true, false, &STABLELM_NAMES, "model.layers.0"),
            Ok(())
        );
        drop(with_qkv);

        let none = load(&[]);
        assert_eq!(
            check_stablelm_tensors(&none, false, false, &STABLELM_NAMES, "model.layers.0"),
            Ok(())
        );
        assert_eq!(
            check_stablelm_tensors(&none, false, true, &STABLELM_NAMES, "model.layers.0"),
            Ok(())
        );
        drop(none);

        for &target in &qkv_biases {
            let without: Vec<&str> = qkv_biases
                .iter()
                .copied()
                .filter(|&n| n != target)
                .collect();
            let weights = load(&without);
            assert_eq!(
                check_stablelm_tensors(&weights, true, false, &STABLELM_NAMES, "model.layers.0"),
                Err(BuildError::Other(format!("{target} is missing"))),
                "{target}"
            );
            drop(weights);

            let with_one = load(&[target]);
            assert_eq!(
                check_stablelm_tensors(&with_one, false, false, &STABLELM_NAMES, "model.layers.0"),
                Err(BuildError::Other(format!(
                    "{target} is present but use_qkv_bias is false"
                ))),
                "{target}"
            );
            drop(with_one);
        }

        for &extra in &forbidden_biases {
            let weights = load(&[extra]);
            assert_eq!(
                check_stablelm_tensors(&weights, false, false, &STABLELM_NAMES, "model.layers.0"),
                Err(BuildError::Other(format!(
                    "{extra} is present but StableLM has no bias on this projection"
                ))),
                "{extra}"
            );
            drop(weights);

            let mut with_qkv = qkv_biases.to_vec();
            with_qkv.push(extra);
            let weights = load(&with_qkv);
            assert_eq!(
                check_stablelm_tensors(&weights, true, false, &STABLELM_NAMES, "model.layers.0"),
                Err(BuildError::Other(format!(
                    "{extra} is present but StableLM has no bias on this projection"
                ))),
                "{extra}"
            );
            drop(weights);
        }

        for ffn_norm in [
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.post_attention_layernorm.bias",
        ] {
            let weights = load(&[ffn_norm]);
            assert_eq!(
                check_stablelm_tensors(&weights, false, false, &STABLELM_NAMES, "model.layers.0"),
                Ok(()),
                "{ffn_norm}"
            );
            assert_eq!(
                check_stablelm_tensors(&weights, false, true, &STABLELM_NAMES, "model.layers.0"),
                Err(BuildError::Other(format!(
                    "{ffn_norm} is present but use_parallel_residual is true"
                ))),
                "{ffn_norm}"
            );
            drop(weights);
        }

        for extra in [
            "model.layers.0.self_attn.q_layernorm.norms.0.weight",
            "model.layers.0.self_attn.k_layernorm.norms.0.weight",
            "model.layers.0.self_attn.q_layernorm.weight",
            "model.layers.0.self_attn.k_layernorm.weight",
            "model.layers.0.self_attn.q_layernorm.bias",
            "model.layers.0.self_attn.k_layernorm.bias",
        ] {
            let weights = load(&[extra]);
            assert_eq!(
                check_stablelm_tensors(&weights, false, false, &STABLELM_NAMES, "model.layers.0"),
                Err(BuildError::Other(format!(
                    "{extra} is present but qk_layernorm is false"
                ))),
                "{extra}"
            );
            drop(weights);
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn olmo2_tensor_check_enforces_biases_and_norms() {
        use super::{check_olmo2_tensors, BuildError};
        use crate::family::OLMO2_NAMES;
        use ferrotensor_loader::WeightsContext;
        use safetensors::tensor::TensorView;
        use safetensors::Dtype;
        use std::collections::HashMap;

        let required_weights = [
            "model.layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.k_norm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.post_feedforward_layernorm.weight",
        ];
        let attn_biases = [
            "model.layers.0.self_attn.q_proj.bias",
            "model.layers.0.self_attn.k_proj.bias",
            "model.layers.0.self_attn.v_proj.bias",
            "model.layers.0.self_attn.o_proj.bias",
        ];
        let mlp_biases = [
            "model.layers.0.mlp.gate_proj.bias",
            "model.layers.0.mlp.up_proj.bias",
            "model.layers.0.mlp.down_proj.bias",
        ];
        let norm_biases = [
            "model.layers.0.self_attn.q_norm.bias",
            "model.layers.0.self_attn.k_norm.bias",
            "model.layers.0.post_attention_layernorm.bias",
            "model.layers.0.post_feedforward_layernorm.bias",
        ];
        let zero = 0.0f32.to_le_bytes();
        let path = std::env::temp_dir().join(format!(
            "ferrotensor-olmo2-bias-check-{}.safetensors",
            std::process::id()
        ));
        let load = |names: &[&str]| -> WeightsContext {
            let views: HashMap<String, TensorView<'_>> = names
                .iter()
                .map(|&name| {
                    (
                        name.to_string(),
                        TensorView::new(Dtype::F32, vec![1], &zero).expect("view"),
                    )
                })
                .collect();
            let data = safetensors::tensor::serialize(views, &None).expect("serialize");
            std::fs::write(&path, data).expect("write");
            let mut weights = WeightsContext::new();
            weights.load_file(&path).expect("load");
            weights
        };
        let check = |weights: &WeightsContext, attention_bias: bool| {
            check_olmo2_tensors(weights, attention_bias, &OLMO2_NAMES, "model.layers.0")
        };

        let none = load(&required_weights);
        assert_eq!(check(&none, false), Ok(()));
        drop(none);

        for &target in &required_weights {
            let without: Vec<&str> = required_weights
                .iter()
                .copied()
                .filter(|&n| n != target)
                .collect();
            let weights = load(&without);
            assert_eq!(
                check(&weights, false),
                Err(BuildError::Other(format!("{target} is missing"))),
                "{target}"
            );
            drop(weights);
        }

        let mut with_biases = required_weights.to_vec();
        with_biases.extend(attn_biases);
        let weights = load(&with_biases);
        assert_eq!(check(&weights, true), Ok(()));
        assert_eq!(
            check(&weights, false),
            Err(BuildError::Other(
                "model.layers.0.self_attn.q_proj.bias is present but attention_bias is false"
                    .into()
            ))
        );
        drop(weights);

        for &target in &attn_biases {
            let mut without = required_weights.to_vec();
            without.extend(attn_biases.iter().copied().filter(|&n| n != target));
            let weights = load(&without);
            assert_eq!(
                check(&weights, true),
                Err(BuildError::Other(format!("{target} is missing"))),
                "{target}"
            );
            drop(weights);
        }

        for &extra in &mlp_biases {
            let mut names = required_weights.to_vec();
            names.push(extra);
            let weights = load(&names);
            assert_eq!(
                check(&weights, false),
                Err(BuildError::Other(format!(
                    "{extra} is present but OLMo 2 has no bias on this projection"
                ))),
                "{extra}"
            );
            drop(weights);
        }

        for &extra in &norm_biases {
            let mut names = required_weights.to_vec();
            names.push(extra);
            let weights = load(&names);
            assert_eq!(
                check(&weights, false),
                Err(BuildError::Other(format!(
                    "{extra} is present but OLMo 2 has no bias on this norm"
                ))),
                "{extra}"
            );
            drop(weights);
        }

        for extra in [
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.input_layernorm.bias",
        ] {
            let mut names = required_weights.to_vec();
            names.push(extra);
            let weights = load(&names);
            assert_eq!(
                check(&weights, false),
                Err(BuildError::Other(format!(
                    "{extra} is present but OLMo 2 has no norm before attention"
                ))),
                "{extra}"
            );
            drop(weights);
        }

        let extra = "model.layers.0.pre_feedforward_layernorm.weight";
        let mut names = required_weights.to_vec();
        names.push(extra);
        let weights = load(&names);
        assert_eq!(
            check(&weights, false),
            Err(BuildError::Other(format!(
                "{extra} is present but OLMo 2 has no norm before the MLP"
            ))),
            "{extra}"
        );
        drop(weights);

        let _ = std::fs::remove_file(&path);
    }

    /// The linear weights of a three-layer Llama model and an LFM2 block.
    const LINEARS: [&str; 10] = [
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.1.self_attn.k_proj.weight",
        "model.layers.1.mlp.up_proj.weight",
        "model.layers.2.self_attn.o_proj.weight",
        "model.layers.12.self_attn.q_proj.weight",
        "model.layers.12.mlp.gate_proj.weight",
        "model.layers.3.feed_forward.w1.weight",
        "model.layers.3.conv.in_proj.weight",
        "lm_head.weight",
    ];

    fn selected(keys: &[&str], skip: &[&str]) -> Vec<&'static str> {
        let selection = Q4Selection {
            modules: keys.iter().map(|k| k.to_string()).collect(),
            skip: skip.iter().map(|k| k.to_string()).collect(),
            group: Q4Group::DEFAULT,
        };
        LINEARS
            .into_iter()
            .filter(|n| selection.selects(n))
            .collect()
    }

    #[test]
    fn module_keys_match_groups_names_and_layer_ranges() {
        let blocks = &LINEARS[..9];
        assert_eq!(selected(&["layers"], &[]), blocks);
        assert_eq!(Q4Selection::default().modules, ["layers"]);
        assert_eq!(selected(&["all"], &[]), LINEARS);
        assert_eq!(selected(&["head"], &[]), ["lm_head.weight"]);
        assert_eq!(selected(&["lm_head"], &[]), ["lm_head.weight"]);
        assert_eq!(
            selected(&["q_proj"], &[]),
            [LINEARS[0], LINEARS[5]],
            "a name part"
        );
        assert_eq!(
            selected(&["mlp"], &[]),
            [LINEARS[1], LINEARS[3], LINEARS[6], LINEARS[7]],
            "Llama mlp and LFM2 feed_forward"
        );
        assert_eq!(
            selected(&["ATTN"], &[]),
            [LINEARS[0], LINEARS[2], LINEARS[4], LINEARS[5]]
        );
        // `layers.1` is layer 1 alone, not 1x; a range is inclusive.
        assert_eq!(selected(&["layers.1"], &[]), [LINEARS[2], LINEARS[3]]);
        assert_eq!(selected(&["layers.0-1"], &[]), &LINEARS[..4]);
        assert_eq!(selected(&["layers.2-12"], &[]), &LINEARS[4..9]);
        assert_eq!(
            selected(&["q_proj", "head"], &[]),
            [LINEARS[0], LINEARS[5], LINEARS[9]],
            "keys add up"
        );
        assert!(selected(&["v_proj"], &[]).is_empty());
        assert!(selected(&[], &[]).is_empty());
    }

    #[test]
    fn layer_keys_know_blocks_that_a_checkpoint_calls_h() {
        let names = |module: &str| -> Vec<String> {
            let prefixes = ["transformer.h", "h"].into_iter();
            prefixes
                .flat_map(|h| (0..12).map(move |n| format!("{h}.{n}.{module}.weight")))
                .collect()
        };
        for module in [
            "self_attention.dense",
            "mlp.dense_h_to_4h",
            "attn.attention.q_proj",
        ] {
            let names = names(module);
            let blocks = |key: &str| -> Vec<usize> {
                let matching = (0..names.len()).filter(|&i| module_matches(key, &names[i]));
                matching.map(|i| i % 12).collect()
            };
            assert_eq!(blocks("layers").len(), 24, "{module}");
            assert_eq!(blocks("layers.3"), [3, 3], "{module}");
            assert_eq!(blocks("layers.1"), [1, 1], "not 10 and 11: {module}");
            assert_eq!(blocks("layers.1-2"), [1, 2, 1, 2], "{module}");
        }
        // Outside the blocks, and an `h` that no index follows.
        for name in [
            "transformer.word_embeddings_layernorm.weight",
            "transformer.ln_f.weight",
            "lm_head.weight",
            "model.h.weight",
        ] {
            assert!(!module_matches("layers", name), "{name}");
            assert!(!module_matches("layers.0-99", name), "{name}");
        }
    }

    #[test]
    fn skip_keys_remove_weights_from_the_selection() {
        assert_eq!(
            selected(&["all"], &["mlp", "layers.12"]),
            [LINEARS[0], LINEARS[2], LINEARS[4], LINEARS[8], LINEARS[9]]
        );
        assert_eq!(selected(&["layers"], &["layers.0-11"]), &LINEARS[5..7]);
        assert!(selected(&["head"], &["lm_head"]).is_empty());
    }

    #[test]
    fn train_module_keys_cover_every_parameter_kind() {
        let embed = "model.embed_tokens.weight";
        let norm = "model.layers.0.input_layernorm.weight";
        assert!(module_matches("embed", embed) && module_matches("Embedding", embed));
        assert!(!module_matches("all", embed) && module_matches("full", embed));
        assert!(module_matches("all", norm) && module_matches("norm", norm));
        assert!(!module_matches("attn", norm));
        assert!(module_matches("layers.0", norm) && !module_matches("layers.1-9", norm));
        // Not a layer range: matched as a name part.
        assert!(module_matches("layers.", norm) && !module_matches("layers.x", norm));
    }

    /// Parses the model choices offered in `scripts/download_model.sh`'s `case`
    /// statement and ensures none are unbuildable (`phi2`, `gemma`) and each
    /// offered model's config passes loader validation and `family_spec`.
    #[test]
    fn download_model_script_offers_only_supported_model_configs() {
        let script_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("scripts")
            .join("download_model.sh");
        let script = std::fs::read_to_string(&script_path).expect("read download_model.sh");
        assert!(
            !script.contains("phi2") && !script.contains("gemma"),
            "unbuildable phi2/gemma must not be offered in scripts/download_model.sh"
        );
        assert!(
            script.contains("mkdir -p") && script.contains("DATA_DIR"),
            "scripts/download_model.sh must create data directory when absent"
        );
        let offered: Vec<&str> = script
            .lines()
            .filter_map(|line| {
                let trimmed = line.trim();
                let name = trimmed.strip_suffix(')')?;
                (!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric()))
                    .then_some(name)
            })
            .collect();
        assert!(
            !offered.is_empty(),
            "expected at least one model in scripts/download_model.sh"
        );
        for model in offered {
            assert_eq!(
                model, "tinyllama",
                "unexpected model offered by scripts/download_model.sh: {model}"
            );
            let config_json = serde_json::json!({
                "model_type": "llama",
                "hidden_size": 2048,
                "intermediate_size": 5632,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "num_hidden_layers": 22,
                "vocab_size": 32000,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "max_position_embeddings": 2048,
                "tie_word_embeddings": false
            });
            let cfg = ferrotensor_loader::ModelLoader::config_from_bytes(
                std::path::Path::new("config.json"),
                config_json.to_string().as_bytes(),
            )
            .expect("config must load");
            crate::family::family_spec(&cfg).expect("family_spec must accept offered model");
        }
    }
}
