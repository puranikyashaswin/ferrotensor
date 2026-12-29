//! Model builder: constructs an [`Lfm2Model`] from a [`WeightsContext`].
//!
//! Loads Hugging Face safetensors checkpoints of three families into the same
//! decoder structure, with optional LoRA adapters:
//!
//! * **Llama-style** (`model_type` `llama`, `mistral`, `phi3`, `qwen2`, `qwen3`,
//!   such as SmolLM2, TinyLlama, Qwen2.5, Qwen3): every block is RoPE grouped-query
//!   attention plus a SwiGLU MLP; weights named `self_attn.{q,k,v,o}_proj`,
//!   `mlp.{gate,up,down}_proj`, `input_layernorm`, `post_attention_layernorm`
//!   and `model.norm`. A projection with a `<name>.bias` tensor (Qwen2) gets
//!   that bias. When a checkpoint has `self_attn.q_norm` / `self_attn.k_norm`
//!   (Qwen3), they are loaded as per-head query/key norms
//!   ([`Attention::q_norm`]). Mistral and Qwen2 sliding-window attention is
//!   applied per layer ([`Attention::window`]). Config features the forward
//!   pass lacks are refused ([`family_spec`]).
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
use crate::fused::placeholder;
use crate::lfm::{Lfm2Block, Lfm2Conv, Lfm2LayerOp, Lfm2Model};
use crate::muse::{MuseBlock, MuseEmbedding, MuseJoined, MuseModel, INT4_GROUP};
use crate::muse_draft::{DraftBlock, DraftConv, DraftSelector, MuseDraft};
use crate::paged::LayerShape;
use crate::{Attention, Embedding, FusedSlot, Linear, LoRAAdapter, RMSNorm, MLP};
use ferrotensor_autograd::Tensor;
use ferrotensor_backend::q4::Q4Group;
use ferrotensor_backend::{ComputeEngine, DType, RopeFreqs, UnifiedTensor, WgpuContext};
use ferrotensor_loader::draft_config::DraftConfig;
use ferrotensor_loader::muse_config::MuseTextConfig;
use ferrotensor_loader::{Lfm2Config, WeightsContext};
use std::ops::RangeInclusive;
use std::sync::Arc;

pub(crate) mod qwen35;

pub use crate::family::Architecture;

/// Whether the parameter `name` (a Hugging Face name such as
/// `model.layers.3.mlp.up_proj.weight`) belongs to the module group `key`.
///
/// `key` is case-insensitive: `all` is every weight but the token
/// embedding, `full` every weight, `embed` (or `embedding`) the token
/// embedding and the learned position embedding of GPT-2, `attn` (or `attention`) the attention or LFM2 attention
/// blocks, `mlp` the MLPs (`mlp` in Llama blocks, `feed_forward` in LFM2),
/// `head` the `lm_head`, `layers.N` the blocks of layer `N` and
/// `layers.A-B` those of layers `A` to `B` inclusive. Any other key matches
/// the names that contain it, such as `q_proj` or `norm`.
pub fn module_matches(key: &str, name: &str) -> bool {
    let key = key.to_ascii_lowercase();
    if let Some(layers) = layer_range(&key) {
        return layer_index(name).is_some_and(|i| layers.contains(&i));
    }
    let parts: &[&str] = match key.as_str() {
        "all" => return !name.contains("embed_tokens"),
        "full" => return true,
        "embed" | "embedding" => &["embed_tokens", "embed_positions"],
        "attn" | "attention" => &["self_attn", "linear_attn"],
        "mlp" => &[".mlp.", ".feed_forward."],
        "head" => &["lm_head"],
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

/// The block index in a `...layers.N....` parameter name.
fn layer_index(name: &str) -> Option<usize> {
    let mut parts = name.split('.');
    parts.find(|p| *p == "layers")?;
    parts.next()?.parse().ok()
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

/// How [`Lfm2ModelBuilder::build_muse_with`] stores Muse's INT4 weights.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MuseLayout {
    /// Most bytes of one weight: a larger output head is stored in parts, and
    /// projections that would exceed it together stay apart.
    pub max_binding: usize,
    /// Whether the projections of a layer that read the same input are stored
    /// as one weight (see [`MuseJoined`]).
    pub joined: bool,
}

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

/// The raw INT4 tensors of one projection in Meta's packed format.
struct Int4Parts {
    codes: Vec<u8>,
    scales: Vec<u8>,
    offsets: Vec<u8>,
    k: usize,
    n: usize,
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

    /// Load a PyTorch `[out, in]` weight transposed to `[in, out]`.
    fn load_linear_weight_tensor(&self, prefix: &str) -> Result<Tensor> {
        let name = format!("{prefix}.weight");
        if let Some(weight) = self.upload_packed_linear(&name)? {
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
        let q_end = q_out * cols;
        let k_end = (q_out + kv_out) * cols;
        let q_proj = self.build_linear_from_rows(
            &format!("{prefix}.{q_name}.weight"),
            &data[..q_end],
            q_out,
            cols,
            bias.as_deref().map(|b| &b[..q_out]),
            &format!("qkv_proj.{q_name}"),
            seed,
        )?;
        let k_proj = self.build_linear_from_rows(
            &format!("{prefix}.{k_name}.weight"),
            &data[q_end..k_end],
            kv_out,
            cols,
            bias.as_deref().map(|b| &b[q_out..q_out + kv_out]),
            &format!("qkv_proj.{k_name}"),
            seed,
        )?;
        let v_proj = self.build_linear_from_rows(
            &format!("{prefix}.{v_name}.weight"),
            &data[k_end..],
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
        let (gate_proj, up_proj) = if self.has(&format!("{prefix}.{gate}.weight"))? {
            (
                self.build_linear(&format!("{prefix}.{gate}"), gate, seed)?,
                self.build_linear(&format!("{prefix}.{up}"), up, seed)?,
            )
        } else if self.has(&format!("{prefix}.gate_up_proj.weight"))? {
            self.build_fused_gate_up(prefix, [gate, up], seed)?
        } else {
            return Err(BuildError::Other(format!(
                "missing MLP projections: neither {prefix}.{gate}.weight nor {prefix}.gate_up_proj.weight found"
            )));
        };
        Ok(MLP {
            gate_proj: Some(gate_proj),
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
        if head_dim > 128 || !head_dim.is_multiple_of(2) {
            return Err(BuildError::Other(format!(
                "head_dim {head_dim} is not supported (RoPE needs an even size, and the attention kernel handles at most 128)"
            )));
        }
        if self.has(&format!("{prefix}.q_layernorm.weight"))? {
            return Err(BuildError::Other(
                "LFM2 per-head q/k layernorm is not supported yet".into(),
            ));
        }
        let [q_name, k_name, v_name, o_name] = spec.names.attn_proj;
        let [q_norm, k_norm] = spec.names.head_norms;

        let rope_theta = spec.rope_theta;
        // The table is built once per layer; it is `head_dim / 2` floats.
        let rope_inv_freq = spec
            .rope
            .map(|scaling| {
                RopeFreqs::new(&self.ctx, &scaling.inv_freq(head_dim, rope_theta), head_dim)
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

        Ok(Attention {
            q_proj,
            k_proj,
            v_proj,
            o_proj: self.build_linear(&format!("{prefix}.{o_name}"), o_name, seed)?,
            n_heads,
            head_dim,
            num_kv_heads,
            dropout_prob: self.config.attention_dropout.unwrap_or(0.0),
            rope_theta: rope_theta as f32,
            rope_inv_freq,
            q_norm: self.build_head_norm(&format!("{prefix}.{q_norm}"), head_dim)?,
            k_norm: self.build_head_norm(&format!("{prefix}.{k_norm}"), head_dim)?,
            window: spec.window(layer_idx),
            rope: true,
            fused: FusedSlot::default(),
            out_gate: None,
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
            num_kv_heads: n_heads,
            dropout_prob: self.config.attention_dropout.unwrap_or(0.0),
            rope_theta: spec.rope_theta as f32,
            rope_inv_freq: None,
            q_norm: None,
            k_norm: None,
            window: None,
            rope: false,
            fused: FusedSlot::default(),
            out_gate: None,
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
            ffn_norm: self.build_layer_norm(&format!("{ckpt}.{}", names.ffn_norm))?,
            mlp,
        })
    }

    /// The learned position table `{ckpt_prefix}wpe.weight`, `[positions, hidden]`,
    /// as an f32 tensor.
    fn load_positions(&self, ckpt_prefix: &str) -> Result<Tensor> {
        let name = format!("{ckpt_prefix}wpe.weight");
        let (data, shape) = self.read(&name)?;
        let hidden = self.config.hidden_size;
        let [positions, width] = shape[..] else {
            return Err(BuildError::Other(format!(
                "{name} must be 2-D, got {shape:?}"
            )));
        };
        if width != hidden || positions == 0 {
            return Err(BuildError::Other(format!(
                "{name} has shape {shape:?}, expected [positions, {hidden}]"
            )));
        }
        if let Some(n) = self.config.max_position_embeddings {
            if n != positions {
                return Err(BuildError::Other(format!(
                    "{name} has {positions} positions but the config says n_positions is {n}"
                )));
            }
        }
        Ok(self.wrap(UnifiedTensor::new(&self.ctx, &data, &shape)))
    }

    /// The checkpoint's prefix for the GPT-2 names: `transformer.` for a
    /// `GPT2LMHeadModel` file, empty for a base `GPT2Model` file.
    fn gpt2_prefix(&self) -> Result<&'static str> {
        if self.has("transformer.wte.weight")? {
            Ok("transformer.")
        } else if self.has("wte.weight")? {
            Ok("")
        } else {
            Err(BuildError::Other(
                "no GPT-2 token embedding (transformer.wte.weight or wte.weight)".into(),
            ))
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

    fn build_layer(&self, spec: &FamilySpec, layer_idx: usize) -> Result<Lfm2Block> {
        let names = &spec.names;
        let prefix = format!("{}.{layer_idx}", names.layers);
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
        Ok(Lfm2Block {
            operator_norm: self.build_rms_norm(&format!("{prefix}.{}", names.operator_norm))?,
            op,
            ffn_norm: self.build_rms_norm(&format!("{prefix}.{}", names.ffn_norm))?,
            mlp: self.build_mlp(spec, &format!("{prefix}.{}", names.mlp), seed)?,
        })
    }

    /// The raw bytes and shape of `name`, which must be stored as `dtype`.
    fn muse_bytes(&self, name: &str, dtype: safetensors::Dtype) -> Result<(Vec<u8>, Vec<usize>)> {
        let info = self
            .weights
            .get_tensor_metadata(name)
            .map_err(|e| BuildError::Other(format!("{name}: {e}")))?;
        if info.dtype != dtype {
            return Err(BuildError::Other(format!(
                "{name} is {:?}, expected {dtype:?}",
                info.dtype
            )));
        }
        let mut out = (Vec::new(), Vec::new());
        self.weights
            .read_bytes(name, |b, shape| out = (b.to_vec(), shape.to_vec()))
            .map_err(|e| BuildError::Other(format!("{name}: {e}")))?;
        Ok(out)
    }

    /// The INT4 parts of `prefix` in Meta's build, if it has them: codes
    /// `[n, k / 2]` (U8), scales and zero points `[n, k / 256]` (F16), with
    /// `k` and `n`.
    fn muse_int4(&self, prefix: &str) -> Result<Option<Int4Parts>> {
        let packed = format!("{prefix}.weight_packed");
        if !self.has(&packed)? {
            return Ok(None);
        }
        let bias = format!("{prefix}.bias");
        if self.has(&bias)? {
            return Err(BuildError::Other(format!(
                "{bias}: projection bias is not supported for Muse INT4 checkpoints"
            )));
        }
        let (codes, shape) = self.muse_bytes(&packed, safetensors::Dtype::U8)?;
        let f16 = safetensors::Dtype::F16;
        let (scales, s_shape) = self.muse_bytes(&format!("{prefix}.weight_scale"), f16)?;
        let (offsets, o_shape) = self.muse_bytes(&format!("{prefix}.weight_offset"), f16)?;
        let [n, half_k] = shape[..] else {
            return Err(BuildError::Other(format!(
                "{packed} has shape {shape:?}, expected [n, k / 2]"
            )));
        };
        let k = half_k * 2;
        if s_shape != [n, k / INT4_GROUP] || o_shape != s_shape || !k.is_multiple_of(INT4_GROUP) {
            return Err(BuildError::Other(format!(
                "{prefix}: scales {s_shape:?} and zero points {o_shape:?} do not fit codes {shape:?} in groups of {INT4_GROUP}"
            )));
        }
        Ok(Some(Int4Parts {
            codes,
            scales,
            offsets,
            k,
            n,
        }))
    }

    /// A Muse linear: Meta's INT4 codes kept as they are when `prefix` has
    /// them (see [`ferrotensor_backend::q4::pack_fractional`]), else the usual
    /// float weight, validated against `want` (`[in_features, out_features]`).
    fn muse_linear(
        &self,
        prefix: &str,
        module_name: &str,
        seed: u64,
        want: [usize; 2],
    ) -> Result<Linear> {
        let Some(Int4Parts {
            codes,
            scales,
            offsets,
            k,
            n,
        }) = self.muse_int4(prefix)?
        else {
            let linear = self.build_linear(prefix, module_name, seed)?;
            let got = [linear.in_features(), linear.out_features()];
            if got != want {
                return Err(BuildError::Other(format!(
                    "{prefix}: weight shape {got:?}, expected {want:?}"
                )));
            }
            return Ok(linear);
        };
        if [k, n] != want {
            return Err(BuildError::Other(format!(
                "{prefix}: INT4 shape [{k}, {n}], expected {want:?}"
            )));
        }
        let group = Q4Group::new(INT4_GROUP).map_err(|e| BuildError::Other(e.to_string()))?;
        let words =
            ferrotensor_backend::q4::pack_fractional_bytes(&codes, &scales, &offsets, k, n, group)
                .map_err(|e| BuildError::Other(format!("{prefix}: {e}")))?;
        let weight = UnifiedTensor::from_q4_words(&self.ctx, &words, [k, n], group)
            .map_err(|e| BuildError::Other(format!("{prefix}: {e}")))?;
        Ok(Linear::new(self.wrap(weight)))
    }

    /// The INT4 weights of `specs`, each `(prefix, [want_in, want_out])` sharing their
    /// input, as one weight with the output columns in that order; `None` when one of
    /// them is not INT4 or the whole takes more than `max_binding` bytes. Every
    /// individual projection shape is validated before joining.
    fn muse_joined(
        &self,
        specs: &[(String, [usize; 2])],
        max_binding: usize,
    ) -> Result<Option<Linear>> {
        let joined_name = || {
            specs
                .iter()
                .map(|(p, _)| p.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let failed = |e: String| BuildError::Other(format!("{}: {e}", joined_name()));
        let group = Q4Group::new(INT4_GROUP).map_err(|e| failed(e.to_string()))?;
        let (mut codes, mut scales, mut offsets) = (Vec::new(), Vec::new(), Vec::new());
        let (mut inputs, mut outputs) = (0, 0);
        for (prefix, want) in specs {
            let Some(Int4Parts {
                codes: c,
                scales: s,
                offsets: o,
                k,
                n,
            }) = self.muse_int4(prefix)?
            else {
                return Ok(None);
            };
            if [k, n] != *want {
                return Err(BuildError::Other(format!(
                    "{prefix}: INT4 shape [{k}, {n}], expected {want:?}"
                )));
            }
            (inputs, outputs) = (k, outputs + n);
            if ferrotensor_backend::q4::packed_words(inputs, outputs, group) * 4 > max_binding {
                return Ok(None);
            }
            codes.extend(c);
            scales.extend(s);
            offsets.extend(o);
        }
        let words = ferrotensor_backend::q4::pack_fractional_bytes(
            &codes, &scales, &offsets, inputs, outputs, group,
        )
        .map_err(|e| failed(e.to_string()))?;
        let weight = UnifiedTensor::from_q4_words(&self.ctx, &words, [inputs, outputs], group)
            .map_err(|e| failed(e.to_string()))?;
        Ok(Some(Linear::new(self.wrap(weight))))
    }

    /// Muse's output head: Meta's INT4 head in parts of whole rows of at most
    /// `max_binding` bytes each (one part when it fits), or the float head, validated
    /// against `want` (`[hidden, vocab]`).
    fn muse_head(&self, max_binding: usize, want: [usize; 2]) -> Result<Vec<Linear>> {
        let Some(Int4Parts {
            codes,
            scales,
            offsets,
            k,
            n,
        }) = self.muse_int4("lm_head")?
        else {
            let head = self.build_linear("lm_head", "lm_head", 1 << 20)?;
            let got = [head.in_features(), head.out_features()];
            if got != want {
                return Err(BuildError::Other(format!(
                    "lm_head: weight shape {got:?}, expected {want:?}"
                )));
            }
            return Ok(vec![head]);
        };
        if [k, n] != want {
            return Err(BuildError::Other(format!(
                "lm_head: INT4 shape [{k}, {n}], expected {want:?}"
            )));
        }
        let failed = |e: String| BuildError::Other(format!("lm_head: {e}"));
        let group = Q4Group::new(INT4_GROUP).map_err(|e| failed(e.to_string()))?;
        let row_bytes = ferrotensor_backend::q4::packed_words(k, 1, group) * 4;
        let rows = (max_binding / row_bytes).clamp(1, n.max(1));
        (0..n)
            .step_by(rows)
            .map(|first| {
                let count = rows.min(n - first);
                let part = |all: &[u8]| {
                    let row = all.len() / n;
                    all[first * row..(first + count) * row].to_vec()
                };
                let words = ferrotensor_backend::q4::pack_fractional_bytes(
                    &part(&codes),
                    &part(&scales),
                    &part(&offsets),
                    k,
                    count,
                    group,
                )
                .map_err(|e| failed(e.to_string()))?;
                let weight = UnifiedTensor::from_q4_words(&self.ctx, &words, [k, count], group)
                    .map_err(|e| failed(e.to_string()))?;
                Ok(Linear::new(self.wrap(weight)))
            })
            .collect()
    }

    /// Muse's embedding table: Meta's INT4 table on the host when the
    /// checkpoint has one, else the float table, validated against `want`
    /// (`[vocab, hidden]`).
    fn muse_embedding(&self, prefix: &str, want: [usize; 2]) -> Result<MuseEmbedding> {
        let Some(Int4Parts {
            codes,
            scales,
            offsets,
            k: hidden,
            n: vocab,
        }) = self.muse_int4(prefix)?
        else {
            let (table, _) = self.load_embeddings(prefix)?;
            if table.data.shape != want {
                return Err(BuildError::Other(format!(
                    "{prefix}: embedding shape {:?}, expected {want:?}",
                    table.data.shape
                )));
            }
            return Ok(MuseEmbedding::Dense(Embedding::new(table)));
        };
        if [vocab, hidden] != want {
            return Err(BuildError::Other(format!(
                "{prefix}: INT4 embedding shape [{vocab}, {hidden}], expected {want:?}"
            )));
        }
        let f32s = |b: &[u8]| -> Vec<f32> {
            let (pairs, _) = b.as_chunks::<2>();
            pairs
                .iter()
                .map(|p| half::f16::from_le_bytes(*p).to_f32())
                .collect()
        };
        Ok(MuseEmbedding::Int4 {
            ctx: self.ctx.clone(),
            codes,
            scales: f32s(&scales),
            offsets: f32s(&offsets),
            hidden,
        })
    }

    /// Muse Glimmer 1.5's text model from a released checkpoint, tensors
    /// under `model.language_model.` and `lm_head`, for inference (see
    /// [`crate::muse`]). `muse` holds the fields only Muse has, from
    /// [`load_muse_config`](ferrotensor_loader::muse_config::load_muse_config).
    ///
    /// # Errors
    ///
    /// When a tensor is missing or has the wrong shape, a head is wider than the
    /// attention kernel's 128, or a float/BF16 embedding or output head exceeds this
    /// device's storage binding limit.
    pub fn build_muse(self, muse: &MuseTextConfig) -> Result<MuseModel> {
        let limit = self.ctx.profile().max_storage_binding_size;
        let layout = MuseLayout {
            max_binding: usize::try_from(limit).unwrap_or(usize::MAX),
            joined: true,
        };
        self.build_muse_with(muse, layout)
    }

    /// [`build_muse`](Self::build_muse) with the INT4 weights stored as
    /// `layout` says, as on a device with that binding limit.
    #[doc(hidden)]
    pub fn build_muse_with(self, muse: &MuseTextConfig, layout: MuseLayout) -> Result<MuseModel> {
        let c = &self.config;
        let (hidden, inter, n_heads) = (c.hidden_size, c.intermediate_size, c.num_attention_heads);
        let num_kv_heads = c.num_key_value_heads.unwrap_or(n_heads);
        let head_dim = c.head_dim.unwrap_or(hidden / n_heads.max(1));
        if n_heads == 0
            || num_kv_heads == 0
            || head_dim == 0
            || head_dim > 128
            || !head_dim.is_multiple_of(2)
            || !n_heads.is_multiple_of(num_kv_heads)
        {
            return Err(BuildError::Other(format!(
                "Muse attention of {n_heads} heads, {num_kv_heads} key-value heads of {head_dim} is not supported"
            )));
        }
        let p = "model.language_model";
        let max_buf = (layout.max_binding as u64).min(self.ctx.profile().max_buffer_size);
        let elem_bytes: u64 = match self.linear_dtype() {
            DType::FP16 => 2,
            _ => 4,
        };
        let check_float_table = |prefix: &str, label: &str| -> Result<()> {
            if self.has(&format!("{prefix}.weight_packed"))? {
                return Ok(());
            }
            let weight_name = format!("{prefix}.weight");
            let elems = if let Some(info) = self
                .weights
                .get_tensor_info(&weight_name)
                .map_err(|e| BuildError::Other(format!("cannot read {weight_name}: {e}")))?
            {
                info.shape
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            } else {
                (c.vocab_size as u64).checked_mul(hidden as u64)
            };
            let bytes = elems.and_then(|n| n.checked_mul(elem_bytes));
            if bytes.is_none_or(|b| b > max_buf) {
                let need = bytes.map_or_else(|| "more than u64::MAX".into(), |b| b.to_string());
                return Err(BuildError::Other(format!(
                    "Muse float/BF16 {label} ({need} bytes) exceeds this device's {max_buf}-byte storage binding limit and cannot load as one buffer; use Meta's INT4 checkpoint"
                )));
            }
            Ok(())
        };
        check_float_table(&format!("{p}.embed_tokens"), "embedding table")?;
        if !self.q8_for(&[hidden, c.vocab_size])
            && self
                .q4_for("lm_head.weight", &[hidden, c.vocab_size])
                .is_none()
        {
            check_float_table("lm_head", "output head")?;
        }

        let (q_dim, kv_dim) = (n_heads * head_dim, num_kv_heads * head_dim);
        let filled =
            |value: f32, n: usize| self.wrap(UnifiedTensor::new(&self.ctx, &vec![value; n], &[n]));
        let centered = |name: &str, eps: f32| -> Result<RMSNorm> {
            let (w, shape) = self.read(name)?;
            if shape != [hidden] {
                return Err(BuildError::Other(format!(
                    "{name} has shape {shape:?}, expected [{hidden}]"
                )));
            }
            let one_plus: Vec<f32> = w.iter().map(|v| 1.0 + v).collect();
            Ok(RMSNorm::new(
                self.wrap(UnifiedTensor::new(&self.ctx, &one_plus, &[hidden])),
                eps,
            ))
        };
        let embed = self.muse_embedding(&format!("{p}.embed_tokens"), [c.vocab_size, hidden])?;
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for l in 0..c.num_hidden_layers {
            let lp = format!("{p}.layers.{l}");
            let seed = l as u64 * 16;
            let linear = |name: &str, k: u64, want: [usize; 2]| {
                self.muse_linear(&format!("{lp}.{name}"), name, seed + k, want)
            };
            let join = |parts: &[(&str, [usize; 2])]| {
                let specs: Vec<(String, [usize; 2])> = parts
                    .iter()
                    .map(|&(n, want)| (format!("{lp}.{n}"), want))
                    .collect();
                self.muse_joined(&specs, layout.max_binding)
            };
            // The kernels that split the joined rows take whole vec4s.
            let fits = head_dim.is_multiple_of(4) && self.engine.muse_layer_ready(&self.ctx);
            let qkvg = if layout.joined && fits {
                join(&[
                    ("self_attn.q_proj", [hidden, q_dim]),
                    ("self_attn.k_proj", [hidden, kv_dim]),
                    ("self_attn.v_proj", [hidden, kv_dim]),
                    ("self_attn.gate_proj", [hidden, q_dim]),
                ])?
            } else {
                None
            };
            let gate_up = if qkvg.is_some() && self.engine.fused_decode_ready(&self.ctx) {
                join(&[
                    ("mlp.gate_proj", [hidden, inter]),
                    ("mlp.up_proj", [hidden, inter]),
                ])?
            } else {
                None
            };
            // A projection inside a joined weight keeps no copy of its own.
            let unless = |joined: bool, name: &str, k: u64, want: [usize; 2]| {
                if joined {
                    return Ok(Linear::new(placeholder(&self.ctx)));
                }
                linear(name, k, want)
            };
            let (in_qkvg, in_gate_up) = (qkvg.is_some(), gate_up.is_some());
            let theta = muse.layer_rope_theta[l];
            let sliding = muse.layer_types[l] == "sliding_attention";
            let window = if sliding { muse.sliding_window } else { None };
            let attn = Attention {
                q_proj: unless(in_qkvg, "self_attn.q_proj", 0, [hidden, q_dim])?,
                k_proj: unless(in_qkvg, "self_attn.k_proj", 1, [hidden, kv_dim])?,
                v_proj: unless(in_qkvg, "self_attn.v_proj", 2, [hidden, kv_dim])?,
                o_proj: linear("self_attn.o_proj", 3, [q_dim, hidden])?,
                n_heads,
                head_dim,
                num_kv_heads,
                dropout_prob: 0.0,
                rope_theta: if theta > 0.0 { theta as f32 } else { 10_000.0 },
                rope_inv_freq: None,
                q_norm: Some(RMSNorm::new(
                    filled(muse.qk_scale_factor, head_dim),
                    muse.rms_norm_eps,
                )),
                k_norm: Some(RMSNorm::new(filled(1.0, head_dim), muse.rms_norm_eps)),
                window: window.map(|w| u32::try_from(w).unwrap_or(u32::MAX)),
                rope: theta > 0.0,
                fused: FusedSlot::default(),
                out_gate: Some(unless(in_qkvg, "self_attn.gate_proj", 4, [hidden, q_dim])?),
            };
            let mlp = MLP {
                gate_proj: Some(unless(in_gate_up, "mlp.gate_proj", 5, [hidden, inter])?),
                up_proj: unless(in_gate_up, "mlp.up_proj", 6, [hidden, inter])?,
                down_proj: linear("mlp.down_proj", 7, [inter, hidden])?,
                act: crate::family::Act::Silu,
                fused: FusedSlot::default(),
            };
            layers.push(MuseBlock {
                input_norm: centered(&format!("{lp}.input_layernorm.weight"), muse.rms_norm_eps)?,
                attn,
                post_attn_norm: centered(
                    &format!("{lp}.post_attention_layernorm.weight"),
                    muse.post_norm_eps,
                )?,
                pre_ff_norm: centered(
                    &format!("{lp}.pre_feedforward_layernorm.weight"),
                    muse.rms_norm_eps,
                )?,
                mlp,
                post_ff_norm: centered(
                    &format!("{lp}.post_feedforward_layernorm.weight"),
                    muse.post_norm_eps,
                )?,
                joined: qkvg.map(|qkvg| MuseJoined {
                    qkvg,
                    gate_up,
                    q_scale: muse.qk_scale_factor,
                    norms: UnifiedTensor::new(
                        &self.ctx,
                        &[vec![muse.qk_scale_factor; head_dim], vec![1.0; head_dim]].concat(),
                        &[2, head_dim],
                    ),
                    eps: muse.rms_norm_eps,
                }),
            });
        }
        let final_norm = self.load_raw_tensor(&format!("{p}.norm.weight"))?;
        if final_norm.data.shape != [hidden] {
            return Err(BuildError::Other(format!(
                "{p}.norm.weight has shape {:?}, expected [{hidden}]",
                final_norm.data.shape
            )));
        }
        Ok(MuseModel {
            embed_tokens: embed,
            embed_norm: RMSNorm::new(filled(1.0, hidden), muse.rms_norm_eps),
            layers,
            norm: RMSNorm::new(final_norm, muse.rms_norm_eps),
            lm_head: self.muse_head(layout.max_binding, [hidden, c.vocab_size])?,
            output_multiplier: muse.output_multiplier,
            logit_cap: muse.final_logit_softcapping,
        })
    }

    /// The draft head of Muse Glimmer 1.5 from its INT4 checkpoint, for inference
    /// (see [`crate::muse_draft`]). `draft` holds the fields only a draft head has,
    /// from [`load_draft_config`](ferrotensor_loader::draft_config::load_draft_config).
    ///
    /// # Errors
    ///
    /// When a tensor is missing or has the wrong shape, when a projection is not
    /// INT4, when the device cannot build the required draft convolution kernel, and
    /// when the checkpoint holds a tensor the head does not read, such as an embedding
    /// or an output head of its own.
    pub fn build_muse_draft(self, draft: &DraftConfig) -> Result<MuseDraft> {
        let c = &self.config;
        let (hidden, inter) = (c.hidden_size, c.intermediate_size);
        let head_dim = c.head_dim.unwrap_or(hidden / c.num_attention_heads.max(1));
        if c.num_attention_heads == 0 || head_dim == 0 {
            return Err(BuildError::Other(format!(
                "draft attention of {} heads of {head_dim} is not supported",
                c.num_attention_heads
            )));
        }
        if !self.engine.draft_conv_ready(&self.ctx) {
            return Err(BuildError::Other(
                "this device cannot build the draft-head convolution kernel".into(),
            ));
        }
        let window = u32::try_from(draft.sliding_window).map_err(|_| {
            BuildError::Other(format!(
                "draft sliding_window {} exceeds u32::MAX",
                draft.sliding_window
            ))
        })?;
        let (q, kv) = (
            c.num_attention_heads * head_dim,
            c.num_key_value_heads.unwrap_or(c.num_attention_heads) * head_dim,
        );
        let sized = |name: &str, got: &[usize], want: &[usize]| {
            if got == want {
                return Ok(());
            }
            Err(BuildError::Other(format!(
                "{name} has shape {got:?}, expected {want:?}"
            )))
        };
        let limit = self.ctx.profile().max_storage_binding_size;
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        // The INT4 weights `specs` as one; each spec's shape is checked inside `muse_joined`.
        let int4 = |specs: &[(String, [usize; 2])]| -> Result<Linear> {
            let name = specs
                .iter()
                .map(|(p, _)| p.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            self.muse_joined(specs, limit)?.ok_or_else(|| {
                BuildError::Other(format!(
                    "{name}: not INT4, or more than the {limit} bytes this device binds at once"
                ))
            })
        };
        let norm = |name: String, n: usize| -> Result<RMSNorm> {
            let weight = self.load_raw_tensor(&name)?;
            sized(&name, &weight.data.shape, &[n])?;
            Ok(RMSNorm::new(weight, c.norm_eps))
        };
        let linear = |prefix: String, want: [usize; 2]| -> Result<Linear> {
            let linear = self.build_linear(&prefix, &prefix, 0)?;
            sized(&prefix, &linear.weight.data.shape, &want)?;
            Ok(linear)
        };
        let conv = |prefix: String| -> Result<DraftConv> {
            let name = format!("{prefix}.base_kernel");
            let (base, shape) = self.read(&name)?;
            sized(&name, &shape, &[2, 2, hidden])?;
            Ok(DraftConv {
                base: UnifiedTensor::new(&self.ctx, &base, &shape),
                share: linear(
                    format!("{prefix}.kernel_projection"),
                    [hidden, 4 * (hidden / draft.conv_group_size)],
                )?,
            })
        };
        let table = |name: &str| -> Result<Vec<half::bf16>> {
            let name = format!("candidate_selector.{name}");
            let (values, shape) = self.read(&name)?;
            sized(&name, &shape, &[c.vocab_size, draft.selector_rank])?;
            Ok(values.into_iter().map(half::bf16::from_f32).collect())
        };
        // The weights of the norms of a layer's query and key heads, one after the other.
        let head_norms = |at: &str| -> Result<UnifiedTensor> {
            let mut both = Vec::with_capacity(2 * head_dim);
            for name in ["q_norm", "k_norm"] {
                let name = format!("{at}.self_attn.{name}.weight");
                let (values, shape) = self.read(&name)?;
                sized(&name, &shape, &[head_dim])?;
                both.extend(values);
            }
            Ok(UnifiedTensor::new(&self.ctx, &both, &[2, head_dim]))
        };
        let of = |l: usize, parts: &[(&str, [usize; 2])]| -> Vec<(String, [usize; 2])> {
            parts
                .iter()
                .map(|&(n, want)| (format!("layers.{l}.{n}"), want))
                .collect()
        };
        let can_fuse_gate_up = self.engine.fused_decode_ready(&self.ctx);
        let mut layers = Vec::with_capacity(c.num_hidden_layers);
        for l in 0..c.num_hidden_layers {
            let at = format!("layers.{l}");
            let gate_up_specs = of(
                l,
                &[
                    ("mlp.gate_proj", [hidden, inter]),
                    ("mlp.up_proj", [hidden, inter]),
                ],
            );
            let joined_gate_up = if can_fuse_gate_up {
                self.muse_joined(&gate_up_specs, limit)?
            } else {
                None
            };
            layers.push(DraftBlock {
                input_norm: norm(format!("{at}.input_layernorm.weight"), hidden)?,
                attention_conv: conv(format!("{at}.attention_conv"))?,
                qkv: int4(&of(
                    l,
                    &[
                        ("self_attn.q_proj", [hidden, q]),
                        ("self_attn.k_proj", [hidden, kv]),
                        ("self_attn.v_proj", [hidden, kv]),
                    ],
                ))?,
                head_norms: head_norms(&at)?,
                o_proj: int4(&of(l, &[("self_attn.o_proj", [q, hidden])]))?,
                post_norm: norm(format!("{at}.post_attention_layernorm.weight"), hidden)?,
                mlp_conv: conv(format!("{at}.mlp_conv"))?,
                gate_up: match joined_gate_up {
                    Some(both) => vec![both],
                    None => vec![
                        int4(&of(l, &[("mlp.gate_proj", [hidden, inter])]))?,
                        int4(&of(l, &[("mlp.up_proj", [hidden, inter])]))?,
                    ],
                },
                down_proj: int4(&of(l, &[("mlp.down_proj", [inter, hidden])]))?,
            });
        }
        let context_kv: Vec<(String, [usize; 2])> = (0..c.num_hidden_layers)
            .flat_map(|l| {
                of(
                    l,
                    &[
                        ("self_attn.k_proj", [hidden, kv]),
                        ("self_attn.v_proj", [hidden, kv]),
                    ],
                )
            })
            .collect();
        let head = MuseDraft {
            config: draft.clone(),
            attention: LayerShape {
                heads: q / head_dim,
                kv_heads: kv / head_dim,
                head_dim,
                window: Some(window),
                device: 0,
                draft: false,
                page_aux_f32: 0,
                aux_group_tokens: 0,
            },
            eps: c.norm_eps,
            fc: int4(&[(
                "fc".to_string(),
                [draft.target_layer_ids.len() * hidden, hidden],
            )])?,
            context_norm: norm("hidden_norm.weight".into(), hidden)?,
            context_kv: int4(&context_kv)?,
            layers,
            norm: norm("norm.weight".into(), hidden)?,
            selector: DraftSelector {
                hidden: linear(
                    "candidate_selector.hidden_projection".into(),
                    [hidden, draft.selector_rank],
                )?,
                previous: table("predecessor_codebook")?,
                next: table("successor_codebook")?,
            },
        };
        let read: std::collections::HashSet<String> =
            self.weights.tensors_read().into_iter().collect();
        let mut unread: Vec<&str> = self
            .weights
            .tensor_names()
            .filter(|name| !read.contains(*name))
            .collect();
        unread.sort_unstable();
        if !unread.is_empty() {
            return Err(BuildError::Other(format!(
                "the draft head does not read {}",
                unread.join(", ")
            )));
        }
        Ok(head)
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

        let gpt2 = arch == Architecture::Gpt2;
        let ckpt_prefix = if gpt2 { self.gpt2_prefix()? } else { "" };
        let embed_name = if gpt2 {
            format!("{ckpt_prefix}wte")
        } else {
            "model.embed_tokens".to_string()
        };
        let (embed_tokens, embed_table) = self.load_embeddings(&embed_name)?;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            layers.push(if gpt2 {
                self.build_gpt2_layer(&spec, ckpt_prefix, i)?
            } else {
                self.build_layer(&spec, i)?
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

        let lm_head = if self.has("lm_head.weight")? {
            self.build_linear("lm_head", "lm_head", 0)?
        } else if let Some(head) = self.borrowed_head(&embed_tokens) {
            head
        } else if let Some(head) = self.tied_head(&embed_tokens, embed_table.as_ref()) {
            // Tied embeddings with a frozen f16 table: the head reads the
            // table as it is stored, so there is no second copy on the GPU.
            head
        } else {
            // Tied embeddings: the head is embed_tokens^T, `[hidden, vocab]`,
            // made from the table already in memory.
            let read_again;
            let (data, shape) = match &embed_table {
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
            self.maybe_add_lora(Linear::new(self.wrap(weight)), "lm_head", 0)
        };

        let mut model =
            Lfm2Model::new(embed_tokens, None, layers, norm_f, lm_head).with_architecture(arch);
        if spec.positions == Positions::Learned {
            model = model.with_learned_positions(self.load_positions(ckpt_prefix)?);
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
        lora_seed, lora_target_matches, module_matches, split_columns, Q4Group, Q4Selection,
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
        let delta = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
        assert!(module_matches("attn", delta) && module_matches("attention", delta));
        assert!(module_matches("layers.0", delta) && !module_matches("mlp", delta));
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
