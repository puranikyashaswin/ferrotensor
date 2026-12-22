//! The draft head of Muse Glimmer 1.5 (DFlash-2): its weights, stored for
//! inference, and the first step of its pass.
//!
//! The head proposes the next tokens of Muse in one pass over a block: the last
//! accepted token and a mask token for each token to draft. It reads the outputs
//! of five of Muse's layers at the accepted tokens ([`MuseDraft::context`]), from
//! which each of its own layers projects keys and values
//! ([`MuseDraft::context_kv`]), and Muse's embedding table and output head serve
//! it too. `scripts/muse_draft_reference.py` holds the whole pass in float64; the
//! kernels of the rest of it are not written yet.

use crate::muse::join_columns;
use crate::{Linear, RMSNorm};
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor};
use ferrotensor_loader::draft_config::DraftConfig;

/// One of the two convolutions around a sublayer: row `r` of the block becomes
/// `c0 * x[r] + c1 * x[r - 1]`, channel by channel.
pub struct DraftConv {
    /// `[2, 2, hidden]`: the coefficients before and after the sublayer, for the
    /// row and the one before it.
    pub base: UnifiedTensor,
    /// `[hidden, 4 * groups]`: from a row's normed input, what each group of
    /// channels adds to its four coefficients, in the order of `base`.
    pub share: Linear,
}

/// One layer of the head.
pub struct DraftBlock {
    /// Norm before attention.
    pub input_norm: RMSNorm,
    /// Around the attention.
    pub attention_conv: DraftConv,
    /// `[hidden, q + k + v]`: the attention's input projections side by side.
    pub qkv: Linear,
    /// Norm of each query head.
    pub q_norm: RMSNorm,
    /// Norm of each key head, those of the context included.
    pub k_norm: RMSNorm,
    /// The attention's output projection.
    pub o_proj: Linear,
    /// Norm before the feed-forward.
    pub post_norm: RMSNorm,
    /// Around the feed-forward.
    pub mlp_conv: DraftConv,
    /// The feed-forward's gate and then its up projection as one weight
    /// `[hidden, 2 * intermediate]`, or the two apart where one storage binding
    /// cannot hold both.
    pub gate_up: Vec<Linear>,
    /// The feed-forward's output projection.
    pub down_proj: Linear,
}

/// What picks a token among the best candidates of each row, given the token
/// drafted before it: `logit + sum(previous[token] * hidden(row) * next[candidate])`.
pub struct DraftSelector {
    /// `[hidden, rank]`.
    pub hidden: Linear,
    /// `[vocab, rank]`, f16.
    pub previous: UnifiedTensor,
    /// `[vocab, rank]`, f16.
    pub next: UnifiedTensor,
}

/// The weights of the draft head.
pub struct MuseDraft {
    /// Sizes and options of the head.
    pub config: DraftConfig,
    /// `[layers read * hidden, hidden]`.
    pub fc: Linear,
    /// Norm of what [`fc`](Self::fc) gives.
    pub context_norm: RMSNorm,
    /// `[hidden, layers * (k + v)]`: the key and value projections of every layer
    /// side by side, `k0 | v0 | k1 | v1 ..`, a second copy for the context, whose
    /// rows need no queries.
    pub context_kv: Linear,
    /// The layers.
    pub layers: Vec<DraftBlock>,
    /// Norm of the last layer's output, which Muse's output head reads.
    pub norm: RMSNorm,
    /// The choice among the candidates.
    pub selector: DraftSelector,
}

impl MuseDraft {
    /// What the head keeps of accepted tokens, `[1, seq, hidden]`: `states` are the
    /// outputs of Muse's layers `config.target_layer_ids` at those tokens, each
    /// `[1, seq, hidden]` (see [`MuseModel::hidden_states`]).
    ///
    /// [`MuseModel::hidden_states`]: crate::muse::MuseModel::hidden_states
    ///
    /// # Panics
    ///
    /// When there are not as many `states` as layers the head reads.
    pub fn context(&self, engine: &ComputeEngine, states: &[Tensor]) -> Tensor {
        assert_eq!(
            states.len(),
            self.config.target_layer_ids.len(),
            "the head reads layers {:?}",
            self.config.target_layer_ids
        );
        no_grad(|| {
            let joined = join_columns(engine, &states[0], states);
            self.context_norm
                .forward(engine, &self.fc.forward(engine, &joined))
        })
    }
}
