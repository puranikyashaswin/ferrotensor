//! BERT-style encoders (BERT, RoBERTa, XLM-RoBERTa): token ids in, the first
//! token's hidden state out.
//!
//! The embeddings are summed on the host, since the word table never goes to
//! the GPU: `word[id] + type_row + position[pos]`. The blocks run on the GPU
//! in the Hugging Face post-norm order: `LayerNorm(x + Attn(x))`, then
//! `LayerNorm(h + MLP(h))`. A batch is padded on the right, and the padded
//! keys are hidden from attention with an additive mask.

use crate::{create_padding_mask, Attention, RMSNorm, MLP};
use ferrotensor_autograd::{no_grad, Tensor};
use ferrotensor_backend::{ComputeEngine, ReadbackError, UnifiedTensor, WgpuContext};
use std::sync::Arc;

/// How the position id of a token is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PositionScheme {
    /// `bert`: the position id is the index in the row (0, 1, 2, ...).
    Bert,
    /// `roberta` and `xlm-roberta`: the id is `padding_idx + 1 + ` the number
    /// of real tokens before this one, and a pad gets `padding_idx`.
    Roberta {
        /// The `pad_token_id` of the config.
        padding_idx: u32,
    },
}

/// Why a batch could not be embedded.
#[derive(Debug)]
pub enum EncodeError {
    /// A row has no tokens.
    EmptyRow {
        /// Index of the row in the batch.
        row: usize,
    },
    /// A token id is not in the vocabulary.
    TokenOutOfRange {
        /// Index of the row in the batch.
        row: usize,
        /// The id.
        id: u32,
        /// Number of ids in the vocabulary.
        vocab: usize,
    },
    /// A row needs a position the model has no embedding for.
    TooLong {
        /// Index of the row in the batch.
        row: usize,
        /// Tokens in the row.
        tokens: usize,
        /// Most tokens a row may hold.
        max: usize,
    },
    /// The result could not be read back from the GPU.
    Readback(ReadbackError),
    /// A step that cannot fail for a model the builder made did fail.
    Internal(String),
}

impl std::fmt::Display for EncodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyRow { row } => write!(f, "row {row} has no tokens"),
            Self::TokenOutOfRange { row, id, vocab } => write!(
                f,
                "row {row} holds token id {id}, but the vocabulary has {vocab} ids"
            ),
            Self::TooLong { row, tokens, max } => write!(
                f,
                "row {row} has {tokens} tokens, but the model takes at most {max}"
            ),
            Self::Readback(e) => write!(f, "reading the result back from the GPU failed: {e}"),
            Self::Internal(message) => write!(f, "internal error: {message}"),
        }
    }
}

impl std::error::Error for EncodeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Readback(e) => Some(e),
            _ => None,
        }
    }
}

impl From<ReadbackError> for EncodeError {
    fn from(error: ReadbackError) -> Self {
        Self::Readback(error)
    }
}

/// One post-norm layer.
pub(crate) struct EncoderBlock {
    pub(crate) attn: Attention,
    /// The norm after the attention.
    pub(crate) attn_norm: RMSNorm,
    pub(crate) mlp: MLP,
    /// The norm after the MLP.
    pub(crate) mlp_norm: RMSNorm,
}

impl EncoderBlock {
    /// `LayerNorm(x + Attn(x))`, then `LayerNorm(h + MLP(h))`, the order of
    /// `BertLayer`. The decoder blocks norm before each operator instead.
    fn forward(&self, engine: &ComputeEngine, x: &Tensor, mask: Option<&UnifiedTensor>) -> Tensor {
        let attended = self.attn.forward_bidirectional(engine, x, mask);
        let x = self
            .attn_norm
            .forward(engine, &Tensor::add(x, &attended, engine));
        let fed = self.mlp.forward(engine, &x);
        self.mlp_norm
            .forward(engine, &Tensor::add(&x, &fed, engine))
    }
}

/// The embedding tables and the rules that turn token ids into the summed
/// embeddings, all on the host.
pub(crate) struct HostEmbeddings {
    /// `[vocab, hidden]`.
    pub(crate) word_table: Vec<f32>,
    pub(crate) vocab: usize,
    pub(crate) hidden: usize,
    /// `[positions, hidden]`.
    pub(crate) position_table: Vec<f32>,
    pub(crate) positions: usize,
    /// Row 0 of the token-type table: a single segment is all an embedding
    /// model sees.
    pub(crate) type_row: Vec<f32>,
    pub(crate) position_scheme: PositionScheme,
    pub(crate) pad_id: u32,
}

/// A BERT-style encoder on the GPU. The word and position tables stay on the
/// host: the encoder has no tied output head, so a GPU copy of a table with a
/// quarter of a million rows would only take memory.
pub struct EncoderModel {
    pub(crate) host: HostEmbeddings,
    pub(crate) embedding_norm: RMSNorm,
    pub(crate) layers: Vec<EncoderBlock>,
    pub(crate) ctx: Arc<WgpuContext>,
}

impl EncoderModel {
    /// Hidden size, the length of every output vector.
    pub fn hidden_size(&self) -> usize {
        self.host.hidden
    }

    /// Most tokens one row may hold, the start and end tokens included.
    pub fn max_tokens(&self) -> usize {
        self.host.max_tokens()
    }

    /// The id that pads a batch on the right.
    pub fn pad_id(&self) -> u32 {
        self.host.pad_id
    }

    /// The first-token vector of every row of one batch, L2-normalised when
    /// `normalize`. The rows may differ in length; they are padded with the
    /// pad id and the padding is masked out of the attention.
    ///
    /// # Errors
    /// [`EncodeError`] for an empty row, an id past the vocabulary, a row
    /// longer than [`max_tokens`](Self::max_tokens), or a failed readback.
    pub fn embed_batch(
        &self,
        engine: &ComputeEngine,
        rows: &[Vec<u32>],
        normalize: bool,
    ) -> Result<Vec<Vec<f32>>, EncodeError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        no_grad(|| {
            let (x, width) = self.run(engine, rows, &mut |_| Ok(()))?;
            let firsts: Vec<u32> = (0..rows.len()).map(|row| (row * width) as u32).collect();
            let picked = Tensor::gather_rows(&x, &firsts, engine).ok_or_else(|| {
                EncodeError::Internal("the first-token gather found no f32 rows".into())
            })?;
            let flat = picked.data.start_readback(&self.ctx).finish(&self.ctx)?;
            let mut vectors: Vec<Vec<f32>> = flat
                .chunks_exact(self.host.hidden)
                .map(<[f32]>::to_vec)
                .collect();
            if normalize {
                for vector in &mut vectors {
                    l2_normalize(vector);
                }
            }
            Ok(vectors)
        })
    }

    /// The embedding output and the output of every layer, each `[rows,
    /// width, hidden]` flattened, where `width` is the longest row. Padded
    /// positions hold values that carry no meaning.
    ///
    /// # Errors
    /// The same as [`embed_batch`](Self::embed_batch).
    #[doc(hidden)]
    pub fn hidden_states(
        &self,
        engine: &ComputeEngine,
        rows: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>, EncodeError> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        no_grad(|| {
            let mut states = Vec::with_capacity(self.layers.len() + 1);
            self.run(engine, rows, &mut |x| {
                states.push(x.data.start_readback(&self.ctx).finish(&self.ctx)?);
                Ok(())
            })?;
            Ok(states)
        })
    }

    /// Runs the embeddings and every layer, calls `each` on the result of
    /// each stage, and returns the last hidden state with the padded width.
    /// Must run inside [`no_grad`].
    fn run(
        &self,
        engine: &ComputeEngine,
        rows: &[Vec<u32>],
        each: &mut dyn FnMut(&Tensor) -> Result<(), EncodeError>,
    ) -> Result<(Tensor, usize), EncodeError> {
        let width = rows.iter().map(Vec::len).max().unwrap_or(0);
        let summed = self.host.embed_rows(rows, width)?;
        let embedded = Tensor::frozen(
            self.ctx.clone(),
            UnifiedTensor::new(&self.ctx, &summed, &[rows.len(), width, self.host.hidden]),
        );
        // A batch of equal lengths needs no mask, which keeps the faster
        // unmasked kernels open to it.
        let mask = rows.iter().any(|row| row.len() != width).then(|| {
            let lengths: Vec<usize> = rows.iter().map(Vec::len).collect();
            create_padding_mask(&self.ctx, &lengths, width)
        });
        let mut x = self.embedding_norm.forward(engine, &embedded);
        each(&x)?;
        for layer in &self.layers {
            x = layer.forward(engine, &x, mask.as_ref());
            each(&x)?;
        }
        Ok((x, width))
    }
}

impl HostEmbeddings {
    /// Most tokens one row may hold.
    pub(crate) fn max_tokens(&self) -> usize {
        match self.position_scheme {
            PositionScheme::Bert => self.positions,
            PositionScheme::Roberta { padding_idx } => self
                .positions
                .saturating_sub(padding_idx as usize)
                .saturating_sub(1),
        }
    }

    /// `[rows, width, hidden]` on the host: `word[id] + type_row +
    /// position[pos]` per token, in the order Hugging Face adds them, with
    /// every row padded on the right with the pad id to `width`.
    fn embed_rows(&self, rows: &[Vec<u32>], width: usize) -> Result<Vec<f32>, EncodeError> {
        for (row, ids) in rows.iter().enumerate() {
            if ids.is_empty() {
                return Err(EncodeError::EmptyRow { row });
            }
            if let Some(&id) = ids.iter().find(|&&id| id as usize >= self.vocab) {
                return Err(EncodeError::TokenOutOfRange {
                    row,
                    id,
                    vocab: self.vocab,
                });
            }
        }
        let positions = position_ids(rows, width, self.position_scheme, self.pad_id);
        for (row, ids) in rows.iter().enumerate() {
            let own = positions.get(row * width..row * width + ids.len());
            if own.is_none_or(|own| own.iter().any(|&pos| pos >= self.positions)) {
                return Err(EncodeError::TooLong {
                    row,
                    tokens: ids.len(),
                    max: self.max_tokens(),
                });
            }
        }
        let hidden = self.hidden;
        let mut out = Vec::with_capacity(rows.len() * width * hidden);
        for (row, ids) in rows.iter().enumerate() {
            for index in 0..width {
                let id = ids.get(index).copied().unwrap_or(self.pad_id) as usize;
                let pos = positions.get(row * width + index).copied().unwrap_or(0);
                let word = self.word_table.get(id * hidden..(id + 1) * hidden);
                let place = self.position_table.get(pos * hidden..(pos + 1) * hidden);
                let (Some(word), Some(place)) = (word, place) else {
                    return Err(EncodeError::Internal(format!(
                        "token id {id} or position {pos} is outside the tables"
                    )));
                };
                out.extend(
                    word.iter()
                        .zip(&self.type_row)
                        .zip(place)
                        .map(|((w, t), p)| (w + t) + p),
                );
            }
        }
        Ok(out)
    }
}

/// The position id of every token of `rows` padded on the right with `pad_id`
/// to `width`, row after row.
///
/// For [`PositionScheme::Roberta`] this is `create_position_ids_from_input_ids`
/// of Hugging Face: `cumsum(id != pad) * (id != pad) + padding_idx`, computed
/// from the ids and not from the row lengths.
fn position_ids(
    rows: &[Vec<u32>],
    width: usize,
    scheme: PositionScheme,
    pad_id: u32,
) -> Vec<usize> {
    let mut out = Vec::with_capacity(rows.len() * width);
    for ids in rows {
        let mut real = 0usize;
        for index in 0..width {
            out.push(match scheme {
                PositionScheme::Bert => index,
                PositionScheme::Roberta { padding_idx } => {
                    let id = ids.get(index).copied().unwrap_or(pad_id);
                    if id == pad_id {
                        padding_idx as usize
                    } else {
                        real += 1;
                        real + padding_idx as usize
                    }
                }
            });
        }
    }
    out
}

/// `v / max(||v||, 1e-12)` with the norm summed in f64, as
/// `torch.nn.functional.normalize`: an all-zero vector stays zero.
fn l2_normalize(vector: &mut [f32]) {
    let norm = vector
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    for v in vector {
        *v = (f64::from(*v) / norm) as f32;
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    /// The `input_ids` of the small XLM-RoBERTa fixture (`<s>` 0, `</s>` 2,
    /// pad 1), cut to the real tokens its `attention_mask` marks: rows of 12,
    /// 7, 3 and 1 tokens.
    fn fixture_rows() -> Vec<Vec<u32>> {
        vec![
            vec![0, 72, 112, 88, 83, 107, 20, 109, 5, 32, 98, 2],
            vec![0, 50, 115, 46, 6, 18, 2],
            vec![0, 26, 2],
            vec![0],
        ]
    }

    /// `position_ids` of the fixture, as `transformers` computed them.
    const FIXTURE_POSITIONS: [[usize; 12]; 4] = [
        [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        [2, 3, 4, 5, 6, 7, 8, 1, 1, 1, 1, 1],
        [2, 3, 4, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ];

    #[test]
    fn roberta_positions_follow_the_ids_and_match_the_fixture() {
        let scheme = PositionScheme::Roberta { padding_idx: 1 };
        let ids = position_ids(&fixture_rows(), 12, scheme, 1);
        assert_eq!(ids, FIXTURE_POSITIONS.concat());
        // The fixture's own `input_ids` carry the pads; the ids give the same
        // positions, since they are computed from the ids.
        let padded: Vec<Vec<u32>> = fixture_rows()
            .into_iter()
            .map(|mut row| {
                row.resize(12, 1);
                row
            })
            .collect();
        assert_eq!(
            position_ids(&padded, 12, scheme, 1),
            FIXTURE_POSITIONS.concat()
        );
    }

    #[test]
    fn roberta_positions_count_only_non_pad_ids() {
        // A pad id inside a row gets `padding_idx` and does not advance the
        // count, as `cumsum(mask) * mask + padding_idx` computes.
        let rows = vec![vec![0, 9, 1, 9, 2]];
        let ids = position_ids(&rows, 5, PositionScheme::Roberta { padding_idx: 1 }, 1);
        assert_eq!(ids, vec![2, 3, 1, 4, 5]);
        // A pad id other than 1 moves the base too.
        let ids = position_ids(
            &[vec![0, 4, 2]],
            4,
            PositionScheme::Roberta { padding_idx: 7 },
            7,
        );
        assert_eq!(ids, vec![8, 9, 10, 7]);
    }

    #[test]
    fn bert_positions_are_the_index_even_for_pads() {
        let rows = fixture_rows();
        let ids = position_ids(&rows, 12, PositionScheme::Bert, 0);
        let expected: Vec<usize> = (0..4).flat_map(|_| 0..12).collect();
        assert_eq!(ids, expected);
    }

    #[test]
    fn l2_normalisation_matches_torch() {
        let mut v = [3.0f32, 4.0];
        l2_normalize(&mut v);
        assert!((v[0] - 0.6).abs() < 1e-7 && (v[1] - 0.8).abs() < 1e-7);
        // An all-zero vector stays zero: the norm is raised to 1e-12.
        let mut zero = [0.0f32; 3];
        l2_normalize(&mut zero);
        assert_eq!(zero, [0.0; 3]);
        // A tiny vector is divided by its own norm, not by the floor.
        let mut tiny = [3e-7f32, 4e-7];
        l2_normalize(&mut tiny);
        assert!((tiny[0] - 0.6).abs() < 1e-6 && (tiny[1] - 0.8).abs() < 1e-6);
    }

    /// Three words of two values, five positions, pad id 1.
    fn toy(scheme: PositionScheme) -> HostEmbeddings {
        HostEmbeddings {
            word_table: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vocab: 3,
            hidden: 2,
            position_table: vec![0.0, 0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            positions: 5,
            type_row: vec![0.5, -0.5],
            position_scheme: scheme,
            pad_id: 1,
        }
    }

    #[test]
    fn the_host_sum_adds_word_type_and_position_by_hand() {
        let host = toy(PositionScheme::Roberta { padding_idx: 1 });
        // Row 0 is ids 0 and 2, row 1 is id 0 and padding; width 3.
        let rows = vec![vec![0, 2], vec![0]];
        let got = host.embed_rows(&rows, 3).expect("sum");
        // word + type + position, position ids 2, 3 for the real tokens and
        // padding_idx 1 for every pad.
        let expected = [
            [1.0 + 0.5 + 30.0, 2.0 - 0.5 + 40.0],
            [5.0 + 0.5 + 50.0, 6.0 - 0.5 + 60.0],
            [3.0 + 0.5 + 10.0, 4.0 - 0.5 + 20.0],
            [1.0 + 0.5 + 30.0, 2.0 - 0.5 + 40.0],
            [3.0 + 0.5 + 10.0, 4.0 - 0.5 + 20.0],
            [3.0 + 0.5 + 10.0, 4.0 - 0.5 + 20.0],
        ];
        assert_eq!(got, expected.concat());
    }

    #[test]
    fn the_host_sum_takes_the_index_as_the_position_for_bert() {
        let host = toy(PositionScheme::Bert);
        let got = host.embed_rows(&[vec![0, 2]], 2).expect("sum");
        assert_eq!(got, vec![1.5, 1.5, 5.5 + 10.0, 5.5 + 20.0]);
    }

    #[test]
    fn a_bad_row_is_refused_with_its_index() {
        let host = toy(PositionScheme::Roberta { padding_idx: 1 });
        assert_eq!(host.max_tokens(), 3);
        let refused = |rows: &[Vec<u32>]| {
            let width = rows.iter().map(Vec::len).max().unwrap_or(0);
            host.embed_rows(rows, width).expect_err("refused")
        };
        assert!(matches!(
            refused(&[vec![0, 2], vec![]]),
            EncodeError::EmptyRow { row: 1 }
        ));
        assert!(matches!(
            refused(&[vec![0, 2], vec![0, 3]]),
            EncodeError::TokenOutOfRange {
                row: 1,
                id: 3,
                vocab: 3
            }
        ));
        // Four real tokens need position ids 2 to 5, and there are five rows.
        assert!(matches!(
            refused(&[vec![0, 2], vec![0, 2, 0, 2]]),
            EncodeError::TooLong {
                row: 1,
                tokens: 4,
                max: 3
            }
        ));
        // Three tokens fit exactly.
        assert!(host.embed_rows(&[vec![0, 2, 0]], 3).is_ok());
        // BERT takes `positions` tokens.
        let bert = toy(PositionScheme::Bert);
        assert_eq!(bert.max_tokens(), 5);
        assert!(bert.embed_rows(&[vec![0; 5]], 5).is_ok());
        assert!(matches!(
            bert.embed_rows(&[vec![0; 6]], 6),
            Err(EncodeError::TooLong {
                row: 0,
                tokens: 6,
                max: 5
            })
        ));
    }
}
