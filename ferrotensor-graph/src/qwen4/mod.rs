//! Decode-step layers of Qwen4 that the Llama and LFM2 stacks lack: the Gated
//! DeltaNet linear-attention layer, hyper-connections and the n-gram
//! embedding layer. Each layer takes one token and keeps its state on the GPU.

use ferrotensor_backend::q4::Q4Group;
use ferrotensor_backend::{ComputeEngine, LinearAttnError, UnifiedTensor, WgpuContext};

mod chat;
mod delta_net;
mod embedding;
mod expert_policy;
mod hyper;
mod model;
mod ngram;
mod paged;
mod read_ahead;
mod required;
mod source;
mod trace;

pub use chat::{
    check_plain_text, special_token_strings, ChatOptions, ChatTemplate, Effort, Json, TEMPLATE_FNV,
};
pub use delta_net::{GatedDeltaNet, GatedDeltaNetConfig, GatedDeltaNetWeights};
pub use hyper::{HyperConnection, HyperMixed};
pub use model::{
    reject_nan_logits, ChunkEvent, ChunkStep, ExpertStats, LateStats, MtpChainOptions, MtpTimes,
    Qwen4Model, Qwen4Options, ReadAheadMode, ResidentOptions, ResidentToken, WIDE_ROWS,
};
pub use ngram::{
    ByteSlice, NgramConfig, NgramHasher, NgramPle, NgramPleWeights, NgramRows, ShardedBf16Rows,
    VecRows,
};
pub use paged::{Qwen4PagedModel, Qwen4PagedOptions};
pub use required::{required_tensors, TensorSpec};
pub use source::{DirSource, PackSource, Qwen4Source, RawExperts, SidecarSource, SourceRows};
pub use trace::{
    fnv1a, read_trace, system_sampler, tensor_stats, LayerEvent, Layout, Record, SampleStats,
    Sampler, SystemSample, TokenEvent, TokenSplit, Totals, Trace, TraceConfig, TraceSummary,
    FNV_OFFSET, NOT_RECORDED,
};

/// Why a Qwen4 layer could not be built or run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4Error(pub String);

impl std::fmt::Display for Qwen4Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Qwen4Error {}

impl From<LinearAttnError> for Qwen4Error {
    fn from(error: LinearAttnError) -> Self {
        Self(error.0)
    }
}

/// A bias-free linear layer with an `[out, in]` weight, as the checkpoints
/// store it, run on one row.
pub(crate) struct Proj {
    /// f32 or f16 `[out, in]`, or a 4-bit or 8-bit tensor of logical shape
    /// `[in, out]`.
    weight: UnifiedTensor,
    out_dim: usize,
    in_dim: usize,
}

impl Proj {
    /// Uploads `data` (`out_dim * in_dim` values, row-major) multiplied by
    /// `scale`, as f16 when `f16` is set and as f32 otherwise. A scale of a
    /// power of two changes no bit of the weight.
    pub(crate) fn new(
        ctx: &WgpuContext,
        what: &str,
        data: &[f32],
        (out_dim, in_dim): (usize, usize),
        scale: f32,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        if out_dim == 0 || in_dim == 0 || data.len() != out_dim * in_dim {
            return Err(Qwen4Error(format!(
                "{what}: expected {out_dim} x {in_dim} = {} weights, got {}",
                out_dim * in_dim,
                data.len()
            )));
        }
        let scaled: Vec<f32> = data.iter().map(|v| v * scale).collect();
        let shape = [out_dim, in_dim];
        let weight = if f16 {
            UnifiedTensor::from_f32_as_f16(ctx, &scaled, &shape)
        } else {
            UnifiedTensor::new(ctx, &scaled, &shape)
        };
        Ok(Self {
            weight,
            out_dim,
            in_dim,
        })
    }

    /// Quantizes `data` (`out_dim * in_dim` values, row-major) times `scale`
    /// to 4 bits and keeps it so on the GPU: the weights
    /// the pack stores as f16, at a quarter of the bytes.
    pub(crate) fn new_q4(
        ctx: &WgpuContext,
        what: &str,
        data: &[f32],
        (out_dim, in_dim): (usize, usize),
        scale: f32,
    ) -> Result<Self, Qwen4Error> {
        if out_dim == 0 || in_dim == 0 || data.len() != out_dim * in_dim {
            return Err(Qwen4Error(format!(
                "{what}: expected {out_dim} x {in_dim} = {} weights, got {}",
                out_dim * in_dim,
                data.len()
            )));
        }
        let scaled: Vec<f32> = data.iter().map(|v| v * scale).collect();
        // The group of the pack writer: the largest of 64, 32, 16 that divides a row.
        let group = [64, 32, 16]
            .into_iter()
            .find(|g| in_dim.is_multiple_of(*g))
            .ok_or_else(|| Qwen4Error(format!("{what}: no q4 group divides {in_dim} columns")))?;
        let group = Q4Group::new(group).map_err(|e| Qwen4Error(format!("{what}: {e}")))?;
        let weight = UnifiedTensor::from_f32_transposed_as_q4(ctx, &scaled, out_dim, in_dim, group)
            .map_err(|e| Qwen4Error(format!("{what}: {e}")))?;
        Ok(Self {
            weight,
            out_dim,
            in_dim,
        })
    }

    /// Rows `first..first + count` of the matrix `name` of `source`: kept at
    /// 8 or 4 bits on the GPU when the source stores them so (half or a
    /// quarter of the f16 bytes, and the matmul decodes in registers), else
    /// read as f32 and uploaded as [`new`](Self::new) does.
    pub(crate) fn load_rows(
        ctx: &WgpuContext,
        source: &dyn Qwen4Source,
        name: &str,
        (first, count): (usize, usize),
        in_dim: usize,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        if let Some(q) = source.q8_rows(name, first, count)? {
            if q.rows != count || q.cols != in_dim {
                return Err(Qwen4Error(format!(
                    "{name}: expected {count} x {in_dim}, the sidecar holds {} x {}",
                    q.rows, q.cols
                )));
            }
            let weight = UnifiedTensor::from_q8_words(ctx, &q.words, [in_dim, count])
                .map_err(|e| Qwen4Error(format!("{name}: {e}")))?;
            return Ok(Self {
                weight,
                out_dim: count,
                in_dim,
            });
        }
        if let Some(q) = source.q4_rows(name, first, count)? {
            if q.rows != count || q.cols != in_dim {
                return Err(Qwen4Error(format!(
                    "{name}: expected {count} x {in_dim}, the pack holds {} x {}",
                    q.rows, q.cols
                )));
            }
            let group = Q4Group::new(q.group).map_err(|e| Qwen4Error(format!("{name}: {e}")))?;
            let weight = UnifiedTensor::from_q4_words(ctx, &q.words, [in_dim, count], group)
                .map_err(|e| Qwen4Error(format!("{name}: {e}")))?;
            return Ok(Self {
                weight,
                out_dim: count,
                in_dim,
            });
        }
        let data = source.rows(name, first, count)?;
        Self::new(ctx, name, &data, (count, in_dim), 1.0, f16)
    }

    /// The whole matrix `name` of `source` (`out_dim` rows), as
    /// [`load_rows`](Self::load_rows).
    pub(crate) fn load(
        ctx: &WgpuContext,
        source: &dyn Qwen4Source,
        name: &str,
        (out_dim, in_dim): (usize, usize),
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        Self::load_rows(ctx, source, name, (0, out_dim), in_dim, f16)
    }

    /// `x[1, in] @ W^T` as a new `[1, out]` tensor.
    pub(crate) fn forward(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
    ) -> UnifiedTensor {
        let out = UnifiedTensor::empty(ctx, &[1, self.out_dim]);
        debug_assert_eq!(x.shape.iter().product::<usize>(), self.in_dim);
        self.run(ctx, engine, x, &out);
        out
    }

    /// `x[rows, in] @ W^T` as a new `[rows, out]` tensor, for `x` of any
    /// shape that holds `rows * in` values.
    pub(crate) fn forward_rows(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
        rows: usize,
    ) -> UnifiedTensor {
        let out = UnifiedTensor::empty(ctx, &[rows, self.out_dim]);
        debug_assert_eq!(x.shape.iter().product::<usize>(), rows * self.in_dim);
        self.run(ctx, engine, &x.reshaped(&[rows, self.in_dim]), &out);
        out
    }

    /// The weight as it lies on the GPU.
    pub(crate) fn weight(&self) -> &UnifiedTensor {
        &self.weight
    }

    fn run(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        if self.weight.dtype == ferrotensor_backend::DType::Q4 {
            engine.matmul_q4b(ctx, x, &self.weight, out);
        } else if self.weight.dtype == ferrotensor_backend::DType::Q8 {
            engine.matmul_q8b(ctx, x, &self.weight, out);
        } else if self.weight.dtype == ferrotensor_backend::DType::FP16 {
            engine.matmul_bt_f16b(ctx, x, &self.weight, out);
        } else {
            engine.matmul_bt(ctx, x, &self.weight, out);
        }
    }
}

/// An f32 vector on the GPU as a `[1, n]` tensor.
pub(crate) fn vector(ctx: &WgpuContext, data: &[f32]) -> UnifiedTensor {
    UnifiedTensor::new(ctx, data, &[1, data.len()])
}

/// Checks that a weight slice has the length a layer needs.
pub(crate) fn expect_len(what: &str, data: &[f32], len: usize) -> Result<(), Qwen4Error> {
    if data.len() == len {
        Ok(())
    } else {
        Err(Qwen4Error(format!(
            "{what}: expected {len} values, got {}",
            data.len()
        )))
    }
}
