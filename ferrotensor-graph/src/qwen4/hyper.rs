//! Hyper-connections of Qwen4: the mix that feeds a block and the combine that
//! writes its output back into the residual streams.

use super::{expect_len, vector, Proj, Qwen4Error};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};

/// What the mix hands to the block: its input and, when the connection
/// combines, the per-stream coefficients of the later [`combine`](HyperConnection::combine).
pub struct HyperMixed {
    /// The `[1, hidden]` input of the block.
    pub block_input: UnifiedTensor,
    coef: Option<UnifiedTensor>,
}

/// One hyper-connection (`Qwen4MoeTextGatedResidual`) over `streams` residual
/// streams of `hidden` values each, kept as one `[1, streams * hidden]` row.
pub struct HyperConnection {
    hidden: usize,
    streams: usize,
    eps: f32,
    norm: UnifiedTensor,
    down: Proj,
    up: Proj,
    inject: Option<Proj>,
}

impl HyperConnection {
    /// Uploads the weights in the checkpoint's layout:
    /// `hc_norm` is `[streams * hidden]`, `down` is `[lowrank, streams * hidden]`,
    /// `up` is `[streams * hidden, lowrank]` and `inject`, `[streams, streams * hidden]`,
    /// is absent for the final mixer that has no combine.
    ///
    /// The model divides the outputs of `down` and `inject` by the stream
    /// count; the weights here carry that factor, which is exact for a power
    /// of two such as 4.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when a weight has the wrong length.
    ///
    /// `(f16, q4)`: `down` and `up` go to the GPU as 4-bit values (the
    /// quantizer of a pack, group 64) when `q4` is set, else as f16 or f32;
    /// `inject` and the norm stay as they are.
    #[expect(
        clippy::too_many_arguments,
        reason = "the four weight tensors and the three sizes are all independent inputs"
    )]
    pub fn new(
        ctx: &WgpuContext,
        (hidden, streams, lowrank): (usize, usize, usize),
        eps: f32,
        norm: &[f32],
        down: &[f32],
        up: &[f32],
        inject: Option<&[f32]>,
        (f16, q4): (bool, bool),
    ) -> Result<Self, Qwen4Error> {
        let total = hidden * streams;
        expect_len("hc_norm", norm, total)?;
        let inv = 1.0 / streams as f32;
        Ok(Self {
            hidden,
            streams,
            eps,
            norm: vector(ctx, norm),
            down: if q4 {
                Proj::new_q4(ctx, "input_mix_weight_down", down, (lowrank, total), inv)?
            } else {
                Proj::new(
                    ctx,
                    "input_mix_weight_down",
                    down,
                    (lowrank, total),
                    inv,
                    f16,
                )?
            },
            up: if q4 {
                Proj::new_q4(ctx, "input_mix_weight_up", up, (total, lowrank), 1.0)?
            } else {
                Proj::new(ctx, "input_mix_weight_up", up, (total, lowrank), 1.0, f16)?
            },
            inject: inject
                .map(|w| Proj::new(ctx, "block_inject_weight", w, (streams, total), inv, f16))
                .transpose()?,
        })
    }

    /// The block input `mean over g of sigmoid(up(silu(down(n)))) * n`, where
    /// `n` is the grouped RMSNorm of `streams_in` (`[rows, streams * hidden]`,
    /// one row per token).
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when a kernel refuses its sizes.
    pub fn mix(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        streams_in: &UnifiedTensor,
    ) -> Result<HyperMixed, Qwen4Error> {
        let total = self.hidden * self.streams;
        let rows = streams_in.shape.iter().product::<usize>() / total;
        let normed = UnifiedTensor::empty(ctx, &[rows, total]);
        engine.group_rms_norm(
            ctx,
            streams_in,
            &self.norm,
            &normed,
            (self.hidden, self.streams),
            self.eps,
        )?;
        let low = self.down.forward_rows(ctx, engine, &normed, rows);
        let low_act = UnifiedTensor::empty(ctx, &low.shape);
        engine.silu(ctx, &low, &low_act);
        let up = self.up.forward_rows(ctx, engine, &low_act, rows);
        let weights = UnifiedTensor::empty(ctx, &[rows, total]);
        engine.sigmoid(ctx, &up, &weights);
        let block_input = UnifiedTensor::empty(ctx, &[rows, self.hidden]);
        engine.hc_mix(
            ctx,
            &weights,
            &normed,
            &block_input,
            (self.hidden, self.streams),
        )?;
        let coef = match &self.inject {
            Some(inject) => {
                let raw = inject.forward_rows(ctx, engine, &normed, rows);
                let gate = UnifiedTensor::empty(ctx, &[rows, self.streams]);
                engine.sigmoid(ctx, &raw, &gate);
                Some(gate)
            }
            None => None,
        };
        Ok(HyperMixed { block_input, coef })
    }

    /// The new streams `streams_in[g] + 2 * sigmoid(inject(n))[g] * block_out`
    /// for the block output `block_out` (`[rows, hidden]`).
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when this connection has no combine (it is the
    /// final mixer) or a kernel refuses its sizes.
    pub fn combine(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        streams_in: &UnifiedTensor,
        block_out: &UnifiedTensor,
        mixed: &HyperMixed,
    ) -> Result<UnifiedTensor, Qwen4Error> {
        let coef = mixed.coef.as_ref().ok_or_else(|| {
            Qwen4Error("combine: this hyper-connection has no block_inject_weight".to_string())
        })?;
        let out = UnifiedTensor::empty(ctx, &streams_in.shape);
        engine.hc_combine(
            ctx,
            (streams_in, block_out, coef),
            &out,
            (self.hidden, self.streams),
            2.0,
        )?;
        Ok(out)
    }
}
