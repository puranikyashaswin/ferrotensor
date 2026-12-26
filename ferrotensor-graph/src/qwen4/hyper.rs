//! Hyper-connections of Qwen4: the mix that feeds a block and the combine that
//! writes its output back into the residual streams.

use super::{expect_len, vector, Proj, Qwen4Error};
use ferrotensor_backend::{
    ComputeEngine, HyperKeep, HyperPending, HyperWeights, UnifiedTensor, WgpuContext,
    HYPER_MIX_ROWS,
};

/// What the mix hands to the block: its input and, when the connection
/// combines, the per-stream coefficients of the later [`combine`](HyperConnection::combine).
pub struct HyperMixed {
    /// The `[1, hidden]` input of the block.
    pub block_input: UnifiedTensor,
    coef: Option<UnifiedTensor>,
}

/// The factor of the combine: `streams[g] += 2 * coef[g] * block`.
pub(crate) const COMBINE_SCALE: f32 = 2.0;

/// The residual streams of a decode step with the combine that has not run
/// yet: the kernels of the next connection do it on their way.
pub(crate) struct Streams {
    x: UnifiedTensor,
    /// The output of the last block and its coefficients.
    waiting: Option<(UnifiedTensor, UnifiedTensor)>,
}

impl Streams {
    pub(crate) fn new(x: UnifiedTensor) -> Self {
        Self { x, waiting: None }
    }

    /// The streams without the combine that waits. What a kernel adds to them
    /// is in the result of that combine too.
    pub(crate) fn unsettled(&self) -> &UnifiedTensor {
        &self.x
    }

    /// The streams with every combine done.
    pub(crate) fn settled(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
    ) -> Result<&UnifiedTensor, Qwen4Error> {
        if let Some((block, coef)) = self.waiting.take() {
            let out = UnifiedTensor::empty(ctx, &self.x.shape);
            let count = |t: &UnifiedTensor| t.shape.iter().product::<usize>();
            let rows = count(&coef) * count(&block) / count(&self.x);
            let sizes = (count(&block) / rows, count(&coef) / rows);
            engine.hc_combine(ctx, (&self.x, &block, &coef), &out, sizes, COMBINE_SCALE)?;
            self.x = out;
        }
        Ok(&self.x)
    }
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
        if let Some(weights) = self.fused(ctx, engine, rows) {
            let out = engine.hyper_mix(ctx, &weights, streams_in, None)?;
            return Ok(HyperMixed {
                block_input: out.block_input,
                coef: out.coef,
            });
        }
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

    /// [`mix`](Self::mix) run once per row, each row as the one-row call a
    /// decode step makes, so that every row has the bits of a step. The
    /// result is the same shape as that of `mix` on all the rows.
    ///
    /// # Errors
    /// As [`mix`](Self::mix).
    pub fn mix_each(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        streams_in: &UnifiedTensor,
    ) -> Result<HyperMixed, Qwen4Error> {
        let total = self.hidden * self.streams;
        let rows = streams_in.shape.iter().product::<usize>() / total;
        // The fused kernels give a row the bits of a one-row call anyway.
        if rows <= 1 || self.fused(ctx, engine, rows).is_some() {
            return self.mix(ctx, engine, streams_in);
        }
        let block_input = UnifiedTensor::empty(ctx, &[rows, self.hidden]);
        let coef = self
            .inject
            .as_ref()
            .map(|_| UnifiedTensor::empty(ctx, &[rows, self.streams]));
        for r in 0..rows {
            let row = UnifiedTensor::empty(ctx, &[1, total]);
            engine.copy_from_flat(ctx, streams_in, r * total, &row);
            let one = self.mix(ctx, engine, &row)?;
            engine.copy_into_flat(ctx, &one.block_input, &block_input, r * self.hidden);
            if let (Some(all), Some(part)) = (&coef, &one.coef) {
                engine.copy_into_flat(ctx, part, all, r * self.streams);
            }
        }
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
            COMBINE_SCALE,
        )?;
        Ok(out)
    }

    /// The weights for the fused kernels, when they run this connection for
    /// `rows` tokens on this device.
    fn fused(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        rows: usize,
    ) -> Option<HyperWeights<'_>> {
        let weights = HyperWeights {
            norm: &self.norm,
            down: self.down.weight(),
            up: self.up.weight(),
            inject: self.inject.as_ref().map(Proj::weight),
            eps: self.eps,
        };
        ((1..=HYPER_MIX_ROWS).contains(&rows)
            && (self.hidden, self.streams) == (2048, 4)
            && engine.hyper_mix_routes(ctx, &weights))
        .then_some(weights)
    }

    /// How many residual streams it mixes.
    pub(crate) fn streams(&self) -> usize {
        self.streams
    }

    /// Bytes of the connection's weights on the device.
    pub(crate) fn weight_bytes(&self) -> u64 {
        let mut total = self.norm.size_in_bytes()
            + self.down.weight().size_in_bytes()
            + self.up.weight().size_in_bytes();
        if let Some(inject) = &self.inject {
            total += inject.weight().size_in_bytes();
        }
        total
    }

    /// [`mix`](Self::mix) on the streams of a step, one row per token, together
    /// with the combine that waits in them. The bits of a row are those of the
    /// combine followed by the mix for that token alone.
    pub(crate) fn mix_streams(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        streams: &mut Streams,
    ) -> Result<HyperMixed, Qwen4Error> {
        self.mix_streams_keeping(ctx, engine, streams, None)
    }

    /// [`mix_streams`](Self::mix_streams), with the block inputs and the
    /// coefficients also written into rows of `keep`.
    pub(crate) fn mix_streams_keeping(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        streams: &mut Streams,
        keep: Option<HyperKeep<'_>>,
    ) -> Result<HyperMixed, Qwen4Error> {
        let rows = streams.x.shape.iter().product::<usize>() / (self.hidden * self.streams);
        let Some(weights) = self.fused(ctx, engine, rows) else {
            let x = streams.settled(ctx, engine)?;
            let mixed = self.mix_each(ctx, engine, x)?;
            if let Some(keep) = keep {
                let coef = mixed.coef.as_ref().ok_or_else(|| {
                    Qwen4Error("a connection without a combine has no coefficients".to_string())
                })?;
                let (x, first) = (&mixed.block_input, keep.first_row);
                engine.copy_into_flat(ctx, x, keep.block_input, first * self.hidden);
                engine.copy_into_flat(ctx, coef, keep.coef, first * self.streams);
            }
            return Ok(mixed);
        };
        let waiting = streams.waiting.take();
        let pending = waiting.as_ref().map(|(block, coef)| HyperPending {
            block,
            coef,
            scale: COMBINE_SCALE,
        });
        let out = engine.hyper_mix_keeping(ctx, &weights, &streams.x, pending.as_ref(), keep)?;
        if let Some(x) = out.streams {
            streams.x = x;
        }
        Ok(HyperMixed {
            block_input: out.block_input,
            coef: out.coef,
        })
    }

    /// [`combine`](Self::combine) on the streams of a step: it waits for the
    /// next [`mix_streams`](Self::mix_streams) or for
    /// [`settled`](Streams::settled).
    pub(crate) fn combine_streams(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        streams: &mut Streams,
        block_out: &UnifiedTensor,
        mixed: &HyperMixed,
    ) -> Result<(), Qwen4Error> {
        let coef = mixed.coef.as_ref().ok_or_else(|| {
            Qwen4Error("combine: this hyper-connection has no block_inject_weight".to_string())
        })?;
        streams.settled(ctx, engine)?;
        streams.waiting = Some((block_out.clone(), coef.clone()));
        Ok(())
    }
}
