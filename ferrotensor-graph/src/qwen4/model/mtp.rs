//! The multi-token-prediction head of Qwen4: one more attention layer with a
//! mixture of experts that reads the final streams of position `t` and the
//! token at `t + 1`, and guesses the token at `t + 2` with the head of the
//! model. Its weights are the `mtp.*` tensors of the pack.

use super::{
    attention_block, load_hc, shared_q4_entry, vector, AttnLayer, ExpertEncoding, ExpertSlots,
    HyperConnection, MoeBlock, MoeLayer, Proj, Qwen4AttnShape, Qwen4Config, Qwen4Error, Qwen4Model,
    Qwen4Source, SlotTable,
};
use ferrotensor_backend::{ComputeEngine, UnifiedTensor, WgpuContext};
use std::sync::Arc;

/// The fused expert matrices of the head: `[experts * 2 * inter, hidden]` with
/// the gate rows of an expert first, and `[experts * hidden, inter]`.
const GATE_UP: &str = "mtp.layers.0.mlp.experts.gate_up_proj";
const DOWN: &str = "mtp.layers.0.mlp.experts.down_proj";
const LAYER: &str = "mtp.layers.0";

/// The weights and the KV cache of the head.
pub(super) struct MtpHead {
    embed_norm: UnifiedTensor,
    hidden_norm: UnifiedTensor,
    fc_embedding: Proj,
    fc_hidden: Proj,
    attn_hc: HyperConnection,
    mlp_hc: HyperConnection,
    attn: AttnLayer,
    moe: MoeLayer,
    mixer_hc: HyperConnection,
    /// `[1, streams]` ones: the coefficients that make a combine a plain add.
    ones: UnifiedTensor,
}

/// The row ranges `(first row, count)` of expert `expert` in the gate-up
/// matrix (gate, then up) and in the down matrix: the experts are stacked
/// along the rows of the two fused matrices.
fn expert_rows(expert: usize, hidden: usize, inter: usize) -> [(usize, usize); 3] {
    [
        (expert * 2 * inter, inter),
        (expert * 2 * inter + inter, inter),
        (expert * hidden, hidden),
    ]
}

/// The q4 entry of expert `expert` of the head, laid out as a routed expert
/// of the pack, from row ranges of the two fused matrices.
fn expert_entry(
    source: &dyn Qwen4Source,
    config: &Qwen4Config,
    expert: usize,
) -> Result<Vec<u8>, Qwen4Error> {
    let (hidden, inter) = (config.hidden, config.moe_inter);
    let rows = |name: &str, (first, count): (usize, usize)| {
        source
            .q4_rows(name, first, count)?
            .ok_or_else(|| Qwen4Error(format!("{name} is not stored at 4 bits in this pack")))
    };
    let [gate, up, down] = expert_rows(expert, hidden, inter);
    let mats = [rows(GATE_UP, gate)?, rows(GATE_UP, up)?, rows(DOWN, down)?];
    shared_q4_entry(&mats, hidden, inter, LAYER)?.ok_or_else(|| {
        Qwen4Error("the experts of the draft head do not fit a q4 slot of this model".to_string())
    })
}

impl MtpHead {
    /// Loads the head from `source` with `slots` expert slots.
    fn load(
        ctx: &WgpuContext,
        source: &Arc<dyn Qwen4Source>,
        config: &Qwen4Config,
        (positions, slots): (usize, usize),
        (f16, q4_hyper): (bool, bool),
    ) -> Result<Self, Qwen4Error> {
        let (hidden, streams) = (config.hidden, config.hc_streams);
        let src = source.as_ref();
        let vec = |name: &str, len: usize| -> Result<UnifiedTensor, Qwen4Error> {
            let w = src.tensor(name)?;
            crate::qwen4::expect_len(name, &w, len)?;
            Ok(vector(ctx, &w))
        };
        // The group of the experts comes from the first row range.
        let probe = src
            .q4_rows(GATE_UP, 0, config.moe_inter)?
            .ok_or_else(|| Qwen4Error(format!("{GATE_UP} is not stored at 4 bits in this pack")))?;
        let group = u32::try_from(probe.group)
            .map_err(|_| Qwen4Error(format!("q4 group {} is too large", probe.group)))?;
        let experts = ExpertSlots::with_encoding(
            ctx,
            slots,
            hidden,
            config.moe_inter,
            ExpertEncoding::Q4 { group },
        )
        .map_err(Qwen4Error)?;
        let router = src.tensor(&format!("{LAYER}.mlp.gate.weight"))?;
        crate::qwen4::expect_len("mtp router", &router, config.experts * hidden)?;
        let shared_gate = src.tensor(&format!("{LAYER}.mlp.shared_expert_gate.weight"))?;
        crate::qwen4::expect_len("mtp shared_expert_gate", &shared_gate, hidden)?;
        let hc = |name: &str, inject: bool| {
            load_hc(
                ctx,
                src,
                config,
                &format!("mtp.{name}"),
                inject,
                (f16, q4_hyper),
            )
        };
        Ok(Self {
            embed_norm: vec("mtp.pre_fc_norm_embedding.weight", hidden)?,
            hidden_norm: vec("mtp.pre_fc_norm_hidden.weight", streams * hidden)?,
            fc_embedding: Proj::load(ctx, src, "mtp.fc_embedding.weight", (hidden, hidden), f16)?,
            fc_hidden: Proj::load(ctx, src, "mtp.fc_hidden.weight", (hidden, hidden), f16)?,
            attn_hc: hc("layers.0.attn_hyper_connection", true)?,
            mlp_hc: hc("layers.0.mlp_hyper_connection", true)?,
            attn: AttnLayer::load(ctx, src, config, LAYER, positions, f16)?,
            moe: MoeLayer {
                router: UnifiedTensor::from_f32_as_f16(ctx, &router, &[config.experts, hidden]),
                experts,
                shared: Qwen4Model::build_shared(ctx, config, src, LAYER)?,
                shared_gate: UnifiedTensor::new(ctx, &shared_gate, &[hidden]),
                table: SlotTable::new(slots),
            },
            mixer_hc: hc("hyper_connection_mixer", false)?,
            ones: vector(ctx, &vec![1.0; streams]),
        })
    }

    /// Runs the head for position `pos`: `token` is the token at `pos + 1` and
    /// `streams_in` the final streams of `pos` before the main mixer. Returns
    /// the `[1, hidden]` input of the head, or `None` when `full` is false,
    /// which only writes the key and value of `pos` (all a later position
    /// needs of a prompt token).
    #[expect(
        clippy::too_many_arguments,
        reason = "the context, the engine, the source, the shape and the three inputs of one step"
    )]
    fn forward(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        source: &dyn Qwen4Source,
        config: &Qwen4Config,
        streams_in: &UnifiedTensor,
        token: u32,
        pos: usize,
        full: bool,
    ) -> Result<Option<UnifiedTensor>, Qwen4Error> {
        let (hidden, streams, eps) = (config.hidden, config.hc_streams, config.eps);
        let total = hidden * streams;
        let embedding = source.rows("model.embed_tokens.weight", token as usize, 1)?;
        let e_in = vector(ctx, &embedding);
        let e_norm = UnifiedTensor::empty(ctx, &[1, hidden]);
        engine.group_rms_norm(ctx, &e_in, &self.embed_norm, &e_norm, (hidden, 1), eps)?;
        let e = self.fc_embedding.forward(ctx, engine, &e_norm);
        // One norm over all the values of the streams, then the same matrix on
        // each stream.
        let n = UnifiedTensor::empty(ctx, &[1, total]);
        engine.group_rms_norm(ctx, streams_in, &self.hidden_norm, &n, (total, 1), eps)?;
        let f = self.fc_hidden.forward_rows(ctx, engine, &n, streams);
        let x0 = UnifiedTensor::empty(ctx, &[1, total]);
        engine.hc_combine(
            ctx,
            (&f.reshaped(&[1, total]), &e, &self.ones),
            &x0,
            (hidden, streams),
            1.0,
        )?;

        let shape = Qwen4AttnShape {
            heads: config.heads,
            kv_heads: config.kv_heads,
            head_dim: config.head_dim,
            rot_dim: config.rot_dim,
        };
        let mixed = self.attn_hc.mix(ctx, engine, &x0)?;
        let out = attention_block(
            ctx,
            engine,
            &self.attn,
            config,
            shape,
            &mixed.block_input,
            pos,
        )?;
        if !full {
            return Ok(None);
        }
        let block = self.attn.o.forward(ctx, engine, &out);
        let x1 = self.attn_hc.combine(ctx, engine, &x0, &block, &mixed)?;

        let mixed = self.mlp_hc.mix(ctx, engine, &x1)?;
        let moe_out = UnifiedTensor::empty(ctx, &[1, hidden]);
        {
            let moe = &mut self.moe;
            let block = MoeBlock {
                router: &moe.router,
                experts: &moe.experts,
                shared: &moe.shared,
                shared_gate: &moe.shared_gate,
                top_k: config.top_k,
                norm_topk_prob: config.norm_topk_prob,
                skip_beta: 0.0,
            };
            let table = &mut moe.table;
            let slots = &moe.experts;
            engine
                .moe_block_forward(ctx, &block, &mixed.block_input, &moe_out, &mut |picks| {
                    let (placed, loads) = table.place(picks).map_err(|e| e.0)?;
                    for (slot, expert) in loads {
                        let entry =
                            expert_entry(source, config, expert as usize).map_err(|e| e.0)?;
                        slots.write_slot_bytes(ctx, slot, &entry)?;
                    }
                    Ok(placed)
                })
                .map_err(Qwen4Error)?;
        }
        let x2 = self.mlp_hc.combine(ctx, engine, &x1, &moe_out, &mixed)?;
        Ok(Some(self.mixer_hc.mix(ctx, engine, &x2)?.block_input))
    }
}

impl Qwen4Model {
    /// Loads the draft head with `slots` expert slots and starts keeping the
    /// final streams of every step for it. Call before the first step.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the source has no 4-bit `mtp.*` tensors
    /// or one of them is the wrong size.
    pub fn enable_mtp(
        &mut self,
        ctx: &WgpuContext,
        slots: usize,
        q4_hyper: bool,
    ) -> Result<(), Qwen4Error> {
        if self.config.mtp_layers != 1 {
            return Err(Qwen4Error(format!(
                "the model has {} draft layers, not 1",
                self.config.mtp_layers
            )));
        }
        let slots = slots.clamp(self.config.top_k, self.config.experts);
        self.mtp = Some(MtpHead::load(
            ctx,
            &self.source,
            &self.config,
            (self.positions, slots),
            (self.f16_weights, q4_hyper),
        )?);
        Ok(())
    }

    /// Runs the head on the streams of the last step (position `position() - 1`)
    /// and `token`, the token that follows it. With `draft` it returns the
    /// head's guess for the token after `token`; without, it only fills the
    /// head's KV cache, which each position of the sequence needs once.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when the head is not enabled, no step has run,
    /// or a kernel or a weight read fails.
    pub fn mtp_next(
        &mut self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        token: u32,
        draft: bool,
    ) -> Result<Option<u32>, Qwen4Error> {
        let (Some(head), Some(streams)) = (self.mtp.as_mut(), self.last_streams.as_ref()) else {
            return Err(Qwen4Error(
                "the draft head is not enabled or no token has run".to_string(),
            ));
        };
        let pos = self.pos.saturating_sub(1);
        let input = head.forward(
            ctx,
            engine,
            self.source.as_ref(),
            &self.config,
            streams,
            token,
            pos,
            draft,
        )?;
        let Some(input) = input else {
            return Ok(None);
        };
        let mut best = (0u32, f32::NEG_INFINITY);
        let mut base = 0u32;
        for (proj, count) in &self.head {
            let part = proj.forward(ctx, engine, &input);
            let values =
                pollster::block_on(part.to_vec(ctx)).map_err(|e| Qwen4Error(e.to_string()))?;
            for (i, &v) in values.iter().enumerate() {
                if v > best.1 {
                    best = (base + u32::try_from(i).unwrap_or(u32::MAX), v);
                }
            }
            base += u32::try_from(*count).unwrap_or(u32::MAX);
        }
        Ok(Some(best.0))
    }
}

#[cfg(test)]
mod tests {
    use super::expert_rows;

    #[test]
    fn expert_rows_tile_the_fused_matrices_without_gaps() {
        // The pack stores gate_up as [256, 1024, 2048] and down as
        // [256, 2048, 512]: 2 * 512 rows and 2048 rows for each expert.
        let (hidden, inter, experts) = (2048, 512, 256);
        let mut gate_up_end = 0;
        let mut down_end = 0;
        for e in 0..experts {
            let [gate, up, down] = expert_rows(e, hidden, inter);
            assert_eq!(gate, (gate_up_end, inter));
            assert_eq!(up, (gate_up_end + inter, inter));
            assert_eq!(down, (down_end, hidden));
            gate_up_end += 2 * inter;
            down_end += hidden;
        }
        assert_eq!(gate_up_end, experts * 1024);
        assert_eq!(down_end, experts * 2048);
    }
}
