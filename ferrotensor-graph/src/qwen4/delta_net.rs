//! The Gated DeltaNet layer of Qwen4, one token at a time.

use super::{expect_len, vector, Proj, Qwen4Error, Qwen4Source};
use ferrotensor_backend::{
    ComputeEngine, DeltaCore, DeltaDims, DeltaList, GateAct, UnifiedTensor, WgpuContext,
};

/// The sizes of a Gated DeltaNet layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatedDeltaNetConfig {
    /// Width of the residual stream the layer reads and writes.
    pub hidden: usize,
    /// Heads of q and k.
    pub key_heads: usize,
    /// Heads of v; a multiple of `key_heads`.
    pub value_heads: usize,
    /// Width of one q or k head.
    pub key_dim: usize,
    /// Width of one v head.
    pub value_dim: usize,
    /// Taps of the causal convolution (`linear_conv_kernel_dim`).
    pub conv_taps: usize,
    /// Epsilon of the gated RMSNorm (`rms_norm_eps`).
    pub eps: f32,
}

/// Epsilon of the l2 norm of q and k.
const QK_EPS: f32 = 1e-6;

/// The most tokens of a call that run one by one through the fused kernel.
/// More of them (the chunks of a prompt) take the kernel for many rows.
const FUSED_ROWS: usize = 8;

impl GatedDeltaNetConfig {
    fn dims(&self) -> DeltaDims {
        DeltaDims {
            key_heads: self.key_heads,
            value_heads: self.value_heads,
            key_dim: self.key_dim,
            value_dim: self.value_dim,
        }
    }

    fn conv_channels(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }
}

/// Host copies of a layer's weights in the checkpoint's layout, as f32.
#[derive(Debug, Clone, Copy)]
pub struct GatedDeltaNetWeights<'a> {
    /// `in_proj_qkv.weight`, `[conv_channels, hidden]`.
    pub in_proj_qkv: &'a [f32],
    /// `in_proj_z.weight`, `[value_heads * value_dim, hidden]`.
    pub in_proj_z: &'a [f32],
    /// `in_proj_b.weight`, `[value_heads, hidden]`.
    pub in_proj_b: &'a [f32],
    /// `in_proj_a.weight`, `[value_heads, hidden]`.
    pub in_proj_a: &'a [f32],
    /// `conv1d.weight`, `[conv_channels, 1, conv_taps]`.
    pub conv1d: &'a [f32],
    /// `A_log`, `[value_heads]`.
    pub a_log: &'a [f32],
    /// `dt_bias`, `[value_heads]`.
    pub dt_bias: &'a [f32],
    /// `norm.weight`, `[value_dim]`, used as it is (no `1 +`).
    pub norm: &'a [f32],
    /// `out_proj.weight`, `[hidden, value_heads * value_dim]`.
    pub out_proj: &'a [f32],
}

/// The five projections of a layer, on the GPU.
struct DeltaProjs {
    qkv: Proj,
    z: Proj,
    b: Proj,
    a: Proj,
    out: Proj,
}

/// A Gated DeltaNet layer with its state: the last `conv_taps - 1` inputs of
/// the convolution and, per value head, a `[key_dim, value_dim]` f32 matrix.
pub struct GatedDeltaNet {
    config: GatedDeltaNetConfig,
    in_qkv: Proj,
    in_z: Proj,
    in_b: Proj,
    in_a: Proj,
    out_proj: Proj,
    conv_weight: UnifiedTensor,
    a_log: UnifiedTensor,
    dt_bias: UnifiedTensor,
    norm: UnifiedTensor,
    conv_state: UnifiedTensor,
    recurrent_state: UnifiedTensor,
    /// The updates that are not in `recurrent_state` yet, for a layer that the
    /// fused kernel can run.
    updates: Option<DeltaList>,
}

impl GatedDeltaNet {
    /// Uploads the weights and zeroes the state. Projections are stored as f16
    /// when `f16` is set; the convolution, the decay constants and the norm
    /// stay f32.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when a weight has the wrong length or the
    /// sizes do not fit together.
    pub fn new(
        ctx: &WgpuContext,
        config: GatedDeltaNetConfig,
        weights: GatedDeltaNetWeights<'_>,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        let GatedDeltaNetConfig { hidden, .. } = config;
        let channels = config.conv_channels();
        let value_total = config.value_heads * config.value_dim;
        let proj = |what, data, dims| Proj::new(ctx, what, data, dims, 1.0, f16);
        let projs = DeltaProjs {
            qkv: proj("in_proj_qkv", weights.in_proj_qkv, (channels, hidden))?,
            z: proj("in_proj_z", weights.in_proj_z, (value_total, hidden))?,
            b: proj("in_proj_b", weights.in_proj_b, (config.value_heads, hidden))?,
            a: proj("in_proj_a", weights.in_proj_a, (config.value_heads, hidden))?,
            out: proj("out_proj", weights.out_proj, (hidden, value_total))?,
        };
        Self::assemble(ctx, config, weights, projs)
    }

    /// As [`new`](Self::new) for the layer whose tensors are
    /// `{prefix}.in_proj_qkv.weight` and so on in `source`: a projection that
    /// the source stores at 4 bits stays at 4 bits on the GPU.
    ///
    /// # Errors
    /// As [`new`](Self::new), or when the source cannot read a tensor.
    pub(crate) fn from_source(
        ctx: &WgpuContext,
        config: GatedDeltaNetConfig,
        source: &dyn Qwen4Source,
        prefix: &str,
        f16: bool,
    ) -> Result<Self, Qwen4Error> {
        let GatedDeltaNetConfig { hidden, .. } = config;
        let channels = config.conv_channels();
        let value_total = config.value_heads * config.value_dim;
        let name = |n: &str| format!("{prefix}.{n}");
        let load = |n: &str, dims| Proj::load(ctx, source, &name(n), dims, f16);
        let projs = DeltaProjs {
            qkv: load("in_proj_qkv.weight", (channels, hidden))?,
            z: load("in_proj_z.weight", (value_total, hidden))?,
            b: load("in_proj_b.weight", (config.value_heads, hidden))?,
            a: load("in_proj_a.weight", (config.value_heads, hidden))?,
            out: load("out_proj.weight", (hidden, value_total))?,
        };
        let (conv1d, a_log, dt_bias, norm) = (
            source.tensor(&name("conv1d.weight"))?,
            source.tensor(&name("A_log"))?,
            source.tensor(&name("dt_bias"))?,
            source.tensor(&name("norm.weight"))?,
        );
        let weights = GatedDeltaNetWeights {
            in_proj_qkv: &[],
            in_proj_z: &[],
            in_proj_b: &[],
            in_proj_a: &[],
            conv1d: &conv1d,
            a_log: &a_log,
            dt_bias: &dt_bias,
            norm: &norm,
            out_proj: &[],
        };
        Self::assemble(ctx, config, weights, projs)
    }

    /// Checks the sizes and the small weights, and builds the layer around
    /// projections that are already on the GPU. The projection fields of
    /// `weights` are not read.
    fn assemble(
        ctx: &WgpuContext,
        config: GatedDeltaNetConfig,
        weights: GatedDeltaNetWeights<'_>,
        projs: DeltaProjs,
    ) -> Result<Self, Qwen4Error> {
        let GatedDeltaNetConfig {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            conv_taps,
            ..
        } = config;
        if key_heads == 0 || value_heads % key_heads != 0 || conv_taps < 2 {
            return Err(Qwen4Error(format!(
                "gated delta net: {value_heads} value heads over {key_heads} key heads with \
                 {conv_taps} taps does not work"
            )));
        }
        let channels = config.conv_channels();
        expect_len("conv1d", weights.conv1d, channels * conv_taps)?;
        expect_len("A_log", weights.a_log, value_heads)?;
        expect_len("dt_bias", weights.dt_bias, value_heads)?;
        expect_len("norm", weights.norm, value_dim)?;
        let updates =
            DeltaList::for_layer(ctx, config.dims(), (projs.a.weight(), projs.b.weight()));
        Ok(Self {
            config,
            updates,
            in_qkv: projs.qkv,
            in_z: projs.z,
            in_b: projs.b,
            in_a: projs.a,
            out_proj: projs.out,
            conv_weight: UnifiedTensor::new(ctx, weights.conv1d, &[channels, conv_taps]),
            a_log: vector(ctx, weights.a_log),
            dt_bias: vector(ctx, weights.dt_bias),
            norm: vector(ctx, weights.norm),
            conv_state: UnifiedTensor::zeros(ctx, &[conv_taps - 1, channels]),
            recurrent_state: UnifiedTensor::zeros(ctx, &[value_heads, key_dim, value_dim]),
        })
    }

    /// The two tensors that carry the sequence from one token to the next: the
    /// convolution inputs and the recurrent matrices. With
    /// [`updates`](Self::updates) they are the whole state.
    pub(crate) fn state_tensors(&self) -> [&UnifiedTensor; 2] {
        [&self.conv_state, &self.recurrent_state]
    }

    /// The updates that wait beside the recurrent matrices.
    pub(crate) fn updates(&self) -> Option<&DeltaList> {
        self.updates.as_ref()
    }

    /// Clears the state, as for the first token of a new sequence.
    pub fn reset(&self, ctx: &WgpuContext) {
        let zeros = |t: &UnifiedTensor| {
            let bytes = vec![0u8; t.shape.iter().product::<usize>() * 4];
            t.write_data(ctx, &bytes);
        };
        zeros(&self.conv_state);
        zeros(&self.recurrent_state);
        if let Some(list) = &self.updates {
            list.clear();
        }
    }

    /// Runs the tokens of `x` in order: `x` is the `[rows, hidden]` input of
    /// the layer (after the hyper-connection mix), one row per token, and the
    /// result is its `[rows, hidden]` output.
    ///
    /// # Errors
    /// Returns a [`Qwen4Error`] when a kernel refuses its sizes or the device
    /// cannot build it.
    pub fn step(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
    ) -> Result<UnifiedTensor, Qwen4Error> {
        Ok(self.step_with_inputs(ctx, engine, x)?.0)
    }

    /// [`step`](Self::step), and beside its output the `[rows, channels]`
    /// inputs of the convolution, the rows that its state takes in.
    pub(crate) fn step_with_inputs(
        &self,
        ctx: &WgpuContext,
        engine: &ComputeEngine,
        x: &UnifiedTensor,
    ) -> Result<(UnifiedTensor, UnifiedTensor), Qwen4Error> {
        let GatedDeltaNetConfig {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            conv_taps,
            eps,
            ..
        } = self.config;
        let value_total = value_heads * value_dim;
        let rows = x.shape.iter().product::<usize>() / self.config.hidden;

        let mixed = self.in_qkv.forward_rows(ctx, engine, x, rows);
        let z = self.in_z.forward_rows(ctx, engine, x, rows);

        // q and k land in one tensor of 2 * key_heads rows a token, so one
        // normalisation covers both.
        let qk = UnifiedTensor::empty(ctx, &[rows * 2 * key_heads, key_dim]);
        let v = UnifiedTensor::empty(ctx, &[rows, value_total]);
        engine.conv_step_split(
            ctx,
            &mixed,
            &self.conv_state,
            &self.conv_weight,
            (&qk, &v),
            (conv_taps, 1),
        )?;
        let q_scale = 1.0 / (key_dim as f32).sqrt();
        let gated = UnifiedTensor::empty(ctx, &[rows, value_total]);
        let list = self
            .updates
            .as_ref()
            .filter(|_| engine.delta_core_builds(ctx));
        if let Some(list) = list.filter(|_| rows <= FUSED_ROWS) {
            let input = DeltaCore {
                qk: &qk,
                v: &v,
                z: &z,
                x,
                proj_ab: (self.in_a.weight(), self.in_b.weight()),
                decay: (&self.a_log, &self.dt_bias),
                norm: &self.norm,
                eps: (QK_EPS, eps),
            };
            // One call a token, so that a row has the bits of a step.
            for r in 0..rows {
                let state = (&self.recurrent_state, list);
                engine.delta_core(ctx, &input, state, &gated, q_scale, r..r + 1)?;
            }
            let out = self.out_proj.forward_rows(ctx, engine, &gated, rows);
            return Ok((out, mixed));
        }
        if let Some(list) = list {
            engine.delta_fold(ctx, &self.recurrent_state, list)?;
        }
        let b = self.in_b.forward_rows(ctx, engine, x, rows);
        let a = self.in_a.forward_rows(ctx, engine, x, rows);
        let qk_unit = UnifiedTensor::empty(ctx, &[rows * 2 * key_heads, key_dim]);
        engine.l2_norm(ctx, &qk, &qk_unit, QK_EPS);

        let beta = UnifiedTensor::empty(ctx, &[rows, value_heads]);
        engine.sigmoid(ctx, &b, &beta);
        let decay = UnifiedTensor::empty(ctx, &[rows, value_heads]);
        engine
            .exp_gate(ctx, &a, &self.a_log, &self.dt_bias, &decay)
            .map_err(|e| Qwen4Error(e.to_string()))?;

        let core = UnifiedTensor::empty(ctx, &[rows, value_total]);
        engine.delta_step(
            ctx,
            self.config.dims(),
            &qk_unit,
            &v,
            (&decay, &beta),
            &self.recurrent_state,
            &core,
            q_scale,
        )?;

        engine.gated_rms_norm(
            ctx,
            (&core, &z),
            &self.norm,
            &gated,
            (value_dim, eps),
            GateAct::Sigmoid,
        )?;
        let out = self.out_proj.forward_rows(ctx, engine, &gated, rows);
        Ok((out, mixed))
    }
}
