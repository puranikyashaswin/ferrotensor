//! What stands between the matrix products of a Muse Glimmer layer, in three
//! kernels (see muse_layer.wgsl): the split of the joined query, key, value and
//! gate row with the head norms, the rotation and the cache write; the gate on
//! the attention's output; and the two norms around a residual sum.

use super::{grid, groups64, holds, immediate_params, to_u32, uniform, ComputeEngine, Kernel};
use crate::{UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// Values of a row that the threads of the norms' workgroup take in one step,
/// a vec4 each.
const NORM_STEP: usize = 1024;

/// The WGSL of the kernels, which is a module of its own, with norms of rows of
/// up to `steps` times [`NORM_STEP`] values.
fn source(steps: usize) -> String {
    include_str!("../shaders/muse_layer.wgsl").replace("%MS_STEPS%", &steps.to_string())
}

/// The kernels of one engine.
pub(super) struct MuseLayerKernels {
    qkv_split: Kernel,
    gate: Kernel,
    /// The norms around a sum, by the steps of a row, or why the device refused them:
    /// each is asked for on every pass and must not be compiled again.
    sandwich: Mutex<HashMap<usize, Result<Arc<Kernel>, String>>>,
}

impl MuseLayerKernels {
    /// Compiles the kernels, or returns why the device refused them. The norms
    /// are compiled for rows of one step here, which shows that the device
    /// takes them.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let module = Self::module(ctx, immediates, 1)?;
        ctx.catch_errors(|| Self {
            qkv_split: Kernel::new(ctx, &module, "muse_qkv_split"),
            gate: Kernel::new(ctx, &module, "muse_gate"),
            sandwich: Mutex::new(HashMap::from([(
                1,
                Ok(Arc::new(Kernel::new(ctx, &module, "muse_sandwich"))),
            )])),
        })
    }

    fn module(
        ctx: &WgpuContext,
        immediates: bool,
        steps: usize,
    ) -> Result<wgpu::ShaderModule, String> {
        let mut src = source(steps);
        if immediates {
            src = immediate_params(&src);
        }
        ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "muse_layer", src))
    }

    /// The norms around a sum for rows of `n` values.
    fn sandwich(
        &self,
        ctx: &WgpuContext,
        immediates: bool,
        n: usize,
    ) -> Result<Arc<Kernel>, String> {
        let steps = n.div_ceil(NORM_STEP);
        let mut cache = self.sandwich.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(cached) = cache.get(&steps) {
            return cached.clone();
        }
        let built = Self::module(ctx, immediates, steps)
            .and_then(|module| ctx.catch_errors(|| Kernel::new(ctx, &module, "muse_sandwich")))
            .map(Arc::new);
        cache.insert(steps, built.clone());
        built
    }
}

/// The joined rows [`ComputeEngine::muse_qkv_split`] and
/// [`ComputeEngine::muse_gate`] read: each is `[q | k | v | gate]`, of
/// `(2 * q_heads + 2 * kv_heads) * head_dim` values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuseRows {
    /// Values of one head, a multiple of 4.
    pub head_dim: usize,
    /// Query heads; the gate has one value for each value of them.
    pub q_heads: usize,
    /// Key heads, and value heads.
    pub kv_heads: usize,
    /// Rows, one per token.
    pub rows: usize,
}

impl MuseRows {
    /// Values of the queries of one row, and of its gate.
    #[must_use]
    pub fn q_width(&self) -> usize {
        self.q_heads * self.head_dim
    }

    /// Values of the keys of one row, and of its values.
    #[must_use]
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Values of a joined row.
    #[must_use]
    pub fn width(&self) -> usize {
        2 * (self.q_width() + self.kv_width())
    }

    fn check(&self, joined: &UnifiedTensor) -> Result<(), String> {
        if self.head_dim == 0 || !self.head_dim.is_multiple_of(4) || self.kv_heads == 0 {
            return Err(format!("{self:?} is not a layer the kernels take"));
        }
        holds("the joined rows", joined, self.rows * self.width())
    }
}

/// How [`ComputeEngine::muse_qkv_split`] treats the heads of [`MuseRows`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuseHeads {
    /// The position of row 0: the rotation starts there, and so do the rows of the
    /// caches that the keys and values go to.
    pub pos: usize,
    /// The RoPE base frequency, or `None` for a layer without positions.
    pub theta: Option<f32>,
    /// The factor on a normalised query head.
    pub q_scale: f32,
    /// The epsilon of both head norms.
    pub eps: f32,
}

impl ComputeEngine {
    /// The kernels, compiled on the first call, or why this device cannot build them.
    fn muse_layer_kernels(&self, ctx: &WgpuContext) -> Result<&MuseLayerKernels, String> {
        self.muse_layer
            .get_or_init(|| MuseLayerKernels::compile(ctx, self.immediates))
            .as_ref()
            .map_err(|e| format!("this device cannot build the kernels of Muse's layers: {e}"))
    }

    /// Compiles [`muse_qkv_split`](Self::muse_qkv_split), [`muse_gate`](Self::muse_gate)
    /// and [`muse_sandwich`](Self::muse_sandwich) for rows of `width` values, so that a
    /// model is refused when it loads and not in the middle of an answer.
    ///
    /// # Errors
    ///
    /// When this device cannot build them.
    pub fn muse_layer_ready(&self, ctx: &WgpuContext, width: usize) -> Result<(), String> {
        self.muse_layer_kernels(ctx)?
            .sandwich(ctx, self.immediates, width)
            .map(|_| ())
    }

    /// Stores `why` as the refusal of the kernels of Muse's layers and of its draft head
    /// that are not compiled yet, as a device that cannot build them does: a test sees
    /// with it what becomes of a model there.
    #[doc(hidden)]
    pub fn refuse_muse_kernels(&self, why: &str) {
        self.muse_layer.get_or_init(|| Err(why.to_string()));
        self.draft_conv.get_or_init(|| Err(why.to_string()));
    }

    /// Splits the `joined` rows: every query and key head is divided by its
    /// root mean square and multiplied by its scale, both are rotated when the
    /// layer has positions, the queries go to `q` (`[rows, q_width]`) and the
    /// keys and values to the f32 caches `(key, value)` (`[.., rows, kv_width]`)
    /// from row `heads.pos`.
    ///
    /// # Errors
    ///
    /// When a tensor is not f32 or has the wrong size, when the rows do not fit
    /// the caches, when a size does not fit in a `u32`, and when this device
    /// cannot build the kernel. Nothing is recorded then.
    pub fn muse_qkv_split(
        &self,
        ctx: &WgpuContext,
        joined: &UnifiedTensor,
        (rows, heads): (&MuseRows, &MuseHeads),
        q: &UnifiedTensor,
        (key, value): (&UnifiedTensor, &UnifiedTensor),
    ) -> Result<(), String> {
        rows.check(joined)?;
        holds("the queries", q, rows.rows * rows.q_width())?;
        let cached = key.shape.iter().product::<usize>();
        holds("the key cache", key, cached)?;
        holds("the value cache", value, cached)?;
        ctx.check_storage_buffer(joined.buffer(), "the joined rows")?;
        ctx.check_storage_buffer(q.buffer(), "the queries")?;
        ctx.check_storage_buffer(key.buffer(), "the key cache")?;
        ctx.check_storage_buffer(value.buffer(), "the value cache")?;
        if (heads.pos + rows.rows) * rows.kv_width() > cached {
            return Err(format!(
                "{} rows from row {} do not fit a cache of {cached} values",
                rows.rows, heads.pos
            ));
        }
        let vectors = to_u32(rows.rows * (rows.q_heads + rows.kv_heads))?;
        to_u32(rows.rows * rows.width())?;
        let kernels = self.muse_layer_kernels(ctx)?;
        if vectors == 0 {
            return Ok(());
        }
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(rows.head_dim)?,
                to_u32(rows.q_heads)?,
                to_u32(rows.kv_heads)?,
                to_u32(rows.rows)?,
                to_u32(rows.width())?,
                to_u32(heads.pos)?,
                heads.theta.unwrap_or(1.0).to_bits(),
                u32::from(heads.theta.is_some()),
                to_u32(heads.pos * rows.kv_width())?,
                heads.q_scale.to_bits(),
                heads.eps.to_bits(),
                0,
            ]),
        );
        self.run(
            ctx,
            &kernels.qkv_split,
            &[
                (0, joined.buffer()),
                (1, q.buffer()),
                (2, key.buffer()),
                (3, value.buffer()),
                (4, &params),
            ],
            grid(vectors),
        );
        Ok(())
    }

    /// `out = attended * sigmoid(gate)`, element by element, with the gate read
    /// from the `joined` rows; `attended` and `out` are `[rows, q_width]`.
    ///
    /// # Errors
    ///
    /// As [`muse_qkv_split`](Self::muse_qkv_split).
    pub fn muse_gate(
        &self,
        ctx: &WgpuContext,
        attended: &UnifiedTensor,
        (joined, rows): (&UnifiedTensor, &MuseRows),
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        rows.check(joined)?;
        let values = rows.rows * rows.q_width();
        holds("the attention's output", attended, values)?;
        holds("the gated output", out, values)?;
        ctx.check_storage_buffer(attended.buffer(), "the attention's output")?;
        ctx.check_storage_buffer(joined.buffer(), "the joined rows")?;
        ctx.check_storage_buffer(out.buffer(), "the gated output")?;
        let kernels = self.muse_layer_kernels(ctx)?;
        if values == 0 {
            return Ok(());
        }
        let first = rows.q_width() + 2 * rows.kv_width();
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(rows.q_width() / 4)?,
                to_u32(rows.width() / 4)?,
                to_u32(first / 4)?,
                to_u32(values / 4)?,
            ]),
        );
        self.run(
            ctx,
            &kernels.gate,
            &[
                (0, attended.buffer()),
                (1, joined.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            groups64(values / 4),
        );
        Ok(())
    }

    /// The end of one sublayer and the start of the next, for rows of `n`
    /// values, `n` a multiple of 4: `sum = x + rms_norm(a) * post` and
    /// `normed = rms_norm(sum) * pre`, each norm with its own epsilon. `tensors`
    /// is `[a, x, sum, normed]`, each `[rows, n]`; `post` and `pre` are `[n]`.
    ///
    /// # Errors
    ///
    /// As [`muse_qkv_split`](Self::muse_qkv_split), and when `n` is not a
    /// multiple of 4.
    pub fn muse_sandwich(
        &self,
        ctx: &WgpuContext,
        [a, x, sum, normed]: [&UnifiedTensor; 4],
        (post, post_eps): (&UnifiedTensor, f32),
        (pre, pre_eps): (&UnifiedTensor, f32),
        (rows, n): (usize, usize),
    ) -> Result<(), String> {
        if n == 0 || !n.is_multiple_of(4) {
            return Err(format!("rows of {n} values are not a multiple of 4"));
        }
        for (name, t, want) in [
            ("the sublayer's output", a, rows * n),
            ("the residual", x, rows * n),
            ("the sum", sum, rows * n),
            ("the normed sum", normed, rows * n),
            ("the first norm's weight", post, n),
            ("the second norm's weight", pre, n),
        ] {
            holds(name, t, want)?;
            ctx.check_storage_buffer(t.buffer(), name)?;
        }
        to_u32(rows * n)?;
        let kernel = self
            .muse_layer_kernels(ctx)?
            .sandwich(ctx, self.immediates, n)?;
        if rows == 0 {
            return Ok(());
        }
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(n)?,
                to_u32(rows)?,
                post_eps.to_bits(),
                pre_eps.to_bits(),
            ]),
        );
        self.run(
            ctx,
            &kernel,
            &[
                (0, a.buffer()),
                (1, x.buffer()),
                (2, post.buffer()),
                (3, pre.buffer()),
                (4, sum.buffer()),
                (5, normed.buffer()),
                (6, &params),
            ],
            grid(to_u32(rows)?),
        );
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{source, MuseRows, NORM_STEP};
    use crate::engine::{immediate_params, IMMEDIATE_BYTES};

    fn validated(src: &str, capabilities: naga::valid::Capabilities) -> naga::Module {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("muse_layer: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!(
                "muse_layer: WGSL validation error:\n{}",
                e.emit_to_string(src)
            );
        }
        module
    }

    #[test]
    fn the_kernels_validate_with_uniforms_and_with_immediates() {
        // Rows of up to 1024 values, and of Muse Glimmer 1.5's 6656.
        assert_eq!(6656usize.div_ceil(NORM_STEP), 7);
        validated(&source(1), naga::valid::Capabilities::empty());
        validated(&source(7), naga::valid::Capabilities::empty());
        let src = immediate_params(&source(7));
        assert!(!src.contains("var<uniform>"));
        let module = validated(&src, naga::valid::Capabilities::IMMEDIATES);
        assert_eq!(
            naga::valid::ImmediateSlots::size_for_module(&module),
            IMMEDIATE_BYTES
        );
    }

    #[test]
    fn a_joined_row_holds_the_queries_keys_values_and_gate() {
        // Muse Glimmer 1.5: 4096 + 256 + 256 + 4096 values.
        let rows = MuseRows {
            head_dim: 128,
            q_heads: 32,
            kv_heads: 2,
            rows: 1,
        };
        assert_eq!((rows.q_width(), rows.kv_width()), (4096, 256));
        assert_eq!(rows.width(), 8704);
    }
}
