//! Full attention of Qwen4 for head sizes up to 256: the layer that the flash
//! and split-decode kernels (head size at most 128) cannot run. See
//! qwen4_attention.wgsl for the rule of the layer and the kernels.
//!
//! One call takes the outputs of the q, k and v projections of `n` tokens,
//! norms and rotates them, appends k and v to the f16 cache and writes the
//! gated attention output that `o_proj` reads. A single token goes through
//! the split decode kernel; more tokens go through the plain path (scores,
//! softmax, weighted sum), which is the one to trust first. The module is its
//! own and is built on first use, so a device that refuses it costs this layer
//! only.

use super::{dummy_storage, immediate_params, uniform, ComputeEngine, Kernel};
use crate::{DType, UnifiedTensor, WgpuContext};
use std::sync::OnceLock;

/// Threads of every workgroup of the decode kernels, fixed by the shader.
const THREADS: u32 = 128;

/// Keys per workgroup of the decode kernel, fixed by the shader.
const CHUNK: u32 = 128;

/// The largest head size, fixed by the shader's workgroup arrays.
pub const QWEN4_MAX_HEAD_DIM: usize = 256;

/// The most query heads that share one KV head.
const MAX_GROUP: usize = 8;

/// Bytes of workgroup memory the decode kernel declares.
const DECODE_BYTES: u32 = 8192 + 4096 + 64;

/// Scores the plain path holds at once, in bytes: a long prefill runs in
/// blocks of query rows so that the score buffer stays under this.
const SCORE_BYTES: u64 = 64 << 20;

/// Query rows of one block of the plain path at most: the grid's y dimension
/// takes the rows and its limit is 65,535.
const MAX_BLOCK_ROWS: usize = 2048;

/// The shader of this module.
pub(super) fn source() -> String {
    include_str!("../shaders/qwen4_attention.wgsl").replace("\r\n", "\n")
}

/// The kernels of one engine.
pub(super) struct Qwen4AttnKernels {
    prep_q: Kernel,
    prep_k: Kernel,
    scores: Kernel,
    softmax: Kernel,
    pv: Kernel,
    decode: Kernel,
    reduce: Kernel,
}

impl Qwen4AttnKernels {
    /// Compiles every entry point, or returns why the device refused them.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let module = ctx.catch_errors(|| {
            ctx.shader_checks()
                .module(&ctx.device, "qwen4_attention", src)
        })?;
        ctx.catch_errors(|| Self {
            prep_q: Kernel::new(ctx, &module, "qwen4_prep_q"),
            prep_k: Kernel::new(ctx, &module, "qwen4_prep_k"),
            scores: Kernel::new(ctx, &module, "qwen4_scores"),
            softmax: Kernel::new(ctx, &module, "qwen4_softmax"),
            pv: Kernel::new(ctx, &module, "qwen4_pv"),
            decode: Kernel::new(ctx, &module, "qwen4_decode"),
            reduce: Kernel::new(ctx, &module, "qwen4_decode_reduce"),
        })
    }
}

/// The heads of one full-attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4AttnShape {
    /// Query heads.
    pub heads: usize,
    /// Key-value heads; `heads` is a multiple of this and the ratio is at
    /// most 8.
    pub kv_heads: usize,
    /// Values per head: a multiple of 4, at most [`QWEN4_MAX_HEAD_DIM`].
    pub head_dim: usize,
    /// Leading dimensions of a head that RoPE turns: even, at most
    /// `head_dim` (64 of 256 in Qwen4).
    pub rot_dim: usize,
}

/// Which kernels run the attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Qwen4AttnPath {
    /// The split decode kernel for one token, the plain path for more.
    #[default]
    Auto,
    /// Scores, softmax and weighted sum, for any number of tokens.
    Plain,
    /// The split decode kernel, for one token only.
    Split,
}

/// The tensors of one [`ComputeEngine::qwen4_attention`] call, for `n` new
/// tokens whose first position is `pos0`.
#[derive(Clone, Copy)]
pub struct Qwen4AttnArgs<'a> {
    /// Output of `q_proj`, f32 `[n, heads * 2 * head_dim]`: per head the query
    /// then the gate.
    pub qg: &'a UnifiedTensor,
    /// Output of `k_proj`, f32 `[n, kv_heads * head_dim]`.
    pub k: &'a UnifiedTensor,
    /// Output of `v_proj`, f32 `[n, kv_heads * head_dim]`.
    pub v: &'a UnifiedTensor,
    /// The stored weight of `q_norm`, f32 `[head_dim]`; the kernel applies
    /// `1 + w` as the model does.
    pub q_norm: &'a UnifiedTensor,
    /// The stored weight of `k_norm`, like `q_norm`.
    pub k_norm: &'a UnifiedTensor,
    /// Cosines then sines of each token's angles, f32 `[n, rot_dim]`, from
    /// [`qwen4_rope_table`].
    pub rope: &'a UnifiedTensor,
    /// The key cache, f16 `[capacity, kv_heads, head_dim]`.
    pub k_cache: &'a UnifiedTensor,
    /// The value cache, f16 `[capacity, kv_heads, head_dim]`.
    pub v_cache: &'a UnifiedTensor,
    /// Position of the first new token: the number of tokens already cached.
    pub pos0: usize,
    /// The attention output times the gate, f32 `[n, heads * head_dim]`, the
    /// input of `o_proj`.
    pub out: &'a UnifiedTensor,
    /// The epsilon of `q_norm` and `k_norm` (`rms_norm_eps`).
    pub eps: f32,
}

/// Cosines then sines of the RoPE angles of `n` tokens starting at position
/// `pos0`, `[n, rot_dim]` row-major: per token `rot_dim / 2` cosines, then
/// `rot_dim / 2` sines, of `position * theta^(-2 i / rot_dim)` for pair `i`.
/// Computed in f64 and rounded once. Qwen4's three M-RoPE positions are equal
/// for text, so this is the whole table.
pub fn qwen4_rope_table(theta: f64, rot_dim: usize, pos0: usize, n: usize) -> Vec<f32> {
    let half = rot_dim / 2;
    let mut table = Vec::with_capacity(n * rot_dim);
    for t in 0..n {
        let position = (pos0 + t) as f64;
        let angle = |i: usize| position * theta.powf(-((2 * i) as f64) / rot_dim as f64);
        table.extend((0..half).map(|i| angle(i).cos() as f32));
        table.extend((0..half).map(|i| angle(i).sin() as f32));
    }
    table
}

impl ComputeEngine {
    /// The kernels, compiled on the first call, or `None` when this device
    /// cannot build them.
    fn qwen4_attn_kernels(&self, ctx: &WgpuContext) -> Option<&Qwen4AttnKernels> {
        self.qwen4_attn
            .get_or_init(|| match Qwen4AttnKernels::compile(ctx, self.immediates) {
                Ok(kernels) => Some(kernels),
                Err(e) => {
                    log::warn!("Qwen4 attention is off, this device refused its kernels: {e}");
                    None
                }
            })
            .as_ref()
    }

    /// Qwen4 full attention for `n` new tokens: q and k are normed per head
    /// and rotated on their first `rot_dim` values, k and v are appended to the
    /// f16 cache at `pos0`, every token attends to the cache up to its own
    /// position (causal), and the result is multiplied by `sigmoid(gate)`.
    /// Equal to [`qwen4_attention_with`](Self::qwen4_attention_with) on
    /// [`Qwen4AttnPath::Auto`].
    ///
    /// # Errors
    ///
    /// As [`qwen4_attention_with`](Self::qwen4_attention_with).
    pub fn qwen4_attention(
        &self,
        ctx: &WgpuContext,
        shape: Qwen4AttnShape,
        args: &Qwen4AttnArgs<'_>,
    ) -> Result<(), String> {
        self.qwen4_attention_with(ctx, shape, args, Qwen4AttnPath::Auto)
    }

    /// [`qwen4_attention`](Self::qwen4_attention) on the chosen kernels.
    ///
    /// # Errors
    ///
    /// Returns an error when the shape is outside what the kernels run (see
    /// [`Qwen4AttnShape`]), when a tensor has the wrong dtype or size, when
    /// the cache cannot hold `pos0 + n` tokens, when [`Qwen4AttnPath::Split`]
    /// is asked for more than one token, and when this device cannot build the
    /// kernels or lacks the workgroup memory of the decode kernel.
    pub fn qwen4_attention_with(
        &self,
        ctx: &WgpuContext,
        shape: Qwen4AttnShape,
        args: &Qwen4AttnArgs<'_>,
        path: Qwen4AttnPath,
    ) -> Result<(), String> {
        self.qwen4_attention_run(ctx, shape, args, path, None)
    }

    /// [`qwen4_attention`](Self::qwen4_attention) for one token that attends
    /// only to the cache positions in `selected`: the first `count` values of
    /// a u32 list, in ascending order, from
    /// [`qwen4_index`](Self::qwen4_index). The new token is stored at `pos0`
    /// as usual; it is attended to only when the list holds `pos0`.
    ///
    /// # Errors
    ///
    /// As [`qwen4_attention_with`](Self::qwen4_attention_with), and when
    /// `args` holds more than one token, when `count` is zero or above
    /// `pos0 + 1`, or when `selected` holds fewer than `count` values.
    pub fn qwen4_attention_selected(
        &self,
        ctx: &WgpuContext,
        shape: Qwen4AttnShape,
        args: &Qwen4AttnArgs<'_>,
        selected: &UnifiedTensor,
        count: usize,
    ) -> Result<(), String> {
        let held = selected.shape.iter().product::<usize>();
        if selected.dtype != DType::FP32 || held < count {
            return Err(format!(
                "selected must be a 4-byte list of at least {count} positions, not {:?} {:?}",
                selected.dtype, selected.shape
            ));
        }
        if count == 0 || count > args.pos0 + 1 {
            return Err(format!(
                "{count} selected keys with {} cached tokens and the new one",
                args.pos0
            ));
        }
        self.qwen4_attention_run(
            ctx,
            shape,
            args,
            Qwen4AttnPath::Split,
            Some((selected, count)),
        )
    }

    /// The body of the attention calls; `selected` is the list of the keys a
    /// single token attends to, with its length.
    fn qwen4_attention_run(
        &self,
        ctx: &WgpuContext,
        shape: Qwen4AttnShape,
        args: &Qwen4AttnArgs<'_>,
        path: Qwen4AttnPath,
        selected: Option<(&UnifiedTensor, usize)>,
    ) -> Result<(), String> {
        let n = check_args(shape, args)?;
        if n == 0 {
            return Ok(());
        }
        let split = match path {
            Qwen4AttnPath::Auto => n == 1,
            Qwen4AttnPath::Plain => false,
            Qwen4AttnPath::Split => {
                if n != 1 {
                    return Err(format!("the split decode path takes one token, not {n}"));
                }
                true
            }
        };
        if split && !(THREADS <= self.small_m_max_threads && DECODE_BYTES <= self.small_m_max_bytes)
        {
            return Err("this device lacks the workgroup memory of the decode kernel".to_string());
        }
        let kernels = self
            .qwen4_attn_kernels(ctx)
            .ok_or_else(|| "this device cannot build the Qwen4 attention kernels".to_string())?;
        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| format!("{v} does not fit in a u32"));
        let (heads, kv_heads, d) = (shape.heads, shape.kv_heads, shape.head_dim);
        // Keys the decode kernel reads: the whole cache, or the selected ones.
        let keys = selected.map_or(args.pos0 + n, |(_, count)| count);
        let use_idx = u32::from(selected.is_some());
        let scale = (d as f32).sqrt().recip();
        // The parameter block of every kernel; callers set the fields they use.
        let params = |q_first: usize, q_rows: usize, chunks: u32| -> Result<_, String> {
            Ok(uniform(
                ctx,
                bytemuck::cast_slice(&[
                    to_u32(heads)?,
                    to_u32(kv_heads)?,
                    to_u32(d)?,
                    to_u32(shape.rot_dim)?,
                    to_u32(keys)?,
                    to_u32(args.pos0)?,
                    to_u32(q_first)?,
                    to_u32(q_rows)?,
                    CHUNK,
                    chunks,
                    args.eps.to_bits(),
                    scale.to_bits(),
                    use_idx,
                    0,
                    0,
                    0,
                ]),
            ))
        };

        // Norm and rotate: q (and split off the gate) and k.
        let q = UnifiedTensor::empty(ctx, &[n, heads * d]);
        let gate = UnifiedTensor::empty(ctx, &[n, heads * d]);
        let k = UnifiedTensor::empty(ctx, &[n, kv_heads * d]);
        let prep = params(0, n, 1)?;
        self.run(
            ctx,
            &kernels.prep_q,
            &[
                (0, &prep),
                (1, args.qg.buffer()),
                (2, args.q_norm.buffer()),
                (3, args.rope.buffer()),
                (4, q.buffer()),
                (5, gate.buffer()),
            ],
            (to_u32(heads)?, to_u32(n)?, 1),
        );
        self.run(
            ctx,
            &kernels.prep_k,
            &[
                (0, &prep),
                (1, args.k.buffer()),
                (2, args.k_norm.buffer()),
                (3, args.rope.buffer()),
                (4, k.buffer()),
            ],
            (to_u32(kv_heads)?, to_u32(n)?, 1),
        );
        let at = args.pos0 * kv_heads * d;
        self.kv_store_f16(ctx, &k, args.k_cache, at)?;
        self.kv_store_f16(ctx, args.v, args.v_cache, at)?;

        if split {
            let chunks = to_u32(keys)?.div_ceil(CHUNK);
            let p = params(0, 1, chunks)?;
            let kv_groups = (chunks, to_u32(kv_heads)?, 1);
            // The list of keys; a kernel that reads none still needs a buffer.
            let no_list = dummy_storage(ctx);
            let list: &dyn super::Arg = match selected {
                Some((tensor, _)) => tensor.buffer(),
                None => &no_list,
            };
            if chunks == 1 {
                // The kernel writes the output itself; the partial buffers are unused.
                let (opart, ml) = (dummy_storage(ctx), dummy_storage(ctx));
                self.run(
                    ctx,
                    &kernels.decode,
                    &[
                        (0, &p),
                        (6, q.buffer()),
                        (7, args.k_cache.buffer()),
                        (8, args.v_cache.buffer()),
                        (9, gate.buffer()),
                        (10, args.out.buffer()),
                        (11, &opart),
                        (12, &ml),
                        (14, list),
                    ],
                    kv_groups,
                );
                return Ok(());
            }
            let opart = UnifiedTensor::empty(ctx, &[heads * chunks as usize, d]);
            let ml = UnifiedTensor::empty(ctx, &[heads * chunks as usize, 2]);
            // The first pass leaves the output alone (qa_o is bound but unwritten
            // when there are several chunks) and the reduce writes it.
            self.run(
                ctx,
                &kernels.decode,
                &[
                    (0, &p),
                    (6, q.buffer()),
                    (7, args.k_cache.buffer()),
                    (8, args.v_cache.buffer()),
                    (9, gate.buffer()),
                    (10, args.out.buffer()),
                    (11, opart.buffer()),
                    (12, ml.buffer()),
                    (14, list),
                ],
                kv_groups,
            );
            self.run(
                ctx,
                &kernels.reduce,
                &[
                    (0, &p),
                    (9, gate.buffer()),
                    (10, args.out.buffer()),
                    (11, opart.buffer()),
                    (12, ml.buffer()),
                ],
                (to_u32(heads)?, 1, 1),
            );
            return Ok(());
        }

        // Plain path, in blocks of query rows so that the scores stay small.
        let limit = ctx.device.limits().max_storage_buffer_binding_size;
        let budget = SCORE_BYTES.min(limit) / 4;
        let per_row = (heads * keys) as u64;
        if per_row > budget {
            return Err(format!(
                "the scores of one query row ({heads} heads x {keys} keys) exceed the {limit} byte storage binding"
            ));
        }
        let rows_per_block = ((budget / per_row) as usize)
            .min(MAX_BLOCK_ROWS)
            .min(65_535 / heads)
            .max(1);
        let scores = UnifiedTensor::empty(ctx, &[rows_per_block.min(n) * heads, keys]);
        let key_blocks = to_u32(keys.div_ceil(64))?;
        let pair_blocks = to_u32((d / 2).div_ceil(64))?;
        let mut first = 0;
        while first < n {
            let rows = rows_per_block.min(n - first);
            let p = params(first, rows, 1)?;
            let (rows32, heads32) = (to_u32(rows)?, to_u32(heads)?);
            self.run(
                ctx,
                &kernels.scores,
                &[
                    (0, &p),
                    (6, q.buffer()),
                    (7, args.k_cache.buffer()),
                    (13, scores.buffer()),
                ],
                (key_blocks, rows32, heads32),
            );
            self.run(
                ctx,
                &kernels.softmax,
                &[(0, &p), (13, scores.buffer())],
                (rows32, heads32, 1),
            );
            self.run(
                ctx,
                &kernels.pv,
                &[
                    (0, &p),
                    (8, args.v_cache.buffer()),
                    (9, gate.buffer()),
                    (10, args.out.buffer()),
                    (13, scores.buffer()),
                ],
                (pair_blocks, rows32, heads32),
            );
            first += rows;
        }
        Ok(())
    }
}

/// Number of tokens of the call, after checking the shape and every tensor.
fn check_args(shape: Qwen4AttnShape, a: &Qwen4AttnArgs<'_>) -> Result<usize, String> {
    let Qwen4AttnShape {
        heads,
        kv_heads,
        head_dim: d,
        rot_dim,
    } = shape;
    if heads == 0
        || kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || heads / kv_heads > MAX_GROUP
    {
        return Err(format!(
            "{heads} query heads over {kv_heads} KV heads: the ratio must be a whole number from 1 to {MAX_GROUP}"
        ));
    }
    if d == 0 || d > QWEN4_MAX_HEAD_DIM || !d.is_multiple_of(4) {
        return Err(format!(
            "head_dim {d} is not a multiple of 4 up to {QWEN4_MAX_HEAD_DIM}"
        ));
    }
    if rot_dim == 0 || rot_dim > d || !rot_dim.is_multiple_of(2) {
        return Err(format!(
            "rot_dim {rot_dim} must be even and at most head_dim {d}"
        ));
    }
    let len = |t: &UnifiedTensor| t.shape.iter().product::<usize>();
    let n = a.qg.shape.first().copied().unwrap_or(0);
    let wants: [(&str, &UnifiedTensor, usize, DType); 9] = [
        ("qg", a.qg, n * heads * 2 * d, DType::FP32),
        ("k", a.k, n * kv_heads * d, DType::FP32),
        ("v", a.v, n * kv_heads * d, DType::FP32),
        ("q_norm", a.q_norm, d, DType::FP32),
        ("k_norm", a.k_norm, d, DType::FP32),
        ("rope", a.rope, n * rot_dim, DType::FP32),
        ("out", a.out, n * heads * d, DType::FP32),
        ("k_cache", a.k_cache, len(a.k_cache), DType::FP16),
        ("v_cache", a.v_cache, len(a.v_cache), DType::FP16),
    ];
    for (name, tensor, count, dtype) in wants {
        if tensor.dtype != dtype || len(tensor) != count {
            return Err(format!(
                "{name} must be {dtype:?} with {count} values, not {:?} {:?}",
                tensor.dtype, tensor.shape
            ));
        }
    }
    let row = kv_heads * d;
    for (name, cache) in [("k_cache", a.k_cache), ("v_cache", a.v_cache)] {
        if len(cache) < (a.pos0 + n) * row {
            return Err(format!(
                "{name} holds {} tokens, the call needs {}",
                len(cache) / row,
                a.pos0 + n
            ));
        }
    }
    Ok(n)
}

/// The engine's cell for the kernels.
pub(super) type Qwen4AttnCell = OnceLock<Option<Qwen4AttnKernels>>;

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{qwen4_rope_table, source};

    fn validate(src: &str, capabilities: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!(
                "qwen4 attention: WGSL parse error:\n{}",
                e.emit_to_string(src)
            ),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!(
                "qwen4 attention: WGSL validation error:\n{}",
                e.emit_to_string(src)
            );
        }
    }

    #[test]
    fn the_attention_shader_validates() {
        validate(
            &source(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
    }

    #[test]
    fn the_attention_shader_validates_with_immediates() {
        let src = super::immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        validate(
            &src,
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                | naga::valid::Capabilities::IMMEDIATES,
        );
    }

    #[test]
    fn the_rope_table_holds_cosines_then_sines_of_each_position() {
        let table = qwen4_rope_table(10_000.0, 4, 3, 2);
        assert_eq!(table.len(), 8);
        // Pair 0 turns by `position`, pair 1 by `position * theta^(-1/2)`.
        let want = |p: f64, i: usize| p * 10_000f64.powf(-(2.0 * i as f64) / 4.0);
        for (t, p) in [3.0f64, 4.0].into_iter().enumerate() {
            for i in 0..2 {
                assert_eq!(table[t * 4 + i], want(p, i).cos() as f32);
                assert_eq!(table[t * 4 + 2 + i], want(p, i).sin() as f32);
            }
        }
    }
}
