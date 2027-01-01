//! Fused projections for decoding with frozen weights.
//!
//! [`Lfm2Model::enable_fused_decode`](crate::Lfm2Model::enable_fused_decode)
//! stores the q, k and v weights of an attention layer as one matrix
//! `[in, q + k + v]`, and the gate and up weights of a feed-forward as one
//! `[in, 2 * inter]`. A decode step then runs one matvec for each group, and
//! the split of its output is done by the kernel that follows: RoPE for q and
//! k, SwiGLU for gate and up. That is five matvecs and two rotations (or one
//! activation) as three dispatches, and the group's matrix is the only copy of
//! its weights: the layer's own `Linear`s keep a placeholder.
//!
//! The groups serve a pass that has no gradient to carry. A pass the group
//! cannot serve (no KV cache, a batch above one, an input that needs a
//! gradient) copies the weights back out of it once and keeps them, so every
//! such pass still gives the same values. Training, merging and exporting
//! never enable the groups.
//!
//! A LoRA adapter on the projections of a group is folded in as one adapter of
//! the whole row: `A` is the three `A` matrices side by side and `B` places
//! each `B` in the columns of its projection and holds zeros elsewhere. The
//! adapters must have the same rank and scale, or the layer stays unfused. The
//! group holds a copy, so the adapters must be final when it is built.

use crate::fused::{placeholder, with_weight};
use crate::{Attention, Linear, MLP};
use ferrotensor_autograd::{adapters_enabled, Tensor};
use ferrotensor_backend::{ComputeEngine, DType, QkvSplit, UnifiedTensor, WgpuContext};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

/// The adapter of a group, as one adapter of its whole row.
struct DecodeLora {
    /// The `A` matrices side by side, `[in, count * rank]`.
    a: Tensor,
    /// The `B` matrices stacked, each in the columns of its projection,
    /// `[count * rank, total]`.
    b: Tensor,
    /// The scale of `Linear`'s adapter, which every projection shares.
    scale: f32,
}

/// The projections of one layer as one matrix.
pub(crate) struct DecodeGroup {
    /// The base weights side by side, `[in, total]`, f32 or f16 like the
    /// weights they replace.
    weight: Tensor,
    /// The biases one after the other, `[total]`, for the q, k and v group of
    /// a family with biases.
    bias: Option<Tensor>,
    lora: Option<DecodeLora>,
    /// Output width of each projection.
    pub(crate) widths: Vec<usize>,
}

/// The fused decode group of one layer, empty until enabled.
#[derive(Clone, Default)]
pub(crate) struct DecodeSlot {
    group: RefCell<Option<Rc<DecodeGroup>>>,
    /// The projections copied back out of the group, made the first time a
    /// pass needs them.
    restored: RefCell<Option<Vec<Tensor>>>,
    /// Whether the output projection of this layer (attention `o_proj`, the
    /// feed-forward's `down_proj`) may add its product into the residual
    /// stream in place. Set with the group; see
    /// [`Lfm2Model::set_decode_folds`](crate::Lfm2Model::set_decode_folds).
    residual_fold: Cell<bool>,
    /// Whether the rotated keys and the values of a decode step go straight
    /// into the KV cache from the split kernel. Set with the group.
    kv_fold: Cell<bool>,
    /// The device refuses memory for the first copy that is made.
    #[cfg(test)]
    pub(crate) refuse_copy: Cell<bool>,
}

impl DecodeSlot {
    /// Whether the residual add may fold into the output projection.
    pub(crate) fn residual_fold(&self) -> bool {
        self.residual_fold.get()
    }

    /// Whether the split kernel may write the keys and values into the cache.
    pub(crate) fn kv_fold(&self) -> bool {
        self.kv_fold.get()
    }

    /// Turns the folds on or off for this layer.
    pub(crate) fn set_folds(&self, residual: bool, kv: bool) {
        self.residual_fold.set(residual);
        self.kv_fold.set(kv);
    }

    /// The group, when the layer has one.
    pub(crate) fn get(&self) -> Option<Rc<DecodeGroup>> {
        self.group.borrow().clone()
    }

    /// Bytes that [`restored`](Self::restored) will allocate on its first call,
    /// or `None` when no fused decode group is active or copies already exist.
    pub(crate) fn pending_restore_bytes(&self) -> Option<u64> {
        if self.restored.borrow().is_some() {
            return None;
        }
        let g = self.get()?;
        let bpe = g.weight.data.dtype.size_bytes() as u64;
        Some(g.weight.data.shape.iter().product::<usize>() as u64 * bpe)
    }

    fn set(&self, group: Rc<DecodeGroup>) {
        *self.group.borrow_mut() = Some(group);
        *self.restored.borrow_mut() = None;
        self.set_folds(true, true);
    }

    /// The weights of the group's projections as separate frozen tensors, or
    /// `None` when the layer has no group (its own weights are then the real
    /// ones). They are copied out of the group the first time.
    #[expect(
        clippy::panic,
        reason = "the unfused forward pass has no error path, and the layer cannot run without these weights"
    )]
    fn restored(&self, ctx: &Arc<WgpuContext>) -> Option<Vec<Tensor>> {
        match self.try_restored(ctx) {
            Ok(weights) => weights,
            // The pass is lost already, and only the shapes matter to what is left of it.
            Err(_) if ctx.lost_work() => self.get().map(|group| {
                let rows = group.input_size();
                let blank = |&width| UnifiedTensor::zeros(ctx, &[rows, width]);
                let blank = group.widths.iter().map(blank);
                blank.map(|t| Tensor::frozen(ctx.clone(), t)).collect()
            }),
            Err(e) => panic!("copying the projections out of the fused decode group: {e}"),
        }
    }

    /// As [`restored`](Self::restored), for a pass that can fail. Copies that the device
    /// refuses are not kept, so that the next pass makes them anew. They are submitted here:
    /// with the rest of the pass they could be lost after they are kept, and stay zeros.
    pub(crate) fn try_restored(
        &self,
        ctx: &Arc<WgpuContext>,
    ) -> Result<Option<Vec<Tensor>>, String> {
        let Some(group) = self.get() else {
            return Ok(None);
        };
        let mut cached = self.restored.borrow_mut();
        if cached.is_none() {
            let copies = || {
                #[cfg(test)]
                if self.refuse_copy.take() {
                    return group.restore(ctx).map(|copies| refuse_first(ctx, copies));
                }
                group.restore(ctx)
            };
            let (weights, arrived) = ctx.for_keeps(copies);
            let weights = weights?;
            if !arrived {
                return Err("the GPU refused memory for a copy of the joined weights".into());
            }
            *cached = Some(weights);
        }
        Ok(cached.clone())
    }
}

/// `copies` with a buffer in the first one that the device did not give.
#[cfg(test)]
fn refuse_first(ctx: &Arc<WgpuContext>, mut copies: Vec<Tensor>) -> Vec<Tensor> {
    let (shape, dtype) = (copies[0].data.shape.clone(), copies[0].data.dtype);
    let too_large = ctx.device.limits().max_buffer_size as usize / 2 + 1024;
    let mut refused = UnifiedTensor::empty_unpooled(ctx, &[too_large], dtype);
    refused.shape = shape;
    copies[0] = Tensor::frozen(ctx.clone(), refused);
    copies
}

/// The columns of `parts` side by side: each part is `rows` rows of the given
/// width, row-major.
fn join_columns<T: Copy + Default>(rows: usize, parts: &[(&[T], usize)]) -> Vec<T> {
    let total: usize = parts.iter().map(|(_, width)| width).sum();
    let mut out = vec![T::default(); rows * total];
    let mut col = 0;
    for (data, width) in parts {
        for r in 0..rows {
            let to = r * total + col;
            out[to..to + width].copy_from_slice(&data[r * width..(r + 1) * width]);
        }
        col += width;
    }
    out
}

/// The inverse of [`join_columns`]: `data` is `rows` rows of the summed
/// widths, and the result has one row-major part per width.
fn split_columns<T: Copy + Default>(rows: usize, widths: &[usize], data: &[T]) -> Vec<Vec<T>> {
    let total: usize = widths.iter().sum();
    let mut col = 0;
    widths
        .iter()
        .map(|&width| {
            let mut part = vec![T::default(); rows * width];
            for r in 0..rows {
                let from = r * total + col;
                part[r * width..(r + 1) * width].copy_from_slice(&data[from..from + width]);
            }
            col += width;
            part
        })
        .collect()
}

/// Half `i` of an f16 tensor read back as 32-bit words: `to_vec` hands the
/// words back as f32 bit patterns, two halves each, low half first.
#[cfg(not(target_endian = "little"))]
fn half_at(words: &[f32], i: usize) -> u16 {
    let word = words[i / 2].to_bits();
    (if i.is_multiple_of(2) {
        word & 0xffff
    } else {
        word >> 16
    }) as u16
}

/// Raw f16 halves from `to_vec` words (two halves per 32-bit word, low half first).
fn words_as_halves(words: &[f32], count: usize) -> std::borrow::Cow<'_, [u16]> {
    #[cfg(target_endian = "little")]
    {
        std::borrow::Cow::Borrowed(&bytemuck::cast_slice::<f32, u16>(words)[..count])
    }
    #[cfg(not(target_endian = "little"))]
    {
        std::borrow::Cow::Owned((0..count).map(|i| half_at(words, i)).collect())
    }
}

/// `t` read back as 32-bit words.
fn read_words(ctx: &WgpuContext, t: &UnifiedTensor) -> Result<Vec<f32>, String> {
    pollster::block_on(t.to_vec(ctx)).map_err(|e| format!("reading a weight failed: {e:?}"))
}

/// Mean bytes a copy of [`join_on_device`] has to move to be worth it, since
/// each copy has a fixed cost. On a Tesla T4 the device took 8 against 15 ms
/// at 2,048 bytes and lost at 640 (1.8 against 0.9 ms).
const DEVICE_JOIN_ROW_BYTES: usize = 2048;

/// [`concat_matrices`] by copies on the device, one for each row of each part.
/// `None` for packed weights and for f16 rows of an odd width: a copy moves
/// whole 32-bit words.
fn join_on_device(
    ctx: &WgpuContext,
    parts: &[&Tensor],
    rows: usize,
    widths: &[usize],
) -> Option<UnifiedTensor> {
    let dtype = parts[0].data.dtype;
    let bytes = match dtype {
        DType::FP32 => 4,
        DType::FP16 if widths.iter().all(|w| w.is_multiple_of(2)) => 2,
        _ => return None,
    };
    let total: usize = widths.iter().sum();
    let joined = UnifiedTensor::empty_unpooled(ctx, &[rows, total], dtype);
    let stride = (total * bytes) as u64;
    let mut col = 0;
    for (part, width) in parts.iter().zip(widths) {
        let row = (width * bytes) as u64;
        ctx.copy_buffer_ranges(
            part.data.buffer(),
            joined.buffer(),
            row,
            (0..rows as u64).map(|r| (r * row, r * stride + col)),
        );
        col += row;
    }
    Some(joined)
}

/// The matrix `[rows, widths.sum()]` made of the matrices `parts` (each
/// `[rows, width]`) side by side, in the type of the parts.
fn concat_matrices(
    ctx: &WgpuContext,
    parts: &[&Tensor],
    rows: usize,
    widths: &[usize],
) -> Result<UnifiedTensor, String> {
    let total: usize = widths.iter().sum();
    let dtype = parts[0].data.dtype;
    let long_rows = matches!(dtype, DType::FP32 | DType::FP16)
        && total * dtype.size_bytes() >= DEVICE_JOIN_ROW_BYTES * parts.len();
    let joined = long_rows.then(|| join_on_device(ctx, parts, rows, widths));
    if let Some(joined) = joined.flatten() {
        // The caller drops the parts next. Without the wait their memory stays
        // in use until the queue is empty, for every layer at once.
        ctx.try_synchronize()
            .map_err(|e| format!("joining the weights failed: {e}"))?;
        return Ok(joined);
    }
    match dtype {
        DType::FP32 => {
            let words: Vec<Vec<f32>> = parts
                .iter()
                .map(|p| read_words(ctx, &p.data))
                .collect::<Result<_, _>>()?;
            let slices: Vec<(&[f32], usize)> = words
                .iter()
                .map(Vec::as_slice)
                .zip(widths.iter().copied())
                .collect();
            Ok(UnifiedTensor::new(
                ctx,
                &join_columns(rows, &slices),
                &[rows, total],
            ))
        }
        DType::FP16 => {
            let words: Vec<Vec<f32>> = parts
                .iter()
                .map(|p| read_words(ctx, &p.data))
                .collect::<Result<_, _>>()?;
            let halves: Vec<std::borrow::Cow<'_, [u16]>> = words
                .iter()
                .zip(widths)
                .map(|(w, &width)| words_as_halves(w, rows * width))
                .collect();
            let slices: Vec<(&[u16], usize)> = halves
                .iter()
                .map(|h| h.as_ref())
                .zip(widths.iter().copied())
                .collect();
            Ok(UnifiedTensor::from_f16_bits(
                ctx,
                &join_columns(rows, &slices),
                &[rows, total],
            ))
        }
        DType::Q4 => Err("a 4-bit weight cannot join a fused decode group".to_string()),
        DType::Q8 => Err("an 8-bit weight cannot join a fused decode group".to_string()),
    }
}

/// The scale `Linear` applies to its adapter: `alpha / rank`, with a value
/// within an epsilon of 1 taken as exactly 1.
pub(crate) fn lora_scale(alpha: f32, rank: usize) -> f32 {
    let scale = alpha / rank as f32;
    if (scale - 1.0).abs() <= f32::EPSILON {
        1.0
    } else {
        scale
    }
}

impl DecodeGroup {
    /// The group of `lins`, whose outputs have `widths`, or `Ok(None)` when
    /// they cannot be fused: a weight that is not a frozen f32 or f16 matrix
    /// of the width, weights of different types, biases on some of the
    /// projections only (or on any when `biased` is false), or adapters that
    /// are not on every projection or differ in rank or scale.
    fn build(
        ctx: &WgpuContext,
        lins: &[&Linear],
        widths: &[usize],
        biased: bool,
    ) -> Result<Option<Self>, String> {
        let Some(&rows) = lins[0].weight.data.shape.first() else {
            return Ok(None);
        };
        let dtype = lins[0].weight.data.dtype;
        // Packed 4-bit and 8-bit codes carry their scales beside them, so
        // they do not join column by column as f16 and f32 matrices do.
        let weights_fit = !matches!(dtype, DType::Q4 | DType::Q8)
            && lins.iter().zip(widths).all(|(l, &width)| {
                l.weight.data.dtype == dtype
                    && !l.weight.requires_grad
                    && l.half.is_none()
                    && l.weight.data.shape == [rows, width]
            });
        if rows == 0 || !weights_fit {
            return Ok(None);
        }
        let total: usize = widths.iter().sum();

        let bias = if lins.iter().all(|l| l.bias.is_none()) {
            None
        } else {
            let all: Option<Vec<&Tensor>> = lins.iter().map(|l| l.bias.as_ref()).collect();
            let fits = biased
                && all.as_ref().is_some_and(|all| {
                    all.iter()
                        .zip(widths)
                        .all(|(b, &width)| b.data.dtype == DType::FP32 && b.data.shape == [width])
                });
            let (true, Some(all)) = (fits, all) else {
                return Ok(None);
            };
            let words: Vec<Vec<f32>> = all
                .iter()
                .map(|b| read_words(ctx, &b.data))
                .collect::<Result<_, _>>()?;
            let joined: Vec<f32> = words.concat();
            Some(Tensor::frozen(
                ctx_arc(lins),
                UnifiedTensor::new(ctx, &joined, &[total]),
            ))
        };

        let lora = if lins.iter().all(|l| l.lora.is_none()) {
            None
        } else {
            let all: Option<Vec<_>> = lins.iter().map(|l| l.lora.as_ref()).collect();
            let Some(all) = all else {
                return Ok(None);
            };
            let rank = all[0].rank;
            let scale = lora_scale(all[0].alpha, rank);
            let fits = rank > 0
                && all.iter().zip(widths).all(|(l, &width)| {
                    l.rank == rank
                        && lora_scale(l.alpha, l.rank).to_bits() == scale.to_bits()
                        && l.a.data.dtype == DType::FP32
                        && l.b.data.dtype == DType::FP32
                        && l.a.data.shape == [rows, rank]
                        && l.b.data.shape == [rank, width]
                });
            if !fits {
                return Ok(None);
            }
            let a_words: Vec<Vec<f32>> = all
                .iter()
                .map(|l| read_words(ctx, &l.a.data))
                .collect::<Result<_, _>>()?;
            let a_parts: Vec<(&[f32], usize)> =
                a_words.iter().map(|w| (w.as_slice(), rank)).collect();
            let a = join_columns(rows, &a_parts);
            // B is block-diagonal: the rows of projection g, in its columns.
            let mut b = vec![0.0f32; all.len() * rank * total];
            let mut col = 0;
            for (g, (l, &width)) in all.iter().zip(widths).enumerate() {
                let words = read_words(ctx, &l.b.data)?;
                for j in 0..rank {
                    let to = (g * rank + j) * total + col;
                    b[to..to + width].copy_from_slice(&words[j * width..(j + 1) * width]);
                }
                col += width;
            }
            let count = all.len();
            Some(DecodeLora {
                a: Tensor::frozen(
                    ctx_arc(lins),
                    UnifiedTensor::new(ctx, &a, &[rows, count * rank]),
                ),
                b: Tensor::frozen(
                    ctx_arc(lins),
                    UnifiedTensor::new(ctx, &b, &[count * rank, total]),
                ),
                scale,
            })
        };

        let parts: Vec<&Tensor> = lins.iter().map(|l| &l.weight).collect();
        let weight = concat_matrices(ctx, &parts, rows, widths)?;
        Ok(Some(Self {
            weight: Tensor::frozen(ctx_arc(lins), weight),
            bias,
            lora,
            widths: widths.to_vec(),
        }))
    }

    /// The input width of the projections.
    fn input_size(&self) -> usize {
        self.weight.data.shape[0]
    }

    /// `x @ weight` (`[rows, in]` to `[rows, total]`), with the adapter when
    /// the group has one and adapters are on (inside
    /// [`without_adapters`](ferrotensor_autograd::without_adapters) the group
    /// is its base weights alone, as an unfused layer is). The bias is not
    /// added here.
    fn project(&self, engine: &ComputeEngine, x: &Tensor) -> Tensor {
        match self.lora.as_ref().filter(|_| adapters_enabled()) {
            Some(l) => Tensor::lora_matmul(x, &self.weight, (&l.a, &l.b), l.scale, engine),
            None => Tensor::matmul(x, &self.weight, engine),
        }
    }

    /// The projections as separate frozen weights, read back from the group.
    fn restore(&self, ctx: &Arc<WgpuContext>) -> Result<Vec<Tensor>, String> {
        let rows = self.input_size();
        let total: usize = self.widths.iter().sum();
        let words = read_words(ctx, &self.weight.data)?;
        let make = |data: UnifiedTensor| Tensor::frozen(ctx.clone(), data);
        match self.weight.data.dtype {
            DType::FP16 => {
                let halves = words_as_halves(&words, rows * total);
                Ok(split_columns(rows, &self.widths, &halves)
                    .iter()
                    .zip(&self.widths)
                    .map(|(part, &width)| {
                        make(UnifiedTensor::from_f16_bits(ctx, part, &[rows, width]))
                    })
                    .collect())
            }
            _ => Ok(split_columns(rows, &self.widths, &words)
                .iter()
                .zip(&self.widths)
                .map(|(part, &width)| make(UnifiedTensor::new(ctx, part, &[rows, width])))
                .collect()),
        }
    }
}

/// The context of the tensors of `lins`, as the handle `Tensor::frozen` takes.
fn ctx_arc(lins: &[&Linear]) -> Arc<WgpuContext> {
    lins[0].weight.ctx.clone()
}

impl Attention {
    /// Gives the layer a fused q, k and v group for decoding, or none when the
    /// layer cannot have one: a weight that is not frozen, f32 or f16, biases
    /// or adapters that differ between the three projections, a per-head norm
    /// (Qwen3), no RoPE (GPT-2), a fused training group, or a device that
    /// cannot build the split kernel. Returns whether the layer now runs
    /// fused.
    ///
    /// The group keeps the only copy of the three weights, as for
    /// [`enable_fused`](Self::enable_fused); call this once the adapters are
    /// final, because the group holds a copy of them. Calling it again
    /// returns `true` without changing anything.
    ///
    /// # Errors
    ///
    /// When a GPU readback fails.
    pub fn enable_fused_decode(
        &mut self,
        ctx: &Arc<WgpuContext>,
        engine: &ComputeEngine,
    ) -> Result<bool, String> {
        if self.fused.decode.get().is_some() {
            return Ok(true);
        }
        if self.fused.get().is_some()
            || self.q_norm.is_some()
            || self.k_norm.is_some()
            || !self.rope
            || self.rotary_dim != self.head_dim
            || self.alibi.is_some()
            || !engine.fused_decode_ready(ctx)
        {
            return Ok(false);
        }
        let q = self.n_heads * self.head_dim;
        let kv = self.num_kv_heads * self.head_dim;
        let group = DecodeGroup::build(
            ctx,
            &[&self.q_proj, &self.k_proj, &self.v_proj],
            &[q, kv, kv],
            true,
        )?;
        let Some(group) = group else {
            return Ok(false);
        };
        let gone = placeholder(ctx);
        self.q_proj.weight = gone.clone();
        self.k_proj.weight = gone.clone();
        self.v_proj.weight = gone;
        self.fused.decode.set(Rc::new(group));
        Ok(true)
    }

    /// The q, k and v layers for a pass without the fused decode group: the
    /// layer's own, or, when their weights live in the group, copies with the
    /// weights taken back out of it.
    pub(crate) fn decode_unfused_qkv(&self, ctx: &Arc<WgpuContext>) -> Option<[Linear; 3]> {
        let weights = self.fused.decode.restored(ctx)?;
        let [q, k, v] = weights.as_slice() else {
            return None;
        };
        Some([
            with_weight(&self.q_proj, q),
            with_weight(&self.k_proj, k),
            with_weight(&self.v_proj, v),
        ])
    }

    /// The group, when it can serve `x`: a pass that carries no gradient,
    /// whose weights are still frozen.
    pub(crate) fn decode_group_for(&self, x: &Tensor) -> Option<Rc<DecodeGroup>> {
        if !self.rope || self.rotary_dim != self.head_dim || self.alibi.is_some() {
            return None;
        }
        let group = self.fused.decode.get()?;
        let frozen = !self.q_proj.weight.requires_grad
            && !self.k_proj.weight.requires_grad
            && !self.v_proj.weight.requires_grad;
        let fits =
            matches!(x.data.shape.as_slice(), [1, _, hidden] if *hidden == group.input_size());
        (frozen && fits && !x.requires_grad && x.data.dtype == DType::FP32).then_some(group)
    }

    /// The q, k and v of `x` (`[1, seq, hidden]`, first token at `pos`), with
    /// q and k rotated, from the fused group: one matvec and one kernel in
    /// place of three matvecs and two rotations. `None` when the kernel
    /// refuses the call, before any work has been recorded.
    pub(crate) fn decode_qkv(
        &self,
        engine: &ComputeEngine,
        group: &DecodeGroup,
        x: &Tensor,
        pos: usize,
    ) -> Option<[UnifiedTensor; 3]> {
        let ctx = &x.ctx;
        let seq = x.data.shape[1];
        let q_width = self.n_heads * self.head_dim;
        let kv_width = self.num_kv_heads * self.head_dim;
        let qkv = group.project(engine, &Tensor::reshape_2d(x));
        let q = UnifiedTensor::empty(ctx, &[1, seq, q_width]);
        let k = UnifiedTensor::empty(ctx, &[1, seq, kv_width]);
        let v = UnifiedTensor::empty(ctx, &[1, seq, kv_width]);
        let split = QkvSplit {
            head_dim: self.head_dim,
            q_width,
            kv_width,
            rows: seq,
            pos,
            theta: self.rope_theta,
            inv_freq: self.rope_inv_freq.as_ref(),
            bias: group.bias.as_ref().map(|b| &*b.data),
        };
        if let Err(e) = engine.rope_qkv_split(ctx, &qkv.data, &split, (&q, &k, &v)) {
            log::warn!("the fused q, k and v split refused its input, running unfused: {e}");
            return None;
        }
        Some([q, k, v])
    }

    /// [`decode_qkv`](Self::decode_qkv) that writes the rotated keys and the
    /// values into rows `pos` onward of the cache `(key, value)` instead of
    /// returning them, and returns only the rotated q. `None` when the cache
    /// is not one the kernel writes or the kernel refuses the call, before
    /// any work has been recorded.
    pub(crate) fn decode_qkv_cached(
        &self,
        engine: &ComputeEngine,
        group: &DecodeGroup,
        x: &Tensor,
        pos: usize,
        (key, value): (&UnifiedTensor, &UnifiedTensor),
    ) -> Option<UnifiedTensor> {
        let ctx = &x.ctx;
        let seq = x.data.shape[1];
        let q_width = self.n_heads * self.head_dim;
        let kv_width = self.num_kv_heads * self.head_dim;
        if !engine.rope_qkv_cache_ready(ctx, (key, value), kv_width) {
            return None;
        }
        let qkv = group.project(engine, &Tensor::reshape_2d(x));
        let q = UnifiedTensor::empty(ctx, &[1, seq, q_width]);
        let split = QkvSplit {
            head_dim: self.head_dim,
            q_width,
            kv_width,
            rows: seq,
            pos,
            theta: self.rope_theta,
            inv_freq: self.rope_inv_freq.as_ref(),
            bias: group.bias.as_ref().map(|b| &*b.data),
        };
        if let Err(e) = engine.rope_qkv_split_cached(ctx, &qkv.data, &split, &q, (key, value)) {
            log::warn!("the fused q, k and v split with the cache write refused its input: {e}");
            return None;
        }
        Some(q)
    }
}

impl MLP {
    /// Gives the layer a fused gate and up group for decoding, or none when
    /// the layer cannot have one (no gate, a bias, weights that are not
    /// frozen, f32 or f16 of the same shape, adapters that differ, a fused
    /// training group, or a device that cannot build the split kernel).
    /// Returns whether the layer now runs fused. As for
    /// [`Attention::enable_fused_decode`], the group keeps the only copy of
    /// the two weights.
    ///
    /// # Errors
    ///
    /// When a GPU readback fails.
    pub fn enable_fused_decode(
        &mut self,
        ctx: &Arc<WgpuContext>,
        engine: &ComputeEngine,
    ) -> Result<bool, String> {
        if self.fused.decode.get().is_some() {
            return Ok(true);
        }
        if self.act != crate::family::Act::Silu {
            return Ok(false);
        }
        let Some(gate_proj) = &self.gate_proj else {
            return Ok(false);
        };
        if self.fused.get().is_some() || !engine.fused_decode_ready(ctx) {
            return Ok(false);
        }
        let Some(&inter) = gate_proj.weight.data.shape.get(1) else {
            return Ok(false);
        };
        let group = DecodeGroup::build(ctx, &[gate_proj, &self.up_proj], &[inter, inter], false)?;
        let Some(group) = group else {
            return Ok(false);
        };
        let gone = placeholder(ctx);
        if let Some(gate_proj) = &mut self.gate_proj {
            gate_proj.weight = gone.clone();
        }
        self.up_proj.weight = gone;
        self.fused.decode.set(Rc::new(group));
        Ok(true)
    }

    /// The gate and up layers for a pass without the fused decode group: the
    /// layer's own, or, when their weights live in the group, copies with the
    /// weights taken back out of it.
    pub(crate) fn decode_unfused_gate_up(&self, ctx: &Arc<WgpuContext>) -> Option<[Linear; 2]> {
        let weights = self.fused.decode.restored(ctx)?;
        let [gate, up] = weights.as_slice() else {
            return None;
        };
        Some([
            with_weight(self.gate_proj.as_ref()?, gate),
            with_weight(&self.up_proj, up),
        ])
    }

    /// The feed-forward of `input` through the fused group, or `None` when the
    /// group cannot serve it (a pass that carries a gradient, weights that
    /// are no longer frozen, a shape the group does not take, or a kernel
    /// that refuses the call, which happens before any work is recorded).
    pub(crate) fn forward_decode_fused(
        &self,
        engine: &ComputeEngine,
        input: &Tensor,
    ) -> Option<Tensor> {
        let gated = self.decode_gated(engine, input)?;
        Some(self.down_proj.forward(engine, &gated))
    }

    /// `silu(gate(input)) * up(input)` through the fused group, the input of
    /// the down projection, or `None` in the cases of
    /// [`forward_decode_fused`](Self::forward_decode_fused).
    fn decode_gated(&self, engine: &ComputeEngine, input: &Tensor) -> Option<Tensor> {
        if self.act != crate::family::Act::Silu {
            return None;
        }
        let group = self.fused.decode.get()?;
        let gate = self.gate_proj.as_ref()?;
        let shape = input.data.shape.clone();
        let rows = match shape.as_slice() {
            [rows, _] => *rows,
            [batch, seq, _] => batch * seq,
            _ => return None,
        };
        let fits = shape.last() == Some(&group.input_size())
            && input.data.dtype == DType::FP32
            && !input.requires_grad
            && !gate.weight.requires_grad
            && !self.up_proj.weight.requires_grad;
        if !fits {
            return None;
        }
        let ctx = &input.ctx;
        let inter = group.widths[0];
        let gate_up = group.project(engine, &Tensor::reshape_2d(input));
        let mut out_shape = shape;
        if let Some(last) = out_shape.last_mut() {
            *last = inter;
        }
        let out = UnifiedTensor::empty(ctx, &out_shape);
        if let Err(e) = engine.silu_gate_split(ctx, &gate_up.data, &out, (rows, inter)) {
            log::warn!("the fused gate and up split refused its input, running unfused: {e}");
            return None;
        }
        Some(Tensor::frozen(ctx.clone(), out))
    }

    /// `residual + feed_forward(normed)`, where `normed` is the normalized
    /// `residual`.
    ///
    /// With `in_place` the down projection of a decode step adds its product
    /// into the buffer of `residual` and the result is `residual` itself,
    /// with no tensor of the projection and no add. The caller promises that
    /// nothing else uses `residual` afterwards and that no gradient is
    /// recorded. The fold runs only for one token through the fused decode
    /// group, with a down projection [`Linear::can_accumulate`] accepts;
    /// otherwise this is [`forward`](Self::forward) followed by
    /// [`Tensor::add`].
    pub(crate) fn forward_residual(
        &self,
        engine: &ComputeEngine,
        (normed, residual): (&Tensor, &Tensor),
        in_place: bool,
    ) -> Tensor {
        let one_token = matches!(normed.data.shape.as_slice(), [1, 1, _]);
        if in_place
            && one_token
            && self.fused.decode.residual_fold()
            && self.down_proj.can_accumulate()
        {
            if let Some(gated) = self.decode_gated(engine, normed) {
                self.down_proj
                    .accumulate_decode(engine, &gated, &residual.data);
                return residual.clone();
            }
        }
        Tensor::add(residual, &self.forward(engine, normed), engine)
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn joined_columns_split_back() {
        let a = [1, 2, 3, 4, 5, 6]; // 2 rows of 3
        let b = [7, 8, 9, 10]; // 2 rows of 2
        let joined = join_columns(2, &[(&a[..], 3), (&b[..], 2)]);
        assert_eq!(joined, [1, 2, 3, 7, 8, 4, 5, 6, 9, 10]);
        let parts = split_columns(2, &[3, 2], &joined);
        assert_eq!(parts, vec![a.to_vec(), b.to_vec()]);
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn weights_joined_on_the_device_keep_every_bit() {
        let ctx = Arc::new(pollster::block_on(WgpuContext::new()));
        let bits = |t: &UnifiedTensor| -> Vec<u32> {
            let words = read_words(&ctx, t).expect("the weight reads back");
            words.into_iter().map(f32::to_bits).collect()
        };
        // An odd f16 width cannot be copied in whole words, so the host joins.
        for (rows, widths, halves_copied) in [
            (5, vec![6, 2, 2], true),
            (3, vec![4, 4], true),
            (4, vec![3, 1, 1], false),
            (3, vec![4096, 2048, 2048], true),
        ] {
            let total: usize = widths.iter().sum();
            let whole: Vec<u16> = (0..rows * total)
                .map(|i| 0x3c00 + (i % 0x3000) as u16)
                .collect();
            let halves = split_columns(rows, &widths, &whole);
            let tensors = |make: &dyn Fn(&[u16], usize) -> UnifiedTensor| -> Vec<Tensor> {
                let both = halves.iter().zip(&widths);
                both.map(|(part, &width)| Tensor::frozen(ctx.clone(), make(part, width)))
                    .collect()
            };
            let floats =
                |part: &[u16]| -> Vec<f32> { part.iter().map(|&h| f32::from(h)).collect() };
            let half =
                tensors(&|part, width| UnifiedTensor::from_f16_bits(&ctx, part, &[rows, width]));
            let full =
                tensors(&|part, width| UnifiedTensor::new(&ctx, &floats(part), &[rows, width]));
            for (parts, want, copied) in [
                (
                    &half,
                    UnifiedTensor::from_f16_bits(&ctx, &whole, &[rows, total]),
                    halves_copied,
                ),
                (
                    &full,
                    UnifiedTensor::new(&ctx, &floats(&whole), &[rows, total]),
                    true,
                ),
            ] {
                let parts: Vec<&Tensor> = parts.iter().collect();
                let joined = join_on_device(&ctx, &parts, rows, &widths);
                assert_eq!(joined.is_some(), copied);
                let whole = concat_matrices(&ctx, &parts, rows, &widths).expect("the parts join");
                for got in joined.iter().chain([&whole]) {
                    assert_eq!((&got.shape, got.dtype), (&want.shape, want.dtype));
                    assert_eq!(bits(got), bits(&want), "{rows} rows of {widths:?}");
                }
            }
        }
    }

    #[test]
    fn halves_are_read_low_half_first() {
        let words = [
            f32::from_bits(0x2222_1111),
            f32::from_bits(0x4444_3333),
            f32::from_bits(0x0000_5555),
        ];
        let halves = words_as_halves(&words, 5);
        assert_eq!(&*halves, &[0x1111, 0x2222, 0x3333, 0x4444, 0x5555]);
    }

    #[test]
    fn the_adapter_scale_snaps_to_one() {
        assert_eq!(lora_scale(8.0, 8).to_bits(), 1.0f32.to_bits());
        assert_eq!(lora_scale(8.0, 4).to_bits(), 2.0f32.to_bits());
        assert_eq!(lora_scale(1.0, 3).to_bits(), (1.0f32 / 3.0).to_bits());
    }
}
