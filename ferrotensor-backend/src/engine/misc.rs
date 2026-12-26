//! Top-k and argmax selection, depthwise 1-D convolution, and the embedding
//! lookup with its gradient.

use super::{grid, groups64, uniform, ComputeEngine};
use crate::{DType, UnifiedTensor, WgpuContext};

impl ComputeEngine {
    /// Writes the indices of the `k` largest values of `input`, largest first,
    /// as `u32`s into `out_idx`. Runs as one workgroup of 256 threads; meant for
    /// sampling from one logits vector. `input` is f32, or f16 activations.
    pub fn top_k(&self, ctx: &WgpuContext, input: &UnifiedTensor, out_idx: &UnifiedTensor, k: u32) {
        let store = self.store(&[input], &[]);
        let len = input.shape.iter().product::<usize>() as u32;
        let params = uniform(ctx, bytemuck::cast_slice(&[k, len, 0, 0]));
        self.run_act(
            ctx,
            store,
            &self.top_k,
            &[(0, input.buffer()), (1, out_idx.buffer()), (2, &params)],
            None,
            (1, 1, 1),
        );
    }

    /// Writes, as a `u32` per row into `out_idx`, the index of the largest
    /// value in each row (last dimension) of `input`, in the order of
    /// `f32::total_cmp` with the last index winning ties, as
    /// `ferrotensor_loader::argmax` picks a greedy token. `input` is f32, or
    /// f16 activations, whose halves are ordered the same way.
    pub fn argmax_rows(&self, ctx: &WgpuContext, input: &UnifiedTensor, out_idx: &UnifiedTensor) {
        let len = input.shape.last().map_or(1, |&len| len.max(1));
        let rows = input.shape.iter().product::<usize>() / len;
        let store = self.store(&[input], &[]);
        let params = uniform(ctx, bytemuck::cast_slice(&[len as u32]));
        self.run_act(
            ctx,
            store,
            &self.argmax_rows,
            &[(0, input.buffer()), (1, out_idx.buffer()), (2, &params)],
            None,
            grid(rows as u32),
        );
    }

    /// Depthwise 1-D convolution with kernel size 3 and padding 1:
    /// `out[d, s] = bias[d] + sum_k weight[d, k] * input[d, s + k - 1]`, with
    /// `input`/`out` `[dim, seq_len]`, `weight` `[dim, 3]` and `bias` `[dim]`.
    pub fn conv1d(
        &self,
        ctx: &WgpuContext,
        input: &UnifiedTensor,
        weight: &UnifiedTensor,
        bias: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        let dim = weight.shape[0];
        let seq_len = input.shape[input.shape.len() - 1];
        let store = self.store(&[input, out], &[weight, bias]);
        let params = uniform(ctx, bytemuck::cast_slice(&[dim as u32, seq_len as u32]));
        self.run_act(
            ctx,
            store,
            &self.conv1d,
            &[
                (0, input.buffer()),
                (1, weight.buffer()),
                (2, out.buffer()),
                (3, bias.buffer()),
                (4, &params),
            ],
            None,
            groups64(dim * seq_len),
        );
    }

    /// Gradients of [`conv1d`](Self::conv1d) with respect to `input`,
    /// `weight` and `bias`, given the output gradient `grad_out`. Each
    /// gradient has the shape of the tensor it belongs to. Writes only the
    /// first `dim * seq_len` elements of `grad_input`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d_backward(
        &self,
        ctx: &WgpuContext,
        input: &UnifiedTensor,
        weight: &UnifiedTensor,
        grad_out: &UnifiedTensor,
        grad_input: &UnifiedTensor,
        grad_weight: &UnifiedTensor,
        grad_bias: &UnifiedTensor,
    ) {
        let dim = weight.shape[0];
        let seq_len = input.shape[input.shape.len() - 1];
        let store = self.store(
            &[input, grad_out, grad_input],
            &[weight, grad_weight, grad_bias],
        );
        let params = uniform(ctx, bytemuck::cast_slice(&[dim as u32, seq_len as u32]));
        self.run_act(
            ctx,
            store,
            &self.conv1d_bw,
            &[
                (0, input.buffer()),
                (1, weight.buffer()),
                (2, grad_out.buffer()),
                (3, grad_input.buffer()),
                (4, grad_weight.buffer()),
                (5, grad_bias.buffer()),
                (6, &params),
            ],
            None,
            grid(dim as u32),
        );
    }

    /// Writes into `out` (`[n, hidden]`) the rows of `table` (`[vocab,
    /// hidden]`) named by `ids`, `n` ids stored as `u32`s; an id outside the
    /// table gives a row of zeros. An f32 `table`, a parameter, fills an f32
    /// or an f16 `out`; an f16 `table`, rows of activations, fills an f16
    /// `out`.
    pub fn embedding_gather(
        &self,
        ctx: &WgpuContext,
        table: &UnifiedTensor,
        ids: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        let n = out.shape.iter().product::<usize>();
        let (vocab, hidden) = (table.shape[0], table.shape[1]);
        if n == 0 || hidden == 0 {
            return;
        }
        // A table of halves holds activations and has its own kernel; an f32
        // one is read by the kernel of whichever module `out` picks.
        let (kernel, store) = if table.dtype == DType::FP16 {
            (&self.act16.gather_rows, self.store(&[table, out], &[]))
        } else {
            (&self.emb_gather, self.store(&[out], &[table]))
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[hidden as u32, vocab as u32, n as u32, 0]),
        );
        self.run_act(
            ctx,
            store,
            kernel,
            &[
                (0, table.buffer()),
                (1, ids.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            None,
            groups64(n),
        );
    }

    /// Whether a `[rows, width]` f32 matrix fits in one buffer and one storage
    /// binding of the device, which the output of
    /// [`pack_columns`](Self::pack_columns) needs. Its sources can fit when it
    /// does not.
    #[doc(hidden)]
    #[must_use]
    pub fn pack_columns_fits(ctx: &WgpuContext, rows: usize, width: usize) -> bool {
        Self::matrix_fits(ctx, rows, width, 4)
    }

    /// Whether `rows * width` values of `bytes` bytes each fit in one buffer
    /// and one storage binding of the device.
    fn matrix_fits(ctx: &WgpuContext, rows: usize, width: usize, bytes: usize) -> bool {
        let limits = ctx.device.limits();
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        rows.checked_mul(width)
            .and_then(|n| n.checked_mul(bytes))
            .is_some_and(|bytes| bytes as u64 <= most)
    }

    /// Writes the `[rows, w]` matrices of `sources` side by side into `out`
    /// (`[rows, w_0 + w_1 + ...]`): the matrix that
    /// [`FusedA::Sources`](crate::FusedA::Sources) reads them as in place.
    /// The sources and `out` are all f32, or all f16 activations.
    ///
    /// # Errors
    ///
    /// When `sources` holds no matrix or more than four, when a source or
    /// `out` is not a 2-D matrix of one of those types with `out`'s row count,
    /// when a source has no columns, when `out`'s width is not the sum of
    /// theirs, when `out` shares its buffer with a source, when it is larger
    /// than one storage binding of the device, or when it is f16 and the
    /// device has no `SHADER_F16`.
    pub fn pack_columns(
        &self,
        ctx: &WgpuContext,
        sources: &[&UnifiedTensor],
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        let (Some(&first), true) = (sources.first(), sources.len() <= 4) else {
            return Err(format!(
                "pack_columns takes 1 to 4 sources, got {}",
                sources.len()
            ));
        };
        let &[rows, width] = out.shape.as_slice() else {
            return Err(format!(
                "pack_columns: out must be 2-D, got {:?}",
                out.shape
            ));
        };
        // The type of the sources and of `out`, its name and its size.
        let (want, kind, bytes) = match out.dtype {
            DType::FP16 => (DType::FP16, "f16", 2),
            _ => (DType::FP32, "f32", 4),
        };
        let mut ends = [0u32; 4];
        let mut end = 0usize;
        for (slot, source) in ends.iter_mut().zip(sources) {
            match source.shape.as_slice() {
                &[r, w] if r == rows && w > 0 && source.dtype == want => end += w,
                shape => {
                    return Err(format!(
                        "pack_columns: every source must be {kind} [{rows}, w] with w > 0, got {shape:?} {:?}",
                        source.dtype
                    ))
                }
            }
            *slot = u32::try_from(end).map_err(|_| "pack_columns: too wide".to_string())?;
        }
        if end != width || out.dtype != want {
            return Err(format!(
                "pack_columns: out must be {kind} [{rows}, {end}], got {:?} {:?}",
                out.shape, out.dtype
            ));
        }
        let store = self
            .store_of(&[out], &[])
            .map_err(|why| format!("pack_columns: {why}"))?;
        if sources.iter().any(|s| s.buffer() == out.buffer()) {
            return Err("pack_columns: out shares its buffer with a source".into());
        }
        if !Self::matrix_fits(ctx, rows, width, bytes) {
            return Err(format!(
                "pack_columns: [{rows}, {width}] is larger than a storage binding of this device"
            ));
        }
        let last = ends[sources.len() - 1];
        for slot in ends.iter_mut().skip(sources.len()) {
            *slot = last;
        }
        let n = rows * width;
        let count = u32::try_from(n).map_err(|_| "pack_columns: too many elements".to_string())?;
        if count == 0 {
            return Ok(());
        }
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                rows as u32,
                width as u32,
                0,
                0,
                ends[0],
                ends[1],
                ends[2],
                ends[3],
            ]),
        );
        let source = |i: usize| sources.get(i).copied().unwrap_or(first).buffer();
        self.run_act(
            ctx,
            store,
            &self.pack_cols,
            &[
                (0, source(0)),
                (1, source(1)),
                (2, source(2)),
                (3, source(3)),
                (4, out.buffer()),
                (5, &params),
            ],
            None,
            groups64(n),
        );
        Ok(())
    }

    /// Writes into `table_grad` (`[vocab, hidden]`) the gradient of
    /// [`embedding_gather`](Self::embedding_gather): each row is the sum, in
    /// position order, of the rows of `grad` (`[n, hidden]`) whose id it is,
    /// and zero for a row no position looked up. `index` is the `u32` layout
    /// [`embedding_scatter_index`](Self::embedding_scatter_index) builds from
    /// the ids, with `slots` unique ids. An f16 `grad` adds into an f32
    /// `table_grad`, a parameter gradient, or into an f16 one, the gradient of
    /// activations.
    pub fn embedding_scatter(
        &self,
        ctx: &WgpuContext,
        grad: &UnifiedTensor,
        index: &UnifiedTensor,
        slots: usize,
        table_grad: &UnifiedTensor,
    ) {
        let (vocab, hidden) = (table_grad.shape[0], table_grad.shape[1]);
        if vocab == 0 || hidden == 0 {
            return;
        }
        let (kernel, store) = if table_grad.dtype == DType::FP16 {
            (
                &self.act16.scatter_rows,
                self.store(&[grad, table_grad], &[]),
            )
        } else {
            (&self.emb_scatter, self.store(&[grad], &[table_grad]))
        };
        let values = vocab * hidden;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[hidden as u32, vocab as u32, slots as u32, values as u32]),
        );
        self.run_act(
            ctx,
            store,
            kernel,
            &[
                (0, grad.buffer()),
                (1, index.buffer()),
                (2, table_grad.buffer()),
                (3, &params),
            ],
            None,
            groups64(values),
        );
    }

    /// The index [`embedding_scatter`](Self::embedding_scatter) reads for the
    /// looked-up `ids` of a `vocab`-row table, and its number of unique
    /// in-table ids: per table row the slot of its id or `u32::MAX`, the
    /// start of each slot's positions (one more entry than slots), then the
    /// positions grouped by slot in ascending order. Ids outside the table
    /// get no slot.
    pub fn embedding_scatter_index(ids: &[u32], vocab: usize) -> (Vec<u32>, usize) {
        let mut slot_of_row = vec![u32::MAX; vocab];
        let mut counts: Vec<u32> = Vec::new();
        for &id in ids {
            if let Some(slot) = slot_of_row.get_mut(id as usize) {
                if *slot == u32::MAX {
                    *slot = counts.len() as u32;
                    counts.push(0);
                }
                counts[*slot as usize] += 1;
            }
        }
        let slots = counts.len();
        let mut index = slot_of_row;
        index.reserve(slots + 1 + ids.len());
        let mut start = 0u32;
        for &count in &counts {
            index.push(start);
            start += count;
        }
        index.push(start);
        let mut next: Vec<u32> = index[vocab..vocab + slots].to_vec();
        index.resize(vocab + slots + 1 + start as usize, 0);
        let positions = vocab + slots + 1;
        // Walking the ids in position order keeps each slot's positions
        // ascending, the order the host scatter-add sums them in.
        for (position, &id) in ids.iter().enumerate() {
            let row = id as usize;
            if row < vocab {
                let at = &mut next[index[row] as usize];
                index[positions + *at as usize] = position as u32;
                *at += 1;
            }
        }
        (index, slots)
    }
}
