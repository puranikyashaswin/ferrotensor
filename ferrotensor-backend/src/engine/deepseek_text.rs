//! What stands between the matrix products of DeepSeek-V4.1-Flash's layers (see
//! deepseek_text.wgsl): the copies of the residual stream, attention over positions that a
//! table names, the pooled store with its index, the rounding of what a cache holds, and
//! the gate of the n-gram lookups.

use super::{grid, immediate_params, uniform, Arg, ComputeEngine, Kernel, Params};
use crate::{DType, UnifiedTensor, WgpuContext};

const MAX_DISPATCH_DIM: usize = 65_535;

fn grid_1d(what: &str, groups: usize) -> Result<(u32, u32, u32), String> {
    if groups > MAX_DISPATCH_DIM * MAX_DISPATCH_DIM {
        return Err(format!(
            "{what}: {groups} workgroups exceed the WebGPU 2D grid limit"
        ));
    }
    Ok(grid(groups as u32))
}

fn grid_64(what: &str, items: usize) -> Result<(u32, u32, u32), String> {
    grid_1d(what, items.div_ceil(64))
}

fn grid_2d_rows(what: &str, x: usize, rows: usize) -> Result<(u32, u32, u32), String> {
    if x > MAX_DISPATCH_DIM {
        return Err(format!(
            "{what}: {x} workgroups on x exceed the {MAX_DISPATCH_DIM} grid limit"
        ));
    }
    if rows <= MAX_DISPATCH_DIM {
        return Ok((x as u32, rows as u32, 1));
    }
    let z = rows.div_ceil(MAX_DISPATCH_DIM);
    if z > MAX_DISPATCH_DIM {
        return Err(format!(
            "{what}: {rows} rows exceed the WebGPU 2D row grid limit"
        ));
    }
    Ok((x as u32, MAX_DISPATCH_DIM as u32, z as u32))
}

fn f32_bytes(elems: usize, what: &str) -> Result<u64, String> {
    (elems as u64)
        .checked_mul(4)
        .ok_or_else(|| format!("{what}: byte size overflow"))
}

fn holds(name: &str, t: &UnifiedTensor, want: usize) -> Result<(), String> {
    let got = t.shape.iter().product::<usize>();
    if t.dtype != DType::FP32 || got != want {
        return Err(format!(
            "{name} must be {want} f32 values, got {got} {:?}",
            t.dtype
        ));
    }
    Ok(())
}

fn to_u32(n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"))
}

/// Copies of the residual stream.
pub const DEEPSEEK_COPIES: usize = 4;

/// Numbers that steer a sublayer, for each row: [`DEEPSEEK_COPIES`] weights that merge the
/// copies, as many for the sublayer's output, and the matrix that mixes the copies.
pub const DEEPSEEK_MIXES: usize = (2 + DEEPSEEK_COPIES) * DEEPSEEK_COPIES;

/// The most positions that a query reads.
pub const DEEPSEEK_PLACES: usize = 1024;

/// An unused place in the table of [`ComputeEngine::deepseek_attend`].
pub const DEEPSEEK_NO_POSITION: u32 = u32::MAX;

/// With this bit an entry of that table is a position of the store and not of the window.
pub const DEEPSEEK_IN_STORE: u32 = 1 << 31;

fn source() -> String {
    include_str!("../shaders/deepseek_text.wgsl").to_string()
}

/// The kernels of one engine.
pub(super) struct DeepseekTextKernels {
    mixes: Kernel,
    merge: Kernel,
    spread: Kernel,
    turn: Kernel,
    attend: Kernel,
    round: Kernel,
    scores: Kernel,
    pool: Kernel,
    lookup: Kernel,
}

/// Rows of the residual stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeepseekStream {
    /// Rows, one a token.
    pub rows: usize,
    /// Values of a copy.
    pub dim: usize,
    /// The epsilon under the root of a mean square.
    pub eps: f32,
}

/// Vectors whose last values [`ComputeEngine::deepseek_turn`] turns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeepseekVectors {
    /// Rows, each with angles of its own.
    pub rows: usize,
    /// Vectors of a row, such as its heads.
    pub each: usize,
    /// Values of a vector.
    pub dim: usize,
    /// The values at its end that are turned, neighbours as a pair.
    pub turned: usize,
}

/// The formats that the cache and the index are rounded to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepseekRounding {
    /// FP8 (E4M3), a power of two for every 32 values: the keys of the window.
    Fp8,
    /// FP4 (E2M1), a power of two for every 32 values: the index.
    Fp4,
    /// FP4, an FP8 value for every 16 values: the pooled store.
    Fp4ByFp8,
}

impl ComputeEngine {
    /// The kernels, compiled on the first call.
    fn deepseek_text_kernels(&self, ctx: &WgpuContext) -> Result<&DeepseekTextKernels, String> {
        let compile = || {
            let mut src = source();
            if self.immediates {
                src = immediate_params(&src);
            }
            let checks = ctx.shader_checks();
            let module = ctx.catch_errors(|| checks.module(&ctx.device, "deepseek_text", src))?;
            let kernel = |name| Kernel::new(ctx, &module, name);
            ctx.catch_errors(|| DeepseekTextKernels {
                mixes: kernel("dt_mixes"),
                merge: kernel("dt_merge"),
                spread: kernel("dt_spread"),
                turn: kernel("dt_turn"),
                attend: kernel("dt_attend"),
                round: kernel("dt_round"),
                scores: kernel("dt_scores"),
                pool: kernel("dt_pool"),
                lookup: kernel("dt_lookup"),
            })
        };
        let compiled = self.deepseek_text.get_or_init(compile).as_ref();
        compiled.map_err(|e| {
            format!("this device cannot build the kernels of DeepSeek's text model: {e}")
        })
    }

    /// The numbers that steer a sublayer, [`DEEPSEEK_MIXES`] for each row of `stream`
    /// (`[rows, copies, dim]`): its projection with `projection` (`[DEEPSEEK_MIXES,
    /// copies * dim]`), over the row's root mean square, times 3 scales and plus an offset
    /// each (`coefficients`: the scales, a 0, the offsets), then two sigmoids and `rounds`
    /// rounds that make the mixing matrix's rows and columns add up to 1.
    ///
    /// # Errors
    /// When a tensor has the wrong size and when this device cannot build the kernel.
    /// Nothing is recorded then. The other calls fail for the same reasons.
    pub fn deepseek_mixes(
        &self,
        ctx: &WgpuContext,
        s: &DeepseekStream,
        stream: &UnifiedTensor,
        (projection, coefficients): (&UnifiedTensor, &UnifiedTensor),
        (rounds, eps): (usize, f32),
    ) -> Result<UnifiedTensor, String> {
        let all = DEEPSEEK_COPIES
            .checked_mul(s.dim)
            .ok_or_else(|| "deepseek_mixes: dim overflow".to_string())?;
        let stream_elems = s
            .rows
            .checked_mul(all)
            .ok_or_else(|| "deepseek_mixes: stream size overflow".to_string())?;
        let proj_elems = DEEPSEEK_MIXES
            .checked_mul(all)
            .ok_or_else(|| "deepseek_mixes: projection size overflow".to_string())?;
        let out_elems = s
            .rows
            .checked_mul(DEEPSEEK_MIXES)
            .ok_or_else(|| "deepseek_mixes: output size overflow".to_string())?;
        holds("the stream", stream, stream_elems)?;
        holds("the projection", projection, proj_elems)?;
        holds("the coefficients", coefficients, 4 + DEEPSEEK_MIXES)?;
        ctx.check_storage_buffer(stream.buffer(), "deepseek_mixes stream")?;
        ctx.check_storage_buffer(projection.buffer(), "deepseek_mixes projection")?;
        ctx.check_storage_buffer(coefficients.buffer(), "deepseek_mixes coefficients")?;
        ctx.check_storage_binding_bytes(
            f32_bytes(out_elems, "deepseek_mixes output")?,
            "deepseek_mixes output",
        )?;
        let out = UnifiedTensor::empty(ctx, &[s.rows, DEEPSEEK_MIXES]);
        let groups = grid_1d("deepseek_mixes", s.rows)?;
        let words = [to_u32(s.rows)?, to_u32(all / 4)?, to_u32(rounds)?, 0];
        let params = params(ctx, words, [s.eps.to_bits(), eps.to_bits(), 0, 0]);
        self.run(
            ctx,
            &self.deepseek_text_kernels(ctx)?.mixes,
            &[
                (0, &params),
                (1, stream.buffer()),
                (2, projection.buffer()),
                (4, coefficients.buffer()),
                (7, out.buffer()),
            ],
            groups,
        );
        Ok(out)
    }

    /// The input of a sublayer: the copies of `stream` merged with the first numbers of
    /// `mixes`, which come from the sublayer before, over their root mean square and times
    /// `weight` (`[dim]`): `[rows, dim]`.
    ///
    /// # Errors
    /// As [`deepseek_mixes`](Self::deepseek_mixes).
    pub fn deepseek_merge(
        &self,
        ctx: &WgpuContext,
        s: &DeepseekStream,
        stream: &UnifiedTensor,
        (mixes, weight): (&UnifiedTensor, &UnifiedTensor),
    ) -> Result<UnifiedTensor, String> {
        if !s.dim.is_multiple_of(4) {
            return Err(format!("stream dim {} must be a multiple of 4", s.dim));
        }
        let stream_elems = s
            .rows
            .checked_mul(DEEPSEEK_COPIES)
            .and_then(|n| n.checked_mul(s.dim))
            .ok_or_else(|| "deepseek_merge: stream size overflow".to_string())?;
        let mixes_elems = s
            .rows
            .checked_mul(DEEPSEEK_MIXES)
            .ok_or_else(|| "deepseek_merge: mixes size overflow".to_string())?;
        let out_elems = s
            .rows
            .checked_mul(s.dim)
            .ok_or_else(|| "deepseek_merge: output size overflow".to_string())?;
        holds("the stream", stream, stream_elems)?;
        holds("the mixes", mixes, mixes_elems)?;
        holds("the norm", weight, s.dim)?;
        ctx.check_storage_buffer(stream.buffer(), "deepseek_merge stream")?;
        ctx.check_storage_buffer(weight.buffer(), "deepseek_merge weight")?;
        ctx.check_storage_buffer(mixes.buffer(), "deepseek_merge mixes")?;
        ctx.check_storage_binding_bytes(
            f32_bytes(out_elems, "deepseek_merge output")?,
            "deepseek_merge output",
        )?;
        let out = UnifiedTensor::empty(ctx, &[s.rows, s.dim]);
        let groups = grid_1d("deepseek_merge", s.rows)?;
        let words = [to_u32(s.rows)?, to_u32(s.dim / 4)?, 0, 0];
        let params = params(ctx, words, [s.eps.to_bits(), 0, 0, 0]);
        self.run(
            ctx,
            &self.deepseek_text_kernels(ctx)?.merge,
            &[
                (0, &params),
                (1, stream.buffer()),
                (2, weight.buffer()),
                (4, mixes.buffer()),
                (8, out.buffer()),
            ],
            groups,
        );
        Ok(out)
    }

    /// Mixes the copies of `stream` and adds a sublayer's output `x` (`[rows, dim]`) to
    /// each, in place.
    ///
    /// # Errors
    /// As [`deepseek_mixes`](Self::deepseek_mixes).
    pub fn deepseek_spread(
        &self,
        ctx: &WgpuContext,
        s: &DeepseekStream,
        (x, mixes): (&UnifiedTensor, &UnifiedTensor),
        stream: &UnifiedTensor,
    ) -> Result<(), String> {
        if !s.dim.is_multiple_of(4) {
            return Err(format!("stream dim {} must be a multiple of 4", s.dim));
        }
        let stream_elems = s
            .rows
            .checked_mul(DEEPSEEK_COPIES)
            .and_then(|n| n.checked_mul(s.dim))
            .ok_or_else(|| "deepseek_spread: stream size overflow".to_string())?;
        let mixes_elems = s
            .rows
            .checked_mul(DEEPSEEK_MIXES)
            .ok_or_else(|| "deepseek_spread: mixes size overflow".to_string())?;
        let x_elems = s
            .rows
            .checked_mul(s.dim)
            .ok_or_else(|| "deepseek_spread: output size overflow".to_string())?;
        holds("the stream", stream, stream_elems)?;
        holds("the mixes", mixes, mixes_elems)?;
        holds("the output", x, x_elems)?;
        ctx.check_storage_buffer(x.buffer(), "deepseek_spread output")?;
        ctx.check_storage_buffer(mixes.buffer(), "deepseek_spread mixes")?;
        ctx.check_storage_buffer(stream.buffer(), "deepseek_spread stream")?;
        let items = s
            .rows
            .checked_mul(s.dim / 4)
            .ok_or_else(|| "deepseek_spread: work size overflow".to_string())?;
        let groups = grid_64("deepseek_spread", items)?;
        let words = [to_u32(s.rows)?, to_u32(s.dim / 4)?, 0, 0];
        let params = params(ctx, words, [0; 4]);
        self.run(
            ctx,
            &self.deepseek_text_kernels(ctx)?.spread,
            &[
                (0, &params),
                (1, x.buffer()),
                (4, mixes.buffer()),
                (8, stream.buffer()),
            ],
            groups,
        );
        Ok(())
    }

    /// Turns the last values of vectors by the angles of their row, or back, in place.
    /// `table` has a cosine and a sine for each pair: `[rows, turned / 2, 2]`.
    ///
    /// # Errors
    /// As [`deepseek_mixes`](Self::deepseek_mixes).
    pub fn deepseek_turn(
        &self,
        ctx: &WgpuContext,
        v: &DeepseekVectors,
        (table, back): (&UnifiedTensor, bool),
        vectors: &UnifiedTensor,
    ) -> Result<(), String> {
        let vec_elems = v
            .rows
            .checked_mul(v.each)
            .and_then(|n| n.checked_mul(v.dim))
            .ok_or_else(|| "deepseek_turn: vector size overflow".to_string())?;
        let angle_elems = v
            .rows
            .checked_mul(v.turned)
            .ok_or_else(|| "deepseek_turn: angle table size overflow".to_string())?;
        holds("the vectors", vectors, vec_elems)?;
        holds("the angles", table, angle_elems)?;
        if v.turned > v.dim || !v.turned.is_multiple_of(2) {
            return Err(format!("{v:?} cannot be turned"));
        }
        ctx.check_storage_buffer(table.buffer(), "deepseek_turn angles")?;
        ctx.check_storage_buffer(vectors.buffer(), "deepseek_turn vectors")?;
        let items = v
            .rows
            .checked_mul(v.each)
            .and_then(|n| n.checked_mul(v.turned / 2))
            .ok_or_else(|| "deepseek_turn: work size overflow".to_string())?;
        let groups = grid_64("deepseek_turn", items)?;
        let words = [
            to_u32(v.rows)?,
            to_u32(v.each)?,
            to_u32(v.dim)?,
            to_u32(v.turned)?,
        ];
        let params = params(ctx, words, [u32::from(back), 0, 0, 0]);
        self.run(
            ctx,
            &self.deepseek_text_kernels(ctx)?.turn,
            &[(0, &params), (4, table.buffer()), (7, vectors.buffer())],
            groups,
        );
        Ok(())
    }

    /// Attention of `queries` (`[rows, heads, head_dim]`) over the positions that `table`
    /// (u32 `[rows, places]`) names for each row, in `window` or, with
    /// [`DEEPSEEK_IN_STORE`], in `store` (`[positions, head_dim]`). A position has one
    /// vector for all heads, its key and its value. `sinks` has a score for each head that
    /// takes a part of the softmax and gives nothing.
    ///
    /// # Errors
    /// As [`deepseek_mixes`](Self::deepseek_mixes), and for more than [`DEEPSEEK_PLACES`]
    /// places.
    pub fn deepseek_attend(
        &self,
        ctx: &WgpuContext,
        (queries, sinks): (&UnifiedTensor, &UnifiedTensor),
        (window, store): (&UnifiedTensor, Option<&UnifiedTensor>),
        table: &UnifiedTensor,
    ) -> Result<UnifiedTensor, String> {
        let (&[rows, heads, dim], &[of, places]) = (&queries.shape[..], &table.shape[..]) else {
            return Err(format!(
                "queries {:?}, table {:?}",
                queries.shape, table.shape
            ));
        };
        let q_elems = rows
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(dim))
            .ok_or_else(|| "deepseek_attend: query size overflow".to_string())?;
        let table_words = rows
            .checked_mul(places)
            .ok_or_else(|| "deepseek_attend: table size overflow".to_string())?;
        let table_bytes = f32_bytes(table_words, "deepseek_attend table")?;
        holds("the queries", queries, q_elems)?;
        holds("the sinks", sinks, heads)?;
        if table.size_in_bytes() != table_bytes {
            return Err(format!(
                "table must hold {table_words} u32 words, got {} bytes",
                table.size_in_bytes()
            ));
        }
        if window.dtype != DType::FP32 || window.shape.last().copied() != Some(dim) {
            return Err(format!(
                "window must be FP32 [positions, {dim}], got {:?} {:?}",
                window.dtype, window.shape
            ));
        }
        if let Some(store) = store {
            if store.dtype != DType::FP32 || store.shape.last().copied() != Some(dim) {
                return Err(format!(
                    "store must be FP32 [positions, {dim}], got {:?} {:?}",
                    store.dtype, store.shape
                ));
            }
        }
        if of != rows || places > DEEPSEEK_PLACES || !dim.is_multiple_of(4) {
            return Err(format!(
                "{rows} rows of heads of {dim}, a table of {of} x {places}"
            ));
        }
        ctx.check_storage_buffer(queries.buffer(), "deepseek_attend queries")?;
        ctx.check_storage_buffer(window.buffer(), "deepseek_attend window")?;
        if let Some(store) = store {
            ctx.check_storage_buffer(store.buffer(), "deepseek_attend store")?;
        }
        ctx.check_storage_buffer(sinks.buffer(), "deepseek_attend sinks")?;
        ctx.check_storage_buffer(table.buffer(), "deepseek_attend table")?;
        ctx.check_storage_binding_bytes(
            f32_bytes(q_elems, "deepseek_attend output")?,
            "deepseek_attend output",
        )?;
        let groups = grid_2d_rows("deepseek_attend", heads, rows)?;
        let out = UnifiedTensor::empty(ctx, &[rows, heads, dim]);
        let words = [
            to_u32(rows)?,
            to_u32(heads)?,
            to_u32(dim / 4)?,
            to_u32(places)?,
        ];
        let scale = (dim as f32).sqrt().recip();
        let params = params(ctx, words, [scale.to_bits(), 0, 0, 0]);
        let entries: [(u32, &dyn Arg); 7] = [
            (0, &params),
            (1, queries.buffer()),
            (2, window.buffer()),
            (3, store.unwrap_or(window).buffer()),
            (4, sinks.buffer()),
            (6, table.buffer()),
            (8, out.buffer()),
        ];
        let kernel = &self.deepseek_text_kernels(ctx)?.attend;
        self.run(ctx, kernel, &entries, groups);
        Ok(out)
    }

    /// Rounds `values` in place, in groups along their last axis.
    ///
    /// # Errors
    /// As [`deepseek_mixes`](Self::deepseek_mixes), and when the last axis is no multiple of
    /// a group.
    pub fn deepseek_round(
        &self,
        ctx: &WgpuContext,
        format: DeepseekRounding,
        values: &UnifiedTensor,
    ) -> Result<(), String> {
        let (size, code) = match format {
            DeepseekRounding::Fp8 => (32, 0),
            DeepseekRounding::Fp4 => (32, 1),
            DeepseekRounding::Fp4ByFp8 => (16, 2),
        };
        let all: usize = values.shape.iter().product();
        holds("the values", values, all)?;
        if !values.shape.last().is_some_and(|n| n.is_multiple_of(size)) {
            return Err(format!("{:?} has no whole groups of {size}", values.shape));
        }
        ctx.check_storage_buffer(values.buffer(), "deepseek_round values")?;
        let groups = grid_64("deepseek_round", all / size)?;
        let words = [to_u32(all / size)?, to_u32(size / 4)?, code, 0];
        let params = params(ctx, words, [0; 4]);
        self.run(
            ctx,
            &self.deepseek_text_kernels(ctx)?.round,
            &[(0, &params), (8, values.buffer())],
            groups,
        );
        Ok(())
    }

    /// The index's scores of the positions of a store: for each of `queries` (`[rows,
    /// heads, dim]`) and `keys` (`[positions, dim]`) the products of the heads, none below
    /// 0, weighted by `by_head` (`[rows, heads]`) and added: `[rows, positions]`.
    ///
    /// # Errors
    /// As [`deepseek_mixes`](Self::deepseek_mixes).
    pub fn deepseek_index_scores(
        &self,
        ctx: &WgpuContext,
        (queries, by_head): (&UnifiedTensor, &UnifiedTensor),
        keys: &UnifiedTensor,
    ) -> Result<UnifiedTensor, String> {
        let (&[rows, heads, dim], &[positions, of]) = (&queries.shape[..], &keys.shape[..]) else {
            return Err(format!(
                "queries {:?}, keys {:?}",
                queries.shape, keys.shape
            ));
        };
        let q_elems = rows
            .checked_mul(heads)
            .and_then(|n| n.checked_mul(dim))
            .ok_or_else(|| "deepseek_index_scores: query size overflow".to_string())?;
        let k_elems = positions
            .checked_mul(of)
            .ok_or_else(|| "deepseek_index_scores: key size overflow".to_string())?;
        let w_elems = rows
            .checked_mul(heads)
            .ok_or_else(|| "deepseek_index_scores: head weight size overflow".to_string())?;
        holds("the queries", queries, q_elems)?;
        holds("the keys", keys, k_elems)?;
        holds("the weights of the heads", by_head, w_elems)?;
        if of != dim || !dim.is_multiple_of(4) {
            return Err(format!("queries of {dim} values and keys of {of}"));
        }
        let items = rows
            .checked_mul(positions)
            .ok_or_else(|| "deepseek_index_scores: work size overflow".to_string())?;
        ctx.check_storage_buffer(queries.buffer(), "deepseek_index_scores queries")?;
        ctx.check_storage_buffer(keys.buffer(), "deepseek_index_scores keys")?;
        ctx.check_storage_buffer(by_head.buffer(), "deepseek_index_scores by_head")?;
        ctx.check_storage_binding_bytes(
            f32_bytes(items, "deepseek_index_scores output")?,
            "deepseek_index_scores output",
        )?;
        let groups = grid_64("deepseek_index_scores", items)?;
        let out = UnifiedTensor::empty(ctx, &[rows, positions]);
        let words = [
            to_u32(rows)?,
            to_u32(heads)?,
            to_u32(dim / 4)?,
            to_u32(positions)?,
        ];
        let params = params(ctx, words, [0; 4]);
        self.run(
            ctx,
            &self.deepseek_text_kernels(ctx)?.scores,
            &[
                (0, &params),
                (1, queries.buffer()),
                (2, keys.buffer()),
                (4, by_head.buffer()),
                (7, out.buffer()),
            ],
            groups,
        );
        Ok(out)
    }

    /// Every `ratio` rows of `values` (`[rows, dim]`) as one, weighed value by value by the
    /// softmax of `gates`; rows that do not fill a group are left out.
    ///
    /// # Errors
    /// As [`deepseek_mixes`](Self::deepseek_mixes).
    pub fn deepseek_pool(
        &self,
        ctx: &WgpuContext,
        (values, gates): (&UnifiedTensor, &UnifiedTensor),
        ratio: usize,
    ) -> Result<UnifiedTensor, String> {
        let &[rows, dim] = &values.shape[..] else {
            return Err(format!("values {:?} to pool", values.shape));
        };
        let in_elems = rows
            .checked_mul(dim)
            .ok_or_else(|| "deepseek_pool: input size overflow".to_string())?;
        holds("the values", values, in_elems)?;
        holds("the gates", gates, in_elems)?;
        let groups = rows.checked_div(ratio).unwrap_or(0);
        if groups == 0 {
            return Err(format!("{rows} rows to pool in groups of {ratio}"));
        }
        let items = groups
            .checked_mul(dim)
            .ok_or_else(|| "deepseek_pool: work size overflow".to_string())?;
        ctx.check_storage_buffer(values.buffer(), "deepseek_pool values")?;
        ctx.check_storage_buffer(gates.buffer(), "deepseek_pool gates")?;
        ctx.check_storage_binding_bytes(
            f32_bytes(items, "deepseek_pool output")?,
            "deepseek_pool output",
        )?;
        let dispatch = grid_64("deepseek_pool", items)?;
        let out = UnifiedTensor::empty(ctx, &[groups, dim]);
        let words = [to_u32(groups)?, to_u32(ratio)?, to_u32(dim)?, 0];
        let params = params(ctx, words, [0; 4]);
        self.run(
            ctx,
            &self.deepseek_text_kernels(ctx)?.pool,
            &[
                (0, &params),
                (4, values.buffer()),
                (5, gates.buffer()),
                (7, out.buffer()),
            ],
            dispatch,
        );
        Ok(out)
    }

    /// Adds the value of an n-gram lookup to the copies of `stream`, in place, each as far
    /// as its key matches the copy. `found` is `[rows, copies + 1, dim]`, a key for each
    /// copy and the value; `weight` (`[copies, dim]`) weighs the match.
    ///
    /// # Errors
    /// As [`deepseek_mixes`](Self::deepseek_mixes).
    pub fn deepseek_lookup(
        &self,
        ctx: &WgpuContext,
        s: &DeepseekStream,
        (found, weight): (&UnifiedTensor, &UnifiedTensor),
        stream: &UnifiedTensor,
    ) -> Result<(), String> {
        if !s.dim.is_multiple_of(4) {
            return Err(format!("stream dim {} must be a multiple of 4", s.dim));
        }
        let stream_elems = s
            .rows
            .checked_mul(DEEPSEEK_COPIES)
            .and_then(|n| n.checked_mul(s.dim))
            .ok_or_else(|| "deepseek_lookup: stream size overflow".to_string())?;
        let found_elems = s
            .rows
            .checked_mul(DEEPSEEK_COPIES + 1)
            .and_then(|n| n.checked_mul(s.dim))
            .ok_or_else(|| "deepseek_lookup: lookup size overflow".to_string())?;
        let weight_elems = DEEPSEEK_COPIES
            .checked_mul(s.dim)
            .ok_or_else(|| "deepseek_lookup: weight size overflow".to_string())?;
        holds("the stream", stream, stream_elems)?;
        holds("the lookup", found, found_elems)?;
        holds("the weights of the match", weight, weight_elems)?;
        ctx.check_storage_buffer(found.buffer(), "deepseek_lookup found")?;
        ctx.check_storage_buffer(weight.buffer(), "deepseek_lookup weight")?;
        ctx.check_storage_buffer(stream.buffer(), "deepseek_lookup stream")?;
        let groups = grid_2d_rows("deepseek_lookup", DEEPSEEK_COPIES, s.rows)?;
        let words = [to_u32(s.rows)?, to_u32(s.dim / 4)?, 0, 0];
        let params = params(ctx, words, [s.eps.to_bits(), 0, 0, 0]);
        self.run(
            ctx,
            &self.deepseek_text_kernels(ctx)?.lookup,
            &[
                (0, &params),
                (1, found.buffer()),
                (2, weight.buffer()),
                (8, stream.buffer()),
            ],
            groups,
        );
        Ok(())
    }
}

fn params(ctx: &WgpuContext, first: [u32; 4], second: [u32; 4]) -> Params {
    uniform(ctx, bytemuck::cast_slice(&[first, second]))
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{grid_1d, grid_2d_rows, grid_64, source, MAX_DISPATCH_DIM};
    use crate::engine::immediate_params;

    #[test]
    fn the_kernels_validate_with_uniforms_and_with_immediates() {
        for (src, capabilities) in [
            (source(), naga::valid::Capabilities::empty()),
            (
                immediate_params(&source()),
                naga::valid::Capabilities::IMMEDIATES,
            ),
        ] {
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(module) => module,
                Err(e) => panic!("{}", e.emit_to_string(&src)),
            };
            let flags = naga::valid::ValidationFlags::all();
            if let Err(e) = naga::valid::Validator::new(flags, capabilities).validate(&module) {
                panic!("{}", e.emit_to_string(&src));
            }
        }
    }

    #[test]
    fn dispatch_grids_fold_rows_past_65535_and_reject_overflow() {
        assert_eq!(grid_2d_rows("attend", 4, 65_535), Ok((4, 65_535, 1)));
        let Ok((x, y, z)) = grid_2d_rows("attend", 4, 65_536) else {
            panic!("folded 2D row grid must succeed");
        };
        assert_eq!((x, y, z), (4, 65_535, 2));
        assert!(usize::try_from(y).unwrap_or(0) <= MAX_DISPATCH_DIM);
        assert!(usize::try_from(z).unwrap_or(0) <= MAX_DISPATCH_DIM);
        assert!(usize::try_from(y).unwrap_or(0) * usize::try_from(z).unwrap_or(0) >= 65_536);

        assert!(grid_2d_rows("attend", MAX_DISPATCH_DIM + 1, 1).is_err());
        assert!(grid_2d_rows("attend", 4, MAX_DISPATCH_DIM * MAX_DISPATCH_DIM + 1).is_err());
        assert!(grid_1d("mixes", MAX_DISPATCH_DIM * MAX_DISPATCH_DIM + 1).is_err());
        assert!(grid_64("spread", (MAX_DISPATCH_DIM * MAX_DISPATCH_DIM + 1) * 64).is_err());
    }
}
