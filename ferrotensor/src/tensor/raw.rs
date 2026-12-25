//! Device dispatch for the primitive kernels.
//!
//! Every `*_raw` method computes a fresh tensor with no autograd node: on a
//! GPU device it dispatches the WGSL kernel, on the CPU it runs the matching
//! reference kernel in [`super::cpu`]. The public ops in `ops.rs` build on
//! these and attach backward nodes.

use std::ops::Deref;
use std::sync::{Arc, RwLock, RwLockReadGuard};
use wgpu::util::DeviceExt;
use wgpu::{Buffer, BufferUsages};

use super::core::{alloc, lock_two, Storage};
use super::cpu;
use super::shape::{broadcast_shapes, broadcast_strides, contiguous_strides, split_at_dim};
use super::Tensor;
use crate::backend::{reduce_op, ComputeEngine, KernelId};
use crate::device::{Arg, ElementwiseStep, GpuBuffer, GpuContext};

/// Borrows a CPU tensor's backing slice under its read lock, falling back to
/// `to_vec()` only for GPU tensors (reached only for empty GPU tensors).
enum HostSlice<'a> {
    Guard(RwLockReadGuard<'a, Vec<f32>>),
    Owned(Vec<f32>),
}

impl Deref for HostSlice<'_> {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        match self {
            Self::Guard(g) => g,
            Self::Owned(v) => v,
        }
    }
}

#[expect(
    clippy::expect_used,
    reason = "lock poisoning means another thread panicked while holding the lock"
)]
fn borrow_host(t: &Tensor) -> HostSlice<'_> {
    match &*t.storage {
        Storage::Cpu(lock) => HostSlice::Guard(lock.read().expect("tensor lock poisoned")),
        Storage::Gpu(_) => HostSlice::Owned(t.to_vec()),
    }
}

/// Borrows two tensors on the host without copying CPU data and without
/// locking the same `Storage` twice when `a` and `b` alias.
fn with_host2<R>(a: &Tensor, b: &Tensor, f: impl FnOnce(&[f32], &[f32]) -> R) -> R {
    if Arc::ptr_eq(&a.storage, &b.storage) {
        let sa = borrow_host(a);
        f(&sa, &sa)
    } else if let (Storage::Cpu(x), Storage::Cpu(y)) = (&*a.storage, &*b.storage) {
        let (sa, sb) = lock_two(x, RwLock::read, y, RwLock::read);
        f(&sa, &sb)
    } else {
        // A GPU tensor is copied out, so at most one lock is held.
        f(&borrow_host(a), &borrow_host(b))
    }
}

/// Borrows any number of tensors on the host. A `Storage` that several of
/// them share is locked once, and the locks are taken in the address order of
/// `lock_two`.
struct HostBorrow<'a> {
    /// One slice per distinct storage.
    slices: Vec<HostSlice<'a>>,
    /// Where each tensor given to `new` is in `slices`.
    at: Vec<usize>,
}

impl<'a> HostBorrow<'a> {
    fn new(tensors: &[&'a Tensor]) -> Self {
        // A lock sits at a fixed place in its `Storage`, so this is the order
        // in which `lock_two` takes locks.
        let mut order: Vec<usize> = (0..tensors.len()).collect();
        order.sort_by_key(|&i| Arc::as_ptr(&tensors[i].storage));
        let mut slices = Vec::with_capacity(tensors.len());
        let mut at = vec![0; tensors.len()];
        let mut last = None;
        for i in order {
            let storage = Arc::as_ptr(&tensors[i].storage);
            if last != Some(storage) {
                slices.push(borrow_host(tensors[i]));
                last = Some(storage);
            }
            at[i] = slices.len() - 1;
        }
        Self { slices, at }
    }

    /// The values of tensor `i` of those given to `new`.
    fn slice(&self, i: usize) -> &[f32] {
        &self.slices[self.at[i]]
    }
}

/// A read-only `u32` storage buffer (at least one element).
fn u32_buffer(ctx: &GpuContext, data: &[u32]) -> Buffer {
    let padded: &[u32] = if data.is_empty() { &[0] } else { data };
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Meta"),
            contents: bytemuck::cast_slice(padded),
            usage: BufferUsages::STORAGE,
        })
}

#[expect(
    clippy::expect_used,
    reason = "wgpu buffer sizes are limited to u32 dimensions"
)]
fn as_u32(values: &[usize]) -> Vec<u32> {
    values
        .iter()
        .map(|&v| u32::try_from(v).expect("tensor dimension exceeds u32"))
        .collect()
}

/// Threads per workgroup of `reduce_all` and `arg_reduce`.
const GROUP: usize = 256;
/// Workgroups the first pass of a full reduction is spread over.
const FIRST_PASS_GROUPS: usize = 256;

/// Reduce the first `n` elements of `input` into `out[0]`: one pass of
/// `FIRST_PASS_GROUPS` workgroups leaves a partial per workgroup and a
/// one-workgroup pass combines them.
fn reduce_all(ctx: &GpuContext, input: &Buffer, out: &Buffer, op: u32, n: usize) {
    let params = |n: usize| Arg::Params([op, n as u32, 0, 0]);
    let groups = n.div_ceil(GROUP).min(FIRST_PASS_GROUPS);
    if groups == 1 {
        ctx.dispatch(
            KernelId::ReduceAll,
            &[Arg::Buffer(input), Arg::Buffer(out), params(n)],
            (1, 1, 1),
        );
        return;
    }
    let partials = alloc(ctx, groups);
    ctx.dispatch(
        KernelId::ReduceAll,
        &[Arg::Buffer(input), Arg::Buffer(&partials), params(n)],
        (groups as u32, 1, 1),
    );
    ctx.dispatch(
        KernelId::ReduceAll,
        &[Arg::Buffer(&partials), Arg::Buffer(out), params(groups)],
        (1, 1, 1),
    );
}

/// The `arg_reduce` kernel over `input` viewed as `[outputs / inner, dim,
/// inner]`. Gives one `f32` index per output, or with `pairs` a (value bits,
/// index) pair per output. When there are too few outputs to fill the GPU,
/// each one is split over several workgroups and a second pass combines them.
fn arg_reduce(
    ctx: &GpuContext,
    input: &Buffer,
    smallest: bool,
    pairs: bool,
    outputs: usize,
    dim: usize,
    inner: usize,
) -> GpuBuffer {
    const MIN: u32 = 1;
    const PAIRS_IN: u32 = 2;
    const PAIRS_OUT: u32 = 4;
    let flags = if smallest { MIN } else { 0 };
    let last = if pairs { flags | PAIRS_OUT } else { flags };
    let out = alloc(ctx, if pairs { 2 * outputs } else { outputs });
    let run =
        |input: &Buffer, out: &Buffer, flags: u32, dim: usize, inner: usize, splits: usize| {
            let meta = as_u32(&[flags as usize, outputs, dim, inner, splits]);
            ctx.dispatch(
                KernelId::ArgReduce,
                &[Arg::Buffer(input), Arg::Buffer(out), Arg::Meta(&meta)],
                ComputeEngine::workgroup_grid(outputs * splits),
            );
        };
    let splits = (FIRST_PASS_GROUPS / outputs).clamp(1, dim.div_ceil(GROUP));
    if splits == 1 {
        run(input, &out, last, dim, inner, 1);
    } else {
        let partials = alloc(ctx, 2 * outputs * splits);
        run(input, &partials, flags | PAIRS_OUT, dim, inner, splits);
        run(&partials, &out, last | PAIRS_IN, splits, 1, 1);
    }
    out
}

/// The `scatter_rows` kernel: with `grad` viewed as `[outer, n, row]`, an
/// `[outer, rows, row]` buffer whose row `r` adds, in position order, the
/// gradient rows at the positions of the sorted `(row, position)` pairs in
/// `keys`; `head[r]` is the index of row `r`'s first pair.
fn scatter_rows(
    ctx: &GpuContext,
    grad: &Buffer,
    keys: &Buffer,
    head: &Buffer,
    [outer, rows, row]: [usize; 3],
    n: usize,
) -> GpuBuffer {
    let len = outer * rows * row;
    let out = alloc(ctx, len);
    ctx.dispatch(
        KernelId::ScatterRows,
        &[
            Arg::Buffer(grad),
            Arg::Buffer(keys),
            Arg::Buffer(head),
            Arg::Buffer(&out),
            Arg::Params([rows as u32, row as u32, n as u32, outer as u32]),
        ],
        ComputeEngine::workgroups_1d(len),
    );
    out
}

/// Sort the `n` ids stored as `f32` in `ids` on the GPU: the
/// `(row, position)` pairs sorted by row, then position (ids outside
/// `[0, rows)` last), and the index of each row's first pair. A bitonic
/// sort, one dispatch per compare-and-swap step.
fn sort_ids(ctx: &GpuContext, ids: &Buffer, n: usize, rows: usize) -> (GpuBuffer, GpuBuffer) {
    let count = n.next_power_of_two();
    let keys = alloc(ctx, 2 * count);
    let head = alloc(ctx, rows);
    // `threads` covers the pairs (ops 0, 1, 3) or the rows (op 2).
    let run = |op: u32, n: usize, a: usize, b: usize, threads: usize| {
        ctx.dispatch(
            KernelId::SortIds,
            &[
                Arg::Buffer(ids),
                Arg::Buffer(&keys),
                Arg::Buffer(&head),
                Arg::Params([op, n as u32, a as u32, b as u32]),
            ],
            ComputeEngine::workgroups_1d(threads),
        );
    };
    run(0, n, count, rows, count);
    let mut k = 2;
    while k <= count {
        let mut j = k / 2;
        while j > 0 {
            run(1, count, k, j, count);
            j /= 2;
        }
        k *= 2;
    }
    run(2, rows, 0, 0, rows);
    run(3, count, 0, 0, count);
    (keys, head)
}

impl Tensor {
    /// The GPU context and buffer, when this tensor lives on a GPU.
    fn gpu(&self) -> Option<(&GpuContext, &Buffer)> {
        match (self.device.gpu_ctx(), &*self.storage) {
            (Some(ctx), Storage::Gpu(buffer)) => Some((ctx, buffer)),
            _ => None,
        }
    }

    fn gpu_output(&self, buffer: GpuBuffer, shape: Vec<usize>) -> Tensor {
        Tensor::from_storage(Storage::Gpu(buffer), shape, &self.device)
    }

    /// A new tensor on this tensor's device.
    pub(crate) fn host_output(&self, data: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor::from_vec(data, shape, &self.device)
    }

    pub(crate) fn assert_same_device(&self, other: &Tensor) {
        assert!(
            self.device.same_as(&other.device),
            "tensors are on different devices ({} and {})",
            self.device.name(),
            other.device.name()
        );
    }

    /// A copy with its own storage (no autograd).
    pub fn deep_clone(&self) -> Tensor {
        match self.gpu() {
            Some((ctx, buffer)) => {
                let out = alloc(ctx, self.numel());
                ctx.copy(buffer, &out, (self.numel().max(1) * 4) as u64);
                self.gpu_output(out, self.shape.clone())
            }
            None => self.host_output(self.to_vec(), &self.shape),
        }
    }

    /// Element-wise op `op` (see `backend::unary_op`) with scalars `a`, `b`.
    pub(crate) fn unary_raw(&self, op: u32, a: f32, b: f32) -> Tensor {
        let n = self.numel();
        match self.gpu() {
            Some((ctx, input)) if n > 0 => {
                let out = alloc(ctx, n);
                if ctx.fusion() {
                    let output = Arc::new(Storage::Gpu(out));
                    ctx.elementwise(ElementwiseStep {
                        kind: 0,
                        op,
                        a,
                        b,
                        inputs: vec![Arc::clone(&self.storage)],
                        output: Arc::clone(&output),
                        n,
                    });
                    return Tensor::from_shared_storage(output, self.shape.clone(), &self.device);
                }
                let params = Arg::Params([op, n as u32, a.to_bits(), b.to_bits()]);
                ctx.dispatch(
                    KernelId::Unary,
                    &[Arg::Buffer(input), Arg::Buffer(&out), params],
                    ComputeEngine::workgroups_1d(n),
                );
                self.gpu_output(out, self.shape.clone())
            }
            _ => self.host_output(cpu::unary(op, &borrow_host(self), a, b), &self.shape),
        }
    }

    /// Broadcasting binary op `op` (see `backend::binary_op`).
    ///
    /// # Panics
    /// Panics when the shapes cannot be broadcast together.
    #[expect(
        clippy::panic,
        reason = "shape precondition of an op that returns no Result"
    )]
    pub(crate) fn binary_raw(&self, other: &Tensor, op: u32) -> Tensor {
        self.assert_same_device(other);
        let out_shape = broadcast_shapes(&self.shape, &other.shape).unwrap_or_else(|| {
            panic!(
                "shapes {:?} and {:?} cannot be broadcast together",
                self.shape, other.shape
            )
        });
        let sa = broadcast_strides(&self.shape, &out_shape);
        let sb = broadcast_strides(&other.shape, &out_shape);
        let n: usize = out_shape.iter().product();
        match (self.gpu(), other.gpu()) {
            (Some((ctx, a)), Some((_, b))) if n > 0 => {
                let out = alloc(ctx, n);
                // Fusion handles same-shape operands; broadcasting stays unfused.
                if ctx.fusion() && self.shape == other.shape {
                    let output = Arc::new(Storage::Gpu(out));
                    ctx.elementwise(ElementwiseStep {
                        kind: 1,
                        op,
                        a: 0.0,
                        b: 0.0,
                        inputs: vec![Arc::clone(&self.storage), Arc::clone(&other.storage)],
                        output: Arc::clone(&output),
                        n,
                    });
                    return Tensor::from_shared_storage(output, out_shape, &self.device);
                }
                let params = Arg::Params([op, n as u32, out_shape.len() as u32, 0]);
                let meta = as_u32(&[&out_shape[..], &sa, &sb].concat());
                ctx.dispatch(
                    KernelId::Binary,
                    &[
                        Arg::Buffer(a),
                        Arg::Buffer(b),
                        Arg::Buffer(&out),
                        params,
                        Arg::Meta(&meta),
                    ],
                    ComputeEngine::workgroups_1d(n),
                );
                self.gpu_output(out, out_shape)
            }
            _ => {
                let data = with_host2(self, other, |a, b| {
                    cpu::binary(op, a, &sa, b, &sb, &out_shape)
                });
                self.host_output(data, &out_shape)
            }
        }
    }

    /// `a` where `cond` is non-zero, else `b`, with the three broadcast
    /// together. The value on the side that is not picked does not reach the
    /// result.
    ///
    /// # Panics
    /// Panics when the shapes cannot be broadcast together.
    #[expect(
        clippy::panic,
        reason = "shape precondition of an op that returns no Result"
    )]
    pub(crate) fn where_select_raw(cond: &Tensor, a: &Tensor, b: &Tensor) -> Tensor {
        cond.assert_same_device(a);
        cond.assert_same_device(b);
        let out_shape = broadcast_shapes(&cond.shape, &a.shape)
            .and_then(|shape| broadcast_shapes(&shape, &b.shape))
            .unwrap_or_else(|| {
                panic!(
                    "shapes {:?}, {:?} and {:?} cannot be broadcast together",
                    cond.shape, a.shape, b.shape
                )
            });
        let [sc, sa, sb] = [cond, a, b].map(|t| broadcast_strides(&t.shape, &out_shape));
        let n: usize = out_shape.iter().product();
        match (cond.gpu(), a.gpu(), b.gpu()) {
            (Some((ctx, c)), Some((_, x)), Some((_, y))) if n > 0 => {
                let out = alloc(ctx, n);
                let params = Arg::Params([n as u32, out_shape.len() as u32, 0, 0]);
                let meta = as_u32(&[&out_shape[..], &sc, &sa, &sb].concat());
                ctx.dispatch(
                    KernelId::WhereSelect,
                    &[
                        Arg::Buffer(c),
                        Arg::Buffer(x),
                        Arg::Buffer(y),
                        Arg::Buffer(&out),
                        params,
                        Arg::Meta(&meta),
                    ],
                    ComputeEngine::workgroups_1d(n),
                );
                cond.gpu_output(out, out_shape)
            }
            _ => {
                let borrow = HostBorrow::new(&[cond, a, b]);
                let data = cpu::where_select(
                    borrow.slice(0),
                    &sc,
                    borrow.slice(1),
                    &sa,
                    borrow.slice(2),
                    &sb,
                    &out_shape,
                );
                cond.host_output(data, &out_shape)
            }
        }
    }

    /// Reduce over `dim` (removed from the shape) with `op` (see
    /// `backend::reduce_op`).
    pub(crate) fn reduce_raw(&self, dim: usize, op: u32) -> Tensor {
        let (outer, size, inner) = split_at_dim(&self.shape, dim);
        let mut out_shape = self.shape.clone();
        out_shape.remove(dim);
        if size == 0 {
            assert_eq!(op, reduce_op::SUM, "max/min of an empty dimension");
            return Tensor::zeros(&out_shape, &self.device);
        }
        let n = outer * inner;
        match self.gpu() {
            Some((ctx, input)) if n == 1 => {
                let out = alloc(ctx, 1);
                reduce_all(ctx, input, &out, op, size);
                self.gpu_output(out, out_shape)
            }
            Some((ctx, input)) if n > 0 => {
                let out = alloc(ctx, n);
                let params = Arg::Params([op, outer as u32, size as u32, inner as u32]);
                ctx.dispatch(
                    KernelId::Reduce,
                    &[Arg::Buffer(input), Arg::Buffer(&out), params],
                    ComputeEngine::workgroups_1d(n),
                );
                self.gpu_output(out, out_shape)
            }
            _ => {
                let data = cpu::reduce(op, &borrow_host(self), outer, size, inner);
                self.host_output(data, &out_shape)
            }
        }
    }

    /// Index along `dim` (removed from the shape) of the first largest
    /// element, or with `smallest` the first smallest, as `f32`.
    pub(crate) fn arg_reduce_raw(&self, dim: usize, smallest: bool) -> Tensor {
        let (outer, size, inner) = split_at_dim(&self.shape, dim);
        let mut out_shape = self.shape.clone();
        out_shape.remove(dim);
        match self.gpu() {
            Some((ctx, input)) if outer * inner > 0 && size > 0 => {
                let out = arg_reduce(ctx, input, smallest, false, outer * inner, size, inner);
                self.gpu_output(out, out_shape)
            }
            _ => {
                let data = cpu::arg_reduce(smallest, &borrow_host(self), outer, size, inner);
                self.host_output(data, &out_shape)
            }
        }
    }

    /// Flat index of the first largest element, or with `smallest` the first
    /// smallest; 0 for an empty tensor. On a GPU only the index is read back.
    pub(crate) fn arg_index_raw(&self, smallest: bool) -> usize {
        let n = self.numel();
        match self.gpu() {
            Some((ctx, input)) if n > 0 => {
                let out = arg_reduce(ctx, input, smallest, true, 1, n, 1);
                let pair = self.gpu_output(out, vec![2]).to_vec();
                pair[1].to_bits() as usize
            }
            _ => cpu::arg_extreme(smallest, &borrow_host(self)),
        }
    }

    /// Softmax (or log-softmax) over `dim`.
    pub(crate) fn softmax_raw(&self, dim: usize, log: bool) -> Tensor {
        let (outer, size, inner) = split_at_dim(&self.shape, dim);
        let n = outer * inner;
        match self.gpu() {
            Some((ctx, input)) if n > 0 && size > 0 => {
                let out = alloc(ctx, self.numel());
                let params = Arg::Params([log as u32, outer as u32, size as u32, inner as u32]);
                let (kernel, groups) = if size >= 64 {
                    (KernelId::SoftmaxRow, ComputeEngine::workgroup_grid(n))
                } else {
                    (KernelId::Softmax, ComputeEngine::workgroups_1d(n))
                };
                ctx.dispatch(
                    kernel,
                    &[Arg::Buffer(input), Arg::Buffer(&out), params],
                    groups,
                );
                self.gpu_output(out, self.shape.clone())
            }
            _ => {
                let data = cpu::softmax(&borrow_host(self), outer, size, inner, log);
                self.host_output(data, &self.shape)
            }
        }
    }

    /// Matrix product over the last two dims, with leading batch dims that
    /// are either equal or present on one side only.
    ///
    /// # Panics
    /// Panics when an operand has fewer than 2 dims, or the inner or batch dims do not match.
    #[expect(
        clippy::panic,
        reason = "shape precondition of an op that returns no Result"
    )]
    pub(crate) fn matmul_raw(&self, other: &Tensor) -> Tensor {
        self.assert_same_device(other);
        assert!(
            self.ndim() >= 2 && other.ndim() >= 2,
            "matmul needs tensors with at least 2 dims, got {:?} and {:?}",
            self.shape,
            other.shape
        );
        let (m, k) = (self.shape[self.ndim() - 2], self.shape[self.ndim() - 1]);
        let (k2, n) = (other.shape[other.ndim() - 2], other.shape[other.ndim() - 1]);
        assert_eq!(
            k, k2,
            "matmul inner dimensions differ: {:?} @ {:?}",
            self.shape, other.shape
        );
        let a_batch = &self.shape[..self.ndim() - 2];
        let b_batch = &other.shape[..other.ndim() - 2];
        let (batch_shape, a_batched, b_batched) = if a_batch == b_batch {
            (a_batch.to_vec(), true, true)
        } else if b_batch.is_empty() {
            (a_batch.to_vec(), true, false)
        } else if a_batch.is_empty() {
            (b_batch.to_vec(), false, true)
        } else {
            panic!(
                "matmul batch dims must match or be absent on one side: {:?} @ {:?}",
                self.shape, other.shape
            );
        };
        let batch: usize = batch_shape.iter().product();
        let out_shape = [&batch_shape[..], &[m, n]].concat();

        // A batched left side against a shared right matrix is one big matmul.
        let (rows, batches, a_flag, b_flag) = if a_batched && !b_batched {
            (batch * m, 1, false, false)
        } else {
            (m, batch, a_batched, b_batched)
        };

        let total = batch * m * n;
        match (self.gpu(), other.gpu()) {
            (Some((ctx, a)), Some((_, b))) if total > 0 && k > 0 => {
                let out = alloc(ctx, total);
                let flags = a_flag as u32 | ((b_flag as u32) << 1);
                let params = Arg::Params([rows as u32, k as u32, n as u32, flags]);
                ctx.dispatch(
                    KernelId::Matmul,
                    &[Arg::Buffer(a), Arg::Buffer(b), Arg::Buffer(&out), params],
                    ComputeEngine::workgroups_matmul(rows, n, batches),
                );
                self.gpu_output(out, out_shape)
            }
            _ => {
                let data = with_host2(self, other, |a, b| {
                    cpu::matmul(a, b, rows, k, n, batches, a_flag, b_flag)
                });
                self.host_output(data, &out_shape)
            }
        }
    }

    /// Copy into `out_shape`, reading output dim `d` with source stride
    /// `src_strides[d]`, starting at element `offset`.
    pub(crate) fn strided_copy_raw(
        &self,
        out_shape: &[usize],
        src_strides: &[usize],
        offset: usize,
    ) -> Tensor {
        let n: usize = out_shape.iter().product();
        match self.gpu() {
            Some((ctx, input)) if n > 0 => {
                let out = alloc(ctx, n);
                let params = Arg::Params([n as u32, out_shape.len() as u32, offset as u32, 0]);
                let meta = as_u32(&[out_shape, src_strides].concat());
                ctx.dispatch(
                    KernelId::Permute,
                    &[
                        Arg::Buffer(input),
                        Arg::Buffer(&out),
                        params,
                        Arg::Meta(&meta),
                    ],
                    ComputeEngine::workgroups_1d(n),
                );
                self.gpu_output(out, out_shape.to_vec())
            }
            _ => {
                let data = cpu::permute(&borrow_host(self), out_shape, src_strides, offset);
                self.host_output(data, out_shape)
            }
        }
    }

    /// Reorder dimensions: output dim `d` is input dim `perm[d]`.
    pub(crate) fn permute_raw(&self, perm: &[usize]) -> Tensor {
        let strides = contiguous_strides(&self.shape);
        let out_shape: Vec<usize> = perm.iter().map(|&p| self.shape[p]).collect();
        let src_strides: Vec<usize> = perm.iter().map(|&p| strides[p]).collect();
        self.strided_copy_raw(&out_shape, &src_strides, 0)
    }

    /// Broadcast to `shape` (materialised).
    pub(crate) fn expand_raw(&self, shape: &[usize]) -> Tensor {
        if self.shape == shape {
            return self.clone();
        }
        let strides = broadcast_strides(&self.shape, shape);
        self.strided_copy_raw(shape, &strides, 0)
    }

    /// Rows of the first dimension picked by `idx`.
    pub(crate) fn gather_rows_raw(&self, idx: &[usize]) -> Tensor {
        let rows = self.shape[0];
        let row: usize = self.shape[1..].iter().product();
        for &i in idx {
            assert!(
                i < rows,
                "index {i} out of range for dimension of size {rows}"
            );
        }
        let out_shape = [&[idx.len()][..], &self.shape[1..]].concat();
        let idx32 = as_u32(idx);
        let n = idx.len() * row;
        match self.gpu() {
            Some((ctx, table)) if n > 0 => {
                let out = alloc(ctx, n);
                let indices = u32_buffer(ctx, &idx32);
                let params = Arg::Params([idx.len() as u32, row as u32, rows as u32, 0]);
                ctx.dispatch(
                    KernelId::GatherRows,
                    &[
                        Arg::Buffer(table),
                        Arg::Buffer(&indices),
                        Arg::Buffer(&out),
                        params,
                    ],
                    ComputeEngine::workgroups_1d(n),
                );
                self.gpu_output(out, out_shape)
            }
            _ => {
                let data = cpu::gather_rows(&borrow_host(self), &idx32, row);
                self.host_output(data, &out_shape)
            }
        }
    }

    /// Rows of this `[rows, ..]` table picked by the ids stored as `f32` in
    /// `ids`; the result has shape `ids.shape + self.shape[1..]`. An id
    /// outside `[0, rows)` gives a row of zeros.
    ///
    /// On a GPU the ids are read on the device, with no copy to the host.
    pub(crate) fn gather_rows_by_ids_raw(&self, ids: &Tensor) -> Tensor {
        let rows = self.shape[0];
        let row: usize = self.shape[1..].iter().product();
        let out_shape = [&ids.shape[..], &self.shape[1..]].concat();
        let n = ids.numel() * row;
        let ids = ids.to_device(&self.device);
        match (self.gpu(), ids.gpu()) {
            (Some((ctx, table)), Some((_, idx))) if n > 0 => {
                let out = alloc(ctx, n);
                let params = Arg::Params([ids.numel() as u32, row as u32, rows as u32, 1]);
                ctx.dispatch(
                    KernelId::GatherRows,
                    &[
                        Arg::Buffer(table),
                        Arg::Buffer(idx),
                        Arg::Buffer(&out),
                        params,
                    ],
                    ComputeEngine::workgroups_1d(n),
                );
                self.gpu_output(out, out_shape)
            }
            _ => {
                let out = with_host2(self, &ids, |table, id_vals| {
                    let mut out = vec![0.0; n];
                    for (r, id) in valid_ids(id_vals, rows) {
                        out[r * row..][..row].copy_from_slice(&table[id * row..][..row]);
                    }
                    out
                });
                self.host_output(out, &out_shape)
            }
        }
    }
    /// Cross-entropy of each row of these `[.., classes]` logits against the
    /// class ids stored as `f32` in `targets` (one per row): the losses, the
    /// log-sum-exps and the 1/0 flags of the rows that count, each `[rows]`.
    pub(crate) fn cross_entropy_rows_raw(&self, targets: &Tensor) -> [Tensor; 3] {
        let classes = self.shape[self.ndim() - 1];
        let rows = targets.numel();
        let targets = targets.to_device(&self.device);
        match (self.gpu(), targets.gpu()) {
            (Some((ctx, logits)), Some((_, t))) if rows > 0 && classes > 0 => {
                let [loss, lse, valid] = [0; 3].map(|_| alloc(ctx, rows));
                ctx.dispatch(
                    KernelId::CrossEntropyRows,
                    &[
                        Arg::Buffer(logits),
                        Arg::Buffer(t),
                        Arg::Buffer(&loss),
                        Arg::Buffer(&lse),
                        Arg::Buffer(&valid),
                        Arg::Params([rows as u32, classes as u32, 0, 0]),
                    ],
                    ComputeEngine::workgroup_grid(rows),
                );
                [loss, lse, valid].map(|b| self.gpu_output(b, vec![rows]))
            }
            _ => {
                let (loss, lse, valid) = with_host2(self, &targets, |logits, t| {
                    cpu::cross_entropy_rows(logits, t, classes)
                });
                [loss, lse, valid].map(|v| self.host_output(v, &[rows]))
            }
        }
    }

    /// Gradient of [`Tensor::cross_entropy_rows_raw`]'s losses with respect
    /// to these logits, given `grad`, the gradient of each row's loss.
    pub(crate) fn cross_entropy_grad_raw(
        &self,
        targets: &Tensor,
        lse: &Tensor,
        grad: &Tensor,
    ) -> Tensor {
        let classes = self.shape[self.ndim() - 1];
        let rows = targets.numel();
        let targets = targets.to_device(&self.device);
        match (self.gpu(), targets.gpu(), lse.gpu(), grad.gpu()) {
            (Some((ctx, logits)), Some((_, t)), Some((_, l)), Some((_, g)))
                if rows * classes > 0 =>
            {
                let out = alloc(ctx, rows * classes);
                ctx.dispatch(
                    KernelId::CrossEntropyGrad,
                    &[
                        Arg::Buffer(logits),
                        Arg::Buffer(t),
                        Arg::Buffer(l),
                        Arg::Buffer(g),
                        Arg::Buffer(&out),
                        Arg::Params([rows as u32, classes as u32, 0, 0]),
                    ],
                    ComputeEngine::workgroups_1d(rows * classes),
                );
                self.gpu_output(out, self.shape.clone())
            }
            _ => {
                let borrow = HostBorrow::new(&[self, &targets, lse, grad]);
                let data = cpu::cross_entropy_grad(
                    borrow.slice(0),
                    borrow.slice(1),
                    borrow.slice(2),
                    borrow.slice(3),
                    classes,
                );
                self.host_output(data, &self.shape)
            }
        }
    }

    /// Negative log-likelihood of each row of these `[.., classes]`
    /// log-probabilities for the class ids stored as `f32` in `targets` (one
    /// per row): the losses and the 1/0 flags of the rows that count, each
    /// `[rows]`.
    pub(crate) fn nll_rows_raw(&self, targets: &Tensor) -> [Tensor; 2] {
        let classes = self.shape[self.ndim() - 1];
        let rows = targets.numel();
        let targets = targets.to_device(&self.device);
        match (self.gpu(), targets.gpu()) {
            (Some((ctx, log_probs)), Some((_, t))) if rows > 0 && classes > 0 => {
                let [loss, valid] = [0; 2].map(|_| alloc(ctx, rows));
                ctx.dispatch(
                    KernelId::NllRows,
                    &[
                        Arg::Buffer(log_probs),
                        Arg::Buffer(t),
                        Arg::Buffer(&loss),
                        Arg::Buffer(&valid),
                        Arg::Params([rows as u32, classes as u32, 0, 0]),
                    ],
                    ComputeEngine::workgroups_1d(rows),
                );
                [loss, valid].map(|b| self.gpu_output(b, vec![rows]))
            }
            _ => {
                let (loss, valid) = with_host2(self, &targets, |log_probs, t| {
                    cpu::nll_rows(log_probs, t, classes)
                });
                [loss, valid].map(|v| self.host_output(v, &[rows]))
            }
        }
    }

    /// Gradient of [`Tensor::nll_rows_raw`]'s losses with respect to its
    /// log-probabilities of shape `shape` (`[.., classes]`), given this
    /// gradient of each row's loss.
    pub(crate) fn nll_grad_raw(&self, targets: &Tensor, shape: &[usize]) -> Tensor {
        let classes = shape[shape.len() - 1];
        let rows = targets.numel();
        let targets = targets.to_device(&self.device);
        match (self.gpu(), targets.gpu()) {
            (Some((ctx, grad)), Some((_, t))) if rows * classes > 0 => {
                let out = alloc(ctx, rows * classes);
                ctx.dispatch(
                    KernelId::NllGrad,
                    &[
                        Arg::Buffer(t),
                        Arg::Buffer(grad),
                        Arg::Buffer(&out),
                        Arg::Params([rows as u32, classes as u32, 0, 0]),
                    ],
                    ComputeEngine::workgroups_1d(rows * classes),
                );
                self.gpu_output(out, shape.to_vec())
            }
            _ => {
                let data = with_host2(&targets, self, |t, g| cpu::nll_grad(t, g, classes));
                self.host_output(data, shape)
            }
        }
    }

    /// Concatenate `tensors` along `dim`; the shapes are already checked.
    pub(crate) fn cat_raw(tensors: &[Tensor], dim: usize) -> Tensor {
        let first = &tensors[0];
        let mut out_shape = first.shape.clone();
        out_shape[dim] = tensors.iter().map(|t| t.shape[dim]).sum();
        let (outer, total, inner) = split_at_dim(&out_shape, dim);
        let n = outer * total * inner;
        let inputs: Option<Vec<_>> = tensors.iter().map(Tensor::gpu).collect();
        match (first.gpu(), inputs) {
            (Some((ctx, _)), Some(inputs)) if n > 0 => {
                let out = alloc(ctx, n);
                let mut offset = 0;
                for (t, (_, input)) in tensors.iter().zip(inputs) {
                    let block = t.shape[dim] * inner;
                    if block > 0 {
                        let params = [
                            (outer * block) as u32,
                            block as u32,
                            (total * inner) as u32,
                            offset as u32,
                        ];
                        ctx.dispatch(
                            KernelId::CopyBlock,
                            &[Arg::Buffer(input), Arg::Buffer(&out), Arg::Params(params)],
                            ComputeEngine::workgroups_1d(outer * block),
                        );
                    }
                    offset += block;
                }
                first.gpu_output(out, out_shape)
            }
            _ => {
                let borrow = HostBorrow::new(&tensors.iter().collect::<Vec<_>>());
                let parts: Vec<(&[f32], usize)> = tensors
                    .iter()
                    .enumerate()
                    .map(|(i, t)| (borrow.slice(i), t.shape[dim] * inner))
                    .collect();
                first.host_output(cpu::cat(&parts, outer), &out_shape)
            }
        }
    }

    /// Scatter-add along `dim`, the inverse of `index_select(dim, indices)`:
    /// entry `p` of this gradient's `dim` is added to entry `indices[p]` of a
    /// result whose `dim` has size `rows`.
    pub(crate) fn scatter_rows_raw(&self, dim: usize, indices: &[usize], rows: usize) -> Tensor {
        let (outer, _, row) = split_at_dim(&self.shape, dim);
        let mut out_shape = self.shape.clone();
        out_shape[dim] = rows;
        for &r in indices {
            assert!(
                r < rows,
                "index {r} out of range for dimension of size {rows}"
            );
        }
        let pairs: Vec<(usize, usize)> = indices.iter().copied().enumerate().collect();
        let len = outer * rows * row;
        match self.gpu() {
            Some((ctx, grad)) if len > 0 => {
                // The sorted (row, position) pairs and head table, built here.
                let mut order = pairs;
                order.sort_by_key(|&(_, r)| r);
                let mut keys = Vec::with_capacity(2 * order.len());
                let mut head = vec![u32::MAX; rows];
                for (t, &(p, r)) in order.iter().enumerate() {
                    if head[r] == u32::MAX {
                        head[r] = t as u32;
                    }
                    keys.extend(as_u32(&[r, p]));
                }
                let keys = u32_buffer(ctx, &keys);
                let head = u32_buffer(ctx, &head);
                let out = scatter_rows(ctx, grad, &keys, &head, [outer, rows, row], indices.len());
                self.gpu_output(out, out_shape)
            }
            _ => {
                let data = cpu::scatter_rows(&borrow_host(self), &pairs, outer, rows, row);
                self.host_output(data, &out_shape)
            }
        }
    }

    /// Scatter-add the rows of this `[ids.shape.., ..]` gradient into a
    /// `[rows, ..]` result by the ids stored as `f32` in `ids`; ids outside
    /// `[0, rows)` add nothing.
    ///
    /// On a GPU the ids are sorted on the device, with no copy to the host.
    pub(crate) fn scatter_rows_by_ids_raw(&self, ids: &Tensor, rows: usize) -> Tensor {
        let n = ids.numel();
        let row: usize = self.shape[ids.ndim()..].iter().product();
        let out_shape = [&[rows][..], &self.shape[ids.ndim()..]].concat();
        let ids = ids.to_device(&self.device);
        match (self.gpu(), ids.gpu()) {
            (Some((ctx, grad)), Some((_, idx))) if rows * row > 0 => {
                let (keys, head) = sort_ids(ctx, idx, n, rows);
                let out = scatter_rows(ctx, grad, &keys, &head, [1, rows, row], n);
                self.gpu_output(out, out_shape)
            }
            _ => {
                let data = with_host2(self, &ids, |grad, id_vals| {
                    let pairs: Vec<_> = valid_ids(id_vals, rows).collect();
                    cpu::scatter_rows(grad, &pairs, 1, rows, row)
                });
                self.host_output(data, &out_shape)
            }
        }
    }
}

/// `(position, row)` of each id in `ids` that is in `[0, rows)`, matching the
/// `gather_rows` kernel's `f32` id handling.
pub(crate) fn valid_ids(ids: &[f32], rows: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    ids.iter()
        .enumerate()
        .filter(move |&(_, &v)| v >= 0.0 && v < rows as f32)
        .map(|(r, &v)| (r, v as usize))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Device;

    #[test]
    fn host_borrow_locks_a_shared_storage_once() {
        let cpu = Device::cpu();
        let x = Tensor::from_vec(vec![1.0, 2.0], &[2], &cpu);
        let y = Tensor::from_vec(vec![3.0], &[1], &cpu);
        let view = x.reshape(&[2, 1]);
        let borrow = HostBorrow::new(&[&x, &y, &view, &x]);
        assert_eq!(borrow.slices.len(), 2);
        assert_eq!(borrow.slice(0), [1.0, 2.0]);
        assert_eq!(borrow.slice(1), [3.0]);
        assert_eq!(borrow.slice(2), [1.0, 2.0]);
        assert_eq!(borrow.slice(3), [1.0, 2.0]);
    }
}
