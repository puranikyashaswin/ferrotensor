//! CPU reference kernels.
//!
//! Each function mirrors one WGSL entry point in `backend::kernels` and is the
//! ground truth the GPU results are tested against.

use crate::backend::{binary_op, reduce_op, unary_op};
use std::sync::{Mutex, PoisonError};

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    const C: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
}

fn gelu_tanh_grad(x: f32) -> f32 {
    const C: f32 = 0.797_884_6;
    let t = (C * (x + 0.044715 * x * x * x)).tanh();
    let dt = (1.0 - t * t) * C * (1.0 + 3.0 * 0.044715 * x * x);
    0.5 * (1.0 + t) + 0.5 * x * dt
}

/// One element of the `unary` kernel.
pub(crate) fn unary_scalar(op: u32, x: f32, a: f32, b: f32) -> f32 {
    match op {
        unary_op::RELU => x.max(0.0),
        unary_op::SILU => x * sigmoid(x),
        unary_op::GELU => gelu_tanh(x),
        unary_op::SIGMOID => sigmoid(x),
        unary_op::TANH => x.tanh(),
        unary_op::EXP => x.exp(),
        unary_op::LOG => x.ln(),
        unary_op::ABS => x.abs(),
        unary_op::SQRT => x.sqrt(),
        unary_op::NEG => -x,
        unary_op::ADD_SCALAR => x + a,
        unary_op::MUL_SCALAR => x * a,
        unary_op::POW_SCALAR => x.powf(a),
        unary_op::CLAMP => x.clamp(a, b),
        unary_op::LEAKY_RELU => {
            if x > 0.0 {
                x
            } else {
                a * x
            }
        }
        unary_op::STEP => {
            if x > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        unary_op::SIGN => {
            if x > 0.0 {
                1.0
            } else if x < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        unary_op::RECIP => 1.0 / x,
        unary_op::SILU_GRAD => {
            let s = sigmoid(x);
            s * (1.0 + x * (1.0 - s))
        }
        unary_op::GELU_GRAD => gelu_tanh_grad(x),
        unary_op::RSUB_SCALAR => a - x,
        unary_op::SQUARE => x * x,
        unary_op::IN_RANGE => {
            if x >= a && x <= b {
                1.0
            } else {
                0.0
            }
        }
        unary_op::SIN => x.sin(),
        unary_op::COS => x.cos(),
        unary_op::LEAKY_RELU_GRAD => {
            if x > 0.0 {
                1.0
            } else {
                a
            }
        }
        _ => x,
    }
}

/// The `unary` kernel.
pub(crate) fn unary(op: u32, x: &[f32], a: f32, b: f32) -> Vec<f32> {
    match op {
        unary_op::RELU => x.iter().map(|&v| v.max(0.0)).collect(),
        unary_op::SILU => x.iter().map(|&v| v * sigmoid(v)).collect(),
        unary_op::NEG => x.iter().map(|&v| -v).collect(),
        unary_op::ABS => x.iter().map(|&v| v.abs()).collect(),
        unary_op::SQRT => x.iter().map(|&v| v.sqrt()).collect(),
        unary_op::SQUARE => x.iter().map(|&v| v * v).collect(),
        unary_op::ADD_SCALAR => x.iter().map(|&v| v + a).collect(),
        unary_op::MUL_SCALAR => x.iter().map(|&v| v * a).collect(),
        unary_op::RSUB_SCALAR => x.iter().map(|&v| a - v).collect(),
        unary_op::RECIP => x.iter().map(|&v| 1.0 / v).collect(),
        unary_op::CLAMP => x.iter().map(|&v| v.clamp(a, b)).collect(),
        _ => x.iter().map(|&v| unary_scalar(op, v, a, b)).collect(),
    }
}

/// One element of the `binary` kernel.
pub(crate) fn binary_scalar(op: u32, x: f32, y: f32) -> f32 {
    let flag = |c: bool| if c { 1.0 } else { 0.0 };
    match op {
        binary_op::ADD => x + y,
        binary_op::SUB => x - y,
        binary_op::MUL => x * y,
        binary_op::DIV => x / y,
        binary_op::MAX => x.max(y),
        binary_op::MIN => x.min(y),
        binary_op::GT => flag(x > y),
        binary_op::LT => flag(x < y),
        binary_op::EQ => flag(x == y),
        binary_op::GE => flag(x >= y),
        binary_op::LE => flag(x <= y),
        _ => x,
    }
}

fn is_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    let mut expected = 1usize;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && stride != expected {
            return false;
        }
        expected *= dim;
    }
    true
}

/// The broadcasting `binary` kernel.
pub(crate) fn binary(
    op: u32,
    a: &[f32],
    a_strides: &[usize],
    b: &[f32],
    b_strides: &[usize],
    out_shape: &[usize],
) -> Vec<f32> {
    let n: usize = out_shape.iter().product();
    if a.len() == n
        && b.len() == n
        && is_contiguous(out_shape, a_strides)
        && is_contiguous(out_shape, b_strides)
    {
        return match op {
            binary_op::ADD => a.iter().zip(b).map(|(&x, &y)| x + y).collect(),
            binary_op::SUB => a.iter().zip(b).map(|(&x, &y)| x - y).collect(),
            binary_op::MUL => a.iter().zip(b).map(|(&x, &y)| x * y).collect(),
            binary_op::DIV => a.iter().zip(b).map(|(&x, &y)| x / y).collect(),
            binary_op::MAX => a.iter().zip(b).map(|(&x, &y)| x.max(y)).collect(),
            binary_op::MIN => a.iter().zip(b).map(|(&x, &y)| x.min(y)).collect(),
            _ => a
                .iter()
                .zip(b)
                .map(|(&x, &y)| binary_scalar(op, x, y))
                .collect(),
        };
    }
    let ndim = out_shape.len();
    let mut out = Vec::with_capacity(n);
    let mut index = vec![0usize; ndim];
    let (mut ia, mut ib) = (0usize, 0usize);
    for _ in 0..n {
        out.push(binary_scalar(op, a[ia], b[ib]));
        // Odometer increment of the multi-index, updating both offsets.
        for d in (0..ndim).rev() {
            index[d] += 1;
            ia += a_strides[d];
            ib += b_strides[d];
            if index[d] < out_shape[d] {
                break;
            }
            ia -= a_strides[d] * out_shape[d];
            ib -= b_strides[d] * out_shape[d];
            index[d] = 0;
        }
    }
    out
}

/// The broadcasting `where_select` kernel: `a` where `cond` is non-zero, else
/// `b` (a NaN in `cond` counts as zero). The value that is not picked is not
/// read into the result.
pub(crate) fn where_select(
    cond: &[f32],
    c_strides: &[usize],
    a: &[f32],
    a_strides: &[usize],
    b: &[f32],
    b_strides: &[usize],
    out_shape: &[usize],
) -> Vec<f32> {
    let n: usize = out_shape.iter().product();
    let ndim = out_shape.len();
    let mut out = Vec::with_capacity(n);
    let mut index = vec![0usize; ndim];
    let (mut ic, mut ia, mut ib) = (0usize, 0usize, 0usize);
    for _ in 0..n {
        out.push(if cond[ic].abs() > 0.0 { a[ia] } else { b[ib] });
        // Odometer increment of the multi-index, updating the three offsets.
        for d in (0..ndim).rev() {
            index[d] += 1;
            ic += c_strides[d];
            ia += a_strides[d];
            ib += b_strides[d];
            if index[d] < out_shape[d] {
                break;
            }
            ic -= c_strides[d] * out_shape[d];
            ia -= a_strides[d] * out_shape[d];
            ib -= b_strides[d] * out_shape[d];
            index[d] = 0;
        }
    }
    out
}

/// The axis `reduce` kernel over a `[outer, dim, inner]` view.
pub(crate) fn reduce(op: u32, x: &[f32], outer: usize, dim: usize, inner: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(outer * inner);
    for o in 0..outer {
        for k in 0..inner {
            let base = o * dim * inner + k;
            let mut acc = x[base];
            for j in 1..dim {
                let v = x[base + j * inner];
                acc = match op {
                    reduce_op::MAX => acc.max(v),
                    reduce_op::MIN => acc.min(v),
                    _ => acc + v,
                };
            }
            out.push(acc);
        }
    }
    out
}

/// Index of the first largest element of `x` (with `smallest`, the first
/// smallest); NaN counts as larger than every number. 0 when `x` is empty.
pub(crate) fn arg_extreme(smallest: bool, x: &[f32]) -> usize {
    let better = |a: f32, b: f32| {
        if smallest {
            a < b || (b.is_nan() && !a.is_nan())
        } else {
            a > b || (a.is_nan() && !b.is_nan())
        }
    };
    let mut best = 0;
    for (i, &v) in x.iter().enumerate().skip(1) {
        if better(v, x[best]) {
            best = i;
        }
    }
    best
}

/// The `arg_reduce` kernel over a `[outer, dim, inner]` view: the index along
/// `dim` of each extreme, as `f32`.
pub(crate) fn arg_reduce(
    smallest: bool,
    x: &[f32],
    outer: usize,
    dim: usize,
    inner: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(outer * inner);
    let mut column = Vec::with_capacity(dim);
    for o in 0..outer {
        for k in 0..inner {
            column.clear();
            column.extend((0..dim).map(|j| x[(o * dim + j) * inner + k]));
            out.push(arg_extreme(smallest, &column) as f32);
        }
    }
    out
}

/// The `softmax` kernel (or log-softmax) over a `[outer, dim, inner]` view.
pub(crate) fn softmax(x: &[f32], outer: usize, dim: usize, inner: usize, log: bool) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    if dim == 0 || x.is_empty() {
        return out;
    }
    if inner == 1 {
        for (src, dst) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            let m = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if log {
                let s: f32 = src.iter().map(|&v| (v - m).exp()).sum();
                let log_s = s.ln();
                for (o, &v) in dst.iter_mut().zip(src) {
                    *o = (v - m) - log_s;
                }
            } else {
                let mut s = 0.0f32;
                for (o, &v) in dst.iter_mut().zip(src) {
                    let e = (v - m).exp();
                    *o = e;
                    s += e;
                }
                // Divided, not multiplied by 1 / s: `e^z / s` is what the
                // GPU kernel computes, to the last bit.
                for o in dst.iter_mut() {
                    *o /= s;
                }
            }
        }
        return out;
    }
    for o in 0..outer {
        for k in 0..inner {
            let base = o * dim * inner + k;
            let idx = |j: usize| base + j * inner;
            let m = (0..dim)
                .map(|j| x[idx(j)])
                .fold(f32::NEG_INFINITY, f32::max);
            if log {
                let s: f32 = (0..dim).map(|j| (x[idx(j)] - m).exp()).sum();
                let log_s = s.ln();
                for j in 0..dim {
                    out[idx(j)] = (x[idx(j)] - m) - log_s;
                }
            } else {
                let mut s = 0.0f32;
                for j in 0..dim {
                    let e = (x[idx(j)] - m).exp();
                    out[idx(j)] = e;
                    s += e;
                }
                for j in 0..dim {
                    out[idx(j)] /= s;
                }
            }
        }
    }
    out
}

/// Computes `out_rows = a_rows @ b` for a contiguous slice of rows `[rows, k]`
/// times `[k, n]`, using a 4x8 register-blocked microkernel over stack-packed
/// `[KB, 8]` strips of `b` while keeping the exact `p = 0..k` summation order.
fn matmul_rows(a_rows: &[f32], b: &[f32], out_rows: &mut [f32], k: usize, n: usize) {
    const KB: usize = 64;
    if n == 0 || k == 0 {
        return;
    }
    let rows = out_rows.len() / n;
    let mut b_pack = [0.0f32; KB * 8];
    let mut j0 = 0;
    while j0 + 8 <= n {
        let mut p0 = 0;
        while p0 < k {
            let p1 = (p0 + KB).min(k);
            let klen = p1 - p0;
            for dp in 0..klen {
                b_pack[dp * 8..dp * 8 + 8]
                    .copy_from_slice(&b[(p0 + dp) * n + j0..(p0 + dp) * n + j0 + 8]);
            }
            let mut i = 0;
            while i + 4 <= rows {
                let a4 = &a_rows[i * k..(i + 4) * k];
                let out4 = &mut out_rows[i * n..(i + 4) * n];
                let (r0, rest) = out4.split_at_mut(n);
                let (r1, rest) = rest.split_at_mut(n);
                let (r2, r3) = rest.split_at_mut(n);
                let mut c0 = [0.0f32; 8];
                let mut c1 = [0.0f32; 8];
                let mut c2 = [0.0f32; 8];
                let mut c3 = [0.0f32; 8];
                c0.copy_from_slice(&r0[j0..j0 + 8]);
                c1.copy_from_slice(&r1[j0..j0 + 8]);
                c2.copy_from_slice(&r2[j0..j0 + 8]);
                c3.copy_from_slice(&r3[j0..j0 + 8]);
                for dp in 0..klen {
                    let p = p0 + dp;
                    let a0 = a4[p];
                    let a1 = a4[k + p];
                    let a2 = a4[2 * k + p];
                    let a3 = a4[3 * k + p];
                    let bs = &b_pack[dp * 8..dp * 8 + 8];
                    for l in 0..8 {
                        let bv = bs[l];
                        c0[l] += a0 * bv;
                        c1[l] += a1 * bv;
                        c2[l] += a2 * bv;
                        c3[l] += a3 * bv;
                    }
                }
                r0[j0..j0 + 8].copy_from_slice(&c0);
                r1[j0..j0 + 8].copy_from_slice(&c1);
                r2[j0..j0 + 8].copy_from_slice(&c2);
                r3[j0..j0 + 8].copy_from_slice(&c3);
                i += 4;
            }
            while i < rows {
                let a_row = &a_rows[i * k..(i + 1) * k];
                let o_strip = &mut out_rows[i * n + j0..i * n + j0 + 8];
                let mut c = [0.0f32; 8];
                c.copy_from_slice(o_strip);
                for dp in 0..klen {
                    let av = a_row[p0 + dp];
                    let bs = &b_pack[dp * 8..dp * 8 + 8];
                    for l in 0..8 {
                        c[l] += av * bs[l];
                    }
                }
                o_strip.copy_from_slice(&c);
                i += 1;
            }
            p0 = p1;
        }
        j0 += 8;
    }
    if j0 < n {
        for i in 0..rows {
            let a_row = &a_rows[i * k..(i + 1) * k];
            let o_row = &mut out_rows[i * n + j0..(i + 1) * n];
            for (p, &av) in a_row.iter().enumerate() {
                let b_row = &b[p * n + j0..(p + 1) * n];
                for (o, &bv) in o_row.iter_mut().zip(b_row) {
                    *o += av * bv;
                }
            }
        }
    }
}

/// Calls `work` on every item: on this thread and on one helper for each item
/// after the first. The items of a helper that the operating system refuses
/// run on the threads there are, this one included.
// `par::map` of `ferrotensor-backend` does the same. This crate depends on no
// other crate of the workspace.
fn on_threads<T: Send>(
    items: impl ExactSizeIterator<Item = T> + Send,
    work: impl Fn(T) + Sync,
    thread: impl Fn() -> std::io::Result<std::thread::Builder>,
) {
    let helpers = items.len().saturating_sub(1);
    let queue = Mutex::new(items);
    let drain = || loop {
        // A statement of its own, so that the lock is free while the work runs.
        // The queue is only read under it, so a poisoned lock is still sound.
        let next = queue.lock().unwrap_or_else(PoisonError::into_inner).next();
        let Some(item) = next else {
            return;
        };
        work(item);
    };
    std::thread::scope(|scope| {
        for _ in 0..helpers {
            let spawned = thread().and_then(|builder| builder.spawn_scoped(scope, drain));
            if spawned.is_err() {
                break;
            }
        }
        drain();
    });
}

/// The batched `matmul` kernel: `batch` products of `[m, k] @ [k, n]`.
#[expect(
    clippy::too_many_arguments,
    reason = "the kernel takes the three sizes, the batch and two batching flags"
)]
pub(crate) fn matmul(
    a: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
    batch: usize,
    a_batched: bool,
    b_batched: bool,
) -> Vec<f32> {
    let mut out = vec![0.0; batch * m * n];
    if batch == 0 || m == 0 || k == 0 || n == 0 {
        return out;
    }
    let total_rows = batch * m;
    let work = total_rows.saturating_mul(k).saturating_mul(n);
    let threads = if work >= 8_000_000 && total_rows >= 8 {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
            .min(total_rows / 4)
            .max(1)
    } else {
        1
    };

    if threads <= 1 {
        for bi in 0..batch {
            let a_off = if a_batched { bi * m * k } else { 0 };
            let b_off = if b_batched { bi * k * n } else { 0 };
            let o_off = bi * m * n;
            matmul_rows(
                &a[a_off..a_off + m * k],
                &b[b_off..b_off + k * n],
                &mut out[o_off..o_off + m * n],
                k,
                n,
            );
        }
        return out;
    }

    let chunk_rows = total_rows.div_ceil(threads);
    let rows_of_chunk = |(t, out_chunk): (usize, &mut [f32])| {
        let start_row = t * chunk_rows;
        let num_rows = out_chunk.len() / n;
        let mut done = 0;
        while done < num_rows {
            let global_row = start_row + done;
            let bi = global_row / m;
            let local_row = global_row % m;
            let take = (m - local_row).min(num_rows - done);
            let a_off = (if a_batched { bi * m } else { 0 } + local_row) * k;
            let b_off = if b_batched { bi * k * n } else { 0 };
            matmul_rows(
                &a[a_off..a_off + take * k],
                &b[b_off..b_off + k * n],
                &mut out_chunk[done * n..(done + take) * n],
                k,
                n,
            );
            done += take;
        }
    };
    on_threads(
        out.chunks_mut(chunk_rows * n).enumerate(),
        rows_of_chunk,
        || Ok(std::thread::Builder::new()),
    );
    out
}

/// The `permute` (strided copy) kernel: `src_strides[d]` is the input stride
/// of output dim `d`, and reading starts at `offset`.
pub(crate) fn permute(
    x: &[f32],
    out_shape: &[usize],
    src_strides: &[usize],
    offset: usize,
) -> Vec<f32> {
    let n: usize = out_shape.iter().product();
    let ndim = out_shape.len();
    let mut out = Vec::with_capacity(n);
    let mut index = vec![0usize; ndim];
    let mut src = offset;
    for _ in 0..n {
        out.push(x[src]);
        for d in (0..ndim).rev() {
            index[d] += 1;
            src += src_strides[d];
            if index[d] < out_shape[d] {
                break;
            }
            src -= src_strides[d] * out_shape[d];
            index[d] = 0;
        }
    }
    out
}

/// The `gather_rows` kernel: rows of a `[_, row]` table picked by `idx`.
pub(crate) fn gather_rows(table: &[f32], idx: &[u32], row: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(idx.len() * row);
    for &i in idx {
        let start = i as usize * row;
        out.extend_from_slice(&table[start..start + row]);
    }
    out
}

/// The class of a cross-entropy target stored as `f32`: `None` to skip the
/// row (an id that is negative as an integer, such as -100), else the
/// truncated id, as in the `cross_entropy_rows` kernel.
///
/// # Panics
/// Panics when the id is NaN or not below `classes`.
pub(crate) fn target_class(f: f32, classes: usize) -> Option<usize> {
    if f <= -1.0 {
        return None;
    }
    assert!(
        f < classes as f32,
        "target class {f} out of range for {classes} classes"
    );
    Some(f.max(0.0) as usize)
}

/// Per row of `x` (`[rows, classes]`): the cross-entropy loss against
/// `targets` (0 for a skipped row), the log-sum-exp, and 1 or 0 for whether
/// the row counts.
pub(crate) fn cross_entropy_rows(
    x: &[f32],
    targets: &[f32],
    classes: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let rows = targets.len();
    let (mut loss, mut lse, mut valid) = (vec![0.0; rows], vec![0.0; rows], vec![0.0; rows]);
    for r in 0..rows {
        let row = &x[r * classes..][..classes];
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        let s: f32 = row.iter().map(|&v| (v - m).exp()).sum();
        lse[r] = m + s.ln();
        if let Some(t) = target_class(targets[r], classes) {
            loss[r] = lse[r] - row[t];
            valid[r] = 1.0;
        }
    }
    (loss, lse, valid)
}

/// Gradient of [`cross_entropy_rows`]'s loss with respect to `x`, given the
/// gradient `grad` of each row's loss.
pub(crate) fn cross_entropy_grad(
    x: &[f32],
    targets: &[f32],
    lse: &[f32],
    grad: &[f32],
    classes: usize,
) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (r, &f) in targets.iter().enumerate() {
        if let Some(t) = target_class(f, classes) {
            for (c, o) in out[r * classes..][..classes].iter_mut().enumerate() {
                let p = (x[r * classes + c] - lse[r]).exp();
                *o = (p - if c == t { 1.0 } else { 0.0 }) * grad[r];
            }
        }
    }
    out
}

/// Per row of `x` (`[rows, classes]` log-probabilities): the negative
/// log-likelihood of the class in `targets` (0 for a skipped row), and 1 or 0
/// for whether the row counts.
pub(crate) fn nll_rows(x: &[f32], targets: &[f32], classes: usize) -> (Vec<f32>, Vec<f32>) {
    let rows = targets.len();
    let (mut loss, mut valid) = (vec![0.0; rows], vec![0.0; rows]);
    for (r, &f) in targets.iter().enumerate() {
        if let Some(t) = target_class(f, classes) {
            loss[r] = -x[r * classes + t];
            valid[r] = 1.0;
        }
    }
    (loss, valid)
}

/// Gradient of [`nll_rows`]'s loss with respect to its `[rows, classes]`
/// input, given the gradient `grad` of each row's loss.
pub(crate) fn nll_grad(targets: &[f32], grad: &[f32], classes: usize) -> Vec<f32> {
    let mut out = vec![0.0; targets.len() * classes];
    for (r, &f) in targets.iter().enumerate() {
        if let Some(t) = target_class(f, classes) {
            out[r * classes + t] = -grad[r];
        }
    }
    out
}

/// Concatenate `parts` (values, block length), each viewed as
/// `[outer, block]`, along the block dim.
pub(crate) fn cat(parts: &[(&[f32], usize)], outer: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(parts.iter().map(|(d, _)| d.len()).sum());
    for o in 0..outer {
        for &(values, block) in parts {
            out.extend_from_slice(&values[o * block..(o + 1) * block]);
        }
    }
    out
}

/// Scatter-add along the middle dim: `grad` viewed as `[outer, n, row]`,
/// the result as `[outer, rows, row]`, whose row `r` is the sum, in position
/// order, of the gradient rows `p` of every pair `(p, r)`.
pub(crate) fn scatter_rows(
    grad: &[f32],
    pairs: &[(usize, usize)],
    outer: usize,
    rows: usize,
    row: usize,
) -> Vec<f32> {
    let n = grad.len() / (outer * row).max(1);
    let mut out = vec![0.0f32; outer * rows * row];
    for o in 0..outer {
        for &(p, r) in pairs {
            let src = &grad[(o * n + p) * row..][..row];
            for (v, &g) in out[(o * rows + r) * row..][..row].iter_mut().zip(src) {
                *v += g;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_broadcasts_rows() {
        // [2, 3] + [3]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [10.0, 20.0, 30.0];
        let out = binary(binary_op::ADD, &a, &[3, 1], &b, &[0, 1], &[2, 3]);
        assert_eq!(out, vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
    }

    #[test]
    fn matmul_small() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [5.0, 6.0, 7.0, 8.0];
        assert_eq!(
            matmul(&a, &b, 2, 2, 2, 1, true, true),
            vec![19.0, 22.0, 43.0, 50.0]
        );
    }

    #[test]
    fn permute_transposes() {
        // [2, 3] -> [3, 2]
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(
            permute(&x, &[3, 2], &[1, 3], 0),
            vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn softmax_rows_sum_to_one() {
        let x = [1.0, 2.0, 3.0, -1.0, 0.0, 1.0];
        let s = softmax(&x, 2, 3, 1, false);
        assert!((s[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((s[3..].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        let ls = softmax(&x, 2, 3, 1, true);
        assert!((ls[0].exp() - s[0]).abs() < 1e-6);
    }

    #[test]
    fn arg_reduce_takes_first_extreme() {
        let x = [1.0, 3.0, 3.0, f32::NAN, 1.0, 0.0];
        // NaN counts as larger than every number.
        assert_eq!(arg_extreme(false, &x), 3);
        assert_eq!(arg_extreme(true, &x), 5);
        assert_eq!(arg_extreme(false, &x[..3]), 1);
        assert_eq!(arg_extreme(true, &x[..5]), 0);
        assert_eq!(arg_extreme(true, &[f32::NAN, f32::NAN]), 0);
        // [3, 2] along dim 0.
        assert_eq!(arg_reduce(false, &x, 1, 3, 2), vec![1.0, 1.0]);
        assert_eq!(arg_reduce(true, &x, 1, 3, 2), vec![0.0, 2.0]);
    }

    #[test]
    fn reduce_over_middle_axis() {
        // [2, 2, 2] summed over dim 1.
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        assert_eq!(
            reduce(reduce_op::SUM, &x, 2, 2, 2),
            vec![4.0, 6.0, 12.0, 14.0]
        );
        assert_eq!(
            reduce(reduce_op::MAX, &x, 2, 2, 2),
            vec![3.0, 4.0, 7.0, 8.0]
        );
    }

    #[test]
    fn blocked_and_parallel_matmul_matches_naive_bit_for_bit() {
        // Exercises 4x8 register microkernel, KB=64 B packing, remainder rows/cols,
        // and multi-threaded batch/row splitting (work > 8_000_000).
        let (batch, m, k, n) = (3usize, 41usize, 130usize, 523usize);
        for (a_batched, b_batched) in [(false, false), (true, false), (false, true), (true, true)] {
            let a_len = if a_batched { batch * m * k } else { m * k };
            let b_len = if b_batched { batch * k * n } else { k * n };
            let a: Vec<f32> = (0..a_len)
                .map(|i| ((i * 17 % 97) as f32 - 48.0) * 0.05)
                .collect();
            let b: Vec<f32> = (0..b_len)
                .map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.05)
                .collect();
            let got = matmul(&a, &b, m, k, n, batch, a_batched, b_batched);
            let want = naive_matmul(&a, &b, m, k, n, batch, a_batched, b_batched);
            assert_eq!(got, want, "a_batched={a_batched} b_batched={b_batched}");
        }
    }

    /// The plain loop, one row of `a` at a time.
    #[expect(clippy::too_many_arguments, reason = "the arguments of `matmul`")]
    fn naive_matmul(
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        batch: usize,
        a_batched: bool,
        b_batched: bool,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; batch * m * n];
        for bi in 0..batch {
            let a_off = if a_batched { bi * m * k } else { 0 };
            let b_off = if b_batched { bi * k * n } else { 0 };
            let o_off = bi * m * n;
            for i in 0..m {
                for p in 0..k {
                    let av = a[a_off + i * k + p];
                    for j in 0..n {
                        out[o_off + i * n + j] += av * b[b_off + p * n + j];
                    }
                }
            }
        }
        out
    }

    /// The bits of `values`, with every NaN made the same: Rust does not fix
    /// the bits of a NaN that arithmetic makes.
    fn bits(values: &[f32]) -> Vec<u32> {
        let one_nan = |v: f32| if v.is_nan() { f32::NAN } else { v };
        values.iter().map(|&v| one_nan(v).to_bits()).collect()
    }

    fn uneven(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| ((i * 7919 % 1009) as f32 - 504.0) * 0.0137)
            .collect()
    }

    #[test]
    fn softmax_gives_the_bits_of_the_serial_formula() {
        // `e^z / s`, one element at a time, as the GPU kernel has it.
        let serial = |x: &[f32], outer: usize, dim: usize, inner: usize, log: bool| {
            let mut out = vec![0.0; x.len()];
            for o in 0..outer {
                for k in 0..inner {
                    let idx = |j: usize| o * dim * inner + j * inner + k;
                    let m = (0..dim)
                        .map(|j| x[idx(j)])
                        .fold(f32::NEG_INFINITY, f32::max);
                    let s: f32 = (0..dim).map(|j| (x[idx(j)] - m).exp()).sum();
                    let log_s = s.ln();
                    for j in 0..dim {
                        let z = x[idx(j)] - m;
                        out[idx(j)] = if log { z - log_s } else { z.exp() / s };
                    }
                }
            }
            out
        };
        for (outer, dim, inner) in [(6, 97, 1), (6, 41, 5)] {
            let mut x = uneven(outer * dim * inner);
            let at = |o: usize, j: usize| (o * dim + j) * inner;
            x[at(1, 3)] = f32::NAN;
            x[at(2, 5)] = f32::INFINITY;
            x[at(3, 7)] = f32::NEG_INFINITY;
            for j in 0..dim {
                x[at(4, j)] = f32::NEG_INFINITY;
            }
            for log in [false, true] {
                assert_eq!(
                    bits(&softmax(&x, outer, dim, inner, log)),
                    bits(&serial(&x, outer, dim, inner, log)),
                    "inner={inner} log={log}"
                );
            }
        }
    }

    #[test]
    fn matmul_keeps_the_bits_of_nan_and_inf_rows_on_both_sides_of_the_threshold() {
        for (batch, m, k, n) in [(2usize, 9usize, 70usize, 13usize), (3, 41, 130, 523)] {
            let mut a = uneven(batch * m * k);
            let mut b = uneven(k * n);
            a[k + 3] = f32::NAN;
            a[2 * k + 5] = f32::INFINITY;
            a[3 * k + 9] = f32::NEG_INFINITY;
            // Zero times infinity, which a skipped zero would not give.
            a[4 * k + 7] = 0.0;
            b[7 * n + 2] = f32::INFINITY;
            assert_eq!(
                bits(&matmul(&a, &b, m, k, n, batch, true, false)),
                bits(&naive_matmul(&a, &b, m, k, n, batch, true, false)),
                "m={m} k={k} n={n}"
            );
        }
    }

    #[test]
    fn a_refused_thread_leaves_no_chunk_out() {
        let mut out = vec![0usize; 10];
        on_threads(
            out.chunks_mut(3).enumerate(),
            |(t, chunk): (usize, &mut [usize])| chunk.fill(t + 1),
            || Err(std::io::Error::other("refused")),
        );
        assert_eq!(out, [1, 1, 1, 2, 2, 2, 3, 3, 3, 4]);
    }
}
