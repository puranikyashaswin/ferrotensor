//! Matrix multiplication kernels.

use super::coop::LoaderKind;
use super::matvec_q4_fast::apple_subgroups;
use super::skinny::SkinnyTile;
use super::small_m::{self, SmallMLaunch, SmallMTile};
use super::{decode_matvec, decode_matvec_nk, decode_matvec_wide};
use super::{grid, uniform, ComputeEngine, LazyKernel};
use crate::kernel_timing::KernelLabel;
use crate::{DType, UnifiedTensor, WgpuContext};

/// Operand layout understood by the `matmul_blocked` kernel.
#[derive(Clone, Copy)]
#[repr(u32)]
enum Layout {
    /// `a @ b` with `a: [M, K]`, `b: [K, N]`.
    Plain = 0,
    /// `a @ b^T` with `a: [M, K]`, `b: [N, K]`.
    TransposedB = 1,
    /// `a^T @ b` with `a: [K, M]`, `b: [K, N]`.
    TransposedA = 2,
}

impl Layout {
    fn name(self) -> &'static str {
        match self {
            Self::Plain => "a@b",
            Self::TransposedB => "a@bT",
            Self::TransposedA => "aT@b",
        }
    }
}

/// How a matmul combines its product with what `out` holds:
/// `out = alpha * product + beta * out`.
///
/// The product is rounded to f32 before it is scaled and added, so `alpha`
/// gives the same bits as scaling the stored product, and `beta = 1` the same
/// bits as adding the stored product to `out` with [`ComputeEngine::add`].
/// With `beta = 0` the kernels never read `out`, which may then be
/// uninitialised.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Epilogue {
    /// Factor on the product.
    pub alpha: f32,
    /// Factor on the earlier contents of `out`.
    pub beta: f32,
}

impl Epilogue {
    /// `out = product`.
    pub const STORE: Self = Self {
        alpha: 1.0,
        beta: 0.0,
    };
    /// `out = product + out`.
    pub const ACCUMULATE: Self = Self {
        alpha: 1.0,
        beta: 1.0,
    };

    /// `out = alpha * product`.
    #[must_use]
    pub fn scaled(alpha: f32) -> Self {
        Self { alpha, beta: 0.0 }
    }

    /// `[alpha bits, beta bits]` for a kernel's params.
    fn bits(self) -> [u32; 2] {
        [self.alpha.to_bits(), self.beta.to_bits()]
    }
}

/// The kernel [`ComputeEngine::matmul_with_path`] runs: the one
/// [`ComputeEngine::matmul`] would pick, or one forced, so a benchmark or a
/// test can compare them on the same inputs.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatmulPath {
    /// The kernel the router picks for the shape.
    Auto,
    /// The kernels from before the small-M kernel: matrix-vector, thin or
    /// 64x64 tiles.
    Previous,
    /// The small-M kernel.
    SmallM {
        /// The tile, or `None` for the default tile for M on this device.
        tile: Option<SmallMTile>,
        /// How many slices to split K into, or `None` for the heuristic's
        /// count.
        split: Option<u32>,
    },
    /// The decode matvec, for one row against a plainly stored f32 or f16
    /// weight with a multiple of 8 columns, or against an 8-bit weight (K a
    /// multiple of 4; the 8-bit matvec ignores `subgroup`, which must be
    /// false).
    DecodeMatvec {
        /// Reduce with subgroup operations (the device must have them at one
        /// size) instead of in workgroup memory.
        subgroup: bool,
    },
    /// The decode matvec with K split across workgroups and the partial sums
    /// added by a second kernel, for the same products as
    /// [`DecodeMatvec`](Self::DecodeMatvec).
    DecodeMatvecSplit {
        /// Reduce with subgroup operations, as for `DecodeMatvec`.
        subgroup: bool,
        /// How many ranges of K to ask for, 1 to 64; the ranges are whole
        /// steps of 16 rows, so a large count can give fewer.
        splits: u32,
    },
    /// The decode matvec with a wide column tile, for the same products as
    /// [`DecodeMatvec`](Self::DecodeMatvec): a workgroup covers `cols`
    /// columns, so a row of the weight is read in segments of `2 * cols`
    /// bytes of f16, and a thread loads `rows` rows before it uses them. It
    /// reduces in workgroup memory, so it has no subgroup variant. `Auto`
    /// takes it by default for the products the wide heuristic accepts, and
    /// `FERROTENSOR_DECODE_MATVEC=single` turns that off, see
    /// [`ComputeEngine::matmul`].
    DecodeMatvecWide {
        /// Output columns of a workgroup: 16, 32 or 64.
        cols: u32,
        /// Rows a thread loads per step, 1 to 8.
        rows: u32,
    },
    /// A decode matvec for a weight stored `[N, K]` (pass `transposed_b`),
    /// the layout of a checkpoint, where an output column is one contiguous
    /// row of `K` values; `K` must be a multiple of 8. `Auto` takes it for one
    /// row against such an f32 or f16 weight (see [`decode_matvec_nk::routes`]).
    DecodeMatvecNk,
    /// The multi-row matvec, for 2 to 16 rows against a plainly stored f32 or
    /// f16 weight with a multiple of 8 columns and a K that is a multiple of
    /// 4, or against an 8-bit weight (K a multiple of 4): the weight is read
    /// once and every row of `a` is accumulated against it. `Auto` takes it
    /// for 2 to 15 rows only when `FERROTENSOR_MULTIROW=on` was set at engine
    /// creation (it is off by default), and then before the cooperative-matrix
    /// kernel, see [`ComputeEngine::matmul`]; where that kernel does not run,
    /// [`Previous`](Self::Previous) is the kernel it replaces.
    MultiRow {
        /// Output columns of a workgroup for an f32 or f16 weight: 16, 32 or
        /// 64, or `None` for the router's choice. `None` for an 8-bit
        /// weight, which has one tile.
        cols: Option<u32>,
        /// Rows of the weight a thread loads per step for an f32 or f16
        /// weight: 4 or 8, or `None` for the router's choice. `None` for an
        /// 8-bit weight.
        rows: Option<u32>,
    },
}

/// The operand the thin kernel reads as its thin side `t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Thin {
    /// `a`, for an output with few rows.
    A,
    /// `b`, for an output with few columns.
    B,
}

/// Most output rows (or columns) the thin kernel takes: past this the
/// 64x64-tile kernel launches more than one row of tiles.
const THIN_MAX_ROWS: u32 = 64;

/// The thin operand of an `[M, N]` product with `b` stored as `dtype`, if
/// the thin kernel runs it: the shorter output side when it is at most
/// [`THIN_MAX_ROWS`]. With f16 `b` only `a` can be thin, since the f16
/// kernel reads its wide operand as f16; 4-bit `b` keeps the tile kernel.
fn thin_side(dtype: DType, m: u32, n: u32) -> Option<Thin> {
    let (thin, rows, cols) = match dtype {
        DType::FP32 if n < m => (Thin::B, n, m),
        DType::FP32 | DType::FP16 => (Thin::A, m, n),
        DType::Q4 | DType::Q8 => return None,
    };
    // The grid's y dimension counts 32-column blocks.
    (rows <= THIN_MAX_ROWS && cols.div_ceil(32) <= 65_535).then_some(thin)
}

/// The thin operand the thin kernel runs for this product, if any: that of
/// [`thin_side`], except that `a^T @ b` goes to the tile kernel when
/// `transposed_a_skips_thin` is set (the engine sets it on Metal).
fn thin_route(
    layout: Layout,
    dtype: DType,
    (m, n): (u32, u32),
    transposed_a_skips_thin: bool,
) -> Option<Thin> {
    if transposed_a_skips_thin && matches!(layout, Layout::TransposedA) {
        return None;
    }
    thin_side(dtype, m, n)
}

/// Whether the router may send this product to the small-M kernel: that of
/// [`small_m::routes`], except never when `skips` is set (the engine sets it
/// on Metal).
fn small_m_shape_routes(dtype: DType, dims: (u32, u32, u32), skips: bool) -> bool {
    !skips && small_m::routes(dtype, dims)
}

/// The thin kernel's first two param rows, `[rows, K, cols, mode]` then the
/// strides `[t row, t k, out row, out col]` (see matmul_thin.wgsl); the
/// third row carries the epilogue. With `b` thin
/// it computes `out^T = op(b)^T @ op(a)^T` and stores the result transposed.
fn thin_params(layout: Layout, (m, k, n): (u32, u32, u32), thin: Thin) -> [u32; 8] {
    match (thin, layout) {
        (Thin::A, Layout::Plain) => [m, k, n, 0, k, 1, n, 1],
        (Thin::A, Layout::TransposedB) => [m, k, n, 1, k, 1, n, 1],
        (Thin::A, Layout::TransposedA) => [m, k, n, 0, 1, m, n, 1],
        (Thin::B, Layout::Plain) => [n, k, m, 1, 1, n, 1, n],
        (Thin::B, Layout::TransposedB) => [n, k, m, 1, k, 1, 1, n],
        (Thin::B, Layout::TransposedA) => [n, k, m, 0, 1, n, 1, n],
    }
}

impl ComputeEngine {
    /// `out[M, N] = a[M, K] @ b[K, N]`.
    pub fn matmul(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        let dims = (a.shape[0] as u32, a.shape[1] as u32, b.shape[1] as u32);
        self.matmul_run(ctx, Layout::Plain, dims, [a, b, out], Epilogue::STORE);
    }

    /// `out[M, N] = a[M, K] @ b[N, K]^T` (e.g. the input gradient of a
    /// linear layer).
    pub fn matmul_bt(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        let dims = (a.shape[0] as u32, a.shape[1] as u32, b.shape[0] as u32);
        self.matmul_run(ctx, Layout::TransposedB, dims, [a, b, out], Epilogue::STORE);
    }

    /// `out[M, N] = a[K, M]^T @ b[K, N]` (e.g. the weight gradient of a
    /// linear layer).
    pub fn matmul_at(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        let dims = (a.shape[1] as u32, a.shape[0] as u32, b.shape[1] as u32);
        self.matmul_run(ctx, Layout::TransposedA, dims, [a, b, out], Epilogue::STORE);
    }

    /// [`matmul`](Self::matmul) with `b[K, N]` stored as f16
    /// ([`UnifiedTensor::from_f32_as_f16`]). Products and sums are f32.
    pub fn matmul_f16b(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        assert_eq!(b.dtype, DType::FP16, "matmul_f16b: b must be FP16");
        let dims = (a.shape[0] as u32, a.shape[1] as u32, b.shape[1] as u32);
        self.matmul_run(ctx, Layout::Plain, dims, [a, b, out], Epilogue::STORE);
    }

    /// [`matmul_bt`](Self::matmul_bt) with `b[N, K]` stored as f16.
    pub fn matmul_bt_f16b(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        assert_eq!(b.dtype, DType::FP16, "matmul_bt_f16b: b must be FP16");
        let dims = (a.shape[0] as u32, a.shape[1] as u32, b.shape[0] as u32);
        self.matmul_run(ctx, Layout::TransposedB, dims, [a, b, out], Epilogue::STORE);
    }

    /// [`matmul`](Self::matmul) with `b[K, N]` stored in the 4-bit format
    /// ([`UnifiedTensor::from_f32_as_q4`]). Products and sums are f32. This
    /// is the forward product `x · W` of a frozen 4-bit weight `W[K, N]`.
    pub fn matmul_q4b(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        assert_eq!(b.dtype, DType::Q4, "matmul_q4b: b must be Q4");
        let dims = (a.shape[0] as u32, a.shape[1] as u32, b.shape[1] as u32);
        self.matmul_run(ctx, Layout::Plain, dims, [a, b, out], Epilogue::STORE);
    }

    /// [`matmul`](Self::matmul) with `b[K, N]` stored in the 8-bit format
    /// ([`UnifiedTensor::from_f32_as_q8`]). Products and sums are f32. This
    /// is the forward product `x · W` of a frozen 8-bit weight `W[K, N]`.
    ///
    /// # Panics
    ///
    /// When `b` is not Q8, or the device cannot run 8-bit weights (see
    /// [`q8_available`](Self::q8_available)).
    pub fn matmul_q8b(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        assert_eq!(b.dtype, DType::Q8, "matmul_q8b: b must be Q8");
        let dims = (a.shape[0] as u32, a.shape[1] as u32, b.shape[1] as u32);
        self.matmul_run(ctx, Layout::Plain, dims, [a, b, out], Epilogue::STORE);
    }

    /// [`matmul_bt`](Self::matmul_bt) with `b[N, K]` stored in the 8-bit
    /// format. With `b` a frozen 8-bit weight `W` of shape `[K', N']` and
    /// `a = dY[M, N']`, this is the input gradient `dX = dY · Wᵀ` of
    /// `Y = X · W`, read from the same tensor as [`matmul_q8b`](Self::matmul_q8b)
    /// by the 64x64-tile kernel. Products and sums are f32.
    ///
    /// # Panics
    ///
    /// When `b` is not Q8, or the device cannot run 8-bit weights (see
    /// [`q8_available`](Self::q8_available)).
    pub fn matmul_bt_q8b(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        assert_eq!(b.dtype, DType::Q8, "matmul_bt_q8b: b must be Q8");
        let dims = (a.shape[0] as u32, a.shape[1] as u32, b.shape[0] as u32);
        self.matmul_run(ctx, Layout::TransposedB, dims, [a, b, out], Epilogue::STORE);
    }

    /// [`matmul_bt`](Self::matmul_bt) with `b[N, K]` stored in the 4-bit
    /// format. With `b` a frozen 4-bit weight `W` of shape `[K', N']` and
    /// `a = dY[M, N']`, this is the input gradient `dX = dY · Wᵀ` of
    /// `Y = X · W`, read from the same tensor as [`matmul_q4b`](Self::matmul_q4b).
    pub fn matmul_bt_q4b(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
    ) {
        assert_eq!(b.dtype, DType::Q4, "matmul_bt_q4b: b must be Q4");
        let dims = (a.shape[0] as u32, a.shape[1] as u32, b.shape[0] as u32);
        self.matmul_run(ctx, Layout::TransposedB, dims, [a, b, out], Epilogue::STORE);
    }

    /// `out = alpha * a[M, K] @ b[K, N] + beta * out`, with `b` stored as
    /// f32, f16, 4-bit or 8-bit (`ep` holds alpha and beta).
    pub fn matmul_into(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) {
        let dims = (a.shape[0] as u32, a.shape[1] as u32, b.shape[1] as u32);
        self.matmul_run(ctx, Layout::Plain, dims, [a, b, out], ep);
    }

    /// `out = alpha * a[M, K] @ b[N, K]^T + beta * out`, with `b` stored as
    /// f32, f16, 4-bit or 8-bit (`ep` holds alpha and beta).
    pub fn matmul_bt_into(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) {
        let dims = (a.shape[0] as u32, a.shape[1] as u32, b.shape[0] as u32);
        self.matmul_run(ctx, Layout::TransposedB, dims, [a, b, out], ep);
    }

    /// `out = alpha * a[K, M]^T @ b[K, N] + beta * out`, with f32 `b` (`ep`
    /// holds alpha and beta).
    pub fn matmul_at_into(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) {
        let dims = (a.shape[1] as u32, a.shape[0] as u32, b.shape[1] as u32);
        self.matmul_run(ctx, Layout::TransposedA, dims, [a, b, out], ep);
    }

    /// [`matmul`](Self::matmul) (`transposed_b` false) or
    /// [`matmul_bt`](Self::matmul_bt) (true) with the kernel `path` names,
    /// returning the small-M tile and split when that kernel ran. `b` is
    /// f32 or f16, or 4-bit for the previous kernels.
    ///
    /// # Errors
    ///
    /// Returns an error when the shapes do not match, or when the small-M
    /// kernel is asked for with a 4-bit `b`, a tile this device cannot run
    /// or a grid past the dispatch limit.
    #[doc(hidden)]
    pub fn matmul_with_path(
        &self,
        ctx: &WgpuContext,
        transposed_b: bool,
        a: &UnifiedTensor,
        b: &UnifiedTensor,
        out: &UnifiedTensor,
        path: MatmulPath,
    ) -> Result<Option<SmallMLaunch>, String> {
        self.matmul_with_path_into(ctx, transposed_b, [a, b, out], path, Epilogue::STORE)
    }

    /// [`matmul_with_path`](Self::matmul_with_path) with the epilogue `ep`
    /// (see [`matmul_into`](Self::matmul_into)).
    ///
    /// # Errors
    ///
    /// As [`matmul_with_path`](Self::matmul_with_path).
    #[doc(hidden)]
    pub fn matmul_with_path_into(
        &self,
        ctx: &WgpuContext,
        transposed_b: bool,
        [a, b, out]: [&UnifiedTensor; 3],
        path: MatmulPath,
        ep: Epilogue,
    ) -> Result<Option<SmallMLaunch>, String> {
        let ([m, k], [b0, b1]) = (a.shape.as_slice(), b.shape.as_slice()) else {
            return Err(format!(
                "matmul_with_path: a and b must be 2-D, got {:?} and {:?}",
                a.shape, b.shape
            ));
        };
        let (b_k, n) = if transposed_b { (b1, b0) } else { (b0, b1) };
        if b_k != k || out.shape.iter().product::<usize>() != m * n {
            return Err(format!(
                "matmul_with_path: a {:?}, b {:?} (transposed_b {transposed_b}) and out {:?} do not match",
                a.shape, b.shape, out.shape
            ));
        }
        let (m, k, n) = (*m as u32, *k as u32, *n as u32);
        if b.dtype == DType::Q8 {
            return self.matmul_q8_with_path(ctx, transposed_b, (m, k, n), [a, b, out], path, ep);
        }
        let layout = if transposed_b {
            Layout::TransposedB
        } else {
            Layout::Plain
        };
        match path {
            MatmulPath::Auto => Ok(self.matmul_run(ctx, layout, (m, k, n), [a, b, out], ep)),
            MatmulPath::Previous => {
                self.matmul_previous(ctx, layout, (m, k, n), [a, b, out], ep);
                Ok(None)
            }
            MatmulPath::SmallM { tile, split } => {
                if !matches!(b.dtype, DType::FP32 | DType::FP16) {
                    return Err("matmul_with_path: the small-M kernel reads f32 or f16 b".into());
                }
                let tile = match tile {
                    Some(tile) => tile,
                    None => self.small_m_tile(m, transposed_b).ok_or_else(|| {
                        format!("matmul_with_path: no small-M tile for {m} rows fits this device")
                    })?,
                };
                if !self.small_m_fits(tile, transposed_b) {
                    return Err(format!(
                        "matmul_with_path: this device cannot run the small-M tile {tile:?}"
                    ));
                }
                if !Self::small_m_grid_fits(tile, m, n, split) {
                    return Err(format!(
                        "matmul_with_path: the grid of {tile:?} over {m} x {n} with split {split:?} is past the dispatch limit"
                    ));
                }
                Ok(Some(self.matmul_small_m(
                    ctx,
                    transposed_b,
                    (m, k, n),
                    [a, b, out],
                    (tile, split),
                    ep,
                )))
            }
            MatmulPath::DecodeMatvec { subgroup } => {
                let size = self.forced_decode_matvec(transposed_b, (m, n), b, subgroup)?;
                self.matvec_decode(ctx, (k, n), [a, b, out], size, ep);
                Ok(None)
            }
            MatmulPath::DecodeMatvecSplit { subgroup, splits } => {
                let size = self.forced_decode_matvec(transposed_b, (m, n), b, subgroup)?;
                if !(1..=decode_matvec::MAX_SPLITS).contains(&splits) {
                    return Err(format!(
                        "matmul_with_path: the decode matvec takes 1 to {} splits, got {splits}",
                        decode_matvec::MAX_SPLITS
                    ));
                }
                if n.div_ceil(16) > 65_535 {
                    return Err(format!(
                        "matmul_with_path: {n} columns are past the dispatch limit of the split decode matvec"
                    ));
                }
                let split = decode_matvec::split_of(k, splits);
                if !self.matvec_decode_split(ctx, (k, n), [a, b, out], size, split, ep) {
                    return Err(
                        "matmul_with_path: this device refused the split decode matvec".into(),
                    );
                }
                Ok(None)
            }
            MatmulPath::DecodeMatvecWide { cols, rows } => {
                let tile = decode_matvec_wide::Tile { cols, rows };
                if !tile.is_valid() {
                    return Err(format!(
                        "matmul_with_path: the wide decode matvec takes 16, 32 or 64 columns and 1 to {} rows, got {cols} and {rows}",
                        decode_matvec_wide::MAX_ROWS
                    ));
                }
                self.forced_decode_matvec(transposed_b, (m, n), b, false)?;
                if !self.decode_matvec_wide_fits() {
                    return Err(
                        "matmul_with_path: this device cannot run the wide decode matvec".into(),
                    );
                }
                if !self.matvec_decode_wide(ctx, (k, n), [a, b, out], tile, ep) {
                    return Err(
                        "matmul_with_path: this device refused the wide decode matvec".into(),
                    );
                }
                Ok(None)
            }
            MatmulPath::MultiRow { cols, rows } => {
                let tile = self.forced_multirow(transposed_b, (m, k, n), b.dtype, (cols, rows))?;
                if !self.matvec_multirow(ctx, (m, k, n), [a, b, out], tile, ep) {
                    return Err("matmul_with_path: this device refused the multi-row matvec".into());
                }
                Ok(None)
            }
            MatmulPath::DecodeMatvecNk => {
                if m != 1 || !transposed_b {
                    return Err(format!(
                        "matmul_with_path: the [N, K] decode matvec takes one row against a transposed b, got {m} rows (transposed_b {transposed_b})"
                    ));
                }
                if !matches!(b.dtype, DType::FP32 | DType::FP16) || !k.is_multiple_of(8) {
                    return Err(format!(
                        "matmul_with_path: the [N, K] decode matvec reads an f32 or f16 b with K a multiple of 8, got {:?} with K {k}",
                        b.dtype
                    ));
                }
                if !self.decode_matvec_nk_fits() {
                    return Err(
                        "matmul_with_path: this device cannot run the [N, K] decode matvec".into(),
                    );
                }
                if !self.matvec_decode_nk(ctx, (k, n), [a, b, out], ep) {
                    return Err(
                        "matmul_with_path: this device refused the [N, K] decode matvec".into(),
                    );
                }
                Ok(None)
            }
        }
    }

    /// The subgroup size a forced decode matvec reduces with (`None`: in
    /// workgroup memory), or why this product or device cannot run it.
    fn forced_decode_matvec(
        &self,
        transposed_b: bool,
        (m, n): (u32, u32),
        b: &UnifiedTensor,
        subgroup: bool,
    ) -> Result<Option<u32>, String> {
        if m != 1 || transposed_b {
            return Err(format!(
                "matmul_with_path: the decode matvec takes one row against a [K, N] weight, got {m} rows (transposed_b {transposed_b})"
            ));
        }
        if !matches!(b.dtype, DType::FP32 | DType::FP16) || !n.is_multiple_of(8) {
            return Err(format!(
                "matmul_with_path: the decode matvec reads an f32 or f16 b with a multiple of 8 columns, got {:?} with {n}",
                b.dtype
            ));
        }
        if !self.decode_matvec_fits() {
            return Err("matmul_with_path: this device cannot run the decode matvec".into());
        }
        if subgroup {
            let size = self.decode_matvec_subgroup_size().ok_or_else(|| {
                "matmul_with_path: this device has no fixed subgroup size".to_string()
            })?;
            Ok(Some(size))
        } else {
            Ok(None)
        }
    }

    /// Runs `out[M, N] = alpha * op(a) @ op(b) + beta * out` with the kernel
    /// that suits the shape and `b`'s storage, trying in order: the multi-row
    /// matvec for 2 to 15 rows against a plainly stored f32, f16 or 8-bit
    /// weight when `FERROTENSOR_MULTIROW` is `on` (off by default; see
    /// `multirow::takes`), the cooperative-matrix kernel for f16 weights when
    /// it is turned on, the skinny kernel for f32 products with at most 64
    /// columns, the decode
    /// `[N, K]` decode matvec for one row against a transposed f32 or f16
    /// weight ([`decode_matvec_nk::routes`]), the decode matvec for one row
    /// against a plainly stored weight that
    /// [`decode_matvec::routes`] takes (the wide tile of
    /// [`decode_matvec_wide::auto_tile`] when the grid is large enough, which
    /// is the default, else the single pass, and always the single pass when
    /// `FERROTENSOR_DECODE_MATVEC=single` was set at engine creation; see
    /// [`decode_matvec::auto_split`]), the lane kernel for 2 to 4 rows against
    /// a 4-bit weight inside a [`q4_lane_rows`](Self::q4_lane_rows) on an Apple
    /// GPU (see q4_lanes.rs), the small-M kernel when
    /// [`small_m::routes`] takes the shape, a tile fits the device and the
    /// device does not skip that kernel (Metal), else
    /// [`matmul_previous`](Self::matmul_previous). Returns the small-M tile
    /// and split when that kernel ran.
    fn matmul_run(
        &self,
        ctx: &WgpuContext,
        layout: Layout,
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> Option<SmallMLaunch> {
        let coop_layout = match layout {
            Layout::Plain => Some(false),
            Layout::TransposedB => Some(true),
            Layout::TransposedA => None,
        };
        // A 4-bit or 8-bit weight routes here only with FERROTENSOR_COOP_QUANT=1
        // (`coop_routes`). Then the few-row Q4 matvec still takes small plain
        // Q4 products, such as chunked prefill (see `q4_rows_routes`).
        let keep_q4_rows = || {
            b.dtype == DType::Q4
                && matches!(layout, Layout::Plain)
                && ep == Epilogue::STORE
                && self.q4_rows_routes(ctx, b, (m, k))
        };
        let multirow = || self.matvec_multirow_routed(ctx, (m, k, n), [a, b, out], ep);
        let coop = || {
            coop_layout
                .filter(|_| self.coop_routes(b.dtype, (m, k, n)) && !keep_q4_rows())
                .is_some_and(|transposed_b| {
                    self.matmul_coop(
                        ctx,
                        (transposed_b, LoaderKind::Plain),
                        (m, k, n),
                        [a, b, out],
                        ep,
                    )
                })
        };
        if head_kernel(layout, multirow, coop).is_some() {
            return None;
        }
        if b.dtype == DType::Q8 {
            assert!(
                !matches!(layout, Layout::TransposedA),
                "a Q8 weight is read as `a @ b` or `a @ b^T` only"
            );
            let transposed_b = matches!(layout, Layout::TransposedB);
            return self.matmul_q8(ctx, transposed_b, (m, k, n), [a, b, out], ep);
        }
        if let Some((transposed_b, tile)) = self.skinny_route(layout, b.dtype, (m, n)) {
            self.matmul_skinny(ctx, transposed_b, (m, k, n), [a, b, out], tile, ep);
            return None;
        }
        if m == 1
            && matches!(layout, Layout::TransposedB)
            && decode_matvec_nk::routes(b.dtype, (k, n))
            && self.decode_matvec_nk_fits()
            && self.matvec_decode_nk(ctx, (k, n), [a, b, out], ep)
        {
            return None;
        }
        if m == 1
            && matches!(layout, Layout::Plain)
            && decode_matvec::routes(b.dtype, (k, n))
            && self.matvec_decode_wide_routed(ctx, (k, n), [a, b, out], ep)
        {
            return None;
        }
        if m == 1
            && matches!(layout, Layout::Plain)
            && decode_matvec::routes(b.dtype, (k, n))
            && self.decode_matvec_fits()
        {
            let subgroup = self.decode_matvec_subgroup_size();
            self.matvec_decode_routed(ctx, (k, n), [a, b, out], subgroup, ep);
            return None;
        }
        if matches!(layout, Layout::Plain) && ep == Epilogue::STORE {
            if let Some(config) = self.q4_lanes_routes(ctx, (m, k, n), [a, b, out]) {
                self.matmul_q4_lanes(ctx, config, (m, k, n), [a, b, out]);
                return None;
            }
        }
        if matches!(layout, Layout::Plain)
            && ep == Epilogue::STORE
            && self.q4_rows_routes(ctx, b, (m, k))
        {
            self.matvec_q4_rows(ctx, (m, k, n), [a, b, out]);
            return None;
        }
        if let Some((transposed_b, tile)) = self.small_m_route(layout, b.dtype, (m, k, n)) {
            return Some(self.matmul_small_m(
                ctx,
                transposed_b,
                (m, k, n),
                [a, b, out],
                (tile, None),
                ep,
            ));
        }
        self.matmul_previous(ctx, layout, (m, k, n), [a, b, out], ep);
        None
    }

    /// Whether `b` is stored `[N, K]` and the tile, when the router sends an
    /// `[M, N]` product of `layout` with a `dtype` weight to the skinny
    /// kernel: f32 `b`, `a` stored `[M, K]`, and N the short side of at most
    /// 64 columns, where the thin kernel would run the transposed product.
    fn skinny_route(
        &self,
        layout: Layout,
        dtype: DType,
        (m, n): (u32, u32),
    ) -> Option<(bool, SkinnyTile)> {
        let transposed_b = match layout {
            Layout::Plain => false,
            Layout::TransposedB => true,
            Layout::TransposedA => return None,
        };
        if dtype != DType::FP32 || thin_side(dtype, m, n) != Some(Thin::B) {
            return None;
        }
        self.skinny_tile(m, n).map(|tile| (transposed_b, tile))
    }

    /// Whether `b` is stored `[N, K]` and the default tile, when the router
    /// sends a product of `layout` with a `dtype` weight to the small-M
    /// kernel.
    fn small_m_route(
        &self,
        layout: Layout,
        dtype: DType,
        (m, k, n): (u32, u32, u32),
    ) -> Option<(bool, SmallMTile)> {
        let transposed_b = match layout {
            Layout::Plain => false,
            Layout::TransposedB => true,
            Layout::TransposedA => return None,
        };
        if !small_m_shape_routes(dtype, (m, k, n), self.small_m_skips) {
            return None;
        }
        let tile = self
            .small_m_tile(m, transposed_b)
            .filter(|tile| tile.bk >= small_m::ROUTE_MIN_BK)?;
        Self::small_m_grid_fits(tile, m, n, None).then_some((transposed_b, tile))
    }

    /// Runs `out[M, N] = alpha * op(a) @ op(b) + beta * out` with the kernels
    /// from before the small-M kernel: the matrix-vector kernel for one row
    /// stored plainly, the thin kernel when [`thin_route`] finds a thin
    /// operand, else the 64x64-tile kernel.
    fn matmul_previous(
        &self,
        ctx: &WgpuContext,
        layout: Layout,
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) {
        // The 4-bit matrix-vector kernel has no epilogue; the tile kernel
        // takes the row when one is asked for.
        if m == 1
            && matches!(layout, Layout::Plain)
            && (b.dtype != DType::Q4 || ep == Epilogue::STORE)
        {
            self.matvec(ctx, (k, n), [a, b, out], ep);
            return;
        }
        if let Some(thin) = thin_route(layout, b.dtype, (m, n), self.transposed_a_skips_thin) {
            let kernel = match b.dtype {
                DType::FP16 => &self.matmul_thin_h,
                _ => &self.matmul_thin,
            };
            let (t, w) = match thin {
                Thin::A => (a, b),
                Thin::B => (b, a),
            };
            let params = thin_params(layout, (m, k, n), thin);
            let (rows, cols) = (params[0], params[2]);
            let [alpha, beta] = ep.bits();
            let label = KernelLabel {
                entry: kernel.entry_point,
                layout: layout.name(),
                size_class: match thin {
                    Thin::A => "m<=64",
                    Thin::B => "n<=64",
                },
            };
            let mut padded = [0u32; 12];
            padded[..8].copy_from_slice(&params);
            padded[8..10].copy_from_slice(&[alpha, beta]);
            let params = uniform(ctx, bytemuck::cast_slice(&padded));
            // One 16x16 workgroup per 8 rows by 32 columns of the thin product.
            self.run_labeled(
                ctx,
                kernel,
                label,
                &[
                    (0, t.buffer()),
                    (1, w.buffer()),
                    (2, out.buffer()),
                    (3, &params),
                ],
                (rows.div_ceil(8), cols.div_ceil(32), 1),
            );
            return;
        }
        let kernel = match b.dtype {
            DType::FP32 => &self.matmul,
            DType::FP16 => &self.matmul_h,
            DType::Q4 => &self.matmul_q4,
            DType::Q8 => unreachable!("Q8 products run in matmul_q8"),
        };
        // The 4-bit kernel reads log2 of the group size above the layout.
        let mode = layout as u32 | b.q4_group().map_or(0, |g| g.size().trailing_zeros() << 8);
        let [alpha, beta] = ep.bits();
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[m, k, n, mode, alpha, beta, 0, 0]),
        );
        // One 16x16 workgroup per 64x64 output tile.
        self.run_labeled(
            ctx,
            kernel,
            matmul_label(kernel, layout, m, k, n),
            &[
                (0, a.buffer()),
                (1, b.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            (n.div_ceil(64), m.div_ceil(64), 1),
        );
    }

    /// `out[1, N] = alpha * a[1, K] @ b[K, N] + beta * out` (`ep`), the shape
    /// of every linear layer when decoding one token: the threads of a
    /// workgroup split K, where the 64x64-tile kernel would compute one
    /// useful row of 64. The 4-bit kernel takes only `Epilogue::STORE`.
    fn matvec(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) {
        if self.q4_fast_routes(ctx, b, k) && ep == Epilogue::STORE {
            let group = b.q4_group().map_or(64, |g| g.size() as u32);
            if group == 64 && apple_subgroups(ctx) {
                self.matvec_q4_open(ctx, (k, n), [a, b, out]);
                return;
            }
            let config = self.q4_fast_config(ctx, n, group);
            self.matvec_q4_fast_unchecked(ctx, config, (k, n), [a, b, out]);
            return;
        }
        let (kernel, columns_per_group, log2_group) = match b.dtype {
            DType::FP32 => (&self.matvec, 32, 0),
            DType::FP16 => (&self.matvec_h, 32, 0),
            DType::Q4 => (
                &self.matvec_q4,
                8,
                b.q4_group().map_or(0, |g| g.size().trailing_zeros()),
            ),
            DType::Q8 => unreachable!("Q8 products run in matmul_q8"),
        };
        // The f32 and f16 kernels read the epilogue where the 4-bit one reads
        // the group size; the 4-bit kernel only runs with Epilogue::STORE.
        let [alpha, beta] = ep.bits();
        let tail = match b.dtype {
            DType::Q4 => [log2_group, 0],
            DType::FP32 | DType::FP16 => [alpha, beta],
            DType::Q8 => unreachable!("Q8 products run in matmul_q8"),
        };
        let params = uniform(ctx, bytemuck::cast_slice(&[k, n, tail[0], tail[1]]));
        self.run(
            ctx,
            kernel,
            &[
                (0, a.buffer()),
                (1, b.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            grid(n.div_ceil(columns_per_group)),
        );
    }
}

/// The kernel at the head of the router that recorded a product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Head {
    MultiRow,
    Coop,
}

/// Records a product with a multi-row kernel, else with the cooperative-matrix
/// kernel; each closure returns whether its kernel recorded it, and `None`
/// leaves the product to the later kernels.
// Multi-row goes first so that `FERROTENSOR_MULTIROW=on` also holds where the
// cooperative-matrix kernel takes the shape. A device that refuses its shader
// still gets that kernel and not a slower one. It reads only a `[K, N]` weight.
fn head_kernel(
    layout: Layout,
    multirow: impl FnOnce() -> bool,
    coop: impl FnOnce() -> bool,
) -> Option<Head> {
    if matches!(layout, Layout::Plain) && multirow() {
        Some(Head::MultiRow)
    } else if coop() {
        Some(Head::Coop)
    } else {
        None
    }
}

/// The kernel timing label of a matmul: its layout and a size class, since
/// decode rows (`m <= 4`), LoRA-rank shapes and large products run
/// differently.
fn matmul_label(kernel: &LazyKernel, layout: Layout, m: u32, k: u32, n: u32) -> KernelLabel {
    let size_class = if m <= 4 {
        "m<=4"
    } else if m.min(k).min(n) <= 64 {
        "min dim<=64"
    } else if u64::from(m) * u64::from(n) < 1 << 20 {
        "out<1M"
    } else {
        "out>=1M"
    };
    KernelLabel {
        entry: kernel.entry_point,
        layout: layout.name(),
        size_class,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        head_kernel, small_m_shape_routes, thin_params, thin_route, thin_side, DType, Head, Layout,
        Thin,
    };
    use crate::engine::coop::weight_routes;
    use crate::engine::multirow::{takes, MultirowMode};

    /// The kernel the head of the router picks on a device with cooperative
    /// matrices and the workgroup limits of an NVIDIA GPU.
    fn head(
        mode: MultirowMode,
        quant: bool,
        layout: Layout,
        dtype: DType,
        dims: (u32, u32, u32),
    ) -> Option<Head> {
        head_kernel(
            layout,
            || takes(mode, (1024, 32_768), dtype, dims),
            || weight_routes(quant, dtype, dims),
        )
    }

    #[test]
    fn multirow_goes_before_the_cooperative_matrix_kernel_only_when_on() {
        use Head::{Coop, MultiRow};
        let (on, off) = (MultirowMode::On, MultirowMode::Off);
        // (rows, dtype, FERROTENSOR_COOP_QUANT, kernel when off, when on).
        // `None` is a product that neither kernel takes.
        let cases = [
            (1, DType::FP16, false, None, None),
            (2, DType::FP16, false, Some(Coop), Some(MultiRow)),
            (8, DType::FP16, false, Some(Coop), Some(MultiRow)),
            (15, DType::FP16, false, Some(Coop), Some(MultiRow)),
            (16, DType::FP16, false, Some(Coop), Some(Coop)),
            (1, DType::FP32, false, None, None),
            (2, DType::FP32, false, None, Some(MultiRow)),
            (8, DType::FP32, false, None, Some(MultiRow)),
            (15, DType::FP32, false, None, Some(MultiRow)),
            (16, DType::FP32, false, None, None),
            (1, DType::Q8, false, None, None),
            (2, DType::Q8, false, None, Some(MultiRow)),
            (8, DType::Q8, false, None, Some(MultiRow)),
            (15, DType::Q8, false, None, Some(MultiRow)),
            (16, DType::Q8, false, None, None),
            (1, DType::Q8, true, None, None),
            (2, DType::Q8, true, Some(Coop), Some(MultiRow)),
            (8, DType::Q8, true, Some(Coop), Some(MultiRow)),
            (15, DType::Q8, true, Some(Coop), Some(MultiRow)),
            (16, DType::Q8, true, Some(Coop), Some(Coop)),
            (8, DType::Q4, false, None, None),
            (8, DType::Q4, true, Some(Coop), Some(Coop)),
        ];
        for (m, dtype, quant, when_off, when_on) in cases {
            let what = format!("m {m} {dtype:?} quant {quant}");
            let dims = (m, 2048, 2048);
            assert_eq!(
                head(off, quant, Layout::Plain, dtype, dims),
                when_off,
                "off: {what}"
            );
            assert_eq!(
                head(on, quant, Layout::Plain, dtype, dims),
                when_on,
                "on: {what}"
            );
            // A transposed weight is never the multi-row kernel's.
            assert_eq!(
                head(on, quant, Layout::TransposedB, dtype, dims),
                when_off,
                "on, transposed: {what}"
            );
        }
        // A shape the multi-row kernel does not take stays where it was.
        assert_eq!(
            head(on, false, Layout::Plain, DType::FP16, (8, 2048, 64)),
            Some(Coop)
        );
    }

    #[test]
    fn a_product_the_multirow_kernel_does_not_record_goes_to_the_cooperative_one() {
        // The device refused the shader: the kernel returns `false`.
        assert_eq!(
            head_kernel(Layout::Plain, || false, || true),
            Some(Head::Coop)
        );
        assert_eq!(head_kernel(Layout::Plain, || false, || false), None);
        // A recorded product is not recorded a second time.
        let mut coop_asked = false;
        let head = head_kernel(
            Layout::Plain,
            || true,
            || {
                coop_asked = true;
                true
            },
        );
        assert_eq!(head, Some(Head::MultiRow));
        assert!(!coop_asked);
        // A device whose workgroups are too small for the kernel keeps the old route.
        for dtype in [DType::FP16, DType::Q8] {
            let dims = (8, 2048, 2048);
            assert!(!takes(MultirowMode::On, (64, 32_768), dtype, dims));
            assert!(!takes(MultirowMode::On, (1024, 4096), dtype, dims));
        }
    }

    /// The thin kernel's indexing on the host: `out(r, c) = sum t(r, k) w(k, c)`
    /// through the params' strides and layout mode.
    fn thin_on_host(params: [u32; 8], t: &[f32], w: &[f32], out_len: usize) -> Vec<f32> {
        let [rows, k, cols, mode, t_row, t_k, out_row, out_col] = params.map(|v| v as usize);
        let mut out = vec![f32::NAN; out_len];
        for r in 0..rows {
            for c in 0..cols {
                out[r * out_row + c * out_col] = (0..k)
                    .map(|kk| {
                        let wv = if mode == 0 {
                            w[kk * cols + c]
                        } else {
                            w[c * k + kk]
                        };
                        t[r * t_row + kk * t_k] * wv
                    })
                    .sum();
            }
        }
        out
    }

    fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| x[(i % rows) * cols + i / rows])
            .collect()
    }

    #[test]
    fn thin_params_index_every_layout_from_either_side() {
        let (m, k, n) = (3, 5, 4);
        // Small integers keep every sum exact.
        let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 - 3.0).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 - 2.0).collect();
        let mut want = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                want[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
            }
        }
        let a_t = transpose(&a, m, k);
        let b_t = transpose(&b, k, n);
        let stored = [
            (Layout::Plain, &a, &b),
            (Layout::TransposedB, &a, &b_t),
            (Layout::TransposedA, &a_t, &b),
        ];
        for (layout, a_s, b_s) in stored {
            for thin in [Thin::A, Thin::B] {
                let params = thin_params(layout, (m as u32, k as u32, n as u32), thin);
                let (t, w) = match thin {
                    Thin::A => (a_s, b_s),
                    Thin::B => (b_s, a_s),
                };
                assert_eq!(
                    thin_on_host(params, t, w, m * n),
                    want,
                    "{} with {thin:?} thin",
                    layout.name()
                );
            }
        }
    }

    #[test]
    fn thin_side_picks_the_short_output_side() {
        // A short pass against an f16 weight, forward and input gradient.
        assert_eq!(thin_side(DType::FP16, 40, 2048), Some(Thin::A));
        assert_eq!(thin_side(DType::FP16, 64, 8192), Some(Thin::A));
        assert_eq!(thin_side(DType::FP16, 65, 2048), None);
        // LoRA products of rank 8: x @ A has 8 columns, (x A) @ B and dB few rows.
        assert_eq!(thin_side(DType::FP32, 200, 8), Some(Thin::B));
        assert_eq!(thin_side(DType::FP32, 8, 2048), Some(Thin::A));
        assert_eq!(thin_side(DType::FP32, 64, 64), Some(Thin::A));
        assert_eq!(thin_side(DType::FP32, 100, 100), None);
        // f16 b can only be the wide side; 4-bit b keeps the tile kernel.
        assert_eq!(thin_side(DType::FP16, 200, 8), None);
        assert_eq!(thin_side(DType::Q4, 3, 2048), None);
        // More 32-column blocks than one grid dimension holds.
        assert_eq!(thin_side(DType::FP32, 8, 65_535 * 32 + 1), None);
    }

    #[test]
    fn transposed_a_skips_thin_only_when_the_flag_is_set() {
        // The LoRA gradient shapes (m, n): a^T @ b with 8 output rows or columns.
        let shapes = [(8, 576), (576, 8)];
        for (m, n) in shapes {
            let thin = if m < n { Thin::A } else { Thin::B };
            assert_eq!(
                thin_route(Layout::TransposedA, DType::FP32, (m, n), false),
                Some(thin)
            );
        }
        for dtype in [DType::FP32, DType::FP16] {
            for (m, n) in shapes {
                assert_eq!(thin_route(Layout::TransposedA, dtype, (m, n), true), None);
                // Without the flag, and in the other layouts with it, the
                // route is that of `thin_side`.
                assert_eq!(
                    thin_route(Layout::TransposedA, dtype, (m, n), false),
                    thin_side(dtype, m, n)
                );
                for layout in [Layout::Plain, Layout::TransposedB] {
                    for flag in [false, true] {
                        assert_eq!(
                            thin_route(layout, dtype, (m, n), flag),
                            thin_side(dtype, m, n)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn small_m_skips_only_when_the_flag_is_set() {
        // The LM-head product of a batch of 8 and a projection at batch 2.
        let shapes = [(168, 576, 49_152), (256, 576, 1536), (16, 576, 576)];
        for dtype in [DType::FP32, DType::FP16] {
            for dims in shapes {
                assert!(small_m_shape_routes(dtype, dims, false), "{dims:?}");
                assert!(!small_m_shape_routes(dtype, dims, true), "{dims:?}");
            }
        }
        // Shapes the kernel never takes stay off it either way, and so does Q8.
        for flag in [false, true] {
            assert!(!small_m_shape_routes(DType::FP16, (15, 576, 576), flag));
            assert!(!small_m_shape_routes(DType::FP16, (257, 576, 576), flag));
            assert!(!small_m_shape_routes(DType::Q8, (168, 576, 4096), flag));
        }
    }
}
