//! The 8-bit weight kernels: a decode matvec for one row against a
//! [`DType::Q8`](crate::DType::Q8) weight, single pass or split over K (matvec_decode_q8.wgsl),
//! the multi-row matvec for 2 to 15 rows (multirow.rs),
//! and the 64x64-tile matmul for every other row count, generated from
//! matmul.wgsl.
//!
//! Both are modules of their own, built the first time a Q8 product runs and
//! inside `catch_errors`, so a shader error on one backend costs the Q8
//! route and never the f16 and f32 kernels. A device that refuses the matvec
//! runs one-row products through the tile kernel; a device that refuses the
//! tile kernel cannot run Q8 weights at all, which
//! [`ComputeEngine::q8_available`] reports before any is built.

use super::matmul::MatmulPath;
use super::small_m::{split_count, split_k, SmallMLaunch, SmallMTile};
use super::{grid, immediate_params, uniform, ComputeEngine, Epilogue, Kernel};
use crate::kernel_timing::KernelLabel;
use crate::q8::BLOCK;
use crate::{UnifiedTensor, WgpuContext};
use std::sync::OnceLock;

/// Threads of one matvec workgroup, fixed by the shader: 32 columns by 8
/// slices of each column's blocks.
const THREADS: u32 = 256;

/// Output columns one matvec workgroup covers, fixed by the shader.
const COLS: u32 = 32;

/// Bytes of workgroup memory the matvec declares: one f32 per thread.
const WORKGROUP_BYTES: u32 = 4 * THREADS;

/// Elements of K one pass of the 8 slices covers (one block each); a split
/// is a whole number of these, so it starts on a block of slice 0.
const SPLIT_STEP: u32 = 8 * BLOCK as u32;

/// Most splits of K a Q8 decode matvec takes, which bounds the partial sums
/// at `MAX_SPLITS * N` f32 and the grid's y dimension.
pub(super) const MAX_SPLITS: u32 = 64;

/// Most column workgroups of a split launch: the split index takes the y
/// dimension, so x cannot spill.
const MAX_SPLIT_GROUPS: u32 = 65_535;

/// Most rows the router sends to the small-M kernel for a Q8 weight. The
/// kernel beat the tile kernel at every row count from 1 to 256 on an A10G
/// (`matmul_bench --q8`), by 1.0x to 13x; above this the f16 limit of the
/// kernel applies. One row of the plain product runs the decode matvec
/// first.
pub(super) const SMALL_M_Q8_MAX_ROWS: u32 = 256;

/// The K step of the small-M tile for a Q8 weight. Half the default 32 halves
/// the workgroup memory, so more workgroups share a compute unit: 12 to 15%
/// faster at 32 to 64 rows on an A10G, 2% slower at 16.
const SMALL_M_Q8_BK: u32 = 16;

const MATVEC_SRC: &str = include_str!("../shaders/matvec_decode_q8.wgsl");

/// The matvec's two entry points.
struct MatvecKernels {
    single: Kernel,
    split: Kernel,
}

/// The Q8 kernels of one engine, each compiled the first time it is asked
/// for; `None` inside is a kernel this device refused.
pub(super) struct Q8Kernels {
    tile: OnceLock<Option<Kernel>>,
    matvec: OnceLock<Option<MatvecKernels>>,
}

impl Q8Kernels {
    pub(super) fn new() -> Self {
        Self {
            tile: OnceLock::new(),
            matvec: OnceLock::new(),
        }
    }
}

/// The WGSL of the Q8 decode matvec, a module of its own.
pub(super) fn matvec_source() -> String {
    MATVEC_SRC.replace("\r\n", "\n")
}

/// The loader of one element of `b` in the tile kernel. Layout 0 (`a @ b`)
/// reads storage index `gn * kp + gk` of the `[N, KP]` order, `kp` being `k`
/// rounded up to 32. Layout 1 (`a @ b^T`, the input gradient of a frozen
/// weight `W[K', N']` with `k = N'` and `n = K'`) reads the same storage
/// from the other side: `gk * kp + gn` with `kp` being `n` rounded up to 32,
/// where consecutive `gn` are adjacent. Either way the code is the int8 at
/// that index (`extractBits`) and the f16 scale of its block of 32 follows
/// all the codes, which are `n * kp / 4` words in layout 0 and `k * kp / 4`
/// in layout 1.
const TILE_B_LOAD: &str = "\
    var kp = (k + 31u) & ~31u;
    var s = gn * kp + gk;
    var words = (n * kp) >> 2u;
    if (mode == 1u) {
        kp = (n + 31u) & ~31u;
        s = gk * kp + gn;
        words = (k * kp) >> 2u;
    }
    let code = extractBits(bitcast<i32>(mmb_b[s >> 2u]), (s & 3u) * 8u, 8u);
    let blk = s >> 5u;
    let scale = unpack2x16float(mmb_b[words + (blk >> 1u)])[blk & 1u];
    return f32(code) * scale;";

/// `matmul_blocked_q8`: the matmul kernel with `b` in the 8-bit format of
/// [`crate::q8`], generated from matmul.wgsl like the f16 and 4-bit kernels:
/// only the `b` binding, its loader and the layout whose `b` runs along k
/// differ. It reads layouts 0 (`a @ b`) and 1 (`a @ b^T`), see
/// [`TILE_B_LOAD`]; layout 0 is the one whose `b` runs along k in storage.
pub(super) fn tile_source() -> Result<String, String> {
    const B_DECL: &str = "var<storage, read> mmb_b: array<f32>;";
    const B_LOAD: &str =
        "    if (mode == 1u) { return mmb_b[gn * k + gk]; }\n    return mmb_b[gk * n + gn];";
    const K_INNER: &str = "fn mmb_b_k_inner(mode: u32) -> bool { return mode == 1u; }";
    // A Windows checkout with core.autocrlf has CRLF line ends, which the
    // multi-line pattern would not match.
    let src = include_str!("../shaders/matmul.wgsl").replace("\r\n", "\n");
    if ![B_DECL, B_LOAD, K_INNER].iter().all(|p| src.contains(p)) {
        return Err("matmul.wgsl no longer has the loader the 8-bit kernel rewrites".into());
    }
    // matmul.wgsl reads a and writes out through the activation names, which
    // here are f32 storage.
    let prefix = concat!(
        include_str!("../shaders/act_f32.wgsl"),
        include_str!("../shaders/act_in_f32.wgsl")
    );
    let src = src
        .replace(B_LOAD, TILE_B_LOAD)
        .replace(
            K_INNER,
            "fn mmb_b_k_inner(mode: u32) -> bool { return mode == 0u; }",
        )
        .replace(B_DECL, "var<storage, read> mmb_b: array<u32>;")
        .replace("matmul_blocked", "matmul_blocked_q8");
    Ok(format!("{prefix}\n{src}"))
}

/// The split of K into ranges, as `(splits, elements per split)`, the router
/// gives a decode product of `[K, N]` on a device whose fill target is
/// `target` workgroups, or `None` for the single pass.
// A grid of N / 32 workgroups that reaches the target keeps the single pass.
// Below it K is split until the grid does, but never into ranges of fewer
// than 4 passes of the slices (see `split_count`). The target is the one of
// the f16 decode matvec. It is not tuned for this kernel.
pub(super) fn auto_split(k: u32, n: u32, target: u32) -> Option<(u32, u32)> {
    if AUTO_SPLIT {
        fill_split(k, n, target)
    } else {
        None
    }
}

/// Off: the f16 split decode matvec ran slower than its single pass in every
/// decode cell of an NVIDIA A10G run (29 Nov 2026), and this kernel's split
/// is unmeasured, so the router keeps the single pass until a run shows a win.
/// The forced path still runs the split.
const AUTO_SPLIT: bool = false;

/// The fill heuristic behind [`auto_split`], kept for a later tuning run.
fn fill_split(k: u32, n: u32, target: u32) -> Option<(u32, u32)> {
    let kp = k.next_multiple_of(BLOCK as u32);
    let wanted = split_count(n.div_ceil(COLS), kp, SPLIT_STEP, target);
    let (splits, per) = split_k(kp, SPLIT_STEP, wanted.clamp(1, MAX_SPLITS));
    (splits > 1).then_some((splits, per))
}

/// Compiles the tile kernel, or returns why the device refused it.
fn compile_tile(ctx: &WgpuContext, immediates: bool) -> Result<Kernel, String> {
    let mut src = tile_source()?;
    if immediates {
        src = immediate_params(&src);
    }
    let module = ctx.catch_errors(|| {
        ctx.shader_checks()
            .module(&ctx.device, "matmul_blocked_q8", src)
    })?;
    ctx.catch_errors(|| Kernel::new(ctx, &module, "matmul_blocked_q8"))
}

/// Compiles the matvec entry points, or returns why the device refused them.
fn compile_matvec(ctx: &WgpuContext, immediates: bool) -> Result<MatvecKernels, String> {
    let mut src = matvec_source();
    if immediates {
        src = immediate_params(&src);
    }
    let module = ctx.catch_errors(|| {
        ctx.shader_checks()
            .module(&ctx.device, "matvec_decode_q8", src)
    })?;
    ctx.catch_errors(|| MatvecKernels {
        single: Kernel::new(ctx, &module, "matvec_decode_q8"),
        split: Kernel::new(ctx, &module, "matvec_decode_q8_split"),
    })
}

/// The kernel timing label of a Q8 dispatch.
fn label(entry: &'static str, layout: &'static str, m: u32) -> KernelLabel {
    KernelLabel {
        entry,
        layout,
        size_class: if m <= 4 { "m<=4" } else { "m>4" },
    }
}

impl ComputeEngine {
    /// The tile kernel, compiled on the first call, or `None` when this
    /// device cannot build it.
    fn q8_tile_kernel(&self, ctx: &WgpuContext) -> Option<&Kernel> {
        self.q8
            .tile
            .get_or_init(|| match compile_tile(ctx, self.immediates) {
                Ok(kernel) => Some(kernel),
                Err(e) => {
                    log::warn!("8-bit weights are off, the tile kernel did not build: {e}");
                    None
                }
            })
            .as_ref()
    }

    /// The decode matvec, compiled on the first call, or `None` when this
    /// device cannot build it.
    fn q8_matvec_kernels(&self, ctx: &WgpuContext) -> Option<&MatvecKernels> {
        self.q8
            .matvec
            .get_or_init(|| match compile_matvec(ctx, self.immediates) {
                Ok(kernels) => Some(kernels),
                Err(e) => {
                    log::warn!("the 8-bit decode matvec is off, the tile kernel runs: {e}");
                    None
                }
            })
            .as_ref()
    }

    /// Whether this device runs 8-bit weights: whether the tile kernel, which
    /// every product of a Q8 weight can fall back to, builds here. Builds it
    /// on the first call.
    pub fn q8_available(&self, ctx: &WgpuContext) -> bool {
        self.q8_tile_kernel(ctx).is_some()
    }

    /// Whether this device has the threads and workgroup memory of the
    /// decode matvec.
    fn q8_matvec_fits(&self) -> bool {
        THREADS <= self.small_m_max_threads && WORKGROUP_BYTES <= self.small_m_max_bytes
    }

    /// Records `out[M, N] = alpha * a[M, K] @ b[K, N] + beta * out` (`ep`)
    /// for a [`DType::Q8`](crate::DType::Q8) `b`: the decode matvec for one row of a K that
    /// is a multiple of 4, split over K when its grid is small, the
    /// multi-row matvec for 2 to 15 rows of such a K only when
    /// `FERROTENSOR_MULTIROW=on` (off by default), the small-M split-K kernel
    /// for the rows [`small_m_q8_tile`](Self::small_m_q8_tile) takes, else the
    /// tile kernel. With `transposed_b`, `b` is the stored weight `W[N, K]`
    /// and the product is `a[M, K] @ W^T`: the small-M or the tile kernel.
    /// Returns the small-M tile and split when that kernel ran.
    ///
    /// # Panics
    ///
    /// When the device cannot build the tile kernel; check
    /// [`q8_available`](Self::q8_available) before building Q8 weights.
    pub(super) fn matmul_q8(
        &self,
        ctx: &WgpuContext,
        transposed_b: bool,
        (m, k, n): (u32, u32, u32),
        tensors: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> Option<SmallMLaunch> {
        if m == 1 && !transposed_b && self.matvec_q8_routed(ctx, (k, n), tensors, ep) {
            return None;
        }
        if !transposed_b && self.matvec_multirow_q8_routed(ctx, (m, k, n), tensors, ep) {
            return None;
        }
        if let Some(tile) = self.small_m_q8_tile(transposed_b, (m, k, n)) {
            return Some(self.matmul_small_m_q8(
                ctx,
                transposed_b,
                (m, k, n),
                tensors,
                (tile, None),
                ep,
            ));
        }
        self.matmul_q8_tile(ctx, transposed_b, (m, k, n), tensors, ep);
        None
    }

    /// The tile of the small-M kernel for a Q8 product, when the router sends
    /// it there: up to [`SMALL_M_Q8_MAX_ROWS`] rows, N and K at least
    /// [`SMALL_M_MIN_WIDTH`](super::small_m::SMALL_M_MIN_WIDTH), and a tile
    /// that fits this device and the dispatch limit.
    fn small_m_q8_tile(
        &self,
        transposed_b: bool,
        (m, k, n): (u32, u32, u32),
    ) -> Option<SmallMTile> {
        if m > SMALL_M_Q8_MAX_ROWS
            || n < super::small_m::SMALL_M_MIN_WIDTH
            || k < super::small_m::SMALL_M_MIN_WIDTH
        {
            return None;
        }
        let tile = self.small_m_tile(m, !transposed_b)?;
        let tile = SmallMTile {
            bk: tile.bk.min(SMALL_M_Q8_BK),
            ..tile
        };
        (self.small_m_fits(tile, !transposed_b)
            && tile.bk >= super::small_m::ROUTE_MIN_BK
            && Self::small_m_grid_fits(tile, m, n, None))
        .then_some(tile)
    }

    /// Records the product with the small-M kernel. A Q8 weight is stored
    /// `[N, KP]`, so the plain product `a @ b` is the kernel's `[N, K]`
    /// layout and the input gradient `a @ b^T` its `[K, N]` layout.
    fn matmul_small_m_q8(
        &self,
        ctx: &WgpuContext,
        transposed_b: bool,
        dims: (u32, u32, u32),
        tensors: [&UnifiedTensor; 3],
        (tile, split): (SmallMTile, Option<u32>),
        ep: Epilogue,
    ) -> SmallMLaunch {
        self.matmul_small_m(ctx, !transposed_b, dims, tensors, (tile, split), ep)
    }

    /// Whether the matvec can take `[1, K] @ [K, N]` here.
    fn matvec_q8_fits(&self, k: u32) -> bool {
        k.is_multiple_of(4) && self.q8_matvec_fits()
    }

    /// Records the decode product the way the router does, and returns
    /// whether it did; `false` records nothing.
    fn matvec_q8_routed(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        tensors: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> bool {
        if !self.matvec_q8_fits(k) {
            return false;
        }
        let split =
            auto_split(k, n, self.split_target).filter(|_| n.div_ceil(COLS) <= MAX_SPLIT_GROUPS);
        match split {
            Some((splits, per)) => {
                self.matvec_q8_split(ctx, (k, n), tensors, (splits, per), ep)
                    || self.matvec_q8(ctx, (k, n), tensors, ep)
            }
            None => self.matvec_q8(ctx, (k, n), tensors, ep),
        }
    }

    /// Records the single-pass matvec and returns whether it did; `false`
    /// records nothing.
    fn matvec_q8(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> bool {
        let Some(kernels) = self.q8_matvec_kernels(ctx) else {
            return false;
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[k, n, ep.alpha.to_bits(), ep.beta.to_bits()]),
        );
        self.run_labeled(
            ctx,
            &kernels.single,
            label("matvec_decode_q8", "a@b", 1),
            &[
                (0, a.buffer()),
                (1, b.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            grid(n.div_ceil(COLS)),
        );
        true
    }

    /// Records the partial sums over `splits` ranges of `per` elements of K
    /// and the kernel that adds them and applies `ep`, and returns whether
    /// it did; `false` records nothing.
    // The partial sums have no epilogue; the reduction adds them in order
    // and applies it, so a product gives the same bits on every run.
    fn matvec_q8_split(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
        (splits, per): (u32, u32),
        ep: Epilogue,
    ) -> bool {
        let Some(kernels) = self.q8_matvec_kernels(ctx) else {
            return false;
        };
        let parts = UnifiedTensor::empty(ctx, &[splits as usize, n as usize]);
        let params = uniform(ctx, bytemuck::cast_slice(&[k, n, per, 0]));
        self.run_labeled(
            ctx,
            &kernels.split,
            label("matvec_decode_q8_split", "a@b", 1),
            &[
                (0, a.buffer()),
                (1, b.buffer()),
                (2, parts.buffer()),
                (3, &params),
            ],
            (n.div_ceil(COLS), splits, 1),
        );
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[n, splits, ep.alpha.to_bits(), ep.beta.to_bits()]),
        );
        self.run(
            ctx,
            &self.split_reduce,
            &[(0, parts.buffer()), (1, out.buffer()), (2, &params)],
            grid(n.div_ceil(256)),
        );
        true
    }

    /// Records the product with the 64x64-tile kernel, one 16x16 workgroup
    /// per output tile; `transposed_b` reads the weight as `b^T`.
    ///
    /// # Panics
    ///
    /// As [`matmul_q8`](Self::matmul_q8).
    pub(super) fn matmul_q8_tile(
        &self,
        ctx: &WgpuContext,
        transposed_b: bool,
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) {
        let Some(kernel) = self.q8_tile_kernel(ctx) else {
            unreachable!("a Q8 weight on a device that cannot build the 8-bit tile kernel");
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                m,
                k,
                n,
                u32::from(transposed_b),
                ep.alpha.to_bits(),
                ep.beta.to_bits(),
                0,
                0,
            ]),
        );
        self.run_labeled(
            ctx,
            kernel,
            label(
                "matmul_blocked_q8",
                if transposed_b { "a@bT" } else { "a@b" },
                m,
            ),
            &[
                (0, a.buffer()),
                (1, b.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            (n.div_ceil(64), m.div_ceil(64), 1),
        );
    }

    /// [`matmul_with_path_into`](Self::matmul_with_path_into) for a Q8 `b`:
    /// the router, or the kernel `path` forces, so a test can compare them.
    ///
    /// # Errors
    ///
    /// When `path` asks for a kernel a Q8 weight does not have (every kernel
    /// but the tile kernel, for a transposed `b`) or this device cannot build.
    pub(super) fn matmul_q8_with_path(
        &self,
        ctx: &WgpuContext,
        transposed_b: bool,
        (m, k, n): (u32, u32, u32),
        tensors: [&UnifiedTensor; 3],
        path: MatmulPath,
        ep: Epilogue,
    ) -> Result<Option<SmallMLaunch>, String> {
        if transposed_b
            && !matches!(
                path,
                MatmulPath::Auto | MatmulPath::Previous | MatmulPath::SmallM { .. }
            )
        {
            return Err(
                "matmul_with_path: a transposed Q8 weight runs the small-M and tile kernels \
                 only (the Auto, Previous and SmallM paths)"
                    .into(),
            );
        }
        if !self.q8_available(ctx) {
            return Err("matmul_with_path: this device cannot run 8-bit weights".into());
        }
        let forced_matvec = |subgroup: bool| -> Result<(), String> {
            if m != 1 || !self.matvec_q8_fits(k) {
                return Err(format!(
                    "matmul_with_path: the 8-bit decode matvec takes one row and a K that \
                     is a multiple of 4 on a device with its threads, got {m} rows, K {k}"
                ));
            }
            if subgroup {
                return Err(
                    "matmul_with_path: the 8-bit decode matvec has no subgroup form".into(),
                );
            }
            Ok(())
        };
        match path {
            MatmulPath::Auto => {
                return Ok(self.matmul_q8(ctx, transposed_b, (m, k, n), tensors, ep));
            }
            MatmulPath::Previous => self.matmul_q8_tile(ctx, transposed_b, (m, k, n), tensors, ep),
            MatmulPath::SmallM { tile, split } => {
                let kernel_b = !transposed_b;
                let tile = match tile {
                    Some(tile) => tile,
                    None => self.small_m_tile(m, kernel_b).ok_or_else(|| {
                        format!("matmul_with_path: no small-M tile for {m} rows fits this device")
                    })?,
                };
                if !self.small_m_fits(tile, kernel_b) {
                    return Err(format!(
                        "matmul_with_path: this device cannot run the small-M tile {tile:?}"
                    ));
                }
                if !Self::small_m_grid_fits(tile, m, n, split) {
                    return Err(format!(
                        "matmul_with_path: the grid of {tile:?} over {m} x {n} with split {split:?} is past the dispatch limit"
                    ));
                }
                return Ok(Some(self.matmul_small_m_q8(
                    ctx,
                    transposed_b,
                    (m, k, n),
                    tensors,
                    (tile, split),
                    ep,
                )));
            }
            MatmulPath::DecodeMatvec { subgroup } => {
                forced_matvec(subgroup)?;
                if !self.matvec_q8(ctx, (k, n), tensors, ep) {
                    return Err("matmul_with_path: this device refused the 8-bit matvec".into());
                }
            }
            MatmulPath::DecodeMatvecSplit { subgroup, splits } => {
                forced_matvec(subgroup)?;
                if !(1..=MAX_SPLITS).contains(&splits) {
                    return Err(format!(
                        "matmul_with_path: the decode matvec takes 1 to {MAX_SPLITS} splits, got {splits}"
                    ));
                }
                if n.div_ceil(COLS) > MAX_SPLIT_GROUPS {
                    return Err(format!(
                        "matmul_with_path: {n} columns are past the dispatch limit of the split 8-bit matvec"
                    ));
                }
                let kp = k.next_multiple_of(BLOCK as u32);
                let (splits, per) = split_k(kp, SPLIT_STEP, splits);
                if !self.matvec_q8_split(ctx, (k, n), tensors, (splits, per), ep) {
                    return Err(
                        "matmul_with_path: this device refused the split 8-bit matvec".into(),
                    );
                }
            }
            MatmulPath::MultiRow { cols, rows } => {
                self.forced_multirow_q8((m, k), (cols, rows))?;
                if !self.matvec_multirow_q8(ctx, (m, k, n), tensors, ep) {
                    return Err(
                        "matmul_with_path: this device refused the 8-bit multi-row matvec".into(),
                    );
                }
            }
            MatmulPath::DecodeMatvecWide { .. } | MatmulPath::DecodeMatvecNk => {
                return Err(
                    "matmul_with_path: the wide and [N, K] decode matvecs read f32 or f16 b".into(),
                );
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{auto_split, fill_split, matvec_source, tile_source, MAX_SPLITS, SPLIT_STEP};
    use crate::engine::immediate_params;
    use crate::q8;

    fn validate(src: &str, what: &str, immediates: bool) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("{what}: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut caps = naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        if immediates {
            caps |= naga::valid::Capabilities::IMMEDIATES;
            assert_eq!(
                naga::valid::ImmediateSlots::size_for_module(&module),
                crate::engine::IMMEDIATE_BYTES,
                "{what}"
            );
        }
        let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
        if let Err(e) = validator.validate(&module) {
            panic!("{what}: WGSL validation error:\n{}", e.emit_to_string(src));
        }
    }

    #[test]
    fn the_matvec_validates_with_and_without_immediates() {
        let src = matvec_source();
        assert!(!src.contains('%'), "a marker is left");
        validate(&src, "matvec_decode_q8", false);
        let imm = immediate_params(&src);
        assert!(!imm.contains("var<uniform>"));
        validate(&imm, "matvec_decode_q8 with immediates", true);
        for entry in ["fn matvec_decode_q8(", "fn matvec_decode_q8_split("] {
            assert!(src.contains(entry), "{entry}");
        }
    }

    #[test]
    fn the_tile_kernel_validates_with_and_without_immediates() {
        let src = tile_source().unwrap_or_else(|e| panic!("{e}"));
        assert!(src.contains("fn matmul_blocked_q8("));
        assert!(
            !src.contains("mmb_b[gk * n + gn]"),
            "the f32 loader is left"
        );
        assert!(src.contains("extractBits"));
        assert!(src.contains("var<storage, read> mmb_b: array<u32>;"));
        validate(&src, "matmul_blocked_q8", false);
        let imm = immediate_params(&src);
        validate(&imm, "matmul_blocked_q8 with immediates", true);
    }

    /// The index arithmetic of `TILE_B_LOAD`, written out in Rust: the
    /// element `(gk, gn)` of the product's `b` in layout `mode`, for a
    /// product of `k` (reduction) by `n` (columns).
    fn tile_load(words: &[u32], mode: u32, (k, n): (u32, u32), (gk, gn): (u32, u32)) -> f32 {
        let mut kp = (k + 31) & !31;
        let mut s = gn * kp + gk;
        let mut scales = (n * kp) >> 2;
        if mode == 1 {
            kp = (n + 31) & !31;
            s = gk * kp + gn;
            scales = (k * kp) >> 2;
        }
        let code = i32::from((words[(s >> 2) as usize] >> ((s & 3) * 8)) as u8 as i8);
        let blk = s >> 5;
        let pair = words[(scales + (blk >> 1)) as usize];
        let scale = half::f16::from_bits((pair >> (16 * (blk & 1))) as u16).to_f32();
        code as f32 * scale
    }

    #[test]
    fn the_tile_loader_reads_the_weight_in_both_layouts() {
        // A weight W[K, N] read plain is element (gk, gn) = W[gk][gn]; read
        // transposed for the input gradient (k = N, n = K) it is
        // (gk, gn) = W[gn][gk]. Both must give the decoded weight, also with
        // K and N off the grid of 32 and with scales spread over many blocks.
        for (wk, wn) in [(64usize, 40usize), (33, 5), (100, 70), (7, 3), (1030, 131)] {
            let w: Vec<f32> = (0..wk * wn)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013 * (1.0 + (i / 32) as f32 * 0.1))
                .collect();
            let words = q8::quantize(&w, wk, wn).unwrap_or_else(|e| panic!("{e}"));
            let seen = q8::dequantize(&words, wk, wn);
            for i in 0..wk {
                for j in 0..wn {
                    let want = seen[i * wn + j];
                    let plain = tile_load(&words, 0, (wk as u32, wn as u32), (i as u32, j as u32));
                    assert_eq!(plain, want, "plain W[{i}][{j}] of {wk} x {wn}");
                    let transposed =
                        tile_load(&words, 1, (wn as u32, wk as u32), (j as u32, i as u32));
                    assert_eq!(transposed, want, "transposed W[{i}][{j}] of {wk} x {wn}");
                }
            }
        }
    }

    #[test]
    fn the_tile_loader_has_both_layouts() {
        let src = tile_source().unwrap_or_else(|e| panic!("{e}"));
        assert!(src.contains("if (mode == 1u) {"));
        assert!(src.contains("s = gk * kp + gn;"), "the transposed index");
        assert!(src.contains("s = gn * kp + gk;"), "the plain index");
        assert!(src.contains("fn mmb_b_k_inner(mode: u32) -> bool { return mode == 0u; }"));
    }

    #[test]
    fn fill_split_follows_the_grid_and_keeps_whole_steps() {
        // A grid at or above the target keeps the single pass: N = 5120 is
        // 160 groups of 32 columns, N = 8192 is 256.
        assert_eq!(fill_split(2048, 5120, 160), None);
        assert_eq!(fill_split(2048, 8192, 160), None);
        // N = 2048 is 64 groups, under the target: K = 2048 is 8 steps of 256,
        // and at least 4 steps per split allows 2 splits of 1024.
        assert_eq!(fill_split(2048, 2048, 160), Some((2, 1024)));
        // K = 576 is below four passes: no split however narrow N is.
        assert_eq!(fill_split(576, 128, 160), None);
        // Narrow N and a long K split until the grid reaches the target.
        let Some((splits, per)) = fill_split(8192, 128, 160) else {
            panic!("a narrow N with a long K must split");
        };
        assert!(splits > 1 && splits <= MAX_SPLITS);
        assert_eq!(per % SPLIT_STEP, 0);
        assert!(u64::from(splits) * u64::from(per) >= 8192);
        assert!(
            u64::from(splits - 1) * u64::from(per) < 8192,
            "no empty split"
        );
        // A CPU adapter's target of 8: a grid of 8 groups keeps the single
        // pass, a grid of 4 splits in 2 (32 steps of 256, 16 per split).
        assert_eq!(fill_split(8192, 256, 8), None);
        assert_eq!(fill_split(8192, 128, 8), Some((2, 4096)));
    }

    #[test]
    fn the_router_never_splits_by_itself() {
        for (k, n) in [(2048, 2048), (8192, 128), (8192, 2048), (576, 576)] {
            for target in [8, 48, 160] {
                assert_eq!(auto_split(k, n, target), None, "{k} x {n} at {target}");
            }
        }
    }
}
