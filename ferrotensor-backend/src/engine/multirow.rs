//! The multi-row matvec: two to sixteen rows of activations against an f32,
//! f16 or 8-bit weight stored `[K, N]`, with the weight read once for all the
//! rows (see matvec_multirow.wgsl and matvec_multirow_q8.wgsl). It is the wide decode matvec
//! ([`decode_matvec_wide`](super::decode_matvec_wide)) with `MR`
//! accumulators of 8 columns per thread, for the prompts and chat turns of
//! few rows and the steps of several conversations at once.

use super::decode_matvec::{self, ROW_F16, ROW_F32};
use super::decode_matvec_wide::{wide_tile, Tile, THREADS, TILE_COLS};
use super::small_m::SMALL_M_MIN_ROWS;
use super::{grid, immediate_params, uniform, ComputeEngine, Epilogue, Kernel};
use crate::kernel_timing::KernelLabel;
use crate::{DType, UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

/// Most rows of x one launch takes: the largest accumulator bound.
pub(super) const MAX_ROWS: u32 = 16;

/// Bytes of workgroup memory the f32 and f16 kernel declares: 8 f32 sums per
/// thread and 128 slots, the wide kernel's.
const WORKGROUP_BYTES: u32 = 4 * (THREADS * 8 + THREADS);

/// Environment variable that turns the multi-row kernels on for `Auto` on
/// every device and weight they read (`on`) or off (`off`). Unset, they run
/// where they were timed, see [`MultirowMode::Timed`]. A benchmarking switch.
pub(super) const MULTIROW_ENV: &str = "FERROTENSOR_MULTIROW";

/// When `Auto` runs the multi-row kernels, fixed when the engine is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MultirowMode {
    /// Without the variable: f16 weights on a card that
    /// [fills few-row grids](crate::DeviceProfile::fills_few_row_grids).
    // On an H100 NVL (31 December 2026) the products of a step of Qwen3-8B with 6
    // rows summed to 10.1 ms, and to 25.1 ms on the cooperative kernel.
    Timed,
    /// The other kernels run every product of 2 to 16 rows.
    Off,
    /// The multi-row kernels run the products [`routes`] and
    /// [`routes_q8`] take.
    On,
}

impl MultirowMode {
    /// The tile `Auto` runs an `m x k x n` product against a `dtype` weight
    /// with, or `None` when another kernel runs it; `fill` as for [`wide_tile`].
    // Unasked, products under 1,016 columns keep their kernels, as one row does: on
    // the H100 NVL 16 rows of 576 x 576 took 16 us on this kernel and 9 on theirs.
    fn tile(self, fill: bool, dtype: DType, dims: (u32, u32, u32)) -> Option<Tile> {
        match self {
            _ if !routes(dtype, dims) => None,
            Self::Timed if fill && dtype == DType::FP16 => wide_tile(dtype, dims.2, fill),
            Self::On => auto_tile(dtype, dims.2, fill),
            Self::Timed | Self::Off => None,
        }
    }

    /// The mode a value of [`MULTIROW_ENV`] asks for (`None`: unset), or the
    /// message for a value that is neither `on` nor `off`.
    fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None => Ok(Self::Timed),
            Some("on") => Ok(Self::On),
            Some("off") => Ok(Self::Off),
            Some(other) => Err(format!(
                "{MULTIROW_ENV}={other:?} is neither `on` nor `off`"
            )),
        }
    }

    /// Reads [`MULTIROW_ENV`] once; a value that is not valid logs one
    /// warning and leaves the default.
    pub(super) fn from_env() -> Self {
        let value = std::env::var(MULTIROW_ENV).ok();
        Self::parse(value.as_deref()).unwrap_or_else(|message| {
            log::warn!("{message}; the default applies");
            Self::Timed
        })
    }
}

/// The compile-time row bound of the kernel that runs `m` rows, 2 to
/// [`MAX_ROWS`].
// A bound is 2, 4, 8, 12 or 16, so a session that sees every length of a
// short prompt compiles 5 variants of a tile and not 15. A row past `m`
// loads zeros and is not stored.
pub(super) fn bucket(m: u32) -> u32 {
    match m {
        0..=2 => 2,
        3..=4 => 4,
        5..=8 => 8,
        9..=12 => 12,
        _ => MAX_ROWS,
    }
}

/// The row bound of the f32 or f16 kernel of `tile` that runs `m` rows.
fn row_bound(m: u32, tile: Tile) -> u32 {
    let narrow = tile == Tile { cols: 16, rows: 8 };
    bucket(m).max(if narrow && m > 2 { 8 } else { 0 })
}

/// Whether the router sends `out[M, N] = a[M, K] @ b[K, N]` with a `dtype`
/// weight to the multi-row kernel.
// The rows are all the kernel takes, 2 to 16. The decode matvec's
// shape rules apply (f32 or f16, N a multiple of 8, N and K at least its
// floor, so LoRA products of a small rank keep the thin kernel), and K is a
// multiple of 4 because x is read as vec4.
pub(super) fn routes(dtype: DType, (m, k, n): (u32, u32, u32)) -> bool {
    (2..=MAX_ROWS).contains(&m) && decode_matvec::routes(dtype, (k, n)) && k.is_multiple_of(4)
}

/// The tile `Auto` gives a product with `n` columns and a `dtype` weight, or
/// `None` for a weight this kernel does not read; `fill` as for [`wide_tile`].
// The tile of one row, so that a row gives the same bits alone and among
// others. The wide heuristic's tile where it has one. A narrower product takes the
// 16-column tile, the one with the most workgroups; the single-pass decode
// kernel does the same for one row. Rows per step are the wide kernel's:
// 8 of f16 and 4 of f32, 128 bytes in flight per thread either way.
pub(super) fn auto_tile(dtype: DType, n: u32, fill: bool) -> Option<Tile> {
    let rows = match dtype {
        DType::FP16 => 8,
        DType::FP32 => 4,
        DType::Q4 | DType::Q8 => return None,
    };
    wide_tile(dtype, n, fill).or(Some(Tile { cols: 16, rows }))
}

/// Whether the shader can be built for `tile`: a wide tile of 4 or 8 rows per
/// step, so that a step starts on a vec4 of x and a thread keeps no more than
/// 8 rows of w and `MR * 8` sums in registers.
pub(super) fn tile_is_valid(tile: Tile) -> bool {
    tile.is_valid() && matches!(tile.rows, 4 | 8)
}

/// A compiled variant: its tile, whether the weights are f16, and its row bound.
type Key = (Tile, bool, u32);

/// The multi-row kernels of one engine.
#[derive(Default)]
pub(super) struct MultiRow {
    /// The f32 and f16 kernels, compiled the first time a variant runs;
    /// `None` is a variant this device refused.
    kernels: Mutex<HashMap<Key, Option<Arc<Kernel>>>>,
    /// The 8-bit kernels by row bound, compiled the first time a bound runs;
    /// `None` is a bound this device refused.
    q8_kernels: Mutex<HashMap<u32, Option<Arc<Kernel>>>>,
}

const TEMPLATE: &str = include_str!("../shaders/matvec_multirow.wgsl");

/// The names of the accumulators of row `i`: columns 0 to 3 and 4 to 7.
fn acc(i: u32) -> (String, String) {
    (format!("a{i}f"), format!("a{i}s"))
}

/// The declarations of the accumulators of `mr` rows.
fn decls(mr: u32) -> String {
    let mut lines = Vec::new();
    for i in 0..mr {
        let (f, s) = acc(i);
        lines.push(format!("    var {f} = vec4<f32>(0.0);"));
        lines.push(format!("    var {s} = vec4<f32>(0.0);"));
    }
    lines.join("\n")
}

/// The unrolled step: the loads of `rows` rows of w, then for every group of
/// four of them the vec4 of each row of x and the products.
fn step(mr: u32, rows: u32) -> String {
    let at = |i: u32| {
        if i == 0 {
            "r".to_string()
        } else {
            format!("r + {i}u")
        }
    };
    let mut lines = Vec::new();
    for j in 0..rows {
        lines.push(format!("            let w{j} = mvd_row({}, n8, c);", at(j)));
    }
    for g in 0..rows / 4 {
        let q = if g == 0 {
            "q0".to_string()
        } else {
            format!("q0 + {g}u")
        };
        for i in 0..mr {
            lines.push(format!(
                "            let x{i}_{g} = mvr_x4({i}u, {q}, kv, m);"
            ));
        }
        for i in 0..mr {
            let (f, s) = acc(i);
            for (t, comp) in ["x", "y", "z", "w"].into_iter().enumerate() {
                let j = 4 * g as usize + t;
                lines.push(format!(
                    "            {f} = fma(vec4<f32>(x{i}_{g}.{comp}), w{j}.first, {f});"
                ));
                lines.push(format!(
                    "            {s} = fma(vec4<f32>(x{i}_{g}.{comp}), w{j}.second, {s});"
                ));
            }
        }
    }
    lines.join("\n")
}

/// The products of one row of w, `w`, with the value of every row of x at
/// the column `r + j`.
fn tail(mr: u32) -> String {
    let mut lines = Vec::new();
    for i in 0..mr {
        let (f, s) = acc(i);
        lines.push(format!(
            "                let t{i} = vec4<f32>(mvr_x1({i}u, r + j, kv, m));"
        ));
        lines.push(format!("                {f} = fma(t{i}, w.first, {f});"));
        lines.push(format!("                {s} = fma(t{i}, w.second, {s});"));
    }
    lines.join("\n")
}

/// The reduction and the store of `mr` rows, one after the other. Two
/// barriers per row: the sums are in `mvr_raw` before the first, the
/// partial sums in `mvr_slots` before the second, and the next row writes
/// `mvr_raw` only after the second.
fn reduce(mr: u32) -> String {
    let mut lines = Vec::new();
    for i in 0..mr {
        let (f, s) = acc(i);
        lines.push(format!("    // Row {i} of x."));
        for (t, comp) in ["x", "y", "z", "w"].into_iter().enumerate() {
            lines.push(format!("    mvr_raw[base8 + {t}u] = {f}.{comp};"));
            lines.push(format!("    mvr_raw[base8 + {}u] = {s}.{comp};", t + 4));
        }
        lines.push("    workgroupBarrier();".to_string());
        lines.push("    {".to_string());
        lines.push("        var total = 0.0;".to_string());
        lines.push("        for (var u = 0u; u < 8u; u++) {".to_string());
        lines.push("            let sl = part * 8u + u;".to_string());
        lines.push(
            "            total += mvr_raw[(sl * MVR_LANES + (q >> 3u)) * 8u + (q & 7u)];"
                .to_string(),
        );
        lines.push("        }".to_string());
        lines.push("        mvr_slots[part * MVR_COLS + q] = total;".to_string());
        lines.push("    }".to_string());
        lines.push("    workgroupBarrier();".to_string());
        lines.push("    if (lid < MVR_COLS) {".to_string());
        lines.push("        var sum = 0.0;".to_string());
        lines.push("        for (var p = 0u; p < MVR_PARTS; p++) {".to_string());
        lines.push("            sum += mvr_slots[p * MVR_COLS + lid];".to_string());
        lines.push("        }".to_string());
        lines.push(format!("        if (col < n && {i}u < m) {{"));
        lines.push("            var o = alpha * sum;".to_string());
        lines.push(format!(
            "            if (beta != 0.0) {{ o = o + beta * mvr_out[{i}u * n + col]; }}"
        ));
        lines.push(format!("            mvr_out[{i}u * n + col] = o;"));
        lines.push("        }".to_string());
        lines.push("    }".to_string());
    }
    lines.join("\n")
}

/// The WGSL of the multi-row kernel for `tile`, f16 (`half_w`) or f32
/// weights and a row bound of `mr` rows.
pub(super) fn source(tile: Tile, half_w: bool, mr: u32) -> String {
    TEMPLATE
        .replace("\r\n", "\n")
        .replace("%W_VEC4%", if half_w { "vec4<u32>" } else { "vec4<f32>" })
        .replace("%ROW%", if half_w { ROW_F16 } else { ROW_F32 })
        .replace("%DECLS%", &decls(mr))
        .replace("%STEP%", &step(mr, tile.rows))
        .replace("%TAIL%", &tail(mr))
        .replace("%REDUCE%", &reduce(mr))
        .replace("%COLS%", &tile.cols.to_string())
        .replace("%LANES%", &tile.lanes().to_string())
        .replace("%ROWS%", &tile.rows.to_string())
        .replace("%STRIDE%", &tile.stride().to_string())
        .replace("%PARTS%", &(THREADS / tile.cols).to_string())
}

/// Builds the kernel, or returns why the device refused it.
fn compile(
    ctx: &WgpuContext,
    immediates: bool,
    tile: Tile,
    half_w: bool,
    mr: u32,
) -> Result<Kernel, String> {
    let mut src = source(tile, half_w, mr);
    if immediates {
        src = immediate_params(&src);
    }
    let module = ctx.catch_errors(|| {
        ctx.shader_checks()
            .module(&ctx.device, "matvec_multirow", src)
    })?;
    ctx.catch_errors(|| Kernel::new(ctx, &module, "matvec_multirow"))
}

impl ComputeEngine {
    /// Whether this device has the threads and workgroup memory the f32 and
    /// f16 multi-row kernel needs.
    pub(super) fn multirow_fits(&self) -> bool {
        THREADS <= self.small_m_max_threads && WORKGROUP_BYTES <= self.small_m_max_bytes
    }

    /// The kernel for `tile`, `half_w` and `mr` rows, compiled on first use,
    /// or `None` when this device refused it.
    // The module is its own, so a shader error on one backend costs this
    // kernel and not the engine; `catch_errors` opens the scopes wgpu needs
    // to report it instead of panicking.
    fn multirow_kernel(
        &self,
        ctx: &WgpuContext,
        tile: Tile,
        half_w: bool,
        mr: u32,
    ) -> Option<Arc<Kernel>> {
        let mut cache = self
            .multirow
            .kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache
            .entry((tile, half_w, mr))
            .or_insert_with(
                || match compile(ctx, self.immediates, tile, half_w, mr) {
                    Ok(kernel) => Some(Arc::new(kernel)),
                    Err(e) => {
                        log::warn!(
                            "the multi-row matvec {tile:?} for {mr} rows is off, the previous kernel runs: {e}"
                        );
                        None
                    }
                },
            )
            .as_ref()
            .map(Arc::clone)
    }

    /// Records `out[M, N] = alpha * a[M, K] @ w[K, N] + beta * out` (`ep`)
    /// with the multi-row kernel of `tile`, and returns whether it did;
    /// `false` records nothing.
    // `w` is f32 or f16. The caller checks 2 <= M <= MAX_ROWS, N a multiple
    // of 8, K a multiple of 4, `multirow_fits` and `tile_is_valid`.
    pub(super) fn matvec_multirow(
        &self,
        ctx: &WgpuContext,
        (m, k, n): (u32, u32, u32),
        [a, w, out]: [&UnifiedTensor; 3],
        tile: Tile,
        ep: Epilogue,
    ) -> bool {
        let half_w = matches!(w.dtype, DType::FP16);
        let Some(kernel) = self.multirow_kernel(ctx, tile, half_w, row_bound(m, tile)) else {
            return false;
        };
        let label = KernelLabel {
            entry: if half_w {
                "matvec_multirow_h"
            } else {
                "matvec_multirow"
            },
            layout: "a@b",
            size_class: "m<=16",
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[k, n, ep.alpha.to_bits(), ep.beta.to_bits(), m, 0, 0, 0]),
        );
        self.run_labeled(
            ctx,
            &kernel,
            label,
            &[
                (0, a.buffer()),
                (1, w.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            grid(n.div_ceil(tile.cols)),
        );
        true
    }

    /// Records a product of 2 to 16 rows with the multi-row kernel when the
    /// engine's [`MultirowMode`] has a [tile](MultirowMode::tile) for it, and
    /// returns whether it did; `false` records nothing and the caller runs
    /// the other kernels.
    pub(super) fn matvec_multirow_routed(
        &self,
        ctx: &WgpuContext,
        dims: (u32, u32, u32),
        tensors: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> bool {
        self.multirow_mode
            .tile(self.fill_grids, tensors[1].dtype, dims)
            .filter(|_| self.multirow_fits())
            .is_some_and(|tile| self.matvec_multirow(ctx, dims, tensors, tile, ep))
    }

    /// The tile a forced multi-row product of an f32 or f16 `b` runs, or why
    /// this product or device cannot run it.
    // `cols` and `rows` of `None` are the router's choice.
    pub(super) fn forced_multirow(
        &self,
        transposed_b: bool,
        (m, k, n): (u32, u32, u32),
        dtype: DType,
        (cols, rows): (Option<u32>, Option<u32>),
    ) -> Result<Tile, String> {
        if transposed_b || !(2..=MAX_ROWS).contains(&m) {
            return Err(format!(
                "matmul_with_path: the multi-row matvec takes 2 to {MAX_ROWS} rows against a [K, N] weight, got {m} rows (transposed_b {transposed_b})"
            ));
        }
        if !matches!(dtype, DType::FP32 | DType::FP16)
            || !n.is_multiple_of(8)
            || !k.is_multiple_of(4)
        {
            return Err(format!(
                "matmul_with_path: the multi-row matvec reads an f32 or f16 b with a multiple of 8 columns and a K that is a multiple of 4, got {dtype:?} with {n} columns and K {k}"
            ));
        }
        let Some(auto) = auto_tile(dtype, n, self.fill_grids) else {
            return Err("matmul_with_path: the multi-row matvec reads an f32 or f16 b".into());
        };
        let tile = Tile {
            cols: cols.unwrap_or(auto.cols),
            rows: rows.unwrap_or(auto.rows),
        };
        if !tile_is_valid(tile) {
            return Err(format!(
                "matmul_with_path: the multi-row matvec takes {TILE_COLS:?} columns and 4 or 8 rows, got {tile:?}"
            ));
        }
        if !self.multirow_fits() {
            return Err("matmul_with_path: this device cannot run the multi-row matvec".into());
        }
        Ok(tile)
    }
}

const TEMPLATE_Q8: &str = include_str!("../shaders/matvec_multirow_q8.wgsl");

/// Threads of the 8-bit kernel's workgroup, fixed by the shader: 32 columns
/// by 8 slices of each column's blocks.
const Q8_THREADS: u32 = 256;

/// Output columns one 8-bit workgroup covers, fixed by the shader.
const Q8_COLS: u32 = 32;

/// Bytes of workgroup memory the 8-bit kernel of `mr` rows declares: one f32
/// per thread and row.
const fn q8_workgroup_bytes(mr: u32) -> u32 {
    4 * Q8_THREADS * mr
}

/// Whether the router sends `out[M, N] = a[M, K] @ b[K, N]` with an 8-bit
/// weight to the multi-row kernel.
// The rows are those below the small-M floor, 2 to 15. Any N does: a
// column past the end is not read. K is a multiple of 4 because x is read as
// vec4, as in the 8-bit decode matvec.
pub(super) fn routes_q8(m: u32, k: u32) -> bool {
    (2..SMALL_M_MIN_ROWS).contains(&m) && k.is_multiple_of(4)
}

/// The declarations of the accumulators of `mr` rows of the 8-bit kernel.
fn q8_decls(mr: u32) -> String {
    (0..mr)
        .map(|i| format!("    var a{i} = 0.0;"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The products of one block of 32 codes with every row of x: the sum of
/// the eight vec4 dot products in the order of the single-row kernel, then
/// one multiplication by the scale.
fn q8_block(mr: u32) -> String {
    let mut lines = Vec::new();
    for i in 0..mr {
        let dots: Vec<String> = (0..8)
            .map(|j| {
                let at = if j == 0 {
                    "xi".to_string()
                } else {
                    format!("xi + {j}u")
                };
                format!("dot(q{j}, mqr_x4({i}u, {at}, kv, m))")
            })
            .collect();
        lines.push(format!("            let s{i} = {};", dots.join(" + ")));
        lines.push(format!("            a{i} = fma(sc, s{i}, a{i});"));
    }
    lines.join("\n")
}

/// The sums of all `mr` rows into workgroup memory, one barrier, then the
/// slices of every column added in slice order and stored. Thread row `y`
/// takes the rows `y`, `y + 8`, ... so the 256 threads share the work.
fn q8_reduce(mr: u32) -> String {
    let mut lines = Vec::new();
    for i in 0..mr {
        lines.push(format!(
            "    mqr_part[({i}u * MQR_SLICES + lid.y) * MQR_COLS + lid.x] = a{i};"
        ));
    }
    lines.push("    workgroupBarrier();".to_string());
    lines.push(format!(
        "    for (var i = lid.y; i < {mr}u; i += MQR_SLICES) {{"
    ));
    lines.push("        if (col < n && i < m) {".to_string());
    lines.push("            var sum = 0.0;".to_string());
    lines.push("            for (var s = 0u; s < MQR_SLICES; s++) {".to_string());
    lines.push(
        "                sum += mqr_part[(i * MQR_SLICES + s) * MQR_COLS + lid.x];".to_string(),
    );
    lines.push("            }".to_string());
    lines.push("            var o = alpha * sum;".to_string());
    lines.push("            if (beta != 0.0) { o = o + beta * mqr_out[i * n + col]; }".to_string());
    lines.push("            mqr_out[i * n + col] = o;".to_string());
    lines.push("        }".to_string());
    lines.push("    }".to_string());
    lines.join("\n")
}

/// The WGSL of the 8-bit multi-row kernel for a row bound of `mr`.
pub(super) fn q8_source(mr: u32) -> String {
    TEMPLATE_Q8
        .replace("\r\n", "\n")
        .replace("%PART%", &(mr * Q8_THREADS).to_string())
        .replace("%DECLS%", &q8_decls(mr))
        .replace("%BLOCK%", &q8_block(mr))
        .replace("%REDUCE%", &q8_reduce(mr))
}

/// Builds the 8-bit kernel, or returns why the device refused it.
fn q8_compile(ctx: &WgpuContext, immediates: bool, mr: u32) -> Result<Kernel, String> {
    let mut src = q8_source(mr);
    if immediates {
        src = immediate_params(&src);
    }
    let module = ctx.catch_errors(|| {
        ctx.shader_checks()
            .module(&ctx.device, "matvec_multirow_q8", src)
    })?;
    ctx.catch_errors(|| Kernel::new(ctx, &module, "matvec_multirow_q8"))
}

impl ComputeEngine {
    /// Whether this device has the threads and workgroup memory the 8-bit
    /// kernel of `mr` rows needs.
    pub(super) fn multirow_q8_fits(&self, mr: u32) -> bool {
        Q8_THREADS <= self.small_m_max_threads && q8_workgroup_bytes(mr) <= self.small_m_max_bytes
    }

    /// The 8-bit kernel for `mr` rows, compiled on first use, or `None` when
    /// this device refused it.
    fn multirow_q8_kernel(&self, ctx: &WgpuContext, mr: u32) -> Option<Arc<Kernel>> {
        let mut cache = self
            .multirow
            .q8_kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        cache
            .entry(mr)
            .or_insert_with(|| match q8_compile(ctx, self.immediates, mr) {
                Ok(kernel) => Some(Arc::new(kernel)),
                Err(e) => {
                    log::warn!(
                        "the 8-bit multi-row matvec for {mr} rows is off, the tile kernel runs: {e}"
                    );
                    None
                }
            })
            .as_ref()
            .map(Arc::clone)
    }

    /// Records `out[M, N] = alpha * a[M, K] @ b[K, N] + beta * out` (`ep`)
    /// for an 8-bit `b` with the multi-row kernel, and returns whether it
    /// did; `false` records nothing.
    // The caller checks 2 <= M <= MAX_ROWS, K a multiple of 4 and
    // `multirow_q8_fits`.
    pub(super) fn matvec_multirow_q8(
        &self,
        ctx: &WgpuContext,
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> bool {
        let Some(kernel) = self.multirow_q8_kernel(ctx, bucket(m)) else {
            return false;
        };
        let label = KernelLabel {
            entry: "matvec_multirow_q8",
            layout: "a@b",
            size_class: "m<16",
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[k, n, ep.alpha.to_bits(), ep.beta.to_bits(), m, 0, 0, 0]),
        );
        self.run_labeled(
            ctx,
            &kernel,
            label,
            &[
                (0, a.buffer()),
                (1, b.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            grid(n.div_ceil(Q8_COLS)),
        );
        true
    }

    /// Records a product of 2 to 15 rows against an 8-bit weight when the
    /// engine's [`MultirowMode`] is `On` and [`routes_q8`] takes the shape,
    /// and returns whether it did; `false` records nothing and the caller
    /// runs the tile kernel.
    pub(super) fn matvec_multirow_q8_routed(
        &self,
        ctx: &WgpuContext,
        dims: (u32, u32, u32),
        tensors: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) -> bool {
        let (m, k, _) = dims;
        if self.multirow_mode != MultirowMode::On
            || !routes_q8(m, k)
            || !self.multirow_q8_fits(bucket(m))
        {
            return false;
        }
        self.matvec_multirow_q8(ctx, dims, tensors, ep)
    }

    /// Whether a forced multi-row product of an 8-bit `b` can run, or why not.
    // `cols` and `rows` are the f32 and f16 kernel's tile; the 8-bit kernel
    // has one, so a value is refused instead of ignored.
    pub(super) fn forced_multirow_q8(
        &self,
        (m, k): (u32, u32),
        (cols, rows): (Option<u32>, Option<u32>),
    ) -> Result<(), String> {
        if cols.is_some() || rows.is_some() {
            return Err(
                "matmul_with_path: the 8-bit multi-row matvec has one tile, pass cols and rows as None"
                    .into(),
            );
        }
        if !(2..=MAX_ROWS).contains(&m) || !k.is_multiple_of(4) {
            return Err(format!(
                "matmul_with_path: the 8-bit multi-row matvec takes 2 to {MAX_ROWS} rows and a K that is a multiple of 4, got {m} rows, K {k}"
            ));
        }
        if !self.multirow_q8_fits(bucket(m)) {
            return Err(
                "matmul_with_path: this device cannot run the 8-bit multi-row matvec".into(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::panic, clippy::expect_used)]
mod tests {
    use super::{
        auto_tile, bucket, decls, q8_block, q8_decls, q8_reduce, q8_source, q8_workgroup_bytes,
        reduce, routes, routes_q8, row_bound, source, step, tail, tile_is_valid, MultirowMode,
        MAX_ROWS, MULTIROW_ENV,
    };
    use crate::engine::coop::selfcheck;
    use crate::engine::decode_matvec_wide::{wide_tile, Tile, TILE_COLS};
    use crate::{ComputeEngine, DType, UnifiedTensor, WgpuContext};

    const MARKERS: [&str; 12] = [
        "%W_VEC4%", "%ROW%", "%DECLS%", "%STEP%", "%TAIL%", "%REDUCE%", "%COLS%", "%LANES%",
        "%ROWS%", "%STRIDE%", "%PARTS%", "%SLOTS%",
    ];

    /// The row bounds the kernel is built for.
    const BOUNDS: [u32; 5] = [2, 4, 8, 12, MAX_ROWS];

    fn validator(extra: naga::valid::Capabilities) -> naga::valid::Validator {
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            // `unpack2x16float` needs this capability (see decode_matvec.rs).
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32 | extra,
        )
    }

    #[test]
    fn every_variant_validates_and_leaves_no_marker() {
        for cols in TILE_COLS {
            for rows in [4, 8] {
                let tile = Tile { cols, rows };
                for half_w in [false, true] {
                    for mr in BOUNDS {
                        let src = source(tile, half_w, mr);
                        let what = format!("multirow {tile:?} half_w {half_w} mr {mr}");
                        assert!(
                            !MARKERS.iter().any(|marker| src.contains(marker)),
                            "{what}: a marker is left"
                        );
                        assert!(src.contains("fn matvec_multirow("), "{what}");
                        let module = match naga::front::wgsl::parse_str(&src) {
                            Ok(m) => m,
                            Err(e) => {
                                panic!("{what}: WGSL parse error:\n{}", e.emit_to_string(&src))
                            }
                        };
                        if let Err(e) =
                            validator(naga::valid::Capabilities::empty()).validate(&module)
                        {
                            panic!("{what}: WGSL validation error:\n{}", e.emit_to_string(&src));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_immediates_form_validates() {
        for tile in [
            Tile { cols: 16, rows: 4 },
            Tile { cols: 32, rows: 8 },
            Tile { cols: 64, rows: 8 },
        ] {
            for half_w in [false, true] {
                for mr in [2, MAX_ROWS] {
                    let src = super::immediate_params(&source(tile, half_w, mr));
                    assert!(!src.contains("var<uniform>"));
                    assert!(src.contains("var<immediate> mvr_params: array<vec4<u32>, 2>;"));
                    let module = match naga::front::wgsl::parse_str(&src) {
                        Ok(m) => m,
                        Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
                    };
                    assert_eq!(
                        naga::valid::ImmediateSlots::size_for_module(&module),
                        super::super::IMMEDIATE_BYTES
                    );
                    if let Err(e) =
                        validator(naga::valid::Capabilities::IMMEDIATES).validate(&module)
                    {
                        panic!(
                            "multirow immediates {tile:?} half_w {half_w} mr {mr}: WGSL validation error:\n{}",
                            e.emit_to_string(&src)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_constants_follow_the_tile() {
        // (cols, rows, lanes, stride, parts): 128 threads, so slices = 128 / lanes.
        for (cols, rows, lanes, stride, parts) in [
            (16, 4, 2, 256, 8),
            (32, 8, 4, 256, 4),
            (64, 8, 8, 128, 2),
            (64, 4, 8, 64, 2),
        ] {
            let src = source(Tile { cols, rows }, true, 4);
            for line in [
                format!("const MVR_COLS: u32 = {cols}u;"),
                format!("const MVR_LANES: u32 = {lanes}u;"),
                format!("const MVR_ROWS: u32 = {rows}u;"),
                format!("const MVR_STRIDE: u32 = {stride}u;"),
                format!("const MVR_PARTS: u32 = {parts}u;"),
            ] {
                assert!(src.contains(&line), "{cols} x {rows}: {line}");
            }
        }
        // The workgroup memory is the wide kernel's, whatever the row bound.
        assert_eq!(super::WORKGROUP_BYTES, 4608);
        let src = source(Tile { cols: 64, rows: 8 }, true, MAX_ROWS);
        assert!(src.contains("array<f32, 1024>"));
        assert!(src.contains("array<f32, 128>"));
    }

    #[test]
    fn the_step_pairs_every_row_of_w_with_its_value_of_x() {
        // Rows r .. r + 7 of w meet columns r .. r + 7 of x: the vec4 q0 gives
        // rows 0 to 3 and q0 + 1 rows 4 to 7, one component each.
        let text = step(2, 8);
        assert_eq!(text.matches("mvd_row(").count(), 8);
        assert!(text.contains("mvd_row(r + 7u, n8, c)"));
        assert!(text.contains("let x1_0 = mvr_x4(1u, q0, kv, m);"));
        assert!(text.contains("let x1_1 = mvr_x4(1u, q0 + 1u, kv, m);"));
        assert!(text.contains("a0f = fma(vec4<f32>(x0_0.x), w0.first, a0f);"));
        assert!(text.contains("a1s = fma(vec4<f32>(x1_0.w), w3.second, a1s);"));
        assert!(text.contains("a0f = fma(vec4<f32>(x0_1.z), w6.first, a0f);"));
        assert!(text.contains("a1s = fma(vec4<f32>(x1_1.w), w7.second, a1s);"));
        // All the loads of w come before the first product.
        let last_load = text.rfind("mvd_row(").unwrap_or(0);
        let first_fma = text.find("fma(").unwrap_or(usize::MAX);
        assert!(last_load < first_fma);
        // mr * rows * 2 products, each accumulator named once per row.
        for mr in BOUNDS {
            assert_eq!(
                super::step(mr, 8).matches("fma(").count(),
                (mr * 16) as usize
            );
            assert_eq!(
                super::step(mr, 4).matches("fma(").count(),
                (mr * 8) as usize
            );
            assert_eq!(decls(mr).matches("var a").count(), (2 * mr) as usize);
            assert_eq!(tail(mr).matches("fma(").count(), (2 * mr) as usize);
        }
        assert!(tail(2).contains("mvr_x1(1u, r + j, kv, m)"));
    }

    #[test]
    fn the_reduction_keeps_its_barriers_outside_branches() {
        for mr in BOUNDS {
            let text = reduce(mr);
            assert_eq!(
                text.matches("workgroupBarrier();").count(),
                (2 * mr) as usize
            );
            // Every barrier is at the indentation of the function body.
            for line in text.lines().filter(|l| l.contains("workgroupBarrier")) {
                assert_eq!(line, "    workgroupBarrier();");
            }
            // A row at or past m is not stored, and every row stores at i * n + col.
            for i in 0..mr {
                assert!(
                    text.contains(&format!("if (col < n && {i}u < m) {{")),
                    "row {i}"
                );
                assert!(
                    text.contains(&format!("mvr_out[{i}u * n + col] = o;")),
                    "row {i}"
                );
            }
        }
    }

    #[test]
    fn the_row_bound_covers_every_row_count() {
        for m in 2..=MAX_ROWS {
            let mr = bucket(m);
            assert!(BOUNDS.contains(&mr), "m {m}: bound {mr}");
            assert!(mr >= m, "m {m}: bound {mr}");
            // No more than 3 rows of padding.
            assert!(mr - m <= 3, "m {m}: bound {mr}");
        }
        assert_eq!(bucket(2), 2);
        assert_eq!(bucket(7), 8);
        assert_eq!(bucket(8), 8);
        assert_eq!(bucket(15), MAX_ROWS);
        assert_eq!(bucket(MAX_ROWS), MAX_ROWS);
        let bounds = |cols| [2, 3, 4, 5, 9, 16].map(|m| row_bound(m, Tile { cols, rows: 8 }));
        assert_eq!(bounds(16), [2, 8, 8, 8, 12, 16]);
        assert_eq!(bounds(64), [2, 4, 4, 8, 12, 16]);
    }

    #[test]
    fn the_router_takes_two_to_sixteen_rows_of_wide_shapes() {
        let half = |m, k, n| routes(DType::FP16, (m, k, n));
        // The Llama-3.2-1B and SmolLM2 projections at the lengths of a short prompt.
        for m in [2, 7, 8, 16] {
            for (k, n) in [
                (2048, 2048),
                (2048, 512),
                (2048, 8192),
                (8192, 2048),
                (576, 576),
                (576, 1536),
                (960, 2560),
                (896, 4864),
                (2048, 128_256),
            ] {
                assert!(half(m, k, n), "m {m} k {k} n {n}");
                assert!(routes(DType::FP32, (m, k, n)), "f32 m {m} k {k} n {n}");
            }
        }
        // One row has the decode matvecs, 17 and more the other kernels.
        assert!(!half(1, 2048, 2048));
        assert!(!half(0, 2048, 2048));
        assert!(!half(17, 2048, 2048));
        assert!(!half(64, 2048, 2048));
        // A column count that is not a multiple of 8, a K that is not a multiple of 4.
        assert!(!half(8, 2048, 2049));
        assert!(!half(8, 2050, 2048));
        // The LoRA products of a small rank keep the thin kernel.
        assert!(!half(8, 2048, 16));
        assert!(!half(8, 16, 2048));
        // Other storage is not read by this kernel.
        assert!(!routes(DType::Q4, (8, 2048, 2048)));
        assert!(!routes(DType::Q8, (8, 2048, 2048)));
    }

    #[test]
    fn auto_tiles_follow_the_wide_heuristic_and_fall_back_to_16_columns() {
        let auto_tile = |dtype, n| auto_tile(dtype, n, false);
        assert_eq!(
            auto_tile(DType::FP16, 2048),
            Some(Tile { cols: 32, rows: 8 })
        );
        assert_eq!(
            auto_tile(DType::FP16, 8192),
            Some(Tile { cols: 64, rows: 8 })
        );
        assert_eq!(
            auto_tile(DType::FP32, 8192),
            Some(Tile { cols: 64, rows: 4 })
        );
        // The narrow products the wide kernel leaves to the single pass.
        assert_eq!(
            auto_tile(DType::FP16, 576),
            Some(Tile { cols: 16, rows: 8 })
        );
        assert_eq!(
            auto_tile(DType::FP32, 192),
            Some(Tile { cols: 16, rows: 4 })
        );
        assert_eq!(auto_tile(DType::Q4, 8192), None);
        assert_eq!(auto_tile(DType::Q8, 8192), None);
        for dtype in [DType::FP16, DType::FP32] {
            for n in [128, 192, 576, 2016, 2048, 4864, 8192, 128_256] {
                let Some(tile) = auto_tile(dtype, n) else {
                    panic!("{dtype:?} {n}: no tile");
                };
                assert!(tile_is_valid(tile), "{dtype:?} {n}: {tile:?}");
            }
        }
        // Rows per step are 4 or 8: a step starts on a vec4 of x.
        assert!(!tile_is_valid(Tile { cols: 32, rows: 12 }));
        assert!(!tile_is_valid(Tile { cols: 32, rows: 16 }));
        assert!(tile_is_valid(Tile { cols: 16, rows: 4 }));
        assert!(tile_is_valid(Tile { cols: 64, rows: 8 }));
        assert!(!tile_is_valid(Tile { cols: 32, rows: 3 }));
        assert!(!tile_is_valid(Tile { cols: 32, rows: 1 }));
        assert!(!tile_is_valid(Tile { cols: 128, rows: 4 }));
    }

    #[test]
    fn the_variable_value_picks_the_mode() {
        assert_eq!(MultirowMode::parse(None), Ok(MultirowMode::Timed));
        assert_eq!(MultirowMode::parse(Some("off")), Ok(MultirowMode::Off));
        assert_eq!(MultirowMode::parse(Some(" off\n")), Ok(MultirowMode::Off));
        assert_eq!(MultirowMode::parse(Some("on")), Ok(MultirowMode::On));
        for bad in ["", "Off", "0", "false", "multirow", "off,on"] {
            let Err(message) = MultirowMode::parse(Some(bad)) else {
                panic!("{bad:?} was taken");
            };
            assert!(message.contains(MULTIROW_ENV), "{bad:?}: {message}");
            assert!(message.contains("`on` nor `off`"), "{bad:?}: {message}");
        }
    }

    /// The products of SmolLM2-1.7B and Qwen3-8B on a card that fills few-row
    /// grids: 2 to 16 rows of f16, with the tile of one row. No other card.
    #[test]
    fn the_timed_card_takes_2_to_16_rows_of_f16_and_no_other_card_does() {
        let auto = |fill, dtype, dims| MultirowMode::Timed.tile(fill, dtype, dims);
        assert_eq!(auto(true, DType::FP16, (12, 576, 1008)), None, "too narrow");
        let (narrow, wide) = ([1016, 2048, 4096], [16_384, 24_576, 49_152, 151_936]);
        let tiles = narrow.map(|n| (n, 16)).into_iter();
        for (n, cols) in tiles.chain(wide.map(|n| (n, 64))) {
            let neither = [1, 17].map(|m| auto(true, DType::FP16, (m, 4096, n)));
            assert_eq!(neither, [None; 2]);
            for (m, k) in [(2, 2048), (3, 4096), (15, 8192), (16, 12_288)] {
                let got = auto(true, DType::FP16, (m, k, n));
                assert_eq!(got, Some(Tile { cols, rows: 8 }), "{m} x {k} x {n}");
                assert_eq!(got, wide_tile(DType::FP16, n, true), "as one row");
                assert_eq!(auto(false, DType::FP16, (m, k, n)), None, "another card");
                let others = [DType::FP32, DType::Q4, DType::Q8];
                assert_eq!(others.map(|d| auto(true, d, (m, k, n))), [None; 3]);
                let with = |mode: MultirowMode| mode.tile(false, DType::FP32, (m, k, n));
                assert!(with(MultirowMode::Off).is_none() && with(MultirowMode::On).is_some());
            }
        }
    }

    /// On an engine that is told it runs on such a card: every row count is
    /// within the error of the f32 kernels, far below that of f16 input, a row
    /// has the same bits alone and among others, and a refused shader is replaced.
    #[test]
    #[ignore = "needs a GPU"]
    fn few_rows_are_exact_and_a_row_has_the_same_bits_alone_and_among_others() {
        let ctx = pollster::block_on(WgpuContext::new());
        let mut engine = ComputeEngine::new(&ctx);
        (engine.multirow_mode, engine.fill_grids) = (MultirowMode::Timed, true);
        let (k, n) = (260, 1024);
        let w = UnifiedTensor::from_f32_as_f16(&ctx, &selfcheck::values(k * n, 1), &[k, n]);
        let halves = pollster::block_on(w.to_vec_widened(&ctx)).expect("weights");
        let x = selfcheck::values(16 * k, 2);
        let term =
            |i: usize, r: usize| f64::from(x[i / n * k + r]) * f64::from(halves[r * n + i % n]);
        let sum = |i: usize| (0..k).map(|r| term(i, r)).sum::<f64>() as f32;
        let exact: Vec<f32> = (0..16 * n).map(sum).collect();
        let run = |from: usize, to: usize| {
            let a = UnifiedTensor::new(&ctx, &x[from * k..to * k], &[to - from, k]);
            let out = UnifiedTensor::zeros(&ctx, &[to - from, n]);
            engine.matmul(&ctx, &a, &w, &out);
            let got = pollster::block_on(out.to_vec(&ctx)).expect("product");
            let (off, _) = selfcheck::compare(&got, &exact[from * n..to * n]);
            assert!(off < 2e-5, "rows {from} to {to}: off by {off}");
            got
        };
        let kernels = || engine.multirow.kernels.lock().expect("no panic before");
        let tile = Tile { cols: 16, rows: 8 };
        let alone: Vec<f32> = (0..16).flat_map(|i| run(i, i + 1)).collect();
        for m in 2..=16 {
            assert_eq!(run(0, m), alone[..m * n], "{m} rows");
            let ran = kernels().contains_key(&(tile, true, row_bound(m as u32, tile)));
            assert!(ran, "{m} rows ran on another kernel");
        }
        // Without the cooperative matrices the kernel after it keeps x in f32 too.
        engine.disable_coop();
        kernels().insert((tile, true, 8), None);
        run(0, 6);
    }

    /// Follows the index arithmetic of the shader on the CPU: every row of
    /// every 8-column block of `w` is read by exactly one thread, and the
    /// value of x that meets it is column `row` of every row of x, in the
    /// steps and in the tail.
    #[test]
    fn threads_read_every_weight_once_with_its_value_of_x() {
        for cols in TILE_COLS {
            for rows in [4u32, 8] {
                let tile = Tile { cols, rows };
                let (lanes, stride) = (tile.lanes(), tile.stride());
                for k in [128u32, 132, 140, 256, 260, 1000, 2052] {
                    for n8 in [1u32, 5, 2 * lanes + 1] {
                        let groups = (n8 * 8).div_ceil(tile.cols);
                        let mut hits = vec![0u32; (k * n8) as usize];
                        for wg in 0..groups {
                            for lid in 0..128u32 {
                                let lane = lid & (lanes - 1);
                                let slice = lid / lanes;
                                let c = wg * lanes + lane;
                                if c >= n8 {
                                    continue;
                                }
                                let full = k / stride * stride;
                                let mut base = 0;
                                while base < full {
                                    let r = base + slice * rows;
                                    // The step reads vec4 q0 + g for rows r + 4 g .. r + 4 g + 3.
                                    assert_eq!(r % 4, 0, "{tile:?} k {k}");
                                    for g in 0..rows / 4 {
                                        for t in 0..4 {
                                            let x_col = 4 * (r / 4 + g) + t;
                                            let w_row = r + 4 * g + t;
                                            assert_eq!(x_col, w_row);
                                            assert!(w_row < k, "{tile:?} k {k}");
                                            hits[(w_row * n8 + c) as usize] += 1;
                                        }
                                    }
                                    base += stride;
                                }
                                let mut r = full + slice * rows;
                                while r < k {
                                    for j in (0..rows).filter(|&j| r + j < k) {
                                        // `mvr_x1` reads vec4 (r + j) >> 2, component (r + j) & 3.
                                        let x_col = 4 * ((r + j) >> 2) + ((r + j) & 3);
                                        assert_eq!(x_col, r + j);
                                        hits[((r + j) * n8 + c) as usize] += 1;
                                    }
                                    r += stride;
                                }
                            }
                        }
                        assert!(
                            hits.iter().all(|&h| h == 1),
                            "{tile:?} k {k} n8 {n8}: a weight is read 0 or 2 times"
                        );
                    }
                }
            }
        }
    }

    const Q8_MARKERS: [&str; 4] = ["%PART%", "%DECLS%", "%BLOCK%", "%REDUCE%"];

    #[test]
    fn every_8_bit_variant_validates_with_and_without_immediates() {
        for mr in BOUNDS {
            let plain = q8_source(mr);
            assert!(
                !Q8_MARKERS.iter().any(|marker| plain.contains(marker)),
                "mr {mr}: a marker is left"
            );
            assert!(plain.contains("fn matvec_multirow_q8("), "mr {mr}");
            assert!(
                plain.contains(&format!("array<f32, {}>", mr * 256)),
                "mr {mr}"
            );
            let immediates = super::immediate_params(&plain);
            assert!(!immediates.contains("var<uniform>"));
            for (src, caps) in [
                (&plain, naga::valid::Capabilities::empty()),
                (&immediates, naga::valid::Capabilities::IMMEDIATES),
            ] {
                let module = match naga::front::wgsl::parse_str(src) {
                    Ok(m) => m,
                    Err(e) => panic!(
                        "8-bit mr {mr}: WGSL parse error:\n{}",
                        e.emit_to_string(src)
                    ),
                };
                if let Err(e) = validator(caps).validate(&module) {
                    panic!(
                        "8-bit mr {mr}: WGSL validation error:\n{}",
                        e.emit_to_string(src)
                    );
                }
            }
            let module = match naga::front::wgsl::parse_str(&immediates) {
                Ok(m) => m,
                Err(e) => panic!(
                    "8-bit mr {mr}: WGSL parse error:\n{}",
                    e.emit_to_string(&immediates)
                ),
            };
            assert_eq!(
                naga::valid::ImmediateSlots::size_for_module(&module),
                super::super::IMMEDIATE_BYTES
            );
        }
    }

    #[test]
    fn the_8_bit_block_sums_the_eight_dots_in_order_then_scales() {
        let text = q8_block(2);
        let row1 = "            let s1 = dot(q0, mqr_x4(1u, xi, kv, m)) + \
                    dot(q1, mqr_x4(1u, xi + 1u, kv, m)) + \
                    dot(q2, mqr_x4(1u, xi + 2u, kv, m)) + \
                    dot(q3, mqr_x4(1u, xi + 3u, kv, m)) + \
                    dot(q4, mqr_x4(1u, xi + 4u, kv, m)) + \
                    dot(q5, mqr_x4(1u, xi + 5u, kv, m)) + \
                    dot(q6, mqr_x4(1u, xi + 6u, kv, m)) + \
                    dot(q7, mqr_x4(1u, xi + 7u, kv, m));";
        assert!(text.contains(row1), "{text}");
        assert!(text.contains("a1 = fma(sc, s1, a1);"));
        assert!(text.contains("a0 = fma(sc, s0, a0);"));
        for mr in BOUNDS {
            let text = q8_block(mr);
            assert_eq!(text.matches("fma(").count(), mr as usize);
            assert_eq!(text.matches("dot(").count(), (8 * mr) as usize);
            assert_eq!(q8_decls(mr).matches("var a").count(), mr as usize);
        }
    }

    #[test]
    fn the_8_bit_reduction_has_one_barrier_and_covers_every_row_once() {
        for mr in BOUNDS {
            let text = q8_reduce(mr);
            assert_eq!(text.matches("workgroupBarrier();").count(), 1, "mr {mr}");
            assert!(text.contains("\n    workgroupBarrier();\n"), "mr {mr}");
            assert_eq!(
                text.matches("mqr_part[(").count(),
                mr as usize + 1,
                "mr {mr}"
            );
            for i in 0..mr {
                let write =
                    format!("    mqr_part[({i}u * MQR_SLICES + lid.y) * MQR_COLS + lid.x] = a{i};");
                assert!(text.contains(&write), "mr {mr} row {i}");
            }
            assert!(
                text.contains(&format!("i < {mr}u; i += MQR_SLICES")),
                "mr {mr}"
            );
            // The loop `for i = y; i < mr; i += 8` gives each row to one thread row.
            let mut taken = vec![0u32; mr as usize];
            for y in 0..8u32 {
                let mut i = y;
                while i < mr {
                    taken[i as usize] += 1;
                    i += 8;
                }
            }
            assert!(taken.iter().all(|&t| t == 1), "mr {mr}: {taken:?}");
            // The store of a row is at i * n + col, and only for a row below m.
            assert!(text.contains("if (col < n && i < m) {"));
            assert!(text.contains("mqr_out[i * n + col] = o;"));
        }
        // The buffers are the workgroup memory the fit check counts.
        assert_eq!(q8_workgroup_bytes(2), 2048);
        assert_eq!(q8_workgroup_bytes(MAX_ROWS), 16_384);
    }

    #[test]
    fn the_8_bit_router_takes_two_to_fifteen_rows_and_a_k_of_four() {
        for m in [2, 7, 8, 15] {
            for k in [4, 32, 36, 576, 2048, 8192] {
                assert!(routes_q8(m, k), "m {m} k {k}");
            }
        }
        assert!(!routes_q8(0, 2048));
        assert!(!routes_q8(1, 2048));
        assert!(!routes_q8(16, 2048));
        assert!(!routes_q8(8, 2050));
        assert!(!routes_q8(8, 2049));
    }

    /// Follows the loop of the 8-bit shader on the CPU: the 8 slices of a
    /// column read every block once, and the vec4s of x a block meets are
    /// the 8 that start at 8 times its index.
    #[test]
    fn the_8_bit_slices_read_every_block_once() {
        for k in [4u32, 32, 36, 64, 100, 256, 2048] {
            let blocks = ((k + 31) & !31) >> 5;
            let kv = k >> 2;
            let mut hits = vec![0u32; blocks as usize];
            let mut x_hits = vec![0u32; (blocks * 8) as usize];
            for slice in 0..8u32 {
                let mut b = slice;
                while b < blocks {
                    hits[b as usize] += 1;
                    for j in 0..8u32 {
                        x_hits[(b * 8 + j) as usize] += 1;
                    }
                    b += 8;
                }
            }
            assert!(hits.iter().all(|&h| h == 1), "k {k}");
            assert!(x_hits.iter().all(|&h| h == 1), "k {k}");
            // The vec4s from `kv` on are the padding of the last block, read as 0.
            assert!(kv <= blocks * 8 && blocks * 8 - kv < 8, "k {k}");
        }
    }
}
