//! Flash attention on cooperative matrices: the forward pass, dQ and dK/dV
//! for `head_dim` 64 (see `shaders/flash_coop.wgsl`).
//!
//! The kernels run when the device has cooperative matrices and
//! [`FLASH_COOP_ENV`] allows them, for calls without a mask, dropout or a
//! sliding window; every other call, and one with fewer than 32 query rows,
//! keeps the scalar kernels. Q, K, V, dO, P and dS are rounded to f16 (an out-of-range value is
//! clamped, counted in the matmul's overflow counter, and the workgroup
//! writes NaN into its first output element).
//!
//! A workgroup covers 64 or 32 query (or key) rows. The 32-row kernels split
//! each tile's products over the four subgroups by column blocks, so a grid
//! with few tiles (a batch of one, a few heads) has twice the workgroups and
//! each of them a shorter serial chain; `FERROTENSOR_FLASH_ROWS` forces one
//! size. A call may also rotate Q and K inside the kernels (RoPE) and get the
//! gradients of the un-rotated tensors back.

use super::coop::{immediate_source, Frag};
use super::{attention::AttentionOptions, Arg, ComputeEngine, Kernel, Params};
use crate::RopeFreqs;
use crate::{UnifiedTensor, WgpuContext};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use wgpu::{util::DeviceExt, Buffer};

/// Environment variable that switches the cooperative-matrix attention
/// kernels: `0` keeps the scalar kernels, `1` turns them on when the device
/// has cooperative matrices (a failed first-use check still keeps them off),
/// and unset turns them on whenever the device has them, which
/// [`EXPERIMENTAL_ENV`](crate::adapters::EXPERIMENTAL_ENV) decides.
pub const FLASH_COOP_ENV: &str = "FERROTENSOR_FLASH_COOP";

/// Environment variable that sets the rows per workgroup of the
/// cooperative kernels: `32` or `64`; anything else picks per call.
const FLASH_ROWS_ENV: &str = "FERROTENSOR_FLASH_ROWS";

/// Rows per workgroup of the wide kernels.
const WIDE: u32 = 64;
/// Rows per workgroup of the narrow kernels.
const NARROW: u32 = 32;
/// Query rows per tile of the grid that the wide kernels would launch.
const TILE: u32 = 64;
/// Workgroups below which a grid leaves SMs idle (two per SM of an A10G).
const FILL: u64 = 160;
/// The only head size the kernels are written for.
const HEAD_DIM: u32 = 64;
/// Largest workgroup count per grid dimension.
const MAX_GROUPS: u32 = 65_535;
/// Fewest query rows a call needs to run on the cooperative kernels. A prompt
/// below it gains nothing on the GPU, and the first call would pay for
/// compiling the pipelines inside the timed prefill (8 to 9 ms measured).
/// Larger than the cooperative matmul's `MIN_ROWS`: a short pass keeps its
/// attention off the kernels the projections no longer avoid.
const FLASH_MIN_ROWS: u32 = 32;

/// The WGSL of the three entry points for `rows` (32 or 64) rows per
/// workgroup: the lines tagged for the other size are dropped and the size
/// tokens are filled in.
pub(super) fn source(rows: u32) -> String {
    let (keep, drop) = if rows == NARROW {
        ("//@32", "//@64")
    } else {
        ("//@64", "//@32")
    };
    let template = include_str!("../shaders/flash_coop.wgsl");
    let mut out = String::with_capacity(template.len());
    for line in template.lines() {
        let line = line.trim_end();
        if line.ends_with(drop) {
            continue;
        }
        out.push_str(line.strip_suffix(keep).map_or(line, str::trim_end));
        out.push('\n');
    }
    out.replace("@BR@", &rows.to_string())
        .replace("@TA@", &(rows * 72).to_string())
        .replace("@SS@", &(rows * 68).to_string())
        .replace("@NC@", &(rows / 2).to_string())
}

/// The WGSL of the three entry points for 8x8 fragments (Apple GPUs): one
/// file, 32 rows per workgroup, so its tags are not used.
pub(super) fn source8() -> String {
    include_str!("../shaders/flash_coop8.wgsl").to_string()
}

/// Whether `value` of [`FLASH_COOP_ENV`] turns the kernels on, given whether
/// they are on without it (a device that has them, which the experimental
/// policy lets in).
fn enabled_by(value: Option<&str>, on_by_default: bool) -> bool {
    match value {
        Some("0") => false,
        Some("1") => true,
        _ => on_by_default,
    }
}

/// The rows `FERROTENSOR_FLASH_ROWS` asks for, or 0 for "pick per call".
fn rows_from_env(value: Option<&str>) -> u32 {
    match value {
        Some("32") => NARROW,
        Some("64") => WIDE,
        _ => 0,
    }
}

/// Rows per workgroup for a call: `forced` (32 or 64) when set, else 32 when
/// 64-row workgroups would leave SMs idle.
fn rows_for(forced: u32, shape: Shape) -> u32 {
    if forced == NARROW || forced == WIDE {
        return forced;
    }
    let tiles = u64::from(shape.seq_q.div_ceil(TILE));
    let groups = u64::from(shape.batch) * u64::from(shape.heads) * tiles;
    if groups < FILL {
        NARROW
    } else {
        WIDE
    }
}

/// RoPE inside the kernels: base frequency, the position of row 0 of Q
/// and of K (row `j` of either sits at position `pos + j`), and the table of
/// inverse frequencies of a scaled RoPE, which replaces `theta` when given.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rope<'a> {
    pub theta: f32,
    pub pos: u32,
    pub inv_freq: Option<&'a RopeFreqs>,
}

/// The cos/sin table the kernels read: for each of `len` positions 32
/// cosines then 32 sines, in f32 with the formula of the scalar `rope`
/// kernel, `angle = position * inv_freq(d)` where `inv_freq(d)` is
/// `theta^(-2 d / head_dim)` or the entry of the scaled table.
fn rope_table((theta, pos): (f32, u32), inv_freq: Option<&[f32]>, len: u32) -> Vec<f32> {
    let half = HEAD_DIM / 2;
    // The caller has checked that a scaled table has one entry per pair.
    let freqs: Vec<f32> = (0..half as usize)
        .map(|d| match inv_freq {
            Some(table) => table[d],
            None => theta.powf(-2.0 * d as f32 / HEAD_DIM as f32),
        })
        .collect();
    let mut out = Vec::with_capacity(len as usize * HEAD_DIM as usize);
    for t in 0..len {
        let position = pos.saturating_add(t) as f32;
        let angles: Vec<f32> = freqs.iter().map(|f| position * f).collect();
        out.extend(angles.iter().map(|a| a.cos()));
        out.extend(angles.iter().map(|a| a.sin()));
    }
    out
}

/// The pipelines of one row size, each group compiled on its first use: a
/// forward-only run (inference) never builds the backward pair.
struct Kernels {
    /// The module of all three entry points, shared by the groups.
    module: OnceLock<wgpu::ShaderModule>,
    fwd: OnceLock<Kernel>,
    bwd: OnceLock<(Kernel, Kernel)>,
}

impl Kernels {
    const fn new() -> Self {
        Self {
            module: OnceLock::new(),
            fwd: OnceLock::new(),
            bwd: OnceLock::new(),
        }
    }
}

/// The table last built for RoPE calls, reused while the call's base
/// frequency, scaled table and first position match and it is long enough.
struct RopeTable {
    theta_bits: u32,
    /// The bits of the scaled table, empty without one.
    freq_bits: Vec<u32>,
    pos: u32,
    len: u32,
    buffer: Buffer,
}

/// The kernels, compiled the first time a call runs on them, and the switch
/// that routes calls to them.
pub(super) struct FlashCoop {
    /// The hardware fragment: [`Frag::Eight`] runs the 8x8 file at 32 rows.
    frag: Frag,
    /// Kernels for 64 rows, then for 32.
    kernels: [Kernels; 2],
    enabled: AtomicBool,
    /// Rows per workgroup forced by the environment or a test; 0 picks per call.
    rows: AtomicU32,
    /// Calls routed to the forward kernel and to the backward pair so far.
    runs: (AtomicU64, AtomicU64),
    /// Calls that ran on 32-row kernels, forward then backward.
    narrow_runs: (AtomicU64, AtomicU64),
    table: Mutex<Option<RopeTable>>,
    /// The 16-byte table bound when a call does not rotate.
    blank: OnceLock<Buffer>,
}

impl FlashCoop {
    /// The switch for a device that has cooperative matrices of `frag`.
    pub(super) fn new(frag: Frag) -> Self {
        let value = std::env::var(FLASH_COOP_ENV).ok();
        let rows = std::env::var(FLASH_ROWS_ENV).ok();
        Self {
            frag,
            kernels: [Kernels::new(), Kernels::new()],
            // The engine builds this only on a device the policy let have
            // cooperative matrices, so the kernels are on unless the variable says no.
            enabled: AtomicBool::new(enabled_by(value.as_deref(), true)),
            rows: AtomicU32::new(rows_from_env(rows.as_deref())),
            runs: (AtomicU64::new(0), AtomicU64::new(0)),
            narrow_runs: (AtomicU64::new(0), AtomicU64::new(0)),
            table: Mutex::new(None),
            blank: OnceLock::new(),
        }
    }

    /// The rows per workgroup this call runs with.
    fn rows(&self, shape: Shape) -> u32 {
        if self.frag == Frag::Eight {
            return NARROW;
        }
        rows_for(self.rows.load(Relaxed), shape)
    }

    /// The shader module for `rows` rows, built for `ctx` on first use.
    fn module<'a>(&'a self, ctx: &WgpuContext, rows: u32) -> &'a wgpu::ShaderModule {
        self.kernels[usize::from(rows == NARROW)]
            .module
            .get_or_init(|| {
                let mut src = match self.frag {
                    Frag::Eight => source8(),
                    Frag::Sixteen => source(rows),
                };
                if ctx.uses_immediates() {
                    src = immediate_source(&src);
                }
                ctx.shader_checks().module(&ctx.device, "flash_coop", src)
            })
    }

    /// One pipeline of the module for `rows` rows.
    fn kernel(&self, ctx: &WgpuContext, rows: u32, entry_point: &'static str) -> Kernel {
        let pipeline = Arc::new(ctx.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module: self.module(ctx, rows),
                entry_point: Some(entry_point),
                // Every workgroup value is written before it is read.
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            },
        ));
        let layout = pipeline.get_bind_group_layout(0);
        Kernel {
            pipeline,
            layout,
            entry_point,
            exact_sizes: false,
        }
    }

    /// The forward pipeline for `rows` rows, compiled on first use.
    fn forward_kernel(&self, ctx: &WgpuContext, rows: u32) -> &Kernel {
        self.kernels[usize::from(rows == NARROW)]
            .fwd
            .get_or_init(|| self.kernel(ctx, rows, "flash_coop_fwd"))
    }

    /// The dQ and dK/dV pipelines for `rows` rows, compiled on first use.
    fn backward_kernels(&self, ctx: &WgpuContext, rows: u32) -> &(Kernel, Kernel) {
        self.kernels[usize::from(rows == NARROW)]
            .bwd
            .get_or_init(|| {
                (
                    self.kernel(ctx, rows, "flash_coop_bwd_dq"),
                    self.kernel(ctx, rows, "flash_coop_bwd_dkdv"),
                )
            })
    }

    /// The buffer for binding 18: the cos/sin table of `rope` with at least
    /// `len` positions, or a dummy when the call does not rotate.
    fn rope_buffer(&self, ctx: &WgpuContext, rope: Option<Rope<'_>>, len: u32) -> Buffer {
        let Some(rope) = rope else {
            return self
                .blank
                .get_or_init(|| {
                    ctx.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("Flash RoPE Blank"),
                            contents: &[0u8; 16],
                            usage: wgpu::BufferUsages::STORAGE,
                        })
                })
                .clone();
        };
        let freq_bits: Vec<u32> = rope
            .inv_freq
            .map(|f| f.values().iter().map(|v| v.to_bits()).collect())
            .unwrap_or_default();
        let mut slot = self.table.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(t) = slot.as_ref() {
            if t.theta_bits == rope.theta.to_bits()
                && t.freq_bits == freq_bits
                && t.pos == rope.pos
                && t.len >= len
            {
                return t.buffer.clone();
            }
        }
        let data = rope_table(
            (rope.theta, rope.pos),
            rope.inv_freq.map(RopeFreqs::values),
            len,
        );
        let buffer = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Flash RoPE Table"),
                contents: bytemuck::cast_slice(&data),
                usage: wgpu::BufferUsages::STORAGE,
            });
        *slot = Some(RopeTable {
            theta_bits: rope.theta.to_bits(),
            freq_bits,
            pos: rope.pos,
            len,
            buffer: buffer.clone(),
        });
        buffer
    }
}

/// What the router needs to know about a call.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    pub batch: u32,
    pub heads: u32,
    pub seq_q: u32,
    pub seq_k: u32,
    pub head_dim: u32,
}

impl ComputeEngine {
    /// Whether this device can run attention on cooperative matrices,
    /// whether or not they are turned on.
    #[must_use]
    pub fn flash_coop_available(&self) -> bool {
        self.coop.as_ref().is_some_and(|c| c.flash.is_some())
    }

    /// The side of the hardware matrix the attention kernels use (16 or 8),
    /// or 0 on a device without them.
    #[doc(hidden)]
    #[must_use]
    pub fn flash_coop_fragment(&self) -> u32 {
        self.coop
            .as_ref()
            .and_then(|c| c.flash.as_ref())
            .map_or(0, |f| if f.frag == Frag::Eight { 8 } else { 16 })
    }

    /// Whether attention calls that fit the kernels run on cooperative
    /// matrices: the device has them and [`FLASH_COOP_ENV`] allows them.
    #[must_use]
    pub fn flash_coop_active(&self) -> bool {
        self.coop
            .as_ref()
            .and_then(|c| c.flash.as_ref())
            .is_some_and(|f| f.enabled.load(Relaxed))
    }

    /// Turns the cooperative-matrix attention kernels on or off, overriding
    /// [`FLASH_COOP_ENV`]; a no-op on a device without them.
    #[doc(hidden)]
    pub fn set_flash_coop(&self, on: bool) {
        if let Some(f) = self.coop.as_ref().and_then(|c| c.flash.as_ref()) {
            f.enabled.store(on, Relaxed);
        }
    }

    /// Forces 32 or 64 rows per workgroup in the cooperative-matrix attention
    /// kernels, overriding the environment; any other value picks per call.
    /// A no-op on a device without them.
    #[doc(hidden)]
    pub fn set_flash_rows(&self, rows: u32) {
        if let Some(f) = self.coop.as_ref().and_then(|c| c.flash.as_ref()) {
            let forced = rows_from_env(Some(&rows.to_string()));
            f.rows.store(forced, Relaxed);
        }
    }

    /// How many forward calls and how many backward calls ran on the
    /// cooperative-matrix kernels since the engine was created.
    #[doc(hidden)]
    #[must_use]
    pub fn flash_coop_runs(&self) -> (u64, u64) {
        self.coop
            .as_ref()
            .and_then(|c| c.flash.as_ref())
            .map_or((0, 0), |f| (f.runs.0.load(Relaxed), f.runs.1.load(Relaxed)))
    }

    /// How many of the [`flash_coop_runs`](Self::flash_coop_runs) forward and
    /// backward calls ran on the 32-row kernels.
    #[doc(hidden)]
    #[must_use]
    pub fn flash_coop_narrow_runs(&self) -> (u64, u64) {
        self.coop
            .as_ref()
            .and_then(|c| c.flash.as_ref())
            .map_or((0, 0), |f| {
                (f.narrow_runs.0.load(Relaxed), f.narrow_runs.1.load(Relaxed))
            })
    }

    /// Whether a call of this shape runs on the cooperative kernels.
    pub(super) fn flash_coop_routes(
        &self,
        shape: Shape,
        opts: &AttentionOptions,
        has_mask: bool,
    ) -> bool {
        let Some(flash) = self.coop.as_ref().and_then(|c| c.flash.as_ref()) else {
            return false;
        };
        let rows = flash.rows(shape);
        flash.enabled.load(Relaxed)
            && shape.head_dim == HEAD_DIM
            && !has_mask
            && opts.window == 0
            && opts.dropout_prob == 0.0
            && shape.seq_q >= FLASH_MIN_ROWS
            && shape.seq_q.div_ceil(rows) <= MAX_GROUPS
            && shape.seq_k.div_ceil(rows) <= MAX_GROUPS
            && shape.batch * shape.heads <= MAX_GROUPS
    }

    /// The forward kernel; `stats` is the buffer for the saved
    /// log-sum-exp, or a dummy when `params` says not to write it. With
    /// `rope` the kernel rotates Q and K as it stages them (`params` carries
    /// the matching bit).
    pub(super) fn flash_coop_forward(
        &self,
        ctx: &WgpuContext,
        shape: Shape,
        [q, k, v, out]: [&UnifiedTensor; 4],
        stats: &dyn Arg,
        params: (&Params, Option<Rope<'_>>),
    ) {
        let Some((coop, flash)) = self
            .coop
            .as_ref()
            .and_then(|c| Some((c, c.flash.as_ref()?)))
        else {
            return;
        };
        flash.runs.0.fetch_add(1, Relaxed);
        let rows = flash.rows(shape);
        if rows == NARROW {
            flash.narrow_runs.0.fetch_add(1, Relaxed);
        }
        let table = flash.rope_buffer(ctx, params.1, shape.seq_q.max(shape.seq_k));
        self.run(
            ctx,
            flash.forward_kernel(ctx, rows),
            &[
                (0, q.buffer()),
                (1, k.buffer()),
                (2, v.buffer()),
                (3, out.buffer()),
                (4, params.0),
                (6, stats),
                (7, coop.overflows.buffer()),
                (18, &table),
            ],
            (1, shape.seq_q.div_ceil(rows), shape.batch * shape.heads),
        );
    }

    /// The dQ kernel; it also writes Delta into `stats`. With `rope` it
    /// rotates Q and K as it stages them and writes the gradient of the
    /// un-rotated Q.
    pub(super) fn flash_coop_dq(
        &self,
        ctx: &WgpuContext,
        shape: Shape,
        [q, k, v, out, grad_out, grad_q]: [&UnifiedTensor; 6],
        (stats, params, rope): (&dyn Arg, &Params, Option<Rope<'_>>),
    ) {
        let Some((coop, flash)) = self
            .coop
            .as_ref()
            .and_then(|c| Some((c, c.flash.as_ref()?)))
        else {
            return;
        };
        flash.runs.1.fetch_add(1, Relaxed);
        let rows = flash.rows(shape);
        if rows == NARROW {
            flash.narrow_runs.1.fetch_add(1, Relaxed);
        }
        let table = flash.rope_buffer(ctx, rope, shape.seq_q.max(shape.seq_k));
        self.run(
            ctx,
            &flash.backward_kernels(ctx, rows).0,
            &[
                (0, q.buffer()),
                (1, k.buffer()),
                (2, v.buffer()),
                (13, out.buffer()),
                (14, grad_out.buffer()),
                (15, grad_q.buffer()),
                (8, params),
                (10, stats),
                (11, coop.overflows.buffer()),
                (18, &table),
            ],
            (1, shape.seq_q.div_ceil(rows), shape.batch * shape.heads),
        );
    }

    /// The dK/dV kernel; reads Delta from `stats`, so it runs after dQ.
    /// `grads` are the dK and dV buffers it writes, direct or per query head
    /// as `params` says. With `rope` it rotates Q and K as it stages them
    /// and writes the gradient of the un-rotated K.
    pub(super) fn flash_coop_dkdv(
        &self,
        ctx: &WgpuContext,
        shape: Shape,
        [q, k, v, grad_out]: [&UnifiedTensor; 4],
        grads: (&dyn Arg, &dyn Arg),
        (stats, params, rope): (&dyn Arg, &Params, Option<Rope<'_>>),
    ) {
        let Some((coop, flash)) = self
            .coop
            .as_ref()
            .and_then(|c| Some((c, c.flash.as_ref()?)))
        else {
            return;
        };
        let rows = flash.rows(shape);
        let table = flash.rope_buffer(ctx, rope, shape.seq_q.max(shape.seq_k));
        self.run(
            ctx,
            &flash.backward_kernels(ctx, rows).1,
            &[
                (0, q.buffer()),
                (1, k.buffer()),
                (2, v.buffer()),
                (14, grad_out.buffer()),
                (16, grads.0),
                (17, grads.1),
                (8, params),
                (10, stats),
                (11, coop.overflows.buffer()),
                (18, &table),
            ],
            (1, shape.seq_k.div_ceil(rows), shape.batch * shape.heads),
        );
    }
}

#[cfg(test)]
#[allow(clippy::panic, clippy::needless_range_loop)]
mod tests {
    use super::{
        enabled_by, immediate_source, rope_table, rows_for, rows_from_env, source, source8, Shape,
    };

    fn capabilities() -> naga::valid::Capabilities {
        naga::valid::Capabilities::COOPERATIVE_MATRIX
            | naga::valid::Capabilities::SHADER_FLOAT16
            | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
    }

    fn shape(batch: u32, heads: u32, seq: u32) -> Shape {
        Shape {
            batch,
            heads,
            seq_q: seq,
            seq_k: seq,
            head_dim: 64,
        }
    }

    #[test]
    fn the_switch_follows_the_env_and_the_default() {
        assert!(!enabled_by(None, false));
        assert!(enabled_by(None, true));
        assert!(!enabled_by(Some("0"), true));
        assert!(enabled_by(Some("1"), false));
        assert!(enabled_by(Some("other"), true));
        assert!(!enabled_by(Some("other"), false));
    }

    #[test]
    fn the_rows_follow_the_env_and_the_grid() {
        assert_eq!(rows_from_env(None), 0);
        assert_eq!(rows_from_env(Some("32")), 32);
        assert_eq!(rows_from_env(Some("64")), 64);
        assert_eq!(rows_from_env(Some("16")), 0);
        // 135M at batch 1: 9 heads x 4 tiles = 36 workgroups; 360M: 60; 1.7B: 128.
        assert_eq!(rows_for(0, shape(1, 9, 256)), 32);
        assert_eq!(rows_for(0, shape(1, 15, 256)), 32);
        assert_eq!(rows_for(0, shape(1, 32, 256)), 32);
        // Batch 8 of 135M: 288 workgroups; exactly 160 is full.
        assert_eq!(rows_for(0, shape(8, 9, 256)), 64);
        assert_eq!(rows_for(0, shape(1, 40, 256)), 64);
        assert_eq!(rows_for(0, shape(1, 39, 256)), 32);
        // A forced size wins.
        assert_eq!(rows_for(64, shape(1, 9, 256)), 64);
        assert_eq!(rows_for(32, shape(8, 9, 256)), 32);
    }

    #[test]
    fn the_tagged_lines_follow_the_row_size() {
        let wide = source(64);
        let narrow = source(32);
        for src in [&wide, &narrow] {
            assert!(!src.contains("//@"), "a tag is left");
            assert!(!src.contains("@BR@") && !src.contains("@TA@"));
            assert!(!src.contains("@SS@") && !src.contains("@NC@"));
        }
        assert!(wide.contains("const FC_BR: u32 = 64u;"));
        assert!(narrow.contains("const FC_BR: u32 = 32u;"));
        // Only the wide kernels hold four column blocks of accumulators.
        assert!(
            wide.contains("var dq3 =") && wide.contains("var dk3 =") && wide.contains("var dv3 =")
        );
        assert!(!narrow.contains("dq2") && !narrow.contains("dk2") && !narrow.contains("dv2"));
        assert!(
            narrow.contains("var dq1 =")
                && narrow.contains("var dk1 =")
                && narrow.contains("var dv1 =")
        );
    }

    #[test]
    fn the_kernels_validate_with_cooperative_matrices() {
        for rows in [64, 32] {
            let src = source(rows);
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(m) => m,
                Err(e) => panic!(
                    "WGSL parse error ({rows} rows):\n{}",
                    e.emit_to_string(&src)
                ),
            };
            let mut validator =
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities());
            if let Err(e) = validator.validate(&module) {
                panic!(
                    "WGSL validation error ({rows} rows):\n{}",
                    e.emit_to_string(&src)
                );
            }
            let entries: Vec<&str> = module
                .entry_points
                .iter()
                .map(|e| e.name.as_str())
                .collect();
            assert_eq!(
                entries,
                ["flash_coop_fwd", "flash_coop_bwd_dq", "flash_coop_bwd_dkdv"]
            );
        }
    }

    #[test]
    fn the_kernels_validate_with_immediates() {
        for rows in [64, 32] {
            let src = immediate_source(&source(rows));
            assert!(!src.contains("var<uniform>"));
            let module = match naga::front::wgsl::parse_str(&src) {
                Ok(m) => m,
                Err(e) => panic!(
                    "WGSL parse error ({rows} rows):\n{}",
                    e.emit_to_string(&src)
                ),
            };
            assert_eq!(
                naga::valid::ImmediateSlots::size_for_module(&module),
                crate::engine::IMMEDIATE_BYTES
            );
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                capabilities() | naga::valid::Capabilities::IMMEDIATES,
            );
            if let Err(e) = validator.validate(&module) {
                panic!(
                    "WGSL validation error ({rows} rows):\n{}",
                    e.emit_to_string(&src)
                );
            }
        }
    }

    fn validated8(src: &str) -> (naga::Module, naga::valid::ModuleInfo) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error (8x8):\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities());
        match validator.validate(&module) {
            Ok(info) => (module, info),
            Err(e) => panic!("WGSL validation error (8x8):\n{}", e.emit_to_string(src)),
        }
    }

    #[test]
    fn the_8x8_kernels_validate_with_the_three_entry_points() {
        let src = source8();
        assert!(!src.contains("coop_mat16x16"));
        assert!(src.contains("coop_mat8x8<f16, A>") && src.contains("coop_mat8x8<f32, C>"));
        let (module, _) = validated8(&src);
        let entries: Vec<&str> = module
            .entry_points
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        assert_eq!(
            entries,
            ["flash_coop_fwd", "flash_coop_bwd_dq", "flash_coop_bwd_dkdv"]
        );
    }

    #[test]
    fn the_8x8_kernels_validate_with_immediates() {
        let src = immediate_source(&source8());
        assert!(!src.contains("var<uniform>"));
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error (8x8):\n{}", e.emit_to_string(&src)),
        };
        assert_eq!(
            naga::valid::ImmediateSlots::size_for_module(&module),
            crate::engine::IMMEDIATE_BYTES
        );
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            capabilities() | naga::valid::Capabilities::IMMEDIATES,
        );
        if let Err(e) = validator.validate(&module) {
            panic!("WGSL validation error (8x8):\n{}", e.emit_to_string(&src));
        }
    }

    /// The 8x8 kernels run on Metal, whose threadgroup memory is 32,768
    /// bytes: the arrays of the module add up to no more than that.
    #[test]
    fn the_8x8_workgroup_memory_fits_metal() {
        let src = source8();
        let (module, _) = validated8(&src);
        let bytes: u32 = module
            .global_variables
            .iter()
            .filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup)
            .map(|(_, v)| module.types[v.ty].inner.size(module.to_ctx()))
            .sum();
        assert!(bytes <= 32_768, "{bytes} bytes of workgroup memory");
        // The tiles are f16 with row stride 72 and the exchange tile f32 with 68.
        assert_eq!(bytes, 23_552);
    }

    /// naga's Metal writer turns the 8x8 fragments into simdgroup matrices.
    /// Only on macOS, where wgpu's Metal back end enables `naga/msl-out`.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_8x8_kernels_become_simdgroup_matrix_code_on_metal() {
        let src = source8();
        let (module, info) = validated8(&src);
        let options = naga::back::msl::Options {
            lang_version: (2, 3),
            ..Default::default()
        };
        let (msl, _) = naga::back::msl::write_string(
            &module,
            &info,
            &options,
            &naga::back::msl::PipelineOptions::default(),
        )
        .unwrap_or_else(|e| panic!("MSL error: {e}"));
        assert!(msl.contains("simdgroup_half8x8"));
        assert!(msl.contains("simdgroup_float8x8"));
        assert!(msl.contains("simdgroup_multiply_accumulate"));
        assert!(msl.contains("simdgroup_load") && msl.contains("simdgroup_store"));
    }

    /// The workgroup arrays of every entry point fit the smallest limit the
    /// kernels target (an A10G's 49,152 bytes), at both row sizes.
    #[test]
    fn workgroup_memory_fits_an_a10g() {
        for rows in [64usize, 32] {
            let src = source(rows as u32);
            let mut bytes = 0usize;
            for (name, kind, elements, size) in [
                ("fc_ta", "f16", rows * 72, 2),
                ("fc_tb", "f16", 4608, 2),
                ("fc_tc", "f16", 4608, 2),
                ("fc_ss", "f32", rows * 68, 4),
                ("fc_pm", "f32", 128, 4),
                ("fc_zs", "f32", 256, 4),
                ("fc_sl", "f32", 64, 4),
                ("fc_sd", "f32", 64, 4),
            ] {
                assert!(
                    src.contains(&format!(
                        "var<workgroup> {name}: array<{kind}, {elements}>;"
                    )),
                    "{name} at {rows} rows"
                );
                assert_eq!(
                    elements * size % 16,
                    0,
                    "{name} is not a multiple of 16 bytes"
                );
                bytes += elements * size;
            }
            assert!(bytes <= 49_152, "{bytes} bytes at {rows} rows");
        }
    }

    #[test]
    fn the_rope_table_holds_cosines_then_sines_per_position() {
        let theta = 10_000.0_f32;
        let table = rope_table((theta, 3), None, 5);
        assert_eq!(table.len(), 5 * 64);
        for t in 0..5usize {
            let row = &table[t * 64..(t + 1) * 64];
            for d in 0..32usize {
                let angle = (3.0 + t as f64) * f64::from(theta).powf(-2.0 * d as f64 / 64.0);
                assert!(
                    (f64::from(row[d]) - angle.cos()).abs() < 2e-4,
                    "cos t={t} d={d}"
                );
                assert!(
                    (f64::from(row[32 + d]) - angle.sin()).abs() < 2e-4,
                    "sin t={t} d={d}"
                );
            }
        }
        // Position 0 is the identity.
        let first = rope_table((theta, 0), None, 1);
        assert!(first[..32].iter().all(|&c| c == 1.0));
        assert!(first[32..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn a_scaled_rope_table_uses_the_given_frequencies_not_theta() {
        // A table that no theta reproduces, so a kernel that ignores it fails.
        let freqs: Vec<f32> = (0..32).map(|d| 0.5 / (1.0 + d as f32)).collect();
        let table = rope_table((500_000.0, 7), Some(&freqs), 3);
        assert_eq!(table.len(), 3 * 64);
        for t in 0..3usize {
            let row = &table[t * 64..(t + 1) * 64];
            for d in 0..32usize {
                let angle = (7.0 + t as f64) * f64::from(freqs[d]);
                assert!(
                    (f64::from(row[d]) - angle.cos()).abs() < 2e-4,
                    "cos t={t} d={d}"
                );
                assert!(
                    (f64::from(row[32 + d]) - angle.sin()).abs() < 2e-4,
                    "sin t={t} d={d}"
                );
            }
        }
        // The same call without the table gives other angles.
        let plain = rope_table((500_000.0, 7), None, 3);
        assert!(plain.iter().zip(&table).any(|(a, b)| (a - b).abs() > 0.1));
    }
}
