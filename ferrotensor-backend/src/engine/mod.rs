//! The compute engine: compiles the WGSL kernels and dispatches them.

use crate::context::{Dispatch, ImmediateData};
use crate::kernel_timing::KernelLabel;
use crate::profile::GpuCounters;
use crate::{UnifiedTensor, WgpuContext};
use std::cell::OnceCell;
use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::Buffer;

mod adamw_fused;
mod attention;
mod attention_256;
mod coop;
mod decode_matvec;
mod decode_matvec_gen;
mod decode_matvec_nk;
mod decode_matvec_wide;
mod decode_split;
mod delta_rows;
mod draft_conv;
mod elementwise;
mod embedding_half;
mod flash_coop;
mod flash_coop_gen;
mod fused_decode;
mod kv_half;
mod linear_attn;
mod lora_group;
mod matmul;
mod matmul_fused;
mod matvec_q4_fast;
mod misc;
mod moe;
mod moe_late;
mod moe_route_gpu;
mod moe_rows;
mod multirow;
mod muon;
mod muse_layer;
mod norm;
mod paged;
mod q4_lanes;
mod q8;
mod quant;
mod qwen4_attention;
mod qwen4_index;
mod qwen4_step;
mod skinny;
mod small_m;
mod sram_loop;
mod top_logits;
mod training;

pub use adamw_fused::with_fused_adamw;
pub use attention::{AttentionOptions, RopeFreqs, RopeTableError};
pub(crate) use coop::{
    autotune_cache, autotune_requested, coop_check_failed, kept_many_groups, selfcheck,
};
pub use coop::{
    AutotuneReport, CoopConfig, CoopOverflowScope, CoopTile, AUTOTUNE_ENV,
    MIN_ROWS as COOP_MIN_ROWS,
};
pub use delta_rows::{StateRows, StateSpan};
pub use draft_conv::DraftConvArgs;
pub use elementwise::ExpGateError;
pub use flash_coop::{FLASH_COOP_ENV, FLASH_ROWS_ENV};
pub use fused_decode::QkvSplit;
pub use linear_attn::{DeltaDims, GateAct, LinearAttnError};
pub use lora_group::{LoraGrad, LoraMirror, LoraProj, LORA_GROUP_MAX, LORA_GROUP_MAX_RANK};
pub use matmul::{Epilogue, MatmulPath};
pub use matmul_fused::{FusedA, FusedOut, FusedSpec};
#[doc(hidden)]
pub use matvec_q4_fast::Q4FastConfig;
pub use moe::{
    moe_route, moe_route_skipping, ExpertEncoding, ExpertSlots, ExpertStore, MoeBlock, MoeRouting,
    PlacedExperts, ResolveSlots, RowBuffers, RowPicks,
};
pub use moe_late::{LateExpert, LateInputs, LATE_ENTRIES_MAX, LATE_PLACES_MAX};
pub use moe_route_gpu::{
    PendingRoutes, ResidentArgs, ResidentPicks, ResidentTable, RouteLog, RoutedBlock, TableChange,
    MAX_ROUTED_EXPERTS, RESIDENT_TOP_K_MAX,
};
pub use moe_rows::{RowBatch, RowEntry};
pub use muon::{MuonKernels, MuonLimitError};
pub use muse_layer::MuseRows;
pub use norm::LayerNormError;
pub use paged::{PagedHeads, PagedRowSpan, PagedRows, PagedSpan, PAGE};
pub use q4_lanes::{Q4LaneConfig, Q4LaneRows};
pub use qwen4_attention::{
    qwen4_rope_table, Qwen4AttnArgs, Qwen4AttnPath, Qwen4AttnShape, QWEN4_MAX_HEAD_DIM,
};
pub use qwen4_index::{qwen4_index_rope, Qwen4IndexArgs, Qwen4IndexShape};
pub use qwen4_step::{
    DeltaCore, DeltaList, HyperKeep, HyperMixOut, HyperPending, HyperWeights, DELTA_CORE_ROWS,
    HYPER_MIX_ROWS,
};
pub use skinny::SkinnyTile;
pub use small_m::{SmallMLaunch, SmallMTile};
pub use sram_loop::{LoopAct, LoopGrads, LoopSaved, LoopSpec, LoopWeights, SramLoopError};
pub use top_logits::{TopAsk, TopRow};
pub use training::{
    AdamParams, CopyRange, FlatLayout, FLAT_MAX_ELEMS, MASKED_CE_SKIP, SUM_SQUARES_CHUNK,
};

/// The full WGSL source compiled into the engine's shader module.
fn shader_source() -> String {
    let kernels_src = include_str!("../shaders/kernels.wgsl");
    // A Windows checkout with core.autocrlf has CRLF line ends, which the
    // multi-line patterns of half_b_matmul and q4_b_matmul would not match.
    let matmul_src = &include_str!("../shaders/matmul.wgsl").replace("\r\n", "\n");
    let flash_v2_src = include_str!("../shaders/flash_attention_v2.wgsl");
    let flash_v2_bw_src = include_str!("../shaders/flash_attention_v2_backward.wgsl");
    let matmul_h_src = half_b_matmul(matmul_src);
    let matmul_q4_src = q4_b_matmul(matmul_src);
    let matvec_src = &include_str!("../shaders/matvec.wgsl").replace("\r\n", "\n");
    let matvec_h_src = half_w_matvec(matvec_src);
    let matvec_q4_src = include_str!("../shaders/matvec_q4.wgsl");
    let thin_src = &include_str!("../shaders/matmul_thin.wgsl").replace("\r\n", "\n");
    let thin_h_src = half_w_thin_matmul(thin_src);
    let split_reduce_src = include_str!("../shaders/matmul_split_reduce.wgsl");
    let adamw_fused_src = include_str!("../shaders/adamw_fused_step.wgsl");
    format!(
        "{kernels_src}\n{matmul_src}\n{matmul_h_src}\n{matmul_q4_src}\n{matvec_src}\n{matvec_h_src}\n{matvec_q4_src}\n{thin_src}\n{thin_h_src}\n{split_reduce_src}\n{flash_v2_src}\n{flash_v2_bw_src}\n{adamw_fused_src}"
    )
}

/// Bytes of immediate data every module declares when kernel parameters go
/// through immediates: the largest parameters, the 20 words of
/// `FlashV2Params` and `FlashBwdParams`.
pub(crate) const IMMEDIATE_BYTES: u32 = 80;

/// `src` with every `var<uniform>` kernel parameter turned into a
/// `var<immediate>`. naga sizes a module's immediate data by its first
/// immediate variable, so an unused one of [`IMMEDIATE_BYTES`] comes first;
/// each entry point still reads only its own parameters, from offset 0.
fn immediate_params(src: &str) -> String {
    const UNIFORM: &str = "var<uniform>";
    let mut out = String::with_capacity(src.len() + 64);
    out.push_str("var<immediate> ft_immediate_size: array<vec4<u32>, 5>;\n");
    for line in src.lines() {
        // Every parameter is declared on one line as
        // `@group(0) @binding(N) var<uniform> name: type;`.
        match line.find(UNIFORM) {
            Some(at) => {
                out.push_str("var<immediate>");
                out.push_str(&line[at + UNIFORM.len()..]);
            }
            None => out.push_str(line),
        }
        out.push('\n');
    }
    out
}

/// `matvec_h`: the matrix-vector kernel with `w` stored as f16 pairs packed
/// into `u32` words, generated from matvec.wgsl like [`half_b_matmul`]. With
/// an even column count a column pair is one word, read once.
fn half_w_matvec(src: &str) -> String {
    const W_DECL: &str = "var<storage, read> mv_w: array<f32>;";
    const W_LOAD: &str = "    if (n + 1u < cols) { return vec2<f32>(mv_w[i], mv_w[i + 1u]); }\n    return vec2<f32>(mv_w[i], 0.0);";
    assert!(
        src.contains(W_DECL) && src.contains(W_LOAD),
        "matvec.wgsl changed"
    );
    src.replace(
        W_LOAD,
        "    if ((cols & 1u) == 0u) { return unpack2x16float(mv_w[i >> 1u]); }\n    let lo = unpack2x16float(mv_w[i >> 1u])[i & 1u];\n    if (n + 1u >= cols) { return vec2<f32>(lo, 0.0); }\n    return vec2<f32>(lo, unpack2x16float(mv_w[(i + 1u) >> 1u])[(i + 1u) & 1u]);",
    )
    .replace(W_DECL, "var<storage, read> mv_w: array<u32>;")
    .replace("fn matvec(", "fn matvec_h(")
    .replace("mv_", "mvh_")
    .replace("MV_", "MVH_")
}

/// `matmul_thin_h`: the thin matmul with its wide operand `w` stored as f16
/// pairs packed into `u32` words, generated from matmul_thin.wgsl like
/// [`half_b_matmul`]. A pair that starts on an even element is one word,
/// read once.
fn half_w_thin_matmul(src: &str) -> String {
    const W_DECL: &str = "var<storage, read> mt_w: array<f32>;";
    const W_LOAD: &str = "    if (both) { return vec2<f32>(mt_w[i], mt_w[i + 1u]); }\n    return vec2<f32>(mt_w[i], 0.0);";
    assert!(
        src.contains(W_DECL) && src.contains(W_LOAD),
        "matmul_thin.wgsl changed"
    );
    src.replace(
        W_LOAD,
        "    let word = unpack2x16float(mt_w[i >> 1u]);\n    if ((i & 1u) == 0u) { return select(vec2<f32>(word.x, 0.0), word, both); }\n    if (!both) { return vec2<f32>(word.y, 0.0); }\n    return vec2<f32>(word.y, unpack2x16float(mt_w[(i >> 1u) + 1u]).x);",
    )
    .replace(W_DECL, "var<storage, read> mt_w: array<u32>;")
    .replace("fn matmul_thin(", "fn matmul_thin_h(")
    .replace("mt_", "mth_")
    .replace("MT_", "MTH_")
}

/// `matmul_blocked_h`: the matmul kernel with `b` stored as f16 pairs packed
/// into `u32` words (element `i` in the low half of word `i / 2` when `i` is
/// even, the high half when odd). Generated from matmul.wgsl so the two
/// kernels cannot drift apart; only the `b` binding and its loader differ.
fn half_b_matmul(src: &str) -> String {
    const B_DECL: &str = "var<storage, read> mmb_b: array<f32>;";
    const B_LOAD: &str =
        "    if (mode == 1u) { return mmb_b[gn * k + gk]; }\n    return mmb_b[gk * n + gn];";
    assert!(
        src.contains(B_DECL) && src.contains(B_LOAD),
        "matmul.wgsl changed"
    );
    src.replace(
        B_LOAD,
        "    var i = gk * n + gn;\n    if (mode == 1u) { i = gn * k + gk; }\n    return unpack2x16float(mmb_b[i >> 1u])[i & 1u];",
    )
    .replace(B_DECL, "var<storage, read> mmb_b: array<u32>;")
    .replace("matmul_blocked", "matmul_blocked_h")
    .replace("mmb_", "mmh_")
    .replace("MMB_", "MMH_")
}

/// `matmul_blocked_q4`: the matmul kernel with `b` in the 4-bit format of
/// [`crate::q4`] (codes then per-group scale/min words in one `u32`
/// buffer; logical `b[K, N]` stored in `[N, K]` order). Generated from
/// matmul.wgsl like [`half_b_matmul`]; only the `b` binding, its loader and
/// the mode whose `b` runs along k differ. The storage index is
/// `gn * k + gk` in mode 0 and `gk * n + gn` in mode 1 (the reverse of the
/// f16 kernel, because of the `[N, K]` order), so mode 0 is the one staged
/// along k.
/// The params' last word carries the layout in its low 8 bits and log2 of
/// the group size `G` above them; the scale words start after the codes, at
/// `ceil(k * n / G) * G / 8`.
fn q4_b_matmul(src: &str) -> String {
    const B_DECL: &str = "var<storage, read> mmb_b: array<f32>;";
    const B_LOAD: &str =
        "    if (mode == 1u) { return mmb_b[gn * k + gk]; }\n    return mmb_b[gk * n + gn];";
    const MODE: &str = "    let mode = mmb_params[0].w;";
    const K_INNER: &str = "fn mmb_b_k_inner(mode: u32) -> bool { return mode == 1u; }";
    assert!(
        src.contains(B_DECL) && src.contains(B_LOAD) && src.contains(MODE) && src.contains(K_INNER),
        "matmul.wgsl changed"
    );
    src.replace(
        B_LOAD,
        "    var j = gn * k + gk;\n    if (mode == 1u) { j = gk * n + gn; }\n    let lg = mmb_params[0].w >> 8u;\n    let q = (mmb_b[j >> 3u] >> ((j & 7u) * 4u)) & 15u;\n    let groups = (k * n + (1u << lg) - 1u) >> lg;\n    let sm = unpack2x16float(mmb_b[(groups << (lg - 3u)) + (j >> lg)]);\n    return f32(q) * sm.x + sm.y;",
    )
    .replace(MODE, "    let mode = mmb_params[0].w & 255u;")
    .replace(
        K_INNER,
        "fn mmb_b_k_inner(mode: u32) -> bool { return mode == 0u; }",
    )
    .replace(B_DECL, "var<storage, read> mmb_b: array<u32>;")
    .replace("matmul_blocked", "matmul_blocked_q4")
    .replace("mmb_", "mmq_")
    .replace("MMB_", "MMQ_")
}

/// Entry points of kernels.wgsl that call `arrayLength`, so they must be
/// bound to exactly their tensors' bytes (see [`needs_exact_size`]). A test
/// checks this list against the shader source.
const EXACT_SIZE_ENTRIES: [&str; 33] = [
    "rope",
    "rope_out",
    "silu",
    "add",
    "mul",
    "dequantize",
    "top_k",
    "add_backward",
    "mul_backward",
    "silu_backward_real",
    "gelu_tanh",
    "gelu_tanh_backward",
    "gelu_erf",
    "gelu_erf_backward",
    "sigmoid",
    "softplus",
    "exp_gate",
    "sgd_update",
    "adamw_update",
    "sub",
    "sub_backward",
    "mse_loss",
    "mse_loss_backward",
    "relu",
    "relu_backward",
    "affine_dequantize",
    "gradient_norm_squared",
    "silu_gate_fused",
    "silu_gate_backward",
    "gradient_accumulate",
    "gradient_scale",
    "embedding_gather",
    "embedding_scatter",
];

/// Whether the kernel at `entry_point` reads the length of a buffer with
/// `arrayLength`. Only kernels.wgsl does, so every other kernel takes its
/// sizes from its parameters and may be bound to the whole of a pooled
/// buffer.
fn needs_exact_size(entry_point: &str) -> bool {
    EXACT_SIZE_ENTRIES.contains(&entry_point)
}

/// A compiled compute pipeline together with its bind group layout.
///
/// The layout is derived from the shader (`layout: None`), so it always
/// matches the bindings the entry point actually uses.
struct Kernel {
    /// Shared with the dispatches waiting to be encoded.
    pipeline: Arc<wgpu::ComputePipeline>,
    layout: wgpu::BindGroupLayout,
    entry_point: &'static str,
    exact_sizes: bool,
}

impl Kernel {
    /// Builds the pipeline for `entry_point` of `module`, zeroing workgroup
    /// memory as `ctx`'s shader checks ask.
    fn new(ctx: &WgpuContext, module: &wgpu::ShaderModule, entry_point: &'static str) -> Self {
        let pipeline = Arc::new(ctx.device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module,
                entry_point: Some(entry_point),
                compilation_options: ctx.shader_checks().compilation_options(),
                cache: None,
            },
        ));
        let layout = pipeline.get_bind_group_layout(0);
        Self {
            pipeline,
            layout,
            entry_point,
            exact_sizes: needs_exact_size(entry_point),
        }
    }
}

/// One entry point of the core shader module, compiled on its first dispatch.
struct LazyKernel {
    entry_point: &'static str,
    cell: OnceLock<Kernel>,
}

impl LazyKernel {
    const fn new(entry_point: &'static str) -> Self {
        Self {
            entry_point,
            cell: OnceLock::new(),
        }
    }

    fn get(&self, ctx: &WgpuContext, module: &wgpu::ShaderModule) -> &Kernel {
        self.cell
            .get_or_init(|| Kernel::new(ctx, module, self.entry_point))
    }

    /// Compiles the kernel now if no dispatch has. A refusal comes back as the
    /// error instead of reaching the device's handler, which panics, and the
    /// refused pipeline is not kept.
    fn compile(&self, ctx: &WgpuContext, module: &wgpu::ShaderModule) -> Result<(), String> {
        if self.cell.get().is_none() {
            let kernel = ctx.catch_errors(|| Kernel::new(ctx, module, self.entry_point))?;
            // A dispatch on another thread may have compiled it meanwhile.
            self.cell.get_or_init(|| kernel);
        }
        Ok(())
    }
}

/// Lists the engine's core kernels. The pattern names every field and has no
/// `..`, so a new field does not compile until it is put on one side.
macro_rules! core_kernels {
    ($engine:expr; kernels: $($kernel:ident)*; other: $($other:ident)*) => {{
        let ComputeEngine { $($kernel,)* $($other: _,)* } = $engine;
        vec![$($kernel),*]
    }};
}

impl ComputeEngine {
    /// Every kernel of the core module.
    fn core_kernels(&self) -> Vec<&LazyKernel> {
        core_kernels!(self;
            kernels:
                matmul matmul_h matmul_q4 matmul_thin matmul_thin_h matvec matvec_h matvec_q4
                rope rope_out emb_gather emb_scatter pack_cols rms_norm add_rms_norm rms_norm_bw
                rms_norm_bw_weight layer_norm layer_norm_bw layer_norm_bw_affine gelu_tanh
                gelu_tanh_bw gelu_erf gelu_erf_bw sigmoid softplus l2_norm exp_gate silu softmax
                add mul sub add_bw sub_bw mul_bw silu_bw sgd adamw mse_loss mse_loss_bw relu
                relu_bw softmax_bw dequant top_k argmax_rows affine_dequant conv1d conv1d_bw
                ce_loss ce_loss_bw grad_norm silu_gate silu_gate_bw rms_residual grad_accum
                grad_scale masked_ce sum_squares flash_attn_v2 flash_attn_decode
                flash_attn_v2_bw_dq flash_attn_v2_bw_dkdv flash_group_sum split_reduce adamw_fused;
            other:
                module small_m small_m_max_bytes small_m_max_threads split_target
                transposed_a_skips_thin small_m_skips decode_matvec q4_fast decode_wide
                decode_mode decode_mode_f16 decode_metal many_groups multirow multirow_mode decode_nk
                decode_split flash_attn_256 kv_half embedding_half linear_attn qwen4_step
                q4_lanes q8 fused_decode muse_layer paged top_logits draft_conv delta_rows moe_picks qwen4_attn qwen4_idx
                moe moe_late moe_route coop skinny fused_ref lora_group sram_loop immediates
                stub_read stub_rw_a stub_rw_b fused_adamw_exact
        )
    }

    /// Compiles every kernel of the core module now, as its first dispatch
    /// would, and returns the entry points the device refuses, each with why.
    /// A dispatch of one of those ends the process.
    pub(crate) fn compile_core_kernels(&self, ctx: &WgpuContext) -> Vec<(&'static str, String)> {
        self.core_kernels()
            .into_iter()
            .filter_map(|kernel| {
                let why = kernel.compile(ctx, &self.module).err()?;
                Some((kernel.entry_point, why))
            })
            .collect()
    }
}

/// Either an already-compiled [`Kernel`] or a [`LazyKernel`] compiled from the
/// engine's core shader module on first use.
trait KernelSource {
    fn resolve<'a>(&'a self, ctx: &WgpuContext, module: &wgpu::ShaderModule) -> &'a Kernel;
}

impl KernelSource for Kernel {
    fn resolve<'a>(&'a self, _ctx: &WgpuContext, _module: &wgpu::ShaderModule) -> &'a Kernel {
        self
    }
}

impl KernelSource for LazyKernel {
    fn resolve<'a>(&'a self, ctx: &WgpuContext, module: &wgpu::ShaderModule) -> &'a Kernel {
        self.get(ctx, module)
    }
}

impl KernelSource for Arc<Kernel> {
    fn resolve<'a>(&'a self, _ctx: &WgpuContext, _module: &wgpu::ShaderModule) -> &'a Kernel {
        self.as_ref()
    }
}

/// Builds one `wgpu::BindGroupEntry` from a binding index, buffer and bound
/// byte length (0 binds the whole buffer).
fn bind_group_entry<'a>(
    (binding, buffer, size): (u32, &'a Buffer, u64),
) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: match wgpu::BufferSize::new(size) {
            Some(size) => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: 0,
                size: Some(size),
            }),
            None => buffer.as_entire_binding(),
        },
    }
}

/// Workgroup grid for `groups` 1-D workgroups. Grids wider than 65535 (the
/// per-dimension limit) spill into y; the kernels rebuild a linear index.
fn grid(groups: u32) -> (u32, u32, u32) {
    const MAX: u32 = 65535;
    if groups <= MAX {
        (groups, 1, 1)
    } else {
        (MAX, groups.div_ceil(MAX), 1)
    }
}

/// Grid of 64-wide workgroups covering `n` elements.
fn groups64(n: usize) -> (u32, u32, u32) {
    grid((n as u32).div_ceil(64))
}

/// Checks that a storage buffer of `bytes` fits in one binding of `ctx`.
pub(super) fn check_storage_binding_bytes(
    ctx: &WgpuContext,
    what: &str,
    bytes: u64,
) -> Result<(), String> {
    let limit = ComputeEngine::storage_binding_limit(ctx);
    if bytes > limit {
        return Err(format!(
            "{what} takes {bytes} bytes, above the {limit} of one storage binding"
        ));
    }
    Ok(())
}

/// Checks that `tensor`'s backing buffer fits in one storage binding of `ctx`.
pub(super) fn check_tensor_binding(
    ctx: &WgpuContext,
    what: &str,
    tensor: &UnifiedTensor,
) -> Result<(), String> {
    check_storage_binding_bytes(ctx, what, tensor.buffer().size())
}

impl ComputeEngine {
    /// Largest single storage binding supported by `ctx` (in bytes), capped to
    /// `u32::MAX` for WGSL `u32` indexing.
    #[must_use]
    pub fn storage_binding_limit(ctx: &WgpuContext) -> u64 {
        let limits = ctx.device.limits();
        limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            .min(u64::from(u32::MAX))
    }
}

/// Checked product of `shape` dimensions.
pub(in crate::engine) fn checked_product(name: &str, shape: &[usize]) -> Result<usize, String> {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| format!("{name} size overflows"))
}

/// Refuses a tensor `t` that is not `want` `f32` values.
pub(in crate::engine) fn holds(name: &str, t: &UnifiedTensor, want: usize) -> Result<(), String> {
    let got = checked_product(name, &t.shape)?;
    if t.dtype != crate::DType::FP32 || got != want {
        return Err(format!(
            "{name} must be {want} f32 values, got {got} {:?}",
            t.dtype
        ));
    }
    Ok(())
}

/// Converts a host dimension/count to `u32`.
pub(in crate::engine) fn to_u32(n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"))
}

/// Refuses a compute dispatch grid whose dimension exceeds the device limit `max_wg`.
pub(in crate::engine) fn check_workgroups(
    (x, y, z): (u32, u32, u32),
    max_wg: u32,
) -> Result<(u32, u32, u32), String> {
    if x > max_wg || y > max_wg || z > max_wg {
        return Err(format!(
            "dispatch grid ({x}, {y}, {z}) exceeds device limit of {max_wg} workgroups per dimension"
        ));
    }
    Ok((x, y, z))
}

/// A kernel's parameters: the bytes of its `var<uniform>` (a `var<immediate>`
/// when the context uses immediates), and the uniform buffer holding them
/// when it does not.
struct Params {
    data: ImmediateData,
    buffer: OnceCell<Buffer>,
}

impl Params {
    /// The uniform buffer holding the parameters, made on first use.
    fn buffer(&self, ctx: &WgpuContext) -> &Buffer {
        let bytes = self.data.as_slice();
        self.buffer.get_or_init(|| uniform_buffer(ctx, bytes))
    }
}

/// The parameters `bytes` for one or more dispatches on `ctx`. Without
/// immediates they are put in a uniform buffer at once.
fn uniform(ctx: &WgpuContext, bytes: &[u8]) -> Params {
    let params = Params {
        data: ImmediateData::from_slice(bytes),
        buffer: OnceCell::new(),
    };
    if !ctx.uses_immediates() {
        params.buffer(ctx);
    }
    params
}

/// What a dispatch binds: a tensor's buffer, a buffer made for this call
/// alone, or the kernel's parameters.
enum ArgRef<'a> {
    Buffer(&'a Buffer),
    Scratch(&'a Buffer),
    Params(&'a Params),
}

/// A buffer made for one call and dropped after it. A dispatch that binds
/// one does not cache its bind group, which could never be used again.
struct Scratch(Buffer);

impl Arg for Scratch {
    fn arg(&self) -> ArgRef<'_> {
        ArgRef::Scratch(&self.0)
    }
}

/// A value [`ComputeEngine::run`] can bind, so a buffer and the kernel's
/// parameters share one entry list.
trait Arg {
    fn arg(&self) -> ArgRef<'_>;
}

impl Arg for Buffer {
    fn arg(&self) -> ArgRef<'_> {
        ArgRef::Buffer(self)
    }
}

impl Arg for Params {
    fn arg(&self) -> ArgRef<'_> {
        ArgRef::Params(self)
    }
}

/// Creates a uniform buffer holding `bytes`. Callers drop it once the
/// dispatch is recorded, so it is counted as awaiting GPU from the start.
fn uniform_buffer(ctx: &WgpuContext, bytes: &[u8]) -> Buffer {
    ctx.memory().count_dispatch_buffer(bytes.len() as u64);
    ctx.counters.uniform_buffers.fetch_add(1, Relaxed);
    ctx.counters
        .uniform_bytes
        .fetch_add(bytes.len() as u64, Relaxed);
    let size = crate::memory::wgpu_buffer_size(bytes.len() as u64);
    ctx.upload_buffer("Uniform", bytes, size, wgpu::BufferUsages::UNIFORM)
}

/// Compiled WGSL kernels and the methods that dispatch them.
///
/// Every method records its work into the context's pending command encoder
/// (see [`WgpuContext`]) and returns without waiting; reading a result (e.g.
/// with [`UnifiedTensor::to_vec`](crate::UnifiedTensor::to_vec)) submits it
/// and waits for the GPU.
/// Tensors are dense, row-major `f32` unless stated otherwise.
pub struct ComputeEngine {
    /// The parsed core WGSL module from which lazy core pipelines compile on first use.
    module: wgpu::ShaderModule,
    matmul: LazyKernel,
    matmul_h: LazyKernel,
    matmul_q4: LazyKernel,
    matmul_thin: LazyKernel,
    matmul_thin_h: LazyKernel,
    matvec: LazyKernel,
    matvec_h: LazyKernel,
    matvec_q4: LazyKernel,
    rope: LazyKernel,
    rope_out: LazyKernel,
    emb_gather: LazyKernel,
    emb_scatter: LazyKernel,
    pack_cols: LazyKernel,
    rms_norm: LazyKernel,
    add_rms_norm: LazyKernel,
    rms_norm_bw: LazyKernel,
    rms_norm_bw_weight: LazyKernel,
    layer_norm: LazyKernel,
    layer_norm_bw: LazyKernel,
    layer_norm_bw_affine: LazyKernel,
    gelu_tanh: LazyKernel,
    gelu_tanh_bw: LazyKernel,
    gelu_erf: LazyKernel,
    gelu_erf_bw: LazyKernel,
    sigmoid: LazyKernel,
    softplus: LazyKernel,
    l2_norm: LazyKernel,
    exp_gate: LazyKernel,
    silu: LazyKernel,
    softmax: LazyKernel,
    add: LazyKernel,
    mul: LazyKernel,
    sub: LazyKernel,
    add_bw: LazyKernel,
    sub_bw: LazyKernel,
    mul_bw: LazyKernel,
    silu_bw: LazyKernel,
    sgd: LazyKernel,
    adamw: LazyKernel,
    adamw_fused: LazyKernel,
    /// Whether that kernel gives the bits of the two dispatches it replaces,
    /// measured on the first call that asks.
    fused_adamw_exact: OnceLock<bool>,
    mse_loss: LazyKernel,
    mse_loss_bw: LazyKernel,
    relu: LazyKernel,
    relu_bw: LazyKernel,
    softmax_bw: LazyKernel,
    dequant: LazyKernel,
    top_k: LazyKernel,
    argmax_rows: LazyKernel,
    affine_dequant: LazyKernel,
    conv1d: LazyKernel,
    conv1d_bw: LazyKernel,
    ce_loss: LazyKernel,
    ce_loss_bw: LazyKernel,
    grad_norm: LazyKernel,
    silu_gate: LazyKernel,
    silu_gate_bw: LazyKernel,
    rms_residual: LazyKernel,
    grad_accum: LazyKernel,
    grad_scale: LazyKernel,
    masked_ce: LazyKernel,
    sum_squares: LazyKernel,
    flash_attn_v2: LazyKernel,
    flash_attn_decode: LazyKernel,
    flash_attn_v2_bw_dq: LazyKernel,
    flash_attn_v2_bw_dkdv: LazyKernel,
    flash_group_sum: LazyKernel,
    split_reduce: LazyKernel,
    /// Small-M matmul kernels, compiled the first time a tile and layout run.
    small_m: Mutex<HashMap<small_m::SmallMKey, Arc<Kernel>>>,
    /// The device's workgroup memory in bytes, which bounds the small-M tiles.
    small_m_max_bytes: u32,
    /// The most threads a workgroup of this device can have.
    small_m_max_threads: u32,
    /// Workgroups a small-M matmul's K split aims for on this device.
    split_target: u32,
    /// Whether `a^T @ b` products skip the thin kernel for the 64x64-tile kernel.
    transposed_a_skips_thin: bool,
    /// Whether f16 and f32 products of 16 to 256 rows skip the small-M kernel
    /// for the 64x64-tile kernel.
    small_m_skips: bool,
    /// The decode matvec kernels, compiled the first time a variant runs.
    decode_matvec: decode_matvec::DecodeMatvec,
    /// The 4-bit matvec kernels for groups of 64, compiled the first time a variant runs.
    q4_fast: matvec_q4_fast::Q4Fast,
    /// The wide decode matvec kernels, compiled the first time a variant runs;
    /// `None` inside is a variant this device refused.
    decode_wide: decode_matvec_wide::DecodeWide,
    /// The decode matvec kernel `Auto` runs for f32 weights, read once from
    /// `FERROTENSOR_DECODE_MATVEC` when the engine is built.
    decode_mode: decode_matvec_wide::DecodeMode,
    /// The decode matvec kernel `Auto` runs for `M=1` f16 weights: from env
    /// override when set, else from cached hardware calibration when present.
    decode_mode_f16: decode_matvec_wide::DecodeMode,
    /// Whether the wide decode matvec takes the Metal tile ([`decode_matvec_wide::metal_tile`]).
    decode_metal: bool,
    /// See [`needs_many_groups`](Self::needs_many_groups); set before the first product.
    many_groups: std::sync::atomic::AtomicBool,
    /// The multi-row matvec kernels for 2 to 16 rows, compiled the first time
    /// a variant runs; `None` inside is a variant this device refused.
    multirow: multirow::MultiRow,
    /// Whether `Auto` runs them, read once from `FERROTENSOR_MULTIROW` when
    /// the engine is built.
    multirow_mode: multirow::MultirowMode,
    /// The decode kernels for a weight stored `[N, K]`, reached only by a
    /// forced path; compiled the first time each runs.
    decode_nk: decode_matvec_nk::DecodeNk,
    /// The split decode attention kernels, compiled the first time a decode
    /// call of a shape routes to them.
    decode_split: decode_split::SplitCache,
    /// Flash attention pipelines for `head_dim` in `129..=256`; the module is
    /// made on the first dispatch with `head_dim > 128`.
    flash_attn_256: OnceLock<attention_256::FlashAttn256Kernels>,
    /// The kernels that write and widen an f16 key-value cache, compiled the
    /// first time one is needed; `None` inside when the device refused them.
    kv_half: std::sync::OnceLock<Option<kv_half::KvHalfKernels>>,
    /// The lookup kernel for an f16 embedding table, compiled the first time
    /// one is needed; `None` inside when the device refused it.
    embedding_half: std::sync::OnceLock<Option<embedding_half::EmbeddingHalfKernel>>,
    /// The Gated DeltaNet, hyper-connection and n-gram kernels, compiled the
    /// first time one is needed; the error is why the device refused them.
    linear_attn: std::sync::OnceLock<Result<linear_attn::LinearAttnKernels, String>>,
    /// The fused kernels of a Qwen4 step.
    qwen4_step: qwen4_step::Qwen4StepKernels,
    /// The 4-bit kernels for the rows of a pass on an Apple GPU, compiled the
    /// first time a size runs.
    q4_lanes: q4_lanes::Q4Lanes,
    /// The 8-bit weight kernels, compiled the first time a product runs.
    q8: q8::Q8Kernels,
    /// The kernels that split the output of the fused decode projections,
    /// compiled the first time one is needed; `None` inside when the device
    /// refused them.
    fused_decode: std::sync::OnceLock<Option<fused_decode::FusedDecodeKernels>>,
    /// The kernels between the products of a Muse Glimmer layer, compiled the first time
    /// one is needed, or why the device refused them.
    muse_layer: std::sync::OnceLock<Result<muse_layer::MuseLayerKernels, String>>,
    /// The kernels of a key-value cache in pages.
    paged: paged::PagedKernels,
    /// The kernels that pick the best logits of a row; `None` inside when the device
    /// refused them.
    top_logits: std::sync::OnceLock<Option<top_logits::TopLogitsKernels>>,
    /// The convolution of a draft head, or why the device refused it.
    draft_conv: std::sync::OnceLock<Result<Kernel, String>>,
    /// The kernels of a Gated DeltaNet layer for the rows of many sequences.
    delta_rows: delta_rows::DeltaRowPool,
    /// The kernels that choose the experts of many rows on the device.
    moe_picks: moe::PickCell,
    /// The Qwen4 full-attention kernels, compiled the first time a layer runs;
    /// `None` inside when the device refused them.
    qwen4_attn: qwen4_attention::Qwen4AttnCell,
    /// The Qwen4 indexer kernels, compiled the first time a layer selects;
    /// `None` inside when the device refused them.
    qwen4_idx: qwen4_index::Qwen4IndexCell,
    /// The MoE expert kernels, compiled the first time a block runs; `None`
    /// inside when the device refused them.
    moe: moe::MoeCell,
    /// The kernels of experts that arrive after their layer ran.
    moe_late: moe_late::LateKernels,
    /// The resident routing kernel, compiled the first time a layer routes on
    /// the GPU; `None` inside when the device refused it.
    moe_route: moe_route_gpu::RouteCell,
    /// Cooperative-matrix matmul kernels, when the device has them.
    coop: Option<coop::Coop>,
    /// Skinny matmul kernels, compiled the first time a tile and layout run.
    skinny: Mutex<HashMap<skinny::SkinnyKey, Arc<Kernel>>>,
    /// The reference kernels of the fused products, compiled the first time they run.
    fused_ref: matmul_fused::ReferenceKernels,
    /// Grouped LoRA kernels, compiled the first time a kernel, group size and
    /// rank run.
    lora_group: Mutex<HashMap<lora_group::Key, Arc<Kernel>>>,
    /// Persistent loop kernels, compiled the first time a shape runs.
    sram_loop: sram_loop::Cache,
    /// Whether the kernels read their parameters from immediates.
    immediates: bool,
    /// Reusable 16-byte storage stubs bound where a kernel declares an optional
    /// buffer that is unused by the current dispatch. Distinct read-write stubs
    /// keep dispatches free of writable aliasing and preserve bind-group cacheability.
    /// Made with the engine, so that no step needs memory for them on a full GPU.
    stub_read: OnceLock<Buffer>,
    stub_rw_a: OnceLock<Buffer>,
    stub_rw_b: OnceLock<Buffer>,
}

impl ComputeEngine {
    fn stub_buffer<'a>(
        slot: &'a OnceLock<Buffer>,
        ctx: &WgpuContext,
        label: &'static str,
    ) -> &'a Buffer {
        slot.get_or_init(|| ctx.upload_buffer(label, &[0u8; 16], 16, wgpu::BufferUsages::STORAGE))
    }

    /// Reusable 16-byte read-only storage stub for optional inputs (RoPE table,
    /// attention mask, sparse index list).
    fn stub_read(&self, ctx: &WgpuContext) -> &Buffer {
        Self::stub_buffer(&self.stub_read, ctx, "Stub Read Storage")
    }

    /// Reusable 16-byte storage stub for the first unused read-write output.
    fn stub_rw_a(&self, ctx: &WgpuContext) -> &Buffer {
        Self::stub_buffer(&self.stub_rw_a, ctx, "Stub RW Storage A")
    }

    /// Reusable 16-byte storage stub for a second unused read-write output in
    /// the same dispatch as [`stub_rw_a`](Self::stub_rw_a).
    fn stub_rw_b(&self, ctx: &WgpuContext) -> &Buffer {
        Self::stub_buffer(&self.stub_rw_b, ctx, "Stub RW Storage B")
    }

    /// The 16-byte buffer for the table binding of an unscaled rotation.
    fn rope_stub(&self, ctx: &WgpuContext) -> &Buffer {
        self.stub_read(ctx)
    }

    /// Creates a compute engine for `ctx`'s device, reading its parameters from
    /// immediates when [`WgpuContext::uses_immediates`] says so. Core kernels
    /// compile lazily on first dispatch from one shared shader module. On a
    /// device that runs the cooperative-matrix kernels by default, the first
    /// engine for an adapter and driver also checks them against the scalar
    /// kernels (see [`coop_check`](Self::coop_check)).
    pub fn new(ctx: &WgpuContext) -> Self {
        let engine = Self::build(ctx);
        engine.coop_first_use_check(ctx);
        engine
    }

    /// Creates a compute engine for `ctx`'s device without loading any
    /// cached hardware calibration, for running calibration probes cleanly.
    #[must_use]
    pub fn new_uncalibrated(ctx: &WgpuContext) -> Self {
        let engine = Self::build_with_calibration(ctx, false);
        engine.coop_first_use_check(ctx);
        engine
    }

    /// The engine with its shader module validated, its pipelines deferred
    /// until first use and no check run.
    pub(crate) fn build(ctx: &WgpuContext) -> Self {
        Self::build_with_calibration(ctx, true)
    }

    fn build_with_calibration(ctx: &WgpuContext, use_calibration: bool) -> Self {
        let immediates = ctx.uses_immediates();
        let combined_src = if immediates {
            immediate_params(&shader_source())
        } else {
            shader_source()
        };
        let module = ctx
            .shader_checks()
            .module(&ctx.device, "Kernels", combined_src);
        let profile = ctx.profile();
        let calibration = if use_calibration {
            crate::calibrate::load_default_calibration_cache(ctx)
        } else {
            None
        };

        let engine = Self {
            module,
            matmul: LazyKernel::new("matmul_blocked"),
            matmul_h: LazyKernel::new("matmul_blocked_h"),
            matmul_q4: LazyKernel::new("matmul_blocked_q4"),
            matmul_thin: LazyKernel::new("matmul_thin"),
            matmul_thin_h: LazyKernel::new("matmul_thin_h"),
            matvec: LazyKernel::new("matvec"),
            matvec_h: LazyKernel::new("matvec_h"),
            matvec_q4: LazyKernel::new("matvec_q4"),
            rope: LazyKernel::new("rope"),
            rope_out: LazyKernel::new("rope_out"),
            emb_gather: LazyKernel::new("embedding_gather"),
            emb_scatter: LazyKernel::new("embedding_scatter"),
            pack_cols: LazyKernel::new("pack_columns"),
            rms_norm: LazyKernel::new("rms_norm"),
            add_rms_norm: LazyKernel::new("add_rms_norm"),
            rms_norm_bw: LazyKernel::new("rms_norm_backward"),
            rms_norm_bw_weight: LazyKernel::new("rms_norm_backward_weight"),
            layer_norm: LazyKernel::new("layer_norm"),
            layer_norm_bw: LazyKernel::new("layer_norm_backward"),
            layer_norm_bw_affine: LazyKernel::new("layer_norm_backward_affine"),
            gelu_tanh: LazyKernel::new("gelu_tanh"),
            gelu_tanh_bw: LazyKernel::new("gelu_tanh_backward"),
            gelu_erf: LazyKernel::new("gelu_erf"),
            gelu_erf_bw: LazyKernel::new("gelu_erf_backward"),
            sigmoid: LazyKernel::new("sigmoid"),
            softplus: LazyKernel::new("softplus"),
            l2_norm: LazyKernel::new("l2_norm"),
            exp_gate: LazyKernel::new("exp_gate"),
            silu: LazyKernel::new("silu"),
            softmax: LazyKernel::new("softmax"),
            add: LazyKernel::new("add"),
            mul: LazyKernel::new("mul"),
            sub: LazyKernel::new("sub"),
            add_bw: LazyKernel::new("add_backward"),
            sub_bw: LazyKernel::new("sub_backward"),
            mul_bw: LazyKernel::new("mul_backward"),
            silu_bw: LazyKernel::new("silu_backward_real"),
            sgd: LazyKernel::new("sgd_update"),
            adamw: LazyKernel::new("adamw_update"),
            adamw_fused: LazyKernel::new("adamw_fused_step"),
            fused_adamw_exact: OnceLock::new(),
            mse_loss: LazyKernel::new("mse_loss"),
            mse_loss_bw: LazyKernel::new("mse_loss_backward"),
            relu: LazyKernel::new("relu"),
            relu_bw: LazyKernel::new("relu_backward"),
            softmax_bw: LazyKernel::new("softmax_backward"),
            dequant: LazyKernel::new("dequantize"),
            top_k: LazyKernel::new("top_k"),
            argmax_rows: LazyKernel::new("argmax_rows"),
            affine_dequant: LazyKernel::new("affine_dequantize"),
            conv1d: LazyKernel::new("conv1d"),
            conv1d_bw: LazyKernel::new("conv1d_backward"),
            ce_loss: LazyKernel::new("cross_entropy_loss"),
            ce_loss_bw: LazyKernel::new("cross_entropy_backward"),
            grad_norm: LazyKernel::new("gradient_norm_squared"),
            silu_gate: LazyKernel::new("silu_gate_fused"),
            silu_gate_bw: LazyKernel::new("silu_gate_backward"),
            rms_residual: LazyKernel::new("rms_norm_residual"),
            grad_accum: LazyKernel::new("gradient_accumulate"),
            grad_scale: LazyKernel::new("gradient_scale"),
            masked_ce: LazyKernel::new("masked_cross_entropy"),
            sum_squares: LazyKernel::new("sum_squares_partial"),
            flash_attn_v2: LazyKernel::new("flash_attention_v2_metal"),
            flash_attn_decode: LazyKernel::new("flash_attention_decode"),
            flash_attn_v2_bw_dq: LazyKernel::new("flash_bwd_dq"),
            flash_attn_v2_bw_dkdv: LazyKernel::new("flash_bwd_dk_dv"),
            flash_group_sum: LazyKernel::new("flash_group_sum"),
            split_reduce: LazyKernel::new("matmul_split_reduce"),
            small_m: Mutex::new(HashMap::new()),
            small_m_max_bytes: profile.max_workgroup_storage_bytes,
            small_m_max_threads: profile.max_workgroup_threads,
            split_target: profile.fill_target_workgroups(),
            // On an Apple M2 a LoRA step of SmolLM2-135M (rank 8, 8 sequences)
            // took 1.26 s with the thin kernel for the gradient products and
            // 1.03 s with the tile kernel (3 December 2026).
            transposed_a_skips_thin: profile.is_metal(),
            // On an Apple M2 the small-M kernel ran the LM-head product of a
            // SmolLM2-135M LoRA step (168 rows, K 576, N 49,152) at about 77
            // GFLOP/s, 123 ms, where the tile kernel runs the base projections
            // at about 650 GFLOP/s; at batch 2 every projection took it, about
            // 6 ms a call (3 December 2026).
            small_m_skips: profile.is_metal(),
            decode_matvec: decode_matvec::DecodeMatvec::new(ctx),
            q4_fast: matvec_q4_fast::Q4Fast::new(),
            decode_wide: decode_matvec_wide::DecodeWide::default(),
            decode_mode: decode_matvec_wide::DecodeMode::from_env(),
            decode_mode_f16: decode_matvec_wide::DecodeMode::from_env_and_calibration(
                calibration.as_ref(),
            ),
            decode_metal: profile.is_metal(),
            many_groups: std::sync::atomic::AtomicBool::new(false),
            multirow: multirow::MultiRow::default(),
            multirow_mode: multirow::MultirowMode::from_env(),
            decode_nk: decode_matvec_nk::DecodeNk::default(),
            decode_split: Mutex::new(HashMap::new()),
            flash_attn_256: OnceLock::new(),
            kv_half: std::sync::OnceLock::new(),
            embedding_half: std::sync::OnceLock::new(),
            linear_attn: std::sync::OnceLock::new(),
            qwen4_step: qwen4_step::Qwen4StepKernels::new(),
            q4_lanes: q4_lanes::Q4Lanes::default(),
            q8: q8::Q8Kernels::new(),
            fused_decode: std::sync::OnceLock::new(),
            muse_layer: std::sync::OnceLock::new(),
            paged: paged::PagedKernels::default(),
            top_logits: std::sync::OnceLock::new(),
            draft_conv: std::sync::OnceLock::new(),
            delta_rows: delta_rows::DeltaRowPool::default(),
            moe_picks: moe::PickCell::new(),
            qwen4_attn: std::sync::OnceLock::new(),
            qwen4_idx: std::sync::OnceLock::new(),
            moe: std::sync::OnceLock::new(),
            moe_late: moe_late::LateKernels::default(),
            moe_route: std::sync::OnceLock::new(),
            coop: coop::Coop::new(ctx, profile.fill_target_workgroups(), calibration.as_ref()),
            skinny: Mutex::new(HashMap::new()),
            fused_ref: Mutex::new(HashMap::new()),
            lora_group: Mutex::new(HashMap::new()),
            sram_loop: sram_loop::Cache::default(),
            immediates,
            stub_read: OnceLock::new(),
            stub_rw_a: OnceLock::new(),
            stub_rw_b: OnceLock::new(),
        };
        engine.stub_read(ctx);
        engine.stub_rw_a(ctx);
        engine.stub_rw_b(ctx);
        engine
    }

    /// Whether the kernels read their parameters from immediates rather than
    /// a uniform buffer per dispatch.
    pub fn uses_immediates(&self) -> bool {
        self.immediates
    }

    /// Active `M=1` FP16 decode matvec mode (`"wide"` or `"single"`),
    /// reflecting environment overrides or cached hardware calibration.
    #[must_use]
    pub fn m1_f16_decode_mode(&self) -> &'static str {
        self.decode_mode_f16.as_str()
    }

    /// Binds `entries` (binding index, buffer or parameters) to `kernel` and
    /// records a dispatch of `groups` workgroups into `ctx`'s pending work.
    fn run(
        &self,
        ctx: &WgpuContext,
        kernel: &dyn KernelSource,
        entries: &[(u32, &dyn Arg)],
        groups: (u32, u32, u32),
    ) {
        let kernel = kernel.resolve(ctx, &self.module);
        let label = KernelLabel {
            entry: kernel.entry_point,
            layout: "",
            size_class: "",
        };
        self.run_resolved(ctx, kernel, label, entries, groups, None);
    }

    /// [`run`](Self::run), with the `label` kernel timing reports the
    /// dispatch under.
    fn run_labeled(
        &self,
        ctx: &WgpuContext,
        kernel: &dyn KernelSource,
        label: KernelLabel,
        entries: &[(u32, &dyn Arg)],
        groups: (u32, u32, u32),
    ) {
        self.run_tagged(ctx, kernel, label, entries, groups, None);
    }

    /// [`run_labeled`](Self::run_labeled), for a dispatch that is part of
    /// the autotuner's sample `tune`, whose GPU time is read back for it.
    fn run_tagged(
        &self,
        ctx: &WgpuContext,
        kernel: &dyn KernelSource,
        label: KernelLabel,
        entries: &[(u32, &dyn Arg)],
        groups: (u32, u32, u32),
        tune: Option<u64>,
    ) {
        let kernel = kernel.resolve(ctx, &self.module);
        self.run_resolved(ctx, kernel, label, entries, groups, tune);
    }

    fn run_resolved(
        &self,
        ctx: &WgpuContext,
        kernel: &Kernel,
        label: KernelLabel,
        entries: &[(u32, &dyn Arg)],
        groups: (u32, u32, u32),
        tune: Option<u64>,
    ) {
        const MAX_STACK_BINDINGS: usize = 16;
        let started = ctx.counters.clock();
        let mut immediates = None;
        // A group that binds a buffer made for this dispatch alone is not
        // worth caching.
        let mut cacheable = true;
        let exact_sizes = kernel.exact_sizes;
        let first_buf = entries.iter().find_map(|&(_, arg)| match arg.arg() {
            ArgRef::Buffer(buffer) | ArgRef::Scratch(buffer) => Some(buffer),
            ArgRef::Params(params) if !self.immediates => Some(params.buffer(ctx)),
            ArgRef::Params(_) => None,
        });
        let mut stack_bound = first_buf.map(|seed| [(0u32, seed, 0u64); MAX_STACK_BINDINGS]);
        let mut stack_len = 0usize;
        let mut heap_bound = Vec::new();
        let use_stack = entries.len() <= MAX_STACK_BINDINGS && stack_bound.is_some();
        if !use_stack {
            heap_bound.reserve(entries.len());
        }
        for &(binding, arg) in entries {
            // A kernel that bounds its loops by `arrayLength` sees a pooled
            // buffer larger than its tensor as the tensor's bytes only; any
            // other kernel takes its sizes from its parameters, so it binds
            // the whole buffer (size 0), and one group serves every tensor
            // size the buffer is reused for.
            let (buffer, size) = match arg.arg() {
                ArgRef::Buffer(buffer) if exact_sizes => {
                    (buffer, ctx.pool.bound_size(buffer).unwrap_or(0))
                }
                ArgRef::Buffer(buffer) => (buffer, 0),
                ArgRef::Params(params) if self.immediates => {
                    immediates = Some(params.data.clone());
                    continue;
                }
                ArgRef::Params(params) => {
                    cacheable = false;
                    (params.buffer(ctx), 0)
                }
                ArgRef::Scratch(buffer) => {
                    cacheable = false;
                    (buffer, 0)
                }
            };
            if let Some(buf) = stack_bound.as_mut().filter(|_| use_stack) {
                buf[stack_len] = (binding, buffer, size);
                stack_len += 1;
            } else {
                heap_bound.push((binding, buffer, size));
            }
        }
        let bound: &[(u32, &Buffer, u64)] = match stack_bound.as_ref().filter(|_| use_stack) {
            Some(buf) => &buf[..stack_len],
            None => &heap_bound,
        };
        let create = || {
            ctx.counters.bind_groups.fetch_add(1, Relaxed);
            if let Some(first) = bound.first() {
                if bound.len() <= MAX_STACK_BINDINGS {
                    let entries: [wgpu::BindGroupEntry<'_>; MAX_STACK_BINDINGS] =
                        std::array::from_fn(|i| bind_group_entry(*bound.get(i).unwrap_or(first)));
                    return ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &kernel.layout,
                        entries: &entries[..bound.len()],
                    });
                }
            }
            let entries: Vec<wgpu::BindGroupEntry<'_>> =
                bound.iter().copied().map(bind_group_entry).collect();
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &kernel.layout,
                entries: &entries,
            })
        };
        let bind_group = if cacheable {
            let (group, hit) =
                ctx.pool
                    .bind_groups()
                    .get_or_create(&kernel.pipeline, bound, create);
            let counter = if hit {
                &ctx.counters.bind_group_hits
            } else {
                &ctx.counters.bind_group_misses
            };
            counter.fetch_add(1, Relaxed);
            group
        } else {
            create()
        };
        ctx.counters.dispatches.fetch_add(1, Relaxed);
        GpuCounters::add_since(&ctx.counters.record_nanos, started);
        ctx.record_dispatch(Dispatch {
            pipeline: Arc::clone(&kernel.pipeline),
            bind_group,
            groups,
            label,
            tune,
            immediates,
        });
    }

    /// Copies all of `src` into `dst`, starting at byte offset `dst_offset`.
    pub fn copy_tensor(
        &self,
        ctx: &WgpuContext,
        src: &UnifiedTensor,
        dst: &UnifiedTensor,
        dst_offset: usize,
    ) {
        self.copy_tensor_slice(ctx, src, 0, dst, dst_offset, src.size_in_bytes() as usize);
    }

    /// Copies `bytes` from `src` starting at byte offset `src_offset` into
    /// `dst` starting at byte offset `dst_offset`.
    pub fn copy_tensor_slice(
        &self,
        ctx: &WgpuContext,
        src: &UnifiedTensor,
        src_offset: usize,
        dst: &UnifiedTensor,
        dst_offset: usize,
        bytes: usize,
    ) {
        if bytes == 0 {
            return;
        }
        ctx.record(|encoder| {
            encoder.copy_buffer_to_buffer(
                src.buffer(),
                src_offset as u64,
                dst.buffer(),
                dst_offset as u64,
                bytes as u64,
            );
        });
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod shader_tests {
    /// Parses and validates the combined WGSL with naga, so shader errors
    /// fail `cargo test` without needing a GPU.
    #[test]
    fn combined_wgsl_validates() {
        let src = super::shader_source();
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
        };
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            // The f16 kernels unpack halves with `unpack2x16float`, which naga
            // 30 gates behind this capability; wgpu grants it from the adapter's
            // `SHADER_F16_IN_F32` downlevel flag.
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
        if let Err(e) = validator.validate(&module) {
            panic!("WGSL validation error:\n{}", e.emit_to_string(&src));
        }
    }

    /// The immediates form of the kernels parses and validates, keeps no
    /// uniform, and gives the module the immediate size the device is asked
    /// for.
    #[test]
    fn immediate_params_validate() {
        let Some(tile) = super::SmallMTile::for_rows(32, 16 * 1024) else {
            panic!("no small-M tile for 32 rows");
        };
        let sources = [
            super::immediate_params(&super::shader_source()),
            super::immediate_params(&super::top_logits::source()),
            super::immediate_params(&super::draft_conv::source()),
            super::immediate_params(&super::small_m::source(
                tile,
                true,
                super::small_m::BFormat::F16,
            )),
        ];
        for src in &sources {
            assert!(!src.contains("var<uniform>"));
            let module = match naga::front::wgsl::parse_str(src) {
                Ok(m) => m,
                Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(src)),
            };
            assert_eq!(
                naga::valid::ImmediateSlots::size_for_module(&module),
                super::IMMEDIATE_BYTES
            );
            let mut validator = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                    | naga::valid::Capabilities::IMMEDIATES,
            );
            if let Err(e) = validator.validate(&module) {
                panic!("WGSL validation error:\n{}", e.emit_to_string(src));
            }
        }
    }

    /// The functions of `src` that call `arrayLength`, each a chunk that
    /// starts at a line beginning `fn `.
    fn array_length_functions(src: &str) -> Vec<String> {
        let needle = ["array", "Length("].concat();
        src.split("\nfn ")
            .skip(1)
            .filter(|chunk| chunk.contains(&needle))
            .map(|chunk| chunk.split('(').next().unwrap_or_default().to_string())
            .collect()
    }

    /// The kernels bound to exact sizes are the ones that call `arrayLength`:
    /// a kernel missing from the list would read the slack of a pooled
    /// buffer as part of its tensor.
    #[test]
    fn exact_size_entries_are_the_kernels_that_call_array_length() {
        let mut found = array_length_functions(&super::shader_source());
        found.sort_unstable();
        let mut listed: Vec<String> = super::EXACT_SIZE_ENTRIES
            .iter()
            .map(|&entry| entry.to_string())
            .collect();
        listed.sort_unstable();
        assert_eq!(found, listed);
        assert!(super::needs_exact_size("add"));
        assert!(!super::needs_exact_size("rms_norm"));
        assert!(!super::needs_exact_size("matmul_blocked"));
    }

    /// The kernels generated in Rust source never call `arrayLength`, so the
    /// check above covers every kernel.
    #[test]
    fn generated_kernels_do_not_call_array_length() {
        let needle = ["array", "Length("].concat();
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine");
        let mut dirs = vec![root];
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{dir:?}: {e}")) {
                let path = entry.unwrap_or_else(|e| panic!("{dir:?}: {e}")).path();
                if path.is_dir() {
                    dirs.push(path);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let text =
                        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
                    assert!(!text.contains(&needle), "{path:?} calls arrayLength");
                }
            }
        }
    }

    /// Only the parameter declarations change, keeping their names and types.
    #[test]
    fn immediate_params_rewrites_declarations() {
        let src = "@group(0) @binding(3) var<uniform> mv_params: vec4<u32>; // K, N\nfn f() {}";
        assert_eq!(
            super::immediate_params(src),
            "var<immediate> ft_immediate_size: array<vec4<u32>, 5>;\n\
             var<immediate> mv_params: vec4<u32>; // K, N\nfn f() {}\n"
        );
    }

    /// `ImmediateData` keeps payloads up to `IMMEDIATE_BYTES` inline and falls
    /// back to a heap buffer above that without losing bytes.
    #[test]
    fn immediate_data_round_trips_inline_and_heap() {
        let small: Vec<u8> = (0..super::IMMEDIATE_BYTES as u8).collect();
        let inline = super::ImmediateData::from_slice(&small);
        assert!(matches!(inline, super::ImmediateData::Inline { .. }));
        assert_eq!(inline.as_slice(), small.as_slice());

        let big: Vec<u8> = (0..(super::IMMEDIATE_BYTES as usize + 16))
            .map(|i| (i & 0xff) as u8)
            .collect();
        let heap = super::ImmediateData::from_slice(&big);
        assert!(matches!(heap, super::ImmediateData::Heap(_)));
        assert_eq!(heap.as_slice(), big.as_slice());
    }

    /// The `<= 128` flash attention shaders appear byte for byte in
    /// `shader_source()`, the 256-dim variant is not part of it, and
    /// `immediate_params` rewrites only `var<uniform>` lines.
    #[test]
    fn flash_attention_128_source_unchanged_and_excludes_256() {
        let fwd = include_str!("../shaders/flash_attention_v2.wgsl");
        let bwd = include_str!("../shaders/flash_attention_v2_backward.wgsl");
        let joined = format!("{fwd}\n{bwd}");
        let combined = super::shader_source();
        assert!(combined.contains(&joined));
        assert!(!combined.contains(&super::attention_256::source()));
        assert!(!combined.contains("const FA_MAX_D: u32 = 256u;"));
        assert!(!combined.contains("const FAB_D4: u32 = 64u;"));
        assert!(!combined.contains("fa_dec_q: array<vec4<f32>, 64>"));

        let imm = super::immediate_params(&combined);
        let mut imm_lines = imm.lines();
        assert_eq!(
            imm_lines.next(),
            Some("var<immediate> ft_immediate_size: array<vec4<u32>, 5>;")
        );
        for (orig, got) in combined.lines().zip(imm_lines) {
            if let Some(at) = orig.find("var<uniform>") {
                assert_eq!(
                    got,
                    format!("var<immediate>{}", &orig[at + "var<uniform>".len()..])
                );
            } else {
                assert_eq!(got, orig);
            }
        }
        assert_eq!(imm.lines().count(), combined.lines().count() + 1);

        let module = match naga::front::wgsl::parse_str(&combined) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&combined)),
        };
        let entries: Vec<&str> = module
            .entry_points
            .iter()
            .map(|e| e.name.as_str())
            .collect();
        for name in [
            "flash_attention_v2_metal",
            "flash_attention_decode",
            "flash_bwd_dq",
            "flash_bwd_dk_dv",
            "flash_group_sum",
        ] {
            assert!(entries.contains(&name), "missing entry point {name}");
        }
        assert!(!entries.iter().any(|name| name.contains("256")));
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod lazy_tests {
    use super::{shader_source, ComputeEngine, LazyKernel};
    use crate::{UnifiedTensor, WgpuContext};

    fn gpu() -> (WgpuContext, ComputeEngine) {
        let ctx = pollster::block_on(WgpuContext::new());
        let engine = ComputeEngine::build(&ctx);
        (ctx, engine)
    }

    /// What `info --check` compiles is every entry point of the core module,
    /// so no core dispatch can reach a kernel that it left out.
    #[test]
    #[ignore = "needs a GPU"]
    fn the_core_kernel_list_is_every_entry_point_of_the_source() {
        let (ctx, engine) = gpu();
        let module = naga::front::wgsl::parse_str(&shader_source()).expect("the core module");
        let mut source: Vec<&str> = module.entry_points.iter().map(|e| &*e.name).collect();
        let mut listed: Vec<&str> = engine
            .core_kernels()
            .iter()
            .map(|k| k.entry_point)
            .collect();
        source.sort_unstable();
        listed.sort_unstable();
        assert_eq!(listed, source);
        let refused = engine.compile_core_kernels(&ctx);
        assert!(refused.is_empty(), "{refused:?}");
    }

    /// A kernel the device refuses is named, with no panic, though none of
    /// the numeric checks dispatches it.
    #[test]
    #[ignore = "needs a GPU"]
    fn self_check_names_the_kernels_that_do_not_compile() {
        let (ctx, mut engine) = gpu();
        engine.add = LazyKernel::new("no_such_add");
        engine.conv1d = LazyKernel::new("no_such_conv1d");
        let check = crate::adapters::self_check_engine(&ctx, &engine);
        let results = pollster::block_on(check).expect("readback");
        let got: Vec<(&str, bool)> = results
            .iter()
            .map(|r| (r.name.as_str(), r.passed()))
            .collect();
        let want = [
            ("compile no_such_add", false),
            ("compile no_such_conv1d", false),
        ];
        assert_eq!(got, want);
    }

    /// Two threads that dispatch a kernel first at the same moment both get a
    /// working pipeline.
    #[test]
    #[ignore = "needs a GPU"]
    fn two_threads_can_use_a_kernel_first_at_once() {
        let (ctx, engine) = gpu();
        let a = UnifiedTensor::new(&ctx, &[1.0, 2.0, 3.0, 4.0], &[4]);
        let b = UnifiedTensor::new(&ctx, &[10.0, 20.0, 30.0, 40.0], &[4]);
        let start = std::sync::Barrier::new(2);
        let run = || {
            let out = UnifiedTensor::empty(&ctx, &[4]);
            start.wait();
            engine.add(&ctx, &a, &b, &out);
            out
        };
        let outs = std::thread::scope(|s| {
            [s.spawn(run), s.spawn(run)].map(|t| t.join().expect("a dispatch"))
        });
        for out in outs {
            let got = pollster::block_on(out.to_vec(&ctx)).expect("readback");
            assert_eq!(got, [11.0, 22.0, 33.0, 44.0]);
        }
    }

    #[test]
    #[ignore = "needs a GPU"]
    fn an_engine_has_its_stub_buffers_before_the_first_step() {
        let (_ctx, engine) = gpu();
        let stubs = [&engine.stub_read, &engine.stub_rw_a, &engine.stub_rw_b];
        assert!(stubs.iter().all(|slot| slot.get().is_some()));
    }
}
