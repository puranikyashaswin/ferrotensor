//! The 4-bit matvec for groups of 32 to 256, one simdgroup per few columns:
//! the product of every 4-bit linear layer when decoding one token or a few
//! rows. The router uses it on the GPUs it is measured on: Apple GPUs (groups
//! of 64) and NVIDIA GPUs under Vulkan (groups of 256).

use super::{grid, immediate_params, uniform, ComputeEngine, Kernel};
use crate::adapters::NVIDIA;
use crate::kernel_timing::KernelLabel;
use crate::{DType, DeviceProfile, UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, PoisonError};

const OPEN_TEMPLATE: &str = include_str!("../shaders/matvec_q4_open.wgsl");

/// The most rows one dispatch of the few-row kernel takes: its sums stay in
/// registers, `rows * columns per simdgroup` of them per thread.
pub(super) const MAX_ROWS: u32 = 8;

/// Most rows the router gives the few-row kernel.
const ROUTED_ROWS: u32 = 16;

/// The same on an NVIDIA GPU that runs cooperative matrices, which read the
/// weight once for all rows. Conversations of Llama 3.2 1B that write at once, one
/// row each, with groups of 256 on an H100 NVL (2 January 2027), tokens a second
/// together with this kernel and on cooperative matrices, the middle of five: 556
/// and 453 at 3 rows, 636 and 577 at 4, 691 and 720 at 5, 754 and 925 at 6. The size
/// of the weight moves the border little: single products of 4,096 by 12,288 up to
/// 6,656 by 19,968 took 1.05 to 1.17 times as long on the matrices at 4 rows, and
/// 0.81 to 0.94 times at 5.
const ROUTED_ROWS_BESIDE_COOP: u32 = 4;

/// Threads of a simdgroup, fixed by the shader (Apple and NVIDIA GPUs).
const LANES: u32 = 32;

/// The shape of one compiled variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[doc(hidden)]
pub struct Q4FastConfig {
    /// Columns of one simdgroup.
    pub rows: u32,
    /// Simdgroups of one workgroup.
    pub simdgroups: u32,
    /// 16-byte blocks of codes a thread reads per column and step.
    pub blocks: u32,
    /// Whether the 32 sums of a column are added by `subgroupAdd`.
    pub subgroup: bool,
    /// Weights per scale of the tensor: 32, 64, 128 or 256. A thread reads 32
    /// codes at a time under one scale, so a group of 16 does not fit.
    pub group: u32,
}

impl Q4FastConfig {
    fn columns_per_group(self) -> u32 {
        self.rows * self.simdgroups
    }
}

/// The compiled variants of one engine.
pub(super) struct Q4Fast {
    kernels: Mutex<HashMap<Q4FastConfig, Arc<Kernel>>>,
    /// The few-row variants, by config and number of rows.
    row_kernels: Mutex<HashMap<(Q4FastConfig, u32), Arc<Kernel>>>,
    /// The written-out variants, by columns per simdgroup.
    open_kernels: Mutex<HashMap<u32, Arc<Kernel>>>,
}

impl Q4Fast {
    pub(super) fn new() -> Self {
        Self {
            kernels: Mutex::new(HashMap::new()),
            row_kernels: Mutex::new(HashMap::new()),
            open_kernels: Mutex::new(HashMap::new()),
        }
    }
}

/// A family of GPUs the kernel is measured on, where the router uses it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Measured {
    /// An Apple GPU under Metal: groups of 64.
    Apple,
    /// An NVIDIA GPU under Vulkan, whose subgroups have 32 threads.
    Nvidia,
}

impl Measured {
    pub(super) fn of(profile: &DeviceProfile) -> Option<Self> {
        match profile.backend {
            wgpu::Backend::Metal if profile.name.starts_with("Apple") => Some(Self::Apple),
            wgpu::Backend::Vulkan
                if profile.vendor_id == NVIDIA && profile.fixed_subgroup_size == Some(LANES) =>
            {
                Some(Self::Nvidia)
            }
            _ => None,
        }
    }

    /// Whether the router sends a `[k, n]` weight of `dtype` with groups of
    /// `group` to the kernel on these GPUs.
    pub(super) fn routes(self, dtype: DType, group: Option<usize>, k: u32) -> bool {
        let sizes: &[usize] = match self {
            Self::Apple => &[64],
            Self::Nvidia => &[256],
        };
        dtype == DType::Q4
            && group.is_some_and(|g| sizes.contains(&g) && (k as usize).is_multiple_of(g))
    }

    /// Whether the router sends a product of `m` rows with such a weight to the
    /// few-row kernel. `beside_coop`: 4-bit products run on cooperative matrices.
    fn routes_rows(
        self,
        beside_coop: bool,
        m: u32,
        (dtype, group, k): (DType, Option<usize>, u32),
    ) -> bool {
        let most = match self {
            Self::Nvidia if beside_coop => ROUTED_ROWS_BESIDE_COOP,
            _ => ROUTED_ROWS,
        };
        (2..=most).contains(&m) && self.routes(dtype, group, k)
    }
}

/// Emits the shared bindings, 32-nibble block dot helper, and reduction for
/// both single-row (`rows_m == None`) and few-row (`rows_m == Some(m)`) 4-bit
/// matvec kernels.
fn emit_q4_wgsl(c: Q4FastConfig, rows_m: Option<u32>) -> String {
    let entry = if rows_m.is_some() {
        "matvec_q4_rows"
    } else {
        "matvec_q4_fast"
    };
    let rows = c.rows;
    let lg = c.group.trailing_zeros();
    let sg = c.simdgroups;
    let threads = sg * LANES;
    let mut w = String::with_capacity(2048);
    let _ = write!(
        w,
        "\
const MQF_R: u32 = {rows}u;
const MQF_SG: u32 = {sg}u;
const MQF_LG: u32 = {lg}u;
"
    );
    match rows_m {
        Some(m) => {
            let _ = writeln!(w, "const MQF_M: u32 = {m}u;");
        }
        None => {
            let _ = writeln!(w, "const MQF_NV: u32 = {}u;", c.blocks);
        }
    }
    w.push_str(
        "\
@group(0) @binding(0) var<storage, read> mqf_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> mqf_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> mqf_out: array<f32>;
@group(0) @binding(3) var<uniform> mqf_params: vec4<u32>;
@group(0) @binding(4) var<storage, read> mqf_s: array<u32>;
",
    );
    if !c.subgroup {
        let _ = writeln!(w, "var<workgroup> mqf_red: array<f32, {}>;", sg * rows * 33);
    }
    w.push_str(
        "\
fn mqf_block(w: vec4<u32>, xs: array<vec4<f32>, 8>) -> f32 {
    let m = vec4<u32>(0xFu, 0xF0u, 0xF00u, 0xF000u);
    var s = dot(vec4<f32>(vec4<u32>(w.x) & m), xs[0]) + dot(vec4<f32>(vec4<u32>(w.x >> 16u) & m), xs[1]);
    s += dot(vec4<f32>(vec4<u32>(w.y) & m), xs[2]) + dot(vec4<f32>(vec4<u32>(w.y >> 16u) & m), xs[3]);
    s += dot(vec4<f32>(vec4<u32>(w.z) & m), xs[4]) + dot(vec4<f32>(vec4<u32>(w.z >> 16u) & m), xs[5]);
    s += dot(vec4<f32>(vec4<u32>(w.w) & m), xs[6]) + dot(vec4<f32>(vec4<u32>(w.w >> 16u) & m), xs[7]);
    return s;
}
",
    );
    let sg_arg = if c.subgroup {
        "    @builtin(subgroup_invocation_id) sg_id: u32,\n"
    } else {
        ""
    };
    let _ = write!(
        w,
        "\
@compute @workgroup_size({threads}, 1, 1)
fn {entry}(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
{sg_arg}) {{
    let k = mqf_params.x;
    let n = mqf_params.y;
    let lane = lid & 31u;
    let sg = lid >> 5u;
    let col0 = ((wg.x + wg.y * nwg.x) * MQF_SG + sg) * MQF_R;
    let scales = (k * n) >> 3u;
"
    );
    match rows_m {
        None => {
            w.push_str(
                "\
    var acc: array<f32, MQF_R>;
    for (var r = 0u; r < MQF_R; r++) { acc[r] = 0.0; }
    let step = 32u * 32u * MQF_NV;
    for (var base = 0u; base < k; base += step) {
        for (var v = 0u; v < MQF_NV; v++) {
            let i = base + (v * 32u + lane) * 32u;
            if (i < k) {
                var xs: array<vec4<f32>, 8>;
                var xsum = 0.0;
                for (var e = 0u; e < 8u; e++) {
                    let x = mqf_x[(i >> 2u) + e];
                    xsum += x.x + x.y + x.z + x.w;
                    xs[e] = x * vec4<f32>(1.0, 0.0625, 0.00390625, 0.000244140625);
                }
                for (var r = 0u; r < MQF_R; r++) {
                    let c = min(col0 + r, n - 1u);
                    let at = c * k + i;
                    let w = mqf_w[at >> 5u];
                    let sm = unpack2x16float(mqf_s[scales + (at >> MQF_LG)]);
                    acc[r] += sm.x * mqf_block(w, xs) + sm.y * xsum;
                }
            }
        }
    }
",
            );
            if c.subgroup {
                w.push_str(
                    "\
    for (var r = 0u; r < MQF_R; r++) {
        let s = subgroupAdd(acc[r]);
        if (sg_id == 0u && col0 + r < n) {
            mqf_out[col0 + r] = s;
        }
    }
",
                );
            } else {
                w.push_str(
                    "\
    for (var r = 0u; r < MQF_R; r++) {
        mqf_red[(sg * MQF_R + r) * 33u + lane] = acc[r];
    }
    workgroupBarrier();
    if (lane < MQF_R && col0 + lane < n) {
        var sum = 0.0;
        for (var t = 0u; t < 32u; t++) {
            sum += mqf_red[(sg * MQF_R + lane) * 33u + t];
        }
        mqf_out[col0 + lane] = sum;
    }
",
                );
            }
        }
        Some(m) => {
            let acc_len = m * rows;
            let _ = write!(
                w,
                "\
    let row0 = mqf_params.z;
    var acc: array<f32, {acc_len}>;
    for (var r = 0u; r < {acc_len}u; r++) {{ acc[r] = 0.0; }}
    for (var base = 0u; base < k; base += 1024u) {{
        let i = base + lane * 32u;
        if (i < k) {{
            var wv: array<vec4<u32>, MQF_R>;
            var sm: array<vec2<f32>, MQF_R>;
            for (var r = 0u; r < MQF_R; r++) {{
                let c = min(col0 + r, n - 1u);
                let at = c * k + i;
                wv[r] = mqf_w[at >> 5u];
                sm[r] = unpack2x16float(mqf_s[scales + (at >> MQF_LG)]);
            }}
            for (var m = 0u; m < MQF_M; m++) {{
                var xs: array<vec4<f32>, 8>;
                var xsum = 0.0;
                let xat = ((row0 + m) * k + i) >> 2u;
                for (var e = 0u; e < 8u; e++) {{
                    let x = mqf_x[xat + e];
                    xsum += x.x + x.y + x.z + x.w;
                    xs[e] = x * vec4<f32>(1.0, 0.0625, 0.00390625, 0.000244140625);
                }}
                for (var r = 0u; r < MQF_R; r++) {{
                    acc[m * MQF_R + r] += sm[r].x * mqf_block(wv[r], xs) + sm[r].y * xsum;
                }}
            }}
        }}
    }}
"
            );
            if c.subgroup {
                w.push_str(
                    "\
    for (var m = 0u; m < MQF_M; m++) {
        for (var r = 0u; r < MQF_R; r++) {
            let s = subgroupAdd(acc[m * MQF_R + r]);
            if (sg_id == 0u && col0 + r < n) {
                mqf_out[(row0 + m) * n + col0 + r] = s;
            }
        }
    }
",
                );
            } else {
                w.push_str(
                    "\
    for (var m = 0u; m < MQF_M; m++) {
        for (var r = 0u; r < MQF_R; r++) {
            mqf_red[(sg * MQF_R + r) * 33u + lane] = acc[m * MQF_R + r];
        }
        workgroupBarrier();
        if (lane < MQF_R && col0 + lane < n) {
            var sum = 0.0;
            for (var t = 0u; t < 32u; t++) {
                sum += mqf_red[(sg * MQF_R + lane) * 33u + t];
            }
            mqf_out[(row0 + m) * n + col0 + lane] = sum;
        }
        workgroupBarrier();
    }
",
                );
            }
        }
    }
    w.push_str("}\n");
    w
}

/// The WGSL of the single-row variant `c`.
pub(super) fn source(c: Q4FastConfig) -> String {
    emit_q4_wgsl(c, None)
}

/// Simdgroups of one workgroup of the written-out variants.
const OPEN_SIMDGROUPS: u32 = 2;

/// The WGSL of matvec_q4_open.wgsl for `r` columns per simdgroup.
fn open_source(r: u32) -> String {
    let (mut sums, mut input, mut columns, mut reduce) =
        (String::new(), String::new(), String::new(), String::new());
    for e in 0..4 {
        let (l, h) = (2 * e, 2 * e + 1);
        input += &format!(
            "        let l{e} = mqo_x[b + {l}u]; let h{e} = mqo_x[b + {h}u];\n        \
             let e{e} = vec4<f32>(l{e}.xz, h{e}.xz); let d{e} = vec4<f32>(l{e}.yw, h{e}.yw);\n"
        );
    }
    input += "        let xs = dot(e0 + d0 + e1 + d1 + e2 + d2 + e3 + d3, vec4<f32>(1.0));";
    for c in 0..r {
        sums += &format!("    var a{c} = 0.0;\n");
        columns += &format!(
            "        {{\n            let at = min(col0 + {c}u, n - 1u) * k + i;\n            \
             let g = mqo_w[at >> 5u];\n            \
             let sm = unpack2x16float(mqo_s[scales + (at >> 6u)]);\n            \
             let lo = g & vec4<u32>(0x0F0F0F0Fu);\n            \
             let hi = (g >> vec4<u32>(4u)) & vec4<u32>(0x0F0F0F0Fu);\n            \
             var s = 0.0;\n"
        );
        for (e, z) in ["x", "y", "z", "w"].iter().enumerate() {
            columns += &format!(
                "            s += dot(vec4<f32>(unpack4xU8(lo.{z})), e{e}) + dot(vec4<f32>(unpack4xU8(hi.{z})), d{e});\n"
            );
        }
        columns += &format!("            a{c} += sm.x * s + sm.y * xs;\n        }}\n");
        reduce += &format!(
            "    {{ let s = subgroupAdd(a{c}); if (sg_id == 0u && col0 + {c}u < n) {{ mqo_out[col0 + {c}u] = s; }} }}\n"
        );
    }
    OPEN_TEMPLATE
        .replace("\r\n", "\n")
        .replace("%THREADS%", &(OPEN_SIMDGROUPS * LANES).to_string())
        .replace("%SG%", &OPEN_SIMDGROUPS.to_string())
        .replace("%R%", &r.to_string())
        .replace("%SUMS%", &sums)
        .replace("%INPUT%", &input)
        .replace("%COLUMNS%", &columns)
        .replace("%REDUCE%", &reduce)
}

/// The WGSL of the few-row variant of `c` for `m` rows.
pub(super) fn rows_source(c: Q4FastConfig, m: u32) -> String {
    emit_q4_wgsl(c, Some(m))
}

/// Whether the kernels written for simdgroups of 32 threads run on this device:
/// Metal on an Apple GPU, the only one they are measured on.
pub(super) fn apple_subgroups(ctx: &WgpuContext) -> bool {
    let info = ctx.adapter.get_info();
    ctx.device.features().contains(wgpu::Features::SUBGROUP)
        && info.backend == wgpu::Backend::Metal
        && info.name.starts_with("Apple")
}

impl ComputeEngine {
    /// Whether this device runs the subgroup variants of the fast 4-bit matvec.
    #[doc(hidden)]
    pub fn q4_fast_subgroups(&self, ctx: &WgpuContext) -> bool {
        let profile = ctx.profile();
        profile.has_subgroups && (profile.is_metal() || profile.fixed_subgroup_size == Some(LANES))
    }

    /// The variant the router picks for `n` columns and groups of `group` on this device.
    // Measured on an Apple M2 (5 December 2026): 4 columns per simdgroup
    // with subgroupAdd reach 77 to 87 GB/s of GPU time on the dense
    // projections and the LM-head chunks; without subgroup operations 8
    // columns hide the slower reduction on wide products.
    //
    // Measured on an NVIDIA RTX PRO 4500 Blackwell (22 December 2026), groups
    // of 256: 4 columns per subgroup, one subgroup per workgroup and
    // subgroupAdd are within 0.1% of the fastest of 90 variants, at 714 GB/s
    // on 6656 x 19968 and 763 on 6656 x 202048, where the generic kernel
    // reads 361 and 379.
    #[doc(hidden)]
    pub fn q4_fast_config(&self, ctx: &WgpuContext, n: u32, group: u32) -> Q4FastConfig {
        let subgroup = self.q4_fast_subgroups(ctx);
        let nvidia = Measured::of(ctx.profile()) == Some(Measured::Nvidia);
        Q4FastConfig {
            rows: if subgroup || n < 4096 { 4 } else { 8 },
            simdgroups: if nvidia { 1 } else { 2 },
            // A narrow output (< 4096 columns) has too few workgroups to fill
            // the GPU, so one thread takes two 16-byte blocks of K per step:
            // measured on an Apple M2 (18 December 2026) at 2048x2048,
            // 100.7 us gpu / 88.8 us wall with one block against 44.1 us gpu /
            // 38.7 us wall with two. Wide outputs do not gain (2048x8192:
            // 137.0 against 129.3 us), so they keep one block.
            blocks: if !nvidia && subgroup && n < 4096 {
                2
            } else {
                1
            },
            subgroup,
            group,
        }
    }

    /// Whether the router sends a one-row product with this 4-bit `b` to the
    /// fast kernel: on the GPUs it is measured on only.
    pub(super) fn q4_fast_routes(&self, ctx: &WgpuContext, b: &UnifiedTensor, k: u32) -> bool {
        Measured::of(ctx.profile())
            .is_some_and(|gpu| gpu.routes(b.dtype, b.q4_group().map(|g| g.size()), k))
    }

    fn q4_fast_kernel(&self, ctx: &WgpuContext, c: Q4FastConfig) -> Arc<Kernel> {
        let mut cache = self
            .q4_fast
            .kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(cache.entry(c).or_insert_with(|| {
            let mut src = source(c);
            if self.immediates {
                src = immediate_params(&src);
            }
            let module = ctx
                .shader_checks()
                .module(&ctx.device, "matvec_q4_fast", src);
            Arc::new(Kernel::new(ctx, &module, "matvec_q4_fast"))
        }))
    }

    /// Records the product of [`matvec_q4_fast_with`](Self::matvec_q4_fast_with)
    /// through matvec_q4_open.wgsl. The caller checks [`routes`] and
    /// [`apple_subgroups`].
    // Measured on an Apple M2 (22 December 2026) over the products of a token
    // of Qwen4-35B-A3B: 1.1 to 1.4 ms less per token than matvec_q4_fast.wgsl.
    pub(super) fn matvec_q4_open(
        &self,
        ctx: &WgpuContext,
        (k, n): (u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
    ) {
        let columns = if n > 8192 { 2 } else { 4 };
        let kernel = {
            let mut cache = self
                .q4_fast
                .open_kernels
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            Arc::clone(cache.entry(columns).or_insert_with(|| {
                let mut src = open_source(columns);
                if self.immediates {
                    src = immediate_params(&src);
                }
                let module = ctx
                    .shader_checks()
                    .module(&ctx.device, "matvec_q4_open", src);
                Arc::new(Kernel::new(ctx, &module, "matvec_q4_open"))
            }))
        };
        let params = uniform(ctx, bytemuck::cast_slice(&[k, n, 0, 0]));
        let label = KernelLabel {
            entry: kernel.entry_point,
            layout: "a@b",
            size_class: "m<=4",
        };
        self.run_labeled(
            ctx,
            &kernel,
            label,
            &[
                (0, a.buffer()),
                (1, b.buffer()),
                (2, out.buffer()),
                (3, &params),
                (4, b.buffer()),
            ],
            grid(n.div_ceil(columns * OPEN_SIMDGROUPS)),
        );
    }

    /// Validates a weight and dimensions for the Q4 fast matvec kernel.
    fn check_q4_weight_spec(
        dtype: DType,
        weight_group: Option<usize>,
        group: u32,
        k: u32,
        caller: &str,
    ) -> Result<(), String> {
        if dtype != DType::Q4 {
            return Err(format!("{caller}: expected Q4 weight, got {dtype:?}"));
        }
        if group < 32 || !k.is_multiple_of(group) {
            return Err(format!(
                "{caller}: group {group} must be at least 32 and divide k={k}"
            ));
        }
        if weight_group != Some(group as usize) {
            return Err(format!(
                "{caller}: weight group {weight_group:?} does not match config group {group}"
            ));
        }
        Ok(())
    }

    fn check_q4_fast_config(
        c: Q4FastConfig,
        subgroups_supported: bool,
        caller: &str,
    ) -> Result<(), String> {
        if c.rows == 0 {
            return Err(format!("{caller}: rows must be at least 1"));
        }
        if c.simdgroups == 0 {
            return Err(format!("{caller}: simdgroups must be at least 1"));
        }
        if c.blocks == 0 {
            return Err(format!("{caller}: blocks must be at least 1"));
        }
        if c.rows.checked_mul(c.simdgroups).is_none() {
            return Err(format!(
                "{caller}: rows ({}) * simdgroups ({}) overflows u32",
                c.rows, c.simdgroups
            ));
        }
        if c.subgroup && !subgroups_supported {
            return Err(format!(
                "{caller}: subgroup reduction requested on a device without 32-lane subgroups"
            ));
        }
        if !c.subgroup && c.rows > LANES {
            return Err(format!(
                "{caller}: without subgroups, rows ({}) must be at most {LANES}",
                c.rows
            ));
        }
        Ok(())
    }

    fn check_q4_weight(b: &UnifiedTensor, group: u32, k: u32, caller: &str) -> Result<(), String> {
        Self::check_q4_weight_spec(b.dtype, b.q4_group().map(|g| g.size()), group, k, caller)
    }

    /// Internal single-row fast Q4 matvec after `matmul_run` has checked layout.
    pub(super) fn matvec_q4_fast_unchecked(
        &self,
        ctx: &WgpuContext,
        c: Q4FastConfig,
        (k, n): (u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
    ) {
        debug_assert_eq!(b.q4_group().map(|g| g.size()), Some(c.group as usize));
        let kernel = self.q4_fast_kernel(ctx, c);
        let params = uniform(ctx, bytemuck::cast_slice(&[k, n, 0, 0]));
        let label = KernelLabel {
            entry: kernel.entry_point,
            layout: "a@b",
            size_class: "m<=4",
        };
        self.run_labeled(
            ctx,
            &kernel,
            label,
            &[
                (0, a.buffer()),
                (1, b.buffer()),
                (2, out.buffer()),
                (3, &params),
                (4, b.buffer()),
            ],
            grid(n.div_ceil(c.columns_per_group())),
        );
    }

    /// Records `out[1, N] = a[1, K] @ b[K, N]` for a 4-bit `b` through
    /// variant `c`.
    ///
    /// # Errors
    ///
    /// Returns an error if `c` is invalid for this device (e.g. `rows == 0`,
    /// `simdgroups == 0`, `blocks == 0`, or `rows > 32` without subgroups) or
    /// if `b` is not a Q4 weight with group size `c.group` dividing `k`.
    #[doc(hidden)]
    pub fn matvec_q4_fast_with(
        &self,
        ctx: &WgpuContext,
        c: Q4FastConfig,
        dims: (u32, u32),
        tensors: [&UnifiedTensor; 3],
    ) -> Result<(), String> {
        Self::check_q4_fast_config(c, self.q4_fast_subgroups(ctx), "matvec_q4_fast_with")?;
        Self::check_q4_weight(tensors[1], c.group, dims.0, "matvec_q4_fast_with")?;
        self.matvec_q4_fast_unchecked(ctx, c, dims, tensors);
        Ok(())
    }
}

impl ComputeEngine {
    /// Whether the router sends a product of `m` rows with this 4-bit `b` to
    /// the few-row kernel.
    pub(super) fn q4_rows_routes(
        &self,
        ctx: &WgpuContext,
        b: &UnifiedTensor,
        (m, k): (u32, u32),
    ) -> bool {
        let weight = (b.dtype, b.q4_group().map(|g| g.size()), k);
        Measured::of(ctx.profile())
            .is_some_and(|gpu| gpu.routes_rows(self.coop_quant_active(), m, weight))
    }

    fn q4_rows_kernel(&self, ctx: &WgpuContext, c: Q4FastConfig, m: u32) -> Arc<Kernel> {
        let mut cache = self
            .q4_fast
            .row_kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(cache.entry((c, m)).or_insert_with(|| {
            let mut src = rows_source(c, m);
            if self.immediates {
                src = immediate_params(&src);
            }
            let module = ctx
                .shader_checks()
                .module(&ctx.device, "matvec_q4_rows", src);
            Arc::new(Kernel::new(ctx, &module, "matvec_q4_rows"))
        }))
    }

    /// Records `out[M, N] = a[M, K] @ b[K, N]` for a 4-bit `b` that
    /// [`q4_fast_routes`](Self::q4_fast_routes) takes, `MAX_ROWS` rows at a
    /// time: each row has the sums of the one-row kernel in the same order,
    /// and `b` is read once for the rows of a dispatch.
    pub(super) fn matvec_q4_rows(
        &self,
        ctx: &WgpuContext,
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
    ) {
        let group = b.q4_group().map_or(64, |g| g.size() as u32);
        let config = self.q4_fast_config(ctx, n, group);
        let mut row0 = 0;
        while row0 < m {
            let take = (m - row0).min(MAX_ROWS);
            let kernel = self.q4_rows_kernel(ctx, config, take);
            let params = uniform(ctx, bytemuck::cast_slice(&[k, n, row0, 0]));
            let label = KernelLabel {
                entry: kernel.entry_point,
                layout: "a@b",
                size_class: "m<=8",
            };
            self.run_labeled(
                ctx,
                &kernel,
                label,
                &[
                    (0, a.buffer()),
                    (1, b.buffer()),
                    (2, out.buffer()),
                    (3, &params),
                    (4, b.buffer()),
                ],
                grid(n.div_ceil(config.columns_per_group())),
            );
            row0 += take;
        }
    }

    /// Records `out[M, N] = a[M, K] @ b[K, N]` through the few-row 4-bit kernel
    /// regardless of router heuristics.
    ///
    /// # Errors
    ///
    /// Returns an error if `m == 0` or `b` is not a Q4 weight with a valid group
    /// size (`>= 32`) dividing `k`.
    #[doc(hidden)]
    pub fn matvec_q4_rows_into(
        &self,
        ctx: &WgpuContext,
        (m, k, n): (u32, u32, u32),
        tensors: [&UnifiedTensor; 3],
    ) -> Result<(), String> {
        if m == 0 {
            return Err("matvec_q4_rows_into: m must be at least 1".to_string());
        }
        let group = tensors[1]
            .q4_group()
            .map(|g| g.size() as u32)
            .ok_or_else(|| "matvec_q4_rows_into: expected Q4 weight".to_string())?;
        Self::check_q4_weight(tensors[1], group, k, "matvec_q4_rows_into")?;
        let config = self.q4_fast_config(ctx, n, group);
        Self::check_q4_fast_config(config, self.q4_fast_subgroups(ctx), "matvec_q4_rows_into")?;
        self.matvec_q4_rows(ctx, (m, k, n), tensors);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use wgpu::naga;

    fn validate(src: &str, subgroup: bool) {
        let module = naga::front::wgsl::parse_str(src).expect("WGSL parse");
        let mut caps = naga::valid::Capabilities::IMMEDIATES
            | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32;
        if subgroup {
            caps |= naga::valid::Capabilities::SUBGROUP;
        }
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps)
            .validate(&module)
            .expect("WGSL validate");
    }

    /// On an NVIDIA GPU the few-row kernel takes groups of 256 only, and beside
    /// cooperative matrices up to 4 rows; what it leaves goes to those.
    #[test]
    fn few_rows_keep_their_kernel_beside_cooperative_matrices() {
        for (group, beside_coop, takes) in [
            (256, true, [true, true, false, false]),
            (256, false, [true; 4]),
            (64, true, [false; 4]),
            (64, false, [false; 4]),
        ] {
            let weight = (DType::Q4, Some(group), 2048);
            let routed =
                [2, 4, 5, 16].map(|m| Measured::Nvidia.routes_rows(beside_coop, m, weight));
            assert_eq!(routed, takes, "groups of {group}, beside {beside_coop}");
        }
        let weight = (DType::Q4, Some(64), 2048);
        assert!(Measured::Apple.routes_rows(true, 16, weight));
        assert!(!Measured::Apple.routes_rows(true, 17, weight));
    }

    /// The profile of a GPU with subgroups of `subgroup` threads.
    fn profile(
        (name, vendor): (&str, u32),
        backend: wgpu::Backend,
        subgroup: (u32, u32),
    ) -> DeviceProfile {
        let info = wgpu::AdapterInfo {
            name: name.to_owned(),
            vendor,
            device: 0,
            device_type: wgpu::DeviceType::DiscreteGpu,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend,
            subgroup_min_size: subgroup.0,
            subgroup_max_size: subgroup.1,
            transient_saves_memory: Some(false),
            limit_bucket: None,
        };
        DeviceProfile::from_parts(
            &info,
            wgpu::Features::SUBGROUP,
            &wgpu::Limits::default(),
            &[],
            false,
        )
    }

    #[test]
    fn the_router_uses_the_kernel_on_the_gpus_it_is_measured_on() {
        let nvidia = ("NVIDIA RTX PRO 4500 Blackwell Server Edition", NVIDIA);
        let apple = ("Apple M2", 0);
        let (vulkan, metal) = (wgpu::Backend::Vulkan, wgpu::Backend::Metal);
        let on = |gpu, backend, subgroup| Measured::of(&profile(gpu, backend, subgroup));
        assert_eq!(on(nvidia, vulkan, (32, 32)), Some(Measured::Nvidia));
        assert_eq!(on(apple, metal, (4, 64)), Some(Measured::Apple));
        // Another backend, subgroups that are not fixed at 32, a software adapter.
        assert_eq!(on(nvidia, wgpu::Backend::Dx12, (32, 32)), None);
        assert_eq!(on(nvidia, vulkan, (32, 64)), None);
        assert_eq!(on(("llvmpipe", 0x10005), vulkan, (8, 8)), None);

        let q4 = DType::Q4;
        for group in [32, 64, 128, 256] {
            assert_eq!(Measured::Nvidia.routes(q4, Some(group), 6656), group == 256);
            assert_eq!(Measured::Apple.routes(q4, Some(group), 6656), group == 64);
        }
        // A group that a thread's 32 codes do not fit, or that does not divide K.
        assert!(!Measured::Nvidia.routes(q4, Some(16), 6656));
        assert!(!Measured::Nvidia.routes(q4, Some(256), 6656 + 64));
        assert!(!Measured::Nvidia.routes(DType::FP16, None, 6656));

        // Direct validation rejects group < 32, k not divisible by group, wrong dtype, or mismatch.
        assert!(ComputeEngine::check_q4_weight_spec(q4, Some(64), 64, 256, "t").is_ok());
        assert!(ComputeEngine::check_q4_weight_spec(q4, Some(16), 16, 256, "t").is_err());
        assert!(ComputeEngine::check_q4_weight_spec(q4, Some(64), 64, 260, "t").is_err());
        assert!(ComputeEngine::check_q4_weight_spec(q4, Some(64), 128, 256, "t").is_err());
        assert!(ComputeEngine::check_q4_weight_spec(DType::FP16, None, 64, 256, "t").is_err());

        // Config validation refuses blocks=0, rows=0, simdgroups=0, and rows>32 without subgroups.
        let valid = Q4FastConfig {
            rows: 4,
            simdgroups: 2,
            blocks: 1,
            subgroup: false,
            group: 256,
        };
        assert!(ComputeEngine::check_q4_fast_config(valid, false, "t").is_ok());
        assert!(ComputeEngine::check_q4_fast_config(
            Q4FastConfig { blocks: 0, ..valid },
            true,
            "t"
        )
        .is_err());
        assert!(
            ComputeEngine::check_q4_fast_config(Q4FastConfig { rows: 0, ..valid }, true, "t")
                .is_err()
        );
        assert!(ComputeEngine::check_q4_fast_config(
            Q4FastConfig {
                simdgroups: 0,
                ..valid
            },
            true,
            "t"
        )
        .is_err());
        assert!(ComputeEngine::check_q4_fast_config(
            Q4FastConfig {
                rows: 64,
                subgroup: false,
                ..valid
            },
            false,
            "t"
        )
        .is_err());
        assert!(ComputeEngine::check_q4_fast_config(
            Q4FastConfig {
                rows: 64,
                subgroup: true,
                ..valid
            },
            false,
            "t"
        )
        .is_err());
        assert!(ComputeEngine::check_q4_fast_config(
            Q4FastConfig {
                rows: 64,
                subgroup: true,
                ..valid
            },
            true,
            "t"
        )
        .is_ok());
    }

    #[test]
    fn single_and_few_row_variants_validate_in_uniform_and_immediates_forms() {
        for subgroup in [false, true] {
            for (rows, group) in [(4, 64), (8, 64), (4, 32), (8, 256)] {
                let c = Q4FastConfig {
                    rows,
                    simdgroups: 2,
                    blocks: 1,
                    subgroup,
                    group,
                };
                let single = source(c);
                validate(&single, subgroup);
                validate(&immediate_params(&single), subgroup);
                for m in [2, 4, MAX_ROWS] {
                    let multi = rows_source(c, m);
                    validate(&multi, subgroup);
                    validate(&immediate_params(&multi), subgroup);
                }
            }
        }
    }

    #[test]
    fn the_written_out_shader_validates() {
        for columns in [2, 4] {
            let src = open_source(columns);
            for src in [immediate_params(&src), src] {
                let module = naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .subgroup_stages(naga::valid::ShaderStages::COMPUTE)
                .subgroup_operations(naga::valid::SubgroupOperationSet::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            }
        }
    }
}
