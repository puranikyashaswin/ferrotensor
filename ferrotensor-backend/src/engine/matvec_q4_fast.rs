//! The 4-bit matvec for groups of 64, one simdgroup per few columns (see
//! matvec_q4_fast.wgsl): the product of every 4-bit linear layer when
//! decoding one token.

use super::{grid, immediate_params, uniform, ComputeEngine, Kernel};
use crate::kernel_timing::KernelLabel;
use crate::{DType, UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

const TEMPLATE: &str = include_str!("../shaders/matvec_q4_fast.wgsl");
const ROWS_TEMPLATE: &str = include_str!("../shaders/matvec_q4_rows.wgsl");

/// The most rows one dispatch of the few-row kernel takes: its sums stay in
/// registers, `rows * columns per simdgroup` of them per thread.
pub(super) const MAX_ROWS: u32 = 8;

/// Threads of a simdgroup, fixed by the shader (Apple GPUs).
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
    /// False when `FERROTENSOR_Q4_MATVEC=old` keeps the router on the
    /// one-word-per-thread kernel, read once when the engine is built.
    enabled: bool,
}

impl Q4Fast {
    pub(super) fn new() -> Self {
        Self {
            kernels: Mutex::new(HashMap::new()),
            row_kernels: Mutex::new(HashMap::new()),
            enabled: std::env::var("FERROTENSOR_Q4_MATVEC").map_or(true, |v| v != "old"),
        }
    }
}

/// Whether the fast kernel takes a `[k, n]` weight of `dtype` with groups of `group`.
pub(super) fn routes(dtype: DType, group: Option<usize>, k: u32) -> bool {
    dtype == DType::Q4 && group == Some(64) && k.is_multiple_of(64)
}

/// The WGSL of the variant `c`.
pub(super) fn source(c: Q4FastConfig) -> String {
    let (args, shared, reduce) = if c.subgroup {
        (
            "    @builtin(subgroup_invocation_id) sg_id: u32,".to_string(),
            String::new(),
            "\
    for (var r = 0u; r < MQF_R; r++) {
        let s = subgroupAdd(acc[r]);
        if (sg_id == 0u && col0 + r < n) {
            mqf_out[col0 + r] = s;
        }
    }"
            .to_string(),
        )
    } else {
        (
            String::new(),
            format!(
                "var<workgroup> mqf_red: array<f32, {}>;",
                c.simdgroups * c.rows * 33
            ),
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
    }"
            .to_string(),
        )
    };
    TEMPLATE
        .replace("\r\n", "\n")
        .replace("%R%", &c.rows.to_string())
        .replace("%SG%", &c.simdgroups.to_string())
        .replace("%NV%", &c.blocks.to_string())
        .replace("%THREADS%", &(c.simdgroups * LANES).to_string())
        .replace("%ARGS%", &args)
        .replace("%SHARED%", &shared)
        .replace("%REDUCE%", &reduce)
}

/// The WGSL of the few-row variant of `c` for `m` rows.
pub(super) fn rows_source(c: Q4FastConfig, m: u32) -> String {
    let acc = m * c.rows;
    let (args, shared, reduce) = if c.subgroup {
        (
            "    @builtin(subgroup_invocation_id) sg_id: u32,".to_string(),
            String::new(),
            "\
    for (var m = 0u; m < MQR_M; m++) {
        for (var r = 0u; r < MQR_R; r++) {
            let s = subgroupAdd(acc[m * MQR_R + r]);
            if (sg_id == 0u && col0 + r < n) {
                mqr_out[(row0 + m) * n + col0 + r] = s;
            }
        }
    }"
            .to_string(),
        )
    } else {
        (
            String::new(),
            format!(
                "var<workgroup> mqr_red: array<f32, {}>;",
                c.simdgroups * c.rows * 33
            ),
            "\
    for (var m = 0u; m < MQR_M; m++) {
        for (var r = 0u; r < MQR_R; r++) {
            mqr_red[(sg * MQR_R + r) * 33u + lane] = acc[m * MQR_R + r];
        }
        workgroupBarrier();
        if (lane < MQR_R && col0 + lane < n) {
            var sum = 0.0;
            for (var t = 0u; t < 32u; t++) {
                sum += mqr_red[(sg * MQR_R + lane) * 33u + t];
            }
            mqr_out[(row0 + m) * n + col0 + lane] = sum;
        }
        workgroupBarrier();
    }"
            .to_string(),
        )
    };
    ROWS_TEMPLATE
        .replace("\r\n", "\n")
        .replace("%R%", &c.rows.to_string())
        .replace("%SG%", &c.simdgroups.to_string())
        .replace("%M%", &m.to_string())
        .replace("%ACC%", &acc.to_string())
        .replace("%THREADS%", &(c.simdgroups * LANES).to_string())
        .replace("%ARGS%", &args)
        .replace("%SHARED%", &shared)
        .replace("%REDUCE%", &reduce)
}

impl ComputeEngine {
    /// Whether this device runs the subgroup variants of the fast 4-bit matvec.
    #[doc(hidden)]
    pub fn q4_fast_subgroups(&self, ctx: &WgpuContext) -> bool {
        ctx.device.features().contains(wgpu::Features::SUBGROUP)
            && ctx.adapter.get_info().backend == wgpu::Backend::Metal
    }

    /// The variant the router picks for `n` columns on this device.
    // Measured on an Apple M2 (5 December 2026, examples/q4_matvec_bench): 4
    // columns per simdgroup with subgroupAdd reach 77 to 87 GB/s of GPU time
    // on the dense projections and the LM-head chunks; without subgroup
    // operations 8 columns hide the slower reduction on wide products.
    #[doc(hidden)]
    pub fn q4_fast_config(&self, ctx: &WgpuContext, n: u32) -> Q4FastConfig {
        let subgroup = self.q4_fast_subgroups(ctx);
        Q4FastConfig {
            rows: if subgroup || n < 4096 { 4 } else { 8 },
            simdgroups: 2,
            blocks: 1,
            subgroup,
        }
    }

    /// Whether the router sends a one-row product with this 4-bit `b` to the fast kernel.
    // Metal on an Apple GPU only: the kernel is measured nowhere else.
    pub(super) fn q4_fast_routes(&self, ctx: &WgpuContext, b: &UnifiedTensor, k: u32) -> bool {
        self.q4_fast.enabled
            && routes(b.dtype, b.q4_group().map(|g| g.size()), k)
            && ctx.adapter.get_info().backend == wgpu::Backend::Metal
            && ctx.adapter.get_info().name.starts_with("Apple")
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

    /// Records `out[1, N] = a[1, K] @ b[K, N]` for a 4-bit `b` with groups of
    /// 64 through variant `c`. The caller checks [`routes`] and that `c`
    /// divides its work into whole simdgroups.
    #[doc(hidden)]
    pub fn matvec_q4_fast_with(
        &self,
        ctx: &WgpuContext,
        c: Q4FastConfig,
        (k, n): (u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
    ) {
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
}

impl ComputeEngine {
    /// Whether the router sends a product of `m` rows with this 4-bit `b` to
    /// the few-row kernel.
    pub(super) fn q4_rows_routes(
        &self,
        ctx: &WgpuContext,
        b: &UnifiedTensor,
        (m, k): (u32, u32),
        max_rows: u32,
    ) -> bool {
        (2..=max_rows).contains(&m) && self.q4_fast_routes(ctx, b, k)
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

    /// Records `out[M, N] = a[M, K] @ b[K, N]` for a 4-bit `b` with groups of
    /// 64 and `M` rows from 2 to `MAX_ROWS`: each row has the sums of the
    /// one-row kernel in the same order, and `b` is read once for all of them.
    pub(super) fn matvec_q4_rows(
        &self,
        ctx: &WgpuContext,
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
    ) {
        let config = self.q4_fast_config(ctx, n);
        let rows = MAX_ROWS;
        let mut row0 = 0;
        while row0 < m {
            let take = (m - row0).min(rows);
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
}
