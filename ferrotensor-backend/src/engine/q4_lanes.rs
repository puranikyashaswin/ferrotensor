//! The product of 1 to 4 rows with a 4-bit weight in groups of 64 on an Apple
//! GPU (see q4_lanes.wgsl): a small dispatch prepares the input, then one takes
//! all rows. The input is rounded to 11 bits, so the error is near 6e-4 of the
//! output's root mean square; the f32 kernels are near 1e-6.

use super::act16::assert_no_f16;
use super::matvec_q4_fast::{apple_subgroups, routes};
use super::{immediate_params, uniform, ComputeEngine, Kernel};
use crate::kernel_timing::KernelLabel;
use crate::shader_checks::ShaderChecks;
use crate::{DType, UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, PoisonError};

const TEMPLATE: &str = include_str!("../shaders/q4_lanes.wgsl");
const PREPARE_TEMPLATE: &str = include_str!("../shaders/q4_lanes_prepare.wgsl");

/// The most rows of a product: their sums stay in registers.
const MAX_ROWS: u32 = 4;
/// Threads of a simdgroup, fixed by the shader (Apple GPUs).
const LANES: u32 = 32;

/// How the threads of a workgroup share a product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[doc(hidden)]
pub struct Q4LaneConfig {
    /// Columns of one team of threads.
    pub columns: u32,
    /// Threads that share the K of a column: 4 or 16.
    pub team: u32,
    /// Simdgroups that split K between them.
    pub split: u32,
    /// Simdgroups (or, split, sets of them) with columns of their own.
    pub simdgroups: u32,
}

impl Q4LaneConfig {
    const fn new(columns: u32, team: u32, split: u32, simdgroups: u32) -> Self {
        Self {
            columns,
            team,
            split,
            simdgroups,
        }
    }

    fn columns_per_group(self) -> u32 {
        self.columns * (LANES / self.team) * self.simdgroups
    }
}

/// A full part of the output matrix.
const WIDE: (u32, u32) = (2048, 65536);
/// The fewest columns that count as a part of the output matrix.
const WIDE_COLUMNS: u32 = 16384;

/// The sizes `(K, N)` the kernel is measured on, each with its best layout on an
/// Apple M2 (22 December 2026): the dense 4-bit matrices of Qwen4-35B-A3B. One
/// layout serves 1 and 4 rows. The output matrix comes in parts of up to 65536
/// columns, and the last part has what is left; see [`layout`].
const LAYOUTS: [((u32, u32), Q4LaneConfig); 8] = [
    ((256, 8192), Q4LaneConfig::new(1, 4, 1, 1)),
    ((512, 2048), Q4LaneConfig::new(1, 4, 2, 1)),
    ((2048, 512), Q4LaneConfig::new(2, 16, 2, 1)),
    ((2048, 4096), Q4LaneConfig::new(2, 16, 2, 1)),
    ((2048, 8192), Q4LaneConfig::new(4, 16, 2, 1)),
    (WIDE, Q4LaneConfig::new(4, 16, 2, 1)),
    ((4096, 2048), Q4LaneConfig::new(4, 16, 2, 2)),
    ((8192, 256), Q4LaneConfig::new(2, 16, 2, 1)),
];

/// The layout for a `[k, n]` weight, `None` for a size that is not measured. A
/// narrower or wider part of the output matrix takes the layout of a full one:
/// it only changes how many workgroups run.
fn layout(k: u32, n: u32) -> Option<Q4LaneConfig> {
    let find = |wanted: (u32, u32)| {
        LAYOUTS
            .iter()
            .find_map(|&(size, config)| (size == wanted).then_some(config))
    };
    if k == WIDE.0 && n >= WIDE_COLUMNS {
        return find(WIDE).filter(|c| n.is_multiple_of(c.columns_per_group()));
    }
    find((k, n))
}

/// The compiled variants of one engine, by layout and rows.
#[derive(Default)]
pub(super) struct Q4Lanes {
    kernels: Mutex<HashMap<(Q4LaneConfig, u32), Arc<Kernel>>>,
    prepare: Mutex<HashMap<u32, Arc<Kernel>>>,
    /// The open [`Q4LaneRows`].
    passes: AtomicUsize,
}

/// While this lives, products of 2 to 4 rows with a 4-bit weight of a measured
/// size take the lane kernel; see [`ComputeEngine::q4_lane_rows`].
#[derive(Debug)]
pub struct Q4LaneRows<'a>(&'a AtomicUsize);

impl Drop for Q4LaneRows<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Relaxed);
    }
}

/// The input of a product as the kernel reads it.
struct Q4LaneInput {
    /// `M * K` halves.
    tiles: UnifiedTensor,
    /// 4 floats per group of 64 inputs and row.
    sums: UnifiedTensor,
    rows: u32,
    k: u32,
}

/// The lines `f` writes for every pair below `(a, b)`.
fn lines(a: u32, b: u32, f: impl Fn(&mut String, u32, u32)) -> String {
    let mut out = String::new();
    for i in 0..a {
        for j in 0..b {
            f(&mut out, i, j);
        }
    }
    out
}

/// The body of the kernel for `m` rows, without its `enable` line.
#[expect(
    clippy::let_underscore_must_use,
    reason = "writing into a String cannot fail"
)]
fn source(c: Q4LaneConfig, m: u32) -> String {
    let r = c.columns;
    let groups = lines(r, 1, |s, r, _| {
        let _ = writeln!(s, "        let at{r} = ((col0 + {r}u) * k >> 6u) + g;");
    });
    let zeros = lines(m, r, |s, m, r| {
        let _ = writeln!(s, "        var t{m}_{r} = 0.0;");
    });
    let load = lines(m, 4, |s, m, v| {
        let _ = writeln!(
            s,
            "            let x{m}_{v} = ql_x[((g * 4u + j) * QL_M + {m}u) * 4u + {v}u];"
        );
    });
    let step = lines(r, 1, |s, r, _| {
        let _ = writeln!(
            s,
            "            {{
                let q = ql_w[at{r} * 4u + j];
                let u = q >> vec2<u32>(8u);
                let c0 = ql_halves((q & vec2<u32>(0x000F000Fu)) | vec2<u32>(0x64006400u));
                let c1 = ql_halves((q & vec2<u32>(0x00F000F0u)) | vec2<u32>(0x54005400u));
                let c2 = ql_halves((u & vec2<u32>(0x000F000Fu)) | vec2<u32>(0x64006400u));
                let c3 = ql_halves((u & vec2<u32>(0x00F000F0u)) | vec2<u32>(0x54005400u));"
        );
        for m in 0..m {
            let _ = writeln!(
                s,
                "                t{m}_{r} += dot(c0, vec4<f32>(x{m}_0)) + dot(c1, vec4<f32>(x{m}_1)) \
                 + dot(c2, vec4<f32>(x{m}_2)) + dot(c3, vec4<f32>(x{m}_3));"
            );
        }
        let _ = writeln!(s, "            }}");
    });
    let sums = lines(m, 1, |s, m, _| {
        let _ = writeln!(s, "        let s{m} = ql_sums[g * QL_M + {m}u];");
    });
    let scale = lines(r, 1, |s, r, _| {
        let _ = writeln!(
            s,
            "        let sm{r} = unpack2x16float(ql_s[scales + at{r}]);"
        );
        for m in 0..m {
            let _ = writeln!(
                s,
                "        a{m}_{r} += sm{r}.x * ((t{m}_{r} - s{m}.y) * s{m}.z) + sm{r}.y * s{m}.x;"
            );
        }
    });
    let mut store = lines(m, r, |s, m, r| {
        let _ = if c.split == 1 {
            writeln!(
                s,
                "    {{ let t = ql_team(a{m}_{r}); if (member == 0u) \
                 {{ ql_out[{m}u * n + col0 + {r}u] = t; }} }}"
            )
        } else {
            writeln!(
                s,
                "    {{ let t = ql_team(a{m}_{r}); if (lane % QL_TEAM == 0u) \
                 {{ ql_red[((sg * QL_TEAMS + team) * QL_R + {r}u) * QL_M + {m}u] = t; }} }}"
            )
        };
    });
    let mut shared = String::new();
    if c.split > 1 {
        let slots = c.simdgroups * c.split * (LANES / c.team) * r * m;
        shared = format!("var<workgroup> ql_red: array<f32, {slots}>;");
        store.push_str("    workgroupBarrier();\n    if (member != 0u) { return; }\n");
        store.push_str(&lines(m, r, |s, m, r| {
            let parts: Vec<String> = (0..c.split)
                .map(|part| {
                    format!(
                        "ql_red[(((sg + {part}u) * QL_TEAMS + team) * QL_R + {r}u) * QL_M + {m}u]"
                    )
                })
                .collect();
            let _ = writeln!(
                s,
                "    ql_out[{m}u * n + col0 + {r}u] = {};",
                parts.join(" + ")
            );
        }));
    }
    let quad = "    t += quadSwapX(t);\n    t += quadSwapY(t);";
    let team_sum = if c.team == 16 {
        format!("    t += subgroupShuffleXor(t, 8u);\n    t += subgroupShuffleXor(t, 4u);\n{quad}")
    } else {
        quad.to_string()
    };
    let acc = lines(m, r, |s, m, r| {
        let _ = writeln!(s, "    var a{m}_{r} = 0.0;");
    });
    TEMPLATE
        .replace("\r\n", "\n")
        .replace("%M%", &m.to_string())
        .replace("%R%", &r.to_string())
        .replace("%TEAM%", &c.team.to_string())
        .replace("%SPLIT%", &c.split.to_string())
        .replace("%SG%", &c.simdgroups.to_string())
        .replace("%THREADS%", &(c.simdgroups * c.split * LANES).to_string())
        .replace("%SHARED%", &shared)
        .replace("%TEAM_SUM%", &team_sum)
        .replace("%SUMS%", &acc)
        .replace("%GROUP%", &(groups + &zeros))
        .replace("%STEP%", &(load + &step))
        .replace("%SCALE%", &(sums + &scale))
        .replace("%STORE%", &store)
}

/// The body of the preparation for `m` rows, without its `enable` line.
fn prepare_source(m: u32) -> String {
    PREPARE_TEMPLATE
        .replace("\r\n", "\n")
        .replace("%M%", &m.to_string())
}

/// `body` as a module; the parameters may move to immediates, and `enable`
/// has to stay in front of them.
fn module_source(body: &str, immediates: bool) -> String {
    if immediates {
        format!("enable f16;\n{}", immediate_params(body))
    } else {
        format!("enable f16;\n{body}")
    }
}

/// The pipeline of `entry_point` without the zeroing of workgroup memory: the
/// teams write every slot of the shared sums before the barrier in front of the
/// only reads, and zeroing costs more than some of the products.
fn unzeroed(ctx: &WgpuContext, module: &wgpu::ShaderModule, entry_point: &'static str) -> Kernel {
    let checks = ShaderChecks {
        zero_workgroup_memory: false,
        ..ctx.shader_checks()
    };
    let pipeline = Arc::new(
        ctx.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout: None,
                module,
                entry_point: Some(entry_point),
                compilation_options: checks.compilation_options(),
                cache: None,
            }),
    );
    let layout = pipeline.get_bind_group_layout(0);
    Kernel {
        pipeline,
        layout,
        entry_point,
        exact_sizes: super::needs_exact_size(entry_point),
    }
}

impl ComputeEngine {
    /// The layout of the lane kernel for `m` rows of a 4-bit `b[k, n]`: `None`
    /// for other GPUs, sizes and groups, which run the kernels of
    /// matvec_q4_fast.rs.
    #[doc(hidden)]
    pub fn q4_lanes_config(
        &self,
        ctx: &WgpuContext,
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
    ) -> Option<Q4LaneConfig> {
        let config = layout(k, n)?;
        let fits = (1..=MAX_ROWS).contains(&m)
            && a.dtype == DType::FP32
            && out.dtype == DType::FP32
            && routes(b.dtype, b.q4_group().map(|g| g.size()), k)
            && apple_subgroups(ctx)
            && ctx.device.features().contains(wgpu::Features::SHADER_F16);
        fits.then_some(config)
    }

    /// Sends the products of a pass of `rows` tokens to the lane kernel until
    /// the result is dropped: 2 to 4 rows then read a weight once, at 0.9 to
    /// 1.3 times the time of one row, where the f32 kernels take as long as
    /// row by row. `None` for another number of rows: the f32 kernels then give
    /// a row the same bits for less, one row at a time.
    ///
    /// The input is rounded to 11 bits, so no other caller gets these kernels
    /// unasked.
    pub fn q4_lane_rows(&self, rows: usize) -> Option<Q4LaneRows<'_>> {
        (2..=MAX_ROWS as usize).contains(&rows).then(|| {
            let passes = &self.q4_lanes.passes;
            passes.fetch_add(1, Relaxed);
            Q4LaneRows(passes)
        })
    }

    /// The layout of the lane kernel if the router takes it for this product: 2
    /// to 4 rows of a measured size inside [`q4_lane_rows`](Self::q4_lane_rows).
    pub(super) fn q4_lanes_routes(
        &self,
        ctx: &WgpuContext,
        dims: (u32, u32, u32),
        buffers: [&UnifiedTensor; 3],
    ) -> Option<Q4LaneConfig> {
        let is_open = self.q4_lanes.passes.load(Relaxed) > 0;
        (is_open && dims.0 > 1)
            .then(|| self.q4_lanes_config(ctx, dims, buffers))
            .flatten()
    }

    fn q4_lanes_kernel(&self, ctx: &WgpuContext, c: Q4LaneConfig, m: u32) -> Arc<Kernel> {
        let mut cache = self
            .q4_lanes
            .kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(cache.entry((c, m)).or_insert_with(|| {
            let src = module_source(&source(c, m), self.immediates);
            let module = ctx
                .shader_checks()
                .module(&ctx.device, "matvec_q4_lanes", src);
            Arc::new(unzeroed(ctx, &module, "matvec_q4_lanes"))
        }))
    }

    /// Records the preparation of `a[rows, k]`.
    fn q4_lanes_prepare(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        (rows, k): (u32, u32),
    ) -> Q4LaneInput {
        let kernel = {
            let mut cache = self
                .q4_lanes
                .prepare
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            Arc::clone(cache.entry(rows).or_insert_with(|| {
                let src = module_source(&prepare_source(rows), self.immediates);
                let module = ctx
                    .shader_checks()
                    .module(&ctx.device, "q4_lanes_prepare", src);
                Arc::new(Kernel::new(ctx, &module, "q4_lanes_prepare"))
            }))
        };
        let groups = (k / 64 * rows) as usize;
        let input = Q4LaneInput {
            tiles: UnifiedTensor::empty(ctx, &[groups * 32]),
            sums: UnifiedTensor::empty(ctx, &[groups * 4]),
            rows,
            k,
        };
        let params = uniform(ctx, bytemuck::cast_slice(&[k, 0, 0, 0]));
        self.run_labeled(
            ctx,
            &kernel,
            KernelLabel {
                entry: kernel.entry_point,
                layout: "a",
                size_class: "m<=4",
            },
            &[
                (0, a.buffer()),
                (1, input.tiles.buffer()),
                (2, input.sums.buffer()),
                (3, &params),
            ],
            ((groups as u32).div_ceil(LANES), 1, 1),
        );
        input
    }

    /// Records `out[M, N] = a[M, K] @ b[K, N]` with layout `c` for the `a` that
    /// `input` was made of.
    fn q4_lanes_product(
        &self,
        ctx: &WgpuContext,
        c: Q4LaneConfig,
        input: &Q4LaneInput,
        n: u32,
        [b, out]: [&UnifiedTensor; 2],
    ) {
        let kernel = self.q4_lanes_kernel(ctx, c, input.rows);
        let params = uniform(ctx, bytemuck::cast_slice(&[input.k, n, 4, 0]));
        self.run_labeled(
            ctx,
            &kernel,
            KernelLabel {
                entry: kernel.entry_point,
                layout: "a@b",
                size_class: "m<=4",
            },
            &[
                (0, input.tiles.buffer()),
                (1, b.buffer()),
                (2, out.buffer()),
                (3, &params),
                (4, b.buffer()),
                (5, input.sums.buffer()),
            ],
            (n / c.columns_per_group(), 1, 1),
        );
    }

    /// Records `out[M, N] = a[M, K] @ b[K, N]` with the layout `c` that
    /// [`q4_lanes_config`](Self::q4_lanes_config) gave for it.
    #[doc(hidden)]
    pub fn matmul_q4_lanes(
        &self,
        ctx: &WgpuContext,
        c: Q4LaneConfig,
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
    ) {
        assert_no_f16("matmul_q4_lanes", [("a", a), ("out", out)]);
        let input = self.q4_lanes_prepare(ctx, a, (m, k));
        self.q4_lanes_product(ctx, c, &input, n, [b, out]);
    }
}

#[cfg(test)]
#[allow(clippy::panic)] // a test may panic
mod tests {
    use super::{layout, module_source, prepare_source, source, LANES, LAYOUTS, MAX_ROWS};

    #[test]
    fn every_layout_covers_its_matrix_with_whole_teams() {
        for ((k, n), c) in LAYOUTS {
            assert_eq!(layout(k, n), Some(c), "{k}x{n} is in the table once");
            assert_eq!(k % (64 * c.team * c.split), 0, "{k}x{n}: groups of a team");
            assert_eq!(n % c.columns_per_group(), 0, "{k}x{n}: columns");
            assert!([4, 16].contains(&c.team), "{k}x{n}: team");
            assert!(
                c.simdgroups * c.split * LANES <= 256,
                "{k}x{n}: more threads than every WebGPU device has"
            );
        }
        // The last part of 248320 columns, and other widths of a part.
        for n in [51712, 62080, 66560] {
            assert_eq!(layout(2048, n), layout(2048, 65536), "{n} columns");
        }
        assert_eq!(layout(2048, 65540), None);
        assert_eq!(layout(2048, 2048), None);
        assert_eq!(layout(8192, 2048), None);
    }

    #[test]
    fn the_shaders_validate_with_uniforms_and_with_immediates() {
        let mut bodies: Vec<String> = (1..=MAX_ROWS).map(prepare_source).collect();
        for (_, c) in LAYOUTS {
            bodies.extend((1..=MAX_ROWS).map(|m| source(c, m)));
        }
        for body in bodies {
            for immediates in [false, true] {
                let src = module_source(&body, immediates);
                let module = naga::front::wgsl::parse_str(&src)
                    .unwrap_or_else(|e| panic!("WGSL parse error:\n{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(
                    naga::valid::ValidationFlags::all(),
                    naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|e| panic!("WGSL validation error:\n{}", e.emit_to_string(&src)));
            }
        }
    }
}
