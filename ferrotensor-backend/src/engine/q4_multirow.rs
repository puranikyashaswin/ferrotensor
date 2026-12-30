//! The multi-row matvec for 4-bit weights: two to sixteen rows of activations,
//! with every code unpacked once for all the rows (see
//! matvec_multirow_q4.wgsl). It is the 4-bit form of the kernels in
//! multirow.rs. No GPU has timed it, so the router does not use it:
//! `matmul_bench --q4-blocks` and the tests call it.

use super::multirow::MAX_ROWS;
use super::{grid, immediate_params, uniform, ComputeEngine, Kernel};
use crate::kernel_timing::KernelLabel;
use crate::{DType, UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

const TEMPLATE: &str = include_str!("../shaders/matvec_multirow_q4.wgsl");

/// Threads of a workgroup.
const THREADS: u32 = 256;

/// The output columns a workgroup can cover. Fewer columns give a narrow
/// product more workgroups.
const COLS: [u32; 3] = [8, 16, 32];

/// Group sizes the shader reads: a block of 32 codes has one scale.
const GROUPS: [usize; 4] = [32, 64, 128, 256];

/// A compiled variant: columns per workgroup, rows, and weights per group.
type Key = (u32, u32, u32);

/// The compiled variants of one engine; `None` is one this device refused.
#[derive(Default)]
pub(super) struct Q4MultiRow {
    kernels: Mutex<HashMap<Key, Option<Arc<Kernel>>>>,
}

/// The accumulators of `m` rows, named so that none is indexed at run time.
fn decls(m: u32) -> String {
    (0..m)
        .map(|i| format!("    var a{i} = 0.0;"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The 32 weights of a block, four in each of `q0` to `q7`.
fn weights() -> String {
    let mut lines = Vec::new();
    for (j, c) in ["x", "y", "z", "w"].into_iter().enumerate() {
        for (half, shift) in [(0, ""), (1, " >> 16u")] {
            lines.push(format!(
                "            let q{} = fma(mq4_low(even.{c}{shift}, odd.{c}{shift}), vec4<f32>(sm.x), lowest);",
                2 * j + half
            ));
        }
    }
    lines.join("\n")
}

/// The products of the block with each of the `m` rows of x.
fn block(m: u32) -> String {
    let mut lines = Vec::new();
    for i in 0..m {
        lines.push(format!("            let x{i} = {i}u * kv + xi;"));
        let dots: Vec<String> = (0..8)
            .map(|j| format!("dot(q{j}, mq4_x[x{i} + {j}u])"))
            .collect();
        lines.push(format!("            a{i} += {};", dots.join(" + ")));
    }
    lines.join("\n")
}

/// The sums into workgroup memory, one barrier, then the slices of every column
/// added in slice order. Thread row `y` takes the rows `y`, `y + MQ4_SLICES`, ...
fn reduce(m: u32) -> String {
    let mut lines: Vec<String> = (0..m)
        .map(|i| format!("    mq4_part[({i}u * MQ4_SLICES + lid.y) * MQ4_COLS + lid.x] = a{i};"))
        .collect();
    lines.push(format!(
        "    workgroupBarrier();
    for (var i = lid.y; i < {m}u; i += MQ4_SLICES) {{
        if (col < n) {{
            var sum = 0.0;
            for (var s = 0u; s < MQ4_SLICES; s++) {{
                sum += mq4_part[(i * MQ4_SLICES + s) * MQ4_COLS + lid.x];
            }}
            mq4_out[i * n + col] = sum;
        }}
    }}"
    ));
    lines.join("\n")
}

/// The WGSL for `cols` columns per workgroup, `m` rows and groups of `group`.
fn source((cols, m, group): Key) -> String {
    TEMPLATE
        .replace("\r\n", "\n")
        .replace("%COLS%", &cols.to_string())
        .replace("%SLICES%", &(THREADS / cols).to_string())
        .replace("%LG%", &group.trailing_zeros().to_string())
        .replace("%PART%", &(m * THREADS).to_string())
        .replace("%DECLS%", &decls(m))
        .replace("%WEIGHTS%", &weights())
        .replace("%BLOCK%", &block(m))
        .replace("%REDUCE%", &reduce(m))
}

/// Builds the kernel, or returns why the device refused it.
fn compile(ctx: &WgpuContext, immediates: bool, key: Key) -> Result<Kernel, String> {
    let mut src = source(key);
    if immediates {
        src = immediate_params(&src);
    }
    let module = ctx.catch_errors(|| {
        ctx.shader_checks()
            .module(&ctx.device, "matvec_multirow_q4", src)
    })?;
    ctx.catch_errors(|| Kernel::new(ctx, &module, "matvec_multirow_q4"))
}

impl ComputeEngine {
    /// Records `out[M, N] = a[M, K] @ b[K, N]` for a plainly stored 4-bit `b`
    /// with `cols` output columns per workgroup (8, 16 or 32).
    ///
    /// # Errors
    ///
    /// A message when the kernel does not take this product or this device
    /// cannot run it; nothing is recorded then.
    #[doc(hidden)]
    pub fn matvec_q4_multirow_with(
        &self,
        ctx: &WgpuContext,
        cols: u32,
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
    ) -> Result<(), String> {
        let group = b.q4_group().map_or(0, |g| g.size());
        if b.dtype != DType::Q4
            || !GROUPS.contains(&group)
            || !(k as usize).is_multiple_of(group)
            || !(2..=MAX_ROWS).contains(&m)
            || !COLS.contains(&cols)
        {
            return Err(format!(
                "the 4-bit multi-row matvec takes 2 to {MAX_ROWS} rows, {COLS:?} columns and a 4-bit weight in groups of {GROUPS:?} that divide K, got {m} rows, {cols} columns, {:?} in groups of {group}, K {k}",
                b.dtype
            ));
        }
        if THREADS > self.small_m_max_threads || 4 * THREADS * m > self.small_m_max_bytes {
            return Err("this device cannot run the 4-bit multi-row matvec".into());
        }
        let key = (cols, m, group as u32);
        let kernel = self
            .q4_multirow
            .kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(key)
            .or_insert_with(|| match compile(ctx, self.immediates, key) {
                Ok(kernel) => Some(Arc::new(kernel)),
                Err(e) => {
                    log::warn!("the 4-bit multi-row matvec {key:?} is off: {e}");
                    None
                }
            })
            .clone()
            .ok_or("this device refused the 4-bit multi-row matvec")?;
        let params = uniform(ctx, bytemuck::cast_slice(&[k, n, 0, 0]));
        let label = KernelLabel {
            entry: "matvec_multirow_q4",
            layout: "a@b",
            size_class: "m<=16",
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
            ],
            grid(n.div_ceil(cols)),
        );
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn every_variant_validates_in_uniform_and_immediates_forms() {
        for cols in COLS {
            for m in 2..=MAX_ROWS {
                for group in GROUPS {
                    let src = source((cols, m, group as u32));
                    assert!(!src.contains('%'), "a marker is left:\n{src}");
                    for src in [immediate_params(&src), src] {
                        let module = naga::front::wgsl::parse_str(&src)
                            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                        naga::valid::Validator::new(
                            naga::valid::ValidationFlags::all(),
                            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                                | naga::valid::Capabilities::IMMEDIATES,
                        )
                        .validate(&module)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    }
                }
            }
        }
    }
}
