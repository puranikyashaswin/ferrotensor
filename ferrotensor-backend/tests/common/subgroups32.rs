//! Whether the tests of the kernels for simdgroups of 32 threads run here.

use ferrotensor_backend::{ComputeEngine, WgpuContext};

/// `false` with a line that says why, on a device that does not get them.
pub fn run(ctx: &WgpuContext, engine: &ComputeEngine) -> bool {
    let open = engine.runs_subgroups_of_32(ctx);
    if !open {
        let p = ctx.profile();
        eprintln!(
            "skipped: {}, subgroups of {} to {} threads, FERROTENSOR_SUBGROUP32 {}",
            ctx.adapter_info(),
            p.subgroup_min_size,
            p.subgroup_max_size,
            if ctx.subgroup32() { "on" } else { "off" }
        );
    }
    open
}
