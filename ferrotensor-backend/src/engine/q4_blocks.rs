//! Products against a 4-bit weight whose codes stand in blocks (see
//! [`UnifiedTensor::from_q4_words_in_blocks`]).
//!
//! The kernels on cooperative matrices that multiply codes read the blocks of a weight as
//! they read its rows, only from other places (`coop/codes.rs`). The kernel here takes a
//! single row, and every row where those are off.

use super::{immediate_params, uniform, Arg, ComputeEngine, Epilogue, Kernel};
use crate::q4::BLOCK;
use crate::{UnifiedTensor, WgpuContext};
use std::sync::{Arc, PoisonError};

/// Slices of K a workgroup takes at most, 32 threads each.
// More threads in flight read more memory at once: 16 slices of the 104 columns of blocks
// of Muse Glimmer 1.5's smallest products are 53,000 threads.
const SLICES: u32 = 16;

/// The WGSL of the kernel for groups of `1 << lg` codes, entry point `matvec_q4_blocks`.
fn source(lg: u32, slices: u32) -> String {
    include_str!("../shaders/matvec_q4_blocks.wgsl")
        .replace("{{LG}}", &lg.to_string())
        .replace("{{SLICES}}", &slices.to_string())
}

impl ComputeEngine {
    /// Whether 4-bit weights are better stored in blocks on this device: it multiplies
    /// their codes on cooperative matrices.
    pub fn q4_in_blocks_ready(&self) -> bool {
        self.coop_matmul_active() && self.coop_multiplies_codes()
    }

    /// Records `out[M, N] = alpha * a[M, K] @ b[K, N] + beta * out` for a weight `b` in
    /// blocks, row by row.
    pub(super) fn matvec_q4_blocks(
        &self,
        ctx: &WgpuContext,
        (m, k, n): (u32, u32, u32),
        [a, b, out]: [&UnifiedTensor; 3],
        ep: Epilogue,
    ) {
        let lg = b.q4_group().map_or(6, |g| g.size().trailing_zeros());
        let kernel = {
            let mut cache = self
                .q4_blocks
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            Arc::clone(cache.entry(lg).or_insert_with(|| {
                let slices = SLICES.min(ctx.profile().max_workgroup_threads / 32).max(1);
                let mut src = source(lg, slices);
                if self.immediates {
                    src = immediate_params(&src);
                }
                let module = ctx
                    .shader_checks()
                    .module(&ctx.device, "matvec_q4_blocks", src);
                Arc::new(Kernel::new(ctx, &module, "matvec_q4_blocks"))
            }))
        };
        let words = [k, n, ep.alpha.to_bits(), ep.beta.to_bits()];
        let params = uniform(ctx, bytemuck::cast_slice(&words));
        let entries: [(u32, &dyn Arg); 5] = [
            (0, a.buffer()),
            (1, b.buffer()),
            (2, out.buffer()),
            (3, &params),
            (4, b.buffer()),
        ];
        self.run(ctx, &kernel, &entries, (n / BLOCK as u32, m, 1));
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    #[test]
    fn the_kernel_is_valid_for_every_group_and_width() {
        for lg in 6..=8 {
            for slices in [1, 8, 16] {
                let src = super::source(lg, slices);
                assert!(!src.contains("{{"), "{src}");
                for src in [src.clone(), super::immediate_params(&src)] {
                    let module = naga::front::wgsl::parse_str(&src)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::IMMEDIATES
                            | naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
                    )
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                }
            }
        }
    }
}
