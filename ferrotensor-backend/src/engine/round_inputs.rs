//! The inputs of a product rounded to 8 bits, for a 4-bit weight that takes them so (see
//! [`UnifiedTensor::with_inputs_in_8_bits`]) and a kernel that multiplies other numbers.
//!
//! The kernel on matrices of bytes (`coop/bytes.rs`) rounds the same way as part of its
//! work, so one row of a reply and a hundred rows of a prompt go through the same
//! product, whatever kernel each of them takes.

use super::coop::{rows_source, Prepared, ROWS_AT_ONCE};
use super::{immediate_params, uniform, Arg, ComputeEngine, Kernel};
use crate::{UnifiedTensor, WgpuContext};
use std::sync::{Arc, PoisonError};

impl ComputeEngine {
    /// `a[M, K]` with every value rounded to a whole number of 127ths of the largest
    /// magnitude in its row and its group of `group` values.
    pub(super) fn round_to_8_bits(
        &self,
        ctx: &WgpuContext,
        a: &UnifiedTensor,
        (m, k): (u32, u32),
        group: u32,
    ) -> UnifiedTensor {
        assert!(
            group > 0 && k.is_multiple_of(group),
            "round_to_8_bits requires k ({k}) to be a multiple of group ({group})"
        );
        let kernel = {
            let mut cache = self
                .round_inputs
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            Arc::clone(cache.entry(group).or_insert_with(|| {
                let mut src = rows_source(group, Prepared::InPlace);
                if self.immediates {
                    src = immediate_params(&src);
                }
                let module = ctx.shader_checks().module(&ctx.device, "coop_rows", src);
                Arc::new(Kernel::new(ctx, &module, "coop_rows"))
            }))
        };
        let out = UnifiedTensor::empty(ctx, &a.shape);
        // The factors and sums of the groups, which only the kernel for bytes reads.
        let sums = m.div_ceil(4) * (k / group) * 8;
        let sums = UnifiedTensor::empty(ctx, &[sums as usize]);
        let params = uniform(ctx, bytemuck::cast_slice(&[m, k, 0, 0]));
        let entries: [(u32, &dyn Arg); 4] = [
            (0, a.buffer()),
            (1, out.buffer()),
            (2, sums.buffer()),
            (3, &params),
        ];
        let groups = (k / group, m.div_ceil(ROWS_AT_ONCE), 1);
        self.run(ctx, &kernel, &entries, groups);
        out
    }
}
