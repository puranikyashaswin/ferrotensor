//! The two-tap convolution around the sublayers of a draft head (see
//! draft_conv.wgsl).

use super::{groups64, holds, immediate_params, to_u32, uniform, Arg, ComputeEngine, Kernel};
use crate::{UnifiedTensor, WgpuContext};

/// What [`ComputeEngine::draft_conv`] works on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftConvArgs {
    /// Values of a row.
    pub hidden: usize,
    /// Rows of a block; the rows of all blocks follow each other.
    pub block: usize,
    /// Channels that share a coefficient, a multiple of 4.
    pub group: usize,
    /// 0 for the convolution before the sublayer, 1 for the one after it.
    pub side: usize,
}

/// The kernel's source.
pub(super) fn source() -> String {
    include_str!("../shaders/draft_conv.wgsl").to_string()
}

impl ComputeEngine {
    /// Compiles [`draft_conv`](Self::draft_conv), so that a draft head is refused when it
    /// loads and not in the middle of an answer.
    ///
    /// # Errors
    /// When this device cannot build the kernel.
    pub fn draft_conv_ready(&self, ctx: &WgpuContext) -> Result<(), String> {
        self.draft_conv_kernel(ctx).map(|_| ())
    }

    fn draft_conv_kernel(&self, ctx: &WgpuContext) -> Result<&Kernel, String> {
        self.draft_conv
            .get_or_init(|| {
                let mut src = source();
                if self.immediates {
                    src = immediate_params(&src);
                }
                ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "draft_conv", src))
                    .and_then(|module| ctx.catch_errors(|| Kernel::new(ctx, &module, "draft_conv")))
            })
            .as_ref()
            .map_err(|e| format!("this device cannot build the convolution of a draft head: {e}"))
    }

    /// `out[r] = c0 * x[r] + c1 * x[r - 1]`, plus `residual[r]` when there is one, for
    /// the rows of `x` (`[rows, hidden]`), where the first row of a block has none
    /// before it. The coefficients are those of `base` (`[2, 2, hidden]`: side, tap,
    /// channel) plus those of the row in `share` (`[rows, 4 * hidden / group]`: side,
    /// tap, group).
    ///
    /// # Errors
    /// When a tensor is not f32 or has the wrong size, when the group does not divide
    /// the row or is not a multiple of 4, and when this device cannot build the kernel.
    /// Nothing is recorded then.
    pub fn draft_conv(
        &self,
        ctx: &WgpuContext,
        args: &DraftConvArgs,
        x: &UnifiedTensor,
        (base, share): (&UnifiedTensor, &UnifiedTensor),
        residual: Option<&UnifiedTensor>,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        let DraftConvArgs {
            hidden,
            block,
            group,
            side,
        } = *args;
        let grouped = group > 0 && group.is_multiple_of(4) && hidden.is_multiple_of(group);
        if !grouped || hidden == 0 || block == 0 || side > 1 {
            return Err(format!("{args:?} is not a convolution the kernel takes"));
        }
        let values: usize = x.shape.iter().product();
        let rows = values / hidden;
        let mut sizes = vec![
            ("the rows", x, rows * hidden),
            ("the shares", share, rows * 4 * (hidden / group)),
            ("the base coefficients", base, 4 * hidden),
            ("the output", out, rows * hidden),
        ];
        sizes.extend(residual.map(|r| ("the residual", r, rows * hidden)));
        for (name, t, want) in sizes {
            holds(name, t, want)?;
            ctx.check_storage_buffer(t.buffer(), name)?;
        }
        if rows == 0 {
            return Ok(());
        }
        to_u32(values)?;
        let kernel = self.draft_conv_kernel(ctx)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                to_u32(hidden / 4)?,
                to_u32(rows)?,
                to_u32(block)?,
                to_u32(side)?,
                to_u32(group / 4)?,
                u32::from(residual.is_some()),
                0,
                0,
            ]),
        );
        let residual: &dyn Arg = match residual {
            Some(residual) => residual.buffer(),
            None => self.stub_read(ctx),
        };
        let entries: [(u32, &dyn Arg); 6] = [
            (0, x.buffer()),
            (1, share.buffer()),
            (2, base.buffer()),
            (3, residual),
            (4, out.buffer()),
            (5, &params),
        ];
        self.run(ctx, kernel, &entries, groups64(values / 4));
        Ok(())
    }
}
