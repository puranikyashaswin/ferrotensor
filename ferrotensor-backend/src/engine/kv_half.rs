//! The f16 key-value cache: the kernels that write f32 rows into it and widen
//! it back to f32 (see kv_cache_f16.wgsl), and the check that a layer's cache
//! can be f16.

use super::{decode_split, immediate_params, uniform, ComputeEngine, Kernel};
use crate::{DType, UnifiedTensor, WgpuContext};

/// Threads of a workgroup, fixed by the shader.
const THREADS: u32 = 256;

/// The largest dimension of a dispatch grid.
const MAX_GROUPS: u32 = 65_535;

/// The WGSL of the cache kernels, which is a module of its own.
pub(super) fn source() -> String {
    include_str!("../shaders/kv_cache_f16.wgsl").to_string()
}

/// The store and widen kernels of one engine.
pub(super) struct KvHalfKernels {
    store: Kernel,
    widen: Kernel,
    /// The checked store, a module of its own compiled on first use, so that
    /// the cache kernels above are built from the same text as without it.
    store_checked: std::sync::OnceLock<Result<Kernel, String>>,
}

impl KvHalfKernels {
    /// Compiles both kernels, or returns why the device refused them.
    // Like the split decode kernels, the module is its own: a shader error
    // costs the f16 cache and not the engine. `catch_errors` opens the scopes
    // for both a validation and an internal (translation) error.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let module =
            ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "kv_cache_f16", src))?;
        ctx.catch_errors(|| Self {
            store: Kernel::new(ctx, &module, "kv_store_f16"),
            widen: Kernel::new(ctx, &module, "kv_widen_f16"),
            store_checked: std::sync::OnceLock::new(),
        })
    }

    /// The checked store kernel (see kv_store_f16_checked.wgsl), compiled on
    /// the first call.
    fn checked(&self, ctx: &WgpuContext, immediates: bool) -> Result<&Kernel, String> {
        self.store_checked
            .get_or_init(|| {
                let mut src = source();
                src.push('\n');
                src.push_str(include_str!("../shaders/kv_store_f16_checked.wgsl"));
                if immediates {
                    src = immediate_params(&src);
                }
                let module = ctx.catch_errors(|| {
                    ctx.shader_checks()
                        .module(&ctx.device, "kv_store_f16_checked", src)
                })?;
                ctx.catch_errors(|| Kernel::new(ctx, &module, "kv_store_f16_checked"))
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

/// The workgroups that cover `pairs` pairs of values, at most [`MAX_GROUPS`].
/// The kernels loop with the stride of the whole grid, so fewer is correct.
fn groups_for(pairs: u32) -> (u32, u32, u32) {
    (pairs.div_ceil(THREADS).clamp(1, MAX_GROUPS), 1, 1)
}

/// Number of values in a tensor of `shape`.
fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

impl ComputeEngine {
    /// The cache kernels, compiled on the first call, or `None` when this
    /// device cannot build them.
    fn kv_half_kernels(&self, ctx: &WgpuContext) -> Option<&KvHalfKernels> {
        self.kv_half
            .get_or_init(|| match KvHalfKernels::compile(ctx, self.immediates) {
                Ok(kernels) => Some(kernels),
                Err(e) => {
                    log::warn!("the f16 key-value cache is off, the cache stays f32: {e}");
                    None
                }
            })
            .as_ref()
    }

    /// Whether a layer with `heads` query heads, `kv_heads` key-value heads and
    /// `head_dim` values per head can keep its cache in f16: the split decode
    /// kernel must read it and the store and widen kernels must run here.
    ///
    /// Compiles those kernels on the first call. A cache made f16 when this
    /// is false would still be correct, since every other path widens it, but
    /// each decode step would widen the whole cache.
    pub fn kv_cache_f16_ready(
        &self,
        ctx: &WgpuContext,
        (heads, kv_heads, head_dim): (usize, usize, usize),
    ) -> bool {
        let (Ok(heads), Ok(kv_heads), Ok(head_dim)) = (
            u32::try_from(heads),
            u32::try_from(kv_heads),
            u32::try_from(head_dim),
        ) else {
            return false;
        };
        decode_split::half_cache_shape_ok(heads, kv_heads, head_dim)
            && self.decode_split_fits()
            && self.decode_split_kernels(ctx, true).is_some()
            && self.kv_half_kernels(ctx).is_some()
    }

    /// Writes the f32 values of `src` into the f16 cache `dst`, rounded to
    /// nearest even, starting at value `dst_offset` (not a byte offset).
    ///
    /// # Errors
    ///
    /// Returns an error when `src` is not f32 or `dst` is not f16, when the
    /// number of values of `src` or `dst_offset` is odd, when the values do not
    /// fit in `dst`, and when this device cannot build the kernel.
    pub fn kv_store_f16(
        &self,
        ctx: &WgpuContext,
        src: &UnifiedTensor,
        dst: &UnifiedTensor,
        dst_offset: usize,
    ) -> Result<(), String> {
        self.store_f16(ctx, src, dst, dst_offset, false)
    }

    /// [`kv_store_f16`](Self::kv_store_f16) for an operand of a product, starting at the first
    /// value of `dst`, with one difference: a value that f16 cannot hold (beyond +-65504, an
    /// infinity or a NaN) is not clamped.
    ///
    /// # Errors
    ///
    /// The errors of [`kv_store_f16`](Self::kv_store_f16), and an error when
    /// this device has no cooperative-matrix matmul (it has no counter).
    // A finite one is stored as an infinity, so that the product is not finite, and the overflow is
    // counted in [`coop_f16_overflows`](Self::coop_f16_overflows), as one in the `a` operand of the
    // cooperative-matrix matmul is.
    pub(super) fn store_f16_operand(
        &self,
        ctx: &WgpuContext,
        src: &UnifiedTensor,
        dst: &UnifiedTensor,
    ) -> Result<(), String> {
        self.store_f16(ctx, src, dst, 0, true)
    }

    /// The store of both public forms; `checked` picks the kernel that does
    /// not clamp and counts.
    fn store_f16(
        &self,
        ctx: &WgpuContext,
        src: &UnifiedTensor,
        dst: &UnifiedTensor,
        dst_offset: usize,
        checked: bool,
    ) -> Result<(), String> {
        if src.dtype != DType::FP32 || dst.dtype != DType::FP16 {
            return Err(format!(
                "kv_store_f16 copies f32 into f16, not {:?} into {:?}",
                src.dtype, dst.dtype
            ));
        }
        let count = numel(&src.shape);
        if !count.is_multiple_of(2) || !dst_offset.is_multiple_of(2) {
            return Err(format!(
                "kv_store_f16 packs pairs: {count} values at offset {dst_offset} is odd"
            ));
        }
        if dst_offset + count > numel(&dst.shape) {
            return Err(format!(
                "{count} values at offset {dst_offset} do not fit a cache of {:?}",
                dst.shape
            ));
        }
        let kernels = self
            .kv_half_kernels(ctx)
            .ok_or_else(|| "this device cannot build the f16 cache kernels".to_string())?;
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"));
        let pairs = to_u32(count / 2)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[pairs, 0, 0, 0, to_u32(dst_offset / 2)?, 0, 0, 0]),
        );
        if checked {
            let coop = self
                .coop
                .as_ref()
                .ok_or_else(|| "no cooperative-matrix counter on this device".to_string())?;
            let checked = kernels.checked(ctx, self.immediates)?;
            coop.dispatches
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.run(
                ctx,
                checked,
                &[
                    (0, src.buffer()),
                    (1, dst.buffer()),
                    (4, &params),
                    (5, coop.overflows.buffer()),
                ],
                groups_for(pairs),
            );
        } else {
            self.run(
                ctx,
                &kernels.store,
                &[(0, src.buffer()), (1, dst.buffer()), (4, &params)],
                groups_for(pairs),
            );
        }
        Ok(())
    }

    /// The first `rows` rows of each batch of the f16 cache `src`
    /// (`[batch, seq, ..]`) as a new f32 tensor `[batch, rows, ..]`.
    ///
    /// # Errors
    ///
    /// Returns an error when `src` is not f16 or has fewer than two
    /// dimensions, when `rows` is zero or above `seq`, when a row has an odd
    /// number of values, and when this device cannot build the kernel.
    pub(super) fn kv_widen_f16(
        &self,
        ctx: &WgpuContext,
        src: &UnifiedTensor,
        rows: usize,
    ) -> Result<UnifiedTensor, String> {
        if src.dtype != DType::FP16 || src.shape.len() < 2 {
            return Err(format!(
                "kv_widen_f16 reads an f16 cache [batch, seq, ..], not {:?} {:?}",
                src.dtype, src.shape
            ));
        }
        let (batch, seq) = (src.shape[0], src.shape[1]);
        if rows == 0 || rows > seq {
            return Err(format!("{rows} rows from a cache of {seq}"));
        }
        let width = numel(&src.shape[2..]);
        if width == 0 || !width.is_multiple_of(2) {
            return Err(format!("a cache row of {width} values is not even"));
        }
        let kernels = self
            .kv_half_kernels(ctx)
            .ok_or_else(|| "this device cannot build the f16 cache kernels".to_string())?;
        let mut shape = src.shape.clone();
        shape[1] = rows;
        let out = UnifiedTensor::empty(ctx, &shape);
        let to_u32 = |n: usize| u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"));
        let pairs = to_u32(batch * rows * width / 2)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                pairs,
                to_u32(width)?,
                to_u32(seq)?,
                to_u32(rows)?,
                0,
                0,
                0,
                0,
            ]),
        );
        self.run(
            ctx,
            &kernels.widen,
            &[(2, src.buffer()), (3, out.buffer()), (4, &params)],
            groups_for(pairs),
        );
        Ok(out)
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{groups_for, source, MAX_GROUPS};

    fn validate(src: &str, capabilities: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("kv cache: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!(
                "kv cache: WGSL validation error:\n{}",
                e.emit_to_string(src)
            );
        }
    }

    // The unpack of the widen kernel is gated by this capability in naga 30;
    // wgpu grants it from the adapter's `SHADER_F16_IN_F32` downlevel flag.
    #[test]
    fn the_cache_shader_validates() {
        validate(
            &source(),
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
        );
    }

    #[test]
    fn the_cache_shader_validates_with_immediates() {
        let src = super::immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        validate(
            &src,
            naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
                | naga::valid::Capabilities::IMMEDIATES,
        );
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
        };
        assert_eq!(
            naga::valid::ImmediateSlots::size_for_module(&module),
            super::super::IMMEDIATE_BYTES
        );
    }

    #[test]
    fn the_grid_covers_the_pairs_and_stays_under_the_limit() {
        assert_eq!(groups_for(1), (1, 1, 1));
        assert_eq!(groups_for(256), (1, 1, 1));
        assert_eq!(groups_for(257), (2, 1, 1));
        assert_eq!(groups_for(256 * MAX_GROUPS), (MAX_GROUPS, 1, 1));
        assert_eq!(groups_for(u32::MAX), (MAX_GROUPS, 1, 1));
    }
}
