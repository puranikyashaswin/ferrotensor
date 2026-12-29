//! The split kernels of the fused decode projections (see fused_decode.wgsl):
//! one splits the output of the fused q, k and v matmul while it rotates q and
//! k, the other splits the output of the fused gate and up matmul while it
//! applies SwiGLU. A variant of the first (see fused_decode_kv.wgsl) also
//! writes the new k and v rows into the KV cache.

use super::{groups64, immediate_params, uniform, ComputeEngine, Kernel};
use crate::{DType, RopeFreqs, UnifiedTensor, WgpuContext};

/// The WGSL of the split kernels, which is a module of its own.
pub(super) fn source() -> String {
    include_str!("../shaders/fused_decode.wgsl").replace("\r\n", "\n")
}

/// The WGSL of the kernels that write the KV cache: the text of the split
/// kernels and the cache entry points, as a module of its own.
pub(super) fn kv_source() -> String {
    format!(
        "{}\n{}",
        source(),
        include_str!("../shaders/fused_decode_kv.wgsl").replace("\r\n", "\n")
    )
}

/// The split kernels of one engine.
pub(super) struct FusedDecodeKernels {
    rope_qkv: Kernel,
    silu_gate: Kernel,
    /// The split that writes k and v into the cache, or why the device refused
    /// it: its absence costs the fold of the cache write and nothing else.
    kv: Option<KvKernels>,
}

/// The entry points that write the cache, for an f32 and an f16 cache.
struct KvKernels {
    f32_cache: Kernel,
    f16_cache: Kernel,
}

impl KvKernels {
    // A module of its own, so that a shader error costs the fold of the cache
    // write and not the fused decode projections.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = kv_source();
        if immediates {
            src = immediate_params(&src);
        }
        let module = ctx.catch_errors(|| {
            ctx.shader_checks()
                .module(&ctx.device, "fused_decode_kv", src)
        })?;
        ctx.catch_errors(|| Self {
            f32_cache: Kernel::new(ctx, &module, "rope_qkv_kv_f32"),
            f16_cache: Kernel::new(ctx, &module, "rope_qkv_kv_f16"),
        })
    }
}

impl FusedDecodeKernels {
    /// Compiles both kernels, or returns why the device refused them.
    // Like the f16 cache kernels, the module is its own: a shader error costs
    // the fused decode route and not the engine. `catch_errors` opens the
    // scopes for both a validation and an internal (translation) error.
    fn compile(ctx: &WgpuContext, immediates: bool) -> Result<Self, String> {
        let mut src = source();
        if immediates {
            src = immediate_params(&src);
        }
        let module =
            ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "fused_decode", src))?;
        let kv = match KvKernels::compile(ctx, immediates) {
            Ok(kv) => Some(kv),
            Err(e) => {
                log::warn!("the fused decode cache write is off: {e}");
                None
            }
        };
        ctx.catch_errors(|| Self {
            rope_qkv: Kernel::new(ctx, &module, "rope_qkv_split"),
            silu_gate: Kernel::new(ctx, &module, "silu_gate_split"),
            kv,
        })
    }
}

/// What [`ComputeEngine::rope_qkv_split`] needs to know about the rows it
/// splits.
#[derive(Clone, Copy)]
pub struct QkvSplit<'a> {
    /// Values of one head vector (even).
    pub head_dim: usize,
    /// Width of the query part of a row, a multiple of `head_dim`.
    pub q_width: usize,
    /// Width of the key part, which is also the width of the value part, a
    /// multiple of `head_dim`.
    pub kv_width: usize,
    /// Rows to split; row `r` is at position `pos + r`.
    pub rows: usize,
    /// Position of the first row.
    pub pos: usize,
    /// RoPE base frequency.
    pub theta: f32,
    /// Inverse frequencies of scaled RoPE; `None` derives them from `theta`.
    pub inv_freq: Option<&'a RopeFreqs>,
    /// A bias of the whole row (`[q_width + 2 * kv_width]`, f32) added before
    /// the rotation.
    pub bias: Option<&'a UnifiedTensor>,
}

/// Number of values in a tensor of `shape`.
fn numel(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub(super) fn to_u32(n: usize) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("{n} does not fit in a u32"))
}

/// Checks `split` and the tensors a split kernel reads or writes, each given
/// as its name, the tensor and the number of values it must have.
fn check_split(
    split: &QkvSplit<'_>,
    tensors: &[(&str, &UnifiedTensor, usize)],
) -> Result<(), String> {
    let QkvSplit {
        head_dim,
        q_width,
        kv_width,
        inv_freq,
        bias,
        ..
    } = *split;
    if head_dim == 0
        || !head_dim.is_multiple_of(2)
        || !q_width.is_multiple_of(head_dim)
        || !kv_width.is_multiple_of(head_dim)
    {
        return Err(format!(
            "head_dim {head_dim} must be even and divide the widths {q_width} and {kv_width}"
        ));
    }
    let width = q_width + 2 * kv_width;
    for &(name, t, want) in tensors {
        if t.dtype != DType::FP32 {
            return Err(format!("{name} must be f32, not {:?}", t.dtype));
        }
        if numel(&t.shape) != want {
            return Err(format!(
                "{name} has {} values, the split needs {want}",
                numel(&t.shape)
            ));
        }
    }
    if let Some(b) = bias {
        if b.dtype != DType::FP32 || numel(&b.shape) != width {
            return Err(format!(
                "the bias must be {width} f32 values, got {:?} {:?}",
                b.dtype, b.shape
            ));
        }
    }
    if let Some(table) = inv_freq {
        table.check(head_dim).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// The parameter words of a split kernel: the sizes, the position, the
/// frequency base and the two flags, then the value offset in the cache
/// (zero for the kernel that writes no cache).
fn split_words(split: &QkvSplit<'_>, cache_offset: usize) -> Result<[u32; 12], String> {
    Ok([
        to_u32(split.head_dim)?,
        to_u32(split.q_width)?,
        to_u32(split.kv_width)?,
        to_u32(split.rows)?,
        to_u32(split.pos)?,
        split.theta.to_bits(),
        u32::from(split.inv_freq.is_some()),
        u32::from(split.bias.is_some()),
        to_u32(cache_offset)?,
        0,
        0,
        0,
    ])
}

impl ComputeEngine {
    /// The split kernels, compiled on the first call, or `None` when this
    /// device cannot build them.
    fn fused_decode_kernels(&self, ctx: &WgpuContext) -> Option<&FusedDecodeKernels> {
        self.fused_decode
            .get_or_init(|| match FusedDecodeKernels::compile(ctx, self.immediates) {
                Ok(kernels) => Some(kernels),
                Err(e) => {
                    log::warn!("the fused decode projections are off: {e}");
                    None
                }
            })
            .as_ref()
    }

    /// Whether the split kernels of the fused decode projections run on this
    /// device. Compiles them on the first call.
    pub fn fused_decode_ready(&self, ctx: &WgpuContext) -> bool {
        self.fused_decode_kernels(ctx).is_some()
    }

    /// Splits `qkv` (`[rows, q_width + 2 * kv_width]`, f32) into `q`
    /// (`[rows, q_width]`), `k` and `v` (`[rows, kv_width]`), adding the bias
    /// first and rotating `q` and `k` as [`rope_freqs`](Self::rope_freqs)
    /// does, in one dispatch. The values equal those of three projections
    /// followed by two rotations.
    ///
    /// # Errors
    ///
    /// Returns an error when a tensor is not f32, when a size does not match
    /// `split`, when `head_dim` is zero or odd or does not divide the widths,
    /// when the table does not fit `head_dim`, when a size does not fit in a
    /// `u32`, and when this device cannot build the kernel.
    pub fn rope_qkv_split(
        &self,
        ctx: &WgpuContext,
        qkv: &UnifiedTensor,
        split: &QkvSplit<'_>,
        (q, k, v): (&UnifiedTensor, &UnifiedTensor, &UnifiedTensor),
    ) -> Result<(), String> {
        let QkvSplit {
            q_width,
            kv_width,
            rows,
            ..
        } = *split;
        check_split(
            split,
            &[
                ("qkv", qkv, rows * (q_width + 2 * kv_width)),
                ("q", q, rows * q_width),
                ("k", k, rows * kv_width),
                ("v", v, rows * kv_width),
            ],
        )?;
        let kernels = self
            .fused_decode_kernels(ctx)
            .ok_or_else(|| "this device cannot build the fused decode kernels".to_string())?;
        let threads = rows * (q_width / 2) + rows * (kv_width / 2) + rows * kv_width;
        if threads == 0 {
            return Ok(());
        }
        to_u32(threads)?;
        let params = uniform(ctx, bytemuck::cast_slice(&split_words(split, 0)?));
        // The kernel declares the table and the bias always; an unused one
        // gets the engine's stub, a plain buffer, so the dispatch keeps its
        // cached bind group.
        let stub = self.rope_stub(ctx);
        let table = split.inv_freq.map_or(stub, |f| f.device.buffer());
        let bias = split.bias.map_or(stub, UnifiedTensor::buffer);
        self.run(
            ctx,
            &kernels.rope_qkv,
            &[
                (0, qkv.buffer()),
                (1, bias),
                (2, table),
                (3, q.buffer()),
                (4, k.buffer()),
                (5, v.buffer()),
                (6, &params),
            ],
            groups64(threads),
        );
        Ok(())
    }

    /// Whether [`rope_qkv_split_cached`](Self::rope_qkv_split_cached) can write
    /// a cache of this type and layout: f32 or f16 keys and values of one
    /// type and the shape `[1, positions, kv_width]`, on a device that built
    /// the kernels. Call it before any work of the step is recorded.
    pub fn rope_qkv_cache_ready(
        &self,
        ctx: &WgpuContext,
        (key, value): (&UnifiedTensor, &UnifiedTensor),
        kv_width: usize,
    ) -> bool {
        let layout_ok = |t: &UnifiedTensor| {
            matches!(t.shape.as_slice(), [1, _, width] if *width == kv_width)
                && matches!(t.dtype, DType::FP32 | DType::FP16)
        };
        layout_ok(key)
            && layout_ok(value)
            && key.dtype == value.dtype
            && self
                .fused_decode_kernels(ctx)
                .is_some_and(|kernels| kernels.kv.is_some())
    }

    /// [`rope_qkv_split`](Self::rope_qkv_split) that does not make `k` and
    /// `v`: the rotated keys and the values go into rows `pos` onward of the
    /// KV cache `(key, value)` (`[1, positions, kv_width]`, both f32 or both
    /// f16), as the split followed by a copy (f32) or by
    /// [`kv_store_f16`](Self::kv_store_f16) would leave them, bit for bit
    /// when the device compiles the rotation the same in every kernel. One
    /// dispatch for the split and the cache write.
    ///
    /// # Errors
    ///
    /// The errors of [`rope_qkv_split`](Self::rope_qkv_split), and an error
    /// when the cache is not one [`rope_qkv_cache_ready`](Self::rope_qkv_cache_ready)
    /// accepts or has no room for the rows at `pos`.
    pub fn rope_qkv_split_cached(
        &self,
        ctx: &WgpuContext,
        qkv: &UnifiedTensor,
        split: &QkvSplit<'_>,
        q: &UnifiedTensor,
        (key, value): (&UnifiedTensor, &UnifiedTensor),
    ) -> Result<(), String> {
        let QkvSplit {
            q_width,
            kv_width,
            rows,
            pos,
            ..
        } = *split;
        check_split(
            split,
            &[
                ("qkv", qkv, rows * (q_width + 2 * kv_width)),
                ("q", q, rows * q_width),
            ],
        )?;
        if !self.rope_qkv_cache_ready(ctx, (key, value), kv_width) {
            return Err(format!(
                "the cache {:?} {:?} and {:?} {:?} cannot take the fused write",
                key.dtype, key.shape, value.dtype, value.shape
            ));
        }
        if (pos + rows) * kv_width > numel(&key.shape) {
            return Err(format!(
                "{rows} rows at position {pos} do not fit a cache of {:?}",
                key.shape
            ));
        }
        let kv = self
            .fused_decode_kernels(ctx)
            .and_then(|kernels| kernels.kv.as_ref())
            .ok_or_else(|| "this device cannot build the fused decode cache kernels".to_string())?;
        let half = key.dtype == DType::FP16;
        // An f16 thread makes a word of two columns, and a row is whole words.
        let threads = if half {
            rows * (q_width / 2) + 2 * rows * (kv_width / 2)
        } else {
            rows * (q_width / 2) + rows * (kv_width / 2) + rows * kv_width
        };
        if threads == 0 {
            return Ok(());
        }
        to_u32(threads)?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&split_words(split, pos * kv_width)?),
        );
        let stub = self.rope_stub(ctx);
        let table = split.inv_freq.map_or(stub, |f| f.device.buffer());
        let bias = split.bias.map_or(stub, UnifiedTensor::buffer);
        self.run(
            ctx,
            if half { &kv.f16_cache } else { &kv.f32_cache },
            &[
                (0, qkv.buffer()),
                (1, bias),
                (2, table),
                (3, q.buffer()),
                (6, &params),
                (7, key.buffer()),
                (8, value.buffer()),
            ],
            groups64(threads),
        );
        Ok(())
    }

    /// Writes `silu(gate) * up` into `out` (`[rows, inter]`, f32) from `gu`
    /// (`[rows, 2 * inter]`, f32), whose first `inter` columns are the gate
    /// and the others the up projection, in one dispatch. The values equal
    /// those of [`silu_gate_fused`](Self::silu_gate_fused) on the two halves.
    ///
    /// # Errors
    ///
    /// Returns an error when a tensor is not f32, when a size does not match
    /// `rows` and `inter`, when a size does not fit in a `u32`, and when this
    /// device cannot build the kernel.
    pub fn silu_gate_split(
        &self,
        ctx: &WgpuContext,
        gu: &UnifiedTensor,
        out: &UnifiedTensor,
        (rows, inter): (usize, usize),
    ) -> Result<(), String> {
        for (name, t, want) in [
            ("gate and up", gu, rows * 2 * inter),
            ("out", out, rows * inter),
        ] {
            if t.dtype != DType::FP32 {
                return Err(format!("{name} must be f32, not {:?}", t.dtype));
            }
            if numel(&t.shape) != want {
                return Err(format!(
                    "{name} has {} values, the split needs {want}",
                    numel(&t.shape)
                ));
            }
        }
        let kernels = self
            .fused_decode_kernels(ctx)
            .ok_or_else(|| "this device cannot build the fused decode kernels".to_string())?;
        let elements = rows * inter;
        if elements == 0 {
            return Ok(());
        }
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[to_u32(inter)?, to_u32(elements)?, 0, 0]),
        );
        self.run(
            ctx,
            &kernels.silu_gate,
            &[(0, gu.buffer()), (1, out.buffer()), (2, &params)],
            groups64(elements),
        );
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{kv_source, source};

    fn validate(src: &str, capabilities: naga::valid::Capabilities) {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("fused decode: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!(
                "fused decode: WGSL validation error:\n{}",
                e.emit_to_string(src)
            );
        }
    }

    #[test]
    fn the_split_shader_validates() {
        validate(&source(), naga::valid::Capabilities::empty());
    }

    #[test]
    fn the_cache_shader_validates() {
        validate(&kv_source(), naga::valid::Capabilities::empty());
    }

    #[test]
    fn the_cache_shader_validates_with_immediates() {
        let src = super::immediate_params(&kv_source());
        assert!(!src.contains("var<uniform>"));
        validate(&src, naga::valid::Capabilities::IMMEDIATES);
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
        };
        assert_eq!(
            naga::valid::ImmediateSlots::size_for_module(&module),
            super::super::IMMEDIATE_BYTES
        );
    }

    /// The text of the function `name` of `src`: from its `fn` to the first
    /// closing brace at the start of a line.
    fn function<'a>(src: &'a str, name: &str) -> &'a str {
        let head = format!("fn {name}(");
        let Some(start) = src.find(&head) else {
            panic!("no function {name}");
        };
        let Some(len) = src[start..].find("\n}\n") else {
            panic!("function {name} has no end");
        };
        &src[start..start + len + 3]
    }

    #[test]
    fn the_cache_kernel_rounds_like_the_store_kernel() {
        let store = include_str!("../shaders/kv_cache_f16.wgsl").replace("\r\n", "\n");
        let ours = function(&kv_source(), "kd_f16_bits_rne").replace("kd_f16", "kv_f16");
        assert_eq!(ours, function(&store, "kv_f16_bits_rne"));
    }

    #[test]
    fn every_rotation_uses_the_same_pair_function() {
        // The split kernel and both cache kernels get their rotated values from
        // fd_rot_pair, so the bits cannot differ by arithmetic written twice.
        let src = kv_source();
        assert_eq!(src.matches("cos(angle)").count(), 1);
        assert_eq!(src.matches("sin(angle)").count(), 1);
        assert!(src.matches("fd_rot_pair(").count() >= 5);
    }

    #[test]
    fn the_split_shader_validates_with_immediates() {
        let src = super::immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        validate(&src, naga::valid::Capabilities::IMMEDIATES);
        let module = match naga::front::wgsl::parse_str(&src) {
            Ok(m) => m,
            Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
        };
        assert_eq!(
            naga::valid::ImmediateSlots::size_for_module(&module),
            super::super::IMMEDIATE_BYTES
        );
    }
}
