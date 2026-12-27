//! The kernels of a Muon step (see muon.wgsl): the momentum pass, the division
//! of an update by its Frobenius norm, the products of the Newton-Schulz
//! iterations and the update of a weight. All of them stay on the GPU, so that
//! a step needs no readback.
//!
//! The iteration runs on a stack of matrices of one shape, `[count, rows,
//! cols]`, each product of the stack in one dispatch; a 2-D tensor is a stack
//! of one.

use super::{
    grid, groups64, immediate_params, uniform, ComputeEngine, Epilogue, Kernel, SUM_SQUARES_CHUNK,
};
use crate::kernel_timing::KernelLabel;
use crate::{DType, UnifiedTensor, WgpuContext};

/// The invocations of a workgroup of the momentum and norm passes, each with
/// an f32 of workgroup memory: `@workgroup_size` in muon.wgsl.
const LANES: u32 = 256;

/// Something the momentum and norm passes of a Muon step need that the device
/// does not allow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuonLimitError {
    /// A matrix has more elements than the kernels index, `u32::MAX`.
    Elements {
        /// Rows of the matrix.
        rows: usize,
        /// Columns of the matrix.
        cols: usize,
    },
    /// A tensor is larger than a storage binding or a buffer may be.
    Binding {
        /// Which tensor.
        tensor: &'static str,
        /// Its size.
        bytes: u64,
        /// The device's limit.
        most: u64,
    },
    /// The workgroup of the kernels is larger than the device allows.
    Workgroup {
        /// Which of its sizes.
        size: &'static str,
        /// What the kernels take.
        need: u32,
        /// The device's limit.
        most: u32,
    },
}

impl std::fmt::Display for MuonLimitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Elements { rows, cols } => write!(
                f,
                "a {rows} x {cols} matrix has more elements than the Muon kernels index"
            ),
            Self::Binding {
                tensor,
                bytes,
                most,
            } => write!(
                f,
                "Muon needs {bytes} bytes for {tensor}, above the {most} a storage binding \
                 of this device holds"
            ),
            Self::Workgroup { size, need, most } => write!(
                f,
                "the Muon kernels take {need} {size}, above this device's {most}"
            ),
        }
    }
}

impl std::error::Error for MuonLimitError {}

/// Operand layouts of `muon_product`, the codes of its params.
const PLAIN: u32 = 0;
const B_TRANSPOSED: u32 = 1;
const A_TRANSPOSED: u32 = 2;

/// The WGSL of Muon's kernels, a module of its own.
fn source() -> String {
    include_str!("../shaders/muon.wgsl").to_string()
}

/// The kernels of a Muon step, which read nothing back.
// The module is compiled apart from the engine's, so a device that refuses it
// costs Muon and nothing else.
pub struct MuonKernels {
    momentum: Kernel,
    inverse_norm: Kernel,
    finish_norms: Kernel,
    scale_into: Kernel,
    update: Kernel,
    product: Kernel,
}

impl MuonKernels {
    /// Whether a device with `limits` runs the momentum and norm passes for
    /// `matrices` matrices of `[rows, cols]`, the matrices of one shape in a
    /// step: what they bind and the workgroup they take.
    ///
    /// # Errors
    ///
    /// The first limit they are above.
    pub fn check_limits(
        limits: &wgpu::Limits,
        [rows, cols]: [usize; 2],
        matrices: usize,
    ) -> Result<(), MuonLimitError> {
        let elements = rows
            .checked_mul(cols)
            .filter(|&n| u32::try_from(n).is_ok())
            .ok_or(MuonLimitError::Elements { rows, cols })?;
        let most = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let sums = matrices.saturating_mul(elements.div_ceil(SUM_SQUARES_CHUNK));
        for (tensor, floats) in [
            ("a weight, its gradient or its momentum", elements),
            ("the chunk sums of one shape", sums),
        ] {
            let bytes = (floats as u64).saturating_mul(4);
            if bytes > most {
                return Err(MuonLimitError::Binding {
                    tensor,
                    bytes,
                    most,
                });
            }
        }
        for (size, need, most) in [
            (
                "bytes of workgroup memory",
                4 * LANES,
                limits.max_compute_workgroup_storage_size,
            ),
            (
                "invocations in a workgroup",
                LANES,
                limits.max_compute_invocations_per_workgroup,
            ),
            (
                "invocations along x",
                LANES,
                limits.max_compute_workgroup_size_x,
            ),
        ] {
            if need > most {
                return Err(MuonLimitError::Workgroup { size, need, most });
            }
        }
        Ok(())
    }

    /// Compiles the kernels for `engine` on `ctx`.
    ///
    /// # Errors
    ///
    /// When the device refuses the shader.
    pub fn new(engine: &ComputeEngine, ctx: &WgpuContext) -> Result<Self, String> {
        let mut src = source();
        if engine.immediates {
            src = immediate_params(&src);
        }
        let module = ctx.catch_errors(|| ctx.shader_checks().module(&ctx.device, "muon", src))?;
        ctx.catch_errors(|| Self {
            momentum: Kernel::new(ctx, &module, "muon_momentum"),
            inverse_norm: Kernel::new(ctx, &module, "muon_inverse_norm"),
            finish_norms: Kernel::new(ctx, &module, "muon_finish_norms"),
            scale_into: Kernel::new(ctx, &module, "muon_scale_into"),
            update: Kernel::new(ctx, &module, "muon_update"),
            product: Kernel::new(ctx, &module, "muon_product"),
        })
    }

    /// Records `buffer = mu * buffer + grad`, then `grad = grad + mu * buffer`
    /// when `nesterov` is set and `grad = buffer` when it is not, and in the
    /// same dispatch the sums of the squares of the new `grad` in chunks of
    /// [`SUM_SQUARES_CHUNK`] elements into `partials` from element `first`, as
    /// [`ComputeEngine::sum_squares_partial`] would write them.
    ///
    /// # Errors
    ///
    /// When `buffer` and `grad` are not f32 tensors of one shape with at most
    /// `u32::MAX` elements, or `partials` is not f32 or has no room from
    /// `first` for every chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn momentum(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        buffer: &UnifiedTensor,
        grad: &UnifiedTensor,
        mu: f32,
        nesterov: bool,
        partials: &UnifiedTensor,
        first: usize,
    ) -> Result<(), String> {
        if buffer.dtype != DType::FP32 || grad.dtype != DType::FP32 || buffer.shape != grad.shape {
            return Err(format!(
                "Muon momentum takes an f32 buffer and gradient of one shape, not {:?} {:?} and {:?} {:?}",
                buffer.dtype, buffer.shape, grad.dtype, grad.shape
            ));
        }
        let elements = grad.shape.iter().product::<usize>();
        let count = u32::try_from(elements)
            .map_err(|_| format!("{elements} elements do not fit in a u32"))?;
        let chunks = elements.div_ceil(SUM_SQUARES_CHUNK);
        let held = partials.shape.iter().product::<usize>();
        let end = first.checked_add(chunks).filter(|&end| end <= held);
        let start = u32::try_from(first).ok();
        let (DType::FP32, Some(_), Some(start)) = (partials.dtype, end, start) else {
            return Err(format!(
                "no room for {chunks} sums from {first} in a {:?} tensor of {held}",
                partials.dtype
            ));
        };
        if elements == 0 {
            return Ok(());
        }
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[count, mu.to_bits(), u32::from(nesterov), start]),
        );
        engine.run(
            ctx,
            &self.momentum,
            &[
                (0, buffer.buffer()),
                (1, grad.buffer()),
                (2, partials.buffer()),
                (3, &params),
            ],
            grid(chunks as u32),
        );
        Ok(())
    }

    /// Records `out` = the Gram matrix of each matrix of the f32 stack `x` on
    /// its shorter side: `x @ x^T` when a matrix has no more rows than
    /// columns, else `x^T @ x`. Only the lower tiles are computed and both
    /// triangles are written.
    ///
    /// # Errors
    ///
    /// When `x` or `out` is not an f32 stack, `out` does not hold as many
    /// matrices with the shorter side of `x` as both sides, or a stack is too
    /// large for one dispatch.
    pub fn gram(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
    ) -> Result<(), String> {
        let [count, rows, cols] = stack(x)?;
        let (side, k, mode, layout) = if rows <= cols {
            (rows, cols, B_TRANSPOSED, "gram, a@bT")
        } else {
            (cols, rows, A_TRANSPOSED, "gram, aT@b")
        };
        expect_stack(out, [count, side, side])?;
        let dims = [side, k, side, mode];
        self.record_product(
            engine,
            ctx,
            layout,
            count,
            dims,
            Epilogue::STORE,
            0.0,
            true,
            [x, x, x, out],
        )
    }

    /// Records `out = alpha * g @ g + beta * g` (`ep`), plus `diagonal` on the
    /// diagonal, for each matrix of the stack `g` of symmetric f32 matrices.
    /// Only the lower tiles are computed, so a matrix that is not symmetric
    /// gives a wrong `out`.
    ///
    /// # Errors
    ///
    /// When `g` is not a stack of square f32 matrices or `out` differs in
    /// shape.
    pub fn square(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        g: &UnifiedTensor,
        out: &UnifiedTensor,
        ep: Epilogue,
        diagonal: f32,
    ) -> Result<(), String> {
        let [count, side, _] = stack(g)?;
        expect_stack(g, [count, side, side])?;
        expect_stack(out, [count, side, side])?;
        let dims = [side, side, side, PLAIN];
        let tensors = [g, g, g, out];
        self.record_product(
            engine, ctx, "square", count, dims, ep, diagonal, true, tensors,
        )
    }

    /// Records `out = alpha * p @ x + beta * x` (`ep`) for each matrix of the
    /// stacks `p` and `x` of symmetric f32 matrices that commute, such as two
    /// polynomials of one matrix. Their product is symmetric, so only its lower
    /// tiles are computed; matrices that do not commute give a wrong `out`.
    ///
    /// # Errors
    ///
    /// When `p`, `x` and `out` are not stacks of square f32 matrices of one
    /// shape.
    pub fn apply_commuting(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        p: &UnifiedTensor,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) -> Result<(), String> {
        let [count, side, _] = stack(p)?;
        expect_stack(p, [count, side, side])?;
        expect_stack(x, [count, side, side])?;
        expect_stack(out, [count, side, side])?;
        let dims = [side, side, side, PLAIN];
        let tensors = [p, x, x, out];
        self.record_product(
            engine,
            ctx,
            "commuting",
            count,
            dims,
            ep,
            0.0,
            true,
            tensors,
        )
    }

    /// Records `out = alpha * product + beta * x` (`ep`) for each matrix of
    /// the stack `x`, where the product is `p @ x` when a matrix has no more
    /// rows than columns, else `x @ p`, with `p` the matrix at the same place
    /// of its stack.
    ///
    /// # Errors
    ///
    /// When the tensors are not f32 stacks, `p` does not hold as many matrices
    /// with the shorter side of `x` as both sides, or `out` differs in shape
    /// from `x`.
    pub fn apply(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        p: &UnifiedTensor,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
        ep: Epilogue,
    ) -> Result<(), String> {
        let [count, rows, cols] = stack(x)?;
        let side = rows.min(cols);
        expect_stack(p, [count, side, side])?;
        expect_stack(out, [count, rows, cols])?;
        let (dims, layout, tensors) = if rows <= cols {
            ([rows, rows, cols, PLAIN], "apply, p@x", [p, x, x, out])
        } else {
            ([rows, cols, cols, PLAIN], "apply, x@p", [x, p, x, out])
        };
        self.record_product(engine, ctx, layout, count, dims, ep, 0.0, false, tensors)
    }

    /// One `muon_product` dispatch of `count` products with the dimensions
    /// `[m, k, n, layout]`, on the buffers of `[a, b, src, out]`.
    #[allow(clippy::too_many_arguments)]
    fn record_product(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        name: &'static str,
        count: u32,
        [m, k, n, mode]: [u32; 4],
        ep: Epilogue,
        diagonal: f32,
        symmetric: bool,
        [a, b, src, out]: [&UnifiedTensor; 4],
    ) -> Result<(), String> {
        if m.div_ceil(64) > 65_535 || n.div_ceil(64) > 65_535 || count > 65_535 {
            return Err(format!(
                "{count} products of {m} x {n} are too many for one dispatch"
            ));
        }
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[
                m,
                k,
                n,
                mode,
                ep.alpha.to_bits(),
                ep.beta.to_bits(),
                u32::from(symmetric),
                diagonal.to_bits(),
            ]),
        );
        engine.run_labeled(
            ctx,
            &self.product,
            KernelLabel {
                entry: "muon_product",
                layout: name,
                size_class: if m.min(k).min(n) <= 64 {
                    "min dim<=64"
                } else {
                    "min dim>64"
                },
            },
            &[
                (0, a.buffer()),
                (1, b.buffer()),
                (2, src.buffer()),
                (3, out.buffer()),
                (4, &params),
            ],
            (n.div_ceil(64), m.div_ceil(64), count),
        );
        Ok(())
    }

    /// Records `out[at..] = x / (||x||_F + eps)` for the f32 tensor `x`, left
    /// as it is. `at` counts elements of `out`. A matrix of zeros gives zeros.
    ///
    /// # Errors
    ///
    /// When `x` or `out` is not f32, or the elements of `x` do not fit in
    /// `out` from `at`.
    pub fn normalize_into(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        x: &UnifiedTensor,
        out: &UnifiedTensor,
        at: usize,
        eps: f32,
    ) -> Result<(), String> {
        let Some([count, first]) = slot(x, out, at)? else {
            return Ok(());
        };
        let elements = count as usize;
        let sums = UnifiedTensor::empty(ctx, &[elements.div_ceil(SUM_SQUARES_CHUNK)]);
        let chunks = engine.sum_squares_partial(ctx, x, &sums, 0) as u32;
        let inverse = UnifiedTensor::empty(ctx, &[1]);
        let params = uniform(ctx, bytemuck::cast_slice(&[chunks, eps.to_bits(), 0, 0]));
        engine.run(
            ctx,
            &self.inverse_norm,
            &[(0, sums.buffer()), (1, inverse.buffer()), (2, &params)],
            (1, 1, 1),
        );
        self.record_scale(engine, ctx, x, &inverse, 0, out, [count, first]);
        Ok(())
    }

    /// Records `out[at..] = x * inverse[matrix]`: the update `x` divided by the
    /// norm whose inverse [`finish_norms`](Self::finish_norms) stored for it,
    /// written into one slot of a stack. `at` counts elements of `out`.
    ///
    /// # Errors
    ///
    /// When `x`, `inverse` or `out` is not f32, `inverse` has no element
    /// `matrix`, or the elements of `x` do not fit in `out` from `at`.
    #[allow(clippy::too_many_arguments)]
    pub fn scale_into(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        x: &UnifiedTensor,
        inverse: &UnifiedTensor,
        matrix: usize,
        out: &UnifiedTensor,
        at: usize,
    ) -> Result<(), String> {
        let held = inverse.shape.iter().product::<usize>();
        let place = u32::try_from(matrix).ok().filter(|_| matrix < held);
        let (DType::FP32, Some(place)) = (inverse.dtype, place) else {
            return Err(format!(
                "no inverse norm {matrix} in a {:?} tensor of {held}",
                inverse.dtype
            ));
        };
        let Some(sizes) = slot(x, out, at)? else {
            return Ok(());
        };
        self.record_scale(engine, ctx, x, inverse, place, out, sizes);
        Ok(())
    }

    /// One `muon_scale_into` dispatch: the `count` elements of `x` times
    /// `inverse[place]` into `out` from element `first`, the sizes checked.
    #[allow(clippy::too_many_arguments)]
    fn record_scale(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        x: &UnifiedTensor,
        inverse: &UnifiedTensor,
        place: u32,
        out: &UnifiedTensor,
        [count, first]: [u32; 2],
    ) {
        let params = uniform(ctx, bytemuck::cast_slice(&[count, first, place, 0]));
        engine.run(
            ctx,
            &self.scale_into,
            &[
                (0, inverse.buffer()),
                (1, x.buffer()),
                (2, out.buffer()),
                (3, &params),
            ],
            groups64(count as usize),
        );
    }

    /// Records, for each of `matrices` matrices of one shape, the inverse
    /// Frobenius norm from its partial square-sums in `partials`, matrix after
    /// matrix, into `inverse[0..matrices]`.
    ///
    /// # Errors
    ///
    /// When `partials` or `inverse` is not f32, `chunks_per_matrix` is zero
    /// with matrices to finish, or the required range does not fit in either
    /// tensor or in a `u32`.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_norms(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        partials: &UnifiedTensor,
        inverse: &UnifiedTensor,
        chunks_per_matrix: usize,
        matrices: usize,
        eps: f32,
    ) -> Result<(), String> {
        if partials.dtype != DType::FP32 || inverse.dtype != DType::FP32 {
            return Err(format!(
                "Muon norms take f32 partials and inverse, not {:?} and {:?}",
                partials.dtype, inverse.dtype
            ));
        }
        if matrices == 0 {
            return Ok(());
        }
        if chunks_per_matrix == 0 {
            return Err("a Muon matrix has no partial square-sums".to_string());
        }
        let required = matrices.checked_mul(chunks_per_matrix).ok_or_else(|| {
            format!("{matrices} matrices of {chunks_per_matrix} partials overflow")
        })?;
        let held_partials = partials
            .shape
            .iter()
            .try_fold(1usize, |all, &d| all.checked_mul(d));
        let held_inverse = inverse
            .shape
            .iter()
            .try_fold(1usize, |all, &d| all.checked_mul(d));
        let (Some(held_partials), Some(held_inverse)) = (held_partials, held_inverse) else {
            return Err("Muon tensor size overflows usize".to_string());
        };
        if required > held_partials {
            return Err(format!(
                "{matrices} matrices of {chunks_per_matrix} partials need {required} elements, not {held_partials}"
            ));
        }
        if matrices > held_inverse {
            return Err(format!(
                "{matrices} inverse norms do not fit in {held_inverse} elements"
            ));
        }
        u32::try_from(required).map_err(|_| format!("{required} partials do not fit in a u32"))?;
        let chunks = u32::try_from(chunks_per_matrix)
            .map_err(|_| format!("{chunks_per_matrix} partials do not fit in a u32"))?;
        let count = u32::try_from(matrices)
            .map_err(|_| format!("{matrices} matrices do not fit in a u32"))?;
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[chunks, count, eps.to_bits(), 0]),
        );
        engine.run(
            ctx,
            &self.finish_norms,
            &[(0, partials.buffer()), (1, inverse.buffer()), (2, &params)],
            grid(count),
        );
        Ok(())
    }

    /// Records `weight = alpha * update[at..] + beta * weight` (`ep`), the
    /// step and the decoupled weight decay of one weight in one pass, with
    /// `at` counting elements of `update`.
    ///
    /// # Errors
    ///
    /// When `weight` or `update` is not f32, or `update` does not hold as many
    /// elements as `weight` from `at`.
    pub fn update(
        &self,
        engine: &ComputeEngine,
        ctx: &WgpuContext,
        weight: &UnifiedTensor,
        update: &UnifiedTensor,
        at: usize,
        ep: Epilogue,
    ) -> Result<(), String> {
        let Some([count, first]) = slot(weight, update, at)? else {
            return Ok(());
        };
        let params = uniform(
            ctx,
            bytemuck::cast_slice(&[count, first, ep.alpha.to_bits(), ep.beta.to_bits()]),
        );
        engine.run(
            ctx,
            &self.update,
            &[(0, update.buffer()), (1, weight.buffer()), (2, &params)],
            groups64(count as usize),
        );
        Ok(())
    }
}

/// The number of elements of `part` and `at` as `u32`, for a `part` that lies
/// in the f32 `stack` from element `at`; `None` when `part` is empty.
fn slot(
    part: &UnifiedTensor,
    stack: &UnifiedTensor,
    at: usize,
) -> Result<Option<[u32; 2]>, String> {
    if part.dtype != DType::FP32 || stack.dtype != DType::FP32 {
        return Err(format!(
            "Muon works on f32 tensors, not {:?} and {:?}",
            part.dtype, stack.dtype
        ));
    }
    let elements = part.shape.iter().product::<usize>();
    let held = stack.shape.iter().product::<usize>();
    let end = at.checked_add(elements).filter(|&end| end <= held);
    let (Some(_), Ok(count), Ok(first)) = (end, u32::try_from(elements), u32::try_from(at)) else {
        return Err(format!(
            "{elements} elements from element {at} do not lie in a tensor of {held}"
        ));
    };
    Ok((elements > 0).then_some([count, first]))
}

/// `[count, rows, cols]` of the f32 stack `x`, a 2-D tensor being a stack of
/// one. Each is at least 1 and below `u32::MAX`, as is their product.
fn stack(x: &UnifiedTensor) -> Result<[u32; 3], String> {
    let dims = match *x.shape.as_slice() {
        [rows, cols] => Some([1, rows, cols]),
        [count, rows, cols] => Some([count, rows, cols]),
        _ => None,
    };
    if let Some(dims) = dims {
        let elements = dims.iter().try_fold(1usize, |all, &d| all.checked_mul(d));
        if let (Some(_), [Ok(count), Ok(rows), Ok(cols)]) = (
            elements.and_then(|all| u32::try_from(all).ok()),
            dims.map(u32::try_from),
        ) {
            if x.dtype == DType::FP32 && count > 0 && rows > 0 && cols > 0 {
                return Ok([count, rows, cols]);
            }
        }
    }
    Err(format!(
        "Muon multiplies non-empty f32 matrices, not {:?} {:?}",
        x.dtype, x.shape
    ))
}

/// Refuses an `x` that is not an f32 stack of `shape`.
fn expect_stack(x: &UnifiedTensor, shape: [u32; 3]) -> Result<(), String> {
    let found = stack(x)?;
    if found == shape {
        return Ok(());
    }
    Err(format!("Muon expects a stack of {shape:?}, not {found:?}"))
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{immediate_params, source, MuonKernels, MuonLimitError, LANES};

    fn validate(src: &str, capabilities: naga::valid::Capabilities) -> naga::Module {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(m) => m,
            Err(e) => panic!("muon: WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let mut validator =
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
        if let Err(e) = validator.validate(&module) {
            panic!("muon: WGSL validation error:\n{}", e.emit_to_string(src));
        }
        module
    }

    #[test]
    fn the_momentum_and_norm_passes_take_the_checked_workgroup() {
        let module = validate(&source(), naga::valid::Capabilities::empty());
        for name in ["muon_momentum", "muon_finish_norms"] {
            let entry = module.entry_points.iter().find(|e| e.name == name);
            assert_eq!(
                entry.map(|e| e.workgroup_size),
                Some([LANES, 1, 1]),
                "{name}"
            );
        }
    }

    #[test]
    fn sizes_above_a_device_limit_are_refused() {
        let limits = wgpu::Limits::default();
        // The matrices of SmolLM2-135M.
        for shape in [[576, 576], [576, 192], [1536, 576], [576, 1536]] {
            assert_eq!(MuonKernels::check_limits(&limits, shape, 90), Ok(()));
        }
        let small = wgpu::Limits {
            max_storage_buffer_binding_size: 1000,
            ..wgpu::Limits::default()
        };
        let binding = |shape, matrices| match MuonKernels::check_limits(&small, shape, matrices) {
            Err(MuonLimitError::Binding { bytes, most, .. }) => Some((bytes, most)),
            _ => None,
        };
        assert_eq!(MuonKernels::check_limits(&small, [10, 25], 250), Ok(()));
        assert_eq!(binding([10, 26], 1), Some((1040, 1000)));
        assert_eq!(binding([10, 10], 251), Some((1004, 1000)));
        // A matrix of two chunks has two sums.
        let medium = wgpu::Limits {
            max_buffer_size: 20_000,
            ..wgpu::Limits::default()
        };
        assert_eq!(MuonKernels::check_limits(&medium, [1, 4097], 2500), Ok(()));
        assert_eq!(
            MuonKernels::check_limits(&medium, [1, 4097], 2501),
            Err(MuonLimitError::Binding {
                tensor: "the chunk sums of one shape",
                bytes: 20_008,
                most: 20_000
            })
        );
        let workgroup = |limits| match MuonKernels::check_limits(&limits, [4, 4], 1) {
            Err(MuonLimitError::Workgroup { need, most, .. }) => Some((need, most)),
            _ => None,
        };
        let memory = wgpu::Limits {
            max_compute_workgroup_storage_size: 1023,
            ..wgpu::Limits::default()
        };
        assert_eq!(workgroup(memory), Some((1024, 1023)));
        let invocations = wgpu::Limits {
            max_compute_invocations_per_workgroup: 128,
            ..wgpu::Limits::default()
        };
        assert_eq!(workgroup(invocations), Some((256, 128)));
        let along_x = wgpu::Limits {
            max_compute_workgroup_size_x: 255,
            ..wgpu::Limits::default()
        };
        assert_eq!(workgroup(along_x), Some((256, 255)));
        let refused = MuonKernels::check_limits(&limits, [1 << 17, 1 << 15], 1);
        assert_eq!(
            refused,
            Err(MuonLimitError::Elements {
                rows: 1 << 17,
                cols: 1 << 15
            })
        );
    }

    #[test]
    fn the_norm_shader_validates() {
        validate(&source(), naga::valid::Capabilities::empty());
    }

    #[test]
    fn the_norm_shader_validates_with_immediates() {
        let src = immediate_params(&source());
        assert!(!src.contains("var<uniform>"));
        let module = validate(&src, naga::valid::Capabilities::IMMEDIATES);
        assert_eq!(
            naga::valid::ImmediateSlots::size_for_module(&module),
            super::super::IMMEDIATE_BYTES
        );
    }
}
