//! The 16-bit form of the activation kernels.
//!
//! kernels.wgsl is compiled twice. The core module reads and writes its
//! activation bindings as f32 (act_f32.wgsl). The module built here reads and
//! writes them as halves (act_f16.wgsl, with act_kernels_f16.wgsl for what
//! only kernels.wgsl needs): a load is exact, sums and products
//! stay in f32, and every store rounds, with infinity for a value that is out
//! of range. It also holds the entry points that exist only in 16 bits
//! (act16_extra.wgsl). It is built on the first 16-bit dispatch, and only on a
//! device with `SHADER_F16`. The `dtype` of the operands picks the module.

use super::{groups64, immediate_params, uniform, Arg, ComputeEngine, Kernel, LazyKernel};
use crate::{DType, UnifiedTensor, WgpuContext};
use std::sync::OnceLock;

/// Binding of the element count that a kernel with no parameters of its own
/// reads in the 16-bit module (act_kernels_f16.wgsl).
const ACT_PARAMS_BINDING: u32 = 8;

/// How a kernel stores its activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Store {
    /// As f32, in the core module.
    F32,
    /// As f16, in the 16-bit module.
    F16,
}

/// The store of a kernel whose activation operands are stored as `act` and
/// whose other float operands as `f32s`, on a device that has `SHADER_F16` or
/// not. The error says why the operands fit neither module. Without an f16
/// activation operand the kernel is the 32-bit one, which would read the
/// halves of an f16 operand as floats, so the rest must not be f16 either.
fn choose(
    mut act: impl Iterator<Item = DType> + Clone,
    mut f32s: impl Iterator<Item = DType>,
    has_f16: bool,
) -> Result<Store, &'static str> {
    if !act.clone().any(|d| d == DType::FP16) {
        if f32s.any(|d| d == DType::FP16) {
            return Err("only the activation operands of a kernel may be f16");
        }
        return Ok(Store::F32);
    }
    if !has_f16 {
        return Err("f16 activations need a device with SHADER_F16");
    }
    if act.any(|d| d != DType::FP16) {
        return Err("the activation operands of a kernel must be all f16 or all f32");
    }
    if f32s.any(|d| d != DType::FP32) {
        return Err("the other operands of a kernel on f16 activations must be f32");
    }
    Ok(Store::F16)
}

fn f16_operand<'n, 'a>(
    operands: impl IntoIterator<Item = (&'n str, &'a UnifiedTensor)>,
) -> Option<&'n str> {
    operands
        .into_iter()
        .find(|(_, t)| t.dtype == DType::FP16)
        .map(|(name, _)| name)
}

fn refusal(kernel: &str, name: &str) -> String {
    format!("{kernel}: {name} is f16, and this kernel has no 16-bit form")
}

/// Refuses the first f16 tensor of `operands` for `kernel`, which has no
/// 16-bit form and would read the halves as f32.
///
/// # Errors
///
/// Names the kernel and the operand.
pub(super) fn no_f16<'n, 'a>(
    kernel: &str,
    operands: impl IntoIterator<Item = (&'n str, &'a UnifiedTensor)>,
) -> Result<(), String> {
    f16_operand(operands).map_or(Ok(()), |name| Err(refusal(kernel, name)))
}

/// [`no_f16`] for a method that returns no error.
///
/// # Panics
///
/// When one of `operands` is f16, before anything is recorded.
pub(super) fn assert_no_f16<'n, 'a>(
    kernel: &str,
    operands: impl IntoIterator<Item = (&'n str, &'a UnifiedTensor)>,
) {
    let found = f16_operand(operands);
    assert!(
        found.is_none(),
        "{}",
        found.map_or_else(String::new, |name| refusal(kernel, name))
    );
}

/// What the engine keeps for f16 activations.
pub(super) struct Act16 {
    /// Whether the device has `SHADER_F16`.
    enabled: bool,
    /// The 16-bit module, built on its first dispatch.
    module: OnceLock<wgpu::ShaderModule>,
    /// `embedding_gather` from a table of f16 activations.
    pub(super) gather_rows: LazyKernel,
    /// `embedding_scatter` into the gradient of f16 activations.
    pub(super) scatter_rows: LazyKernel,
    /// The cast of f32 values to f16 activations.
    to_f16: LazyKernel,
    /// The cast of f16 activations to f32.
    to_f32: LazyKernel,
}

impl Act16 {
    pub(super) fn new(ctx: &WgpuContext) -> Self {
        Self {
            enabled: ctx.device.features().contains(wgpu::Features::SHADER_F16),
            module: OnceLock::new(),
            gather_rows: LazyKernel::new("embedding_gather_act"),
            scatter_rows: LazyKernel::new("embedding_scatter_act"),
            to_f16: LazyKernel::new("cast_f32_to_f16"),
            to_f32: LazyKernel::new("cast_f16_to_f32"),
        }
    }
}

/// The WGSL of the 16-bit module: kernels.wgsl over the 16-bit storage, and
/// the entry points that only it has. The matmul, attention and fused shaders
/// are not in it.
fn source(immediates: bool) -> String {
    let src = format!(
        "{}\n{}\n{}\n{}",
        include_str!("../shaders/act_f16.wgsl"),
        include_str!("../shaders/act_kernels_f16.wgsl"),
        include_str!("../shaders/kernels.wgsl"),
        include_str!("../shaders/act16_extra.wgsl")
    );
    let src = if immediates {
        immediate_params(&src)
    } else {
        src
    };
    // An `enable` comes before every declaration.
    format!("enable f16;\n{src}")
}

impl LazyKernel {
    /// The kernel of this entry point in the 16-bit module. It takes its sizes
    /// from its parameters, so it binds whole buffers: the bytes of an odd
    /// number of halves are no legal size for a binding.
    fn get_f16(&self, ctx: &WgpuContext, module: &wgpu::ShaderModule) -> &Kernel {
        self.f16.get_or_init(|| Kernel {
            exact_sizes: false,
            ..Kernel::new(ctx, module, self.entry_point)
        })
    }
}

impl ComputeEngine {
    /// The store of a kernel with activation operands `act` and other float
    /// operands `f32s`, or why they fit neither module.
    pub(super) fn store_of(
        &self,
        act: &[&UnifiedTensor],
        f32s: &[&UnifiedTensor],
    ) -> Result<Store, &'static str> {
        choose(
            act.iter().map(|t| t.dtype),
            f32s.iter().map(|t| t.dtype),
            self.act16.enabled,
        )
    }

    /// [`store_of`](Self::store_of) for a method that returns no error.
    ///
    /// # Panics
    ///
    /// When the operands fit neither module, as the engine does for operands
    /// of the wrong shape.
    pub(super) fn store(&self, act: &[&UnifiedTensor], f32s: &[&UnifiedTensor]) -> Store {
        let chosen = self.store_of(act, f32s);
        assert!(chosen.is_ok(), "{}", chosen.err().unwrap_or_default());
        chosen.unwrap_or(Store::F32)
    }

    /// Records a kernel whose float operands are all activations, each at its
    /// binding, and that works on as many elements as `counted` holds.
    ///
    /// # Panics
    ///
    /// As [`store`](Self::store).
    pub(super) fn run_activations<const K: usize>(
        &self,
        ctx: &WgpuContext,
        kernel: &LazyKernel,
        operands: [(u32, &UnifiedTensor); K],
        counted: &UnifiedTensor,
        groups: (u32, u32, u32),
    ) {
        let store = self.store(&operands.map(|(_, tensor)| tensor), &[]);
        let entries = operands.map(|(binding, tensor)| (binding, tensor.buffer() as &dyn Arg));
        let count = counted.shape.iter().product();
        self.run_act(ctx, store, kernel, &entries, Some(count), groups);
    }

    /// Records `kernel` of the module for `store`. A kernel with no parameters
    /// of its own gets `count`, the number of elements it works on; the 32-bit
    /// one reads that from the length of a binding instead.
    pub(super) fn run_act(
        &self,
        ctx: &WgpuContext,
        store: Store,
        kernel: &LazyKernel,
        entries: &[(u32, &dyn Arg)],
        count: Option<usize>,
        groups: (u32, u32, u32),
    ) {
        if store == Store::F32 {
            return self.run(ctx, kernel, entries, groups);
        }
        let module = self.act16.module.get_or_init(|| {
            let src = source(self.immediates);
            ctx.shader_checks().module(&ctx.device, "Kernels f16", src)
        });
        let kernel = kernel.get_f16(ctx, module);
        let count =
            count.map(|n| uniform(ctx, bytemuck::cast_slice(&[n as u32, 0u32, 0u32, 0u32])));
        let mut entries: Vec<(u32, &dyn Arg)> = entries.to_vec();
        if let Some(count) = &count {
            entries.push((ACT_PARAMS_BINDING, count));
        }
        self.run(ctx, kernel, &entries, groups);
    }

    /// Writes into `dst`, f16 activations, the values of `src`, f32: each is
    /// rounded to the nearest half, ties to even, and one above 65504 in size
    /// becomes infinity with its sign.
    ///
    /// # Errors
    ///
    /// When `src` is not f32 or `dst` not f16, when they do not hold as many
    /// values, and on a device without `SHADER_F16`. Nothing is dispatched
    /// then.
    pub fn cast_to_f16(
        &self,
        ctx: &WgpuContext,
        src: &UnifiedTensor,
        dst: &UnifiedTensor,
    ) -> Result<(), String> {
        let dtypes = [DType::FP32, DType::FP16];
        self.cast(ctx, &self.act16.to_f16, src, dst, dtypes)
    }

    /// Writes into `dst`, f32, the values of `src`, f16 activations. Every half
    /// is exact in f32.
    ///
    /// # Errors
    ///
    /// As [`cast_to_f16`](Self::cast_to_f16), for an f16 `src` and an f32
    /// `dst`.
    pub fn cast_to_f32(
        &self,
        ctx: &WgpuContext,
        src: &UnifiedTensor,
        dst: &UnifiedTensor,
    ) -> Result<(), String> {
        let dtypes = [DType::FP16, DType::FP32];
        self.cast(ctx, &self.act16.to_f32, src, dst, dtypes)
    }

    /// Records the cast `kernel` from `src` to `dst`, which must have the
    /// dtypes `want`.
    fn cast(
        &self,
        ctx: &WgpuContext,
        kernel: &LazyKernel,
        src: &UnifiedTensor,
        dst: &UnifiedTensor,
        want: [DType; 2],
    ) -> Result<(), String> {
        let got = [src.dtype, dst.dtype];
        if got != want {
            return Err(format!("this cast goes {want:?} and got {got:?}"));
        }
        let n = src.shape.iter().product::<usize>();
        let room = dst.shape.iter().product::<usize>();
        if n != room {
            return Err(format!(
                "a cast of {n} values needs a dst of {n}, not {room}"
            ));
        }
        let half = if src.dtype == DType::FP16 { src } else { dst };
        let store = self.store_of(&[half], &[])?;
        if n == 0 {
            return Ok(());
        }
        let params = uniform(ctx, bytemuck::cast_slice(&[n as u32, 0u32, 0u32, 0u32]));
        let entries: [(u32, &dyn Arg); 3] = [(0, src.buffer()), (1, dst.buffer()), (2, &params)];
        self.run_act(ctx, store, kernel, &entries, None, groups64(n));
        Ok(())
    }

    /// Whether activations may be f16: the device has `SHADER_F16`, so the
    /// 16-bit kernels and casts run.
    #[must_use]
    pub fn has_act16(&self) -> bool {
        self.act16.enabled
    }

    /// This engine as on a device without `SHADER_F16`, for tests of what a
    /// 16-bit request does there.
    #[doc(hidden)]
    #[must_use]
    pub fn without_shader_f16(mut self) -> Self {
        self.act16.enabled = false;
        self
    }

    /// Whether the 16-bit module has been built.
    #[doc(hidden)]
    pub fn act16_module_built(&self) -> bool {
        self.act16.module.get().is_some()
    }
}

/// Checks of generated WGSL that need no GPU.
#[cfg(test)]
#[allow(clippy::panic)]
pub(super) mod wgsl_check {
    use naga::{Expression, Handle, ScalarKind};

    /// Parses and validates `src`, asserts that no sum, product or function in
    /// it takes a 16-bit float and that it holds a 16-bit value at all, and
    /// returns the names of its entry points.
    pub(crate) fn widens_before_arithmetic(src: &str) -> Vec<String> {
        let module = match naga::front::wgsl::parse_str(src) {
            Ok(module) => module,
            Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(src)),
        };
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("WGSL validation error:\n{e:?}"));
        let functions = module.functions.iter().map(|(h, f)| (f, &info[h]));
        let entries = module.entry_points.iter().enumerate();
        let entries = entries.map(|(i, entry)| (&entry.function, info.get_entry_point(i)));
        let mut halves = 0;
        for (function, info) in functions.chain(entries) {
            let narrow = |h: Handle<Expression>| {
                let scalar = info[h].ty.inner_with(&module.types).scalar();
                scalar.is_some_and(|s| s.kind == ScalarKind::Float && s.width == 2)
            };
            for (handle, expression) in function.expressions.iter() {
                halves += usize::from(narrow(handle));
                let operands = match *expression {
                    Expression::Unary { expr, .. } => vec![Some(expr)],
                    Expression::Binary { left, right, .. } => vec![Some(left), Some(right)],
                    Expression::Math {
                        arg,
                        arg1,
                        arg2,
                        arg3,
                        ..
                    } => vec![Some(arg), arg1, arg2, arg3],
                    _ => Vec::new(),
                };
                assert!(
                    !operands.into_iter().flatten().any(narrow),
                    "16-bit arithmetic in {:?}: {expression:?}",
                    function.name
                );
            }
        }
        // The walk did see the loads it lets through.
        assert!(halves > 0);
        module.entry_points.into_iter().map(|e| e.name).collect()
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::{choose, wgsl_check::widens_before_arithmetic, Store};
    use crate::DType::{self, FP16, FP32, Q4};

    fn pick(act: &[DType], f32s: &[DType], has_f16: bool) -> Result<Store, &'static str> {
        choose(act.iter().copied(), f32s.iter().copied(), has_f16)
    }

    #[test]
    fn without_an_f16_activation_the_kernel_is_the_32_bit_one() {
        for has_f16 in [false, true] {
            assert_eq!(pick(&[FP32, FP32], &[], has_f16), Ok(Store::F32));
            // Of the other operands only an f16 one is looked at.
            assert_eq!(pick(&[FP32, FP32], &[FP32, Q4], has_f16), Ok(Store::F32));
            assert!(pick(&[FP32, FP32], &[FP32, FP16], has_f16).is_err());
        }
    }

    #[test]
    fn f16_activations_with_f32_parameters_pick_the_16_bit_kernel() {
        assert_eq!(pick(&[FP16, FP16], &[], true), Ok(Store::F16));
        assert_eq!(pick(&[FP16], &[FP32, FP32], true), Ok(Store::F16));
    }

    #[test]
    fn operands_that_disagree_are_refused() {
        for (act, f32s) in [
            (&[FP16, FP32][..], &[][..]),
            (&[FP32, FP16], &[]),
            (&[FP16, FP16], &[FP16]),
            (&[FP16, FP16], &[Q4]),
        ] {
            assert!(pick(act, f32s, true).is_err(), "{act:?} {f32s:?}");
        }
    }

    #[test]
    fn a_device_without_shader_f16_refuses_f16_activations() {
        let refused = pick(&[FP16, FP16], &[], false);
        assert!(refused.is_err_and(|why| why.contains("SHADER_F16")));
    }

    /// The 16-bit module parses and validates, with its parameters in either
    /// form, and no sum, product or function in it takes a 16-bit float: every
    /// value is widened before any arithmetic. No GPU is needed.
    #[test]
    fn the_16_bit_module_validates_and_does_all_arithmetic_in_32_bits() {
        for immediates in [false, true] {
            let entries = widens_before_arithmetic(&super::source(immediates));
            assert!(!entries.is_empty());
        }
    }
}
