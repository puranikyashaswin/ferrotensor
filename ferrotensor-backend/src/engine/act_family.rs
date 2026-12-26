//! The matmul and attention kernels for f16 activations.
//!
//! The core module holds these kernels with f32 activations. Their shaders
//! name the storage of an activation they only read (`ACT_IN`) apart from
//! that of one they store (`ACT`), so a mix with f16 in it is the same source
//! under another act_in_*.wgsl and act_*.wgsl. Each mix is its own module,
//! built on its first dispatch. A weight is not an activation: its format
//! picks the entry point, in every module alike. The small-M kernels, one
//! module per tile, take the same prefixes.

use super::act16::Store;
use super::{family_source, immediate_params, ComputeEngine, Kernel, KernelSource, LazyKernel};
use crate::{DType, UnifiedTensor, WgpuContext};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

/// How a kernel stores the activations it reads and the ones it writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Acts {
    pub(super) input: Store,
    pub(super) output: Store,
}

impl Acts {
    /// f32 read and written: the kernels of the core module.
    pub(super) const F32: Self = Self {
        input: Store::F32,
        output: Store::F32,
    };

    /// The storages of a kernel that reads `input` and writes `output`. The
    /// caller has refused every other dtype than the two.
    pub(super) fn of(input: &UnifiedTensor, output: &UnifiedTensor) -> Self {
        let store = |tensor: &UnifiedTensor| {
            if tensor.dtype == DType::FP16 {
                Store::F16
            } else {
                Store::F32
            }
        };
        Self {
            input: store(input),
            output: store(output),
        }
    }

    /// Which of the modules holds this mix; `None` for the core module.
    fn slot(self) -> Option<usize> {
        match (self.input, self.output) {
            (Store::F32, Store::F32) => None,
            (Store::F16, Store::F16) => Some(0),
            (Store::F16, Store::F32) => Some(1),
            (Store::F32, Store::F16) => Some(2),
        }
    }
}

/// The modules of the mixes with f16 in them and the pipelines made from them.
#[derive(Default)]
pub(super) struct ActFamilies {
    modules: [OnceLock<wgpu::ShaderModule>; 3],
    kernels: Mutex<HashMap<(Acts, &'static str), Arc<Kernel>>>,
}

/// The kernel of one entry point for one mix of activation storages.
pub(super) enum FamilyKernel<'k> {
    /// f32 activations: the kernel of the core module.
    Core(&'k LazyKernel),
    /// A mix with f16: the kernel of its module.
    Mixed(Arc<Kernel>),
}

impl KernelSource for FamilyKernel<'_> {
    fn resolve<'a>(&'a self, ctx: &WgpuContext, module: &wgpu::ShaderModule) -> &'a Kernel {
        match self {
            Self::Core(kernel) => kernel.resolve(ctx, module),
            Self::Mixed(kernel) => kernel,
        }
    }
}

/// The WGSL of the module for `acts`, a mix with f16 in it.
fn source(acts: Acts, immediates: bool) -> String {
    prefixed(acts, &family_source(), immediates)
}

/// `kernels` behind the declarations of the storages of `acts`, with their
/// parameters as immediates when `immediates` is set.
pub(super) fn prefixed(acts: Acts, kernels: &str, immediates: bool) -> String {
    let stored = match acts.output {
        Store::F32 => include_str!("../shaders/act_f32.wgsl"),
        Store::F16 => include_str!("../shaders/act_f16.wgsl"),
    };
    let read = match acts.input {
        Store::F32 => include_str!("../shaders/act_in_f32.wgsl"),
        Store::F16 => include_str!("../shaders/act_in_f16.wgsl"),
    };
    let src = format!("{stored}\n{read}\n{kernels}");
    let src = if immediates {
        immediate_params(&src)
    } else {
        src
    };
    // An `enable` comes before every declaration.
    if acts == Acts::F32 {
        src
    } else {
        format!("enable f16;\n{src}")
    }
}

impl ComputeEngine {
    /// The kernel of the entry point of `core` for the activations of `acts`.
    /// A mix with f16 needs `SHADER_F16`, which the caller has checked.
    pub(super) fn family_kernel<'k>(
        &self,
        ctx: &WgpuContext,
        acts: Acts,
        core: &'k LazyKernel,
    ) -> FamilyKernel<'k> {
        let Some(slot) = acts.slot() else {
            return FamilyKernel::Core(core);
        };
        let module = self.act_family.modules[slot].get_or_init(|| {
            let src = source(acts, self.immediates);
            ctx.shader_checks()
                .module(&ctx.device, "Matmul and attention kernels f16", src)
        });
        let mut kernels = self
            .act_family
            .kernels
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let kernel = kernels
            .entry((acts, core.entry_point))
            .or_insert_with(|| Arc::new(Kernel::new(ctx, module, core.entry_point)));
        FamilyKernel::Mixed(Arc::clone(kernel))
    }
}

#[cfg(test)]
mod tests {
    use super::{source, Acts};
    use crate::engine::act16::{wgsl_check::widens_before_arithmetic, Store};

    /// Each mix with f16 parses and validates, with its parameters in either
    /// form, holds the matmul and attention entry points and widens every 16-bit value
    /// before any arithmetic. No GPU is needed.
    #[test]
    fn every_mix_validates_and_does_all_arithmetic_in_32_bits() {
        let mut slots = Vec::new();
        for input in [Store::F32, Store::F16] {
            for output in [Store::F32, Store::F16] {
                let acts = Acts { input, output };
                slots.push(acts.slot());
                if acts == Acts::F32 {
                    continue;
                }
                for immediates in [false, true] {
                    let mut entries = widens_before_arithmetic(&source(acts, immediates));
                    entries.sort_unstable();
                    assert_eq!(
                        entries,
                        [
                            "flash_attention_decode",
                            "flash_attention_v2_metal",
                            "flash_bwd_dk_dv",
                            "flash_bwd_dq",
                            "flash_group_sum",
                            "matmul_blocked",
                            "matmul_blocked_h",
                            "matmul_split_reduce",
                            "matmul_thin",
                            "matmul_thin_h",
                            "matvec",
                            "matvec_h",
                        ]
                    );
                }
            }
        }
        // The core module for f32 alone, and a slot of its own for each other.
        slots.sort_unstable();
        assert_eq!(slots, [None, Some(0), Some(1), Some(2)]);
    }
}
