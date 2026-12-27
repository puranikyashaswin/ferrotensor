//! GPU Backend Module
//!
//! Low-level GPU compute via wgpu: the WGSL kernels and the engine that
//! compiles and dispatches them.

mod chain;
mod compute;
mod kernels;

pub(crate) use chain::{folds_on_one_value, may_fold_to_a_constant, FUSED_LOAD, NO_STORE};
pub use compute::ComputeEngine;
pub(crate) use compute::{ChainRun, Dispatch, Kernel, KernelId, FUSED_STORAGE_BINDINGS};
pub(crate) use kernels::{binary_op, reduce_op, unary_op, KERNELS_WGSL};
