//! GPU Backend Module
//!
//! Low-level GPU compute via wgpu: the WGSL kernels and the engine that
//! compiles and dispatches them.

mod chain;
mod compute;
mod kernels;

#[cfg(test)]
pub(crate) use chain::repeats_a_value;
pub(crate) use chain::{FUSED_LOAD, NO_STORE};
pub use compute::ComputeEngine;
pub(crate) use compute::{Dispatch, Kernel, KernelId, FUSED_STORAGE_BINDINGS};
pub(crate) use kernels::{binary_op, reduce_op, unary_op, KERNELS_WGSL};
