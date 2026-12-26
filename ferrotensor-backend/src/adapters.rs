//! What GPUs wgpu can see on this machine, and a quick correctness check of
//! the kernels on the one Ferrotensor uses.
//!
//! `ferrotensor info` prints [`list_adapters`] and, with `--check`, runs
//! [`self_check`]. Both are meant for bug reports and for trying Ferrotensor
//! on hardware it has not been tested on yet.

use crate::{ComputeEngine, KernelTimingMode, ReadbackError, UnifiedTensor, WgpuContext};

/// One adapter wgpu found, with the limits that matter for the kernels.
#[derive(Clone, Debug, PartialEq)]
pub struct AdapterReport {
    /// Adapter name reported by the driver, e.g. `"Apple M2"`.
    pub name: String,
    /// GPU vendor from the PCI vendor id, e.g. `"AMD"`, or the id in hex.
    pub vendor: String,
    /// `"DiscreteGpu"`, `"IntegratedGpu"`, `"Cpu"` (a software rasteriser), ...
    pub device_type: String,
    /// Graphics API: `"Metal"`, `"Vulkan"`, `"Dx12"` or `"Gl"`.
    pub backend: String,
    /// Driver name and version, when the backend reports them.
    pub driver: String,
    /// Largest single buffer, in bytes.
    pub max_buffer_size: u64,
    /// Largest storage buffer a kernel can bind, in bytes.
    pub max_storage_buffer_binding_size: u64,
    /// Most threads in one workgroup.
    pub max_compute_invocations_per_workgroup: u32,
    /// Workgroup shared memory, in bytes.
    pub max_compute_workgroup_storage_size: u32,
    /// Whether the adapter supports `f16` in shaders.
    pub shader_f16: bool,
    /// How `--profile` would time kernels here; `None` without timestamp
    /// queries.
    pub kernel_timing: Option<KernelTimingMode>,
    /// Cooperative-matrix shapes and types the adapter offers; empty without
    /// them.
    pub cooperative_matrix: Vec<CoopMatrixConfig>,
    /// Whether [`WgpuContext::new`] picks this adapter.
    pub selected: bool,
}

/// One cooperative-matrix configuration: an `M x K` times `K x N` product
/// with inputs of `ab_type` accumulated into `cr_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopMatrixConfig {
    /// Rows of A and of the result.
    pub m: u32,
    /// Columns of B and of the result.
    pub n: u32,
    /// Columns of A and rows of B.
    pub k: u32,
    /// Element type of A and B: `"f16"`, `"f32"`, `"i32"` or `"u32"`.
    pub ab_type: &'static str,
    /// Element type of the accumulator and the result.
    pub cr_type: &'static str,
    /// Whether the accumulation can saturate instead of overflowing.
    pub saturating_accumulation: bool,
}

fn scalar_name(ty: wgpu::CooperativeScalarType) -> &'static str {
    match ty {
        wgpu::CooperativeScalarType::F32 => "f32",
        wgpu::CooperativeScalarType::F16 => "f16",
        wgpu::CooperativeScalarType::I32 => "i32",
        wgpu::CooperativeScalarType::U32 => "u32",
    }
}

/// The cooperative-matrix configurations `adapter` offers, or none when it
/// lacks [`wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX`].
pub fn cooperative_matrix_configs(adapter: &wgpu::Adapter) -> Vec<CoopMatrixConfig> {
    if !adapter
        .features()
        .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX)
    {
        return Vec::new();
    }
    adapter
        .cooperative_matrix_properties()
        .into_iter()
        .map(|p| CoopMatrixConfig {
            m: p.m_size,
            n: p.n_size,
            k: p.k_size,
            ab_type: scalar_name(p.ab_type),
            cr_type: scalar_name(p.cr_type),
            saturating_accumulation: p.saturating_accumulation,
        })
        .collect()
}

/// Environment variable that sets the policy for wgpu's experimental
/// cooperative-matrix feature, see [`CoopPolicy`]: `0` keeps the scalar
/// kernels and never asks for the feature, `1` asks for it on any adapter
/// that has it, and unset asks for it only on an adapter in the allowlist of
/// [`coop_default_allowed`].
pub const EXPERIMENTAL_ENV: &str = "FERROTENSOR_EXPERIMENTAL";

/// Whether the cooperative-matrix kernels are wanted, from
/// [`EXPERIMENTAL_ENV`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoopPolicy {
    /// `FERROTENSOR_EXPERIMENTAL=0` (or any value other than `1`): the
    /// feature is not requested and every kernel is the scalar one.
    Off,
    /// `FERROTENSOR_EXPERIMENTAL=1`: the feature is requested on any adapter
    /// that has it, and no self-check can turn it off.
    Forced,
    /// Unset: the feature is requested on an adapter that passes
    /// [`coop_default_allowed`], and a failed self-check turns it off.
    Default,
}

impl CoopPolicy {
    /// The policy a value of [`EXPERIMENTAL_ENV`] names; unset or empty is
    /// [`Default`](Self::Default), and a value other than `1` keeps what it
    /// meant before the default changed, [`Off`](Self::Off).
    #[must_use]
    pub fn from_env_value(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            None | Some("") => Self::Default,
            Some("1") => Self::Forced,
            Some(_) => Self::Off,
        }
    }

    /// The policy of this process's environment.
    #[must_use]
    pub fn current() -> Self {
        Self::from_env_value(std::env::var(EXPERIMENTAL_ENV).ok().as_deref())
    }
}

/// What the cooperative-matrix kernels are doing on an engine, as `info`
/// reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoopDefault {
    /// Routing matmuls and attention to them because of the allowlist and a
    /// passed self-check.
    On,
    /// Not in use: the policy, the adapter or the device keeps the scalar
    /// kernels.
    Off,
    /// In use because `FERROTENSOR_EXPERIMENTAL=1` asked for them.
    Forced,
    /// The allowlist let them in and the self-check failed, now or in an
    /// earlier run on this adapter and driver.
    Refused,
}

impl CoopDefault {
    /// The word `info --json` writes for it.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::On => "on",
            Self::Off => "off",
            Self::Forced => "forced",
            Self::Refused => "refused by self-check",
        }
    }
}

/// Whether an adapter is one the cooperative kernels were measured on and
/// may run by default: Vulkan on an NVIDIA GPU (PCI vendor 0x10de) whose
/// subgroups all have 32 threads and that offers 16x16x16 f16 fragments
/// accumulated in f32, or Metal on an Apple GPU (its name starts with
/// "Apple") that offers 8x8x8 f16 fragments accumulated in f32. wgpu-hal
/// reports a Metal subgroup size of 4 to 64, so the Apple name stands for the
/// 32-wide simdgroups the kernels need. DX12, software rasterisers, other
/// vendors and Macs with an AMD or Intel GPU are never in it.
#[must_use]
pub fn coop_default_allowed(
    backend: wgpu::Backend,
    (vendor, name): (u32, &str),
    subgroup_sizes: (u32, u32),
    configs: &[CoopMatrixConfig],
) -> bool {
    let has = |size: u32| {
        configs.iter().any(|c| {
            (c.m, c.n, c.k) == (size, size, size) && c.ab_type == "f16" && c.cr_type == "f32"
        })
    };
    match backend {
        wgpu::Backend::Vulkan => vendor == NVIDIA && subgroup_sizes == (32, 32) && has(16),
        wgpu::Backend::Metal => name.starts_with("Apple") && has(8),
        _ => false,
    }
}

/// Whether the device for `adapter` is asked for the cooperative-matrix
/// feature under the process's [`CoopPolicy`].
pub(crate) fn coop_requested(adapter: &wgpu::Adapter) -> bool {
    match CoopPolicy::current() {
        CoopPolicy::Off => false,
        CoopPolicy::Forced => adapter
            .features()
            .contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX),
        CoopPolicy::Default => {
            let info = adapter.get_info();
            coop_default_allowed(
                info.backend,
                (info.vendor, &info.name),
                (info.subgroup_min_size, info.subgroup_max_size),
                &cooperative_matrix_configs(adapter),
            )
        }
    }
}

/// The optional features [`WgpuContext`] asks for when `adapter` has them:
/// `f16` and 16-bit integers in shaders, immediates when they hold the largest kernel
/// parameters (not on DX12), subgroup operations on an adapter whose
/// subgroups all have one size, and cooperative matrices when the
/// [`CoopPolicy`] wants them on this adapter. None of them is required.
pub fn optional_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    let mut wanted = wgpu::Features::SHADER_F16 | wgpu::Features::SHADER_I16;
    // naga's HLSL writer cannot yet translate an immediate that is not a
    // struct (gfx-rs/wgpu#5683), and most kernel parameters are vectors or
    // arrays, so DX12 keeps uniform buffers.
    let hlsl = adapter.get_info().backend == wgpu::Backend::Dx12;
    if !hlsl && adapter.limits().max_immediate_size >= crate::engine::IMMEDIATE_BYTES {
        wanted |= wgpu::Features::IMMEDIATES;
    }
    // Asking for subgroup operations changes how Vulkan builds every
    // pipeline, and the decode matvec sizes its workgroup memory by the
    // subgroup size, so they are asked for only when there is one size.
    let info = adapter.get_info();
    // wgpu-hal reports Metal subgroups of 4 to 64, but an Apple GPU's
    // simdgroups are 32 wide; the 4-bit matvec reduces with them there.
    if info.subgroup_min_size == info.subgroup_max_size
        || (info.backend == wgpu::Backend::Metal && info.name.starts_with("Apple"))
    {
        wanted |= wgpu::Features::SUBGROUP;
    }
    if coop_requested(adapter) {
        wanted |= wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        // Kernels on matrices of bytes, which WGSL has no name for, reach the driver as
        // SPIR-V.
        if has_matrices_of_bytes(info.backend, info.vendor) {
            wanted |= wgpu::Features::PASSTHROUGH_SHADERS;
        }
    }
    adapter.features() & wanted
}

/// Whether a GPU that has cooperative matrices of f16 under `backend` has those of signed
/// bytes too, 32 wide, with sums in `i32`: NVIDIA's Vulkan driver.
pub(crate) fn has_matrices_of_bytes(backend: wgpu::Backend, vendor: u32) -> bool {
    backend == wgpu::Backend::Vulkan && vendor == NVIDIA
}

/// The PCI vendor id of NVIDIA.
const NVIDIA: u32 = 0x10de;

/// The token wgpu needs before a device may enable an experimental feature
/// in `features`; disabled when there is none.
pub(crate) fn experimental_features(features: wgpu::Features) -> wgpu::ExperimentalFeatures {
    if features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX) {
        enable_experimental_features()
    } else {
        wgpu::ExperimentalFeatures::disabled()
    }
}

#[expect(
    unsafe_code,
    reason = "wgpu marks opting in to experimental features unsafe; see the SAFETY note"
)]
fn enable_experimental_features() -> wgpu::ExperimentalFeatures {
    // SAFETY: the opt-in lets the device enable the experimental
    // cooperative-matrix feature, and wgpu warns that its implementation may
    // have undefined behaviour. Ferrotensor does dispatch cooperative-matrix
    // shaders then, so this call is reached only when the feature is
    // requested: with `FERROTENSOR_EXPERIMENTAL=1` (on Metal only on an Apple
    // GPU, where the kernels use naga's `coop_mat8x8` lowering to
    // `simdgroup_multiply_accumulate`, which the first-use check and the
    // parity tests exercise), or with it unset on a Vulkan NVIDIA or Metal
    // Apple adapter that passes `coop_default_allowed`. Both cases rest on
    // parity tests against the scalar kernels, on an NVIDIA A10G and an Apple
    // M2;
    // the first use on a driver is checked against the scalar kernels (a
    // failure keeps the feature off from then on), and
    // `FERROTENSOR_EXPERIMENTAL=0` never reaches this call.
    unsafe { wgpu::ExperimentalFeatures::enabled() }
}

/// Vendor name for a PCI vendor id.
pub fn vendor_name(id: u32) -> String {
    match id {
        0x1002 | 0x1022 => "AMD".into(),
        NVIDIA => "NVIDIA".into(),
        0x8086 => "Intel".into(),
        0x106b => "Apple".into(),
        0x5143 => "Qualcomm".into(),
        0x13b5 => "Arm".into(),
        0x1010 => "Imagination".into(),
        0x14e4 => "Broadcom".into(),
        0x10005 => "Mesa".into(),
        0 => "unknown".into(),
        other => format!("{other:#06x}"),
    }
}

fn report(adapter: &wgpu::Adapter, selected: Option<&wgpu::AdapterInfo>) -> AdapterReport {
    let info = adapter.get_info();
    let limits = adapter.limits();
    let driver = [info.driver.trim(), info.driver_info.trim()]
        .iter()
        .filter(|s| !s.is_empty())
        .copied()
        .collect::<Vec<_>>()
        .join(" ");
    AdapterReport {
        name: info.name.clone(),
        // Metal reports no PCI vendor id; every Metal GPU is Apple's.
        vendor: if info.vendor == 0 && info.backend == wgpu::Backend::Metal {
            "Apple".into()
        } else {
            vendor_name(info.vendor)
        },
        device_type: format!("{:?}", info.device_type),
        backend: format!("{:?}", info.backend),
        driver,
        max_buffer_size: limits.max_buffer_size,
        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
        max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
        max_compute_workgroup_storage_size: limits.max_compute_workgroup_storage_size,
        shader_f16: adapter.features().contains(wgpu::Features::SHADER_F16),
        kernel_timing: KernelTimingMode::for_features(adapter.features()),
        cooperative_matrix: cooperative_matrix_configs(adapter),
        selected: selected == Some(&info),
    }
}

/// The backends to try: those named in `WGPU_BACKEND` (a comma list such as
/// `vulkan` or `metal,gl`), or all of them when it is unset.
pub fn backends() -> wgpu::Backends {
    wgpu::Backends::from_env().unwrap_or(wgpu::Backends::all())
}

/// The instance flags: wgpu's defaults for this build, then its `WGPU_*`
/// flag variables, so `WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1` lists a
/// non-conformant Vulkan driver such as Mesa's Dozen under WSL2.
pub fn instance_flags() -> wgpu::InstanceFlags {
    wgpu::InstanceFlags::from_build_config().with_env()
}

/// Whether this process runs under WSL: `WSL_DISTRO_NAME` is set, as WSL
/// does in every session, or the kernel release names Microsoft.
pub fn under_wsl() -> bool {
    std::env::var_os("WSL_DISTRO_NAME").is_some()
        || std::fs::read_to_string("/proc/sys/kernel/osrelease")
            .is_ok_and(|release| is_wsl_release(&release))
}

/// Whether a kernel release string is WSL's, such as
/// `6.6.87.2-microsoft-standard-WSL2`.
fn is_wsl_release(release: &str) -> bool {
    let release = release.to_ascii_lowercase();
    release.contains("microsoft") || release.contains("wsl")
}

/// A wgpu instance on `backends`, with the backend options (such as the DX12
/// shader compiler, `WGPU_DX12_COMPILER`) read from the environment.
pub fn instance(backends: wgpu::Backends) -> wgpu::Instance {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    desc.flags = instance_flags();
    desc.backend_options = wgpu::BackendOptions::from_env_or_default();
    wgpu::Instance::new(desc)
}

/// Every adapter wgpu can open on this machine, across the [`backends`] in
/// use, with the one [`WgpuContext::new`] would pick marked `selected`.
pub fn list_adapters() -> Vec<AdapterReport> {
    let instance = instance(backends());
    let chosen = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        apply_limit_buckets: false,
        force_fallback_adapter: false,
    })) {
        Ok(adapter) => Some(adapter.get_info()),
        // No adapter would be picked, so none is marked selected.
        Err(_) => None,
    };
    pollster::block_on(instance.enumerate_adapters(backends()))
        .iter()
        .map(|a| report(a, chosen.as_ref()))
        .collect()
}

/// An adapter wgpu does not list by default, and why.
#[derive(Clone, Debug, PartialEq)]
pub struct HiddenAdapter {
    /// Adapter name reported by the driver.
    pub name: String,
    /// Graphics API, as in [`AdapterReport::backend`], or `"Dxgi"` for a GPU
    /// that only Windows' own list has.
    pub backend: String,
    /// Device type, as in [`AdapterReport::device_type`].
    pub device_type: String,
    /// Why wgpu leaves it out.
    pub reason: String,
}

/// The adapters wgpu hides from [`list_adapters`] on this machine: the
/// Vulkan devices whose driver reports conformance version 0, such as Mesa's
/// Dozen (Vulkan over Direct3D 12 under WSL2), which wgpu lists only when the
/// instance allows non-conformant adapters, and says so only in its debug log;
/// and on Windows the GPUs that the system lists and no backend in use could
/// open, as with a damaged driver.
pub fn hidden_adapters() -> Vec<HiddenAdapter> {
    let chosen = wgpu::Backends::from_env().is_some();
    let backends = backends();
    let shown: Vec<wgpu::AdapterInfo> =
        pollster::block_on(instance(backends).enumerate_adapters(backends))
            .iter()
            .map(wgpu::Adapter::get_info)
            .collect();
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = backends;
    desc.backend_options = wgpu::BackendOptions::from_env_or_default();
    desc.flags = instance_flags() | wgpu::InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER;
    pollster::block_on(wgpu::Instance::new(desc).enumerate_adapters(backends))
        .iter()
        .map(wgpu::Adapter::get_info)
        .filter(|info| {
            !shown.iter().any(|s| {
                s.backend == info.backend
                    && s.vendor == info.vendor
                    && s.device == info.device
                    && s.name == info.name
            })
        })
        .map(|info| HiddenAdapter {
            name: info.name,
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            reason: "not a conformant Vulkan driver, which wgpu lists only with WGPU_ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER=1"
                .to_string(),
        })
        .chain(unopened(&system_gpus(), &shown, unopened_reason(chosen)))
        .collect()
}

/// Why [`unopened`] names a GPU. When `WGPU_BACKEND` has `chosen` the backends,
/// one that it leaves out may still open the GPU.
fn unopened_reason(chosen: bool) -> &'static str {
    if chosen {
        "Windows lists this GPU, but no backend in WGPU_BACKEND could open it; try without WGPU_BACKEND"
    } else {
        "Windows lists this GPU, but no backend could open it; reinstalling its driver may help"
    }
}

/// The GPUs of `system` that are not in `shown`, the ones wgpu opened. A name
/// counts too, because OpenGL gives no device id.
fn unopened(
    system: &[wgpu::AdapterInfo],
    shown: &[wgpu::AdapterInfo],
    reason: &str,
) -> Vec<HiddenAdapter> {
    system
        .iter()
        .filter(|gpu| {
            !shown.iter().any(|s| {
                (s.vendor, s.device) == (gpu.vendor, gpu.device) || s.name.contains(&gpu.name)
            })
        })
        .map(|gpu| HiddenAdapter {
            name: gpu.name.clone(),
            backend: "Dxgi".to_string(),
            device_type: format!("{:?}", gpu.device_type),
            reason: reason.to_string(),
        })
        .collect()
}

/// The GPUs in Windows' own list (DXGI), without Microsoft's software
/// rasteriser.
#[cfg(windows)]
#[expect(
    unsafe_code,
    reason = "wgpu gives DXGI's list only through `as_hal`; see the SAFETY notes"
)]
fn system_gpus() -> Vec<wgpu::AdapterInfo> {
    const MICROSOFT: u32 = 0x1414;
    let mut gpus = Vec::new();
    let instance = instance(wgpu::Backends::DX12);
    // SAFETY: nothing here destroys the instance or keeps it past the guard.
    let Some(dx12) = (unsafe { instance.as_hal::<wgpu::hal::api::Dx12>() }) else {
        return gpus;
    };
    let mut number = 0;
    // The number after the last adapter gives an error, which ends the list.
    // SAFETY: both calls only read, and `instance` holds the factory.
    while let Ok(desc) = unsafe {
        dx12.raw_factory4()
            .EnumAdapters1(number)
            .and_then(|adapter| adapter.GetDesc1())
    } {
        number += 1;
        if desc.VendorId != MICROSOFT {
            let name = desc.Description.iter().copied().take_while(|&c| c != 0);
            gpus.push(wgpu::AdapterInfo {
                name: String::from_utf16_lossy(&name.collect::<Vec<u16>>()),
                vendor: desc.VendorId,
                device: desc.DeviceId,
                ..wgpu::AdapterInfo::new(wgpu::DeviceType::Other, wgpu::Backend::Dx12)
            });
        }
    }
    gpus
}

/// Only Windows has a list of its own to compare with.
#[cfg(not(windows))]
fn system_gpus() -> Vec<wgpu::AdapterInfo> {
    Vec::new()
}

/// The Vulkan loader's variables that name driver files.
const DRIVER_FILE_VARS: [&str; 3] = ["VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES"];

/// A warning for each path in the Vulkan loader's driver-file variables
/// that does not exist. The loader skips such a path without a word, and
/// wgpu then picks whatever adapter is left, often a software one.
pub fn driver_file_warnings() -> Vec<String> {
    let values: Vec<(&str, Option<String>)> = DRIVER_FILE_VARS
        .iter()
        .map(|&var| {
            let value = std::env::var_os(var).map(|v| v.to_string_lossy().into_owned());
            (var, value)
        })
        .collect();
    driver_file_warnings_in(&values, |path| std::path::Path::new(path).exists())
}

/// [`driver_file_warnings`] over given variable values, with `exists`
/// telling which paths exist.
fn driver_file_warnings_in(
    values: &[(&str, Option<String>)],
    exists: impl Fn(&str) -> bool,
) -> Vec<String> {
    let separator = if cfg!(windows) { ';' } else { ':' };
    let mut warnings = Vec::new();
    for (var, value) in values {
        for path in value.iter().flat_map(|v| v.split(separator)) {
            if !path.is_empty() && !exists(path) {
                warnings.push(format!("{var} names {path}, which does not exist"));
            }
        }
    }
    warnings
}

/// Result of one kernel compared against a CPU reference.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckResult {
    /// What was run, e.g. `"matmul 37x53 @ 53x29"`.
    pub name: String,
    /// Largest absolute difference from the CPU result.
    pub max_abs_err: f32,
    /// Largest difference that still counts as a pass.
    pub tolerance: f32,
}

impl CheckResult {
    /// Whether the GPU result is within tolerance.
    pub fn passed(&self) -> bool {
        self.max_abs_err.is_finite() && self.max_abs_err <= self.tolerance
    }
}

/// Deterministic values in roughly [-1, 1], so the check needs no RNG.
fn values(n: usize, phase: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32) * 0.37 + phase).sin() * ((i as f32) * 0.11).cos())
        .collect()
}

/// Largest absolute difference of `a` and `b`: NaN when a difference is NaN,
/// infinite when the lengths differ.
fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }
    let diffs = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    // `f32::max` returns the other value when one is NaN, so the fold alone
    // would drop a NaN from the GPU and the check would pass.
    if diffs.clone().any(f32::is_nan) {
        return f32::NAN;
    }
    diffs.fold(0.0, f32::max)
}

/// Compile every core kernel of the engine, then run matmul (odd, non-square
/// sizes), softmax and RMSNorm on `ctx`'s GPU and compare each with a CPU
/// reference computed in f64, then the cooperative-matrix kernels (if the
/// device has them) with the scalar ones.
///
/// A kernel that the device cannot compile gives a failed result named
/// `compile <entry point>`, and its reason is logged. Nothing runs then.
///
/// # Errors
/// [`ReadbackError`] when a result cannot be read back from the GPU.
pub async fn self_check(ctx: &WgpuContext) -> Result<Vec<CheckResult>, ReadbackError> {
    self_check_engine(ctx, &ComputeEngine::build(ctx)).await
}

/// [`self_check`] of `engine`, which has not had its first-use check.
pub(crate) async fn self_check_engine(
    ctx: &WgpuContext,
    engine: &ComputeEngine,
) -> Result<Vec<CheckResult>, ReadbackError> {
    // Kernels compile on their first dispatch, so without this a broken one
    // would show in the middle of a run.
    let mut results: Vec<CheckResult> = engine
        .compile_core_kernels(ctx)
        .into_iter()
        .map(|(entry_point, why)| {
            log::error!("the kernel {entry_point} does not compile: {why}");
            CheckResult {
                name: format!("compile {entry_point}"),
                max_abs_err: f32::INFINITY,
                tolerance: 0.0,
            }
        })
        .collect();
    // The checks below dispatch kernels, and a refused one ends the process.
    if !results.is_empty() {
        return Ok(results);
    }
    engine.coop_first_use_check(ctx);

    // matmul with sizes that are not multiples of any tile size.
    let (m, k, n) = (37, 53, 29);
    let (a, b) = (values(m * k, 0.1), values(k * n, 0.7));
    let mut want = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let s: f64 = (0..k)
                .map(|p| a[i * k + p] as f64 * b[p * n + j] as f64)
                .sum();
            want[i * n + j] = s as f32;
        }
    }
    let (ga, gb) = (
        UnifiedTensor::new(ctx, &a, &[m, k]),
        UnifiedTensor::new(ctx, &b, &[k, n]),
    );
    let gc = UnifiedTensor::empty(ctx, &[m, n]);
    engine.matmul(ctx, &ga, &gb, &gc);
    results.push(CheckResult {
        name: format!("matmul {m}x{k} @ {k}x{n}"),
        max_abs_err: max_abs_diff(&gc.to_vec(ctx).await?, &want),
        tolerance: 1e-4,
    });

    // softmax over rows longer than one workgroup.
    let (rows, cols) = (7, 1031);
    let x = values(rows * cols, 1.3);
    let mut want = vec![0f32; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum: f64 = row.iter().map(|&v| (v as f64 - max).exp()).sum();
        for c in 0..cols {
            want[r * cols + c] = ((row[c] as f64 - max).exp() / sum) as f32;
        }
    }
    let gx = UnifiedTensor::new(ctx, &x, &[rows, cols]);
    let gy = UnifiedTensor::empty(ctx, &[rows, cols]);
    engine.softmax(ctx, &gx, &gy);
    results.push(CheckResult {
        name: format!("softmax {rows}x{cols}"),
        max_abs_err: max_abs_diff(&gy.to_vec(ctx).await?, &want),
        tolerance: 1e-6,
    });

    // RMSNorm with a non-trivial weight.
    let (rows, cols) = (5, 777);
    let (x, w) = (values(rows * cols, 2.1), values(cols, 0.4));
    let mut want = vec![0f32; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let ms: f64 = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / cols as f64;
        let inv = 1.0 / (ms + 1e-5).sqrt();
        for c in 0..cols {
            want[r * cols + c] = (row[c] as f64 * inv * w[c] as f64) as f32;
        }
    }
    let (gx, gw) = (
        UnifiedTensor::new(ctx, &x, &[rows, cols]),
        UnifiedTensor::new(ctx, &w, &[cols]),
    );
    let gy = UnifiedTensor::empty(ctx, &[rows, cols]);
    engine.rms_norm(ctx, &gx, &gw, &gy);
    results.push(CheckResult {
        name: format!("rms_norm {rows}x{cols}"),
        max_abs_err: max_abs_diff(&gy.to_vec(ctx).await?, &want),
        tolerance: 1e-4,
    });

    // The cooperative-matrix kernels, when the device has them: each is
    // compared with the scalar kernels rather than a CPU reference.
    results.extend(engine.coop_check(ctx).await?);

    Ok(results)
}

/// What the cooperative-matrix kernels do on `ctx`'s device under this
/// process's [`CoopPolicy`], without building an engine: a stored failed
/// self-check counts as [`Refused`](CoopDefault::Refused), and a device that
/// has the feature but no stored verdict yet as [`On`](CoopDefault::On),
/// because the first engine will check it.
pub fn coop_default(ctx: &WgpuContext) -> CoopDefault {
    if ctx.cooperative_matrix().is_empty() {
        return CoopDefault::Off;
    }
    match CoopPolicy::current() {
        CoopPolicy::Off => CoopDefault::Off,
        CoopPolicy::Forced => CoopDefault::Forced,
        CoopPolicy::Default if crate::engine::coop_check_failed(ctx) => CoopDefault::Refused,
        CoopPolicy::Default => CoopDefault::On,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_wsl_kernel_release_is_recognised() {
        assert!(is_wsl_release("6.18.40.1-microsoft-standard-WSL2\n"));
        assert!(is_wsl_release("4.4.0-19041-Microsoft"));
        assert!(!is_wsl_release("6.8.0-1018-aws"));
        assert!(!is_wsl_release("24.6.0"));
    }

    #[test]
    fn a_driver_file_that_does_not_exist_gets_a_warning() {
        let sep = if cfg!(windows) { ";" } else { ":" };
        let both = format!("/there/a.json{sep}/missing/b.json");
        let values = [
            ("VK_DRIVER_FILES", Some(both.as_str().to_string())),
            ("VK_ICD_FILENAMES", None),
            ("VK_ADD_DRIVER_FILES", Some(String::new())),
        ];
        let warnings = driver_file_warnings_in(&values, |path| path.starts_with("/there"));
        assert_eq!(
            warnings,
            ["VK_DRIVER_FILES names /missing/b.json, which does not exist"]
        );
        assert!(driver_file_warnings_in(&values[1..], |_| false).is_empty());
    }

    /// A laptop like that of issue #336, with a damaged NVIDIA driver: Windows
    /// lists both of its GPUs, and wgpu opens one, over three backends.
    #[test]
    fn a_gpu_that_only_windows_lists_is_named() {
        use wgpu::Backend::{Dx12, Gl, Vulkan};
        const RTX: &str = "NVIDIA GeForce RTX 3050 Laptop GPU";
        const UHD: &str = "Intel(R) UHD Graphics";
        let adapter = |backend, name: &str, vendor, device| wgpu::AdapterInfo {
            name: name.to_string(),
            vendor,
            device,
            ..wgpu::AdapterInfo::new(wgpu::DeviceType::Other, backend)
        };
        let system = [
            adapter(Dx12, UHD, 0x8086, 0x9a60),
            adapter(Dx12, RTX, NVIDIA, 0x25a2),
        ];
        let mut shown = vec![
            adapter(Vulkan, UHD, 0x8086, 0x9a60),
            adapter(Dx12, UHD, 0x8086, 0x9a60),
            adapter(Dx12, "Microsoft Basic Render Driver", 0x1414, 0x8c),
            adapter(Gl, UHD, 0x8086, 0),
        ];
        let missing = [HiddenAdapter {
            name: RTX.to_string(),
            backend: "Dxgi".to_string(),
            device_type: "Other".to_string(),
            reason: "why".to_string(),
        }];
        assert_eq!(unopened(&system, &shown, "why"), missing);
        // Without its Vulkan and Direct3D 12 entries the first is still known
        // by the name OpenGL gives.
        assert_eq!(unopened(&system, &shown[3..], "why"), missing);
        assert_eq!(unopened(&system, &[], "why").len(), 2);
        // With its driver mended, one backend is enough.
        shown.push(adapter(Vulkan, RTX, NVIDIA, 0x25a2));
        assert!(unopened(&system, &shown, "why").is_empty());
        // The driver is to blame only when every backend has tried.
        assert!(unopened_reason(true).contains("without WGPU_BACKEND"));
        assert!(unopened_reason(false).contains("its driver"));
    }

    use super::*;

    #[test]
    fn vendor_ids_map_to_names() {
        assert_eq!(vendor_name(0x1002), "AMD");
        assert_eq!(vendor_name(0x10de), "NVIDIA");
        assert_eq!(vendor_name(0x8086), "Intel");
        assert_eq!(vendor_name(0x106b), "Apple");
        assert_eq!(vendor_name(0), "unknown");
        assert_eq!(vendor_name(0xabcd), "0xabcd");
    }

    #[test]
    fn check_result_pass_rule() {
        let r = |e| CheckResult {
            name: String::new(),
            max_abs_err: e,
            tolerance: 1e-4,
        };
        assert!(r(0.0).passed());
        assert!(r(1e-4).passed());
        assert!(!r(2e-4).passed());
        assert!(!r(f32::NAN).passed());
        assert!(!r(f32::INFINITY).passed());
    }

    #[test]
    fn diff_of_mismatched_lengths_fails() {
        assert_eq!(max_abs_diff(&[1.0], &[1.0, 2.0]), f32::INFINITY);
        assert_eq!(max_abs_diff(&[1.0, 2.0], &[1.5, 2.0]), 0.5);
    }

    #[test]
    fn the_policy_follows_the_experimental_variable() {
        use CoopPolicy::{Default, Forced, Off};
        for (value, want) in [
            (None, Default),
            (Some(""), Default),
            (Some("  "), Default),
            (Some("1"), Forced),
            (Some(" 1 "), Forced),
            (Some("0"), Off),
            // What 1 alone opted in to before the default changed: anything
            // else keeps the feature off.
            (Some("true"), Off),
            (Some("on"), Off),
            (Some("2"), Off),
            (Some("off"), Off),
        ] {
            assert_eq!(CoopPolicy::from_env_value(value), want, "{value:?}");
        }
    }

    fn config(m: u32, n: u32, k: u32, ab: &'static str, cr: &'static str) -> CoopMatrixConfig {
        CoopMatrixConfig {
            m,
            n,
            k,
            ab_type: ab,
            cr_type: cr,
            saturating_accumulation: false,
        }
    }

    #[test]
    fn only_vulkan_nvidia_and_metal_apple_with_the_f16_shape_are_on_by_default() {
        use wgpu::Backend::{Dx12, Metal, Vulkan};
        let good = [
            config(8, 8, 8, "f32", "f32"),
            config(16, 16, 16, "f16", "f32"),
        ];
        let allowed = |backend, vendor, sizes, configs: &[CoopMatrixConfig]| {
            coop_default_allowed(backend, (vendor, "NVIDIA A10G"), sizes, configs)
        };
        assert!(allowed(Vulkan, 0x10de, (32, 32), &good));
        // Each of the four conditions alone turns it off.
        assert!(!allowed(Metal, 0x10de, (32, 32), &good));
        assert!(!allowed(Dx12, 0x10de, (32, 32), &good));
        assert!(!allowed(Vulkan, 0x1002, (32, 32), &good), "AMD");
        assert!(!allowed(Vulkan, 0x8086, (32, 32), &good), "Intel");
        assert!(!allowed(Vulkan, 0x10de, (32, 64), &good), "subgroup range");
        assert!(!allowed(Vulkan, 0x10de, (16, 16), &good), "subgroup size");
        assert!(!allowed(Vulkan, 0x10de, (32, 32), &[]), "no shapes");
        for bad in [
            config(16, 16, 16, "f16", "f16"),
            config(16, 16, 8, "f16", "f32"),
            config(8, 8, 8, "f16", "f32"),
            config(16, 16, 16, "f32", "f32"),
        ] {
            assert!(!allowed(Vulkan, 0x10de, (32, 32), &[bad]));
        }
    }

    #[test]
    fn metal_on_an_apple_gpu_with_the_8x8_f16_shape_is_on_by_default() {
        use wgpu::Backend::{Dx12, Metal, Vulkan};
        let m2 = [config(8, 8, 8, "f32", "f32"), config(8, 8, 8, "f16", "f32")];
        // wgpu-hal reports Metal subgroups as 4 to 64 and no PCI vendor.
        let allowed = |backend, name, configs: &[CoopMatrixConfig]| {
            coop_default_allowed(backend, (0, name), (4, 64), configs)
        };
        assert!(allowed(Metal, "Apple M2", &m2));
        assert!(allowed(Metal, "Apple M1 Pro", &m2));
        assert!(!allowed(Metal, "AMD Radeon Pro 5500M", &m2), "AMD Mac");
        assert!(!allowed(Metal, "Intel(R) Iris(TM) Plus", &m2), "Intel Mac");
        assert!(!allowed(Metal, "Apple M2", &[]), "no shapes");
        for bad in [
            config(8, 8, 8, "f32", "f32"),
            config(8, 8, 8, "f16", "f16"),
            config(16, 16, 16, "f16", "f32"),
        ] {
            assert!(!allowed(Metal, "Apple M2", &[bad]), "{bad:?}");
        }
        assert!(
            !allowed(Vulkan, "Apple M2", &m2),
            "8x8 only counts on Metal"
        );
        assert!(!allowed(Dx12, "Apple M2", &m2));
    }

    #[test]
    fn the_default_states_have_stable_names() {
        for (state, name) in [
            (CoopDefault::On, "on"),
            (CoopDefault::Off, "off"),
            (CoopDefault::Forced, "forced"),
            (CoopDefault::Refused, "refused by self-check"),
        ] {
            assert_eq!(state.as_str(), name);
        }
    }

    #[test]
    fn a_nan_in_the_gpu_result_fails_the_check() {
        let nan = f32::NAN;
        assert!(max_abs_diff(&[nan, 2.0], &[1.0, 2.0]).is_nan());
        assert!(max_abs_diff(&[1.0, 2.5, nan], &[1.0, 2.0, 3.0]).is_nan());
        assert!(max_abs_diff(&[nan; 3], &[0.0; 3]).is_nan());
        let r = CheckResult {
            name: String::new(),
            max_abs_err: max_abs_diff(&[nan, 1.0], &[1.0, 1.0]),
            tolerance: 1e-4,
        };
        assert!(!r.passed());
    }
}
