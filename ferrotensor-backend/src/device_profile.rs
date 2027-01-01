//! Unified hardware capability and dispatch policy profile for any wgpu device.
//!
//! Captures adapter metadata, device features, cooperative-matrix geometry,
//! subgroup dimensions, and workgroup limits once at [`WgpuContext`](crate::WgpuContext)
//! creation so kernels and routers read a single [`DeviceProfile`] without
//! repeatedly querying `adapter.get_info()` or scattering backend checks.

use crate::adapters::{cooperative_matrix_configs, CoopMatrixConfig};
use crate::DType;

/// Cooperative-matrix hardware fragment geometry supported by the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CoopGeometry {
    /// No cooperative-matrix support (scalar / vector WGSL path).
    None,
    /// 8x8 f16-input, f32-accumulator fragments (Apple Silicon Metal).
    Tile8x8,
    /// 16x16 f16-input, f32-accumulator fragments (Vulkan / NVIDIA / AMD).
    Tile16x16,
}

impl CoopGeometry {
    /// Fragment edge length in elements (`8`, `16`, or `0` when unsupported).
    #[must_use]
    pub const fn edge(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Tile8x8 => 8,
            Self::Tile16x16 => 16,
        }
    }

    /// Whether cooperative-matrix kernels are available.
    #[must_use]
    pub const fn is_available(self) -> bool {
        !matches!(self, Self::None)
    }

    /// Whether the hardware fragment supports cooperative-matrix weight
    /// gradients (`16x16` only; `8x8` runs f32 weight gradients).
    #[must_use]
    pub const fn supports_weight_gradient(self) -> bool {
        matches!(self, Self::Tile16x16)
    }
}

/// Immutable hardware capabilities and routing defaults of one GPU adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DeviceProfile {
    /// Adapter name reported by the driver.
    pub name: String,
    /// Driver description reported by the backend.
    pub driver: String,
    /// PCI vendor ID (0 on backends that omit it).
    pub vendor_id: u32,
    /// Graphics/compute backend (`Vulkan`, `Metal`, `Dx12`, `Gl`, `BrowserWebGpu`).
    pub backend: wgpu::Backend,
    /// Device class (`DiscreteGpu`, `IntegratedGpu`, `Cpu`, `VirtualGpu`, `Other`).
    pub device_type: wgpu::DeviceType,
    /// Fixed subgroup size when `Features::SUBGROUP` is enabled and `min == max`
    /// is a power of two in `4..=128`.
    pub fixed_subgroup_size: Option<u32>,
    /// Minimum subgroup size reported by the adapter.
    pub subgroup_min_size: u32,
    /// Maximum subgroup size reported by the adapter.
    pub subgroup_max_size: u32,
    /// Hardware cooperative-matrix fragment size available on this device.
    pub coop_geometry: CoopGeometry,
    /// Whether `SHADER_F16` is active on the device.
    pub has_f16: bool,
    /// Whether `SUBGROUP` operations are active on the device.
    pub has_subgroups: bool,
    /// Whether `IMMEDIATES` are active with room for Ferrotensor's parameters.
    pub has_immediates: bool,
    /// Whether the adapter shares unified host/device memory (Metal/Apple, iGPU, CPU).
    pub unified_memory: bool,
    /// Maximum workgroup shared storage size in bytes.
    pub max_workgroup_storage_bytes: u32,
    /// Maximum compute invocations per workgroup (`min(total, size_x)`).
    pub max_workgroup_threads: u32,
    /// Maximum single GPU buffer allocation in bytes.
    pub max_buffer_size: u64,
    /// Maximum storage buffer binding range in bytes.
    pub max_storage_binding_size: u64,
}

impl DeviceProfile {
    /// Builds a [`DeviceProfile`] by inspecting `adapter`, `device`, and
    /// whether immediate parameters are enabled.
    pub(crate) fn from_adapter_and_device(
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        has_immediates: bool,
    ) -> Self {
        let info = adapter.get_info();
        let features = device.features();
        let limits = device.limits();
        let coop_configs = cooperative_matrix_configs(adapter);
        Self::from_parts(&info, features, &limits, &coop_configs, has_immediates)
    }

    /// Pure constructor from adapter metadata, device features, limits, and
    /// cooperative-matrix properties (testable without a physical GPU).
    #[must_use]
    pub fn from_parts(
        info: &wgpu::AdapterInfo,
        features: wgpu::Features,
        limits: &wgpu::Limits,
        coop_configs: &[CoopMatrixConfig],
        has_immediates: bool,
    ) -> Self {
        let has_f16 = features.contains(wgpu::Features::SHADER_F16);
        let has_subgroups = features.contains(wgpu::Features::SUBGROUP);
        let fixed_subgroup_size = (has_subgroups
            && info.subgroup_min_size == info.subgroup_max_size
            && info.subgroup_min_size.is_power_of_two()
            && (4..=128).contains(&info.subgroup_min_size))
        .then_some(info.subgroup_min_size);

        let has_coop_feature = features.contains(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX);
        let has_tile = |size: u32| {
            coop_configs.iter().any(|c| {
                (c.m, c.n, c.k) == (size, size, size) && c.ab_type == "f16" && c.cr_type == "f32"
            })
        };
        let coop_geometry = if !has_coop_feature {
            CoopGeometry::None
        } else if info.subgroup_min_size == 32 && info.subgroup_max_size == 32 && has_tile(16) {
            CoopGeometry::Tile16x16
        } else if info.backend == wgpu::Backend::Metal
            && info.name.starts_with("Apple")
            && has_tile(8)
        {
            CoopGeometry::Tile8x8
        } else {
            CoopGeometry::None
        };

        let unified_memory = matches!(
            info.device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::Cpu
        ) || (info.backend == wgpu::Backend::Metal
            && info.name.starts_with("Apple"));

        Self {
            name: info.name.clone(),
            driver: info.driver.clone(),
            vendor_id: info.vendor,
            backend: info.backend,
            device_type: info.device_type,
            fixed_subgroup_size,
            subgroup_min_size: info.subgroup_min_size,
            subgroup_max_size: info.subgroup_max_size,
            coop_geometry,
            has_f16,
            has_subgroups,
            has_immediates,
            unified_memory,
            max_workgroup_storage_bytes: limits.max_compute_workgroup_storage_size,
            max_workgroup_threads: limits
                .max_compute_invocations_per_workgroup
                .min(limits.max_compute_workgroup_size_x),
            max_buffer_size: limits.max_buffer_size,
            max_storage_binding_size: limits.max_storage_buffer_binding_size,
        }
    }

    /// True when the adapter is a software/CPU rasterizer (e.g. lavapipe, WARP).
    #[must_use]
    pub const fn is_software(&self) -> bool {
        matches!(self.device_type, wgpu::DeviceType::Cpu)
    }

    /// True when the backend is Apple Metal.
    #[must_use]
    pub const fn is_metal(&self) -> bool {
        matches!(self.backend, wgpu::Backend::Metal)
    }

    /// True on the cards on which products of up to 16 rows were timed faster with
    /// more workgroups, when they run 16x16 cooperative matrices on Vulkan.
    // 64 workgroups have 1 MiB of weights on the way: enough for an A10G (600 GB/s), where
    // more were slower, not for an H100 NVL (3,900). The driver reports no memory speed.
    #[doc(hidden)]
    pub fn fills_few_row_grids(&self) -> bool {
        matches!(self.backend, wgpu::Backend::Vulkan)
            && matches!(self.coop_geometry, CoopGeometry::Tile16x16)
            && self.name == "NVIDIA H100 NVL"
    }

    /// True when the adapter is a discrete GPU.
    #[must_use]
    pub const fn is_discrete(&self) -> bool {
        matches!(self.device_type, wgpu::DeviceType::DiscreteGpu)
    }

    /// Whether attention of 32 rows and more over the pages of a cache can run on cooperative
    /// matrices (paged_coop.wgsl). On an H100 NVL, an L40S and an A10G it took 20 to 36 percent of
    /// the time with heads of 128 and 7 to 15 percent with heads of 64.
    #[must_use]
    pub fn attends_long_spans_on_matrices(&self) -> bool {
        self.coop_geometry == CoopGeometry::Tile16x16
    }

    /// Workgroup count used by split-K heuristics to saturate this device class.
    #[must_use]
    pub const fn fill_target_workgroups(&self) -> u32 {
        Self::fill_target_for_device_type(self.device_type)
    }

    /// Workgroup count target for a [`wgpu::DeviceType`].
    #[must_use]
    pub const fn fill_target_for_device_type(device_type: wgpu::DeviceType) -> u32 {
        match device_type {
            wgpu::DeviceType::DiscreteGpu => 160,
            wgpu::DeviceType::IntegratedGpu => 48,
            _ => 8,
        }
    }

    /// Recommended KV-cache storage dtype for this device (`FP16` on hardware
    /// GPUs, which halves the bytes of the cache; `FP32` on CPU software adapters).
    #[must_use]
    pub const fn recommended_kv_dtype(&self) -> DType {
        if self.is_software() {
            DType::FP32
        } else {
            DType::FP16
        }
    }

    /// One-line human-readable capability summary for diagnostics and logs.
    #[must_use]
    pub fn summary(&self) -> String {
        let coop = match self.coop_geometry {
            CoopGeometry::None => "none",
            CoopGeometry::Tile8x8 => "8x8",
            CoopGeometry::Tile16x16 => "16x16",
        };
        let sg = self
            .fixed_subgroup_size
            .map_or_else(|| "none".to_owned(), |s| s.to_string());
        format!(
            "{} ({:?}, {:?}, unified={}, coop={}, subgroup={}, smem={}B)",
            self.name,
            self.backend,
            self.device_type,
            self.unified_memory,
            coop,
            sg,
            self.max_workgroup_storage_bytes,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(
        name: &str,
        backend: wgpu::Backend,
        device_type: wgpu::DeviceType,
        sg: (u32, u32),
    ) -> wgpu::AdapterInfo {
        wgpu::AdapterInfo {
            name: name.to_owned(),
            vendor: 0,
            device: 0,
            device_type,
            device_pci_bus_id: String::new(),
            driver: String::new(),
            driver_info: String::new(),
            backend,
            subgroup_min_size: sg.0,
            subgroup_max_size: sg.1,
            transient_saves_memory: Some(false),
            limit_bucket: None,
        }
    }

    fn coop(size: u32) -> CoopMatrixConfig {
        CoopMatrixConfig {
            m: size,
            n: size,
            k: size,
            ab_type: "f16",
            cr_type: "f32",
            saturating_accumulation: false,
        }
    }

    #[test]
    fn profiles_nvidia_discrete_with_16x16_coop() {
        let i = info(
            "NVIDIA H100 NVL",
            wgpu::Backend::Vulkan,
            wgpu::DeviceType::DiscreteGpu,
            (32, 32),
        );
        let f = wgpu::Features::SHADER_F16
            | wgpu::Features::SUBGROUP
            | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        let p = DeviceProfile::from_parts(&i, f, &wgpu::Limits::default(), &[coop(16)], true);
        assert_eq!(p.coop_geometry, CoopGeometry::Tile16x16);
        assert!(p.coop_geometry.supports_weight_gradient());
        assert_eq!(p.fixed_subgroup_size, Some(32));
        assert!(!p.unified_memory);
        assert!(p.is_discrete());
        assert_eq!(p.fill_target_workgroups(), 160);
        assert_eq!(p.recommended_kv_dtype(), DType::FP16);
        assert!(p.attends_long_spans_on_matrices());
        let coop_geometry = CoopGeometry::Tile8x8;
        assert!(!DeviceProfile { coop_geometry, ..p }.attends_long_spans_on_matrices());
    }

    #[test]
    fn only_a_timed_card_on_vulkan_with_16x16_matrices_fills_few_row_grids() {
        use wgpu::Backend::{Dx12, Vulkan};
        let fills = |name, backend, on: bool| {
            let i = info(name, backend, wgpu::DeviceType::DiscreteGpu, (32, 32));
            let mut f = wgpu::Features::empty();
            f.set(wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX, on);
            DeviceProfile::from_parts(&i, f, &wgpu::Limits::default(), &[coop(16)], true)
                .fills_few_row_grids()
        };
        let timed = |(backend, on)| fills("NVIDIA H100 NVL", backend, on);
        let got = [(Vulkan, true), (Vulkan, false), (Dx12, true)].map(timed);
        assert_eq!(got, [true, false, false]);
        assert!(!fills("NVIDIA H100 PCIe", Vulkan, true) && !fills("NVIDIA A10G", Vulkan, true));
    }

    #[test]
    fn profiles_apple_silicon_metal_with_8x8_coop() {
        let i = info(
            "Apple M2",
            wgpu::Backend::Metal,
            wgpu::DeviceType::IntegratedGpu,
            (32, 32),
        );
        let f = wgpu::Features::SHADER_F16
            | wgpu::Features::SUBGROUP
            | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        let p = DeviceProfile::from_parts(&i, f, &wgpu::Limits::default(), &[coop(8)], true);
        assert_eq!(p.coop_geometry, CoopGeometry::Tile8x8);
        assert!(!p.coop_geometry.supports_weight_gradient());
        assert!(p.unified_memory);
        assert!(p.is_metal());
        assert_eq!(p.fill_target_workgroups(), 48);
        assert_eq!(p.recommended_kv_dtype(), DType::FP16);
    }

    #[test]
    fn profiles_software_lavapipe_without_coop() {
        let i = info(
            "llvmpipe",
            wgpu::Backend::Vulkan,
            wgpu::DeviceType::Cpu,
            (8, 8),
        );
        let p = DeviceProfile::from_parts(
            &i,
            wgpu::Features::empty(),
            &wgpu::Limits::default(),
            &[],
            false,
        );
        assert_eq!(p.coop_geometry, CoopGeometry::None);
        assert_eq!(p.fixed_subgroup_size, None);
        assert!(p.is_software());
        assert!(p.unified_memory);
        assert_eq!(p.fill_target_workgroups(), 8);
        assert_eq!(p.recommended_kv_dtype(), DType::FP32);
        assert!(p.summary().contains("coop=none"));
    }
}
