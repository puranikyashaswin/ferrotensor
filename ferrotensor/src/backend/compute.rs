//! Compute Engine - GPU Kernel Dispatch
//!
//! Compiles each WGSL kernel lazily on first use and dispatches them.

use std::borrow::Cow;
use std::sync::OnceLock;
use wgpu::{
    BindGroup, BindGroupEntry, BindGroupLayout, CommandEncoder, ComputePipeline, Device,
    ShaderModule,
};

use super::KERNELS_WGSL;

/// Entry points compiled from [`KERNELS_WGSL`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum KernelId {
    Unary = 0,
    Binary = 1,
    WhereSelect = 2,
    Reduce = 3,
    ReduceAll = 4,
    ArgReduce = 5,
    Softmax = 6,
    SoftmaxRow = 7,
    Matmul = 8,
    Permute = 9,
    GatherRows = 10,
    SortIds = 11,
    ScatterRows = 12,
    CopyBlock = 13,
    CrossEntropyRows = 14,
    CrossEntropyGrad = 15,
    NllRows = 16,
    NllGrad = 17,
    Fused = 18,
}

impl KernelId {
    /// Entry point name in [`KERNELS_WGSL`].
    pub(crate) const fn name(self) -> &'static str {
        KERNEL_NAMES[self as usize]
    }

    /// Look up a kernel id by its WGSL entry point name.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "unary" => Some(Self::Unary),
            "binary" => Some(Self::Binary),
            "where_select" => Some(Self::WhereSelect),
            "reduce" => Some(Self::Reduce),
            "reduce_all" => Some(Self::ReduceAll),
            "arg_reduce" => Some(Self::ArgReduce),
            "softmax" => Some(Self::Softmax),
            "softmax_row" => Some(Self::SoftmaxRow),
            "matmul" => Some(Self::Matmul),
            "permute" => Some(Self::Permute),
            "gather_rows" => Some(Self::GatherRows),
            "sort_ids" => Some(Self::SortIds),
            "scatter_rows" => Some(Self::ScatterRows),
            "copy_block" => Some(Self::CopyBlock),
            "cross_entropy_rows" => Some(Self::CrossEntropyRows),
            "cross_entropy_grad" => Some(Self::CrossEntropyGrad),
            "nll_rows" => Some(Self::NllRows),
            "nll_grad" => Some(Self::NllGrad),
            "fused" => Some(Self::Fused),
            _ => None,
        }
    }
}

/// Entry points compiled from [`KERNELS_WGSL`].
pub(crate) const KERNEL_NAMES: [&str; 19] = [
    "unary",
    "binary",
    "where_select",
    "reduce",
    "reduce_all",
    "arg_reduce",
    "softmax",
    "softmax_row",
    "matmul",
    "permute",
    "gather_rows",
    "sort_ids",
    "scatter_rows",
    "copy_block",
    "cross_entropy_rows",
    "cross_entropy_grad",
    "nll_rows",
    "nll_grad",
    "fused",
];

/// Storage buffers the `fused` kernel binds: seven tensor slots and its
/// program. Devices that cannot bind them and its uniform do not compile it,
/// and element-wise ops then run unfused.
pub(crate) const FUSED_STORAGE_BINDINGS: u32 = 8;

/// Whether a device with `limits` can bind the `fused` kernel.
fn binds_fused(limits: &wgpu::Limits) -> bool {
    limits.max_storage_buffers_per_shader_stage >= FUSED_STORAGE_BINDINGS
        && limits.max_bindings_per_bind_group > FUSED_STORAGE_BINDINGS
}

/// Threads per workgroup of the 1-D kernels.
const WORKGROUP_1D: u32 = 256;
/// Largest workgroup count allowed in one grid dimension.
const MAX_GROUPS_PER_DIM: u32 = 65_535;

/// A kernel dispatch waiting to be encoded.
pub(crate) struct Dispatch {
    kernel: KernelId,
    bind_group: BindGroup,
    workgroups: (u32, u32, u32),
}

/// GPU compute engine: one lazily compiled pipeline per kernel entry point,
/// with its bind group layout.
pub struct ComputeEngine {
    device: Device,
    module: ShaderModule,
    fused_fits: bool,
    pipelines: [OnceLock<(ComputePipeline, BindGroupLayout)>; KERNEL_NAMES.len()],
}

impl ComputeEngine {
    /// Prepare the shader module for `device`; pipelines compile on first use.
    pub fn new(device: &Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Ferrotensor Kernels"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(KERNELS_WGSL)),
        });
        Self {
            device: device.clone(),
            module,
            fused_fits: binds_fused(&device.limits()),
            pipelines: [const { OnceLock::new() }; KERNEL_NAMES.len()],
        }
    }

    /// Whether `name` is available for this device.
    pub(crate) fn has(&self, name: &str) -> bool {
        KernelId::from_name(name).is_some_and(|id| id != KernelId::Fused || self.fused_fits)
    }

    /// Number of pipelines compiled so far.
    #[cfg(test)]
    pub(crate) fn compiled_count(&self) -> usize {
        self.pipelines.iter().filter(|p| p.get().is_some()).count()
    }

    /// Get a compiled pipeline by entry point name, compiling it on first use.
    pub fn get_pipeline(&self, name: &str) -> Option<&ComputePipeline> {
        let id = KernelId::from_name(name)?;
        if id == KernelId::Fused && !self.fused_fits {
            return None;
        }
        Some(&self.kernel(id).0)
    }

    /// A dispatch of `kernel` over `workgroups`, with `entries` bound in
    /// group 0.
    pub(crate) fn dispatch(
        &self,
        device: &Device,
        kernel: KernelId,
        entries: &[BindGroupEntry<'_>],
        workgroups: (u32, u32, u32),
    ) -> Dispatch {
        let (_, layout) = self.kernel(kernel);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(kernel.name()),
            layout,
            entries,
        });
        Dispatch {
            kernel,
            bind_group,
            workgroups,
        }
    }

    /// Record `dispatches` in order into one compute pass of `encoder`.
    ///
    /// wgpu orders the storage reads and writes of consecutive dispatches in
    /// a pass, so each one sees the results of those before it.
    pub(crate) fn encode(&self, encoder: &mut CommandEncoder, dispatches: &[Dispatch]) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("Ferrotensor ops"),
            timestamp_writes: None,
        });
        let mut current = None;
        for d in dispatches {
            if current != Some(d.kernel) {
                pass.set_pipeline(&self.kernel(d.kernel).0);
                current = Some(d.kernel);
            }
            pass.set_bind_group(0, &d.bind_group, &[]);
            let (x, y, z) = d.workgroups;
            pass.dispatch_workgroups(x, y, z);
        }
    }

    #[expect(
        clippy::panic,
        reason = "fusion stays off and `get_pipeline` returns None when `fused` does not fit, so asking for it here is a bug in this crate"
    )]
    fn kernel(&self, id: KernelId) -> &(ComputePipeline, BindGroupLayout) {
        if id == KernelId::Fused && !self.fused_fits {
            panic!("kernel 'fused' is not supported on this device");
        }
        self.pipelines[id as usize].get_or_init(|| {
            let name = id.name();
            let pipeline = self
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: None,
                    module: &self.module,
                    entry_point: Some(name),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            let layout = pipeline.get_bind_group_layout(0);
            (pipeline, layout)
        })
    }

    /// Workgroup grid for a 1-D kernel over `n` elements.
    ///
    /// Spills into the y dimension past 65535 workgroups; the kernels rebuild
    /// the flat index as `x + y * nx * 256`.
    pub fn workgroups_1d(n: usize) -> (u32, u32, u32) {
        Self::workgroup_grid(n.div_ceil(WORKGROUP_1D as usize))
    }

    /// Grid of at least `groups` workgroups (at least one), spilling into the
    /// y dimension past 65535; the kernels rebuild the workgroup index as
    /// `x + y * nx`.
    #[expect(
        clippy::expect_used,
        reason = "a grid of more than u32::MAX workgroups cannot be dispatched"
    )]
    pub fn workgroup_grid(groups: usize) -> (u32, u32, u32) {
        let groups = u32::try_from(groups.max(1)).expect("too many workgroups");
        if groups <= MAX_GROUPS_PER_DIM {
            (groups, 1, 1)
        } else {
            let y = groups.div_ceil(MAX_GROUPS_PER_DIM);
            (MAX_GROUPS_PER_DIM, y, 1)
        }
    }

    /// Workgroup grid for the 64x64 register-tiled matmul kernel.
    pub fn workgroups_matmul(rows: usize, cols: usize, batch: usize) -> (u32, u32, u32) {
        (
            (cols as u32).div_ceil(64),
            (rows as u32).div_ceil(64),
            batch as u32,
        )
    }
}

impl std::fmt::Debug for ComputeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let available = KERNEL_NAMES.len() - usize::from(!self.fused_fits);
        let compiled = self.pipelines.iter().filter(|p| p.get().is_some()).count();
        f.debug_struct("ComputeEngine")
            .field("num_pipelines", &available)
            .field("compiled_pipelines", &compiled)
            .finish()
    }
}

#[cfg(test)]
#[allow(clippy::panic)]
mod tests {
    use super::*;

    /// Parse and validate the WGSL with naga: catches shader errors on
    /// machines (and CI runners) without a GPU.
    #[test]
    fn kernels_pass_naga_validation() {
        let module = naga::front::wgsl::parse_str(KERNELS_WGSL)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(KERNELS_WGSL)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{:?}", e));

        for (idx, &name) in KERNEL_NAMES.iter().enumerate() {
            assert!(
                module.entry_points.iter().any(|ep| ep.name == name),
                "missing entry point {name}"
            );
            let id = KernelId::from_name(name)
                .unwrap_or_else(|| panic!("KernelId::from_name missing {name}"));
            assert_eq!(id as usize, idx);
            assert_eq!(id.name(), name);
        }
        assert_eq!(KernelId::from_name("does_not_exist"), None);
    }

    /// Translate every entry point the way wgpu does for each backend, one
    /// at a time: SPIR-V (Vulkan), MSL (Metal) and HLSL (DX12), so Metal and
    /// DX12 are checked on machines without them. The Metal and DXC/FXC
    /// compilers themselves run only in CI on those systems.
    #[test]
    fn kernels_translate_for_vulkan_metal_and_dx12() {
        use naga::back::{hlsl, msl, spv};

        let module = naga::front::wgsl::parse_str(KERNELS_WGSL).unwrap_or_else(|e| panic!("{e}"));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));

        for name in KERNEL_NAMES {
            let stage = naga::ShaderStage::Compute;

            let pipeline = spv::PipelineOptions {
                shader_stage: stage,
                entry_point: name.into(),
            };
            let words = spv::write_vec(&module, &info, &spv::Options::default(), Some(&pipeline))
                .unwrap_or_else(|e| panic!("{name} to SPIR-V: {e}"));
            assert_eq!(words[0], 0x0723_0203, "{name}: SPIR-V magic number");

            let options = msl::Options {
                lang_version: (2, 4),
                ..Default::default()
            };
            let pipeline = msl::PipelineOptions {
                entry_point: Some((stage, name.into())),
                ..Default::default()
            };
            let (source, translation) = msl::write_string(&module, &info, &options, &pipeline)
                .unwrap_or_else(|e| panic!("{name} to MSL: {e}"));
            let entry = match translation.entry_point_names.first() {
                Some(Ok(entry)) => entry,
                other => panic!("{name} to MSL: {other:?}"),
            };
            assert!(source.contains(&format!("kernel void {entry}(")), "{name}");

            let pipeline = hlsl::PipelineOptions {
                entry_point: Some((stage, name.into())),
            };
            let mut source = String::new();
            let reflection = hlsl::Writer::new(&mut source, &hlsl::Options::default(), &pipeline)
                .write(&module, &info, None)
                .unwrap_or_else(|e| panic!("{name} to HLSL: {e}"));
            let entry = match reflection.entry_point_names.first() {
                Some(Ok(entry)) => entry,
                other => panic!("{name} to HLSL: {other:?}"),
            };
            assert!(source.contains(&format!("void {entry}(")), "{name}");
        }
    }

    /// The fused kernel needs its 8 storage buffers and one uniform.
    #[test]
    fn fused_needs_eight_storage_buffers_and_nine_bindings() {
        let limits = |storage, bindings| wgpu::Limits {
            max_storage_buffers_per_shader_stage: storage,
            max_bindings_per_bind_group: bindings,
            ..wgpu::Limits::default()
        };
        assert!(binds_fused(&limits(8, 9)));
        assert!(!binds_fused(&limits(7, 9)));
        assert!(!binds_fused(&limits(8, 8)));
        // wgpu's default limits fit it, WebGPU's downlevel ones (4 storage
        // buffers per stage) do not.
        assert!(binds_fused(&wgpu::Limits::default()));
        assert!(!binds_fused(&wgpu::Limits::downlevel_defaults()));
    }

    #[test]
    fn kernel_ids_agree_with_names_and_from_name() {
        use KernelId::*;
        let table = [
            (Unary, "unary"),
            (Binary, "binary"),
            (WhereSelect, "where_select"),
            (Reduce, "reduce"),
            (ReduceAll, "reduce_all"),
            (ArgReduce, "arg_reduce"),
            (Softmax, "softmax"),
            (SoftmaxRow, "softmax_row"),
            (Matmul, "matmul"),
            (Permute, "permute"),
            (GatherRows, "gather_rows"),
            (SortIds, "sort_ids"),
            (ScatterRows, "scatter_rows"),
            (CopyBlock, "copy_block"),
            (CrossEntropyRows, "cross_entropy_rows"),
            (CrossEntropyGrad, "cross_entropy_grad"),
            (NllRows, "nll_rows"),
            (NllGrad, "nll_grad"),
            (Fused, "fused"),
        ];
        assert_eq!(table.len(), KERNEL_NAMES.len());
        for (idx, (id, name)) in table.into_iter().enumerate() {
            // No wildcard: a new variant does not compile until it is listed.
            match id {
                Unary | Binary | WhereSelect | Reduce | ReduceAll | ArgReduce | Softmax
                | SoftmaxRow | Matmul | Permute | GatherRows | SortIds | ScatterRows
                | CopyBlock | CrossEntropyRows | CrossEntropyGrad | NllRows | NllGrad | Fused => {}
            }
            assert_eq!(id as usize, idx, "{name}");
            assert_eq!(id.name(), name);
            assert_eq!(KernelId::from_name(name), Some(id), "{name}");
        }
    }

    #[test]
    fn matmul_grid_counts_64_wide_tiles() {
        assert_eq!(ComputeEngine::workgroups_matmul(64, 64, 1), (1, 1, 1));
        assert_eq!(ComputeEngine::workgroups_matmul(65, 64, 1), (1, 2, 1));
        assert_eq!(ComputeEngine::workgroups_matmul(64, 65, 3), (2, 1, 3));
    }

    #[test]
    fn workgroups_split_large_dispatches() {
        assert_eq!(ComputeEngine::workgroups_1d(0), (1, 1, 1));
        assert_eq!(ComputeEngine::workgroups_1d(256), (1, 1, 1));
        assert_eq!(ComputeEngine::workgroups_1d(257), (2, 1, 1));
        let (x, y, _) = ComputeEngine::workgroups_1d(256 * 70_000);
        assert_eq!(x, 65_535);
        assert!(x as usize * y as usize * 256 >= 256 * 70_000);
    }

    #[test]
    fn pipelines_compile_lazily_on_first_use() {
        if std::env::var("FERROTENSOR_RUN_GPU_TESTS").as_deref() != Ok("1") {
            return;
        }
        let device = crate::Device::gpu().unwrap_or_else(|| panic!("no GPU"));
        let ctx = device
            .gpu_ctx()
            .unwrap_or_else(|| panic!("expected GPU context"));
        let engine = ComputeEngine::new(&ctx.device);
        assert_eq!(engine.compiled_count(), 0);
        assert!(engine.has("unary"));
        assert!(!engine.has("missing"));
        assert_eq!(engine.compiled_count(), 0);
        assert!(engine.get_pipeline("missing").is_none());
        assert_eq!(engine.compiled_count(), 0);
        assert!(engine.get_pipeline("unary").is_some());
        assert_eq!(engine.compiled_count(), 1);
        assert!(engine.get_pipeline("matmul").is_some());
        assert_eq!(engine.compiled_count(), 2);
    }
}
