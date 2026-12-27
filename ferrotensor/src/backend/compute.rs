//! Compute Engine - GPU Kernel Dispatch
//!
//! Compiles each WGSL kernel lazily on first use and dispatches them. A fused
//! chain that is large or comes back gets a kernel of its shape
//! ([`super::chain`]).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use wgpu::{
    BindGroup, BindGroupEntry, BindGroupLayout, CommandEncoder, ComputePipeline, Device,
    PipelineLayout, ShaderModule,
};

use super::{chain, KERNELS_WGSL};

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

/// Most chain shapes that get a kernel of their own; the chains of any further
/// shape run one dispatch per step, as with fusion off. Also the most first
/// runs remembered at once, so neither grows without bound.
const MAX_CHAINS: usize = 256;

/// Chain shapes ([`chain::shape`]) met so far.
#[derive(Default)]
struct Chains {
    /// Run once by `fused`, and not compiled yet.
    seen: HashSet<Vec<u32>>,
    /// Their kernels, `None` where one did not compile.
    compiled: HashMap<Vec<u32>, Option<Arc<Kernel>>>,
}

/// How a chain of two or more steps runs.
pub(crate) enum ChainRun {
    /// With the kernel of its shape.
    Kernel(Arc<Kernel>),
    /// With `fused`: the first run of its shape, over a small tensor.
    Fused,
    /// With one dispatch per step, as with fusion off: its shape gets no
    /// kernel, and `fused` can take longer than the dispatches it saves.
    Steps,
}

/// A compiled pipeline with the layout of its bind group.
pub(crate) struct Kernel {
    pipeline: ComputePipeline,
    layout: BindGroupLayout,
    label: &'static str,
}

/// A kernel dispatch waiting to be encoded.
pub(crate) struct Dispatch {
    pipeline: ComputePipeline,
    bind_group: BindGroup,
    workgroups: (u32, u32, u32),
}

/// GPU compute engine: one lazily compiled pipeline per kernel entry point,
/// with its bind group layout.
pub struct ComputeEngine {
    device: Device,
    module: ShaderModule,
    fused_fits: bool,
    pipelines: [OnceLock<Kernel>; KERNEL_NAMES.len()],
    chains: Mutex<Chains>,
    /// Layouts shared by every chain kernel: all the bindings of `fused`.
    chain_layout: OnceLock<(BindGroupLayout, PipelineLayout)>,
    /// Whether the chain kernels compiled from now on get a source no backend
    /// takes, to test what happens then.
    #[cfg(test)]
    spoil_chains: std::sync::atomic::AtomicBool,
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
            chains: Mutex::default(),
            chain_layout: OnceLock::new(),
            #[cfg(test)]
            spoil_chains: std::sync::atomic::AtomicBool::new(false),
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
        Some(&self.kernel(id).pipeline)
    }

    /// A dispatch of `kernel` over `workgroups`, with `entries` bound in
    /// group 0.
    pub(crate) fn dispatch(
        &self,
        device: &Device,
        kernel: &Kernel,
        entries: &[BindGroupEntry<'_>],
        workgroups: (u32, u32, u32),
    ) -> Dispatch {
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(kernel.label),
            layout: &kernel.layout,
            entries,
        });
        Dispatch {
            pipeline: kernel.pipeline.clone(),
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
            if current != Some(&d.pipeline) {
                pass.set_pipeline(&d.pipeline);
                current = Some(&d.pipeline);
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
    pub(crate) fn kernel(&self, id: KernelId) -> &Kernel {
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
            Kernel {
                pipeline,
                layout,
                label: name,
            }
        })
    }

    /// How to run `program`, a program of the `fused` kernel.
    ///
    /// The kernel of its shape is compiled when the shape runs a second time,
    /// or at once with `compile_now`, so that a small chain that runs once
    /// costs no compile: `fused` runs that first run. A shape without a kernel
    /// runs one dispatch per step: one that fast math could turn into a
    /// constant (see [`chain::may_fold_to_a_constant`]), one whose kernel does
    /// not compile, and a new one past [`MAX_CHAINS`] shapes.
    #[expect(
        clippy::expect_used,
        reason = "lock poisoning means another thread panicked while holding the lock"
    )]
    pub(crate) fn chain(&self, program: &[u32], compile_now: bool) -> ChainRun {
        let shape = chain::shape(program);
        let mut chains = self.chains.lock().expect("chain cache lock poisoned");
        if let Some(kernel) = chains.compiled.get(&shape) {
            return kernel.clone().map_or(ChainRun::Steps, ChainRun::Kernel);
        }
        if chains.compiled.len() >= MAX_CHAINS || chain::may_fold_to_a_constant(&shape) {
            return ChainRun::Steps;
        }
        if !chains.seen.remove(&shape) && !compile_now {
            if chains.seen.len() >= MAX_CHAINS {
                chains.seen.clear();
            }
            chains.seen.insert(shape);
            return ChainRun::Fused;
        }
        let kernel = self.compile_chain(&shape).map(Arc::new);
        chains.compiled.insert(shape, kernel.clone());
        kernel.map_or(ChainRun::Steps, ChainRun::Kernel)
    }

    /// Drop every chain kernel and first run seen, as on a new device.
    #[cfg(test)]
    pub(crate) fn forget_chains(&self) {
        if let Ok(mut chains) = self.chains.lock() {
            *chains = Chains::default();
        }
    }

    /// Make the chain kernels compiled from now on fail to compile, or not.
    #[cfg(test)]
    pub(crate) fn spoil_chains(&self, on: bool) {
        self.spoil_chains
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// Number of chain kernels compiled so far.
    #[cfg(test)]
    pub(crate) fn compiled_chains(&self) -> usize {
        self.chains
            .lock()
            .map_or(0, |c| c.compiled.values().flatten().count())
    }

    /// Compile the chain kernel of `shape`. An error scope keeps a driver
    /// that rejects it from ending the process.
    fn compile_chain(&self, shape: &[u32]) -> Option<Kernel> {
        let (layout, pipeline_layout) =
            self.chain_layout.get_or_init(|| chain_layout(&self.device));
        let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let source = chain::source(shape);
        #[cfg(test)]
        let source = if self.spoil_chains.load(std::sync::atomic::Ordering::Relaxed) {
            source + "fn spoilt() -> f32 { return 1u; }\n"
        } else {
            source
        };
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Ferrotensor chain"),
                source: wgpu::ShaderSource::Wgsl(Cow::Owned(source)),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("chain"),
                layout: Some(pipeline_layout),
                module: &module,
                entry_point: Some("chain"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        // wgpu requires the innermost scope to be popped first.
        let validation = pollster::block_on(validation.pop());
        let internal = pollster::block_on(internal.pop());
        if let Some(error) = validation.or(internal) {
            eprintln!(
                "ferrotensor: a chain kernel did not compile, so its chain runs one op at a time: {error}"
            );
            return None;
        }
        Some(Kernel {
            pipeline,
            layout: layout.clone(),
            label: "chain",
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

/// The bindings of `fused`: seven tensor slots, the program and the uniform.
/// A layout derived from one chain kernel would leave out what that chain
/// does not use.
fn chain_layout(device: &Device) -> (BindGroupLayout, PipelineLayout) {
    let entries: [_; FUSED_STORAGE_BINDINGS as usize + 1] = std::array::from_fn(|i| {
        let binding = i as u32;
        let ty = match binding {
            FUSED_STORAGE_BINDINGS => wgpu::BufferBindingType::Uniform,
            _ => wgpu::BufferBindingType::Storage {
                read_only: binding == FUSED_STORAGE_BINDINGS - 1,
            },
        };
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    });
    let bind_group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("chain"),
        entries: &entries,
    });
    let pipeline = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("chain"),
        bind_group_layouts: &[Some(&bind_group)],
        immediate_size: 0,
    });
    (bind_group, pipeline)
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
    use crate::backend::{binary_op, unary_op};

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

    /// Parse and validate `source` with naga.
    fn validated(source: &str) -> (naga::Module, naga::valid::ModuleInfo) {
        let module = naga::front::wgsl::parse_str(source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}"));
        (module, info)
    }

    /// Translate the entry point `name` the way wgpu does for each backend:
    /// SPIR-V (Vulkan), MSL (Metal) and HLSL (DX12).
    fn translate(
        module: &naga::Module,
        info: &naga::valid::ModuleInfo,
        name: &str,
    ) -> (Vec<u32>, String, String) {
        use naga::back::{hlsl, msl, spv};

        let stage = naga::ShaderStage::Compute;

        let pipeline = spv::PipelineOptions {
            shader_stage: stage,
            entry_point: name.into(),
        };
        let mut options = spv::Options::default();
        options.flags |= spv::WriterFlags::DEBUG;
        let words = spv::write_vec(module, info, &options, Some(&pipeline))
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
        let (msl, translation) = msl::write_string(module, info, &options, &pipeline)
            .unwrap_or_else(|e| panic!("{name} to MSL: {e}"));
        let entry = match translation.entry_point_names.first() {
            Some(Ok(entry)) => entry,
            other => panic!("{name} to MSL: {other:?}"),
        };
        assert!(msl.contains(&format!("kernel void {entry}(")), "{name}");

        let pipeline = hlsl::PipelineOptions {
            entry_point: Some((stage, name.into())),
        };
        let mut hlsl = String::new();
        let reflection = hlsl::Writer::new(&mut hlsl, &hlsl::Options::default(), &pipeline)
            .write(module, info, None)
            .unwrap_or_else(|e| panic!("{name} to HLSL: {e}"));
        let entry = match reflection.entry_point_names.first() {
            Some(Ok(entry)) => entry,
            other => panic!("{name} to HLSL: {other:?}"),
        };
        assert!(hlsl.contains(&format!("void {entry}(")), "{name}");
        (words, msl, hlsl)
    }

    /// Translate every entry point, one at a time, so Metal and DX12 are
    /// checked on machines without them. The Metal and DXC/FXC compilers
    /// themselves run only in CI on those systems.
    #[test]
    fn kernels_translate_for_vulkan_metal_and_dx12() {
        let (module, info) = validated(KERNELS_WGSL);
        for name in KERNEL_NAMES {
            translate(&module, &info, name);
        }
    }

    /// A program of the `fused` kernel that loads two inputs and applies
    /// every op to them, with the scalars `a` and `b` in its unary ops.
    fn every_op_program(a: f32, b: f32) -> Vec<u32> {
        let load = |slot| [chain::FUSED_LOAD, 0, slot, 0, slot, 0, 0, chain::NO_STORE];
        let mut program = [load(0), load(1)].concat();
        for op in 0..=unary_op::LEAKY_RELU_GRAD {
            program.extend([0, op, 0, 0, 0, a.to_bits(), b.to_bits(), chain::NO_STORE]);
        }
        for op in 0..=binary_op::LE {
            program.extend([1, op, 0, 1, 0, 0, 0, chain::NO_STORE]);
        }
        program.extend([0, unary_op::NEG, 0, 0, 2, 0, 0, 2]);
        program
    }

    #[test]
    fn a_chain_kernel_of_every_op_translates_for_vulkan_metal_and_dx12() {
        let shape = chain::shape(&every_op_program(1.5, -0.5));
        // The scalars stay in the program buffer: they are not in the shape.
        assert_eq!(shape, chain::shape(&every_op_program(0.25, 2.0)));
        let (module, info) = validated(&chain::source(&shape));
        translate(&module, &info, "chain");
    }

    /// The text of the function of `source` that starts with `head`.
    fn function<'a>(source: &'a str, head: &str) -> &'a str {
        let from = source.find(head).unwrap_or_else(|| panic!("no {head}"));
        let len = source[from..]
            .find("\n}")
            .unwrap_or_else(|| panic!("no end of {head}"));
        &source[from..from + len]
    }

    /// Each step of a chain kernel goes through the guard on every backend: a
    /// compiler that cannot know the uniform it adds cannot contract two steps
    /// into a fused multiply-add. The guard is an integer add because an XOR
    /// guard comes off: a negation is an XOR of the sign bit, so the guards on
    /// its two sides cancel.
    #[test]
    fn a_chain_kernel_guards_every_step_on_all_three_backends() {
        let load = |slot| [chain::FUSED_LOAD, 0, slot, 0, slot, 0, 0, chain::NO_STORE];
        let step = |kind, op, x, y, dst| [kind, op, x, y, dst, 0, 0, chain::NO_STORE];
        // A product that reaches a sum through a negation, and a scaled value
        // that reaches a difference.
        let steps = [
            step(1, binary_op::MUL, 0, 1, 3),
            step(0, unary_op::NEG, 3, 0, 4),
            step(1, binary_op::ADD, 4, 2, 5),
            step(0, unary_op::MUL_SCALAR, 5, 0, 6),
            [1, binary_op::SUB, 6, 2, 3, 0, 0, 3],
        ];
        let program = [[load(0), load(1), load(2)].concat(), steps.concat()].concat();
        let (module, info) = validated(&chain::source(&chain::shape(&program)));
        let (words, msl, hlsl) = translate(&module, &info, "chain");

        // The text, the sum in the guard, the head of the entry point, and
        // what follows the argument of a call of the guard.
        for (text, sum, entry, after) in [
            (&msl, "as_type<uint>(v_) + _e", "kernel void chain(", ','),
            (&hlsl, "asuint(v_) + _e", "void chain(", ')'),
        ] {
            // Without the digits that number naga's names.
            let guard: String = function(text, "float uncontracted(")
                .chars()
                .filter(|c| !c.is_ascii_digit())
                .collect();
            assert!(guard.contains("uint _e = fused_p.zero;"), "{guard}");
            assert!(guard.contains(sum), "{guard}");
            let body = function(text, entry);
            let results: Vec<&str> = body
                .lines()
                .filter(|l| l.contains("= unary_apply(") || l.contains("= binary_apply("))
                .filter_map(|l| l.split(" =").next()?.split_whitespace().last())
                .collect();
            assert_eq!(results.len(), steps.len(), "{body}");
            for result in results {
                let mentions = body
                    .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                    .filter(|&word| word == result)
                    .count();
                assert_eq!(mentions, 2, "{result} in {body}");
                let guarded = format!("uncontracted({result}{after}");
                assert!(body.contains(&guarded), "{result} in {body}");
            }
        }
        assert_guarded_spirv(&words, steps.len());
    }

    /// A SPIR-V instruction: its opcode and operands.
    type Instruction<'a> = (u32, &'a [u32]);

    /// The instruction that gives the value `id`: a constant, variable, load,
    /// access chain, bitcast or integer add.
    fn made_by<'a>(all: &[Instruction<'a>], id: u32) -> Instruction<'a> {
        *all.iter()
            .find(|(op, args)| matches!(op, 43 | 59 | 61 | 65 | 124 | 128) && args[1] == id)
            .unwrap_or_else(|| panic!("nothing makes %{id}"))
    }

    /// As the text checks, for the SPIR-V of a chain kernel.
    fn assert_guarded_spirv(words: &[u32], steps: usize) {
        let mut all: Vec<Instruction<'_>> = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            all.push((words[at] & 0xffff, &words[at + 1..at + len]));
            at += len;
        }
        // OpName: the id of a function, by its name.
        let named = |name: &str| {
            let spelled = |words: &[u32]| {
                let bytes = words.iter().flat_map(|w| w.to_le_bytes());
                bytes.take_while(|&b| b != 0).eq(name.bytes())
            };
            all.iter()
                .find(|(op, args)| *op == 5 && spelled(&args[1..]))
                .unwrap_or_else(|| panic!("no {name}"))
                .1[0]
        };
        // From OpFunction to OpFunctionEnd.
        let body = |id: u32| {
            let from = all.iter().position(|(op, args)| *op == 54 && args[1] == id);
            let from = from.unwrap_or_else(|| panic!("no function %{id}"));
            let len = all[from..].iter().position(|(op, _)| *op == 56);
            &all[from..from + len.unwrap_or_else(|| panic!("open function %{id}"))]
        };
        let guard = named("uncontracted");
        let only = |opcode: u32| {
            let found = body(guard).iter().find(|(op, _)| *op == opcode);
            found
                .unwrap_or_else(|| panic!("no op {opcode} in the guard"))
                .1
        };
        // It returns bitcast(bitcast(parameter) + load(fused_p.zero)).
        let parameter = only(55)[1];
        let (op, cast) = made_by(&all, only(254)[0]);
        assert_eq!(op, 124, "the guard does not return a bitcast");
        let (op, sum) = made_by(&all, cast[2]);
        assert_eq!(op, 128, "the guard is not an integer add");
        let (mut bits, mut zero) = (made_by(&all, sum[2]), made_by(&all, sum[3]));
        if bits.0 == 61 {
            std::mem::swap(&mut bits, &mut zero);
        }
        assert_eq!((bits.0, bits.1[2]), (124, parameter));
        assert_eq!(zero.0, 61, "the guard does not load what it adds");
        // The load is from member 2 of the uniform (storage class 2).
        let (op, member) = made_by(&all, zero.1[2]);
        assert_eq!(op, 65);
        assert_eq!(made_by(&all, member[member.len() - 1]).1[2], 2);
        let mut root = made_by(&all, member[2]);
        while root.0 == 65 {
            root = made_by(&all, root.1[2]);
        }
        assert_eq!((root.0, root.1[2]), (59, 2));

        let chain = body(named("chain"));
        let applies = [named("unary_apply"), named("binary_apply")];
        let results: Vec<u32> = chain
            .iter()
            .filter(|(op, args)| *op == 57 && applies.contains(&args[2]))
            .map(|(_, args)| args[1])
            .collect();
        assert_eq!(results.len(), steps);
        for result in results {
            let mentions = chain
                .iter()
                .flat_map(|(_, args)| args.iter())
                .filter(|&&word| word == result)
                .count();
            assert_eq!(mentions, 2, "%{result}");
            assert!(
                chain
                    .iter()
                    .any(|(op, args)| *op == 57 && args[2] == guard && args[3] == result),
                "%{result} does not go to the guard"
            );
        }
    }

    /// Each step reads the latest value of its registers.
    #[test]
    fn a_chain_kernel_reads_the_value_each_register_holds() {
        let load = |slot, reg| [chain::FUSED_LOAD, 0, slot, 0, reg, 0, 0, chain::NO_STORE];
        let program = [
            load(0, 0),
            [0, unary_op::ADD_SCALAR, 0, 0, 1, 7, 8, chain::NO_STORE],
            load(1, 0),
            [1, binary_op::SUB, 0, 1, 1, 0, 0, 2],
        ]
        .concat();
        let source = chain::source(&chain::shape(&program));
        let body = "    let v0 = fb0[i];
    let v1 = uncontracted(unary_apply(10u, v0, bitcast<f32>(fused_prog[13u]), bitcast<f32>(fused_prog[14u])));
    let v2 = fb1[i];
    let v3 = uncontracted(binary_apply(1u, v2, v1));
    fb2[i] = v3;
}
";
        assert!(source.ends_with(body), "{}", &source[KERNELS_WGSL.len()..]);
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
