//! Kernels that multiply matrices of 8-bit integers.
//!
//! WGSL has cooperative matrices of f16 and f32 only, 8 or 16 values wide. An NVIDIA GPU
//! multiplies 16x32 by 32x16 matrices of bytes into sums of 32 bits, twice as many values
//! at a time as in f16. So the text of such a kernel (`codes.rs`) names 16x16 matrices that
//! it loads from `u32`s, and [`with_matrices_of_bytes`] gives them the types they stand
//! for in the SPIR-V that naga writes of it:
//!
//! - a matrix of role A or B whose numbers are `u32` becomes one of signed bytes that is
//!   32 wide along K,
//! - a matrix of role C in f32 becomes one of `i32`, and
//! - a multiply-add says that its operands are signed.
//!
//! Loads and stores need no change: they give an array, a place and a stride in elements
//! of the array, whatever its type.

use super::super::Kernel;
use crate::WgpuContext;
use wgpu::naga::{self, back::spv, valid};

/// Opcodes and numbers of the SPIR-V specification.
mod op {
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_FLOAT: u32 = 22;
    pub const CONSTANT: u32 = 43;
    pub const TYPE_COOPERATIVE_MATRIX: u32 = 4456;
    pub const COOPERATIVE_MATRIX_MUL_ADD: u32 = 4459;
    pub const CAPABILITY_INT8: u32 = 39;
    /// The uses of a cooperative matrix.
    pub const USE_A: u32 = 0;
    pub const USE_B: u32 = 1;
    /// A multiply-add whose matrices A, B and C and whose result are signed.
    pub const ALL_SIGNED: u32 = 0xF;
}

/// Values of a matrix of bytes along K.
const WIDE: u32 = 32;

/// The words before the first instruction of a module; the fourth is above every id.
const HEADER: usize = 5;

/// The instruction `code` with `operands`.
fn instruction(code: u32, operands: &[u32]) -> Vec<u32> {
    let mut words = vec![((operands.len() as u32 + 1) << 16) | code];
    words.extend_from_slice(operands);
    words
}

/// The module `words`, whose matrices stand for matrices of bytes, with those (see the
/// module's documentation), or what is not as expected in it.
fn with_matrices_of_bytes(words: &[u32]) -> Result<Vec<u32>, String> {
    let mut code: Vec<Vec<u32>> = Vec::new();
    let mut at = HEADER;
    while let Some(first) = words.get(at) {
        let len = (first >> 16) as usize;
        let one = words
            .get(at..at + len)
            .filter(|_| len > 0)
            .ok_or_else(|| format!("an instruction of {len} words at word {at}"))?;
        code.push(one.to_vec());
        at += len;
    }
    let mut bound = *words.get(3).ok_or("a module without a header")?;
    let mut id = || {
        bound += 1;
        bound - 1
    };
    let opcode = |one: &[u32]| one[0] & 0xFFFF;
    // The operands of the only instruction `of` whose operands after its result are `more`.
    let find = |code: &[Vec<u32>], of: u32, more: &[u32]| {
        code.iter()
            .position(|one| opcode(one) == of && one[2..] == *more)
    };
    let uint = find(&code, op::TYPE_INT, &[32, 0]).ok_or("no u32 in the module")?;
    let float = find(&code, op::TYPE_FLOAT, &[32]).ok_or("no f32 in the module")?;
    let (uint, float) = (code[uint][1], code[float][1]);
    let first = code
        .iter()
        .position(|one| opcode(one) == op::TYPE_COOPERATIVE_MATRIX)
        .ok_or("no cooperative matrix in the module")?;

    // A type stands before what is made of it, and no scalar type stands twice.
    let mut before = Vec::new();
    let int = match find(&code, op::TYPE_INT, &[32, 1]) {
        Some(at) if at < first => code[at][1],
        Some(at) => {
            let moved = std::mem::take(&mut code[at]);
            let int = moved[1];
            before.push(moved);
            int
        }
        None => {
            let int = id();
            before.push(instruction(op::TYPE_INT, &[int, 32, 1]));
            int
        }
    };
    let (byte, wide) = (id(), id());
    before.push(instruction(op::TYPE_INT, &[byte, 8, 1]));
    before.push(instruction(op::CONSTANT, &[uint, wide, WIDE]));

    let value = |code: &[Vec<u32>], id: u32| {
        code.iter()
            .find(|one| one.len() == 4 && opcode(one) == op::CONSTANT && one[2] == id)
            .map(|one| one[3])
    };
    let mut changed = [0; 3];
    for at in first..code.len() {
        if code[at].is_empty() {
            continue;
        }
        match opcode(&code[at]) {
            op::TYPE_COOPERATIVE_MATRIX => {
                // The result, the type of a value, the scope, the rows, the columns, the use.
                let role = value(&code, code[at][6]).ok_or("a matrix without a use")?;
                let one = &mut code[at];
                if one[2] == uint && role == op::USE_A {
                    (one[2], one[5]) = (byte, wide);
                    changed[0] += 1;
                } else if one[2] == uint && role == op::USE_B {
                    (one[2], one[4]) = (byte, wide);
                    changed[1] += 1;
                } else if one[2] == float {
                    one[2] = int;
                    changed[2] += 1;
                }
            }
            op::COOPERATIVE_MATRIX_MUL_ADD => {
                let one = &mut code[at];
                one.truncate(6);
                one.push(op::ALL_SIGNED);
                one[0] = (7 << 16) | op::COOPERATIVE_MATRIX_MUL_ADD;
            }
            _ => {}
        }
    }
    if changed != [1; 3] {
        return Err(format!("{changed:?} matrix types of the roles A, B and C"));
    }

    let mut out = words[..HEADER].to_vec();
    out[3] = bound;
    out.extend(instruction(op::CAPABILITY, &[op::CAPABILITY_INT8]));
    for (at, one) in code.iter().enumerate() {
        if at == first {
            out.extend(before.iter().flatten());
        }
        out.extend(one);
    }
    Ok(out)
}

/// The bindings of a kernel by their numbers, and whether it writes to each; the one in
/// `uniform` is its parameters, absent when it takes them as immediates.
struct Bindings {
    storage: &'static [(u32, bool)],
    uniform: Option<u32>,
}

impl Bindings {
    /// Of the kernel in `codes.rs`.
    fn of_codes(immediates: bool) -> Self {
        Self {
            storage: &[
                (0, false),
                (1, false),
                (2, true),
                (super::codes::SUMS_BINDING, false),
                (super::Q4_SCALES_BINDING, false),
            ],
            uniform: (!immediates).then_some(3),
        }
    }

    /// The entries of the group's layout, in the order of their numbers.
    fn entries(&self) -> Vec<wgpu::BindGroupLayoutEntry> {
        let storage = self.storage.iter().map(|&(binding, written)| {
            (
                binding,
                wgpu::BufferBindingType::Storage {
                    read_only: !written,
                },
            )
        });
        let uniform = self
            .uniform
            .map(|binding| (binding, wgpu::BufferBindingType::Uniform));
        let mut all: Vec<_> = storage.chain(uniform).collect();
        all.sort_by_key(|&(binding, _)| binding);
        all.into_iter()
            .map(|(binding, ty)| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect()
    }
}

/// The SPIR-V of the kernel `source`, entry point `matmul_coop`, and the threads of a
/// workgroup.
fn compiled(source: &str, bindings: &Bindings) -> Result<(Vec<u32>, u32), String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let capabilities = valid::Capabilities::COOPERATIVE_MATRIX
        | valid::Capabilities::SHADER_FLOAT16
        | valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32
        | valid::Capabilities::IMMEDIATES;
    let info = valid::Validator::new(valid::ValidationFlags::all(), capabilities)
        .validate(&module)
        .map_err(|e| e.emit_to_string(source))?;
    let entry = module.entry_points.first().ok_or("no entry point")?;
    // wgpu numbers the bindings of a group in Vulkan by their order.
    let binding_map = bindings
        .entries()
        .iter()
        .zip(0..)
        .map(|(entry, place)| {
            let binding = naga::ResourceBinding {
                group: 0,
                binding: entry.binding,
            };
            let info = spv::BindingInfo {
                descriptor_set: 0,
                binding: place,
                binding_array_size: None,
            };
            (binding, info)
        })
        .collect();
    // The kernel guards its own accesses and bounds its own loops (see `Coop::kernel`).
    let options = spv::Options {
        lang_version: (1, 6),
        flags: spv::WriterFlags::empty(),
        binding_map,
        bounds_check_policies: naga::proc::BoundsCheckPolicies::default(),
        zero_initialize_workgroup_memory: spv::ZeroInitializeWorkgroupMemoryMode::None,
        force_loop_bounding: false,
        emit_int_div_checks: false,
        ..Default::default()
    };
    let pipeline = spv::PipelineOptions {
        shader_stage: naga::ShaderStage::Compute,
        entry_point: entry.name.clone(),
    };
    let words = spv::write_vec(&module, &info, &options, Some(&pipeline))
        .map_err(|e| format!("naga writes no SPIR-V: {e}"))?;
    Ok((with_matrices_of_bytes(&words)?, entry.workgroup_size[0]))
}

/// The kernel of the text `source`, whose matrices stand for matrices of bytes.
#[expect(
    clippy::panic,
    reason = "the text is this crate's own, as for the kernels that wgpu translates"
)]
#[expect(
    unsafe_code,
    reason = "wgpu marks passing SPIR-V on as it is unsafe; see the SAFETY note"
)]
pub(super) fn kernel(ctx: &WgpuContext, source: &str, immediates: bool) -> Kernel {
    let bindings = Bindings::of_codes(immediates);
    let (words, threads) = match compiled(source, &bindings) {
        Ok(compiled) => compiled,
        Err(e) => panic!("a kernel for 8-bit matrices: {e}"),
    };
    let entry = wgpu::PassthroughShaderEntryPoint {
        name: "matmul_coop".into(),
        workgroup_size: (threads, 1, 1),
    };
    let descriptor = wgpu::ShaderModuleDescriptorPassthrough {
        label: Some("matmul_coop"),
        entry_points: std::slice::from_ref(&entry).into(),
        spirv: Some(words.into()),
        ..Default::default()
    };
    // SAFETY: the words are what naga writes for a kernel of this crate that it has
    // validated, with the types of its matrices changed to ones that the device
    // multiplies (`DeviceProfile::coop_bytes`) and that take the same bytes in memory.
    // Its accesses and loops are bounded as `Coop::kernel` says of the other build.
    let module = unsafe { ctx.device.create_shader_module_passthrough(descriptor) };
    let layout = ctx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("matmul_coop"),
            entries: &bindings.entries(),
        });
    let pipeline_layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("matmul_coop"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: if immediates {
                super::super::IMMEDIATE_BYTES
            } else {
                0
            },
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("matmul_coop"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("matmul_coop"),
            compilation_options: wgpu::PipelineCompilationOptions {
                zero_initialize_workgroup_memory: false,
                ..Default::default()
            },
            cache: None,
        });
    Kernel {
        pipeline: std::sync::Arc::new(pipeline),
        layout,
        entry_point: "matmul_coop",
        exact_sizes: false,
    }
}

#[cfg(test)]
#[allow(clippy::panic, clippy::unwrap_used)]
mod tests {
    use super::super::codes::{self, Rows};
    use super::super::{coop_key, immediate_source, CoopTile, LoaderKind, WeightKind};
    use super::*;

    /// The instructions of a module.
    fn instructions(words: &[u32]) -> Vec<&[u32]> {
        let (mut out, mut at) = (Vec::new(), HEADER);
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            out.push(&words[at..at + len]);
            at += len;
        }
        out
    }

    #[test]
    fn every_code_tile_makes_a_module_with_matrices_of_bytes() {
        for tile in CoopTile::CODES {
            let q4 = (WeightKind::Q4 { words: 1 }, 256, Rows::Eight, true);
            let key = coop_key(tile, q4, (true, LoaderKind::Plain), (6656, 8704));
            for immediates in [false, true] {
                let mut src = codes::source(key, (8, Rows::Eight), true);
                if immediates {
                    src = immediate_source(&src);
                }
                let (words, threads) = compiled(&src, &Bindings::of_codes(immediates))
                    .unwrap_or_else(|e| panic!("{}: {e}", tile.name()));
                assert_eq!(threads, tile.threads());
                if let Ok(dir) = std::env::var("FERROTENSOR_WRITE_SPIRV") {
                    let name = format!("{}-{immediates}.spv", tile.name().replace('/', "-"));
                    let bytes: &[u8] = bytemuck::cast_slice(&words);
                    std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
                }
                let code = instructions(&words);
                let opcode = |one: &[u32]| one[0] & 0xFFFF;
                let ids = code.iter().filter(|one| {
                    [op::TYPE_INT, op::TYPE_FLOAT, op::TYPE_COOPERATIVE_MATRIX]
                        .contains(&opcode(one))
                });
                assert!(ids.clone().all(|one| one[1] < words[3]));
                // Every type stands once, and before the matrices made of it.
                let types: Vec<&[u32]> = ids.map(|one| &one[2..]).collect();
                for (i, one) in types.iter().enumerate() {
                    assert!(!types[..i].contains(one), "{one:?} twice");
                }
                let place = |id: u32| {
                    code.iter()
                        .position(|one| one.len() > 2 && opcode(one) < 60 && one[1] == id)
                };
                for (at, one) in code.iter().enumerate() {
                    if opcode(one) == op::TYPE_COOPERATIVE_MATRIX {
                        assert!(place(one[2]).unwrap() < at);
                    }
                    if opcode(one) == op::COOPERATIVE_MATRIX_MUL_ADD {
                        assert_eq!(one.len(), 7);
                        assert_eq!(one[6], op::ALL_SIGNED);
                    }
                }
            }
        }
    }

    #[test]
    fn a_module_without_such_matrices_is_refused() {
        assert!(with_matrices_of_bytes(&[]).is_err());
        assert!(with_matrices_of_bytes(&[0x0723_0203, 0x0001_0600, 0, 9, 0]).is_err());
        // An instruction of no words would never end.
        assert!(with_matrices_of_bytes(&[0x0723_0203, 0x0001_0600, 0, 9, 0, 0]).is_err());
    }
}
