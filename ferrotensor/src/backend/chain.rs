//! One kernel per shape of fused chain, for chains that are large or repeat.
//!
//! The `fused` kernel reads its program for every element and picks each op
//! with a `switch`, which on large tensors can cost more than the dispatches it
//! saves. A chain kernel is the same program written out as straight-line code:
//! the same bindings and `unary_apply` / `binary_apply`, with the op codes as
//! literals so that their switches fold away. The scalars stay in the program
//! buffer, so one kernel serves every chain of one shape.

use super::compute::FUSED_STORAGE_BINDINGS;
use super::KERNELS_WGSL;

/// Kind of a fused instruction that loads an input into a register (0 and 1
/// are the unary and binary steps).
pub(crate) const FUSED_LOAD: u32 = 2;

/// Last word of a fused instruction whose result is not stored.
pub(crate) const NO_STORE: u32 = u32::MAX;

/// Start of the chain entry point. Each result goes through `uncontracted`,
/// an XOR with the uniform `fused_p.zero`: the value is unchanged, but the
/// compiler does not know that, so it cannot turn `x * y + z` into one fused
/// multiply-add or reorder ops across steps. Each step then rounds as one
/// dispatch per op does.
const CHAIN_HEAD: &str = "
fn uncontracted(v: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) ^ fused_p.zero);
}

@compute @workgroup_size(256)
fn chain(@builtin(global_invocation_id) gid: vec3<u32>,
         @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = flat_index(gid, nwg);
    if (i >= fused_p.n) { return; }
";

/// `program` without its scalars (words 5 and 6 of each instruction): all
/// that its chain kernel depends on.
pub(crate) fn shape(program: &[u32]) -> Vec<u32> {
    let mut shape = program.to_vec();
    for word in shape.as_chunks_mut::<8>().0 {
        word[5] = 0;
        word[6] = 0;
    }
    shape
}

/// WGSL of the chain kernel of `shape`: the kernel module with the entry point
/// `chain` added. `v{k}` is the value instruction `k` computes.
pub(crate) fn source(shape: &[u32]) -> String {
    // The instruction whose value each register holds. There are fewer
    // registers than storage bindings.
    let mut held = [0; FUSED_STORAGE_BINDINGS as usize];
    let mut body = String::new();
    let instructions = shape.as_chunks::<8>().0;
    for (k, &[kind, op, x, y, dst, _, _, store]) in instructions.iter().enumerate() {
        let value = match kind {
            FUSED_LOAD => format!("fb{x}[i]"),
            0 => format!(
                "uncontracted(unary_apply({op}u, v{}, bitcast<f32>(fused_prog[{}u]), \
                 bitcast<f32>(fused_prog[{}u])))",
                held[x as usize],
                8 * k + 5,
                8 * k + 6
            ),
            _ => format!(
                "uncontracted(binary_apply({op}u, v{}, v{}))",
                held[x as usize], held[y as usize]
            ),
        };
        body.push_str(&format!("    let v{k} = {value};\n"));
        held[dst as usize] = k;
        if store != NO_STORE {
            body.push_str(&format!("    fb{store}[i] = v{k};\n"));
        }
    }
    format!("{KERNELS_WGSL}{CHAIN_HEAD}{body}}}\n")
}
