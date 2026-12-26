//! One kernel per shape of fused chain, for chains that are large or repeat.
//!
//! The `fused` kernel reads its program for every element and picks each op
//! with a `switch`, which on large tensors can cost more than the dispatches it
//! saves. A chain kernel is the same program written out as straight-line code:
//! the same bindings and `unary_apply` / `binary_apply`, with the op codes as
//! literals so that their switches fold away. The scalars stay in the program
//! buffer, so one kernel serves every chain of one shape.

use std::collections::HashMap;

use super::compute::FUSED_STORAGE_BINDINGS;
use super::{binary_op, unary_op, KERNELS_WGSL};

/// Kind of a fused instruction that loads an input into a register (0 and 1
/// are the unary and binary steps).
pub(crate) const FUSED_LOAD: u32 = 2;

/// Last word of a fused instruction whose result is not stored.
pub(crate) const NO_STORE: u32 = u32::MAX;

/// Start of the chain entry point. Each result goes through `uncontracted`,
/// which adds the uniform `fused_p.zero` to its bits: the value is unchanged,
/// but the compiler does not know that, so it cannot turn `x * y + z` into one
/// fused multiply-add or reorder ops across steps. Each step then rounds as one
/// dispatch per op does.
///
/// The add must not be an XOR. A negation is an XOR of the sign bit, so the
/// XORs of the steps on its two sides cancel, and LLVM then turns
/// `-(x * y) + z` into one fused multiply-subtract.
const CHAIN_HEAD: &str = "
fn uncontracted(v: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(v) + fused_p.zero);
}

@compute @workgroup_size(256)
fn chain(@builtin(global_invocation_id) gid: vec3<u32>,
         @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = flat_index(gid, nwg);
    if (i >= fused_p.n) { return; }
";

/// Unary ops that read a scalar of their instruction.
fn reads_scalars(op: u32) -> bool {
    matches!(
        op,
        unary_op::ADD_SCALAR
            | unary_op::MUL_SCALAR
            | unary_op::POW_SCALAR
            | unary_op::CLAMP
            | unary_op::LEAKY_RELU
            | unary_op::RSUB_SCALAR
            | unary_op::IN_RANGE
            | unary_op::LEAKY_RELU_GRAD
    )
}

/// Whether some step of `program` reads one value twice: the same register, or
/// two values computed the same way. The kernel of its shape would hold
/// `op(v, v)`, which fast math may fold (`v - v` to 0, `v / v` to 1) although
/// `v` is infinite or NaN. Such a chain stays on `fused`, which picks its
/// registers at run time.
///
/// Values are numbered by what computes them. Two loads of one slot are one
/// value, and so are two applications of one op to the same values, with the
/// operands of a commutative op in either order and `a < b` the same as
/// `b > a`. An op that reads a scalar makes a new value each time: the scalars
/// come from the program buffer, so a compiler cannot know two of them equal.
pub(crate) fn repeats_a_value(program: &[u32]) -> bool {
    let mut numbers: HashMap<[u32; 4], u32> = HashMap::new();
    // The number of the value in each register.
    let mut held = [0; FUSED_STORAGE_BINDINGS as usize];
    let instructions = program.as_chunks::<8>().0;
    for (k, &[kind, op, x, y, dst, ..]) in instructions.iter().enumerate() {
        let value = match kind {
            FUSED_LOAD => [kind, x, 0, 0],
            0 if reads_scalars(op) => [kind, op, u32::MAX, k as u32],
            0 => [kind, op, held[x as usize], 0],
            _ => {
                let (a, b) = (held[x as usize], held[y as usize]);
                if a == b {
                    return true;
                }
                match op {
                    binary_op::LT => [kind, binary_op::GT, b, a],
                    binary_op::LE => [kind, binary_op::GE, b, a],
                    binary_op::ADD
                    | binary_op::MUL
                    | binary_op::MAX
                    | binary_op::MIN
                    | binary_op::EQ => [kind, op, a.min(b), a.max(b)],
                    _ => [kind, op, a, b],
                }
            }
        };
        let next = numbers.len() as u32;
        held[dst as usize] = *numbers.entry(value).or_insert(next);
    }
    false
}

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

#[cfg(test)]
mod tests {
    use super::*;

    /// Instructions of `fused`, as `[kind, op, src0, src1, dst]`.
    fn program(instructions: &[[u32; 5]]) -> Vec<u32> {
        instructions
            .iter()
            .flat_map(|&[kind, op, x, y, dst]| [kind, op, x, y, dst, 0, 0, NO_STORE])
            .collect()
    }

    fn load(slot: u32, dst: u32) -> [u32; 5] {
        [FUSED_LOAD, 0, slot, 0, dst]
    }

    fn unary(op: u32, x: u32, dst: u32) -> [u32; 5] {
        [0, op, x, 0, dst]
    }

    fn binary(op: u32, x: u32, y: u32, dst: u32) -> [u32; 5] {
        [1, op, x, y, dst]
    }

    #[test]
    fn a_step_that_reads_one_value_twice_is_a_repeat() {
        use binary_op::{ADD, GE, GT, LE, LT, MUL, SUB};
        use unary_op::{NEG, RELU};
        let (x, y) = (load(0, 0), load(1, 1));
        // One register twice, or one slot loaded into two.
        let one_register = [x, binary(SUB, 0, 0, 1)];
        let one_slot = [x, load(0, 1), binary(SUB, 0, 1, 2)];
        // Two steps that compute the same value: relu(x) - relu(x).
        let one_value = [
            x,
            unary(RELU, 0, 1),
            unary(RELU, 0, 2),
            binary(SUB, 1, 2, 3),
        ];
        // The same further down, after a register was reused.
        let deeper = [
            x,
            unary(RELU, 0, 1),
            unary(NEG, 1, 2),
            unary(RELU, 0, 1),
            unary(NEG, 1, 3),
            binary(SUB, 2, 3, 4),
        ];
        let mut cases = vec![
            one_register.to_vec(),
            one_slot.to_vec(),
            one_value.to_vec(),
            deeper.to_vec(),
        ];
        // The two ways of writing one value: (x + y) - (y + x),
        // (x < y) - (y > x), and so on.
        for (op, mirrored) in [(ADD, ADD), (MUL, MUL), (LT, GT), (LE, GE), (GE, LE)] {
            cases.push(vec![
                x,
                y,
                binary(op, 0, 1, 2),
                binary(mirrored, 1, 0, 3),
                binary(SUB, 2, 3, 4),
            ]);
        }
        for case in cases {
            assert!(repeats_a_value(&program(&case)), "{case:?}");
        }
    }

    #[test]
    fn a_chain_of_distinct_values_is_not_a_repeat() {
        use binary_op::{ADD, DIV, SUB};
        use unary_op::{ADD_SCALAR, IN_RANGE, RELU, TANH};
        let (x, y) = (load(0, 0), load(1, 1));
        for case in [
            vec![x, y, binary(ADD, 0, 1, 2)],
            vec![
                x,
                unary(RELU, 0, 1),
                unary(TANH, 0, 2),
                binary(SUB, 1, 2, 3),
            ],
            // Operand order matters here: (x - y) - (y - x), x / y - y / x.
            vec![
                x,
                y,
                binary(SUB, 0, 1, 2),
                binary(SUB, 1, 0, 3),
                binary(SUB, 2, 3, 4),
            ],
            vec![
                x,
                y,
                binary(DIV, 0, 1, 2),
                binary(DIV, 1, 0, 3),
                binary(SUB, 2, 3, 4),
            ],
            // Their scalars are read at run time and may differ.
            vec![
                x,
                unary(ADD_SCALAR, 0, 1),
                unary(ADD_SCALAR, 0, 2),
                binary(SUB, 1, 2, 3),
            ],
            vec![
                x,
                unary(IN_RANGE, 0, 1),
                unary(IN_RANGE, 0, 2),
                binary(SUB, 1, 2, 3),
            ],
            // A reused register holds its new value, not the old one.
            vec![
                x,
                unary(RELU, 0, 1),
                unary(TANH, 1, 1),
                binary(SUB, 1, 0, 2),
            ],
        ] {
            assert!(!repeats_a_value(&program(&case)), "{case:?}");
        }
    }
}
