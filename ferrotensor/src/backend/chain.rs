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

/// Whether fast math could write a constant for this op on one value twice:
/// `x - x`, `x / x`, `x == x`, `x >= x` or `x <= x`. A compiler that assumes
/// there is no NaN may write 0 or 1 there, although `x` is infinite or NaN.
pub(crate) fn folds_on_one_value(kind: u32, op: u32) -> bool {
    use binary_op::{DIV, EQ, GE, LE, SUB};
    kind == 1 && matches!(op, SUB | DIV | EQ | GE | LE)
}

/// Whether a step of `program` is such an op ([`folds_on_one_value`]) on one
/// value, which a compiler can see in the kernel of the chain's shape. Such a
/// step stays out of a fusion group.
///
/// The other ops on one value are safe there: `x + x` and `x * x` have no
/// constant to fold to, `max` and `min` give `x`, and `x > x` and `x < x` are
/// false for every `x`, NaN too.
///
/// Values are numbered by what computes them. Two loads of one slot are one
/// value, and so are two applications of one op to the same values, with the
/// operands of a commutative op in either order and `a < b` the same as
/// `b > a`. So are the steps a compiler can see are equal under other names:
/// `square(x)` and `x * x`, `max(x, x)` and `min(x, x)`, and every `x > x` and
/// `x < x`. An op that reads a scalar makes a new value each time: the scalars
/// come from the program buffer, so a compiler cannot know two of them equal.
pub(crate) fn may_fold_to_a_constant(program: &[u32]) -> bool {
    let mut numbers: HashMap<[u32; 4], u32> = HashMap::new();
    // The number of the value in each register.
    let mut held = [0; FUSED_STORAGE_BINDINGS as usize];
    let instructions = program.as_chunks::<8>().0;
    for (k, &[kind, op, x, y, dst, ..]) in instructions.iter().enumerate() {
        let value = match kind {
            FUSED_LOAD => [kind, x, 0, 0],
            0 if reads_scalars(op) => [kind, op, u32::MAX, k as u32],
            0 => {
                let a = held[x as usize];
                match op {
                    unary_op::SQUARE => [1, binary_op::MUL, a, a],
                    _ => [kind, op, a, 0],
                }
            }
            _ => {
                let (a, b) = (held[x as usize], held[y as usize]);
                if a == b && folds_on_one_value(kind, op) {
                    return true;
                }
                match op {
                    // One constant, whatever `x` is.
                    binary_op::GT | binary_op::LT if a == b => {
                        [kind, binary_op::GT, u32::MAX, u32::MAX]
                    }
                    binary_op::MIN if a == b => [kind, binary_op::MAX, a, a],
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
    fn a_step_that_fast_math_could_make_a_constant_is_found() {
        use binary_op::{ADD, DIV, EQ, GE, GT, LE, LT, MAX, MIN, MUL, SUB};
        use unary_op::{NEG, RELU, SQUARE};
        let (x, y) = (load(0, 0), load(1, 1));
        let mut cases = Vec::new();
        // One register twice, or one slot loaded into two.
        for op in [SUB, DIV, EQ, GE, LE] {
            cases.push(vec![x, binary(op, 0, 0, 1)]);
            cases.push(vec![x, load(0, 1), binary(op, 0, 1, 2)]);
        }
        // Two steps that compute the same value: relu(x) - relu(x).
        cases.push(vec![
            x,
            unary(RELU, 0, 1),
            unary(RELU, 0, 2),
            binary(SUB, 1, 2, 3),
        ]);
        // The same further down, after a register was reused.
        cases.push(vec![
            x,
            unary(RELU, 0, 1),
            unary(NEG, 1, 2),
            unary(RELU, 0, 1),
            unary(NEG, 1, 3),
            binary(SUB, 2, 3, 4),
        ]);
        // The two ways of writing one value: (x + y) - (y + x),
        // (x < y) - (y > x), and so on.
        for (op, mirrored) in [
            (ADD, ADD),
            (MUL, MUL),
            (MAX, MAX),
            (MIN, MIN),
            (EQ, EQ),
            (GT, LT),
            (LT, GT),
            (LE, GE),
            (GE, LE),
        ] {
            cases.push(vec![
                x,
                y,
                binary(op, 0, 1, 2),
                binary(mirrored, 1, 0, 3),
                binary(SUB, 2, 3, 4),
            ]);
        }
        // Other names for one value: square(x) and x * x, max(x, x) and
        // min(x, x), and x > x and y < y.
        cases.push(vec![
            x,
            unary(SQUARE, 0, 1),
            binary(MUL, 0, 0, 2),
            binary(SUB, 1, 2, 3),
        ]);
        cases.push(vec![
            x,
            binary(MAX, 0, 0, 1),
            binary(MIN, 0, 0, 2),
            binary(SUB, 1, 2, 3),
        ]);
        cases.push(vec![
            x,
            y,
            binary(GT, 0, 0, 2),
            binary(LT, 1, 1, 3),
            binary(DIV, 2, 3, 4),
        ]);
        for case in cases {
            assert!(may_fold_to_a_constant(&program(&case)), "{case:?}");
        }
    }

    #[test]
    fn a_chain_fast_math_cannot_make_a_constant_keeps_its_kernel() {
        use binary_op::{ADD, DIV, GT, LT, MAX, MIN, MUL, SUB};
        use unary_op::{ADD_SCALAR, IN_RANGE, RELU, SQUARE, TANH};
        let (x, y) = (load(0, 0), load(1, 1));
        let mut cases = Vec::new();
        // One value twice where no constant can come of it.
        for op in [ADD, MUL, MAX, MIN, GT, LT] {
            cases.push(vec![x, binary(op, 0, 0, 1)]);
            cases.push(vec![x, load(0, 1), binary(op, 0, 1, 2)]);
        }
        cases.extend([
            // d = x - y; relu(d * d + x)
            vec![
                x,
                y,
                binary(SUB, 0, 1, 2),
                binary(MUL, 2, 2, 3),
                binary(ADD, 3, 0, 4),
                unary(RELU, 4, 5),
            ],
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
            // max(x, x) is a value of its own, not the load: the guard after
            // the step keeps the compiler from seeing it is x.
            vec![x, binary(MAX, 0, 0, 1), binary(SUB, 0, 1, 2)],
            vec![x, unary(SQUARE, 0, 1), binary(SUB, 0, 1, 2)],
        ]);
        for case in cases {
            assert!(!may_fold_to_a_constant(&program(&case)), "{case:?}");
        }
    }
}
