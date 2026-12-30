//! Attention over pages for rows of one sequence that read the same ones, on
//! cooperative matrices (see paged_blocks.wgsl): which rows go there, and the text of
//! the kernel with its loops written out.

use super::PAGE;
use std::fmt::Write as _;

/// Vectors of a workgroup: the query heads on one KV head of all its rows.
const VECTORS: u32 = 32;

/// Threads of a workgroup, four subgroups of 32.
const THREADS: u32 = PAGE as u32;

/// The edge of a fragment.
const EDGE: u32 = 16;

/// The kernel for so many query heads on a KV head, and values of a head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct BlockShape {
    group: u32,
    head_dim: u32,
}

impl BlockShape {
    /// The shape the kernel has for `group` query heads on a KV head of `head_dim`
    /// values, if it takes that: whole rows in 32 vectors, and values that four
    /// subgroups share in whole fragments.
    pub(super) fn of(group: usize, head_dim: usize) -> Option<Self> {
        let whole = |n: u32, by: u32| n > 0 && by.is_multiple_of(n);
        let (group, head_dim) = (u32::try_from(group).ok()?, u32::try_from(head_dim).ok()?);
        // MEASURING ONLY: 7 heads leave 4 of the 32 vectors empty.
        let takes = (whole(group, VECTORS) || group == 7) && matches!(head_dim, 64 | 128);
        takes.then_some(Self { group, head_dim })
    }

    /// Rows of a workgroup.
    pub(super) fn rows(self) -> u32 {
        VECTORS / self.group
    }

    /// Bytes of workgroup memory the kernel declares.
    pub(super) fn workgroup_bytes(self) -> u32 {
        let vec4s = (self.head_dim / 4).max(THREADS / 4);
        VECTORS * ((vec4s + 2) * 8 + (vec4s + 1) * 16) + 2 * THREADS * 4
    }

    /// The WGSL of the kernel.
    pub(super) fn source(self) -> String {
        let shape = format!(
            "const PB_G: u32 = {}u;\nconst PB_D4: u32 = {}u;",
            self.group,
            self.head_dim / 4
        );
        include_str!("../../shaders/paged_blocks.wgsl")
            .replace("\r\n", "\n")
            .replace("%PB_SHAPE%", &shape)
            .replace("%PB_QUERIES%\n", &self.queries())
            .replace("%PB_SCORES%\n", &self.scores())
            .replace("%PB_MOST%\n", &most())
            .replace("%PB_WEIGHTS%\n", &weights())
            .replace("%PB_OUTPUTS%\n", &self.outputs())
            .replace("%PB_STORE%\n", &self.store())
    }

    /// The first of a thread's vec4s, of all vectors, and every one after it.
    fn turns(self) -> impl Iterator<Item = (u32, u32)> {
        let vec4s = VECTORS * self.head_dim / 4;
        (0..vec4s)
            .step_by(THREADS as usize)
            .enumerate()
            .map(|(i, first)| (i as u32, first))
    }

    /// The queries, from the rows to workgroup memory.
    fn queries(self) -> String {
        let (mut load, mut store) = (String::new(), String::new());
        for (i, first) in self.turns() {
            let _ = write!(
                load,
                "    let u_{i} = li + {first}u;
    var q_{i} = vec4<f32>();
    if (u_{i} / PB_D4 / PB_G < block.y) {{
        let q = (block.x + u_{i} / PB_D4 / PB_G) * heads + head0 + u_{i} / PB_D4 % PB_G;
        q_{i} = pb_q[q * PB_D4 + u_{i} % PB_D4] * scale;
    }}
"
            );
            let _ = writeln!(
                store,
                "    pb_half[u_{i} / PB_D4 * PB_HP + u_{i} % PB_D4] = vec4<f16>(q_{i});"
            );
        }
        load + &store
    }

    /// The product of the staged queries with the 32 keys of a subgroup, to `pb_full`.
    fn scores(self) -> String {
        let mut s = String::new();
        for (i, j) in fragments(2) {
            let _ = writeln!(s, "    var acc{i}_{j} = zero;");
        }
        for step in 0..self.head_dim / EDGE {
            s.push_str("    {\n");
            for i in 0..2 {
                let _ = writeln!(
                    s,
                    "      let fa{i} = coopLoadT<coop_mat16x16<f16, A>>(&pb_half[{}u * PB_HP + {}u], PB_HP);",
                    i * EDGE,
                    step * 4
                );
            }
            for j in 0..2 {
                let _ = writeln!(
                    s,
                    "      let fb{j} = coopLoad<coop_mat16x16<f16, B>>(&pb_k[kv0 + (warp * 32u + {}u) * PB_D4 + {}u], PB_D4);",
                    j * EDGE,
                    step * 4
                );
            }
            multiply(&mut s, 2);
        }
        for (i, j) in fragments(2) {
            let _ = writeln!(
                s,
                "    coopStoreT(acc{i}_{j}, &pb_full[{}u * PB_FP + warp * 8u + {}u], PB_FP);",
                i * EDGE,
                j * 4
            );
        }
        s
    }

    /// The product of the weights with a subgroup's values, to `pb_full`.
    fn outputs(self) -> String {
        // Fragments of values a subgroup has.
        let across = self.head_dim / 4 / EDGE;
        let mut s = String::new();
        for (i, j) in fragments(across) {
            let _ = writeln!(s, "    acc{i}_{j} = zero;");
        }
        for step in 0..THREADS / EDGE {
            s.push_str("    {\n");
            for i in 0..2 {
                let _ = writeln!(
                    s,
                    "      let fa{i} = coopLoadT<coop_mat16x16<f16, A>>(&pb_half[{}u * PB_HP + {}u], PB_HP);",
                    i * EDGE,
                    step * 4
                );
            }
            for j in 0..across {
                let _ = writeln!(
                    s,
                    "      let fb{j} = coopLoadT<coop_mat16x16<f16, B>>(&pb_v[kv0 + {}u * PB_D4 + warp * {}u + {}u], PB_D4);",
                    step * EDGE,
                    across * 4,
                    j * 4
                );
            }
            multiply(&mut s, across);
        }
        for (i, j) in fragments(across) {
            let _ = writeln!(
                s,
                "    coopStoreT(acc{i}_{j}, &pb_full[{}u * PB_FP + warp * {}u + {}u], PB_FP);",
                i * EDGE,
                across * 4,
                j * 4
            );
        }
        s
    }

    /// The outputs, from workgroup memory to their slots.
    fn store(self) -> String {
        let mut s = String::new();
        for (i, _) in self.turns() {
            let _ = write!(
                s,
                "    if (u_{i} / PB_D4 / PB_G < block.y) {{
        let its = pb_table[block.x + u_{i} / PB_D4 / PB_G];
        let slot = its.z * heads + (block.z - its.x / PB_KEYS * PB_KEYS) / PB_KEYS + (head0 + u_{i} / PB_D4 % PB_G) * its.w;
        pb_part[slot * PB_D4 + u_{i} % PB_D4] = pb_full[u_{i} / PB_D4 * PB_FP + u_{i} % PB_D4];
    }}
"
            );
        }
        s
    }
}

/// The fragments of a subgroup: two along the vectors and `across` the other way.
fn fragments(across: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..2).flat_map(move |i| (0..across).map(move |j| (i, j)))
}

fn multiply(s: &mut String, across: u32) {
    for (i, j) in fragments(across) {
        let _ = writeln!(
            s,
            "      acc{i}_{j} = coopMultiplyAdd(fa{i}, fb{j}, acc{i}_{j});"
        );
    }
    s.push_str("    }\n");
}

/// Vec4s of scores that a thread takes.
const SHARE: u32 = THREADS / 4 / 4;

/// The scores of a thread, those of keys that its row sees, and the largest of them.
fn most() -> String {
    let mut s = String::new();
    for i in 0..SHARE {
        let _ = write!(
            s,
            "    let c_{i} = quarter * {SHARE}u + {i}u;
    let p_{i} = vec4<u32>(c_{i} * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
    let s_{i} = select(vec4<f32>(PB_NEG), pb_full[vector * PB_FP + c_{i}], (p_{i} >= vec4<u32>(first)) & (p_{i} < vec4<u32>(end)));
    most = max(most, pb_largest(s_{i}));
"
        );
    }
    s
}

/// The weights of a thread's scores, to where the queries were, and their sum.
fn weights() -> String {
    let mut s = String::new();
    for i in 0..SHARE {
        let _ = write!(
            s,
            "    let e_{i} = select(vec4<f32>(), exp(s_{i} - m), s_{i} > vec4<f32>(PB_NEG));
    pb_half[vector * PB_HP + c_{i}] = vec4<f16>(e_{i});
    sum += e_{i};
"
        );
    }
    s
}

/// The page entries `[row, which of its pages, first position, place]` of a pass, sorted
/// for the two kernels: those that rows side by side share, as `[first row, rows, first
/// position, place]` with at most `most` rows, and the others.
pub(super) fn sort(items: &[[u32; 4]], most: u32) -> (Vec<[u32; 4]>, Vec<[u32; 4]>) {
    let (mut single, mut blocks) = (Vec::new(), Vec::new());
    let mut rest = items;
    while let Some(first) = rest.first() {
        let follows = |(i, item): (usize, &[u32; 4])| {
            item[0] == first[0] + i as u32 && item[2..] == first[2..]
        };
        let same = rest.iter().enumerate().take(most as usize);
        let rows = same.take_while(|(i, item)| follows((*i, item))).count();
        let (these, after) = rest.split_at(rows);
        // Fewer than a quarter of the rows are not worth a workgroup of their own.
        if rows > 1 && 2 * rows > most as usize / 2 {
            blocks.push([first[0], rows as u32, first[2], first[3]]);
        } else {
            single.extend_from_slice(these);
        }
        rest = after;
    }
    (single, blocks)
}

#[cfg(test)]
#[allow(clippy::panic)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn the_kernel_is_valid_for_every_shape_it_takes() {
        let capabilities = naga::valid::Capabilities::COOPERATIVE_MATRIX
            | naga::valid::Capabilities::SHADER_FLOAT16
            | naga::valid::Capabilities::IMMEDIATES;
        for (group, head_dim) in [(16, 128), (4, 128), (1, 64), (32, 64), (8, 128), (7, 128)] {
            let Some(shape) = BlockShape::of(group, head_dim) else {
                panic!("{group} heads of {head_dim}");
            };
            assert_eq!(shape.rows() as usize, 32 / group);
            assert!(shape.workgroup_bytes() <= 32 * 1024);
            let src = shape.source();
            assert!(!src.contains('%') || !src.contains("%PB_"), "{src}");
            for src in [super::super::super::coop::immediate_source(&src), src] {
                let module = match naga::front::wgsl::parse_str(&src) {
                    Ok(module) => module,
                    Err(e) => panic!("WGSL parse error:\n{}", e.emit_to_string(&src)),
                };
                let mut validator =
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities);
                if let Err(e) = validator.validate(&module) {
                    panic!("WGSL validation error:\n{}", e.emit_to_string(&src));
                }
            }
        }
        assert_eq!(BlockShape::of(3, 128), None);
        assert_eq!(BlockShape::of(16, 80), None);
        assert_eq!(BlockShape::of(0, 128), None);
    }

    #[test]
    fn rows_that_share_a_page_go_together() {
        // Rows 4 to 8 see page 7, 6 to 8 see page 9 too, and row 9 is another sequence.
        let page = |row, place| [row, 0, 128, place];
        let items = [
            page(4, 7),
            page(5, 7),
            page(6, 7),
            page(7, 7),
            page(8, 7),
            page(6, 9),
            page(7, 9),
            page(8, 9),
            page(9, 7),
        ];
        let (single, blocks) = sort(&items, 2);
        assert_eq!(single, [page(8, 7), page(8, 9), page(9, 7)]);
        let pairs = [[4, 2, 128, 7], [6, 2, 128, 7], [6, 2, 128, 9]];
        assert_eq!(blocks, pairs);
        let (single, blocks) = sort(&items, 8);
        assert_eq!(single, [page(9, 7)]);
        assert_eq!(blocks, [[4, 5, 128, 7], [6, 3, 128, 9]]);
        assert_eq!(sort(&[], 4), (vec![], vec![]));
    }
}
