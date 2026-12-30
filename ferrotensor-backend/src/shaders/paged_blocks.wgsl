enable f16;
enable wgpu_cooperative_matrix;

// ============================================================================
// ATTENTION OF ROWS THAT READ THE SAME PAGES
// ============================================================================
// The first of the two kernels of paged_attention.wgsl for rows of one sequence that
// follow each other: a part of a prompt, or a token and the ones proposed after it.
// They read the same keys and values, so one workgroup takes a page for PB_ROWS of
// them, all query heads of a KV head: 32 vectors. The two products, of the queries with
// the keys and of the weights with the values, run on cooperative matrices that read
// the page where it is. The partial outputs are those of the other kernel, and its
// reduction adds them up.
//
// The queries, the weights, the keys and the values are f16, the scores and the outputs
// f32. blocks.rs writes out the loops.

const PB_KEYS: u32 = 128u; // positions of a page, and threads of a workgroup
const PB_NEG: f32 = -1.0e30;
const PB_VECTORS: u32 = 32u;
// PB_G (query heads on a KV head) and PB_D4 (vec4s of a head): written by blocks.rs.
%PB_SHAPE%
const PB_ROWS: u32 = PB_VECTORS / PB_G;
// Vec4s from one staged vector to the next: two and one more than it has, against bank
// conflicts.
const PB_HP: u32 = max(PB_D4, PB_KEYS / 4u) + 2u;
const PB_FP: u32 = max(PB_D4, PB_KEYS / 4u) + 1u;

@group(0) @binding(0) var<storage, read> pb_q: array<vec4<f32>>; // [rows, heads, head_dim]
@group(0) @binding(1) var<storage, read> pb_k: array<vec4<f16>>; // [pages, KV heads, 128, head_dim]
@group(0) @binding(2) var<storage, read> pb_v: array<vec4<f16>>;
// The rows as in paged_attention.wgsl; then for every page and some rows that see it
// [first row, rows, first position of the page, place of the page].
@group(0) @binding(3) var<storage, read> pb_table: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> pb_part: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> pb_ml: array<vec2<f32>>;
@group(0) @binding(6) var<uniform> pb_params: array<vec4<u32>, 2>; // [heads, KV heads, 0, bits of the score scale], [0, table index of the first entry, 0, 0]

// The scaled queries, then the weights: [vectors][PB_HP].
var<workgroup> pb_half: array<vec4<f16>, PB_VECTORS * PB_HP>;
// The scores, then the outputs: [vectors][PB_FP].
var<workgroup> pb_full: array<vec4<f32>, PB_VECTORS * PB_FP>;
var<workgroup> pb_most: array<f32, PB_KEYS>;
var<workgroup> pb_sum: array<f32, PB_KEYS>;

fn pb_largest(v: vec4<f32>) -> f32 {
    return max(max(v.x, v.y), max(v.z, v.w));
}

@compute @workgroup_size(128, 1, 1)
fn paged_attention_blocks(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let heads = pb_params[0].x;
    let block = pb_table[pb_params[1].y + wg.y];
    let head0 = wg.x * PB_G;
    let scale = bitcast<f32>(pb_params[0].w);
    // The first vec4 of the page's keys and of its values for this KV head.
    let kv0 = (block.w * pb_params[0].y + wg.x) * PB_KEYS * PB_D4;
    let warp = li / 32u;
    let lane = li % 32u;

%PB_QUERIES%
    if (li < 64u) { pb_full[li] = vec4<f32>(); }
    workgroupBarrier();
    let zero = coopLoad<coop_mat16x16<f32, C>>(&pb_full[0], 4u);
    // The subgroups store their scores where the others still read the zeros.
    workgroupBarrier();

    // Scores: a subgroup has 32 keys.
%PB_SCORES%
    workgroupBarrier();

    // Four threads to a vector, which has 32 vec4s of scores: the largest, then the
    // weights exp(score - largest), none for a key that the row does not see.
    let vector = li / 4u;
    let quarter = li % 4u;
    let row = vector / PB_G;
    var see = vec4<u32>();
    var first = 0u;
    var end = 0u;
    if (row < block.y) {
        see = pb_table[block.x + row];
        first = max(see.x, block.z) - block.z;
        end = min(see.y - block.z, PB_KEYS);
    }
    var most = PB_NEG;
%PB_MOST%
    pb_most[li] = most;
    workgroupBarrier();
    let at = vector * 4u;
    let m = max(max(pb_most[at], pb_most[at + 1u]), max(pb_most[at + 2u], pb_most[at + 3u]));
    var sum = vec4<f32>();
%PB_WEIGHTS%
    pb_sum[li] = (sum.x + sum.y) + (sum.z + sum.w);
    workgroupBarrier();

    // Outputs: a subgroup has a quarter of the values of a head.
%PB_OUTPUTS%
    workgroupBarrier();
%PB_STORE%
    if (quarter == 0u && row < block.y) {
        let slot = see.z * heads + (block.z - see.x / PB_KEYS * PB_KEYS) / PB_KEYS + (head0 + vector % PB_G) * see.w;
        let l = (pb_sum[at] + pb_sum[at + 1u]) + (pb_sum[at + 2u] + pb_sum[at + 3u]);
        pb_ml[slot] = vec2<f32>(m, l);
    }
}
