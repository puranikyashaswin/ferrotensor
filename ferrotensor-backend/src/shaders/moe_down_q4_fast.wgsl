// ============================================================================
// FAST 4-BIT DOWN FOR MIXTURE-OF-EXPERTS, ONE TOKEN
// ============================================================================
// The same product as `moe_down_q4` in moe_experts.wgsl, for a device with
// subgroup operations (Apple Metal), organised like matvec_q4_fast.wgsl (the
// dense 4-bit decode kernel measured at 77 to 87 GB/s):
//
// out[r] = sum_j wt[j] * down_{slot j}[r] . act[j]   for r in 0..hidden.
//
// The slot layout is the one in moe_experts.wgsl: each section holds its
// codes (eight 4-bit codes to a word, row-major) followed by one (scale, min)
// f16 word per group of `group` values; the down section is [hidden, inter]
// and its groups never cross a row. A simdgroup of 32 threads covers MD_R
// output rows. A thread reads one 16-code block of a down row per expert as
// two code words (vec2<u32> at binding 13, the same buffer as the scale words
// at binding 10), masks the nibbles in place (q * 16^e) against the
// activation slice divided by 16^e, reads the block's one scale word, and
// the 32 sums of a row are added by subgroupAdd. The activations of an
// expert are read once per thread and used for all MD_R rows.
//
// An expert whose slot is MD_NO_SLOT adds nothing.
//
// Needs a group that is a multiple of 16 (true of every ExpertEncoding::Q4
// slot, whose groups are 16 to 128) and an inter that is a multiple of 16 and
// at most 512: a thread reads one block of a row.

struct MdParams {
    hidden: u32,
    inter: u32,
    // Experts of this call (k).
    experts: u32,
    // Where the token's x starts in mo_x and its output in mo_out, in values.
    x_off: u32,
    out_off: u32,
    // 1: add to the output instead of replacing it.
    accumulate: u32,
    // The group size, the words of a slot, and the word where the up and the
    // down section start inside a slot.
    group: u32,
    slot_words: u32,
    up_words: u32,
    down_words: u32,
    // Unused by this kernel (the rows kernels' fields of the same uniform).
    table_off: u32,
    tile0: u32,
};

@group(0) @binding(0) var<uniform> md_params: MdParams;
@group(0) @binding(3) var<storage, read> md_ids: array<u32>;
@group(0) @binding(5) var<storage, read> md_act: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> md_wt: array<f32>;
@group(0) @binding(9) var<storage, read_write> md_out: array<f32>;
@group(0) @binding(10) var<storage, read> md_qw: array<u32>;
@group(0) @binding(13) var<storage, read> md_qw2: array<vec2<u32>>;

const MD_NO_SLOT: u32 = 0xffffffffu;
const MD_R: u32 = 4u;   // output rows per simdgroup
const MD_SG: u32 = 2u;  // simdgroups per workgroup
const MD_MASK: vec4<u32> = vec4<u32>(0xFu, 0xF0u, 0xF00u, 0xF000u);
const MD_SHRINK: vec4<f32> = vec4<f32>(1.0, 0.0625, 0.00390625, 0.000244140625);

// The sum of q * x over the 16 codes of `w` against the transformed slice xs.
fn md_block(w: vec2<u32>, xs: array<vec4<f32>, 4>) -> f32 {
    var s = dot(vec4<f32>(vec4<u32>(w.x) & MD_MASK), xs[0])
        + dot(vec4<f32>(vec4<u32>(w.x >> 16u) & MD_MASK), xs[1]);
    s += dot(vec4<f32>(vec4<u32>(w.y) & MD_MASK), xs[2])
        + dot(vec4<f32>(vec4<u32>(w.y >> 16u) & MD_MASK), xs[3]);
    return s;
}

@compute @workgroup_size(MD_SG * 32u, 1, 1)
fn moe_down_q4_fast(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
) {
    let p = md_params;
    let lane = lid & 31u;
    let sg = lid >> 5u;
    let hidden = p.hidden;
    let inter = p.inter;
    let row0 = (wg.x * MD_SG + sg) * MD_R;
    let nblocks = inter >> 4u;
    let row2 = inter >> 4u;
    let codes = hidden * (inter >> 3u);
    let sc_row = inter / p.group;
    var acc: array<f32, MD_R>;
    for (var r = 0u; r < MD_R; r++) {
        acc[r] = 0.0;
    }
    let lane_ok = lane < nblocks;
    for (var j = 0u; j < p.experts; j++) {
        let slot = md_ids[j];
        if (slot == MD_NO_SLOT) { continue; }
        let wt = md_wt[j];
        let base = slot * p.slot_words + p.down_words;
        let base2 = base >> 1u;
        let sc_base = base + codes;
        let act4 = j * (inter >> 2u);
        if (lane_ok) {
            let i = lane * 16u;
            var xs: array<vec4<f32>, 4>;
            var xsum = 0.0;
            for (var e = 0u; e < 4u; e++) {
                let xv = md_act[act4 + (i >> 2u) + e];
                xsum += xv.x + xv.y + xv.z + xv.w;
                xs[e] = xv * MD_SHRINK;
            }
            let sc = i / p.group;
            let wcol = base2 + lane;
            for (var r = 0u; r < MD_R; r++) {
                let row = min(row0 + r, hidden - 1u);
                let sm = unpack2x16float(md_qw[sc_base + row * sc_row + sc]);
                let w = md_qw2[wcol + row * row2];
                acc[r] += wt * (sm.x * md_block(w, xs) + sm.y * xsum);
            }
        }
    }
    for (var r = 0u; r < MD_R; r++) {
        let sum = subgroupAdd(acc[r]);
        let row = row0 + r;
        if (sg_id == 0u && row < hidden) {
            var total = sum;
            if (p.accumulate == 1u) {
                total += md_out[p.out_off + row];
            }
            md_out[p.out_off + row] = total;
        }
    }
}
