// ============================================================================
// QWEN4 SPARSE INDEXER (QSA): which keys a query of a full-attention layer
// keeps, one token at a time
// ============================================================================
// The indexer of a full-attention layer scores groups of `group` (4)
// consecutive tokens and keeps the best `take` (budget / group, 512) groups
// for a query, plus the tokens of the unfinished group. The attention then
// runs over those keys only (qwen4_decode with an index list).
//
// Per token the host runs three kernels:
//   qwen4_index_q      the query heads: per-head RMSNorm with weight (1 + w)
//                      and RoPE on the first rot_dim values, as the attention
//                      queries, written as vec4.
//   qwen4_index_keys   stores the raw key of the token in its row of the open
//                      group. With the last token of a group it writes the
//                      group's key: mean of the raw keys, RMSNorm with weight
//                      (1 + w), then RoPE at the position of the group's
//                      FIRST token (the host gives that cos|sin). Raw keys
//                      are not normed or rotated before the mean. A token
//                      writes only its own row, so a token that runs twice
//                      leaves the same state.
//   qwen4_index_select (only when more groups exist than `take`) one
//                      workgroup: score of group g = sum over heads of
//                      relu(q_h . key_g) / sqrt(head_dim); the take-th largest
//                      score by a binary search on its bits (scores are not
//                      negative, so the bits of an f32 order like the values);
//                      ties go to the lower group; the picked groups are
//                      written as token positions in ascending order, then
//                      the tokens of the open group.
//
// Thread t of the select kernel owns the groups [t * block, (t + 1) * block),
// so a thread reads only the scores it wrote and no storage barrier is needed.
//
// Workgroup memory: qwen4_index_select 4096 + 1024 bytes; qwen4_index_q and
// qwen4_index_keys 3 * 1024 + 512 bytes.

const QI_THREADS: u32 = 128u;
const QI_SEL_THREADS: u32 = 256u;
const QI_INF_BITS: u32 = 0x7f800000u;
const QI_NAN_BITS: u32 = 0x7fc00000u;

fn qi_is_nan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > QI_INF_BITS;
}

fn qi_relu(x: f32) -> f32 {
    // Avoid compile-time bitcast<f32>(0x7fc00000u) (OpConstant %float NaN), which
    // NVIDIA SPIR-V fast-math treats as undef and folds away in OpSelect.
    return select(max(x, 0.0), x + x, qi_is_nan(x));
}

// Keep non-negative finite scores and +inf as-is, map -0.0 and negatives to +0.0,
// and preserve NaN as canonical positive qNaN (0x7fc00000) in the u32 domain with
// a runtime zero uniform mask so bit 31 stays 0 and NVIDIA's compiler cannot fold
// away the NaN selection before the 31-bit binary search.
fn qi_order_score(s: f32, force_nan: bool, zero_mask: u32) -> f32 {
    let clean = select(0.0, s, s > 0.0);
    let is_nan = force_nan || qi_is_nan(s);
    let nan_bits = QI_NAN_BITS | zero_mask;
    return bitcast<f32>(select(bitcast<u32>(clean), nan_bits, is_nan));
}

struct QiParams {
    // Indexer query heads and values per head (head_dim a multiple of 4,
    // heads * head_dim at most 1024).
    heads: u32,
    head_dim: u32,
    // Leading values of a head that RoPE turns.
    rot_dim: u32,
    // Tokens per group.
    group: u32,
    // Position of the token modulo group; the last token of a group has
    // phase group - 1.
    phase: u32,
    // Row of the key cache that the group of this token takes.
    group_at: u32,
    // Complete groups the query can pick from.
    groups: u32,
    // Groups the query keeps.
    take: u32,
    // Tokens of the open group the query keeps.
    tail: u32,
    eps: f32,
    // 1 / sqrt(head_dim)
    scale: f32,
    // Groups per page when qi_kc is laid out by page (0 when contiguous).
    page_groups: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    _pad4: u32,
};
@group(0) @binding(0) var<uniform> qi_params: QiParams;

// The output of the index projection of the token: heads * head_dim query
// values, then head_dim key values.
@group(0) @binding(1) var<storage, read> qi_qk: array<f32>;
@group(0) @binding(2) var<storage, read> qi_qw: array<f32>;
@group(0) @binding(3) var<storage, read> qi_kw: array<f32>;
// cos|sin rows [2, rot_dim]: row 0 at the token's position, row 1 at the
// position of the first token of its group.
@group(0) @binding(4) var<storage, read> qi_cs: array<f32>;
// The normed and rotated query heads.
@group(0) @binding(5) var<storage, read_write> qi_q: array<vec4<f32>>;
// The raw keys of the tokens of the open group, [group, head_dim].
@group(0) @binding(6) var<storage, read_write> qi_krows: array<f32>;
// The keys of the complete groups, [groups, head_dim].
@group(0) @binding(7) var<storage, read_write> qi_kc: array<vec4<f32>>;
// The score of every group of the query.
@group(0) @binding(8) var<storage, read_write> qi_scores: array<f32>;
// The positions the query keeps.
@group(0) @binding(9) var<storage, read_write> qi_sel: array<u32>;
// Physical page id for each logical page of the sequence when page_groups > 0.
@group(0) @binding(10) var<storage, read> qi_pages: array<u32>;

fn qi_group_row(g: u32) -> u32 {
    if (qi_params.page_groups == 0u) {
        return g;
    }
    return qi_pages[g / qi_params.page_groups] * qi_params.page_groups + (g % qi_params.page_groups);
}

var<workgroup> qi_row: array<f32, 256>;
var<workgroup> qi_wrow: array<f32, 256>;
var<workgroup> qi_out: array<f32, 256>;
var<workgroup> qi_red: array<f32, 128>;

// Norms qi_row with the weight qi_wrow, rotates the result with row `cs_row`
// of qi_cs and leaves it in qi_out. Every thread of the workgroup calls it.
fn qi_norm_rotate(lid: u32, cs_row: u32) {
    let d_len = qi_params.head_dim;
    var ss = 0.0;
    for (var i = lid; i < d_len; i += QI_THREADS) {
        ss += qi_row[i] * qi_row[i];
    }
    qi_red[lid] = ss;
    workgroupBarrier();
    for (var s = QI_THREADS / 2u; s > 0u; s >>= 1u) {
        if (lid < s) { qi_red[lid] += qi_red[lid + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(qi_red[0] / f32(d_len) + qi_params.eps);
    for (var i = lid; i < d_len; i += QI_THREADS) {
        qi_row[i] = qi_row[i] * inv * (1.0 + qi_wrow[i]);
    }
    workgroupBarrier();
    let half = qi_params.rot_dim / 2u;
    let base = cs_row * qi_params.rot_dim;
    for (var i = lid; i < d_len; i += QI_THREADS) {
        var y = qi_row[i];
        if (i < half) {
            y = y * qi_cs[base + i] - qi_row[i + half] * qi_cs[base + half + i];
        } else if (i < qi_params.rot_dim) {
            let j = i - half;
            y = y * qi_cs[base + j] + qi_row[j] * qi_cs[base + half + j];
        }
        qi_out[i] = y;
    }
    workgroupBarrier();
}

// One workgroup per query head.
@compute @workgroup_size(128, 1, 1)
fn qwen4_index_q(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let d_len = qi_params.head_dim;
    for (var i = lid; i < d_len; i += QI_THREADS) {
        qi_row[i] = qi_qk[wg.x * d_len + i];
        qi_wrow[i] = qi_qw[i];
    }
    workgroupBarrier();
    qi_norm_rotate(lid, 0u);
    let d4 = d_len / 4u;
    if (lid < d4) {
        qi_q[wg.x * d4 + lid] = vec4<f32>(
            qi_out[lid * 4u],
            qi_out[lid * 4u + 1u],
            qi_out[lid * 4u + 2u],
            qi_out[lid * 4u + 3u],
        );
    }
}

// One workgroup. Every token writes its raw key to its row of the open group;
// only the final token of the group averages, norms, rotates and stores the
// group key (the early exit depends only on uniform parameters).
@compute @workgroup_size(128, 1, 1)
fn qwen4_index_keys(@builtin(local_invocation_index) lid: u32) {
    let p = qi_params;
    let d_len = p.head_dim;
    let koff = p.heads * d_len;
    for (var i = lid; i < d_len; i += QI_THREADS) {
        qi_krows[p.phase * d_len + i] = qi_qk[koff + i];
    }
    if (p.phase + 1u != p.group) {
        return;
    }
    let inv_group = 1.0 / f32(p.group);
    // Thread lid owns the values i = lid, lid + 128, ... of every row, so it
    // reads back only what it wrote.
    for (var i = lid; i < d_len; i += QI_THREADS) {
        var s = 0.0;
        for (var j = 0u; j < p.group; j++) {
            s += qi_krows[j * d_len + i];
        }
        qi_row[i] = s * inv_group;
        qi_wrow[i] = qi_kw[i];
    }
    workgroupBarrier();
    qi_norm_rotate(lid, 1u);
    let d4 = d_len / 4u;
    if (lid < d4) {
        qi_kc[p.group_at * d4 + lid] = vec4<f32>(
            qi_out[lid * 4u],
            qi_out[lid * 4u + 1u],
            qi_out[lid * 4u + 2u],
            qi_out[lid * 4u + 3u],
        );
    }
}

var<workgroup> qi_qs: array<vec4<f32>, 256>;
var<workgroup> qi_sc: array<u32, 256>;

// Sum of `v` over the workgroup (10 barriers vs 18 for a full prefix scan).
fn qi_sum(lid: u32, v: u32) -> u32 {
    qi_sc[lid] = v;
    workgroupBarrier();
    for (var s = QI_SEL_THREADS / 2u; s > 0u; s >>= 1u) {
        if (lid < s) { qi_sc[lid] += qi_sc[lid + s]; }
        workgroupBarrier();
    }
    let total = qi_sc[0];
    workgroupBarrier();
    return total;
}

// The exclusive prefix sum of `v` over the threads of the workgroup, and the
// total. Every thread calls it.
fn qi_scan(lid: u32, v: u32) -> vec2<u32> {
    qi_sc[lid] = v;
    workgroupBarrier();
    for (var off = 1u; off < QI_SEL_THREADS; off <<= 1u) {
        var add = 0u;
        if (lid >= off) { add = qi_sc[lid - off]; }
        workgroupBarrier();
        qi_sc[lid] += add;
        workgroupBarrier();
    }
    let inclusive = qi_sc[lid];
    let total = qi_sc[QI_SEL_THREADS - 1u];
    workgroupBarrier();
    return vec2<u32>(inclusive - v, total);
}

@compute @workgroup_size(256, 1, 1)
fn qwen4_index_select(@builtin(local_invocation_index) lid: u32) {
    let p = qi_params;
    let d4 = p.head_dim / 4u;
    for (var i = lid; i < p.heads * d4; i += QI_SEL_THREADS) {
        qi_qs[i] = qi_q[i];
    }
    workgroupBarrier();

    let block = (p.groups + QI_SEL_THREADS - 1u) / QI_SEL_THREADS;
    let lo = min(lid * block, p.groups);
    let hi = min(lo + block, p.groups);

    let zero_mask = p._pad1 & 1u;
    if (p.heads <= 32u) {
        for (var g = lo; g < hi; g++) {
            let row = qi_group_row(g);
            var dots: array<f32, 32>;
            for (var h = 0u; h < p.heads; h++) {
                dots[h] = 0.0;
            }
            for (var c = 0u; c < d4; c++) {
                let kc = qi_kc[row * d4 + c];
                for (var h = 0u; h < p.heads; h++) {
                    dots[h] += dot(qi_qs[h * d4 + c], kc);
                }
            }
            var total = 0.0;
            var any_nan = false;
            for (var h = 0u; h < p.heads; h++) {
                any_nan = any_nan || qi_is_nan(dots[h]);
                total += qi_relu(dots[h]);
            }
            qi_scores[g] = qi_order_score(total * p.scale, any_nan, zero_mask);
        }
    } else {
        for (var g = lo; g < hi; g++) {
            let row = qi_group_row(g);
            var total = 0.0;
            var any_nan = false;
            for (var h = 0u; h < p.heads; h++) {
                var dots = 0.0;
                for (var c = 0u; c < d4; c++) {
                    dots += dot(qi_qs[h * d4 + c], qi_kc[row * d4 + c]);
                }
                any_nan = any_nan || qi_is_nan(dots);
                total += qi_relu(dots);
            }
            qi_scores[g] = qi_order_score(total * p.scale, any_nan, zero_mask);
        }
    }

    // The largest bit pattern with at least `take` scores at or above it.
    var cand = 0u;
    for (var bit = 30; bit >= 0; bit--) {
        let trial = cand | (1u << u32(bit));
        var n = 0u;
        for (var g = lo; g < hi; g++) {
            if (bitcast<u32>(qi_scores[g]) >= trial) { n++; }
        }
        if (qi_sum(lid, n) >= p.take) { cand = trial; }
    }

    var n_gt = 0u;
    var n_eq = 0u;
    for (var g = lo; g < hi; g++) {
        let b = bitcast<u32>(qi_scores[g]);
        if (b > cand) { n_gt++; } else if (b == cand) { n_eq++; }
    }
    // Fewer than `take` scores lie above the threshold; the ties fill the rest.
    let above = qi_sum(lid, n_gt);
    let quota = p.take - above;
    let eq_before = qi_scan(lid, n_eq).x;
    let eq_take = min(n_eq, quota - min(quota, eq_before));
    var rank = qi_scan(lid, n_gt + eq_take).x;
    var seen = 0u;
    for (var g = lo; g < hi; g++) {
        let b = bitcast<u32>(qi_scores[g]);
        var pick = b > cand;
        if (b == cand && seen < eq_take) {
            pick = true;
            seen++;
        }
        if (pick) {
            for (var j = 0u; j < p.group; j++) {
                qi_sel[rank * p.group + j] = g * p.group + j;
            }
            rank++;
        }
    }
    if (lid == 0u) {
        for (var t = 0u; t < p.tail; t++) {
            qi_sel[p.take * p.group + t] = p.groups * p.group + t;
        }
    }
}
