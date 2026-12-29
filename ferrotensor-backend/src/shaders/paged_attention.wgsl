// ============================================================================
// ATTENTION AGAINST A KEY-VALUE CACHE IN PAGES
// ============================================================================
// The rows of a step belong to any number of sequences, and each sequence has
// pages of its own in one cache: 128 positions of a layer's keys and values, laid
// out [page][kv_head][position][head_dim], as f32 or as f16 pairs in u32 words. A
// table from the host says which pages a row sees and from which position to
// which. The arithmetic is f32.
//
// paged_attention_split: one workgroup per page that a row sees and part of a KV
// head's query heads (PA_G of them). Thread i takes key i of the page: it reads
// the key and has its scores for all heads. The scores stay in workgroup memory,
// the page's max and sum are taken, then each thread adds up one vec4 of the
// outputs over every PA_P-th value row, and PA_P partial sums make the page's.
//
// paged_attention_reduce: one workgroup per head of a row combines the pages:
// out = sum_c exp(m_c - M) o_c / sum_c exp(m_c - M) l_c.
//
// engine/paged/shaders.rs writes out the loops over a workgroup's heads and over the loads that
// a thread asks for at once: a compiler that does not unroll a long loop keeps
// its arrays in memory where they should be registers.

const PA_KEYS: u32 = 128u; // positions of a page, and threads of a workgroup
// A sentinel below every score (the maximum of an empty set).
const PA_NEG: f32 = -1.0e30;
const PA_STEP: u32 = 8u; // partial outputs a thread of the reduction asks for at once
// PA_G, PA_D4 (vec4s of a head), PA_P and PA_B (heads whose partial sums are in
// workgroup memory at once): written by engine/paged/shaders.rs.
%PA_SHAPE%
const PA_W: u32 = PA_KEYS / PA_G; // threads that reduce the scores of a head
const PA_TILE: u32 = max(max(PA_G, PA_P * PA_B) * PA_D4, PA_KEYS);

@group(0) @binding(0) var<storage, read> pa_q: array<vec4<f32>>; // [rows, heads, head_dim]
%PA_KV%
// For every row [first position it sees, position after the last, first slot of
// its partial outputs in the pass, pages it sees]; then for every page a row sees
// [row, which of its pages, first position of the page, place of the page].
@group(0) @binding(3) var<storage, read> pa_table: array<vec4<u32>>;
// Unnormalised partial outputs [slots of the pass, head_dim], the slots of a row
// being [heads, pages], and the max and sum of the page beside each.
@group(0) @binding(4) var<storage, read_write> pa_part: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> pa_ml: array<vec2<f32>>;
@group(0) @binding(6) var<uniform> pa_params: array<vec4<u32>, 2>; // [heads, KV heads, parts of a KV head's query heads, bits of the score scale], [first row of the pass, table index of its first page, 0, 0]
@group(0) @binding(7) var<storage, read_write> pa_out: array<vec4<f32>>; // [rows, heads, head_dim]

// The scaled queries [PA_G][PA_D4], then partial sums of the outputs
// [PA_P][PA_B][PA_D4], or in the reduction [128 / PA_D4][PA_D4].
var<workgroup> pa_tile: array<vec4<f32>, PA_TILE>;
// Scores, then softmax weights: [PA_G][PA_KEYS].
var<workgroup> pa_sc: array<f32, PA_G * PA_KEYS>;
var<workgroup> pa_red: array<f32, PA_KEYS>;
var<workgroup> pa_m: array<f32, max(PA_G, 8u)>;
var<workgroup> pa_l: array<f32, max(PA_G, 8u)>;

@compute @workgroup_size(128, 1, 1)
fn paged_attention_split(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let heads = pa_params[0].x;
    let item = pa_table[pa_params[1].y + wg.y];
    let see = pa_table[item.x];
    let first_head = wg.x * PA_G;
    let scale = bitcast<f32>(pa_params[0].w);
    // The first vec4 of the page's keys and of its values for this KV head.
    let kv0 = (item.w * pa_params[0].y + wg.x / pa_params[0].z) * PA_KEYS * PA_D4;
    let len = min(see.y - item.z, PA_KEYS);

    // The queries, scaled once.
    let q0 = (item.x * heads + first_head) * PA_D4;
%PA_QUERIES%
    workgroupBarrier();

    // Scores: thread lid has key lid of the page.
    if (lid < len) {
        let key = kv0 + lid * PA_D4;
%PA_SCORES%
    }
    workgroupBarrier();

    // Page max of each head: PA_W threads scan its scores, one adds up.
    let vector = lid / PA_W;
    let slot = lid % PA_W;
    var local_max = PA_NEG;
    if (vector < PA_G) {
        for (var j = slot; j < len; j += PA_W) {
            local_max = max(local_max, pa_sc[vector * PA_KEYS + j]);
        }
    }
    pa_red[lid] = local_max;
    workgroupBarrier();
    if (lid < PA_G) {
        var m = PA_NEG;
        for (var s = 0u; s < PA_W; s++) { m = max(m, pa_red[lid * PA_W + s]); }
        pa_m[lid] = m;
    }
    workgroupBarrier();

    // Weights exp(score - max) in place, none for a key the row does not see, and
    // their sum.
    var local_sum = 0.0;
    if (vector < PA_G) {
        let m = pa_m[vector];
        for (var j = slot; j < PA_KEYS; j += PA_W) {
            var e = 0.0;
            if (j < len) {
                let score = pa_sc[vector * PA_KEYS + j];
                if (!(score == PA_NEG)) {
                    e = exp(score - m);
                }
            }
            pa_sc[vector * PA_KEYS + j] = e;
            local_sum += e;
        }
    }
    pa_red[lid] = local_sum;
    workgroupBarrier();
    if (lid < PA_G) {
        var l_sum = 0.0;
        for (var s = 0u; s < PA_W; s++) { l_sum += pa_red[lid * PA_W + s]; }
        pa_l[lid] = l_sum;
    }

    // Weighted values: thread lid adds up vec4 vd of the rows vp, vp + PA_P, ...
    // Loads outside the visible range are guarded so stale freed-page values
    // never multiply by zero to produce NaN.
    let vd = lid % PA_D4;
    let vp = lid / PA_D4;
%PA_VALUES%
    // The partial sums, PA_B heads at a time.
    let first_slot = see.z * heads + item.y;
%PA_SUMS%
    if (lid < PA_G) {
        pa_ml[first_slot + (first_head + lid) * see.w] = vec2<f32>(pa_m[lid], pa_l[lid]);
    }
}

@compute @workgroup_size(128, 1, 1)
fn paged_attention_reduce(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let heads = pa_params[0].x;
    let row = pa_params[1].x + wg.y;
    let see = pa_table[row];
    let first = see.z * heads + wg.x * see.w;
    let pages = see.w;

    // The largest page max.
    var m = PA_NEG;
    for (var c = lid; c < pages; c += PA_KEYS) { m = max(m, pa_ml[first + c].x); }
    pa_red[lid] = m;
    workgroupBarrier();
    if (lid < 8u) {
        var part = PA_NEG;
        for (var s = 0u; s < 16u; s++) { part = max(part, pa_red[lid * 16u + s]); }
        pa_m[lid] = part;
    }
    workgroupBarrier();
    var top = PA_NEG;
    for (var s = 0u; s < 8u; s++) { top = max(top, pa_m[s]); }

    // Thread lid adds up vec4 vd of the pages vp, vp + each, ...
    let each = PA_KEYS / PA_D4;
    let vd = lid % PA_D4;
    let vp = lid / PA_D4;
    var acc = vec4<f32>(0.0);
    var l_sum = 0.0;
    if (vp < each) {
        for (var c0 = vp; c0 < pages; c0 += PA_STEP * each) {
            var ml: array<vec2<f32>, PA_STEP>;
            var o: array<vec4<f32>, PA_STEP>;
            for (var s = 0u; s < PA_STEP; s++) {
                let c = c0 + s * each;
                if (c < pages) {
                    ml[s] = pa_ml[first + c];
                    o[s] = pa_part[(first + c) * PA_D4 + vd];
                }
            }
            for (var s = 0u; s < PA_STEP; s++) {
                if (c0 + s * each < pages) {
                    let w = exp(ml[s].x - top);
                    l_sum += w * ml[s].y;
                    acc += w * o[s];
                }
            }
        }
    }
    pa_tile[lid] = acc;
    pa_red[lid] = l_sum;
    workgroupBarrier();
    if (lid < PA_D4) {
        var total = vec4<f32>(0.0);
        var l_total = 0.0;
        for (var r = 0u; r < each; r++) {
            total += pa_tile[r * PA_D4 + lid];
            l_total += pa_red[r * PA_D4 + lid];
        }
        pa_out[(row * heads + wg.x) * PA_D4 + lid] = total / l_total;
    }
}
