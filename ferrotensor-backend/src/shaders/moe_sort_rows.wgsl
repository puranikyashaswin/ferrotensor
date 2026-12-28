// ============================================================================
// WHICH EXPERTS THE ROWS OF A STEP GO THROUGH, WITHOUT THE HOST
// ============================================================================
// For a layer whose experts are all in slots, expert e in slot e. Two kernels make
// the table that the rows kernels of moe_experts.wgsl read, from the router logits
// of all rows, so that no layer waits for the host.
//
// A model with a shared expert has it in the slot after the others. The router then
// gives one more logit, the gate of that expert, and every row has one more pick:
// that slot, with the sigmoid of the gate as its weight.

// The most experts that are ranked, one per thread, and the most picks of a row
// among them.
const MS_EXPERTS: u32 = 256u;
const MS_TOP_K: u32 = 16u;
// Rows of a tile (MO_R in moe_experts.wgsl).
const MS_TILE: u32 = 4u;

// --- 1. The picks of a row ---
// The top_k largest logits, the lower expert first among equal ones, with the
// softmax over them.
@group(0) @binding(0) var<storage, read> mp_logits: array<f32>; // [rows, experts + shared]
@group(0) @binding(1) var<storage, read_write> mp_picks: array<u32>; // [rows, top_k + shared, 2]: the slot, the bits of the weight
@group(0) @binding(2) var<uniform> mp_params: vec4<u32>; // experts, top_k, 1 with a shared expert, first row

var<workgroup> mp_all: array<f32, MS_EXPERTS>;
var<workgroup> mp_best: array<f32, MS_TOP_K>;

@compute @workgroup_size(256)
fn moe_pick_rows(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let experts = mp_params.x;
    let top_k = mp_params.y;
    let at = (mp_params.w + wg.x) * (experts + mp_params.z);
    let first = wg.x * (top_k + mp_params.z) * 2u;
    var mine = 0.0;
    if (lid < experts) { mine = mp_logits[at + lid]; }
    mp_all[lid] = mine;
    workgroupBarrier();
    if (lid < experts) {
        var rank = 0u;
        for (var e = 0u; e < experts; e++) {
            let other = mp_all[e];
            if (other > mine || (other == mine && e < lid)) { rank++; }
        }
        if (rank < top_k) {
            mp_best[rank] = mine;
            mp_picks[first + 2u * rank] = lid;
        }
    }
    workgroupBarrier();
    if (lid < top_k) {
        var sum = 0.0;
        for (var j = 0u; j < top_k; j++) { sum += exp(mp_best[j] - mp_best[0]); }
        mp_picks[first + 2u * lid + 1u] = bitcast<u32>(exp(mp_best[lid] - mp_best[0]) / sum);
    }
    if (lid == 0u && mp_params.z == 1u) {
        let gate = clamp(mp_logits[at + experts], -40.0, 40.0);
        mp_picks[first + 2u * top_k] = experts;
        mp_picks[first + 2u * top_k + 1u] = bitcast<u32>(1.0 / (1.0 + exp(-gate)));
    }
}

// --- 2. The table ---
// The entries (row, pick) sorted by slot and cut into tiles. How many tiles there
// are is not known to the host, so it asks for as many as there can be: the rows
// kernels return at once for one without entries.
@group(0) @binding(0) var<storage, read> mq_picks: array<u32>;
@group(0) @binding(1) var<storage, read_write> mq_tab: array<u32>; // the table of a RowBatch, see moe_experts.wgsl
@group(0) @binding(2) var<storage, read_write> mq_weights: array<u32>; // the weight of each entry
@group(0) @binding(3) var<uniform> mq_params: array<vec4<u32>, 2>; // [rows, picks of a row, slots, tiles], [first row, word of the entry rows, of the row offsets, of the row entries]

var<workgroup> mq_count: array<atomic<u32>, 512>;
// Where the entries and the tiles of a slot start.
var<workgroup> mq_first: array<vec2<u32>, 512>;
var<workgroup> mq_used: u32;

@compute @workgroup_size(256)
fn moe_sort_rows(@builtin(local_invocation_index) lid: u32) {
    let rows = mq_params[0].x;
    let each = mq_params[0].y;
    let slots = mq_params[0].z;
    let entries = rows * each;
    // The kernel sets the counts to 0 itself, because the zeroing that wgpu adds can
    // be left out (FERROTENSOR_SHADER_CHECKS=nozeroinit).
    for (var s = lid; s < 512u; s += 256u) { atomicStore(&mq_count[s], 0u); }
    workgroupBarrier();
    for (var i = lid; i < entries; i += 256u) { atomicAdd(&mq_count[mq_picks[2u * i]], 1u); }
    workgroupBarrier();
    if (lid == 0u) {
        var entry = 0u;
        var tile = 0u;
        for (var s = 0u; s < slots; s++) {
            mq_first[s] = vec2<u32>(entry, tile);
            let n = atomicLoad(&mq_count[s]);
            entry += n;
            tile += (n + MS_TILE - 1u) / MS_TILE;
        }
        mq_used = tile;
    }
    workgroupBarrier();
    for (var s = lid; s < slots; s += 256u) {
        let n = atomicLoad(&mq_count[s]);
        let first = mq_first[s];
        for (var t = 0u; t * MS_TILE < n; t++) {
            let at = 3u * (first.y + t);
            mq_tab[at] = s;
            mq_tab[at + 1u] = first.x + t * MS_TILE;
            mq_tab[at + 2u] = min(MS_TILE, n - t * MS_TILE);
        }
        // From here on it counts the entries that have their place.
        atomicStore(&mq_count[s], 0u);
    }
    for (var t = lid; t < mq_params[0].w; t += 256u) {
        if (t >= mq_used) { mq_tab[3u * t + 2u] = 0u; }
    }
    workgroupBarrier();
    for (var i = lid; i < entries; i += 256u) {
        let slot = mq_picks[2u * i];
        let entry = mq_first[slot].x + atomicAdd(&mq_count[slot], 1u);
        mq_tab[mq_params[1].y + entry] = mq_params[1].x + i / each;
        mq_weights[entry] = mq_picks[2u * i + 1u];
        mq_tab[mq_params[1].w + i] = entry;
    }
    for (var r = lid; r <= rows; r += 256u) {
        mq_tab[mq_params[1].z + r] = mq_params[1].w + r * each;
    }
}
