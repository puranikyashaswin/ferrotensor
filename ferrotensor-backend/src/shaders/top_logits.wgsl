// ============================================================================
// THE BEST LOGITS OF EVERY ROW
// ============================================================================
// top_logits: one workgroup a row. It finds the row's largest value, counts the
// values in bins by their distance to it, takes as many bins from the top as hold
// the number of values asked for, and writes out every value of those bins with
// its index, in no order. So the host samples a token from a few hundred values
// where a row has 200,000. It also adds up exp((x - max) / temperature) over the
// whole row, the sum that turns a value into its probability.
//
// A thread takes every 256th value of the row, eight at a time, so that the
// threads side by side read runs of memory and wait for them once.

const TL_THREADS: u32 = 256u;
const TL_BINS: u32 = 1024u;
const TL_RANGE: f32 = 32.0; // the distance to the maximum that the bins cover
const TL_ENTRIES: u32 = %TL_ENTRIES%u; // most values written for a row
const TL_ROW: u32 = 2u + 2u * TL_ENTRIES; // words a row writes
const TL_LOADS: u32 = 8u;
const TL_NEG: f32 = -3.0e38;

@group(0) @binding(0) var<storage, read> tl_in: array<f32>; // [rows, size]
@group(0) @binding(1) var<storage, read> tl_ask: array<vec2<u32>>; // for every row [values asked for, bits of 1 / temperature]
@group(0) @binding(2) var<storage, read_write> tl_out: array<u32>; // for every row [values found, bits of the sum, then (index, bits of the value) TL_ENTRIES times]
@group(0) @binding(3) var<uniform> tl_params: vec4<u32>; // size, rows, bits of the softcap (0 for none), 0

var<workgroup> tl_red: array<f32, TL_THREADS>;
var<workgroup> tl_bins: array<atomic<u32>, TL_BINS>;
var<workgroup> tl_found: atomic<u32>;
var<workgroup> tl_last: u32;

fn tl_value(i: u32) -> f32 {
    let x = tl_in[i];
    let cap = bitcast<f32>(tl_params.z);
    if (cap == 0.0) { return x; }
    return cap * tanh(x / cap);
}

// The bin of a value `below` under the maximum; a NaN has none.
fn tl_bin(below: f32) -> u32 {
    if (below >= 0.0 && below < TL_RANGE) {
        return min(u32(below * (f32(TL_BINS) / TL_RANGE)), TL_BINS - 1u);
    }
    return TL_BINS;
}

// The sum of the threads' values, or their maximum.
fn tl_reduce(lid: u32, v: f32, largest: bool) -> f32 {
    tl_red[lid] = v;
    workgroupBarrier();
    if (lid < 16u) {
        var part = select(0.0, TL_NEG, largest);
        for (var i = 0u; i < 16u; i++) {
            let one = tl_red[i * 16u + lid];
            part = select(part + one, max(part, one), largest);
        }
        tl_red[lid] = part;
    }
    workgroupBarrier();
    var all = select(0.0, TL_NEG, largest);
    for (var i = 0u; i < 16u; i++) {
        let one = tl_red[i];
        all = select(all + one, max(all, one), largest);
    }
    // The next call writes what the threads read here.
    workgroupBarrier();
    return all;
}

@compute @workgroup_size(256)
fn top_logits(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let row = wg.x + wg.y * nwg.x;
    if (row >= tl_params.y) { return; } // uniform: the whole workgroup exits
    let size = tl_params.x;
    let first = row * size;
    let wanted = tl_ask[row].x;
    let inverse = bitcast<f32>(tl_ask[row].y);
    for (var i = lid; i < TL_BINS; i += TL_THREADS) { atomicStore(&tl_bins[i], 0u); }
    if (lid == 0u) { atomicStore(&tl_found, 0u); }

    var most = TL_NEG;
    for (var i = lid; i < size; i += TL_LOADS * TL_THREADS) {
        var x: array<f32, TL_LOADS>;
        for (var s = 0u; s < TL_LOADS; s++) {
            x[s] = TL_NEG;
            if (i + s * TL_THREADS < size) { x[s] = tl_value(first + i + s * TL_THREADS); }
        }
        for (var s = 0u; s < TL_LOADS; s++) {
            if (x[s] > most) { most = x[s]; }
        }
    }
    let top = tl_reduce(lid, most, true);

    var sum = 0.0;
    for (var i = lid; i < size; i += TL_LOADS * TL_THREADS) {
        var x: array<f32, TL_LOADS>;
        for (var s = 0u; s < TL_LOADS; s++) {
            x[s] = TL_NEG;
            if (i + s * TL_THREADS < size) { x[s] = tl_value(first + i + s * TL_THREADS); }
        }
        for (var s = 0u; s < TL_LOADS; s++) {
            let below = top - x[s];
            let bin = tl_bin(below);
            if (bin < TL_BINS) { atomicAdd(&tl_bins[bin], 1u); }
            if (below >= 0.0) { sum += exp(-below * inverse); }
        }
    }
    let total = tl_reduce(lid, sum, false);

    // The last bin that is taken.
    if (lid == 0u) {
        var held = 0u;
        var last = TL_BINS - 1u;
        for (var b = 0u; b < TL_BINS; b++) {
            held += atomicLoad(&tl_bins[b]);
            if (held >= wanted) {
                last = b;
                break;
            }
        }
        tl_last = last;
    }
    workgroupBarrier();

    let last = tl_last;
    let at = row * TL_ROW;
    for (var i = lid; i < size; i += TL_LOADS * TL_THREADS) {
        var x: array<f32, TL_LOADS>;
        for (var s = 0u; s < TL_LOADS; s++) {
            x[s] = TL_NEG;
            if (i + s * TL_THREADS < size) { x[s] = tl_value(first + i + s * TL_THREADS); }
        }
        for (var s = 0u; s < TL_LOADS; s++) {
            if (tl_bin(top - x[s]) <= last) {
                let slot = atomicAdd(&tl_found, 1u);
                if (slot < TL_ENTRIES) {
                    tl_out[at + 2u + 2u * slot] = i + s * TL_THREADS;
                    tl_out[at + 3u + 2u * slot] = bitcast<u32>(x[s]);
                }
            }
        }
    }
    workgroupBarrier();
    if (lid == 0u) {
        tl_out[at] = atomicLoad(&tl_found);
        tl_out[at + 1u] = bitcast<u32>(total);
    }
}

// ============================================================================
// GREEDY PICK FROM TOP_LOGITS OUTPUT ON THE DEVICE
// ============================================================================
// top_logits writes up to TL_ENTRIES unsorted (id, value) pairs per row.
// top_logits_pick reduces them on the device to the greedy winner per row
// (largest f32 value, ties broken toward the larger token id, matching
// TopRow::parse) so chained draft steps feed ids directly into embedding
// lookup without waiting for the host.

@group(0) @binding(0) var<storage, read> tlp_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> tlp_ids: array<u32>;
@group(0) @binding(2) var<uniform> tlp_params: vec4<u32>; // rows, 0, 0, 0

var<workgroup> tlp_key: array<u32, 64>;
var<workgroup> tlp_id: array<u32, 64>;

fn tl_order_key(bits: u32) -> u32 {
    return select(~bits, bits ^ 0x80000000u, (bits & 0x80000000u) == 0u);
}

@compute @workgroup_size(64)
fn top_logits_pick(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let row = wg.x + wg.y * nwg.x;
    if (row >= tlp_params.x) { return; }
    let at = row * TL_ROW;
    let count = min(tlp_in[at], TL_ENTRIES);
    var best_key = 0u;
    var best_id = 0u;
    var has = false;
    for (var s = lid; s < count; s += 64u) {
        let id = tlp_in[at + 2u + 2u * s];
        let key = tl_order_key(tlp_in[at + 3u + 2u * s]);
        if (!has || key > best_key || (key == best_key && id > best_id)) {
            best_key = key;
            best_id = id;
            has = true;
        }
    }
    tlp_key[lid] = best_key;
    tlp_id[lid] = select(0xffffffffu, best_id, has);
    workgroupBarrier();
    for (var step = 32u; step > 0u; step >>= 1u) {
        if (lid < step) {
            let a_has = tlp_id[lid] != 0xffffffffu;
            let b_has = tlp_id[lid + step] != 0xffffffffu;
            let b_wins = b_has && (!a_has || tlp_key[lid + step] > tlp_key[lid]
                || (tlp_key[lid + step] == tlp_key[lid] && tlp_id[lid + step] > tlp_id[lid]));
            if (b_wins) {
                tlp_key[lid] = tlp_key[lid + step];
                tlp_id[lid] = tlp_id[lid + step];
            }
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        tlp_ids[row] = select(0u, tlp_id[0], tlp_id[0] != 0xffffffffu);
    }
}
