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
const TL_RANGE: f32 = 32.0; // bins 0..TL_BINS-2 cover [0, TL_RANGE); bin TL_BINS-1 catches all smaller non-NaN values
const TL_ENTRIES: u32 = %TL_ENTRIES%u; // most values written for a row
const TL_ROW: u32 = 2u + 2u * TL_ENTRIES; // words a row writes
const TL_LOADS: u32 = 8u;
const TL_NEG_INF_BITS: u32 = 0xff800000u;
const TL_INF_BITS: u32 = 0x7f800000u;

@group(0) @binding(0) var<storage, read> tl_in: array<f32>; // [rows, size]
@group(0) @binding(1) var<storage, read> tl_ask: array<vec2<u32>>; // for every row [values asked for, bits of temperature]
@group(0) @binding(2) var<storage, read_write> tl_out: array<u32>; // for every row [values found, bits of the sum, then (index, bits of the value) TL_ENTRIES times]
@group(0) @binding(3) var<uniform> tl_params: vec4<u32>; // size, rows, bits of the softcap (0 for none), 0

var<workgroup> tl_red: array<f32, TL_THREADS>;
var<workgroup> tl_bins: array<atomic<u32>, TL_BINS>;
var<workgroup> tl_found: atomic<u32>;
var<workgroup> tl_last: u32;

fn tl_is_nan(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) > TL_INF_BITS;
}

fn tl_is_pos_inf(x: f32) -> bool {
    return bitcast<u32>(x) == TL_INF_BITS;
}

fn tl_is_neg_inf(x: f32) -> bool {
    return bitcast<u32>(x) == TL_NEG_INF_BITS;
}

// Inspect the raw logit before applying softcap so masked `-inf` tokens are
// never turned into `-cap` and `+inf` overflows are never capped into `+cap`.
fn tl_value(i: u32) -> f32 {
    let x = tl_in[i];
    if (tl_is_nan(x) || tl_is_neg_inf(x) || tl_is_pos_inf(x)) {
        return x;
    }
    let cap = bitcast<f32>(tl_params.z);
    if (cap == 0.0) { return x; }
    return cap * tanh(x / cap);
}

// The bin of an allowed finite value `x` relative to a finite `top`; NaN,
// masked `-inf`, and any row whose maximum is non-finite (`+inf`, `-inf`,
// `NaN`) return `TL_BINS` so `tl_found` stays 0 and the host falls back.
fn tl_bin(x: f32, top: f32) -> u32 {
    if (tl_is_nan(x) || tl_is_neg_inf(x) || tl_is_pos_inf(x)
        || tl_is_nan(top) || tl_is_neg_inf(top) || tl_is_pos_inf(top)) {
        return TL_BINS;
    }
    if (x == top) { return 0u; }
    let below = top - x;
    if (below >= 0.0 && below < TL_RANGE) {
        return min(u32(below * (f32(TL_BINS - 1u) / TL_RANGE)), TL_BINS - 2u);
    }
    return TL_BINS - 1u;
}

// The sum of the threads' values, or their maximum (ignoring -Inf sentinel).
fn tl_reduce(lid: u32, v: f32, largest: bool) -> f32 {
    let neg_inf = bitcast<f32>(TL_NEG_INF_BITS);
    tl_red[lid] = v;
    workgroupBarrier();
    if (lid < 16u) {
        var part = select(0.0, neg_inf, largest);
        for (var i = 0u; i < 16u; i++) {
            let one = tl_red[i * 16u + lid];
            part = select(part + one, max(part, one), largest);
        }
        tl_red[lid] = part;
    }
    workgroupBarrier();
    var all = select(0.0, neg_inf, largest);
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
    let temp = bitcast<f32>(tl_ask[row].y);
    let neg_inf = bitcast<f32>(TL_NEG_INF_BITS);
    for (var i = lid; i < TL_BINS; i += TL_THREADS) { atomicStore(&tl_bins[i], 0u); }
    if (lid == 0u) { atomicStore(&tl_found, 0u); }

    var most = neg_inf;
    for (var i = lid; i < size; i += TL_LOADS * TL_THREADS) {
        var x: array<f32, TL_LOADS>;
        for (var s = 0u; s < TL_LOADS; s++) {
            x[s] = neg_inf;
            if (i + s * TL_THREADS < size) { x[s] = tl_value(first + i + s * TL_THREADS); }
        }
        for (var s = 0u; s < TL_LOADS; s++) {
            if (!tl_is_nan(x[s]) && x[s] > most) { most = x[s]; }
        }
    }
    let top = tl_reduce(lid, most, true);

    var sum = 0.0;
    for (var i = lid; i < size; i += TL_LOADS * TL_THREADS) {
        var x: array<f32, TL_LOADS>;
        for (var s = 0u; s < TL_LOADS; s++) {
            x[s] = neg_inf;
            if (i + s * TL_THREADS < size) { x[s] = tl_value(first + i + s * TL_THREADS); }
        }
        for (var s = 0u; s < TL_LOADS; s++) {
            if (i + s * TL_THREADS < size) {
                let bin = tl_bin(x[s], top);
                if (bin < TL_BINS) {
                    atomicAdd(&tl_bins[bin], 1u);
                    let below = top - x[s];
                    if (x[s] == top || below == 0.0) {
                        sum += 1.0;
                    } else if (below > 0.0 && temp > 0.0) {
                        let scaled = below / temp;
                        if (scaled < 88.0) {
                            sum += exp(-scaled);
                        }
                    }
                }
            }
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
            x[s] = neg_inf;
            if (i + s * TL_THREADS < size) { x[s] = tl_value(first + i + s * TL_THREADS); }
        }
        for (var s = 0u; s < TL_LOADS; s++) {
            if (i + s * TL_THREADS < size && tl_bin(x[s], top) <= last) {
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
