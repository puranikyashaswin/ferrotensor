// ============================================================================
// WHICH EXPERTS THE ROWS OF A STEP GO THROUGH, WITHOUT THE HOST
// ============================================================================
// For a layer whose experts are all in slots, expert e in slot e. Two kernels make
// the table that the rows kernels of moe_experts.wgsl read, from the router logits
// of all rows, so that no layer waits for the host; a third writes the slots and
// weights of a single row directly for the one-row expert kernels.
//
// A model with its shared expert in the same slot pool has it in the slot after
// the routed ones (bit 0 of mp_params.z): the router then gives one more logit,
// the gate of that expert, and every row has one more pick with the sigmoid of
// the gate as its weight. Bit 1 of mp_params.z selects unnormalised top-k
// probabilities (dividing by the softmax sum over all experts rather than over
// the picked top_k).
//
// Experts are ranked directly on their raw IEEE-754 monotonic logit order (ties
// go to the lower expert index, -0.0 and +0.0 tie), while the exponentials and
// quotient run in 64-bit fixed point from `largest - mine` so that every backend
// matches f64 host routing within a single f32 rounding unit.

// The most experts that are ranked, one per thread, and the most picks of a row
// among them.
const MS_EXPERTS: u32 = 256u;
const MS_TOP_K: u32 = 16u;
// Rows of a tile (MO_R in moe_experts.wgsl).
const MS_TILE: u32 = 4u;
const MS_INF: u32 = 0x7f800000u;
const MS_NAN: u32 = 0x7fc00000u;

// --- 64-bit fixed-point exponential and division (vec2(low word, high word)) ---

fn ms_mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let mid = a1 * b0 + (p00 >> 16u);
    let mid2 = a0 * b1 + (mid & 0xffffu);
    return vec2<u32>(
        (mid2 << 16u) | (p00 & 0xffffu), a1 * b1 + (mid >> 16u) + (mid2 >> 16u));
}

fn ms_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn ms_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

fn ms_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y > b.y || (a.y == b.y && a.x >= b.x);
}

fn ms_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return a; }
    return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
}

fn ms_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return a; }
    if (s >= 64u) { return vec2<u32>(0u, 0u); }
    if (s >= 32u) { return vec2<u32>(a.y >> (s - 32u), 0u); }
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

// One step of Horner's rule for exp(-r): c - r * acc, with r in units of
// 2^-64 and c and acc in units of 2^-63.
fn ms_step(c_lo: u32, c_hi: u32, r: vec2<u32>, acc: vec2<u32>) -> vec2<u32> {
    let a = ms_mul32(r.y, acc.x);
    let b = ms_mul32(r.x, acc.y);
    let carry = select(0u, 1u, a.x + b.x < a.x);
    let cross = ms_add(vec2<u32>(a.y, 0u), vec2<u32>(b.y, 0u));
    let product = ms_add(ms_mul32(r.y, acc.y), ms_add(cross, vec2<u32>(carry, 0u)));
    return ms_sub(vec2<u32>(c_lo, c_hi), product);
}

// exp(-x) for the f32 x >= 0 with bits `key`, as vec3(m_lo, m_hi, n):
// m * 2^-63 * 2^-n.
fn ms_exp(key: u32) -> vec3<u32> {
    if (key >= 0x42dc0000u) { return vec3<u32>(0u, 0u, 0u); }
    let exponent = key >> 23u;
    let mantissa = select((key & 0x7fffffu) | 0x800000u, 0u, exponent == 0u);
    var x = vec2<u32>(0u, 0u);
    if (exponent >= 118u) {
        x.y = mantissa << (exponent - 118u);
    } else if (exponent > 86u) {
        let s = exponent - 86u;
        x = vec2<u32>(mantissa << s, mantissa >> (32u - s));
    } else {
        x.x = mantissa >> min(86u - exponent, 31u);
    }
    let n = u32(max(bitcast<f32>(key) * 1.442695 - 0.01, 0.0));
    let low = ms_add(ms_mul32(n, 0xd1cf79abu), vec2<u32>(ms_mul32(n, 0xc9e3b398u).y, 0u));
    let nln2 = ms_add(low, vec2<u32>(0u, n * 0xb17217f7u));
    let r = ms_sub(x, nln2);
    var m = ms_step(0x0000654bu, 0u, r, vec2<u32>(0x000005a1u, 0u));
    m = ms_step(0x0006b9fdu, 0u, r, m);
    m = ms_step(0x006b9fd0u, 0u, r, m);
    m = ms_step(0x064e5d2au, 0u, r, m);
    m = ms_step(0x5849184fu, 0u, r, m);
    m = ms_step(0x7bb63bfeu, 0x00000004u, r, m);
    m = ms_step(0xcc8acfebu, 0x00000035u, r, m);
    m = ms_step(0xc9f6ef14u, 0u + 0x0000024fu, r, m);
    m = ms_step(0xe3a556c7u, 0x0000171du, r, m);
    m = ms_step(0x00d00d01u, 0x0000d00du, r, m);
    m = ms_step(0x06806807u, 0x00068068u, r, m);
    m = ms_step(0x2d82d82eu, 0x002d82d8u, r, m);
    m = ms_step(0x11111111u, 0x01111111u, r, m);
    m = ms_step(0x55555555u, 0x05555555u, r, m);
    m = ms_step(0x55555555u, 0x15555555u, r, m);
    m = ms_step(0x00000000u, 0x40000000u, r, m);
    m = ms_step(0x00000000u, 0x80000000u, r, m);
    m = ms_step(0x00000000u, 0x80000000u, r, m);
    return vec3<u32>(m, n);
}

// An exponential in units of 2^-54, so that summing up to MS_EXPERTS = 256
// terms (up to 256 * 2^54 = 2^62) fits in 64 bits without overflow.
fn ms_term(e: vec3<u32>) -> vec2<u32> {
    return ms_shr(e.xy, 9u + e.z);
}

// The f32 bits of e / sum, rounded to nearest, with `sum` in units of 2^-54.
fn ms_weight(e: vec3<u32>, sum: vec2<u32>) -> u32 {
    if (e.y == 0u || sum.y == 0u) { return 0u; }
    let up_e = countLeadingZeros(e.y);
    let up_s = countLeadingZeros(sum.y);
    let num = ms_shl(e.xy, up_e);
    let den = ms_shl(sum, up_s);
    var exponent = i32(up_s) - i32(up_e) - 9 - i32(e.z);
    var rem = num;
    if (ms_ge(num, den)) {
        rem = ms_sub(num, den);
    } else {
        rem = ms_sub(ms_shl(num, 1u), den);
        exponent -= 1;
    }
    if (exponent < -126) { return 0u; }
    var bits = 0u;
    for (var i = 0u; i < 23u; i++) {
        let carry = (rem.y >> 31u) == 1u;
        rem = ms_shl(rem, 1u);
        bits <<= 1u;
        if (carry || ms_ge(rem, den)) {
            rem = ms_sub(rem, den);
            bits |= 1u;
        }
    }
    let half_up = (rem.y >> 31u) == 1u || ms_ge(ms_shl(rem, 1u), den);
    return (u32(exponent + 127) << 23u) + bits + select(0u, 1u, half_up);
}

// Monotone unsigned order over f32 bit patterns (above 0 for every valid f32).
fn ms_ordered(bits: u32) -> u32 {
    return select(bits | 0x80000000u, ~bits, (bits >> 31u) == 1u);
}

fn ms_number_bits(ordered: u32) -> u32 {
    return select(~ordered, ordered & 0x7fffffffu, (ordered >> 31u) == 1u);
}

// --- 1. The picks of a row ---
@group(0) @binding(0) var<storage, read> mp_logits: array<f32>; // [rows, experts + shared]
@group(0) @binding(1) var<storage, read_write> mp_picks: array<u32>; // [rows, top_k + shared, 2] or [2 * top_k] for one row
@group(0) @binding(2) var<uniform> mp_params: vec4<u32>; // experts, top_k, flags (bit 0: shared, bit 1: !norm_topk_prob), first row
@group(0) @binding(4) var<storage, read_write> mp_weights: array<u32>; // [top_k] for moe_pick_one

var<workgroup> mp_ord: array<u32, MS_EXPERTS>;
var<workgroup> mp_rank: array<u32, MS_EXPERTS>;
var<workgroup> mp_sum: array<vec2<u32>, MS_EXPERTS>;
var<workgroup> mp_best_exp: array<vec3<u32>, MS_TOP_K>;
var<workgroup> mp_best_id: array<u32, MS_TOP_K>;

// Ranks `mp_logits` for row `mp_params.w + row` into `mp_best_id[0..top_k]` and
// returns the f32 bits of the weight of pick `lid` (0 for `lid >= top_k`).
// Explicitly initializes every workgroup slot it reads (nozeroinit safe).
fn ms_pick_core(lid: u32, row: u32) -> u32 {
    let experts = mp_params.x;
    let top_k = mp_params.y;
    let has_shared = mp_params.z & 1u;
    let norm_topk = (mp_params.z & 2u) == 0u;
    let at = (mp_params.w + row) * (experts + has_shared);

    var logit_bits = 0u;
    var ordered = 0u;
    var rank_ord = 0u;
    if (lid < experts) {
        let raw_bits = bitcast<u32>(mp_logits[at + lid]);
        let is_nan = (raw_bits & 0x7fffffffu) > MS_INF;
        logit_bits = select(raw_bits, MS_NAN, is_nan);
        ordered = ms_ordered(logit_bits);
        let norm_bits = select(logit_bits, 0u, logit_bits == 0x80000000u);
        rank_ord = ms_ordered(norm_bits);
    }
    mp_ord[lid] = ordered;
    if (lid < MS_TOP_K) {
        mp_best_exp[lid] = vec3<u32>(0u, 0u, 0u);
        mp_best_id[lid] = 0u;
    }
    workgroupBarrier();

    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            mp_ord[lid] = max(mp_ord[lid], mp_ord[lid + s]);
        }
        workgroupBarrier();
    }
    let top_bits = ms_number_bits(mp_ord[0]);
    let bad_row = (top_bits & 0x7fffffffu) >= MS_INF;
    let largest = bitcast<f32>(top_bits);

    var my_key = 0xffffffffu;
    var my_rank = 0u;
    var my_exp = vec3<u32>(0u, 0u, 0u);
    var my_term = vec2<u32>(0u, 0u);
    if (lid < experts && !bad_row) {
        my_rank = rank_ord;
        let mine = bitcast<f32>(logit_bits);
        my_key = select(bitcast<u32>(largest - mine) & 0x7fffffffu, 0u, mine == largest);
        if (!norm_topk) {
            my_exp = ms_exp(my_key);
            my_term = ms_term(my_exp);
        }
    }
    mp_rank[lid] = my_rank;
    mp_sum[lid] = my_term;
    workgroupBarrier();

    if (lid < experts) {
        var rank = 0u;
        for (var e = 0u; e < experts; e++) {
            let other = mp_rank[e];
            if (other > my_rank || (other == my_rank && e < lid)) { rank++; }
        }
        if (rank < top_k) {
            if (norm_topk && !bad_row) {
                mp_best_exp[rank] = ms_exp(my_key);
            } else {
                mp_best_exp[rank] = my_exp;
            }
            mp_best_id[rank] = lid;
        }
    }
    workgroupBarrier();

    if (!norm_topk) {
        for (var s = 128u; s > 0u; s >>= 1u) {
            if (lid < s) {
                mp_sum[lid] = ms_add(mp_sum[lid], mp_sum[lid + s]);
            }
            workgroupBarrier();
        }
    }

    if (lid < top_k) {
        if (bad_row) {
            return MS_NAN;
        }
        var denom = mp_sum[0];
        if (norm_topk) {
            denom = vec2<u32>(0u, 0u);
            for (var j = 0u; j < top_k; j++) {
                denom = ms_add(denom, ms_term(mp_best_exp[j]));
            }
        }
        return ms_weight(mp_best_exp[lid], denom);
    }
    return 0u;
}

@compute @workgroup_size(256)
fn moe_pick_rows(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let experts = mp_params.x;
    let top_k = mp_params.y;
    let has_shared = mp_params.z & 1u;
    let weight = ms_pick_core(lid, wg.x);
    let first = wg.x * (top_k + has_shared) * 2u;
    if (lid < top_k) {
        mp_picks[first + 2u * lid] = mp_best_id[lid];
        mp_picks[first + 2u * lid + 1u] = weight;
    }
    if (lid == 0u && has_shared == 1u) {
        let at = (mp_params.w + wg.x) * (experts + has_shared);
        let raw_gate = mp_logits[at + experts];
        let gate_bits = bitcast<u32>(raw_gate);
        let gate = clamp(raw_gate, -40.0, 40.0);
        mp_picks[first + 2u * top_k] = experts;
        mp_picks[first + 2u * top_k + 1u] = select(
            bitcast<u32>(1.0 / (1.0 + exp(-gate))),
            MS_NAN,
            (gate_bits & 0x7fffffffu) > MS_INF
        );
    }
}

@compute @workgroup_size(256)
fn moe_pick_one(@builtin(local_invocation_index) lid: u32) {
    let top_k = mp_params.y;
    let weight = ms_pick_core(lid, 0u);
    if (lid < top_k) {
        mp_picks[lid] = mp_best_id[lid];
        mp_picks[top_k + lid] = lid;
        mp_weights[lid] = weight;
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

fn ms_sort_core(lid: u32, tile_rows: u32) {
    let rows = mq_params[0].x;
    let each = mq_params[0].y;
    let slots = mq_params[0].z;
    let entries = rows * each;
    // The kernel initializes its workgroup memory itself, because the zeroing
    // that wgpu adds can be left out (FERROTENSOR_SHADER_CHECKS=nozeroinit).
    for (var s = lid; s < 512u; s += 256u) {
        atomicStore(&mq_count[s], 0u);
        mq_first[s] = vec2<u32>(0u, 0u);
    }
    if (lid == 0u) {
        mq_used = 0u;
    }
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
            tile += (n + tile_rows - 1u) / tile_rows;
        }
        mq_used = tile;
    }
    workgroupBarrier();
    for (var s = lid; s < slots; s += 256u) {
        let n = atomicLoad(&mq_count[s]);
        let first = mq_first[s];
        for (var t = 0u; t * tile_rows < n; t++) {
            let at = 3u * (first.y + t);
            mq_tab[at] = s;
            mq_tab[at + 1u] = first.x + t * tile_rows;
            mq_tab[at + 2u] = min(tile_rows, n - t * tile_rows);
        }
        // From here on it counts the entries that have their place.
        atomicStore(&mq_count[s], 0u);
    }
    for (var t = lid; t < mq_params[0].w; t += 256u) {
        if (t >= mq_used) {
            let at = 3u * t;
            mq_tab[at] = 0u;
            mq_tab[at + 1u] = 0u;
            mq_tab[at + 2u] = 0u;
        }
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

@compute @workgroup_size(256)
fn moe_sort_rows(@builtin(local_invocation_index) lid: u32) {
    ms_sort_core(lid, MS_TILE);
}

@compute @workgroup_size(256)
fn moe_sort_rows_16(@builtin(local_invocation_index) lid: u32) {
    ms_sort_core(lid, 16u);
}
