// ============================================================================
// RESIDENT ROUTING OF ONE TOKEN
// ============================================================================
// Picks the top_k best experts of a token and looks up the slot of each, so
// that a layer runs without a readback of its router logits. One workgroup;
// thread e stands for expert e.
//
// Inputs: the router logits of the token, and the slot table of the layer
// (the slot that holds each expert, or RR_NONE). Outputs:
//   rr_ids  [2 * top_k]  the slot of each picked expert, the best first and
//                        RR_NONE for one without a slot, then the row numbers
//                        0 .. top_k (the layout moe_gate_up reads; moe_down
//                        reads the first half)
//   rr_wt   [top_k]      the weights of the picked experts, f32 bits, 0 for
//                        one without a slot, or NaN (0x7fc00000) when the
//                        logits have no order
//   rr_log  [2 * top_k]  the picks as the router made them: expert and weight
//                        (f32 bits, the softmax over the top_k, or NaN when
//                        the logits have no order) in pairs, the best first
//
// The host routing (moe_route) and multi-row router (moe_sort_rows) rank the
// raw f32 logits (treating -0.0 and +0.0 as equal) with ties broken by lowest
// index, then compute softmax weights from the f32 differences to the largest
// logit. The ranks here compare the same monotonic raw-logit integer keys.
//
// The weights are computed in 64-bit fixed point and rounded once, as f64
// followed by a cast does, because a weight that is one bit off changes the
// output of the block: WGSL has no f64, its exp may be several units off, and
// the pairs of f32 that would stand in for f64 do not survive the fast math
// that Metal shaders are compiled with. A weight below the smallest normal
// f32 is written as 0.
//
// Nothing runs in place of an expert without a slot: the expert kernels skip
// its entry, and the others keep their weights. A NaN or +inf logit has no
// order, and with every logit at -inf there is nothing to pick: the log then
// names the expert RR_NONE (which the host reports as an error) and both
// rr_wt and the logged weight are written as NaN (0x7fc00000).

const RR_NONE: u32 = 0xffffffffu;
const RR_INF: u32 = 0x7f800000u;
const RR_NAN: u32 = 0x7fc00000u;
// The most experts a token runs.
const RR_MAX_K: u32 = 16u;

struct RrParams {
    experts: u32,
    top_k: u32,
    // Where the token's logits start in rr_logits, the layer's slots in
    // rr_table and the layer's entry in rr_log, in words.
    logit_off: u32,
    table_off: u32,
    log_off: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(0) var<uniform> rr_params: RrParams;

@group(0) @binding(1) var<storage, read> rr_logits: array<u32>;
@group(0) @binding(2) var<storage, read> rr_table: array<u32>;
@group(0) @binding(3) var<storage, read_write> rr_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> rr_wt: array<u32>;
@group(0) @binding(5) var<storage, read_write> rr_log: array<u32>;

// The kernel sets its workgroup memory to 0 first, so everything below is a
// maximum in which 0 stands for nothing. It does so itself, because the zeroing
// that wgpu adds can be left out (FERROTENSOR_SHADER_CHECKS=nozeroinit). First
// the largest logit (as rr_ordered), whether a logit is NaN or +inf and whether
// one is finite.
var<workgroup> rr_largest: atomic<u32>;
var<workgroup> rr_unordered: atomic<u32>;
var<workgroup> rr_finite: atomic<u32>;
// By rank: the ordered raw logit of the best remaining expert, 256 minus the
// expert that has it, its exponential (see rr_exp) and its slot.
var<workgroup> rr_best: array<atomic<u32>, RR_MAX_K>;
var<workgroup> rr_who: array<atomic<u32>, RR_MAX_K>;
var<workgroup> rr_pick_exp: array<vec3<u32>, RR_MAX_K>;
var<workgroup> rr_pick_slot: array<u32, RR_MAX_K>;

// A 64-bit number is vec2(low word, high word).

fn rr_mul32(a: u32, b: u32) -> vec2<u32> {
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

fn rr_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn rr_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

// Whether a >= b.
fn rr_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y > b.y || (a.y == b.y && a.x >= b.x);
}

// a << s for s in 0 .. 31.
fn rr_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return a; }
    return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
}

// a >> s for s above 0.
fn rr_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s >= 64u) { return vec2<u32>(0u, 0u); }
    if (s >= 32u) { return vec2<u32>(a.y >> (s - 32u), 0u); }
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

// One step of Horner's rule for exp(-r): c - r * acc, with r in units of
// 2^-64 and c and acc in units of 2^-63. The product of the low words is
// left out; it is below two units.
fn rr_step(c_lo: u32, c_hi: u32, r: vec2<u32>, acc: vec2<u32>) -> vec2<u32> {
    let a = rr_mul32(r.y, acc.x);
    let b = rr_mul32(r.x, acc.y);
    let carry = select(0u, 1u, a.x + b.x < a.x);
    let cross = rr_add(vec2<u32>(a.y, 0u), vec2<u32>(b.y, 0u));
    let product = rr_add(rr_mul32(r.y, acc.y), rr_add(cross, vec2<u32>(carry, 0u)));
    return rr_sub(vec2<u32>(c_lo, c_hi), product);
}

// exp(-x) for the f32 x >= 0 with the bits `key`, as vec3(m, n):
// m * 2^-63 * 2^-n with m a 64-bit number, 0 or in 0.49 * 2^63 ..= 2^63.
fn rr_exp(key: u32) -> vec3<u32> {
    // From 110 on the weight is below every f32.
    if (key >= 0x42dc0000u) { return vec3<u32>(0u, 0u, 0u); }
    // The fraction of x in units of 2^-64; its whole part is not needed.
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
    // x = n * ln 2 + r. n is rounded down with a margin, so r is in 0 .. 0.71.
    let n = u32(max(bitcast<f32>(key) * 1.442695 - 0.01, 0.0));
    let low = rr_add(rr_mul32(n, 0xd1cf79abu), vec2<u32>(rr_mul32(n, 0xc9e3b398u).y, 0u));
    let nln2 = rr_add(low, vec2<u32>(0u, n * 0xb17217f7u));
    let r = rr_sub(x, nln2);
    // The series to r^18 / 18!: 1 / k! in units of 2^-63, the last first.
    var m = rr_step(0x0000654bu, 0u, r, vec2<u32>(0x000005a1u, 0u));
    m = rr_step(0x0006b9fdu, 0u, r, m);
    m = rr_step(0x006b9fd0u, 0u, r, m);
    m = rr_step(0x064e5d2au, 0u, r, m);
    m = rr_step(0x5849184fu, 0u, r, m);
    m = rr_step(0x7bb63bfeu, 0x00000004u, r, m);
    m = rr_step(0xcc8acfebu, 0x00000035u, r, m);
    m = rr_step(0xc9f6ef14u, 0x0000024fu, r, m);
    m = rr_step(0xe3a556c7u, 0x0000171du, r, m);
    m = rr_step(0x00d00d01u, 0x0000d00du, r, m);
    m = rr_step(0x06806807u, 0x00068068u, r, m);
    m = rr_step(0x2d82d82eu, 0x002d82d8u, r, m);
    m = rr_step(0x11111111u, 0x01111111u, r, m);
    m = rr_step(0x55555555u, 0x05555555u, r, m);
    m = rr_step(0x55555555u, 0x15555555u, r, m);
    m = rr_step(0x00000000u, 0x40000000u, r, m);
    m = rr_step(0x00000000u, 0x80000000u, r, m);
    m = rr_step(0x00000000u, 0x80000000u, r, m);
    return vec3<u32>(m, n);
}

// An exponential in units of 2^-59, so that the sum of RR_MAX_K fits.
fn rr_term(e: vec3<u32>) -> vec2<u32> {
    return rr_shr(e.xy, 4u + e.z);
}

// The f32 bits of e / sum, rounded to nearest. The sum is at least 1.
fn rr_weight(e: vec3<u32>, sum: vec2<u32>) -> u32 {
    if (e.y == 0u) { return 0u; }
    // Both with the top bit set, so the quotient is in 0.5 .. 2.
    let up_e = countLeadingZeros(e.y);
    let up_s = countLeadingZeros(sum.y);
    let num = rr_shl(e.xy, up_e);
    let den = rr_shl(sum, up_s);
    var exponent = i32(up_s) - i32(up_e) - 4 - i32(e.z);
    var rem = num;
    if (rr_ge(num, den)) {
        rem = rr_sub(num, den);
    } else {
        // 2 * num - den, which fits although 2 * num may not.
        rem = rr_sub(rr_shl(num, 1u), den);
        exponent -= 1;
    }
    if (exponent < -126) { return 0u; }
    // The leading 1 is taken; the other 23 bits by long division.
    var bits = 0u;
    for (var i = 0u; i < 23u; i++) {
        let carry = (rem.y >> 31u) == 1u;
        rem = rr_shl(rem, 1u);
        bits <<= 1u;
        if (carry || rr_ge(rem, den)) {
            rem = rr_sub(rem, den);
            bits |= 1u;
        }
    }
    let half_up = (rem.y >> 31u) == 1u || rr_ge(rr_shl(rem, 1u), den);
    // A carry out of the mantissa raises the exponent, as it should.
    return (u32(exponent + 127) << 23u) + bits + select(0u, 1u, half_up);
}

// The bits of an f32 as a u32 above 0 with the order of the numbers, and back.
fn rr_ordered(bits: u32) -> u32 {
    return select(bits | 0x80000000u, ~bits, (bits >> 31u) == 1u);
}

fn rr_number(ordered: u32) -> f32 {
    return bitcast<f32>(select(~ordered, ordered & 0x7fffffffu, (ordered >> 31u) == 1u));
}

// The bits of largest - logit: larger for a worse expert.
fn rr_key(largest: u32, logit: u32) -> u32 {
    return bitcast<u32>(rr_number(largest) - bitcast<f32>(logit)) & 0x7fffffffu;
}

@compute @workgroup_size(256, 1, 1)
fn moe_route_resident(@builtin(local_invocation_index) lid: u32) {
    let p = rr_params;
    if (lid == 0u) {
        atomicStore(&rr_largest, 0u);
        atomicStore(&rr_unordered, 0u);
        atomicStore(&rr_finite, 0u);
    }
    if (lid < RR_MAX_K) {
        atomicStore(&rr_best[lid], 0u);
        atomicStore(&rr_who[lid], 0u);
        rr_pick_exp[lid] = vec3<u32>(0u, 0u, 0u);
        rr_pick_slot[lid] = 0u;
    }
    workgroupBarrier();

    let is_expert = lid < p.experts;
    var logit = 0u;
    var rank_ord = 0u;
    var slot = RR_NONE;
    if (is_expert) {
        logit = rr_logits[p.logit_off + lid];
        slot = rr_table[p.table_off + lid];
        let magnitude = logit & 0x7fffffffu;
        if (magnitude > RR_INF || logit == RR_INF) { atomicStore(&rr_unordered, 1u); }
        if (magnitude < RR_INF) { atomicStore(&rr_finite, 1u); }
        let norm_bits = select(logit, 0u, logit == 0x80000000u);
        rank_ord = rr_ordered(norm_bits);
        atomicMax(&rr_largest, rank_ord);
    }
    workgroupBarrier();

    // One round for each rank: the highest raw logit of the experts not taken
    // yet, then the lowest index that has it. A round costs a thread a few
    // operations; a rank counted by every thread costs it a loop over all
    // experts, and one workgroup has only one core of the GPU.
    let key = rr_key(atomicLoad(&rr_largest), logit);
    let tag = 256u - lid;
    var rank = RR_NONE;
    for (var r = 0u; r < p.top_k; r++) {
        let open = is_expert && rank == RR_NONE;
        if (open) { atomicMax(&rr_best[r], rank_ord); }
        workgroupBarrier();
        if (open && atomicLoad(&rr_best[r]) == rank_ord) { atomicMax(&rr_who[r], tag); }
        workgroupBarrier();
        if (open && atomicLoad(&rr_who[r]) == tag) { rank = r; }
    }
    if (rank != RR_NONE) {
        rr_pick_exp[rank] = rr_exp(key);
        rr_pick_slot[rank] = slot;
    }
    workgroupBarrier();

    if (lid < p.top_k) {
        var sum = vec2<u32>(0u, 0u);
        for (var j = 0u; j < p.top_k; j++) {
            sum = rr_add(sum, rr_term(rr_pick_exp[j]));
        }
        let weight = rr_weight(rr_pick_exp[lid], sum);

        let ordered = atomicLoad(&rr_unordered) == 0u && atomicLoad(&rr_finite) == 1u;
        let nan_bits = RR_NAN | (p.pad0 & 1u);
        let out_weight = select(nan_bits, weight, ordered);
        rr_log[p.log_off + 2u * lid] = select(RR_NONE, 256u - atomicLoad(&rr_who[lid]), ordered);
        rr_log[p.log_off + 2u * lid + 1u] = out_weight;

        let slot_of_pick = rr_pick_slot[lid];
        rr_ids[lid] = slot_of_pick;
        rr_ids[p.top_k + lid] = lid;
        rr_wt[lid] = select(nan_bits, select(0u, weight, slot_of_pick != RR_NONE), ordered);
    }
}
