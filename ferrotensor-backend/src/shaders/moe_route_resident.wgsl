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

// 64-bit fixed-point exponential and division come from moe_route_fp64.wgsl
// (shift = 4 -> units of 2^-59, so summing RR_MAX_K = 16 terms fits in 64 bits).
const RR_FP64_SHIFT: u32 = 4u;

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
        rr_pick_exp[rank] = fp64_exp(key);
        rr_pick_slot[rank] = slot;
    }
    workgroupBarrier();

    if (lid < p.top_k) {
        var sum = vec2<u32>(0u, 0u);
        for (var j = 0u; j < p.top_k; j++) {
            sum = fp64_add(sum, fp64_term(rr_pick_exp[j], RR_FP64_SHIFT));
        }
        let weight = fp64_weight(rr_pick_exp[lid], sum, RR_FP64_SHIFT);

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
