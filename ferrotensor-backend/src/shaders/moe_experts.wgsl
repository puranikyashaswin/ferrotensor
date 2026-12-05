// ============================================================================
// MIXTURE-OF-EXPERTS FEED-FORWARD, ONE TOKEN, EXPERT WEIGHTS IN SLOTS
// ============================================================================
// The routed experts of Qwen4 (and the shared expert, which is one more
// expert with a scalar weight). The weights of an expert sit in one slot of a
// slot buffer, f16 pairs in u32 words, laid out as the model stores them once
// the gate and up projections are fused:
//   gate_up [2 * inter, hidden]   rows 0 .. inter are gate, inter .. 2 inter up
//   down    [hidden, inter]
// A slot is 3 * inter * hidden values. Which slot holds an expert is the
// caller's choice and is passed per token in mo_ids; a slot buffer may hold
// fewer experts than the model has, so a later step can stream experts from
// disk into the slots between tokens.
//
// moe_gate_up: act[j][i] = silu(gate_i . x) * (up_i . x) for each of the k
// experts j of the token. One workgroup is (8 rows i, expert j); 32 lanes
// share a row, read contiguous words and add their partial sums through
// workgroup memory.
//
// moe_down: out[r] (+)= sum_j w_j * (down_{slot j}[r] . act[j]). One
// workgroup is 8 output rows; each lane keeps one sum for all k experts, so
// the weighted sum needs no atomics. With `accumulate` the sum is added to
// what out already holds (the shared expert on top of the routed ones).
//
// moe_scalar_gate: w[0] = sigmoid(wg . x), the weight of the shared expert.
//
// hidden and inter are multiples of 4. All arithmetic is f32.

const MO_ROWS: u32 = 8u;
const MO_LANES: u32 = 32u;

struct MoParams {
    hidden: u32,
    inter: u32,
    // Experts of this call (k).
    experts: u32,
    // Where the token's x starts in mo_x, and where its output starts in
    // mo_out, in values.
    x_off: u32,
    out_off: u32,
    // 1: add to mo_out instead of replacing it.
    accumulate: u32,
    _pad0: u32,
    _pad1: u32,
};
@group(0) @binding(0) var<uniform> mo_params: MoParams;

@group(0) @binding(1) var<storage, read> mo_x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> mo_w: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> mo_ids: array<u32>;
@group(0) @binding(4) var<storage, read_write> mo_act_w: array<f32>;
@group(0) @binding(5) var<storage, read> mo_act_r: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> mo_wt: array<f32>;
@group(0) @binding(7) var<storage, read_write> mo_gate_out: array<f32>;
@group(0) @binding(8) var<storage, read> mo_sg: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> mo_out: array<f32>;

var<workgroup> mo_gred: array<f32, 256>;
var<workgroup> mo_ured: array<f32, 256>;

// Four f16 values at index `i` of the slot buffer, counted in groups of four.
fn mo_load(i: u32) -> vec4<f32> {
    let w = mo_w[i];
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}

// silu(g) = g / (1 + exp(-g)), with the exponent held to +-40.
fn mo_silu(g: f32) -> f32 {
    return g / (1.0 + exp(-clamp(g, -40.0, 40.0)));
}

@compute @workgroup_size(256, 1, 1)
fn moe_gate_up(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let h4 = p.hidden / 4u;
    let lane = lid % MO_LANES;
    let i = wg.x * MO_ROWS + lid / MO_LANES;
    let j = wg.y;
    // Slot s starts at group 3 * inter * hidden / 4 * s.
    let slot_base = mo_ids[j] * (3u * p.inter * h4);
    var g_sum = 0.0;
    var u_sum = 0.0;
    if (i < p.inter) {
        let gate_row = slot_base + i * h4;
        let up_row = slot_base + (p.inter + i) * h4;
        for (var c = lane; c < h4; c += MO_LANES) {
            let x = mo_x[p.x_off / 4u + c];
            g_sum += dot(x, mo_load(gate_row + c));
            u_sum += dot(x, mo_load(up_row + c));
        }
    }
    mo_gred[lid] = g_sum;
    mo_ured[lid] = u_sum;
    workgroupBarrier();
    for (var s = MO_LANES / 2u; s > 0u; s >>= 1u) {
        if (lane < s) {
            mo_gred[lid] += mo_gred[lid + s];
            mo_ured[lid] += mo_ured[lid + s];
        }
        workgroupBarrier();
    }
    if (lane == 0u && i < p.inter) {
        mo_act_w[j * p.inter + i] = mo_silu(mo_gred[lid]) * mo_ured[lid];
    }
}

@compute @workgroup_size(256, 1, 1)
fn moe_down(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let h4 = p.hidden / 4u;
    let i4 = p.inter / 4u;
    let lane = lid % MO_LANES;
    let r = wg.x * MO_ROWS + lid / MO_LANES;
    var sum = 0.0;
    if (r < p.hidden) {
        for (var j = 0u; j < p.experts; j++) {
            // The down matrix follows the 2 * inter rows of gate_up.
            let row = mo_ids[j] * (3u * p.inter * h4) + 2u * p.inter * h4 + r * i4;
            var part = 0.0;
            for (var c = lane; c < i4; c += MO_LANES) {
                part += dot(mo_act_r[j * i4 + c], mo_load(row + c));
            }
            sum += mo_wt[j] * part;
        }
    }
    mo_gred[lid] = sum;
    workgroupBarrier();
    for (var s = MO_LANES / 2u; s > 0u; s >>= 1u) {
        if (lane < s) { mo_gred[lid] += mo_gred[lid + s]; }
        workgroupBarrier();
    }
    if (lane == 0u && r < p.hidden) {
        var total = mo_gred[lid];
        if (p.accumulate == 1u) { total += mo_out[p.out_off + r]; }
        mo_out[p.out_off + r] = total;
    }
}

@compute @workgroup_size(128, 1, 1)
fn moe_scalar_gate(@builtin(local_invocation_index) lid: u32) {
    let p = mo_params;
    let h4 = p.hidden / 4u;
    var sum = 0.0;
    for (var c = lid; c < h4; c += 128u) {
        sum += dot(mo_x[p.x_off / 4u + c], mo_sg[c]);
    }
    mo_gred[lid] = sum;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s >>= 1u) {
        if (lid < s) { mo_gred[lid] += mo_gred[lid + s]; }
        workgroupBarrier();
    }
    if (lid == 0u) {
        mo_gate_out[0] = 1.0 / (1.0 + exp(-clamp(mo_gred[0], -40.0, 40.0)));
    }
}
