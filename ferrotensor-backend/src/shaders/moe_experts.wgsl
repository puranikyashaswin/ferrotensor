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
// workgroup memory. A call may cover only some experts of the token (the
// ones whose weights are in a slot already, then the ones that were still
// being read): mo_ids then holds the slot of each expert of the call and,
// after those, the row of act each one writes.
//
// moe_down: out[r] (+)= sum_j w_j * (down_{slot j}[r] . act[j]). One
// workgroup is 8 output rows; each lane keeps one sum for all k experts, so
// the weighted sum needs no atomics. With `accumulate` the sum is added to
// what out already holds (the routed experts on top of the shared one).
//
// moe_scalar_gate: w[0] = sigmoid(wg . x), the weight of the shared expert.
//
// moe_gate_up_q4 and moe_down_q4 do the same for slots that hold an expert
// as the 4-bit entry of a FerroPack, copied byte for byte. An entry is three
// sections, gate [inter, hidden], up [inter, hidden] and down [hidden,
// inter], each padded to the same stride. A section is its codes (eight
// 4-bit codes to a word, element s in nibble s % 8 of word s / 8, row-major),
// then one word per `group` elements: the f16 scale in the low half, the f16
// minimum in the high half. A weight is code * scale + minimum, decoded in
// registers; a group never crosses a row, so a word of codes shares one scale.
//
// hidden and inter are multiples of 4 (of 8 and of the group for q4 slots).
// All arithmetic is f32.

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
    // Q4 slots only: the group size, the words of a slot, and the word where
    // the up and the down section start inside a slot.
    group: u32,
    slot_words: u32,
    up_words: u32,
    down_words: u32,
    // With a positive value, the up product is clamped to -swiglu_limit ..=
    // swiglu_limit and the gate product to at most swiglu_limit before
    // silu(gate) * up, as DeepSeek-V4's experts do; 0 clamps nothing.
    swiglu_limit: f32,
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
@group(0) @binding(10) var<storage, read> mo_qw: array<u32>;

var<workgroup> mo_gred: array<f32, 256>;
var<workgroup> mo_ured: array<f32, 256>;

// Four f16 values at index `i` of the slot buffer, counted in groups of four.
fn mo_load(i: u32) -> vec4<f32> {
    let w = mo_w[i];
    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
}

// The dot product of x (eight values, two vec4, with precomputed sum `x_sum`)
// with the eight codes of word `w`, decoded with the scale and minimum word `sm`.
fn mo_q4_dot(w: u32, sm: u32, x0: vec4<f32>, x1: vec4<f32>, x_sum: f32) -> f32 {
    let sc = unpack2x16float(sm);
    let q0 = vec4<f32>(
        f32(w & 15u), f32((w >> 4u) & 15u), f32((w >> 8u) & 15u), f32((w >> 12u) & 15u));
    let q1 = vec4<f32>(
        f32((w >> 16u) & 15u), f32((w >> 20u) & 15u), f32((w >> 24u) & 15u), f32(w >> 28u));
    return (dot(x0, q0) + dot(x1, q1)) * sc.x + x_sum * sc.y;
}

// silu(g) = g / (1 + exp(-g)), with the exponent held to +-40.
fn mo_silu(g: f32) -> f32 {
    return g / (1.0 + exp(-clamp(g, -40.0, 40.0)));
}

// silu(gate) * up, with the clamp of swiglu_limit when it is positive.
fn mo_swiglu(g: f32, u: f32) -> f32 {
    let lim = mo_params.swiglu_limit;
    if (lim > 0.0) {
        return mo_silu(min(g, lim)) * clamp(u, -lim, lim);
    }
    return mo_silu(g) * u;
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
        mo_act_w[mo_ids[p.experts + j] * p.inter + i] = mo_swiglu(mo_gred[lid], mo_ured[lid]);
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

@compute @workgroup_size(256, 1, 1)
fn moe_gate_up_q4(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let lane = lid % MO_LANES;
    let i = wg.x * MO_ROWS + lid / MO_LANES;
    let j = wg.y;
    let base = mo_ids[j] * p.slot_words;
    // Code words of a row, and of a whole section (where its scales start).
    let row_words = p.hidden / 8u;
    let codes = p.inter * row_words;
    var g_sum = 0.0;
    var u_sum = 0.0;
    if (i < p.inter) {
        for (var c = lane; c < row_words; c += MO_LANES) {
            let word = i * row_words + c;
            let group = word * 8u / p.group;
            let x0 = mo_x[p.x_off / 4u + 2u * c];
            let x1 = mo_x[p.x_off / 4u + 2u * c + 1u];
            let x_sum = dot(x0 + x1, vec4<f32>(1.0));
            g_sum += mo_q4_dot(mo_qw[base + word], mo_qw[base + codes + group], x0, x1, x_sum);
            let up = base + p.up_words;
            u_sum += mo_q4_dot(mo_qw[up + word], mo_qw[up + codes + group], x0, x1, x_sum);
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
        mo_act_w[mo_ids[p.experts + j] * p.inter + i] = mo_swiglu(mo_gred[lid], mo_ured[lid]);
    }
}

@compute @workgroup_size(256, 1, 1)
fn moe_down_q4(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let i4 = p.inter / 4u;
    let lane = lid % MO_LANES;
    let r = wg.x * MO_ROWS + lid / MO_LANES;
    let row_words = p.inter / 8u;
    let codes = p.hidden * row_words;
    var sum = 0.0;
    if (r < p.hidden) {
        for (var j = 0u; j < p.experts; j++) {
            let base = mo_ids[j] * p.slot_words + p.down_words;
            var part = 0.0;
            for (var c = lane; c < row_words; c += MO_LANES) {
                let word = r * row_words + c;
                let x0 = mo_act_r[j * i4 + 2u * c];
                let x1 = mo_act_r[j * i4 + 2u * c + 1u];
                let x_sum = dot(x0 + x1, vec4<f32>(1.0));
                part += mo_q4_dot(
                    mo_qw[base + word], mo_qw[base + codes + word * 8u / p.group], x0, x1, x_sum);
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
