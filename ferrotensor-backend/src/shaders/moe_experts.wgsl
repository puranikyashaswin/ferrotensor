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
// An expert of the call may have no slot: its entry in mo_ids is MO_NO_SLOT
// then. moe_gate_up and moe_gate_up_q4 return at once and leave its row of act
// as it is, and moe_down and moe_down_q4 add nothing for it.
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
const MO_NO_SLOT: u32 = 0xffffffffu;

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
    // The rows kernels only (zero for the others): the word of mo_tab where
    // the section the kernel reads starts, and the first tile of the call, or
    // for the combine the row of mo_out that its first row goes to.
    table_off: u32,
    tile0: u32,
    // With a positive value, the up product is clamped to -swiglu_limit ..=
    // swiglu_limit and the gate product to at most swiglu_limit before
    // silu(gate) * up; 0 clamps nothing.
    swiglu_limit: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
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
// The rows kernels only: the table of a RowBatch and the per-entry products.
@group(0) @binding(11) var<storage, read> mo_tab: array<u32>;
@group(0) @binding(12) var<storage, read_write> mo_part: array<f32>;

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
    let gc = select(g, min(g, lim), lim > 0.0);
    let uc = select(u, clamp(u, -lim, lim), lim > 0.0);
    let val = mo_silu(gc) * uc;
    let is_nan = ((bitcast<u32>(g) & 0x7fffffffu) > 0x7f800000u)
        || ((bitcast<u32>(u) & 0x7fffffffu) > 0x7f800000u);
    // Select canonical NaN in u32 domain after float arithmetic with a runtime
    // uniform word (_pad0 == 0) so no OpConstant %float NaN can be folded away.
    let nan_bits = 0x7fc00000u | (mo_params._pad0 & 1u);
    return bitcast<f32>(select(bitcast<u32>(val), nan_bits, is_nan));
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
    // The same for all threads, so none waits at a barrier alone.
    if (mo_ids[j] == MO_NO_SLOT) { return; }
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
            if (mo_ids[j] == MO_NO_SLOT) { continue; }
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
    // The same for all threads, so none waits at a barrier alone.
    if (mo_ids[j] == MO_NO_SLOT) { return; }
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
            if (mo_ids[j] == MO_NO_SLOT) { continue; }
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
fn moe_scalar_gate(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let h4 = p.hidden / 4u;
    let base = p.x_off / 4u + wg.y * h4;
    var sum = 0.0;
    for (var c = lid; c < h4; c += 128u) {
        sum += dot(mo_x[base + c], mo_sg[c]);
    }
    mo_gred[lid] = sum;
    workgroupBarrier();
    for (var s = 64u; s > 0u; s >>= 1u) {
        if (lid < s) { mo_gred[lid] += mo_gred[lid + s]; }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let raw = mo_gred[0];
        let is_nan = (bitcast<u32>(raw) & 0x7fffffffu) > 0x7f800000u;
        let sig = 1.0 / (1.0 + exp(-clamp(raw, -40.0, 40.0)));
        let nan_bits = 0x7fc00000u | (mo_params._pad0 & 1u);
        mo_gate_out[wg.y] = bitcast<f32>(select(bitcast<u32>(sig), nan_bits, is_nan));
    }
}


// ============================================================================
// ROWS KERNELS: one expert for every row of a chunk that picked it
// ============================================================================
// During prompt reading a chunk of rows is read through each expert once. An
// "entry" is one (row, pick): the row of x that went to the expert, with the
// router weight of that pick. The entries of a layer are numbered in the order
// of mo_tab's entry section, and act, part and mo_wt are indexed by that number:
//   act[e]  [inter]   silu(gate . x[row_e]) * (up . x[row_e])
//   part[e] [hidden]  down . act[e]            (not yet weighted)
// A wave is the experts that sit in slots at one time. Its entries are grouped
// by slot, and a group is cut into tiles of at most MO_R entries; a workgroup
// is one tile of one slot: it reads each weight word once and uses it for every
// row of the tile. mo_tab (u32) holds, from word 0:
//   tiles      3 words each: slot, first entry, entries (1 ..= MO_R)
//   entry_row  one word per entry: the row of x
//   row_off    rows + 1 words: where the entry list of each row starts in
//              mo_tab, as an absolute word, and where the last one ends
//   row_entries the entry numbers of each row, in the order the one-row calls
//              add them (wave by wave, the picks of a wave in pick order)
// mo_params.table_off is the word where the section a kernel reads begins
// (entry_row for the products, row_off for the combine) and mo_params.tile0 the
// first tile of the wave; the grid is (output rows / 8, tiles of the wave).
// A table that was made on the device may end with tiles without entries, whose
// workgroups return at once.
//
// The rows of a tile are summed in the lanes and the tree of the one-row
// kernels, each row on its own, so a row gets the sums of moe_gate_up and
// moe_down apart from fused multiply-add rounding. The router weight is applied
// after the reduction, in moe_combine_rows.

// Rows of a tile (ROW_TILE in the engine).
const MO_R: u32 = 4u;

var<workgroup> mo_gred_r: array<f32, 256u * MO_R>;
var<workgroup> mo_ured_r: array<f32, 256u * MO_R>;

// The sums of every row of the tile for the 32 lanes of a row of the output:
// adds the lanes through workgroup memory with the tree of the one-row kernels.
fn mo_tile_reduce(lid: u32, lane: u32) {
    for (var s = MO_LANES / 2u; s > 0u; s >>= 1u) {
        if (lane < s) {
            for (var r = 0u; r < MO_R; r++) {
                mo_gred_r[r * 256u + lid] += mo_gred_r[r * 256u + lid + s];
            }
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(256, 1, 1)
fn moe_gate_up_rows(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let h4 = p.hidden / 4u;
    let lane = lid % MO_LANES;
    let i = wg.x * MO_ROWS + lid / MO_LANES;
    let tile = (p.tile0 + wg.y) * 3u;
    let n = mo_tab[tile + 2u];
    // The same for all threads, so none waits at a barrier alone.
    if (n == 0u) { return; }
    let slot_base = mo_tab[tile] * (3u * p.inter * h4);
    let start = mo_tab[tile + 1u];
    var xo: array<u32, MO_R>;
    for (var r = 0u; r < MO_R; r++) {
        xo[r] = mo_tab[p.table_off + start + min(r, n - 1u)] * h4;
    }
    var g_sum: array<f32, MO_R>;
    var u_sum: array<f32, MO_R>;
    if (i < p.inter) {
        let gate_row = slot_base + i * h4;
        let up_row = slot_base + (p.inter + i) * h4;
        for (var c = lane; c < h4; c += MO_LANES) {
            let wg_v = mo_load(gate_row + c);
            let wu_v = mo_load(up_row + c);
            for (var r = 0u; r < MO_R; r++) {
                if (r < n) {
                    let x = mo_x[xo[r] + c];
                    g_sum[r] += dot(x, wg_v);
                    u_sum[r] += dot(x, wu_v);
                }
            }
        }
    }
    for (var r = 0u; r < MO_R; r++) {
        mo_gred_r[r * 256u + lid] = g_sum[r];
        mo_ured_r[r * 256u + lid] = u_sum[r];
    }
    workgroupBarrier();
    for (var s = MO_LANES / 2u; s > 0u; s >>= 1u) {
        if (lane < s) {
            for (var r = 0u; r < MO_R; r++) {
                mo_gred_r[r * 256u + lid] += mo_gred_r[r * 256u + lid + s];
                mo_ured_r[r * 256u + lid] += mo_ured_r[r * 256u + lid + s];
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u && i < p.inter) {
        for (var r = 0u; r < MO_R; r++) {
            if (r < n) {
                mo_act_w[(start + r) * p.inter + i] =
                    mo_swiglu(mo_gred_r[r * 256u + lid], mo_ured_r[r * 256u + lid]);
            }
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn moe_down_rows(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let h4 = p.hidden / 4u;
    let i4 = p.inter / 4u;
    let lane = lid % MO_LANES;
    let o = wg.x * MO_ROWS + lid / MO_LANES;
    let tile = (p.tile0 + wg.y) * 3u;
    let n = mo_tab[tile + 2u];
    // The same for all threads, so none waits at a barrier alone.
    if (n == 0u) { return; }
    let start = mo_tab[tile + 1u];
    var sum: array<f32, MO_R>;
    if (o < p.hidden) {
        // The down matrix follows the 2 * inter rows of gate_up.
        let row = mo_tab[tile] * (3u * p.inter * h4) + 2u * p.inter * h4 + o * i4;
        for (var c = lane; c < i4; c += MO_LANES) {
            let w = mo_load(row + c);
            for (var r = 0u; r < MO_R; r++) {
                if (r < n) {
                    sum[r] += dot(mo_act_r[(start + r) * i4 + c], w);
                }
            }
        }
    }
    for (var r = 0u; r < MO_R; r++) {
        mo_gred_r[r * 256u + lid] = sum[r];
    }
    workgroupBarrier();
    mo_tile_reduce(lid, lane);
    if (lane == 0u && o < p.hidden) {
        for (var r = 0u; r < MO_R; r++) {
            if (r < n) {
                mo_part[(start + r) * p.hidden + o] = mo_gred_r[r * 256u + lid];
            }
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn moe_gate_up_q4_rows(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let lane = lid % MO_LANES;
    let i = wg.x * MO_ROWS + lid / MO_LANES;
    let tile = (p.tile0 + wg.y) * 3u;
    let n = mo_tab[tile + 2u];
    // The same for all threads, so none waits at a barrier alone.
    if (n == 0u) { return; }
    let base = mo_tab[tile] * p.slot_words;
    let start = mo_tab[tile + 1u];
    // Code words of a row, and of a whole section (where its scales start).
    let row_words = p.hidden / 8u;
    let codes = p.inter * row_words;
    let h4 = p.hidden / 4u;
    var xo: array<u32, MO_R>;
    for (var r = 0u; r < MO_R; r++) {
        xo[r] = mo_tab[p.table_off + start + min(r, n - 1u)] * h4;
    }
    var g_sum: array<f32, MO_R>;
    var u_sum: array<f32, MO_R>;
    if (i < p.inter) {
        let up = base + p.up_words;
        for (var c = lane; c < row_words; c += MO_LANES) {
            let word = i * row_words + c;
            let group = word * 8u / p.group;
            let gw = mo_qw[base + word];
            let gsc = unpack2x16float(mo_qw[base + codes + group]);
            let uw = mo_qw[up + word];
            let usc = unpack2x16float(mo_qw[up + codes + group]);
            // The weights of both matrices, decoded once for every row.
            let gq0 = vec4<f32>(
                f32(gw & 15u), f32((gw >> 4u) & 15u), f32((gw >> 8u) & 15u), f32((gw >> 12u) & 15u));
            let gq1 = vec4<f32>(
                f32((gw >> 16u) & 15u), f32((gw >> 20u) & 15u), f32((gw >> 24u) & 15u), f32(gw >> 28u));
            let uq0 = vec4<f32>(
                f32(uw & 15u), f32((uw >> 4u) & 15u), f32((uw >> 8u) & 15u), f32((uw >> 12u) & 15u));
            let uq1 = vec4<f32>(
                f32((uw >> 16u) & 15u), f32((uw >> 20u) & 15u), f32((uw >> 24u) & 15u), f32(uw >> 28u));
            let gv0 = gq0 * gsc.x + vec4<f32>(gsc.y);
            let gv1 = gq1 * gsc.x + vec4<f32>(gsc.y);
            let uv0 = uq0 * usc.x + vec4<f32>(usc.y);
            let uv1 = uq1 * usc.x + vec4<f32>(usc.y);
            for (var r = 0u; r < MO_R; r++) {
                if (r < n) {
                    let x0 = mo_x[xo[r] + 2u * c];
                    let x1 = mo_x[xo[r] + 2u * c + 1u];
                    g_sum[r] += dot(x0, gv0) + dot(x1, gv1);
                    u_sum[r] += dot(x0, uv0) + dot(x1, uv1);
                }
            }
        }
    }
    for (var r = 0u; r < MO_R; r++) {
        mo_gred_r[r * 256u + lid] = g_sum[r];
        mo_ured_r[r * 256u + lid] = u_sum[r];
    }
    workgroupBarrier();
    for (var s = MO_LANES / 2u; s > 0u; s >>= 1u) {
        if (lane < s) {
            for (var r = 0u; r < MO_R; r++) {
                mo_gred_r[r * 256u + lid] += mo_gred_r[r * 256u + lid + s];
                mo_ured_r[r * 256u + lid] += mo_ured_r[r * 256u + lid + s];
            }
        }
        workgroupBarrier();
    }
    if (lane == 0u && i < p.inter) {
        for (var r = 0u; r < MO_R; r++) {
            if (r < n) {
                mo_act_w[(start + r) * p.inter + i] =
                    mo_swiglu(mo_gred_r[r * 256u + lid], mo_ured_r[r * 256u + lid]);
            }
        }
    }
}

@compute @workgroup_size(256, 1, 1)
fn moe_down_q4_rows(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let i4 = p.inter / 4u;
    let lane = lid % MO_LANES;
    let o = wg.x * MO_ROWS + lid / MO_LANES;
    let tile = (p.tile0 + wg.y) * 3u;
    let n = mo_tab[tile + 2u];
    // The same for all threads, so none waits at a barrier alone.
    if (n == 0u) { return; }
    let base = mo_tab[tile] * p.slot_words + p.down_words;
    let start = mo_tab[tile + 1u];
    let row_words = p.inter / 8u;
    let codes = p.hidden * row_words;
    var sum: array<f32, MO_R>;
    if (o < p.hidden) {
        for (var c = lane; c < row_words; c += MO_LANES) {
            let word = o * row_words + c;
            let w = mo_qw[base + word];
            let sc = unpack2x16float(mo_qw[base + codes + word * 8u / p.group]);
            let q0 = vec4<f32>(
                f32(w & 15u), f32((w >> 4u) & 15u), f32((w >> 8u) & 15u), f32((w >> 12u) & 15u));
            let q1 = vec4<f32>(
                f32((w >> 16u) & 15u), f32((w >> 20u) & 15u), f32((w >> 24u) & 15u), f32(w >> 28u));
            let v0 = q0 * sc.x + vec4<f32>(sc.y);
            let v1 = q1 * sc.x + vec4<f32>(sc.y);
            for (var r = 0u; r < MO_R; r++) {
                if (r < n) {
                    let a0 = mo_act_r[(start + r) * i4 + 2u * c];
                    let a1 = mo_act_r[(start + r) * i4 + 2u * c + 1u];
                    sum[r] += dot(a0, v0) + dot(a1, v1);
                }
            }
        }
    }
    for (var r = 0u; r < MO_R; r++) {
        mo_gred_r[r * 256u + lid] = sum[r];
    }
    workgroupBarrier();
    mo_tile_reduce(lid, lane);
    if (lane == 0u && o < p.hidden) {
        for (var r = 0u; r < MO_R; r++) {
            if (r < n) {
                mo_part[(start + r) * p.hidden + o] = mo_gred_r[r * 256u + lid];
            }
        }
    }
}

// out[row] (+)= sum over the entries e of the row of mo_wt[e] * part[e], in the
// order of the row's entry list. One thread is one value of one row.
@compute @workgroup_size(256, 1, 1)
fn moe_combine_rows(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let i = wg.x * 256u + lid;
    let row = wg.y;
    if (i < p.hidden) {
        let first = mo_tab[p.table_off + row];
        let last = mo_tab[p.table_off + row + 1u];
        var sum = 0.0;
        for (var k = first; k < last; k++) {
            let e = mo_tab[k];
            sum += mo_wt[e] * mo_part[e * p.hidden + i];
        }
        let at = (p.tile0 + row) * p.hidden + i;
        if (p.accumulate == 1u) { sum += mo_out[at]; }
        mo_out[at] = sum;
    }
}
