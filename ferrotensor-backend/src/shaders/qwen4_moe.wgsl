// ============================================================================
// THE EXPERTS OF A QWEN4 TOKEN WITH THE SHARED ONE AS ONE MORE EXPERT
// ============================================================================
// Hidden 2048, inner 512, 4-bit slots with groups of 64 (the layout of
// moe_experts.wgsl). The shared expert lives in a buffer of its own; it runs as
// the last row of the gate and up call and as the last term of the down sum, so
// it costs its weight reads and no dispatch.
//
//   moe_all_gate_up  act[row] = silu(gate x) * (up x), one row per workgroup y;
//                    row k is the shared expert, act[(k + 1) * 512] its gate
//   moe_all_down     out = sum_j weights[j] * down_j act[j] + gate * down act[k]
//
// An expert whose slot is MA_NO_SLOT is skipped: the workgroups of its gate and
// up products return at once, and the down sum has no term for it.
//
// A simdgroup is 32 threads and makes 4 values of the output.

const MA_NO_SLOT: u32 = 0xffffffffu;
const MA_CODES: u32 = 131072u; // words of codes of a matrix, its scales follow
const MA_MASK: vec4<u32> = vec4<u32>(0xFu, 0xF0u, 0xF00u, 0xF000u);
const MA_SHRINK: vec4<f32> = vec4<f32>(1.0, 0.0625, 0.00390625, 0.000244140625);

// The sum of code * x over 16 codes that keep their place in the word, for an
// x that comes times MA_SHRINK.
fn ma_dot(w: vec2<u32>, a: mat4x4<f32>) -> f32 {
    return dot(vec4<f32>(vec4<u32>(w.x) & MA_MASK), a[0])
        + dot(vec4<f32>(vec4<u32>(w.x >> 16u) & MA_MASK), a[1])
        + dot(vec4<f32>(vec4<u32>(w.y) & MA_MASK), a[2])
        + dot(vec4<f32>(vec4<u32>(w.y >> 16u) & MA_MASK), a[3]);
}

fn ma_shrink(a: mat4x4<f32>) -> mat4x4<f32> {
    return mat4x4<f32>(a[0] * MA_SHRINK, a[1] * MA_SHRINK, a[2] * MA_SHRINK, a[3] * MA_SHRINK);
}

// The parameters of both: [routed experts of a gate and up call, vec4s before the
// token's row of x and out, words of a slot, words of a matrix], [routed experts
// of the token, 0, 0, 0]. A slot holds gate, up and down.
@group(0) @binding(0) var<uniform> mg_params: array<vec4<u32>, 2>;
@group(0) @binding(1) var<storage, read> mg_x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> mg_ids: array<u32>; // the slots, then the rows of act
@group(0) @binding(3) var<storage, read> mg_w: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> mg_scale: array<u32>;
@group(0) @binding(5) var<storage, read> mg_shared_w: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> mg_shared_scale: array<u32>;
@group(0) @binding(7) var<storage, read> mg_shared_gate: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> mg_act: array<vec4<f32>>;

@compute @workgroup_size(64)
fn moe_all_gate_up(
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let first = (wg.x * 2u + sg) * 4u;
    let j = wg.y;
    let row = mg_params[0].y;
    let k = mg_params[1].x;
    let is_shared = j == mg_params[0].x;
    // The same for all threads of the workgroup.
    if (!is_shared && mg_ids[j] == MA_NO_SLOT) { return; }
    var gate = vec4<f32>(0.0);
    var up = vec4<f32>(0.0);
    if (is_shared) {
        let base = 0u;
        for (var i = lane * 32u; i < 2048u; i += 1024u) {
            let b = row + (i >> 2u);
            let p = mat4x4<f32>(mg_x[b], mg_x[b + 1u], mg_x[b + 2u], mg_x[b + 3u]);
            let q = mat4x4<f32>(mg_x[b + 4u], mg_x[b + 5u], mg_x[b + 6u], mg_x[b + 7u]);
            let sum = dot(p[0] + p[1] + p[2] + p[3] + q[0] + q[1] + q[2] + q[3], vec4<f32>(1.0));
            let ps = ma_shrink(p);
            let qs = ma_shrink(q);
            {
                let at = (first + 0u) * 2048u + i;
                let c = mg_shared_w[((base) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_shared_scale[base + MA_CODES + (at >> 6u)]);
                gate.x += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 0u) * 2048u + i;
                let c = mg_shared_w[((base + mg_params[0].w) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_shared_scale[base + mg_params[0].w + MA_CODES + (at >> 6u)]);
                up.x += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 1u) * 2048u + i;
                let c = mg_shared_w[((base) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_shared_scale[base + MA_CODES + (at >> 6u)]);
                gate.y += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 1u) * 2048u + i;
                let c = mg_shared_w[((base + mg_params[0].w) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_shared_scale[base + mg_params[0].w + MA_CODES + (at >> 6u)]);
                up.y += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 2u) * 2048u + i;
                let c = mg_shared_w[((base) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_shared_scale[base + MA_CODES + (at >> 6u)]);
                gate.z += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 2u) * 2048u + i;
                let c = mg_shared_w[((base + mg_params[0].w) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_shared_scale[base + mg_params[0].w + MA_CODES + (at >> 6u)]);
                up.z += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 3u) * 2048u + i;
                let c = mg_shared_w[((base) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_shared_scale[base + MA_CODES + (at >> 6u)]);
                gate.w += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 3u) * 2048u + i;
                let c = mg_shared_w[((base + mg_params[0].w) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_shared_scale[base + mg_params[0].w + MA_CODES + (at >> 6u)]);
                up.w += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
        }
    } else {
        let base = mg_ids[j] * mg_params[0].z;
        for (var i = lane * 32u; i < 2048u; i += 1024u) {
            let b = row + (i >> 2u);
            let p = mat4x4<f32>(mg_x[b], mg_x[b + 1u], mg_x[b + 2u], mg_x[b + 3u]);
            let q = mat4x4<f32>(mg_x[b + 4u], mg_x[b + 5u], mg_x[b + 6u], mg_x[b + 7u]);
            let sum = dot(p[0] + p[1] + p[2] + p[3] + q[0] + q[1] + q[2] + q[3], vec4<f32>(1.0));
            let ps = ma_shrink(p);
            let qs = ma_shrink(q);
            {
                let at = (first + 0u) * 2048u + i;
                let c = mg_w[((base) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_scale[base + MA_CODES + (at >> 6u)]);
                gate.x += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 0u) * 2048u + i;
                let c = mg_w[((base + mg_params[0].w) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_scale[base + mg_params[0].w + MA_CODES + (at >> 6u)]);
                up.x += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 1u) * 2048u + i;
                let c = mg_w[((base) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_scale[base + MA_CODES + (at >> 6u)]);
                gate.y += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 1u) * 2048u + i;
                let c = mg_w[((base + mg_params[0].w) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_scale[base + mg_params[0].w + MA_CODES + (at >> 6u)]);
                up.y += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 2u) * 2048u + i;
                let c = mg_w[((base) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_scale[base + MA_CODES + (at >> 6u)]);
                gate.z += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 2u) * 2048u + i;
                let c = mg_w[((base + mg_params[0].w) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_scale[base + mg_params[0].w + MA_CODES + (at >> 6u)]);
                up.z += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 3u) * 2048u + i;
                let c = mg_w[((base) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_scale[base + MA_CODES + (at >> 6u)]);
                gate.w += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
            {
                let at = (first + 3u) * 2048u + i;
                let c = mg_w[((base + mg_params[0].w) >> 2u) + (at >> 5u)];
                let sm = unpack2x16float(mg_scale[base + mg_params[0].w + MA_CODES + (at >> 6u)]);
                up.w += sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
            }
        }
    }
    let g = subgroupAdd(gate);
    let u = subgroupAdd(up);
    let to = select(k, mg_ids[mg_params[0].x + min(j, mg_params[0].x - 1u)], !is_shared);
    if (lane == 0u) { mg_act[to * 128u + (first >> 2u)] = g / (1.0 + exp(-g)) * u; }
    if (is_shared && wg.x == 0u && sg == 0u) {
        var acc = 0.0;
        for (var i = lane; i < 512u; i += 32u) { acc += dot(mg_shared_gate[i], mg_x[row + i]); }
        let s = subgroupAdd(acc);
        if (lane == 0u) { mg_act[(k + 1u) * 128u] = vec4<f32>(1.0 / (1.0 + exp(-s))); }
    }
}

@group(0) @binding(0) var<uniform> md_params: array<vec4<u32>, 2>;
@group(0) @binding(1) var<storage, read> md_act: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> md_ids: array<u32>; // the slots
@group(0) @binding(3) var<storage, read> md_w: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> md_scale: array<u32>;
@group(0) @binding(5) var<storage, read> md_shared_w: array<vec2<u32>>;
@group(0) @binding(6) var<storage, read> md_shared_scale: array<u32>;
@group(0) @binding(7) var<storage, read> md_weights: array<f32>;
@group(0) @binding(8) var<storage, read_write> md_out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn moe_all_down(
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let first = (wg.x * 2u + sg) * 4u;
    let k = md_params[1].x;
    var acc = vec4<f32>(0.0);
    for (var j = 0u; j < k; j++) {
        if (md_ids[j] == MA_NO_SLOT) { continue; }
        let weight = md_weights[j];
        let base = md_ids[j] * md_params[0].z + 2u * md_params[0].w;
        let b = j * 128u + lane * 4u;
        let p = mat4x4<f32>(md_act[b] * weight, md_act[b + 1u] * weight, md_act[b + 2u] * weight, md_act[b + 3u] * weight);
        let sum = dot(p[0] + p[1] + p[2] + p[3], vec4<f32>(1.0));
        let ps = ma_shrink(p);
        {
            let at = first + 0u;
            let sm = unpack2x16float(md_scale[base + MA_CODES + at * 8u + (lane >> 2u)]);
            acc.x += sm.x * ma_dot(md_w[(base >> 1u) + at * 32u + lane], ps) + sm.y * sum;
        }
        {
            let at = first + 1u;
            let sm = unpack2x16float(md_scale[base + MA_CODES + at * 8u + (lane >> 2u)]);
            acc.y += sm.x * ma_dot(md_w[(base >> 1u) + at * 32u + lane], ps) + sm.y * sum;
        }
        {
            let at = first + 2u;
            let sm = unpack2x16float(md_scale[base + MA_CODES + at * 8u + (lane >> 2u)]);
            acc.z += sm.x * ma_dot(md_w[(base >> 1u) + at * 32u + lane], ps) + sm.y * sum;
        }
        {
            let at = first + 3u;
            let sm = unpack2x16float(md_scale[base + MA_CODES + at * 8u + (lane >> 2u)]);
            acc.w += sm.x * ma_dot(md_w[(base >> 1u) + at * 32u + lane], ps) + sm.y * sum;
        }
    }
    {
        let j = k;
        let weight = md_act[(k + 1u) * 128u].x;
        let base = 2u * md_params[0].w;
        let b = j * 128u + lane * 4u;
        let p = mat4x4<f32>(md_act[b] * weight, md_act[b + 1u] * weight, md_act[b + 2u] * weight, md_act[b + 3u] * weight);
        let sum = dot(p[0] + p[1] + p[2] + p[3], vec4<f32>(1.0));
        let ps = ma_shrink(p);
        {
            let at = first + 0u;
            let sm = unpack2x16float(md_shared_scale[base + MA_CODES + at * 8u + (lane >> 2u)]);
            acc.x += sm.x * ma_dot(md_shared_w[(base >> 1u) + at * 32u + lane], ps) + sm.y * sum;
        }
        {
            let at = first + 1u;
            let sm = unpack2x16float(md_shared_scale[base + MA_CODES + at * 8u + (lane >> 2u)]);
            acc.y += sm.x * ma_dot(md_shared_w[(base >> 1u) + at * 32u + lane], ps) + sm.y * sum;
        }
        {
            let at = first + 2u;
            let sm = unpack2x16float(md_shared_scale[base + MA_CODES + at * 8u + (lane >> 2u)]);
            acc.z += sm.x * ma_dot(md_shared_w[(base >> 1u) + at * 32u + lane], ps) + sm.y * sum;
        }
        {
            let at = first + 3u;
            let sm = unpack2x16float(md_shared_scale[base + MA_CODES + at * 8u + (lane >> 2u)]);
            acc.w += sm.x * ma_dot(md_shared_w[(base >> 1u) + at * 32u + lane], ps) + sm.y * sum;
        }
    }
    let s = subgroupAdd(acc);
    if (lane == 0u) { md_out[md_params[0].y + (first >> 2u)] = s; }
}

// Experts that arrive after their layer ran:
//
//   streams[t(e)][g] += coef[l(e)][g] * w(e) * expert_e(x[r(e)])
//
//   moe_late_gate_up  act[j] = silu(gate x) * (up x), workgroup y is the pair
//                     [row of x, place of the weights] j
//   moe_late_down     the down products, scaled and added to the 4 streams of a
//                     token; workgroup y is the token, [row of the streams,
//                     first entry, end of the entries]
//
// An entry is [pair, place of the weights, bits of the weight times the scale of
// the combine, row of coef].

const MA_PLACE: u32 = 442368u; // words of a place: gate, up, down
const MA_MATRIX: u32 = 147456u; // words of a matrix, codes and scales

@group(0) @binding(0) var<storage, read> lu_pairs: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> lu_x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> lu_w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> lu_scale: array<u32>;
@group(0) @binding(4) var<storage, read_write> lu_act: array<vec4<f32>>;

// The part of 32 inputs from i on of one row of a matrix that starts at `base`.
fn ma_late_row(base: u32, output: u32, i: u32, ps: mat4x4<f32>, qs: mat4x4<f32>, sum: f32) -> f32 {
    let at = output * 2048u + i;
    let c = lu_w[(base >> 2u) + (at >> 5u)];
    let sm = unpack2x16float(lu_scale[base + MA_CODES + (at >> 6u)]);
    return sm.x * (ma_dot(c.xy, ps) + ma_dot(c.zw, qs)) + sm.y * sum;
}

@compute @workgroup_size(64)
fn moe_late_gate_up(
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let first = (wg.x * 2u + sg) * 4u;
    let pair = lu_pairs[wg.y];
    let row = pair.x * 512u;
    let base = pair.y * MA_PLACE;
    let up_base = base + MA_MATRIX;
    var gate = vec4<f32>(0.0);
    var up = vec4<f32>(0.0);
    for (var i = lane * 32u; i < 2048u; i += 1024u) {
        let b = row + (i >> 2u);
        let p = mat4x4<f32>(lu_x[b], lu_x[b + 1u], lu_x[b + 2u], lu_x[b + 3u]);
        let q = mat4x4<f32>(lu_x[b + 4u], lu_x[b + 5u], lu_x[b + 6u], lu_x[b + 7u]);
        let sum = dot(p[0] + p[1] + p[2] + p[3] + q[0] + q[1] + q[2] + q[3], vec4<f32>(1.0));
        let ps = ma_shrink(p);
        let qs = ma_shrink(q);
        gate.x += ma_late_row(base, first, i, ps, qs, sum);
        up.x += ma_late_row(up_base, first, i, ps, qs, sum);
        gate.y += ma_late_row(base, first + 1u, i, ps, qs, sum);
        up.y += ma_late_row(up_base, first + 1u, i, ps, qs, sum);
        gate.z += ma_late_row(base, first + 2u, i, ps, qs, sum);
        up.z += ma_late_row(up_base, first + 2u, i, ps, qs, sum);
        gate.w += ma_late_row(base, first + 3u, i, ps, qs, sum);
        up.w += ma_late_row(up_base, first + 3u, i, ps, qs, sum);
    }
    let g = subgroupAdd(gate);
    let u = subgroupAdd(up);
    if (lane == 0u) { lu_act[wg.y * 128u + (first >> 2u)] = g / (1.0 + exp(-g)) * u; }
}

@group(0) @binding(0) var<storage, read> ld_tokens: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> ld_entries: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> ld_act: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> ld_w: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> ld_scale: array<u32>;
@group(0) @binding(5) var<storage, read> ld_coef: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> ld_streams: array<vec4<f32>>;

fn ma_late_down(base: u32, output: u32, lane: u32, ps: mat4x4<f32>, sum: f32) -> f32 {
    let sm = unpack2x16float(ld_scale[base + MA_CODES + output * 8u + (lane >> 2u)]);
    return sm.x * ma_dot(ld_w[(base >> 1u) + output * 32u + lane], ps) + sm.y * sum;
}

@compute @workgroup_size(64)
fn moe_late_down(
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let first = (wg.x * 2u + sg) * 4u;
    var to0 = vec4<f32>(0.0);
    var to1 = vec4<f32>(0.0);
    var to2 = vec4<f32>(0.0);
    var to3 = vec4<f32>(0.0);
    let token = ld_tokens[wg.y];
    for (var e = token.y; e < token.z; e++) {
        let entry = ld_entries[e];
        let base = entry.y * MA_PLACE + 2u * MA_MATRIX;
        let b = entry.x * 128u + lane * 4u;
        let p = mat4x4<f32>(ld_act[b], ld_act[b + 1u], ld_act[b + 2u], ld_act[b + 3u]);
        let sum = dot(p[0] + p[1] + p[2] + p[3], vec4<f32>(1.0));
        let ps = ma_shrink(p);
        let y = vec4<f32>(
            ma_late_down(base, first, lane, ps, sum),
            ma_late_down(base, first + 1u, lane, ps, sum),
            ma_late_down(base, first + 2u, lane, ps, sum),
            ma_late_down(base, first + 3u, lane, ps, sum),
        );
        let c = ld_coef[entry.w] * bitcast<f32>(entry.z);
        to0 += c.x * y;
        to1 += c.y * y;
        to2 += c.z * y;
        to3 += c.w * y;
    }
    let s0 = subgroupAdd(to0);
    let s1 = subgroupAdd(to1);
    let s2 = subgroupAdd(to2);
    let s3 = subgroupAdd(to3);
    if (lane == 0u) {
        let at = token.x * 2048u + (first >> 2u);
        ld_streams[at] += s0;
        ld_streams[at + 512u] += s1;
        ld_streams[at + 1024u] += s2;
        ld_streams[at + 1536u] += s3;
    }
}
