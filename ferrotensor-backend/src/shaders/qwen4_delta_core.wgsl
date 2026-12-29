// The Gated DeltaNet recurrence of Qwen4 for DC_R tokens in one dispatch, from
// the raw projections to the gated output: the a and b projections with their
// gates, the l2 norm of q and k, the delta rule and the gated RMSNorm.
//
// The last updates of a head wait in a list of at most DC_M entries (k, e and
// the decay d of a token). With S the matrix in the buffer and n entries,
//     S_now = (d_1 .. d_n) S + sum_l (d_(l+1) .. d_n) k_l e_l^T.
// A call reads S once, adds the entries to both products (S^T k and S^T q) and
// appends its own; only a call with `fold` set writes the entries into S first.
// So dropping the last entries of the list undoes the tokens they came from.
//
// One workgroup per value head: a simdgroup of 32 threads holds the 128 values
// of a row as vec4s, and the DC_P simdgroups share the 128 rows of S.
const DC_M: u32 = %M%u; // entries of the list
const DC_P: u32 = %P%u; // simdgroups of a head
const DC_R: u32 = %R%u; // tokens of a call
const DC_E: u32 = 65u; // vec4s of an entry: k, e, decay
@group(0) @binding(0) var<storage, read> dc_qk: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> dc_v: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dc_x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dc_a: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> dc_b: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read> dc_alog: array<f32>;
@group(0) @binding(6) var<storage, read> dc_dt: array<f32>;
@group(0) @binding(7) var<storage, read> dc_z: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> dc_norm: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> dc_state: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> dc_list: array<vec4<f32>>; // [h][M][k 32, e 32, decay]
@group(0) @binding(11) var<storage, read_write> dc_out: array<vec4<f32>>;
@group(0) @binding(12) var<uniform> dc_params: array<vec4<u32>, 2>; // entries, fold, q scale bits, l2 eps bits; norm eps bits, first row
var<workgroup> dc_red: array<vec4<f32>, DC_P * DC_R * 64u>;
fn dc_f16x4(w: vec2<u32>) -> vec4<f32> { return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y)); }
fn dc_softplus(x: f32) -> f32 {
    let e = exp(-abs(x));
    let s = e / (2.0 + e);
    let s2 = s * s;
    var p = 1.0 / 15.0;
    p = p * s2 + 1.0 / 13.0;
    p = p * s2 + 1.0 / 11.0;
    p = p * s2 + 1.0 / 9.0;
    p = p * s2 + 1.0 / 7.0;
    p = p * s2 + 1.0 / 5.0;
    p = p * s2 + 1.0 / 3.0;
    p = p * s2 + 1.0;
    return max(x, 0.0) + 2.0 * s * p;
}
@compute @workgroup_size(DC_P * 32u)
fn delta_core(
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let h = wg.x;
    let n = dc_params[0].x; let fold = dc_params[0].y == 1u; let lb = h * DC_M * DC_E; let f = dc_params[1].y;
    var kl: array<vec4<f32>, DC_R>; var ql: array<vec4<f32>, DC_R>; var ni: array<vec2<f32>, DC_R>; var c: array<f32, DC_R>;
    var a: array<vec4<f32>, DC_R>; var b: array<vec4<f32>, DC_R>; var gate: array<vec2<f32>, DC_R>;
    for (var r = 0u; r < DC_R; r++) {
        let q = dc_qk[(f + r) * 1024u + (h >> 1u) * 32u + lane]; let k = dc_qk[(f + r) * 1024u + 512u + (h >> 1u) * 32u + lane];
        let s = subgroupAdd(vec3<f32>(dot(q, q), dot(k, k), dot(q, k)));
        ni[r] = 1.0 / sqrt(s.xy + bitcast<f32>(dc_params[0].w)); ql[r] = q * ni[r].x; kl[r] = k * ni[r].y; c[r] = s.z * ni[r].x * ni[r].y;
        var g = vec2<f32>(0.0);
        if (sg == 0u) { for (var i = lane; i < 512u; i += 32u) {
            let t = dc_x[(f + r) * 512u + i]; g += vec2<f32>(dot(t, dc_f16x4(dc_a[h * 512u + i])), dot(t, dc_f16x4(dc_b[h * 512u + i])));
        } }
        g = subgroupAdd(g);
        gate[r] = vec2<f32>(exp(-exp(dc_alog[h]) * dc_softplus(g.x + dc_dt[h])), 1.0 / (1.0 + exp(-g.y)));
    }
    var w: array<f32, DC_M + 1u>; w[n] = 1.0;
    for (var l = n; l > 0u; l--) { w[l - 1u] = w[l] * dc_list[lb + (l - 1u) * DC_E + 64u].x; }
    var el: array<vec4<f32>, DC_M>;
    for (var l = 0u; l < n; l++) { el[l] = dc_list[lb + l * DC_E + 32u + lane] * w[l + 1u]; }
    let r0 = sg * (128u / DC_P); let r1 = r0 + 128u / DC_P;
    for (var i = r0; i < r1; i += 4u) {
        let at = h * 4096u + i * 32u + lane;
        var s = mat4x4<f32>(dc_state[at], dc_state[at + 32u], dc_state[at + 64u], dc_state[at + 96u]);
        if (fold) {
            s = s * w[0];
            for (var l = 0u; l < n; l++) {
                let k = dc_list[lb + l * DC_E + (i >> 2u)];
                s[0] += el[l] * k.x; s[1] += el[l] * k.y; s[2] += el[l] * k.z; s[3] += el[l] * k.w;
            }
            dc_state[at] = s[0]; dc_state[at + 32u] = s[1]; dc_state[at + 64u] = s[2]; dc_state[at + 96u] = s[3];
        }
        for (var r = 0u; r < DC_R; r++) {
            a[r] += s * dc_qk[(f + r) * 1024u + 512u + (h >> 1u) * 32u + (i >> 2u)];
            b[r] += s * dc_qk[(f + r) * 1024u + (h >> 1u) * 32u + (i >> 2u)];
        }
    }
    if (DC_P > 1u) {
        for (var r = 0u; r < DC_R; r++) { dc_red[(sg * DC_R + r) * 64u + lane] = a[r]; dc_red[(sg * DC_R + r) * 64u + 32u + lane] = b[r]; }
        workgroupBarrier();
        if (sg == 0u) { for (var t = 1u; t < DC_P; t++) { for (var r = 0u; r < DC_R; r++) {
            a[r] += dc_red[(t * DC_R + r) * 64u + lane]; b[r] += dc_red[(t * DC_R + r) * 64u + 32u + lane];
        } } }
    }
    if (sg != 0u) { return; }
    var m = n; var g = w[0];
    if (fold) { m = 0u; g = 1.0; }
    var old = 1.0; var e: array<vec4<f32>, DC_R>; var ew: array<f32, DC_R>;
    for (var r = 0u; r < DC_R; r++) {
        var ar = a[r] * (ni[r].y * g * old); var br = b[r] * (ni[r].x * g * old);
        for (var l = 0u; l < m; l++) {
            let k = dc_list[lb + l * DC_E + lane]; let t = subgroupAdd(vec2<f32>(dot(k, kl[r]), dot(k, ql[r]))) * old;
            ar += el[l] * t.x; br += el[l] * t.y;
        }
        for (var j = 0u; j < r; j++) {
            let t = subgroupAdd(vec2<f32>(dot(kl[j], kl[r]), dot(kl[j], ql[r]))) * ew[j];
            ar += e[j] * t.x; br += e[j] * t.y;
        }
        let d = gate[r].x;
        e[r] = (dc_v[((f + r) * 32u + h) * 32u + lane] - d * ar) * gate[r].y;
        let y = (d * br + c[r] * e[r]) * bitcast<f32>(dc_params[0].z);
        let inv = 1.0 / sqrt(subgroupAdd(dot(y, y)) / 128.0 + bitcast<f32>(dc_params[1].x));
        let at = ((f + r) * 32u + h) * 32u + lane;
        dc_out[at] = dc_norm[lane] * (y * inv) / (1.0 + exp(-dc_z[at]));
        old *= d; for (var j = 0u; j < r; j++) { ew[j] *= d; } ew[r] = 1.0;
        let to = lb + (m + r) * DC_E;
        dc_list[to + lane] = kl[r]; dc_list[to + 32u + lane] = e[r];
        if (lane == 0u) { dc_list[to + 64u] = vec4<f32>(d); }
    }
}

// delta_fold: writes the entries of the list into the state, without a token.
@group(0) @binding(0) var<storage, read> df_list: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> df_state: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> df_params: vec4<u32>; // entries

@compute @workgroup_size(32)
fn delta_fold(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let n = df_params.x;
    let lb = wg.x * DC_M * DC_E;
    var w = 1.0;
    var el: array<vec4<f32>, DC_M>;
    for (var l = n; l > 0u; l--) {
        el[l - 1u] = df_list[lb + (l - 1u) * DC_E + 32u + lane] * w;
        w *= df_list[lb + (l - 1u) * DC_E + 64u].x;
    }
    for (var i = 0u; i < 128u; i++) {
        let at = wg.x * 4096u + i * 32u + lane;
        var s = df_state[at] * w;
        for (var l = 0u; l < n; l++) {
            s += el[l] * df_list[lb + l * DC_E + (i >> 2u)][i & 3u];
        }
        df_state[at] = s;
    }
}
