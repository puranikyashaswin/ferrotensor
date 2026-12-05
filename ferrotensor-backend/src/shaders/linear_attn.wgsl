// ============================================================================
// DECODE-STEP KERNELS OF QWEN4: GATED DELTANET, HYPER-CONNECTIONS, N-GRAM PLE
// ============================================================================
// Every kernel runs one token. Tensors are f32. A kernel takes its sizes from
// its parameters and never calls arrayLength, so a pooled buffer that is
// larger than its tensor can be bound whole.

const LA_WG: u32 = 64u;

fn la_silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

fn la_sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

var<workgroup> la_partial: array<f32, 64>;

// Sum of `v` over the 64 threads of the workgroup, returned to every thread.
fn la_row_sum(lid: u32, v: f32) -> f32 {
    la_partial[lid] = v;
    workgroupBarrier();
    for (var s = LA_WG / 2u; s > 0u; s = s >> 1u) {
        if (lid < s) { la_partial[lid] += la_partial[lid + s]; }
        workgroupBarrier();
    }
    let total = la_partial[0];
    workgroupBarrier();
    return total;
}

// --- 1. Causal depthwise convolution of one token, with a carried state ---
// The state holds the last S = (K - 1) * dilation inputs, oldest row first:
// state[r * C + c] is the input of channel c at step t - S + r. Tap k of the
// kernel multiplies the input at step t - (K - 1 - k) * dilation, which is the
// torch conv1d of a left-padded sequence. The output is silu(sum). The state
// shifts by one row in the same dispatch; each thread owns one channel, so no
// thread reads another's column.
@group(0) @binding(0) var<storage, read> cs_x: array<f32>;
@group(0) @binding(1) var<storage, read_write> cs_state: array<f32>;
@group(0) @binding(2) var<storage, read> cs_w: array<f32>; // [C, K]
@group(0) @binding(3) var<storage, read_write> cs_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> cs_out_hi: array<f32>;
@group(0) @binding(5) var<uniform> cs_params: vec4<u32>; // C, K, dilation, split

fn conv_step_value(c: u32) -> f32 {
    let channels = cs_params.x;
    let taps = cs_params.y;
    let dilation = cs_params.z;
    let span = (taps - 1u) * dilation;
    var acc = 0.0;
    for (var k = 0u; k < taps; k++) {
        let lag = (taps - 1u - k) * dilation;
        var v = cs_x[c];
        if (lag > 0u) { v = cs_state[(span - lag) * channels + c]; }
        acc += cs_w[c * taps + k] * v;
    }
    for (var r = 0u; r + 1u < span; r++) {
        cs_state[r * channels + c] = cs_state[(r + 1u) * channels + c];
    }
    if (span > 0u) { cs_state[(span - 1u) * channels + c] = cs_x[c]; }
    return la_silu(acc);
}

@compute @workgroup_size(64)
fn conv_step(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let c = gid.x + gid.y * nwg.x * LA_WG;
    if (c >= cs_params.x) { return; }
    cs_out[c] = conv_step_value(c);
}

// The same, writing channels below `split` to cs_out and the rest to
// cs_out_hi, so that q and k can be normalised apart from v.
@compute @workgroup_size(64)
fn conv_step_split(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let c = gid.x + gid.y * nwg.x * LA_WG;
    if (c >= cs_params.x) { return; }
    let value = conv_step_value(c);
    if (c < cs_params.w) {
        cs_out[c] = value;
    } else {
        cs_out_hi[c - cs_params.w] = value;
    }
}

// --- 2. Gated delta rule, one token ---
// Per value head h, with the state S[h] of shape [dk, dv] (row i, column j at
// i * dv + j) and k, q the l2-normalised key and query of key head h / ratio:
//   S = decay[h] * S
//   delta[j] = (v[j] - sum_i S[i, j] k[i]) * beta[h]
//   S[i, j] += k[i] * delta[j]
//   out[j] = scale * sum_i S[i, j] q[i]
// the torch recurrent rule in f32. One workgroup per head; each thread walks
// the columns j = lid, lid + 64, ... and keeps nothing across columns.
@group(0) @binding(0) var<storage, read> ds_qk: array<f32>; // q [Hk * dk], then k [Hk * dk]
@group(0) @binding(1) var<storage, read> ds_v: array<f32>;
@group(0) @binding(2) var<storage, read> ds_decay: array<f32>;
@group(0) @binding(3) var<storage, read> ds_beta: array<f32>;
@group(0) @binding(4) var<storage, read_write> ds_state: array<f32>;
@group(0) @binding(5) var<storage, read_write> ds_out: array<f32>;
@group(0) @binding(6) var<uniform> ds_params: array<vec4<u32>, 2>; // [Hv, dk, dv, ratio], [scale bits, 0, 0, 0]

@compute @workgroup_size(64)
fn delta_step(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let h = wg.x;
    let heads = ds_params[0].x;
    if (h >= heads) { return; }
    let dk = ds_params[0].y;
    let dv = ds_params[0].z;
    let key_head = h / ds_params[0].w;
    let key_dim = (heads / ds_params[0].w) * dk;
    let q_base = key_head * dk;
    let k_base = key_dim + key_head * dk;
    let scale = bitcast<f32>(ds_params[1].x);
    let decay = ds_decay[h];
    let beta = ds_beta[h];
    let s_base = h * dk * dv;
    for (var j = lid; j < dv; j += LA_WG) {
        var kv = 0.0;
        for (var i = 0u; i < dk; i++) {
            let s = ds_state[s_base + i * dv + j] * decay;
            ds_state[s_base + i * dv + j] = s;
            kv += s * ds_qk[k_base + i];
        }
        let delta = (ds_v[h * dv + j] - kv) * beta;
        var o = 0.0;
        for (var i = 0u; i < dk; i++) {
            let s = ds_state[s_base + i * dv + j] + ds_qk[k_base + i] * delta;
            ds_state[s_base + i * dv + j] = s;
            o += s * ds_qk[q_base + i];
        }
        ds_out[h * dv + j] = o * scale;
    }
}

// --- 3. RMSNorm with a gate, per row ---
// out[j] = w[j] * x[j] * rsqrt(mean(x^2) + eps) * act(z[j]), where act is silu
// (mode 0) or sigmoid (mode 1). The weight is the plain weight of the torch
// RMSNormGated, shared by every row.
@group(0) @binding(0) var<storage, read> gn_x: array<f32>;
@group(0) @binding(1) var<storage, read> gn_z: array<f32>;
@group(0) @binding(2) var<storage, read> gn_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> gn_out: array<f32>;
@group(0) @binding(4) var<uniform> gn_params: vec4<u32>; // size, rows, eps bits, mode

@compute @workgroup_size(64)
fn gated_rms_norm(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let row = wg.x;
    let size = gn_params.x;
    if (row >= gn_params.y) { return; }
    let off = row * size;
    var ss = 0.0;
    for (var i = lid; i < size; i += LA_WG) {
        let v = gn_x[off + i];
        ss += v * v;
    }
    let inv = 1.0 / sqrt(la_row_sum(lid, ss) / f32(size) + bitcast<f32>(gn_params.z));
    for (var i = lid; i < size; i += LA_WG) {
        var gate = 0.0;
        if (gn_params.w == 0u) { gate = la_silu(gn_z[off + i]); } else { gate = la_sigmoid(gn_z[off + i]); }
        gn_out[off + i] = gn_w[i] * (gn_x[off + i] * inv) * gate;
    }
}

// --- 4. Grouped RMSNorm with a (1 + w) weight ---
// The Qwen4MoeTextRMSNorm of the model: each row of `size` values is divided
// by its own root mean square and scaled by 1 + w. Row r reads the weights of
// group r % groups, so one token of a hyper-connection (4 rows of the hidden
// size) uses a weight of 4 * size values.
@group(0) @binding(0) var<storage, read> gr_x: array<f32>;
@group(0) @binding(1) var<storage, read> gr_w: array<f32>;
@group(0) @binding(2) var<storage, read_write> gr_out: array<f32>;
@group(0) @binding(3) var<uniform> gr_params: vec4<u32>; // size, rows, eps bits, groups

@compute @workgroup_size(64)
fn group_rms_norm(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let row = wg.x;
    let size = gr_params.x;
    if (row >= gr_params.y) { return; }
    let off = row * size;
    let w_off = (row % gr_params.w) * size;
    var ss = 0.0;
    for (var i = lid; i < size; i += LA_WG) {
        let v = gr_x[off + i];
        ss += v * v;
    }
    let inv = 1.0 / sqrt(la_row_sum(lid, ss) / f32(size) + bitcast<f32>(gr_params.z));
    for (var i = lid; i < size; i += LA_WG) {
        gr_out[off + i] = (gr_x[off + i] * inv) * (1.0 + gr_w[w_off + i]);
    }
}

// --- 5. Hyper-connection mix ---
// out[i] = mean over the G streams of up[g, i] * normed[g, i], with both
// inputs laid out [G, H].
@group(0) @binding(0) var<storage, read> hm_up: array<f32>;
@group(0) @binding(1) var<storage, read> hm_normed: array<f32>;
@group(0) @binding(2) var<storage, read_write> hm_out: array<f32>;
@group(0) @binding(3) var<uniform> hm_params: vec4<u32>; // H, G, 0, 0

@compute @workgroup_size(64)
fn hc_mix(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * LA_WG;
    let hidden = hm_params.x;
    if (i >= hidden) { return; }
    var sum = 0.0;
    for (var g = 0u; g < hm_params.y; g++) {
        sum += hm_up[g * hidden + i] * hm_normed[g * hidden + i];
    }
    hm_out[i] = sum / f32(hm_params.y);
}

// --- 6. Hyper-connection combine, and the broadcast scale of the n-gram gate ---
// hc_combine: out[g, i] = res[g, i] + scale * coef[g] * block[i], where the
// coefficient is the sigmoid of the injection projection and the scale is 2.
// group_scale: out[g, i] = scale * coef[g] * block[i].
@group(0) @binding(0) var<storage, read> hb_res: array<f32>;
@group(0) @binding(1) var<storage, read> hb_block: array<f32>;
@group(0) @binding(2) var<storage, read> hb_coef: array<f32>;
@group(0) @binding(3) var<storage, read_write> hb_out: array<f32>;
@group(0) @binding(4) var<uniform> hb_params: vec4<u32>; // H, G, scale bits, 0

@compute @workgroup_size(64)
fn hc_combine(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let n = gid.x + gid.y * nwg.x * LA_WG;
    let hidden = hb_params.x;
    if (n >= hidden * hb_params.y) { return; }
    let g = n / hidden;
    hb_out[n] = hb_res[n] + (bitcast<f32>(hb_params.z) * hb_coef[g]) * hb_block[n % hidden];
}

@group(0) @binding(0) var<storage, read> gs_block: array<f32>;
@group(0) @binding(1) var<storage, read> gs_coef: array<f32>;
@group(0) @binding(2) var<storage, read_write> gs_out: array<f32>;
@group(0) @binding(3) var<uniform> gs_params: vec4<u32>; // H, G, scale bits, 0

@compute @workgroup_size(64)
fn group_scale(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let n = gid.x + gid.y * nwg.x * LA_WG;
    let hidden = gs_params.x;
    if (n >= hidden * gs_params.y) { return; }
    gs_out[n] = (bitcast<f32>(gs_params.z) * gs_coef[n / hidden]) * gs_block[n % hidden];
}

// --- 7. The n-gram gate ---
// gate[g] = s(sum_i key[g, i] * query[g, i] / divisor), where s(x) =
// sqrt(max(|x|, 1e-6)) * sign(x) and the divisor is sqrt(H). One workgroup
// per stream g.
@group(0) @binding(0) var<storage, read> pg_key: array<f32>;
@group(0) @binding(1) var<storage, read> pg_query: array<f32>;
@group(0) @binding(2) var<storage, read_write> pg_out: array<f32>;
@group(0) @binding(3) var<uniform> pg_params: vec4<u32>; // H, G, divisor bits, 0

@compute @workgroup_size(64)
fn ple_gate(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let g = wg.x;
    let hidden = pg_params.x;
    if (g >= pg_params.y) { return; }
    var dot = 0.0;
    for (var i = lid; i < hidden; i += LA_WG) {
        dot += pg_key[g * hidden + i] * pg_query[g * hidden + i];
    }
    let gate = la_row_sum(lid, dot) / bitcast<f32>(pg_params.z);
    if (lid == 0u) {
        var sign = 0.0;
        if (gate > 0.0) { sign = 1.0; } else if (gate < 0.0) { sign = -1.0; }
        pg_out[g] = sqrt(max(abs(gate), 1e-6)) * sign;
    }
}
