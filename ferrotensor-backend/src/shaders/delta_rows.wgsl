// ============================================================================
// GATED DELTANET FOR THE ROWS OF MANY SEQUENCES
// ============================================================================
// The rows of a step belong to any number of sequences, one sequence after the
// other, and each sequence has places of its own in the two tensors that a layer
// keeps: the last inputs of its convolution and its recurrent matrices. A table from
// the host says of every sequence [first row, rows, the place of its state before them
// or DR_NONE when it starts here, the place for its state after them], so that a step
// can run again. The arithmetic is f32.
//
// delta_rows.rs writes the constants, and the lines that go through a column of the
// state: a thread holds its column in registers from the first row of its sequence to
// the last, so a prompt reads and writes the state once and not once a token.

%DR_SHAPE%
const DR_NONE: u32 = 0xffffffffu;

fn dr_silu(x: vec4<f32>) -> vec4<f32> {
    return x / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-80.0), vec4<f32>(80.0))));
}

fn dr_sigmoid(x: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-80.0), vec4<f32>(80.0))));
}

// --- 1. The causal convolution of every channel, then silu ---
// out[t][c] = silu(sum_k w[k][c] x[t - (DR_TAPS - 1) + k][c])
@group(0) @binding(0) var<storage, read> dc_x: array<vec4<f32>>; // [rows, channels]
@group(0) @binding(1) var<storage, read> dc_w: array<vec4<f32>>; // [DR_TAPS, channels]
@group(0) @binding(2) var<storage, read_write> dc_state: array<vec4<f32>>; // [places, DR_TAPS - 1, channels], the oldest input first
@group(0) @binding(3) var<storage, read_write> dc_out: array<vec4<f32>>; // [rows, channels]
@group(0) @binding(4) var<storage, read> dc_table: array<vec4<u32>>;
@group(0) @binding(5) var<uniform> dc_params: vec4<u32>; // channels / 4

// One workgroup per 256 channels of a sequence.
@compute @workgroup_size(64)
fn delta_conv(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let channels = dc_params.x;
    let c = wg.x * 64u + lid;
    if (c >= channels) { return; }
    let own = dc_table[wg.y];
    let fresh = own.z == DR_NONE;
    let state = select(own.z, own.w, fresh) * (DR_TAPS - 1u) * channels + c;
    let after = own.w * (DR_TAPS - 1u) * channels + c;
    var w: array<vec4<f32>, DR_TAPS>;
    // The inputs that the convolution sees, the oldest first.
    var past: array<vec4<f32>, DR_TAPS>;
    for (var k = 0u; k < DR_TAPS; k++) { w[k] = dc_w[k * channels + c]; }
    for (var k = 1u; k < DR_TAPS; k++) {
        past[k] = select(dc_state[state + (k - 1u) * channels], vec4<f32>(0.0), fresh);
    }
    for (var t = own.x; t < own.x + own.y; t++) {
        for (var k = 1u; k < DR_TAPS; k++) { past[k - 1u] = past[k]; }
        past[DR_TAPS - 1u] = dc_x[t * channels + c];
        var sum = vec4<f32>(0.0);
        for (var k = 0u; k < DR_TAPS; k++) { sum += w[k] * past[k]; }
        dc_out[t * channels + c] = dr_silu(sum);
    }
    for (var k = 1u; k < DR_TAPS; k++) { dc_state[after + (k - 1u) * channels] = past[k]; }
}

// --- 2. The gated delta rule ---
// Per value head and row, with the state S of shape [DR_VALUES, DR_K4 * 4], its
// key k and query q of length 1 and its value v:
//   S = S * exp(-a_head * softplus(a + dt_head))
//   S[j] += sigmoid(b) (v[j] - S[j] . k) k
//   out[j] = S[j] . q / sqrt(length of k)
@group(0) @binding(0) var<storage, read> dd_qkv: array<vec4<f32>>; // [rows, q of the key heads, their k, v of the value heads]
@group(0) @binding(1) var<storage, read> dd_ba: array<f32>; // [rows, 2, value heads]: b, then a
@group(0) @binding(2) var<storage, read> dd_heads: array<f32>; // [2, value heads]: a_head, then dt_head
@group(0) @binding(3) var<storage, read_write> dd_state: array<vec4<f32>>; // [places, value heads, DR_VALUES, DR_K4]
@group(0) @binding(4) var<storage, read_write> dd_out: array<f32>; // [rows, value heads, DR_VALUES]
@group(0) @binding(5) var<storage, read> dd_table: array<vec4<u32>>;
@group(0) @binding(6) var<uniform> dd_params: array<vec4<u32>, 2>; // [value heads, key heads, bits of 1 / sqrt(length of k), 0]

// Rows whose keys and queries are in workgroup memory at once.
const DD_ROWS: u32 = 8u;
const DD_BLOCKS: u32 = (DR_VALUES + 63u) / 64u;

var<workgroup> dd_k: array<vec4<f32>, DD_ROWS * DR_K4>;
var<workgroup> dd_q: array<vec4<f32>, DD_ROWS * DR_K4>;
// What makes the key and the query of a row have length 1.
var<workgroup> dd_unit: array<vec2<f32>, DD_ROWS>;

// One workgroup per 64 values of a head of a sequence; a thread has one of them.
@compute @workgroup_size(64)
fn delta_rule(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let heads = dd_params[0].x;
    let key_heads = dd_params[0].y;
    let h = wg.x / DD_BLOCKS;
    let j = (wg.x % DD_BLOCKS) * 64u + lid;
    let key_head = h / (heads / key_heads);
    let own = dd_table[wg.y];
    // vec4s of a row of qkv.
    let width = 2u * key_heads * DR_K4 + heads * (DR_VALUES / 4u);
    let v_at = 2u * key_heads * DR_K4 + (h * DR_VALUES + j) / 4u;
    let mine = j < DR_VALUES;
    let column = h * DR_VALUES + min(j, DR_VALUES - 1u);
    let fresh = own.z == DR_NONE;
    let at = (select(own.z, own.w, fresh) * heads * DR_VALUES + column) * DR_K4;
    let after = (own.w * heads * DR_VALUES + column) * DR_K4;
%DR_LOAD%
    for (var t0 = 0u; t0 < own.y; t0 += DD_ROWS) {
        for (var i = lid; i < DD_ROWS * DR_K4; i += 64u) {
            let t = i / DR_K4;
            var q = vec4<f32>(0.0);
            var k = vec4<f32>(0.0);
            if (t0 + t < own.y) {
                let row = (own.x + t0 + t) * width + i % DR_K4;
                q = dd_qkv[row + key_head * DR_K4];
                k = dd_qkv[row + (key_heads + key_head) * DR_K4];
            }
            dd_q[i] = q;
            dd_k[i] = k;
        }
        workgroupBarrier();
        if (lid < DD_ROWS) {
            var kk = 0.0;
            var qq = 0.0;
            for (var n = 0u; n < DR_K4; n++) {
                let k = dd_k[lid * DR_K4 + n];
                let q = dd_q[lid * DR_K4 + n];
                kk += dot(k, k);
                qq += dot(q, q);
            }
            dd_unit[lid] = inverseSqrt(vec2<f32>(kk, qq) + 1.0e-6);
        }
        workgroupBarrier();
        for (var t = 0u; t < DD_ROWS; t++) {
            if (mine && t0 + t < own.y) {
                let row = own.x + t0 + t;
                let unit = dd_unit[t];
                let a = dd_ba[(2u * row + 1u) * heads + h] + dd_heads[heads + h];
                let decay = exp(-dd_heads[h] * (max(a, 0.0) + log(1.0 + exp(-abs(a)))));
                let beta = 1.0 / (1.0 + exp(-dd_ba[2u * row * heads + h]));
                let base = t * DR_K4;
                var seen = 0.0;
%DR_SEEN%
                let v = dd_qkv[row * width + v_at][j & 3u];
                let change = beta * (v - decay * unit.x * seen) * unit.x;
                var out = 0.0;
%DR_STEP%
                dd_out[(row * heads + h) * DR_VALUES + j] = out * unit.y * bitcast<f32>(dd_params[0].z);
            }
        }
        workgroupBarrier();
    }
    if (mine) {
%DR_STORE%
    }
}

// --- 3. The norm of a head with its gate ---
// out[j] = w[j] x[j] / sqrt(mean(x^2) + eps) * gate(z[j])
@group(0) @binding(0) var<storage, read> dn_x: array<vec4<f32>>; // [rows, value heads, DR_VALUES]
@group(0) @binding(1) var<storage, read> dn_z: array<vec4<f32>>; // the same
@group(0) @binding(2) var<storage, read> dn_w: array<vec4<f32>>; // [DR_VALUES]
@group(0) @binding(3) var<storage, read_write> dn_out: array<vec4<f32>>;
@group(0) @binding(4) var<uniform> dn_params: vec4<u32>; // value heads, bits of eps, gate_act (0 = silu, 1 = sigmoid), 0

const DN_V4: u32 = DR_VALUES / 4u;
var<workgroup> dn_sum: array<f32, 32>;

// One workgroup per head of a row.
@compute @workgroup_size(32)
fn delta_norm(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let at = (wg.y * dn_params.x + wg.x) * DN_V4;
    var sum = 0.0;
    for (var i = lid; i < DN_V4; i += 32u) {
        let x = dn_x[at + i];
        sum += dot(x, x);
    }
    dn_sum[lid] = sum;
    workgroupBarrier();
    var all = 0.0;
    for (var i = 0u; i < 32u; i++) { all += dn_sum[i]; }
    let scale = inverseSqrt(all / f32(DR_VALUES) + bitcast<f32>(dn_params.y));
    for (var i = lid; i < DN_V4; i += 32u) {
        let z = dn_z[at + i];
        let gate = select(dr_silu(z), dr_sigmoid(z), dn_params.z != 0u);
        dn_out[at + i] = dn_w[i] * dn_x[at + i] * scale * gate;
    }
}
