// ============================================================================
// WHAT THE LAYERS OF DEEPSEEK-V4.1-FLASH HAVE AND NO OTHER MODEL'S
// ============================================================================
// The residual stream is DT_HC copies of a row. dt_mixes projects a row of the
// stream to the numbers that steer a sublayer: the weights that merge the copies
// (for the sublayer after this one), those of the sublayer's output in every copy,
// and the matrix that mixes the copies. dt_merge makes a sublayer's input of the
// copies, through its norm, and dt_spread adds the output to them.
//
// Attention has one key-value vector a position, which all heads share; a head
// reads the positions that a table names, in the window or in the pooled store.
// dt_turn is RoPE on the last values of a vector, dt_round the rounding of what the
// cache holds, dt_pool the pooling of the store, dt_scores the index that chooses
// from it. dt_lookup gates the rows of an n-gram table into the stream.

const DT_HC: u32 = 4u;
const DT_MIX: u32 = 24u; // (2 + DT_HC) * DT_HC numbers of a row of dt_mixes
const DT_THREADS: u32 = 128u;
const DT_NONE: u32 = 0xffffffffu; // an unused place of a table
const DT_STORE: u32 = 0x80000000u; // this bit: a position of the store
const DT_MOST: u32 = 1024u; // most positions a query reads

@group(0) @binding(0) var<uniform> dt: array<vec4<u32>, 2>;
@group(0) @binding(1) var<storage, read> dt_x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> dt_w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> dt_s: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> dt_f: array<f32>;
@group(0) @binding(5) var<storage, read> dt_g: array<f32>;
@group(0) @binding(6) var<storage, read> dt_at: array<u32>;
@group(0) @binding(7) var<storage, read_write> dt_out: array<f32>;
@group(0) @binding(8) var<storage, read_write> dt_h: array<vec4<f32>>;

var<workgroup> dt_part: array<vec4<f32>, 896>; // 7 a thread
var<workgroup> dt_sums: array<vec4<f32>, 7>;
var<workgroup> dt_red: array<vec4<f32>, DT_THREADS>;
var<workgroup> dt_score: array<f32, DT_MOST>;

fn dt_total(v: vec4<f32>) -> f32 {
    return (v.x + v.y) + (v.z + v.w);
}

// The sum of the threads' vectors.
fn dt_add_up(li: u32, v: vec4<f32>) -> vec4<f32> {
    dt_red[li] = v;
    workgroupBarrier();
    for (var s = DT_THREADS / 2u; s > 0u; s >>= 1u) {
        if (li < s) { dt_red[li] += dt_red[li + s]; }
        workgroupBarrier();
    }
    let all = dt_red[0];
    // The next call writes what the threads read here.
    workgroupBarrier();
    return all;
}

fn dt_sigmoid(v: vec4<f32>) -> vec4<f32> {
    return 1.0 / (1.0 + exp(-v));
}

fn dt_is_nan(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u;
}

// Runtime canonical qNaN bits built from dt[1].w (always 0) so SPIR-V never
// folds a compile-time OpConstant %float NaN.
fn dt_nan_bits() -> u32 {
    return 0x7fc00000u | (dt[1].w & 1u);
}

// Preserves NaN (canonical qNaN) and +/-inf in u32 domain after float ops.
fn dt_keep_non_finite(orig: f32, rounded: f32) -> f32 {
    let ob = bitcast<u32>(orig);
    let abs_b = ob & 0x7fffffffu;
    let is_nan = abs_b > 0x7f800000u;
    let is_inf = abs_b == 0x7f800000u;
    let keep = select(bitcast<u32>(rounded), ob, is_inf);
    return bitcast<f32>(select(keep, dt_nan_bits(), is_nan));
}

fn dt_finite_or_zero(v: vec4<f32>) -> vec4<f32> {
    let fx = select(0.0, v.x, (bitcast<u32>(v.x) & 0x7fffffffu) < 0x7f800000u);
    let fy = select(0.0, v.y, (bitcast<u32>(v.y) & 0x7fffffffu) < 0x7f800000u);
    let fz = select(0.0, v.z, (bitcast<u32>(v.z) & 0x7fffffffu) < 0x7f800000u);
    let fw = select(0.0, v.w, (bitcast<u32>(v.w) & 0x7fffffffu) < 0x7f800000u);
    return vec4<f32>(fx, fy, fz, fw);
}

// dt: rows, vec4s of a row of the stream (all copies), rounds of the mixing, 0;
// bits of the epsilon of the mean square and of the mixing's.
// dt_x: the stream [rows, copies, dim]; dt_w: the projection [DT_MIX, copies * dim];
// dt_f: 3 scales, 0, DT_MIX offsets; dt_out: [rows, DT_MIX].
@compute @workgroup_size(128)
fn dt_mixes(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let row = wg.x + wg.y * nwg.x;
    if (row >= dt[0].x) { return; } // uniform: the whole workgroup exits
    let width = dt[0].y;
    var sums: array<f32, DT_MIX>;
    var squares = 0.0;
    for (var c = li; c < width; c += DT_THREADS) {
        let x = dt_x[row * width + c];
        squares += dot(x, x);
        for (var m = 0u; m < DT_MIX; m++) { sums[m] += dot(x, dt_w[m * width + c]); }
    }
    for (var v = 0u; v < 6u; v++) {
        dt_part[li * 7u + v] = vec4<f32>(sums[4u * v], sums[4u * v + 1u], sums[4u * v + 2u], sums[4u * v + 3u]);
    }
    dt_part[li * 7u + 6u] = vec4<f32>(squares, 0.0, 0.0, 0.0);
    workgroupBarrier();
    if (li < 7u) {
        var all = vec4<f32>();
        for (var i = 0u; i < DT_THREADS; i++) { all += dt_part[i * 7u + li]; }
        dt_sums[li] = all;
    }
    workgroupBarrier();
    if (li != 0u) { return; }

    let norm = inverseSqrt(dt_sums[6].x / f32(4u * width) + bitcast<f32>(dt[1].x));
    let eps = bitcast<f32>(dt[1].y);
    var m: array<vec4<f32>, 6>;
    for (var v = 0u; v < 6u; v++) {
        let base = vec4<f32>(dt_f[4u + 4u * v], dt_f[5u + 4u * v], dt_f[6u + 4u * v], dt_f[7u + 4u * v]);
        m[v] = dt_sums[v] * norm * dt_f[min(v, 2u)] + base;
    }
    m[0] = dt_sigmoid(m[0]) + eps;
    m[1] = 2.0 * dt_sigmoid(m[1]);
    // The matrix: rows a softmax, then columns and rows in turn made to add up to 1.
    var c: array<vec4<f32>, DT_HC>;
    for (var j = 0u; j < DT_HC; j++) {
        let v = m[2u + j];
        let e = exp(v - max(max(v.x, v.y), max(v.z, v.w)));
        c[j] = e / dt_total(e) + eps;
    }
    for (var round = 0u; round < dt[0].z; round++) {
        if (round > 0u) {
            for (var j = 0u; j < DT_HC; j++) { c[j] = c[j] / (dt_total(c[j]) + eps); }
        }
        let columns = (c[0] + c[1]) + (c[2] + c[3]) + eps;
        for (var j = 0u; j < DT_HC; j++) { c[j] = c[j] / columns; }
    }
    for (var j = 0u; j < DT_HC; j++) { m[2u + j] = c[j]; }
    for (var v = 0u; v < 6u; v++) {
        let at = row * DT_MIX + 4u * v;
        dt_out[at] = m[v].x;
        dt_out[at + 1u] = m[v].y;
        dt_out[at + 2u] = m[v].z;
        dt_out[at + 3u] = m[v].w;
    }
}

// dt: rows, vec4s of a copy, 0, 0; bits of the epsilon.
// dt_x: the stream; dt_w: the norm's weights [dim]; dt_f: the numbers of dt_mixes,
// whose first DT_HC merge the copies; dt_h: [rows, dim].
@compute @workgroup_size(128)
fn dt_merge(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let row = wg.x + wg.y * nwg.x;
    if (row >= dt[0].x) { return; }
    let width = dt[0].y;
    let at = row * DT_MIX;
    var squares = 0.0;
    for (var c = li; c < width; c += DT_THREADS) {
        var x = vec4<f32>();
        for (var k = 0u; k < DT_HC; k++) { x += dt_f[at + k] * dt_x[(row * DT_HC + k) * width + c]; }
        dt_h[row * width + c] = x;
        squares += dot(x, x);
    }
    let all = dt_add_up(li, vec4<f32>(squares, 0.0, 0.0, 0.0)).x;
    let norm = inverseSqrt(all / f32(4u * width) + bitcast<f32>(dt[1].x));
    for (var c = li; c < width; c += DT_THREADS) { dt_h[row * width + c] *= norm * dt_w[c]; }
}

// dt: rows, vec4s of a copy, 0, 0.
// dt_x: a sublayer's output [rows, dim]; dt_f: the numbers of dt_mixes; dt_h: the
// stream, in place.
@compute @workgroup_size(64)
fn dt_spread(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = id.x + id.y * nwg.x * 64u;
    let width = dt[0].y;
    if (i >= dt[0].x * width) { return; }
    let row = i / width;
    let c = i % width;
    let at = row * DT_MIX;
    let x = dt_x[i];
    var old: array<vec4<f32>, DT_HC>;
    for (var j = 0u; j < DT_HC; j++) { old[j] = dt_h[(row * DT_HC + j) * width + c]; }
    for (var k = 0u; k < DT_HC; k++) {
        var new_ = dt_f[at + DT_HC + k] * x;
        for (var j = 0u; j < DT_HC; j++) { new_ += dt_f[at + 2u * DT_HC + j * DT_HC + k] * old[j]; }
        dt_h[(row * DT_HC + k) * width + c] = new_;
    }
}

// dt: rows, vectors of a row, values of a vector, turned values at its end; 1 to turn
// back. dt_f: a cosine and a sine for each pair of a row; dt_out: the vectors, in place.
@compute @workgroup_size(64)
fn dt_turn(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = id.x + id.y * nwg.x * 64u;
    let pairs = dt[0].w / 2u;
    if (i >= dt[0].x * dt[0].y * pairs) { return; }
    let vector = i / pairs;
    let pair = i % pairs;
    let angle = 2u * (vector / dt[0].y * pairs + pair);
    let at = (vector + 1u) * dt[0].z - dt[0].w + 2u * pair;
    let c = dt_f[angle];
    let s = select(dt_f[angle + 1u], -dt_f[angle + 1u], dt[1].x == 1u);
    let a = dt_out[at];
    let b = dt_out[at + 1u];
    dt_out[at] = a * c - b * s;
    dt_out[at + 1u] = a * s + b * c;
}

fn dt_value(at: u32, width: u32, c: u32) -> vec4<f32> {
    if ((at & DT_STORE) != 0u) { return dt_s[(at & ~DT_STORE) * width + c]; }
    return dt_w[at * width + c];
}

// dt: rows, heads, vec4s of a head, places of a row of the table; bits of the scale.
// dt_x: the queries [rows, heads, head_dim]; dt_w and dt_s: the keys, which are the
// values too, of the window and of the store [positions, head_dim]; dt_f: the sink of
// each head; dt_at: the positions that a row reads [rows, places]; dt_h: the output.
@compute @workgroup_size(128)
fn dt_attend(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let head = wg.x;
    let row = wg.y + wg.z * nwg.y;
    if (row >= dt[0].x) { return; } // uniform: the whole workgroup exits
    let width = dt[0].z;
    let places = dt[0].w;
    let q0 = (row * dt[0].y + head) * width;
    let sink = dt_f[head];
    var most = sink;
    var has_nan = select(0.0, 1.0, dt_is_nan(sink));
    for (var p = li; p < places; p += DT_THREADS) {
        let at = dt_at[row * places + p];
        var s = 0.0;
        if (at != DT_NONE) {
            for (var c = 0u; c < width; c++) { s += dot(dt_x[q0 + c], dt_value(at, width, c)); }
            s *= bitcast<f32>(dt[1].x);
            if (dt_is_nan(s)) {
                has_nan = 1.0;
            } else {
                most = select(max(most, s), s, dt_is_nan(most));
            }
        }
        dt_score[p] = s;
    }
    dt_red[li] = vec4<f32>(most, has_nan, 0.0, 0.0);
    workgroupBarrier();
    for (var s = DT_THREADS / 2u; s > 0u; s >>= 1u) {
        if (li < s) {
            dt_red[li].x = max(dt_red[li].x, dt_red[li + s].x);
            dt_red[li].y = max(dt_red[li].y, dt_red[li + s].y);
        }
        workgroupBarrier();
    }
    let top = dt_red[0].x;
    let any_nan = dt_red[0].y > 0.0;
    workgroupBarrier();
    var sum = 0.0;
    for (var p = li; p < places; p += DT_THREADS) {
        let at = dt_at[row * places + p];
        let e = select(0.0, exp(dt_score[p] - top), at != DT_NONE);
        dt_score[p] = e;
        sum += e;
    }
    let all = dt_add_up(li, vec4<f32>(sum, 0.0, 0.0, 0.0)).x + exp(sink - top);
    let poison = any_nan || dt_is_nan(all);
    let nan_u = dt_nan_bits();
    for (var c = li; c < width; c += DT_THREADS) {
        var o = vec4<f32>();
        for (var p = 0u; p < places; p++) {
            let at = dt_at[row * places + p];
            if (at != DT_NONE) {
                let e = dt_score[p];
                if (!(e == 0.0)) { o += e * dt_value(at, width, c); }
            }
        }
        let raw = o / all;
        dt_h[q0 + c] = vec4<f32>(
            bitcast<f32>(select(bitcast<u32>(raw.x), nan_u, poison || dt_is_nan(raw.x))),
            bitcast<f32>(select(bitcast<u32>(raw.y), nan_u, poison || dt_is_nan(raw.y))),
            bitcast<f32>(select(bitcast<u32>(raw.z), nan_u, poison || dt_is_nan(raw.z))),
            bitcast<f32>(select(bitcast<u32>(raw.w), nan_u, poison || dt_is_nan(raw.w))),
        );
    }
}

fn dt_pow2(e: vec4<i32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(vec4<u32>(e + 127) << vec4<u32>(23u));
}

// The exponent of a value, -127 for 0.
fn dt_exponent(v: vec4<f32>) -> vec4<i32> {
    return vec4<i32>((bitcast<vec4<u32>>(v) >> vec4<u32>(23u)) & vec4<u32>(0xffu)) - 127;
}

// 2^ceil(log2(v)) of a positive value, as its exponent.
fn dt_exponent_above(v: f32) -> i32 {
    let more = select(0, 1, (bitcast<u32>(v) & 0x7fffffu) != 0u);
    return dt_exponent(vec4<f32>(v)).x + more;
}

// The nearest FP8 value (E4M3) of |v| <= 448, ties to the even code.
fn dt_e4m3(v: vec4<f32>) -> vec4<f32> {
    let a = abs(v);
    let e = max(dt_exponent(a), vec4<i32>(-6));
    return sign(v) * round(a * dt_pow2(3 - e)) * dt_pow2(e - 3);
}

// The nearest FP4 value (E2M1) of |v| <= 6.
fn dt_e2m1(v: vec4<f32>) -> vec4<f32> {
    let a = abs(v);
    let e = clamp(dt_exponent(a), vec4<i32>(0), vec4<i32>(2));
    return sign(v) * round(a * dt_pow2(1 - e)) * dt_pow2(e - 1);
}

// dt: groups, vec4s of a group, the format: 0 FP8 with a power of two for a scale, 1 FP4
// with one, 2 FP4 with an FP8 value. dt_h: the values, in place.
@compute @workgroup_size(64)
fn dt_round(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let group = id.x + id.y * nwg.x * 64u;
    if (group >= dt[0].x) { return; }
    let size = dt[0].y;
    var most = vec4<f32>();
    for (var i = 0u; i < size; i++) {
        most = max(most, abs(dt_finite_or_zero(dt_h[group * size + i])));
    }
    let top = max(max(most.x, most.y), max(most.z, most.w));
    if (dt[0].z == 0u) {
        let e = dt_exponent_above(max(top, 1e-4) * (1.0 / 448.0));
        let up = dt_pow2(vec4<i32>(e));
        let down = dt_pow2(vec4<i32>(-e));
        for (var i = 0u; i < size; i++) {
            let orig = dt_h[group * size + i];
            let fin = dt_finite_or_zero(orig);
            let v = clamp(fin * down, vec4<f32>(-448.0), vec4<f32>(448.0));
            let r = dt_e4m3(v) * up;
            dt_h[group * size + i] = vec4<f32>(
                dt_keep_non_finite(orig.x, r.x),
                dt_keep_non_finite(orig.y, r.y),
                dt_keep_non_finite(orig.z, r.z),
                dt_keep_non_finite(orig.w, r.w),
            );
        }
        return;
    }
    var scale = 0.0;
    if (dt[0].z == 1u) {
        // 6 * 2^-126, the least that keeps the scale a normal number.
        scale = dt_pow2(vec4<i32>(dt_exponent_above(max(top, 7.0532e-38) * (1.0 / 6.0)))).x;
    } else {
        scale = dt_e4m3(vec4<f32>(min(max(top, 0.01171875) / 6.0, 448.0))).x;
    }
    for (var i = 0u; i < size; i++) {
        let orig = dt_h[group * size + i];
        let fin = dt_finite_or_zero(orig);
        let v = clamp(fin / scale, vec4<f32>(-6.0), vec4<f32>(6.0));
        let r = dt_e2m1(v) * scale;
        dt_h[group * size + i] = vec4<f32>(
            dt_keep_non_finite(orig.x, r.x),
            dt_keep_non_finite(orig.y, r.y),
            dt_keep_non_finite(orig.z, r.z),
            dt_keep_non_finite(orig.w, r.w),
        );
    }
}

// dt: rows, heads, vec4s of a head, positions of the store.
// dt_x: the index queries [rows, heads, dim]; dt_w: the index keys [positions, dim];
// dt_f: the weight of each head in a row; dt_out: the scores [rows, positions].
@compute @workgroup_size(64)
fn dt_scores(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = id.x + id.y * nwg.x * 64u;
    if (i >= dt[0].x * dt[0].w) { return; }
    let row = i / dt[0].w;
    let key = (i % dt[0].w) * dt[0].z;
    var score = 0.0;
    var has_nan = false;
    for (var h = 0u; h < dt[0].y; h++) {
        let q = (row * dt[0].y + h) * dt[0].z;
        var s = 0.0;
        for (var c = 0u; c < dt[0].z; c++) { s += dot(dt_x[q + c], dt_w[key + c]); }
        let w = dt_f[row * dt[0].y + h];
        if (dt_is_nan(s) || dt_is_nan(w)) {
            has_nan = true;
        }
        score += max(s, 0.0) * w;
    }
    let out_nan = has_nan || dt_is_nan(score);
    dt_out[i] = bitcast<f32>(select(bitcast<u32>(score), dt_nan_bits(), out_nan));
}

// dt: groups, rows of a group, values of a row, 0.
// dt_f: values and dt_g: their gates [groups * rows, dim]; dt_out: [groups, dim], the
// values weighed by the softmax of their gates, value by value.
@compute @workgroup_size(64)
fn dt_pool(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = id.x + id.y * nwg.x * 64u;
    let dim = dt[0].z;
    if (i >= dt[0].x * dim) { return; }
    let first = (i / dim) * dt[0].y * dim + i % dim;
    var top = dt_g[first];
    for (var r = 1u; r < dt[0].y; r++) { top = max(top, dt_g[first + r * dim]); }
    var sum = 0.0;
    var all = 0.0;
    for (var r = 0u; r < dt[0].y; r++) {
        let e = exp(dt_g[first + r * dim] - top);
        sum += e;
        all += e * dt_f[first + r * dim];
    }
    dt_out[i] = all / sum;
}

// dt: rows, vec4s of a copy, 0, 0; bits of the epsilon.
// dt_x: [rows, copies + 1, dim], a key for each copy and one value; dt_w: the weights of
// the match [copies, dim]; dt_h: the stream, in place.
@compute @workgroup_size(128)
fn dt_lookup(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let copy = wg.x;
    let row = wg.y + wg.z * nwg.y;
    if (row >= dt[0].x) { return; } // uniform: the whole workgroup exits
    let width = dt[0].y;
    let h0 = (row * DT_HC + copy) * width;
    let key0 = (row * (DT_HC + 1u) + copy) * width;
    let value0 = (row * (DT_HC + 1u) + DT_HC) * width;
    var sums = vec4<f32>();
    for (var c = li; c < width; c += DT_THREADS) {
        let h = dt_h[h0 + c];
        let key = dt_x[key0 + c];
        sums += vec4<f32>(dot(h * dt_w[copy * width + c], key), dot(h, h), dot(key, key), 0.0);
    }
    let all = dt_add_up(li, sums);
    let n = f32(4u * width);
    let eps = bitcast<f32>(dt[1].x);
    let match_ = all.x * inverseSqrt(all.y / n + eps) * inverseSqrt(all.z / n + eps) * inverseSqrt(n);
    let match_nan = dt_is_nan(match_);
    let root = sqrt(max(abs(match_), 1e-6));
    let gate = 1.0 / (1.0 + exp(-select(root, -root, match_ < 0.0)));
    let nan_u = dt_nan_bits();
    for (var c = li; c < width; c += DT_THREADS) {
        let updated = dt_h[h0 + c] + gate * dt_x[value0 + c];
        dt_h[h0 + c] = vec4<f32>(
            bitcast<f32>(select(bitcast<u32>(updated.x), nan_u, match_nan || dt_is_nan(updated.x))),
            bitcast<f32>(select(bitcast<u32>(updated.y), nan_u, match_nan || dt_is_nan(updated.y))),
            bitcast<f32>(select(bitcast<u32>(updated.z), nan_u, match_nan || dt_is_nan(updated.z))),
            bitcast<f32>(select(bitcast<u32>(updated.w), nan_u, match_nan || dt_is_nan(updated.w))),
        );
    }
}
