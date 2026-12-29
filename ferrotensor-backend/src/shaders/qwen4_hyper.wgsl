// ============================================================================
// THE HYPER-CONNECTIONS OF QWEN4 IN THREE DISPATCHES
// ============================================================================
// One module of the decode step: 4 streams of 2048 values, a low rank of 256,
// 4-bit down and up matrices with groups of 64, an f16 injection matrix.
//
//   hyper_norm  streams = res + scale * coef * block      (of the module before)
//               u = streams * (1 + w), and the sums of squares of each stream
//   hyper_down  n = u / rms, low = silu(down n), coef = sigmoid(inject n)
//   hyper_up    out = mean over the streams of sigmoid(up low) * n
//
// Dividing by the rms moves from the norm to its two readers, so the norm needs
// one pass and no barrier. hyper_up writes the 2048 values the block reads and
// not the 8192 gates. engine/qwen4_step.rs fills the %MARKERS%: with nothing, or
// with a second write of out and coef into rows that the caller keeps.
// Workgroup y is the token: every token has the bits of a
// call of its own. A simdgroup is 32 threads: engine/matvec_q4_fast.rs says
// which devices run these kernels.
//
// The buffer u holds HY_U vec4s a token: 2048 of values, then 64 partial sums of
// squares. The buffer low holds HY_LOW: 64 of values, then 1 / rms per stream.
// A 4-bit matrix is [rows][columns] codes, eight to a word, then one
// (scale, min) f16 word per 64 codes.

const HY_U: u32 = 2112u;
const HY_LOW: u32 = 65u;
const HY_SCALES: u32 = 262144u; // 8192 * 256 / 8 words of codes
const HY_MASK: vec4<u32> = vec4<u32>(0xFu, 0xF0u, 0xF00u, 0xF000u);
const HY_SHRINK: vec4<f32> = vec4<f32>(1.0, 0.0625, 0.00390625, 0.000244140625);

// The sum of code * x over 32 codes. The codes keep their place in the word
// (code * 16^e), so x comes divided by 16^e: a and b hold x * HY_SHRINK.
fn hy_dot(w: vec4<u32>, a: mat4x4<f32>, b: mat4x4<f32>) -> f32 {
    return dot(vec4<f32>(vec4<u32>(w.x) & HY_MASK), a[0])
        + dot(vec4<f32>(vec4<u32>(w.x >> 16u) & HY_MASK), a[1])
        + dot(vec4<f32>(vec4<u32>(w.y) & HY_MASK), a[2])
        + dot(vec4<f32>(vec4<u32>(w.y >> 16u) & HY_MASK), a[3])
        + dot(vec4<f32>(vec4<u32>(w.z) & HY_MASK), b[0])
        + dot(vec4<f32>(vec4<u32>(w.z >> 16u) & HY_MASK), b[1])
        + dot(vec4<f32>(vec4<u32>(w.w) & HY_MASK), b[2])
        + dot(vec4<f32>(vec4<u32>(w.w >> 16u) & HY_MASK), b[3]);
}

@group(0) @binding(0) var<storage, read> hn_res: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> hn_block: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> hn_coef: array<f32>;
@group(0) @binding(3) var<storage, read> hn_w: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> hn_streams: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> hn_u: array<vec4<f32>>;
@group(0) @binding(6) var<uniform> hn_params: vec4<u32>; // 1 to combine, scale bits

// A workgroup is one simdgroup, so its sum covers one vec4 of 32 values however
// the threads are numbered inside it.
@compute @workgroup_size(32)
fn hyper_norm(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
) {
    let e = gid.x;
    let t = gid.y;
    let g = e >> 9u;
    var x = hn_res[t * 2048u + e];
    if (hn_params.x == 1u) {
        x += (bitcast<f32>(hn_params.y) * hn_coef[t * 4u + g]) * hn_block[t * 512u + (e & 511u)];
        hn_streams[t * 2048u + e] = x;
    }
    hn_u[t * HY_U + e] = x * (1.0 + hn_w[e]);
    let ss = subgroupAdd(dot(x, x));
    // One vec4 a sum: two simdgroups never write into the same vec4.
    if (sg_id == 0u) { hn_u[t * HY_U + 2048u + (e >> 5u)] = vec4<f32>(ss); }
}

@group(0) @binding(0) var<storage, read> hd_u: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> hd_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> hd_scale: array<u32>;
@group(0) @binding(3) var<storage, read> hd_inject: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> hd_low: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> hd_coef: array<f32>;
@group(0) @binding(6) var<uniform> hd_params: vec4<u32>; // eps bits, first kept row
%DOWN_BINDINGS%

// Workgroups 0..64 take 4 rows of the down matrix each, 64..68 one row of the
// injection matrix.
@compute @workgroup_size(32)
fn hyper_down(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let t = wg.y;
    let ub = t * HY_U;
    var part = vec4<f32>(0.0);
    part[lane >> 3u] = hd_u[ub + 2048u + lane * 2u].x + hd_u[ub + 2049u + lane * 2u].x;
    let inv = 1.0 / sqrt(subgroupAdd(part) / 2048.0 + bitcast<f32>(hd_params.x));
    if (wg.x < 64u) {
        var acc = vec4<f32>(0.0);
        for (var i = lane * 32u; i < 8192u; i += 1024u) {
            let n = inv[i >> 11u];
            let b = ub + (i >> 2u);
            let p = mat4x4<f32>(hd_u[b], hd_u[b + 1u], hd_u[b + 2u], hd_u[b + 3u]) * n;
            let q = mat4x4<f32>(hd_u[b + 4u], hd_u[b + 5u], hd_u[b + 6u], hd_u[b + 7u]) * n;
            let sum = dot(p[0] + p[1] + p[2] + p[3] + q[0] + q[1] + q[2] + q[3], vec4<f32>(1.0));
            let ps = mat4x4<f32>(p[0] * HY_SHRINK, p[1] * HY_SHRINK, p[2] * HY_SHRINK, p[3] * HY_SHRINK);
            let qs = mat4x4<f32>(q[0] * HY_SHRINK, q[1] * HY_SHRINK, q[2] * HY_SHRINK, q[3] * HY_SHRINK);
            {
                let at = (wg.x * 4u + 0u) * 8192u + i;
                let sm = unpack2x16float(hd_scale[HY_SCALES + (at >> 6u)]);
                acc.x += sm.x * hy_dot(hd_w[at >> 5u], ps, qs) + sm.y * sum;
            }
            {
                let at = (wg.x * 4u + 1u) * 8192u + i;
                let sm = unpack2x16float(hd_scale[HY_SCALES + (at >> 6u)]);
                acc.y += sm.x * hy_dot(hd_w[at >> 5u], ps, qs) + sm.y * sum;
            }
            {
                let at = (wg.x * 4u + 2u) * 8192u + i;
                let sm = unpack2x16float(hd_scale[HY_SCALES + (at >> 6u)]);
                acc.z += sm.x * hy_dot(hd_w[at >> 5u], ps, qs) + sm.y * sum;
            }
            {
                let at = (wg.x * 4u + 3u) * 8192u + i;
                let sm = unpack2x16float(hd_scale[HY_SCALES + (at >> 6u)]);
                acc.w += sm.x * hy_dot(hd_w[at >> 5u], ps, qs) + sm.y * sum;
            }
        }
        let s = subgroupAdd(acc);
        if (lane == 0u) { hd_low[t * HY_LOW + wg.x] = s / (1.0 + exp(-s)); }
        if (lane == 0u && wg.x == 0u) { hd_low[t * HY_LOW + 64u] = inv; }
    } else {
        let g = wg.x - 64u;
        var acc = 0.0;
        for (var i = lane; i < 2048u; i += 32u) {
            let h = hd_inject[g * 2048u + i];
            acc += dot(vec4<f32>(unpack2x16float(h.x), unpack2x16float(h.y)), hd_u[ub + i]) * inv[i >> 9u];
        }
        let s = subgroupAdd(acc);
        if (lane == 0u) { hd_coef[t * 4u + g] = 1.0 / (1.0 + exp(-s)); %KEEP_COEF% }
    }
}

@group(0) @binding(0) var<storage, read> hu_low: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> hu_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> hu_scale: array<u32>;
@group(0) @binding(3) var<storage, read> hu_u: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> hu_out: array<vec4<f32>>;
%UP_BINDINGS%

// A simdgroup makes 8 of the 2048 values, as two vec4s: for each stream it needs
// 8 rows of the up matrix, 4 at a time, and 8 threads share the 256 codes of a row.
@compute @workgroup_size(64)
fn hyper_up(
    @builtin(subgroup_invocation_id) lane: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let first = (wg.x * 2u + sg) * 2u;
    let b = lane & 7u;
    let e = lane >> 3u;
    let lb = wg.y * HY_LOW;
    let l = lb + b * 8u;
    let inv = hu_low[lb + 64u];
    let mine = select(vec4<f32>(0.0), vec4<f32>(1.0), vec4<u32>(0u, 1u, 2u, 3u) == vec4<u32>(e));
    let p = mat4x4<f32>(hu_low[l], hu_low[l + 1u], hu_low[l + 2u], hu_low[l + 3u]);
    let q = mat4x4<f32>(hu_low[l + 4u], hu_low[l + 5u], hu_low[l + 6u], hu_low[l + 7u]);
    let sum = dot(p[0] + p[1] + p[2] + p[3] + q[0] + q[1] + q[2] + q[3], vec4<f32>(1.0));
    let ps = mat4x4<f32>(p[0] * HY_SHRINK, p[1] * HY_SHRINK, p[2] * HY_SHRINK, p[3] * HY_SHRINK);
    let qs = mat4x4<f32>(q[0] * HY_SHRINK, q[1] * HY_SHRINK, q[2] * HY_SHRINK, q[3] * HY_SHRINK);
    {
        let i = first + 0u;
        var mix = vec4<f32>(0.0);
        {
            let row = 0u + i * 4u + e;
            let sm = unpack2x16float(hu_scale[HY_SCALES + row * 4u + (b >> 1u)]);
            let s = subgroupAdd(mine * (sm.x * hy_dot(hu_w[row * 8u + b], ps, qs) + sm.y * sum));
            mix += hu_u[wg.y * HY_U + 0u + i] * inv.x / (1.0 + exp(-s));
        }
        {
            let row = 2048u + i * 4u + e;
            let sm = unpack2x16float(hu_scale[HY_SCALES + row * 4u + (b >> 1u)]);
            let s = subgroupAdd(mine * (sm.x * hy_dot(hu_w[row * 8u + b], ps, qs) + sm.y * sum));
            mix += hu_u[wg.y * HY_U + 512u + i] * inv.y / (1.0 + exp(-s));
        }
        {
            let row = 4096u + i * 4u + e;
            let sm = unpack2x16float(hu_scale[HY_SCALES + row * 4u + (b >> 1u)]);
            let s = subgroupAdd(mine * (sm.x * hy_dot(hu_w[row * 8u + b], ps, qs) + sm.y * sum));
            mix += hu_u[wg.y * HY_U + 1024u + i] * inv.z / (1.0 + exp(-s));
        }
        {
            let row = 6144u + i * 4u + e;
            let sm = unpack2x16float(hu_scale[HY_SCALES + row * 4u + (b >> 1u)]);
            let s = subgroupAdd(mine * (sm.x * hy_dot(hu_w[row * 8u + b], ps, qs) + sm.y * sum));
            mix += hu_u[wg.y * HY_U + 1536u + i] * inv.w / (1.0 + exp(-s));
        }
        if (lane == 0u) { hu_out[wg.y * 512u + i] = 0.25 * mix; %KEEP_X% }
    }
    {
        let i = first + 1u;
        var mix = vec4<f32>(0.0);
        {
            let row = 0u + i * 4u + e;
            let sm = unpack2x16float(hu_scale[HY_SCALES + row * 4u + (b >> 1u)]);
            let s = subgroupAdd(mine * (sm.x * hy_dot(hu_w[row * 8u + b], ps, qs) + sm.y * sum));
            mix += hu_u[wg.y * HY_U + 0u + i] * inv.x / (1.0 + exp(-s));
        }
        {
            let row = 2048u + i * 4u + e;
            let sm = unpack2x16float(hu_scale[HY_SCALES + row * 4u + (b >> 1u)]);
            let s = subgroupAdd(mine * (sm.x * hy_dot(hu_w[row * 8u + b], ps, qs) + sm.y * sum));
            mix += hu_u[wg.y * HY_U + 512u + i] * inv.y / (1.0 + exp(-s));
        }
        {
            let row = 4096u + i * 4u + e;
            let sm = unpack2x16float(hu_scale[HY_SCALES + row * 4u + (b >> 1u)]);
            let s = subgroupAdd(mine * (sm.x * hy_dot(hu_w[row * 8u + b], ps, qs) + sm.y * sum));
            mix += hu_u[wg.y * HY_U + 1024u + i] * inv.z / (1.0 + exp(-s));
        }
        {
            let row = 6144u + i * 4u + e;
            let sm = unpack2x16float(hu_scale[HY_SCALES + row * 4u + (b >> 1u)]);
            let s = subgroupAdd(mine * (sm.x * hy_dot(hu_w[row * 8u + b], ps, qs) + sm.y * sum));
            mix += hu_u[wg.y * HY_U + 1536u + i] * inv.w / (1.0 + exp(-s));
        }
        if (lane == 0u) { hu_out[wg.y * 512u + i] = 0.25 * mix; %KEEP_X% }
    }
}
