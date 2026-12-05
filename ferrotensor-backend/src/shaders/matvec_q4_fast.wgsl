// ============================================================================
// MATRIX-VECTOR PRODUCT, 4-BIT WEIGHTS IN GROUPS OF 64, ONE SIMDGROUP PER FEW COLUMNS
// ============================================================================
// out[N] = x[K] @ w[K, N] with w in the format of q4.rs (codes in [N, K]
// order, eight per word, then one (scale, min) f16 pair per group), for a
// group of 64 and a K that is a multiple of 64, so a group never leaves its
// column. The same product as matvec_q4.wgsl, organised like MLX's qmv_fast:
//
// A simdgroup of 32 threads covers R columns. In a step each thread takes
// NV blocks of 32 consecutive values of K (NV 16-byte loads of codes per
// column, so a step spans 32 * 32 * NV values), reads its slice of x once and
// uses it for all R columns, and keeps one f32 sum per column. A block of 32
// values lies inside one group, so it needs one scale word per column.
// Within a block the code nibbles are not shifted down: a masked nibble is
// q * 16^e, and x[e] / 16^e is made once per slice, shared by the R columns.
// The 32 sums of a column are added by subgroupAdd, or in workgroup memory
// when the device has no subgroup operations. engine/matvec_q4_fast.rs fills
// the %MARKERS%.

const MQF_R: u32 = %R%u;    // columns per simdgroup
const MQF_SG: u32 = %SG%u;  // simdgroups per workgroup
const MQF_NV: u32 = %NV%u;  // 16-byte blocks of codes per thread and step

@group(0) @binding(0) var<storage, read> mqf_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> mqf_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> mqf_out: array<f32>;
@group(0) @binding(3) var<uniform> mqf_params: vec4<u32>; // K, N, unused, unused
// The same buffer as words, for the scales: their count need not fill a vec4.
@group(0) @binding(4) var<storage, read> mqf_s: array<u32>;

%SHARED%

// The sum of q * x over the 32 codes of block `w` against the slice `xs` of
// x (eight vec4, each element already divided by 16 ^ (element & 3)).
fn mqf_block(w: vec4<u32>, xs: array<vec4<f32>, 8>) -> f32 {
    let m = vec4<u32>(0xFu, 0xF0u, 0xF00u, 0xF000u);
    var s = dot(vec4<f32>(vec4<u32>(w.x) & m), xs[0]) + dot(vec4<f32>(vec4<u32>(w.x >> 16u) & m), xs[1]);
    s += dot(vec4<f32>(vec4<u32>(w.y) & m), xs[2]) + dot(vec4<f32>(vec4<u32>(w.y >> 16u) & m), xs[3]);
    s += dot(vec4<f32>(vec4<u32>(w.z) & m), xs[4]) + dot(vec4<f32>(vec4<u32>(w.z >> 16u) & m), xs[5]);
    s += dot(vec4<f32>(vec4<u32>(w.w) & m), xs[6]) + dot(vec4<f32>(vec4<u32>(w.w >> 16u) & m), xs[7]);
    return s;
}

@compute @workgroup_size(%THREADS%, 1, 1)
fn matvec_q4_fast(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
%ARGS%
) {
    let k = mqf_params.x;
    let n = mqf_params.y;
    let lane = lid & 31u;
    let sg = lid >> 5u;
    let col0 = ((wg.x + wg.y * nwg.x) * MQF_SG + sg) * MQF_R;
    // The scales start after the codes: one word per 64 codes.
    let scales = (k * n) >> 3u;
    var acc: array<f32, MQF_R>;
    for (var r = 0u; r < MQF_R; r++) { acc[r] = 0.0; }
    let step = 32u * 32u * MQF_NV;
    for (var base = 0u; base < k; base += step) {
        // The first value of each block of this thread, or past K.
        for (var v = 0u; v < MQF_NV; v++) {
            let i = base + (v * 32u + lane) * 32u;
            if (i < k) {
                var xs: array<vec4<f32>, 8>;
                var xsum = 0.0;
                for (var e = 0u; e < 8u; e++) {
                    let x = mqf_x[(i >> 2u) + e];
                    xsum += x.x + x.y + x.z + x.w;
                    xs[e] = x * vec4<f32>(1.0, 0.0625, 0.00390625, 0.000244140625);
                }
                for (var r = 0u; r < MQF_R; r++) {
                    // A column past the last reads the last; its sum is not stored.
                    let c = min(col0 + r, n - 1u);
                    let at = c * k + i;
                    let w = mqf_w[at >> 5u];
                    let sw = scales + (at >> 6u);
                    let sm = unpack2x16float(mqf_s[sw]);
                    acc[r] += sm.x * mqf_block(w, xs) + sm.y * xsum;
                }
            }
        }
    }
%REDUCE%
}
