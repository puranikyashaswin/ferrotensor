// ============================================================================
// MATRIX-VECTOR PRODUCT OF A FEW ROWS, 4-BIT WEIGHTS IN GROUPS OF 64
// ============================================================================
// out[M, N] = x[M, K] @ w[K, N]: the kernel of matvec_q4_fast.wgsl for M rows
// that share one read of the weights. A thread loads the codes and the scale
// of its block once per column, then runs each row against them, so a row
// adds the same sums in the same order as the one-row kernel and differs
// from it by the rounding of fused multiply-adds only. engine/matvec_q4_fast.rs fills the %MARKERS%.

const MQR_R: u32 = %R%u;    // columns per simdgroup
const MQR_SG: u32 = %SG%u;  // simdgroups per workgroup
const MQR_M: u32 = %M%u;    // rows

@group(0) @binding(0) var<storage, read> mqr_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> mqr_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> mqr_out: array<f32>;
@group(0) @binding(3) var<uniform> mqr_params: vec4<u32>; // K, N, first row, unused
@group(0) @binding(4) var<storage, read> mqr_s: array<u32>;

%SHARED%

fn mqr_block(w: vec4<u32>, xs: array<vec4<f32>, 8>) -> f32 {
    let m = vec4<u32>(0xFu, 0xF0u, 0xF00u, 0xF000u);
    var s = dot(vec4<f32>(vec4<u32>(w.x) & m), xs[0]) + dot(vec4<f32>(vec4<u32>(w.x >> 16u) & m), xs[1]);
    s += dot(vec4<f32>(vec4<u32>(w.y) & m), xs[2]) + dot(vec4<f32>(vec4<u32>(w.y >> 16u) & m), xs[3]);
    s += dot(vec4<f32>(vec4<u32>(w.z) & m), xs[4]) + dot(vec4<f32>(vec4<u32>(w.z >> 16u) & m), xs[5]);
    s += dot(vec4<f32>(vec4<u32>(w.w) & m), xs[6]) + dot(vec4<f32>(vec4<u32>(w.w >> 16u) & m), xs[7]);
    return s;
}

@compute @workgroup_size(%THREADS%, 1, 1)
fn matvec_q4_rows(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
%ARGS%
) {
    let k = mqr_params.x;
    let n = mqr_params.y;
    let row0 = mqr_params.z;
    let lane = lid & 31u;
    let sg = lid >> 5u;
    let col0 = ((wg.x + wg.y * nwg.x) * MQR_SG + sg) * MQR_R;
    let scales = (k * n) >> 3u;
    var acc: array<f32, %ACC%>;
    for (var r = 0u; r < %ACC%u; r++) { acc[r] = 0.0; }
    for (var base = 0u; base < k; base += 1024u) {
        let i = base + lane * 32u;
        if (i < k) {
            var wv: array<vec4<u32>, MQR_R>;
            var sm: array<vec2<f32>, MQR_R>;
            for (var r = 0u; r < MQR_R; r++) {
                // A column past the last reads the last; its sum is not stored.
                let c = min(col0 + r, n - 1u);
                let at = c * k + i;
                wv[r] = mqr_w[at >> 5u];
                sm[r] = unpack2x16float(mqr_s[scales + (at >> 6u)]);
            }
            for (var m = 0u; m < MQR_M; m++) {
                var xs: array<vec4<f32>, 8>;
                var xsum = 0.0;
                let xat = ((row0 + m) * k + i) >> 2u;
                for (var e = 0u; e < 8u; e++) {
                    let x = mqr_x[xat + e];
                    xsum += x.x + x.y + x.z + x.w;
                    xs[e] = x * vec4<f32>(1.0, 0.0625, 0.00390625, 0.000244140625);
                }
                for (var r = 0u; r < MQR_R; r++) {
                    acc[m * MQR_R + r] += sm[r].x * mqr_block(wv[r], xs) + sm[r].y * xsum;
                }
            }
        }
    }
%REDUCE%
}
