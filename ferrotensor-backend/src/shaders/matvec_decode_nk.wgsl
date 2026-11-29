// ============================================================================
// DECODE MATRIX-VECTOR PRODUCT, WEIGHT STORED [N, K] (one row of activations,
// f32 or f16 weights)
// ============================================================================
// out[N] = alpha * x[K] @ w[N, K]^T + beta * out[N] for row-major w with K a
// multiple of 8: the product of decoding one token against a weight kept in
// the order of a checkpoint (one output column is one contiguous row of K
// values). alpha and beta are the bits of mvd_params.zw; beta = 0 never reads
// out. engine/decode_matvec_nk.rs fills the %MARKERS%: the weight type and the
// row loader, which is the one of matvec_decode.wgsl read as
// mvd_row(column, K / 8, block of 8 values along K).
//
// A workgroup of 128 threads covers 4 output columns. Thread t reads blocks
// t, t + 128, ... of 8 consecutive values along K (16 bytes of f16) of each
// of the 4 columns, so a warp reads 512 contiguous bytes of f16 of one
// column in one load. Each thread loads the blocks of 2 steps for all 4
// columns (8 loads, 128 bytes of f16 in flight) before it uses any, and
// keeps 4 partial sums. The 128 slices of a column are added in workgroup
// memory in three steps: 8, then 4, then 4 values per thread.

const MVN_COLS: u32 = 4u;      // output columns per workgroup
const MVN_THREADS: u32 = 128u; // K slices: threads per column

@group(0) @binding(0) var<storage, read> mvd_x: array<f32>;
@group(0) @binding(1) var<storage, read> mvd_w: array<%W_VEC4%>;
@group(0) @binding(2) var<storage, read_write> mvd_out: array<f32>;
@group(0) @binding(3) var<uniform> mvd_params: vec4<u32>; // K, N, alpha bits, beta bits

// Eight consecutive values of one row of w.
struct MvdRow {
    first: vec4<f32>,
    second: vec4<f32>,
}

%ROW%

// 4 partial sums per thread, then 4 per group of 4 threads, then 4 per group of 32.
var<workgroup> mvn_raw: array<f32, 512>;
var<workgroup> mvn_mid: array<f32, 128>;
var<workgroup> mvn_top: array<f32, 16>;

// The products of block i of a row of w with x[8 i .. 8 i + 8].
fn mvn_dot(w: MvdRow, i: u32) -> f32 {
    let x0 = vec4<f32>(mvd_x[i * 8u], mvd_x[i * 8u + 1u], mvd_x[i * 8u + 2u], mvd_x[i * 8u + 3u]);
    let x1 = vec4<f32>(mvd_x[i * 8u + 4u], mvd_x[i * 8u + 5u], mvd_x[i * 8u + 6u], mvd_x[i * 8u + 7u]);
    return dot(w.first, x0) + dot(w.second, x1);
}

@compute @workgroup_size(128, 1, 1)
fn matvec_decode_nk(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let k8 = mvd_params.x >> 3u;
    let n = mvd_params.y;
    let col0 = (wg.x + wg.y * nwg.x) * MVN_COLS;
    // A column past the last one reads the last one; its sum is not stored.
    let last = n - 1u;
    let c0 = min(col0, last);
    let c1 = min(col0 + 1u, last);
    let c2 = min(col0 + 2u, last);
    let c3 = min(col0 + 3u, last);
    var s = vec4<f32>(0.0);
    // Whole steps of two blocks per thread: every block is below k8.
    let pairs = k8 / (2u * MVN_THREADS);
    for (var t = 0u; t < pairs; t++) {
        let i0 = t * 2u * MVN_THREADS + lid;
        let i1 = i0 + MVN_THREADS;
        let a0 = mvd_row(c0, k8, i0);
        let a1 = mvd_row(c1, k8, i0);
        let a2 = mvd_row(c2, k8, i0);
        let a3 = mvd_row(c3, k8, i0);
        let b0 = mvd_row(c0, k8, i1);
        let b1 = mvd_row(c1, k8, i1);
        let b2 = mvd_row(c2, k8, i1);
        let b3 = mvd_row(c3, k8, i1);
        s += vec4<f32>(mvn_dot(a0, i0), mvn_dot(a1, i0), mvn_dot(a2, i0), mvn_dot(a3, i0));
        s += vec4<f32>(mvn_dot(b0, i1), mvn_dot(b1, i1), mvn_dot(b2, i1), mvn_dot(b3, i1));
    }
    // The blocks after the last whole step: at most two per thread.
    for (var i = pairs * 2u * MVN_THREADS + lid; i < k8; i += MVN_THREADS) {
        s += vec4<f32>(
            mvn_dot(mvd_row(c0, k8, i), i),
            mvn_dot(mvd_row(c1, k8, i), i),
            mvn_dot(mvd_row(c2, k8, i), i),
            mvn_dot(mvd_row(c3, k8, i), i),
        );
    }

    mvn_raw[lid * 4u] = s.x;
    mvn_raw[lid * 4u + 1u] = s.y;
    mvn_raw[lid * 4u + 2u] = s.z;
    mvn_raw[lid * 4u + 3u] = s.w;
    workgroupBarrier();
    {
        // Thread t adds column t & 3 of the 4 threads p = t >> 2 holds: threads 4 p .. 4 p + 3.
        let j = lid & 3u;
        let p = lid >> 2u;
        var total = 0.0;
        for (var u = 0u; u < 4u; u++) {
            total += mvn_raw[(p * 4u + u) * 4u + j];
        }
        mvn_mid[p * 4u + j] = total;
    }
    workgroupBarrier();
    if (lid < 16u) {
        // Thread t adds column t & 3 of groups 8 q .. 8 q + 7, with q = t >> 2.
        let j = lid & 3u;
        let q = lid >> 2u;
        var total = 0.0;
        for (var u = 0u; u < 8u; u++) {
            total += mvn_mid[(q * 8u + u) * 4u + j];
        }
        mvn_top[q * 4u + j] = total;
    }
    workgroupBarrier();
    if (lid < MVN_COLS) {
        var sum = 0.0;
        for (var q = 0u; q < 4u; q++) {
            sum += mvn_top[q * 4u + lid];
        }
        let col = col0 + lid;
        if (col < n) {
            let beta = bitcast<f32>(mvd_params.w);
            var o = bitcast<f32>(mvd_params.z) * sum;
            if (beta != 0.0) { o = o + beta * mvd_out[col]; }
            mvd_out[col] = o;
        }
    }
}
