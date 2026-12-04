// ============================================================================
// DECODE MATRIX-VECTOR PRODUCT, WEIGHT STORED [N, K], FEW LANES PER COLUMN
// ============================================================================
// out[N] = alpha * x[K] @ w[N, K]^T + beta * out[N] for row-major w with K a
// multiple of 8, the same product as matvec_decode_nk.wgsl, for a K that is
// too short to keep 128 threads busy on one column group. A workgroup of 128
// threads covers 128 / LANES columns; LANES neighbouring threads read LANES
// consecutive blocks of 8 values (16 bytes of f16) of one row, so they read
// LANES * 16 contiguous bytes, and step through the row LANES blocks at a
// time. A thread issues the loads of 4 steps before it uses any. The LANES
// sums of a column are added in workgroup memory. engine/decode_matvec_nk.rs
// fills the %MARKERS%: the weight type, the row loader and LANES.

const MVL_LANES: u32 = %LANES%u;
const MVL_COLS: u32 = 128u / MVL_LANES;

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

var<workgroup> mvl_raw: array<f32, 128>;

// The products of block i of a row of w with x[8 i .. 8 i + 8].
fn mvl_dot(w: MvdRow, i: u32) -> f32 {
    let x0 = vec4<f32>(mvd_x[i * 8u], mvd_x[i * 8u + 1u], mvd_x[i * 8u + 2u], mvd_x[i * 8u + 3u]);
    let x1 = vec4<f32>(mvd_x[i * 8u + 4u], mvd_x[i * 8u + 5u], mvd_x[i * 8u + 6u], mvd_x[i * 8u + 7u]);
    return dot(w.first, x0) + dot(w.second, x1);
}

@compute @workgroup_size(128, 1, 1)
fn matvec_decode_nk_lanes(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let k8 = mvd_params.x >> 3u;
    let n = mvd_params.y;
    let lane = lid % MVL_LANES;
    let slot = lid / MVL_LANES;
    let col0 = (wg.x + wg.y * nwg.x) * MVL_COLS;
    // A column past the last one reads the last one; its sum is not stored.
    let c = min(col0 + slot, n - 1u);
    var s = 0.0;
    let quad = 4u * MVL_LANES;
    let full = (k8 / quad) * quad;
    for (var base = 0u; base < full; base += quad) {
        let i0 = base + lane;
        let w0 = mvd_row(c, k8, i0);
        let w1 = mvd_row(c, k8, i0 + MVL_LANES);
        let w2 = mvd_row(c, k8, i0 + 2u * MVL_LANES);
        let w3 = mvd_row(c, k8, i0 + 3u * MVL_LANES);
        s += (mvl_dot(w0, i0) + mvl_dot(w1, i0 + MVL_LANES))
            + (mvl_dot(w2, i0 + 2u * MVL_LANES) + mvl_dot(w3, i0 + 3u * MVL_LANES));
    }
    // The blocks after the last whole step: at most three per thread.
    for (var i = full + lane; i < k8; i += MVL_LANES) {
        s += mvl_dot(mvd_row(c, k8, i), i);
    }

    mvl_raw[lid] = s;
    workgroupBarrier();
    if (lid < MVL_COLS) {
        var sum = 0.0;
        for (var u = 0u; u < MVL_LANES; u++) {
            sum += mvl_raw[lid * MVL_LANES + u];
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
