// ============================================================================
// DECODE MATRIX-VECTOR PRODUCT (one row of activations, f32 or f16 weights)
// ============================================================================
// out[N] = alpha * x[K] @ w[K, N] + beta * out[N] for row-major w with N a
// multiple of 8: the products of decoding one token. alpha and beta are the
// bits of mvd_params.zw; beta = 0 never reads out. engine/decode_matvec.rs
// fills the %MARKERS%: the weight type, the row loader and the reduction.
//
// A workgroup of 128 threads covers 16 output columns. Thread t reads
// columns 8 * (t & 1) .. +8 of the workgroup's 16, so a pair of lanes reads
// 32 contiguous bytes of f16 (64 of f32) in a row, and K slice t >> 1 of 64:
// groups of 4 consecutive rows g = slice, slice + 64, ... Each thread issues
// the 4 loads of a group (one 16-byte vec4<u32> of f16 each, two vec4<f32>
// of f32) before it uses any, and keeps 8 partial sums, one per column.
// The 64 slices of a column are then added: by subgroupAdd and one
// workgroup-memory slot per subgroup, or by a two-step sum in workgroup
// memory when the device has no subgroup operations.

const MVD_COLS: u32 = 16u;    // output columns per workgroup
const MVD_SLICES: u32 = 64u;  // K slices: threads per column block

@group(0) @binding(0) var<storage, read> mvd_x: array<f32>;
@group(0) @binding(1) var<storage, read> mvd_w: array<%W_VEC4%>;
@group(0) @binding(2) var<storage, read_write> mvd_out: array<f32>;
@group(0) @binding(3) var<uniform> mvd_params: vec4<u32>; // K, N, alpha bits, beta bits

// Eight consecutive columns of one row of w.
struct MvdRow {
    first: vec4<f32>,
    second: vec4<f32>,
}

%ROW%

%SHARED%

// `acc` plus the products of rows r .. r + 3 of w with x[r .. r + 3].
fn mvd_accumulate4(r: u32, n8: u32, c: u32, acc: MvdRow) -> MvdRow {
    let w0 = mvd_row(r, n8, c);
    let w1 = mvd_row(r + 1u, n8, c);
    let w2 = mvd_row(r + 2u, n8, c);
    let w3 = mvd_row(r + 3u, n8, c);
    let x = vec4<f32>(mvd_x[r], mvd_x[r + 1u], mvd_x[r + 2u], mvd_x[r + 3u]);
    var a = acc.first;
    var b = acc.second;
    a = fma(vec4<f32>(x.x), w0.first, a);
    b = fma(vec4<f32>(x.x), w0.second, b);
    a = fma(vec4<f32>(x.y), w1.first, a);
    b = fma(vec4<f32>(x.y), w1.second, b);
    a = fma(vec4<f32>(x.z), w2.first, a);
    b = fma(vec4<f32>(x.z), w2.second, b);
    a = fma(vec4<f32>(x.w), w3.first, a);
    b = fma(vec4<f32>(x.w), w3.second, b);
    return MvdRow(a, b);
}

@compute @workgroup_size(128, 1, 1)
fn matvec_decode(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
%ARGS%
) {
    let k = mvd_params.x;
    let n = mvd_params.y;
    let n8 = n >> 3u;
    let block = lid & 1u;
    let slice = lid >> 1u;
    let col0 = (wg.x + wg.y * nwg.x) * MVD_COLS;
    let c = (col0 >> 3u) + block;
    var acc = MvdRow(vec4<f32>(0.0), vec4<f32>(0.0));
    // The odd block of a last workgroup past the end of the columns has none.
    if (c < n8) {
        for (var g = slice; g * 4u < k; g += MVD_SLICES) {
            let r = g * 4u;
            if (r + 4u <= k) {
                acc = mvd_accumulate4(r, n8, c, acc);
            } else {
                // The last group of a K that is not a multiple of 4.
                for (var j = 0u; r + j < k; j++) {
                    let w = mvd_row(r + j, n8, c);
                    let xj = vec4<f32>(mvd_x[r + j]);
                    acc = MvdRow(fma(xj, w.first, acc.first), fma(xj, w.second, acc.second));
                }
            }
        }
    }

%REDUCE%

    workgroupBarrier();
    if (lid < MVD_COLS) {
        var sum = 0.0;
        for (var i = 0u; i < %SLOTS%; i++) {
            sum += mvd_slots[i * MVD_COLS + lid];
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
