// ============================================================================
// DECODE MATRIX-VECTOR PRODUCT, K SPLIT ACROSS WORKGROUPS
// ============================================================================
// The partial sums of matvec_decode.wgsl for one range of rows of w. Workgroup
// (x, s) covers the 16 output columns 16 * x .. 16 * x + 16 over the rows
// s * R .. min(K, (s + 1) * R) of w and x, with R = mvd_params.z, and stores
// the 16 sums unscaled in mvd_parts[s * N + column]. A second kernel
// (matmul_split_reduce) adds the splits in order and applies alpha and beta,
// so a product gives the same bits on every run. engine/decode_matvec.rs
// fills the %MARKERS%, the same text as for matvec_decode.wgsl, and the
// thread mapping, the names and the reduction are those of that kernel:
// 128 threads, 64 K slices of groups of 4 rows within the range, two blocks
// of 8 columns per slice.

const MVD_COLS: u32 = 16u;    // output columns per workgroup
const MVD_SLICES: u32 = 64u;  // K slices: threads per column block

@group(0) @binding(0) var<storage, read> mvd_x: array<f32>;
@group(0) @binding(1) var<storage, read> mvd_w: array<%W_VEC4%>;
@group(0) @binding(2) var<storage, read_write> mvd_parts: array<f32>;
@group(0) @binding(3) var<uniform> mvd_params: vec4<u32>; // K, N, rows per split, unused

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
fn matvec_decode_split(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
%ARGS%
) {
    let k = mvd_params.x;
    let n = mvd_params.y;
    let n8 = n >> 3u;
    let block = lid & 1u;
    let slice = lid >> 1u;
    let col0 = wg.x * MVD_COLS;
    let c = (col0 >> 3u) + block;
    // The rows of this split. A range past the end of K is empty.
    let lo = wg.y * mvd_params.z;
    let hi = min(k, lo + mvd_params.z);
    var acc = MvdRow(vec4<f32>(0.0), vec4<f32>(0.0));
    // The odd block of a last workgroup past the end of the columns has none.
    if (c < n8) {
        for (var g = slice; lo + g * 4u < hi; g += MVD_SLICES) {
            let r = lo + g * 4u;
            if (r + 4u <= hi) {
                acc = mvd_accumulate4(r, n8, c, acc);
            } else {
                // The last group of a range that is not a multiple of 4 rows.
                for (var j = 0u; r + j < hi; j++) {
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
            mvd_parts[wg.y * n + col] = sum;
        }
    }
}
