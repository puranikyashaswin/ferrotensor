// ============================================================================
// DECODE MATRIX-VECTOR PRODUCT, WIDE COLUMN TILES (one row of activations,
// f32 or f16 weights stored [K, N])
// ============================================================================
// out[N] = alpha * x[K] @ w[K, N] + beta * out[N] for row-major w with N a
// multiple of 8, the same product as matvec_decode.wgsl. alpha and beta are
// the bits of mvd_params.zw; beta = 0 never reads out. engine/
// decode_matvec_wide.rs fills the %MARKERS%: the weight type, the row loader,
// the tile and the unrolled step.
//
// A workgroup of 128 threads covers COLS output columns (16, 32 or 64). A
// thread reads 8 consecutive columns of a row (16 bytes of f16), so LANES =
// COLS / 8 neighbouring threads read COLS * 2 contiguous bytes of one row:
// 32, 64 or 128 bytes of f16. The other 128 / LANES threads are K slices.
// In a step a thread issues the loads of ROWS consecutive rows of its slice
// before it uses any, and keeps 8 partial sums, one per column. A step of the
// whole workgroup covers STRIDE = SLICES * ROWS rows. The slices of a column
// are added in workgroup memory: each of the 128 threads adds 8 slices of one
// column, then COLS threads add the PARTS partial sums of their column.

const MVW_COLS: u32 = %COLS%u;     // output columns per workgroup
const MVW_LANES: u32 = %LANES%u;   // threads that read one row: COLS / 8
const MVW_ROWS: u32 = %ROWS%u;     // rows a thread loads per step
const MVW_STRIDE: u32 = %STRIDE%u; // rows of one step of the workgroup
const MVW_PARTS: u32 = %PARTS%u;   // 128 / COLS: partial sums per column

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

// The 8 sums of every thread, then 128 slots: PARTS partial sums of COLS columns.
var<workgroup> mvd_raw: array<f32, 1024>;
var<workgroup> mvd_slots: array<f32, 128>;

%ACCUMULATE%

@compute @workgroup_size(128, 1, 1)
fn matvec_decode_wide(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let k = mvd_params.x;
    let n = mvd_params.y;
    let n8 = n >> 3u;
    let lane = lid & (MVW_LANES - 1u);
    let slice = lid / MVW_LANES;
    let col0 = (wg.x + wg.y * nwg.x) * MVW_COLS;
    let c = (col0 >> 3u) + lane;
    var acc = MvdRow(vec4<f32>(0.0), vec4<f32>(0.0));
    // The lanes of a last workgroup past the end of the columns have none.
    if (c < n8) {
        // Whole steps: every row a thread reads is below k.
        let full = (k / MVW_STRIDE) * MVW_STRIDE;
        for (var base = 0u; base < full; base += MVW_STRIDE) {
            acc = mvd_accumulate(base + slice * MVW_ROWS, n8, c, acc);
        }
        // The rows after the last whole step: at most one group of rows per slice.
        for (var r = full + slice * MVW_ROWS; r < k; r += MVW_STRIDE) {
            for (var j = 0u; j < MVW_ROWS && r + j < k; j++) {
                let w = mvd_row(r + j, n8, c);
                let xj = vec4<f32>(mvd_x[r + j]);
                acc = MvdRow(fma(xj, w.first, acc.first), fma(xj, w.second, acc.second));
            }
        }
    }

    let base8 = lid * 8u;
    mvd_raw[base8] = acc.first.x;
    mvd_raw[base8 + 1u] = acc.first.y;
    mvd_raw[base8 + 2u] = acc.first.z;
    mvd_raw[base8 + 3u] = acc.first.w;
    mvd_raw[base8 + 4u] = acc.second.x;
    mvd_raw[base8 + 5u] = acc.second.y;
    mvd_raw[base8 + 6u] = acc.second.z;
    mvd_raw[base8 + 7u] = acc.second.w;
    workgroupBarrier();
    {
        // Column q of the workgroup is element q & 7 of block q >> 3, which
        // thread (q >> 3) + LANES * slice holds. Part p adds slices 8 p .. 8 p + 7.
        let q = lid & (MVW_COLS - 1u);
        let part = lid / MVW_COLS;
        var total = 0.0;
        for (var u = 0u; u < 8u; u++) {
            let s = part * 8u + u;
            total += mvd_raw[(s * MVW_LANES + (q >> 3u)) * 8u + (q & 7u)];
        }
        mvd_slots[part * MVW_COLS + q] = total;
    }
    workgroupBarrier();
    if (lid < MVW_COLS) {
        var sum = 0.0;
        for (var i = 0u; i < MVW_PARTS; i++) {
            sum += mvd_slots[i * MVW_COLS + lid];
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
