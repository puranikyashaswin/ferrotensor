// ============================================================================
// MULTI-ROW MATRIX-VECTOR PRODUCT, WIDE COLUMN TILES (2 to 16 rows of
// activations, f32 or f16 weights stored [K, N])
// ============================================================================
// out[M, N] = alpha * x[M, K] @ w[K, N] + beta * out[M, N] for row-major w
// with N a multiple of 8 and K a multiple of 4. It is matvec_decode_wide.wgsl
// with M rows of x: a weight is read once and used for every row, so the
// bytes read are those of one matvec however many rows there are. engine/
// multirow.rs fills the %MARKERS%: the weight type, the row loader, the tile,
// and the unrolled code for MR rows. x and out are activations, read as
// ACT_IN and written as ACT (the storage is that of act_in_*.wgsl and
// act_*.wgsl); every sum is f32.
//
// The workgroup is that of the wide kernel: 128 threads cover COLS output
// columns (16, 32 or 64). A thread reads 8 consecutive columns of a row of
// w, so LANES = COLS / 8 neighbouring threads read COLS * 2 contiguous bytes
// of f16, and the other 128 / LANES threads are K slices. In a step a thread
// loads ROWS consecutive rows of w (ROWS is 4 or 8) before it uses any, then
// takes the matching 4 or 8 values of every row of x and adds their products
// to MR * 8 partial sums, which stay in registers: the generated code names
// them a0f, a0s, a1f, ... so none is ever indexed at run time.
//
// The rows of x are read from global memory as vec4. The LANES threads of
// one slice read the same four values, which the cache serves to all of them.
// MR is a compile-time bound (2, 4, 8, 12 or 16); M, in the params, is the
// real count. A row at or past M loads zeros and is never stored.
//
// The slices of a column are added in workgroup memory, one row of x at a
// time through the same buffers as the wide kernel: each of the 128 threads
// adds 8 slices of one column, then COLS threads add the PARTS partial sums
// of their column. Every barrier is outside a branch.

const MVR_COLS: u32 = %COLS%u;     // output columns per workgroup
const MVR_LANES: u32 = %LANES%u;   // threads that read one row: COLS / 8
const MVR_ROWS: u32 = %ROWS%u;     // rows of w a thread loads per step
const MVR_STRIDE: u32 = %STRIDE%u; // rows of w of one step of the workgroup
const MVR_PARTS: u32 = %PARTS%u;   // 128 / COLS: partial sums per column

@group(0) @binding(0) var<storage, read> mvr_x: array<vec4<ACT_IN>>;
@group(0) @binding(1) var<storage, read> mvd_w: array<%W_VEC4%>;
@group(0) @binding(2) var<storage, read_write> mvr_out: array<ACT>;
@group(0) @binding(3) var<uniform> mvr_params: array<vec4<u32>, 2>; // [K, N, alpha bits, beta bits], [M, 0, 0, 0]

// Eight consecutive columns of one row of w.
struct MvdRow {
    first: vec4<f32>,
    second: vec4<f32>,
}

%ROW%

// The 8 sums of every thread, then 128 slots: PARTS partial sums of COLS columns.
var<workgroup> mvr_raw: array<f32, 1024>;
var<workgroup> mvr_slots: array<f32, 128>;

// Values 4 q .. 4 q + 3 of row i of x, `kv` being the vec4s of a row; zeros
// for a row at or past `m`.
fn mvr_x4(i: u32, q: u32, kv: u32, m: u32) -> vec4<f32> {
    if (i < m) { return act_in_load4(mvr_x[i * kv + q]); }
    return vec4<f32>(0.0);
}

// Value `col` of row i of x, for the rows after the last whole step.
fn mvr_x1(i: u32, col: u32, kv: u32, m: u32) -> f32 {
    if (i < m) { return act_in_load(mvr_x[i * kv + (col >> 2u)][col & 3u]); }
    return 0.0;
}

@compute @workgroup_size(128, 1, 1)
fn matvec_multirow(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let k = mvr_params[0].x;
    let n = mvr_params[0].y;
    let alpha = bitcast<f32>(mvr_params[0].z);
    let beta = bitcast<f32>(mvr_params[0].w);
    let m = mvr_params[1].x;
    let kv = k >> 2u;
    let n8 = n >> 3u;
    let lane = lid & (MVR_LANES - 1u);
    let slice = lid / MVR_LANES;
    let col0 = (wg.x + wg.y * nwg.x) * MVR_COLS;
    let c = (col0 >> 3u) + lane;
%DECLS%
    // The lanes of a last workgroup past the end of the columns have none.
    if (c < n8) {
        // Whole steps: every row a thread reads is below k, and the first
        // row of a step is a multiple of 4.
        let full = (k / MVR_STRIDE) * MVR_STRIDE;
        for (var base = 0u; base < full; base += MVR_STRIDE) {
            let r = base + slice * MVR_ROWS;
            let q0 = r >> 2u;
%STEP%
        }
        // The rows after the last whole step: at most one group of rows per slice.
        for (var r = full + slice * MVR_ROWS; r < k; r += MVR_STRIDE) {
            for (var j = 0u; j < MVR_ROWS && r + j < k; j++) {
                let w = mvd_row(r + j, n8, c);
%TAIL%
            }
        }
    }

    let base8 = lid * 8u;
    // Column q of the workgroup is element q & 7 of block q >> 3, which
    // thread (q >> 3) + LANES * slice holds. Part p adds slices 8 p .. 8 p + 7.
    let q = lid & (MVR_COLS - 1u);
    let part = lid / MVR_COLS;
    let col = col0 + lid;
%REDUCE%
}
