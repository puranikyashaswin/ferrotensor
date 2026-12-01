// ============================================================================
// MULTI-ROW MATRIX-VECTOR PRODUCT, 8-BIT WEIGHTS (2 to 16 rows of activations)
// ============================================================================
// out[M, N] = alpha * x[M, K] @ w[K, N] + beta * out[M, N] with w in the
// format of q8.rs: int8 codes in [N, KP] order (KP = K rounded up to 32), four
// per word, then one f16 scale per block of 32 codes, two per word. It is
// matvec_decode_q8.wgsl with M rows of x: a thread unpacks the codes of a
// block once and uses them for every row, so the bytes read are those of one
// matvec however many rows there are. engine/multirow.rs fills the %MARKERS%
// with the code for MR rows: MR accumulators, named a0, a1, ..., so none is
// indexed at run time.
//
// The workgroup is that of the single-row kernel: (32, 8, 1), a thread owns
// one output column and the blocks s, s + 8, s + 16, ... of it. The 8 slices
// of a column are added in workgroup memory in slice order, for all the rows
// after one barrier, so a product gives the same bits on every run. MR is a
// compile-time bound (2, 4, 8, 12 or 16); M, in the params, is the real
// count. A row at or past M reads zeros and is never stored. K is a multiple
// of 4 (the host checks), so x reads as vec4s; values of x past K read as 0.

const MQR_COLS: u32 = 32u;    // output columns per workgroup
const MQR_SLICES: u32 = 8u;   // block slices per column

@group(0) @binding(0) var<storage, read> mqr_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> mqr_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> mqr_out: array<f32>;
@group(0) @binding(3) var<uniform> mqr_params: array<vec4<u32>, 2>; // [K, N, alpha bits, beta bits], [M, 0, 0, 0]

var<workgroup> mqr_part: array<f32, %PART%>; // [MR][MQR_SLICES][MQR_COLS]

// x[i, 4 * j .. 4 * j + 3], `kv` being the vec4s of a row; zeros for a row at
// or past `m` and for vec4s from `kv` on.
fn mqr_x4(i: u32, j: u32, kv: u32, m: u32) -> vec4<f32> {
    if (i < m && j < kv) { return mqr_x[i * kv + j]; }
    return vec4<f32>(0.0);
}

// The four int8 codes of `word`, sign-extended.
fn mqr_codes(word: u32) -> vec4<f32> {
    let i = bitcast<i32>(word);
    return vec4<f32>(
        f32(extractBits(i, 0u, 8u)),
        f32(extractBits(i, 8u, 8u)),
        f32(extractBits(i, 16u, 8u)),
        f32(extractBits(i, 24u, 8u)),
    );
}

// The f16 scale of block `b`, counted over the whole weight.
fn mqr_scale(scale_base: u32, b: u32) -> f32 {
    let w = scale_base + (b >> 1u);
    let word = mqr_w[w >> 2u][w & 3u];
    return unpack2x16float(word)[b & 1u];
}

@compute @workgroup_size(32, 8, 1)
fn matvec_multirow_q8(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let k = mqr_params[0].x;
    let n = mqr_params[0].y;
    let alpha = bitcast<f32>(mqr_params[0].z);
    let beta = bitcast<f32>(mqr_params[0].w);
    let m = mqr_params[1].x;
    // Grids wider than 65535 workgroups spill into y.
    let col = (wg.x + wg.y * nwg.x) * MQR_COLS + lid.x;
    let kp = (k + 31u) & ~31u;
    let blocks = kp >> 5u;               // blocks per column
    let scale_base = (n * kp) >> 2u;     // first scale word
    let kv = k >> 2u;                    // vec4s of a row of x
%DECLS%
    if (col < n) {
        for (var b = lid.y; b < blocks; b += MQR_SLICES) {
            let base = col * (kp >> 4u) + b * 2u;
            let w0 = mqr_w[base];
            let w1 = mqr_w[base + 1u];
            let xi = b * 8u;
            let q0 = mqr_codes(w0.x);
            let q1 = mqr_codes(w0.y);
            let q2 = mqr_codes(w0.z);
            let q3 = mqr_codes(w0.w);
            let q4 = mqr_codes(w1.x);
            let q5 = mqr_codes(w1.y);
            let q6 = mqr_codes(w1.z);
            let q7 = mqr_codes(w1.w);
            let sc = mqr_scale(scale_base, col * blocks + b);
%BLOCK%
        }
    }

%REDUCE%
}
