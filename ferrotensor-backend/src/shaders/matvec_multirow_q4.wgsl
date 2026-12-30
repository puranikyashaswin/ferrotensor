// ============================================================================
// MULTI-ROW MATRIX-VECTOR PRODUCT, 4-BIT WEIGHTS (2 to 16 rows of activations)
// ============================================================================
// out[M, N] = x[M, K] @ w[K, N] with w in the format of q4.rs: codes in [N, K]
// order, eight per word, then one word per group with its f16 scale and
// minimum. A thread turns the 32 codes of a block into 32 weights once and uses
// them for every row of x. The few-row kernel of engine/matvec_q4_fast.rs reads
// the codes once too, but unpacks them again for every row.
//
// The workgroup is (MQ4_COLS, MQ4_SLICES, 1): a thread owns one output column
// and the blocks s, s + MQ4_SLICES, ... of it. The slices of a column are added
// in workgroup memory in slice order, for all the rows after one barrier. M is
// compiled in. K is a multiple of the group, and a group of 32 or more.
// engine/q4_multirow.rs fills the names between percent signs.

const MQ4_COLS: u32 = %COLS%u;       // output columns per workgroup
const MQ4_SLICES: u32 = %SLICES%u;   // block slices per column
const MQ4_LG: u32 = %LG%u;           // log2 of the weights per group

@group(0) @binding(0) var<storage, read> mq4_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> mq4_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> mq4_out: array<f32>;
@group(0) @binding(3) var<uniform> mq4_params: vec4<u32>; // [K, N, 0, 0]

var<workgroup> mq4_part: array<f32, %PART%>; // [M][MQ4_SLICES][MQ4_COLS]

// Codes 0 to 3 of a word: `even` holds its codes 0, 2, 4, 6 in its bytes and
// `odd` the codes 1, 3, 5, 7.
fn mq4_low(even: u32, odd: u32) -> vec4<f32> {
    return vec4<f32>(vec4<u32>(even & 255u, odd & 255u, (even >> 8u) & 255u, (odd >> 8u) & 255u));
}

@compute @workgroup_size(%COLS%, %SLICES%, 1)
fn matvec_multirow_q4(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let k = mq4_params.x;
    let n = mq4_params.y;
    // Grids wider than 65535 workgroups spill into y.
    let col = (wg.x + wg.y * nwg.x) * MQ4_COLS + lid.x;
    let blocks = k >> 5u;          // blocks of 32 codes per column
    let groups = (k * n) >> 3u;    // first word of the scales
    let kv = k >> 2u;              // vec4s of a row of x
%DECLS%
    if (col < n) {
        for (var b = lid.y; b < blocks; b += MQ4_SLICES) {
            let w = mq4_w[col * blocks + b];
            let even = w & vec4<u32>(0x0F0F0F0Fu);
            let odd = (w >> vec4<u32>(4u)) & vec4<u32>(0x0F0F0F0Fu);
            let g = groups + ((col * k + b * 32u) >> MQ4_LG);
            let sm = unpack2x16float(mq4_w[g >> 2u][g & 3u]);
            let lowest = vec4<f32>(sm.y);
%WEIGHTS%
            let xi = b * 8u;
%BLOCK%
        }
    }

%REDUCE%
}
