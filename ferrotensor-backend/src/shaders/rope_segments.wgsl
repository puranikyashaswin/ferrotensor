// --- RoPE of rows that a segment table cuts into sequences ---
//
// Each row is rotated by its place inside its own segment (see segment_mask),
// so every sequence starts at position 0. The table is `[batch, positions, 2]`
// and its bounds count from the start of their batch row. Apart from where the
// position comes from, the math is `rope_out` of kernels.wgsl. `inverse`
// rotates by the negated angle: the transposed rotation, which is the backward
// pass.
@group(0) @binding(0) var<storage, read> seg_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> seg_dst: array<f32>;
@group(0) @binding(2) var<storage, read> seg_inv_freq: array<f32>; // as rope_inv_freq
@group(0) @binding(3) var<storage, read> seg_table: array<f32>; // [start, end] of every row
@group(0) @binding(4) var<uniform> seg_params: array<vec4<u32>, 2>; // [head_dim, heads, rows, inverse], [theta bits, table flag, positions, 0]

@compute @workgroup_size(64)
fn rope_segments(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = gid.x + gid.y * nwg.x * 64u;
    let head_dim = seg_params[0].x;
    let half_dim = head_dim / 2u;
    let token_idx = idx / half_dim;
    let dim_idx = idx % half_dim;
    let row = token_idx / seg_params[0].y;
    if (row >= seg_params[0].z) { return; }
    let pos = f32(row % seg_params[1].z - u32(seg_table[row * 2u]));
    let freq_exp = -2.0 * f32(dim_idx) / f32(head_dim);
    let dir = select(1.0, -1.0, seg_params[0].w != 0u);
    var inv_freq = 0.0;
    if (seg_params[1].y != 0u) {
        inv_freq = seg_inv_freq[dim_idx];
    } else {
        inv_freq = pow(bitcast<f32>(seg_params[1].x), freq_exp);
    }
    let angle = dir * pos * inv_freq;
    let cos_a = cos(angle);
    let sin_a = sin(angle);
    let idx1 = token_idx * head_dim + dim_idx;
    let idx2 = idx1 + half_dim;
    let v1 = seg_src[idx1];
    let v2 = seg_src[idx2];
    seg_dst[idx1] = v1 * cos_a - v2 * sin_a;
    seg_dst[idx2] = v1 * sin_a + v2 * cos_a;
}
