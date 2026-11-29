// ============================================================================
// SPLIT KERNELS OF THE FUSED DECODE PROJECTIONS
// ============================================================================
// One matmul gives the q, k and v rows of a token side by side (or the gate and
// up rows), because the three weights are stored as one matrix. These kernels
// split that row while they do the work of the step that follows, so the split
// costs no dispatch of its own.
//
// rope_qkv_split: qkv is [rows, q_width + 2 * kv_width] f32. It writes q, k
// (both rotated by RoPE) and v, with the bias added first when there is one.
// The rotation is that of the `rope` kernel of kernels.wgsl, line for line:
// head vectors are rotate-half, the position of row r is base_pos + r, and a
// table of inverse frequencies replaces theta^(-2i/d) when the flag is set.
//
// silu_gate_split: gu is [rows, 2 * inter]: the gate in the first `inter`
// columns, the up projection in the others. out = silu(gate) * up, with the
// arithmetic of silu_gate_fused.
//
// The element counts come in the parameters, so no kernel depends on the size
// of a buffer, which can be larger than its tensor.

@group(0) @binding(0) var<storage, read> fd_qkv: array<f32>;
@group(0) @binding(1) var<storage, read> fd_bias: array<f32>; // [width], read when the bias flag is set
@group(0) @binding(2) var<storage, read> fd_inv_freq: array<f32>; // head_dim / 2 inverse frequencies, read when the table flag is set
@group(0) @binding(3) var<storage, read_write> fd_q: array<f32>;
@group(0) @binding(4) var<storage, read_write> fd_k: array<f32>;
@group(0) @binding(5) var<storage, read_write> fd_v: array<f32>;
@group(0) @binding(6) var<uniform> fd_params: array<vec4<u32>, 2>; // [head_dim, q_width, kv_width, rows], [base_pos, theta bits, table flag, bias flag]

fn fd_value(row: u32, col: u32) -> f32 {
    let width = fd_params[0].y + 2u * fd_params[0].z;
    var x = fd_qkv[row * width + col];
    if (fd_params[1].w != 0u) { x = x + fd_bias[col]; }
    return x;
}

// Rotates the pair (col, col + head_dim / 2) of one head vector by `angle`.
fn fd_rotate(row: u32, col0: u32, dim_idx: u32, out_index: u32, is_q: bool) {
    let head_dim = fd_params[0].x;
    let half_dim = head_dim / 2u;
    let pos = f32(fd_params[1].x + row);
    let freq_exp = -2.0 * f32(dim_idx) / f32(head_dim);
    var inv_freq = 0.0;
    if (fd_params[1].z != 0u) {
        inv_freq = fd_inv_freq[dim_idx];
    } else {
        inv_freq = pow(bitcast<f32>(fd_params[1].y), freq_exp);
    }
    let angle = pos * inv_freq;
    let cos_a = cos(angle);
    let sin_a = sin(angle);
    let v1 = fd_value(row, col0);
    let v2 = fd_value(row, col0 + half_dim);
    let r1 = v1 * cos_a - v2 * sin_a;
    let r2 = v1 * sin_a + v2 * cos_a;
    if (is_q) {
        fd_q[out_index] = r1;
        fd_q[out_index + half_dim] = r2;
    } else {
        fd_k[out_index] = r1;
        fd_k[out_index + half_dim] = r2;
    }
}

@compute @workgroup_size(64)
fn rope_qkv_split(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    let head_dim = fd_params[0].x;
    let half_dim = head_dim / 2u;
    let q_width = fd_params[0].y;
    let kv_width = fd_params[0].z;
    let rows = fd_params[0].w;
    let q_pairs = rows * (q_width / 2u);
    let k_pairs = rows * (kv_width / 2u);
    if (i < q_pairs) {
        // One thread per rotation pair of a query head.
        let per_row = q_width / 2u;
        let row = i / per_row;
        let p = i % per_row;
        let head = p / half_dim;
        let dim_idx = p % half_dim;
        let col0 = head * head_dim + dim_idx;
        fd_rotate(row, col0, dim_idx, row * q_width + col0, true);
        return;
    }
    let j = i - q_pairs;
    if (j < k_pairs) {
        let per_row = kv_width / 2u;
        let row = j / per_row;
        let p = j % per_row;
        let head = p / half_dim;
        let dim_idx = p % half_dim;
        let col = head * head_dim + dim_idx;
        fd_rotate(row, q_width + col, dim_idx, row * kv_width + col, false);
        return;
    }
    let m = j - k_pairs;
    if (m < rows * kv_width) {
        let row = m / kv_width;
        let c = m % kv_width;
        fd_v[m] = fd_value(row, q_width + kv_width + c);
    }
}

@group(0) @binding(0) var<storage, read> sg_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> sg_out: array<f32>;
@group(0) @binding(2) var<uniform> sg_params: vec4<u32>; // inter, elements (rows * inter), 0, 0

@compute @workgroup_size(64)
fn silu_gate_split(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= sg_params.y) { return; }
    let inter = sg_params.x;
    let row = i / inter;
    let c = i % inter;
    let gate = sg_in[row * 2u * inter + c];
    let up = sg_in[row * 2u * inter + inter + c];
    let silu_gate = gate * (1.0 / (1.0 + exp(-gate)));
    sg_out[i] = silu_gate * up;
}
