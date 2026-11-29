// ============================================================================
// SPLIT KERNELS THAT WRITE THE KV CACHE
// ============================================================================
// These entry points are appended to the text of fused_decode.wgsl and share its
// declarations (the qkv row, the bias, the table, q and the parameters). They do
// what rope_qkv_split does, except that the rotated k and the v rows go straight
// into the KV cache, at value fd_params[2].x of the key and the value cache, in
// place of fd_k and fd_v. The step that wrote them from those two tensors, a
// byte copy for an f32 cache and a packing kernel for an f16 cache, is gone.
// Rows are contiguous in the cache, row r at value offset + r * kv_width.
//
// rope_qkv_kv_f32: the cache holds f32. A thread does one rotation pair of a
// head, or one value, as in rope_qkv_split; the results are the same bits.
//
// rope_qkv_kv_f16: the cache holds two f16 per 32-bit word, the first in the low
// half, like kv_cache_f16.wgsl. A word is the unit of a write, since two threads
// writing halves of one word would race, so a thread makes one word: the
// rotated values of two adjacent columns, each from its own rotation pair, and
// rounds them like kv_store_f16. The offset and kv_width are even.

@group(0) @binding(7) var<storage, read_write> fd_kc: array<f32>;
@group(0) @binding(8) var<storage, read_write> fd_vc: array<f32>;
@group(0) @binding(7) var<storage, read_write> fd_kh: array<u32>;
@group(0) @binding(8) var<storage, read_write> fd_vh: array<u32>;

// The f16 bits of the f32 whose bits are `x`: the function kv_f16_bits_rne of
// kv_cache_f16.wgsl, name apart. A test keeps the two bodies equal.
fn kd_f16_bits_rne(x: u32) -> u32 {
    let sign = (x >> 16u) & 0x8000u;
    let mag = x & 0x7fffffffu;
    if (mag > 0x7f800000u) { return sign | 0x7e00u | ((mag >> 13u) & 0x3ffu); }
    if (mag >= 0x47800000u) {
        if (mag == 0x7f800000u) { return sign | 0x7c00u; }
        return sign | 0x7bffu;
    }
    if (mag < 0x38800000u) {
        let e = mag >> 23u;
        if (e < 102u) { return sign; }
        let man = (mag & 0x7fffffu) | 0x800000u;
        let shift = 126u - e;
        let round_bit = 1u << (shift - 1u);
        var h = man >> shift;
        if ((man & round_bit) != 0u && (man & (3u * round_bit - 1u)) != 0u) { h += 1u; }
        return sign | h;
    }
    var h = (mag - 0x38000000u) >> 13u;
    if ((mag & 0x1000u) != 0u && (mag & 0x2fffu) != 0u) { h += 1u; }
    // 65520 up to 65536 round up to the infinity by the carry; keep 65504.
    return sign | min(h, 0x7bffu);
}

// The rotated key value of column `c` (0 <= c < kv_width) of `row`: the pair
// that holds the column is rotated and the column's half of it is kept.
fn kd_key_value(row: u32, c: u32) -> f32 {
    let head_dim = fd_params[0].x;
    let half_dim = head_dim / 2u;
    let q_width = fd_params[0].y;
    let d = c % head_dim;
    if (d < half_dim) {
        return fd_rot_pair(row, q_width + c, d).x;
    }
    return fd_rot_pair(row, q_width + c - half_dim, d - half_dim).y;
}

fn kd_pack(a: f32, b: f32) -> u32 {
    return kd_f16_bits_rne(bitcast<u32>(a)) | (kd_f16_bits_rne(bitcast<u32>(b)) << 16u);
}

@compute @workgroup_size(64)
fn rope_qkv_kv_f32(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    let head_dim = fd_params[0].x;
    let half_dim = head_dim / 2u;
    let q_width = fd_params[0].y;
    let kv_width = fd_params[0].z;
    let rows = fd_params[0].w;
    let offset = fd_params[2].x;
    let q_pairs = rows * (q_width / 2u);
    let k_pairs = rows * (kv_width / 2u);
    if (i < q_pairs) {
        let per_row = q_width / 2u;
        let row = i / per_row;
        let p = i % per_row;
        let head = p / half_dim;
        let dim_idx = p % half_dim;
        let col0 = head * head_dim + dim_idx;
        fd_rotate_q(row, col0, dim_idx, row * q_width + col0);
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
        let r = fd_rot_pair(row, q_width + col, dim_idx);
        let out_index = offset + row * kv_width + col;
        fd_kc[out_index] = r.x;
        fd_kc[out_index + half_dim] = r.y;
        return;
    }
    let m = j - k_pairs;
    if (m < rows * kv_width) {
        let row = m / kv_width;
        let c = m % kv_width;
        fd_vc[offset + m] = fd_value(row, q_width + kv_width + c);
    }
}

@compute @workgroup_size(64)
fn rope_qkv_kv_f16(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    let head_dim = fd_params[0].x;
    let half_dim = head_dim / 2u;
    let q_width = fd_params[0].y;
    let kv_width = fd_params[0].z;
    let rows = fd_params[0].w;
    let offset_word = fd_params[2].x / 2u;
    let q_pairs = rows * (q_width / 2u);
    let words_per_row = kv_width / 2u;
    let words = rows * words_per_row;
    if (i < q_pairs) {
        let per_row = q_width / 2u;
        let row = i / per_row;
        let p = i % per_row;
        let head = p / half_dim;
        let dim_idx = p % half_dim;
        let col0 = head * head_dim + dim_idx;
        fd_rotate_q(row, col0, dim_idx, row * q_width + col0);
        return;
    }
    let j = i - q_pairs;
    if (j < words) {
        let row = j / words_per_row;
        let c = 2u * (j % words_per_row);
        fd_kh[offset_word + j] = kd_pack(kd_key_value(row, c), kd_key_value(row, c + 1u));
        return;
    }
    let m = j - words;
    if (m < words) {
        let row = m / words_per_row;
        let c = 2u * (m % words_per_row);
        let base = q_width + kv_width + c;
        fd_vh[offset_word + m] = kd_pack(fd_value(row, base), fd_value(row, base + 1u));
    }
}
