// Copies f16 values into a dst where the copy does not start and end on a
// 32-bit word, which a buffer copy cannot express (see
// `ComputeEngine::copy_tensor`). One invocation rewrites one word of dst and
// keeps the half outside the copied values. It reads and writes whole words,
// so it needs no SHADER_F16.

@group(0) @binding(0) var<storage, read> ch_src: array<u32>;
@group(0) @binding(1) var<storage, read_write> ch_dst: array<u32>;
@group(0) @binding(2) var<uniform> ch_params: vec4<u32>; // first value of dst written, values, first word of dst written, words

@compute @workgroup_size(64)
fn copy_halves(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let n = gid.x + gid.y * nwg.x * 64u;
    if (n >= ch_params.w) { return; }
    let word = ch_params.z + n;
    var out = ch_dst[word];
    for (var h = 0u; h < 2u; h++) {
        let at = word * 2u + h;
        if (at >= ch_params.x && at - ch_params.x < ch_params.y) {
            let i = at - ch_params.x;
            let half = (ch_src[i / 2u] >> (i % 2u * 16u)) & 0xffffu;
            out = (out & ~(0xffffu << (h * 16u))) | (half << (h * 16u));
        }
    }
    ch_dst[word] = out;
}
