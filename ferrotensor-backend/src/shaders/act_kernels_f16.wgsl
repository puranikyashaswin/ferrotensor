// What kernels.wgsl needs beside the storage of act_f16.wgsl.

// x = the element count of a kernel with no parameters of its own.
@group(0) @binding(8) var<uniform> act_params: vec4<u32>;

fn act_len(buffer_len: u32) -> u32 { return act_params.x; }

fn act_len_or(buffer_len: u32, count: u32) -> u32 { return count; }

// argmax_rows binds its logits as raw words, two halves to a word, so that a
// NaN keeps its sign and payload. The key of half i has the same order as
// total_cmp's over the values.
fn act_argmax_key(i: u32) -> u32 {
    let b = (am_bits[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu;
    if ((b & 0x8000u) != 0u) { return (~b) & 0xffffu; }
    return b | 0x8000u;
}
