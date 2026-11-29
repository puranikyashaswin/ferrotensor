// ============================================================================
// EMBEDDING LOOKUP FROM AN F16 TABLE
// ============================================================================
// embedding_gather_f16 is embedding_gather of kernels.wgsl for a table kept as
// f16: two values per 32-bit word, the first in the low half, like
// UnifiedTensor::from_f32_as_f16. The unpack is exact, so every value equals
// the one the host lookup reads from the host copy, which holds the table
// rounded to f16 (see load_embeddings in model_builder.rs).
//
// emb_out[p * hidden + c] = table[emb_ids[p] * hidden + c], and zero for an id
// outside the table. The ids are `u32`s, such as the output of argmax_rows.
// The element count comes in the parameters, so the kernel does not depend on
// the size of the output buffer.

@group(0) @binding(0) var<storage, read> embh_table: array<u32>;
@group(0) @binding(1) var<storage, read> embh_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> embh_out: array<f32>;
@group(0) @binding(3) var<uniform> embh_params: vec4<u32>; // hidden, vocab, elements, 0

@compute @workgroup_size(64)
fn embedding_gather_f16(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= embh_params.z) { return; }
    let hidden = embh_params.x;
    let id = embh_ids[i / hidden];
    if (id >= embh_params.y) {
        embh_out[i] = 0.0;
        return;
    }
    let e = id * hidden + i % hidden;
    let pair = unpack2x16float(embh_table[e >> 1u]);
    embh_out[i] = select(pair.x, pair.y, (e & 1u) == 1u);
}
