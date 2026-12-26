// ============================================================================
// EMBEDDING LOOKUP FROM AN F16 OR Q4 TABLE
// ============================================================================
// embedding_gather_f16 is embedding_gather of kernels.wgsl for a table kept as
// f16: two values per 32-bit word, the first in the low half, like
// UnifiedTensor::from_f32_as_f16.
//
// embedding_gather_q4 decodes rows directly from a 4-bit table of logical
// shape [hidden, vocab] stored in [vocab, hidden] row-major order (codes in
// words 0..nib_words, f16 (scale, min) pairs after nib_words).
//
// emb_out[p * hidden + c] = table[emb_ids[p] * hidden + c], and zero for an id
// outside the table. The ids are `u32`s, such as the output of top_logits_pick.

@group(0) @binding(0) var<storage, read> embh_table: array<u32>;
@group(0) @binding(1) var<storage, read> embh_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> embh_out: array<f32>;
@group(0) @binding(3) var<uniform> embh_params: array<vec4<u32>, 2>; // [hidden, vocab, elements, log2_group], [nib_words, 0, 0, 0]

@compute @workgroup_size(64)
fn embedding_gather_f16(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= embh_params[0].z) { return; }
    let hidden = embh_params[0].x;
    let id = embh_ids[i / hidden];
    if (id >= embh_params[0].y) {
        embh_out[i] = 0.0;
        return;
    }
    let e = id * hidden + i % hidden;
    let pair = unpack2x16float(embh_table[e >> 1u]);
    embh_out[i] = select(pair.x, pair.y, (e & 1u) == 1u);
}

@compute @workgroup_size(64)
fn embedding_gather_q4(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= embh_params[0].z) { return; }
    let hidden = embh_params[0].x;
    let id = embh_ids[i / hidden];
    if (id >= embh_params[0].y) {
        embh_out[i] = 0.0;
        return;
    }
    let e = id * hidden + i % hidden;
    let q = (embh_table[e >> 3u] >> ((e & 7u) * 4u)) & 15u;
    let sm = unpack2x16float(embh_table[embh_params[1].x + (e >> embh_params[0].w)]);
    embh_out[i] = f32(q) * sm.x + sm.y;
}
