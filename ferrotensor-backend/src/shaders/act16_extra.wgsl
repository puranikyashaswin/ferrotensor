// --- Entry points of the 16-bit module only ---
// This file follows kernels.wgsl in that module (see engine/act16.rs), so
// act_load, act_store and the names of that file are in scope.

// embedding_gather of rows of activations: both sides are halves.
@group(0) @binding(0) var<storage, read> gr_table: array<ACT>;
@group(0) @binding(1) var<storage, read> gr_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> gr_out: array<ACT>;
@group(0) @binding(3) var<uniform> gr_params: vec4<u32>; // hidden, vocab, values of gr_out, 0

@compute @workgroup_size(64)
fn embedding_gather_act(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= gr_params.z) { return; }
    let hidden = gr_params.x;
    let id = gr_ids[i / hidden];
    if (id >= gr_params.y) {
        gr_out[i] = act_store(0.0);
        return;
    }
    gr_out[i] = act_store(act_load(gr_table[id * hidden + i % hidden]));
}

// Its gradient: embedding_scatter into the gradient of activations, with the
// same index layout and the same order of the sum.
@group(0) @binding(0) var<storage, read> sc_grad: array<ACT>;
@group(0) @binding(1) var<storage, read> sc_index: array<u32>;
@group(0) @binding(2) var<storage, read_write> sc_out: array<ACT>;
@group(0) @binding(3) var<uniform> sc_params: vec4<u32>; // hidden, vocab, slots, values of sc_out

@compute @workgroup_size(64)
fn embedding_scatter_act(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= sc_params.w) { return; }
    let hidden = sc_params.x;
    let vocab = sc_params.y;
    let slot = sc_index[i / hidden];
    var sum = 0.0;
    if (slot != EMBG_NONE) {
        let col = i % hidden;
        let positions = vocab + sc_params.z + 1u;
        let end = sc_index[vocab + slot + 1u];
        for (var k = sc_index[vocab + slot]; k < end; k = k + 1u) {
            sum = sum + act_load(sc_grad[sc_index[positions + k] * hidden + col]);
        }
    }
    sc_out[i] = act_store(sum);
}

// The two casts between f32 and f16 activations. The store to f16 is the
// checked one of every kernel here; every half is exact in f32.
@group(0) @binding(0) var<storage, read> wide_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> half_out: array<ACT>;
@group(0) @binding(2) var<uniform> narrow_params: vec4<u32>; // values, 0, 0, 0

@compute @workgroup_size(64)
fn cast_f32_to_f16(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= narrow_params.x) { return; }
    half_out[i] = act_store(wide_in[i]);
}

@group(0) @binding(0) var<storage, read> half_in: array<ACT>;
@group(0) @binding(1) var<storage, read_write> wide_out: array<f32>;
@group(0) @binding(2) var<uniform> widen_params: vec4<u32>; // values, 0, 0, 0

@compute @workgroup_size(64)
fn cast_f16_to_f32(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= widen_params.x) { return; }
    wide_out[i] = act_load(half_in[i]);
}
