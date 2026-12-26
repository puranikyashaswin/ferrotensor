// ============================================================================
// MUON: DIVIDE AN UPDATE BY ITS FROBENIUS NORM
// ============================================================================
// Muon divides each update by its Frobenius norm before the Newton-Schulz
// iterations. Reading the norm back would make the CPU wait for the GPU in
// every optimizer step, so the norm stays on the device: muon_inverse_norm
// adds the chunk sums that sum_squares_partial of kernels.wgsl wrote and
// stores 1 / (norm + eps), and muon_scale_by multiplies the update by it.
// Both kernels take their sizes from the parameters, so they do not depend on
// the size of a pooled buffer.

@group(0) @binding(0) var<storage, read> muon_sums: array<f32>;
@group(0) @binding(1) var<storage, read_write> muon_inverse: array<f32>;
@group(0) @binding(2) var<uniform> muon_norm_params: vec4<u32>; // chunks, bits of eps, 0, 0

// One invocation: a matrix of 2^28 elements has 65,536 chunk sums.
@compute @workgroup_size(1)
fn muon_inverse_norm() {
    var sum = 0.0;
    for (var i = 0u; i < muon_norm_params.x; i++) {
        sum += muon_sums[i];
    }
    muon_inverse[0] = 1.0 / (sqrt(sum) + bitcast<f32>(muon_norm_params.y));
}

@group(0) @binding(0) var<storage, read> muon_factor: array<f32>;
@group(0) @binding(1) var<storage, read_write> muon_x: array<f32>;
@group(0) @binding(2) var<uniform> muon_scale_params: vec4<u32>; // elements, 0, 0, 0

@compute @workgroup_size(64)
fn muon_scale_by(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= muon_scale_params.x) { return; }
    muon_x[i] = muon_x[i] * muon_factor[0];
}
