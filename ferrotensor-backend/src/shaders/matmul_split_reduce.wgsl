// ============================================================================
// SPLIT-K REDUCTION
// ============================================================================
// out[i] = parts[i] + parts[len + i] + ... + parts[(S - 1) * len + i], added
// in that order, so a split-K matmul gives the same bits on every run. The
// sum is then stored as alpha * sum + beta * out[i]; beta = 0 never reads out.

@group(0) @binding(0) var<storage, read> msr_parts: array<f32>;
@group(0) @binding(1) var<storage, read_write> msr_out: array<f32>;
@group(0) @binding(2) var<uniform> msr_params: vec4<u32>; // len, S, alpha bits, beta bits

const MSR_STEP: u32 = 8u;

@compute @workgroup_size(256, 1, 1)
fn matmul_split_reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    // Grids wider than 65535 workgroups spill into y.
    let i = gid.y * groups.x * 256u + gid.x;
    let len = msr_params.x;
    if (i >= len) { return; }
    // Eight slices are asked for at once, so that a thread does not wait for
    // global memory at each of them.
    var sum = 0.0;
    for (var s0 = 0u; s0 < msr_params.y; s0 += MSR_STEP) {
        var values: array<f32, MSR_STEP>;
        for (var j = 0u; j < MSR_STEP; j++) {
            if (s0 + j < msr_params.y) { values[j] = msr_parts[(s0 + j) * len + i]; }
        }
        for (var j = 0u; j < MSR_STEP; j++) {
            if (s0 + j == 0u) {
                sum = values[0];
            } else if (s0 + j < msr_params.y) {
                sum += values[j];
            }
        }
    }
    let beta = bitcast<f32>(msr_params.w);
    var o = bitcast<f32>(msr_params.z) * sum;
    if (beta != 0.0) { o = o + beta * msr_out[i]; }
    msr_out[i] = o;
}
