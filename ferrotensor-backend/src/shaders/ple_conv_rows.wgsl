// ============================================================================
// DILATED CAUSAL DEPTHWISE CONVOLUTION FOR THE ROWS OF MANY SEQUENCES
// ============================================================================
// out[t][c] = silu(sum_k w[k][c] x[t - (PC_TAPS - 1 - k) * PC_DILATION][c])
// Each sequence owns places in pc_state of shape [places, PC_SPAN, channels],
// where PC_SPAN = (PC_TAPS - 1) * PC_DILATION, oldest input first.

%PC_SHAPE%
const PC_NONE: u32 = 0xffffffffu;

fn pc_silu(x: vec4<f32>) -> vec4<f32> {
    return x / (vec4<f32>(1.0) + exp(-clamp(x, vec4<f32>(-80.0), vec4<f32>(80.0))));
}

@group(0) @binding(0) var<storage, read> pc_x: array<vec4<f32>>; // [rows, channels]
@group(0) @binding(1) var<storage, read> pc_w: array<vec4<f32>>; // [PC_TAPS, channels]
@group(0) @binding(2) var<storage, read_write> pc_state: array<vec4<f32>>; // [places, PC_SPAN, channels]
@group(0) @binding(3) var<storage, read_write> pc_out: array<vec4<f32>>; // [rows, channels]
@group(0) @binding(4) var<storage, read> pc_table: array<vec4<u32>>;
@group(0) @binding(5) var<uniform> pc_params: vec4<u32>; // channels / 4, 0, 0, 0

// One workgroup per 256 channels of a sequence.
@compute @workgroup_size(64)
fn ple_conv_rows(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let channels = pc_params.x;
    let c = wg.x * 64u + lid;
    if (c >= channels) { return; }
    let own = pc_table[wg.y];
    let fresh = own.z == PC_NONE;
    let state = select(own.z, own.w, fresh) * PC_SPAN * channels + c;
    let after = own.w * PC_SPAN * channels + c;
    var w: array<vec4<f32>, PC_TAPS>;
    var past: array<vec4<f32>, PC_PAST>;
    for (var k = 0u; k < PC_TAPS; k++) { w[k] = pc_w[k * channels + c]; }
    past[0] = vec4<f32>(0.0);
    for (var r = 0u; r < PC_SPAN; r++) {
        past[r + 1u] = select(pc_state[state + r * channels], vec4<f32>(0.0), fresh);
    }
    for (var t = own.x; t < own.x + own.y; t++) {
        for (var r = 0u; r < PC_SPAN; r++) { past[r] = past[r + 1u]; }
        past[PC_SPAN] = pc_x[t * channels + c];
        var sum = vec4<f32>(0.0);
        for (var k = 0u; k < PC_TAPS; k++) { sum += w[k] * past[k * PC_DILATION]; }
        pc_out[t * channels + c] = pc_silu(sum);
    }
    for (var r = 0u; r < PC_SPAN; r++) { pc_state[after + r * channels] = past[r + 1u]; }
}
