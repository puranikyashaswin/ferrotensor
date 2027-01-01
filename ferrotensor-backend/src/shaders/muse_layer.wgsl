// ============================================================================
// THE STEPS BETWEEN THE PRODUCTS OF A MUSE GLIMMER LAYER
// ============================================================================
// A layer stores its query, key, value and gate weights as one matrix, so one
// product gives a row [q | k | v | gate] per token. The kernels of the paged cache
// split it into heads; these two do the rest of what stands between the products:
//
// muse_gate: the attention's output times sigmoid(gate), read from the row.
// muse_sandwich: the norm of a sublayer's output, the residual sum, and the norm
// of the sum that the next sublayer starts from.
//
// The arithmetic of each step is that of rms_norm, sigmoid and add of
// kernels.wgsl; only the order of the sums of squares differs. Sizes come in the
// parameters, so no kernel depends on the size of a buffer.

@group(0) @binding(0) var<storage, read> mg_attended: array<vec4<f32>>; // [rows, n]
@group(0) @binding(1) var<storage, read> mg_in: array<vec4<f32>>; // [rows, width]
@group(0) @binding(2) var<storage, read_write> mg_out: array<vec4<f32>>; // [rows, n]
@group(0) @binding(3) var<uniform> mg_params: vec4<u32>; // n, width and first gate column, each / 4, and rows * n / 4

@compute @workgroup_size(64)
fn muse_gate(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= mg_params.w) { return; }
    let gate = mg_in[(i / mg_params.x) * mg_params.y + mg_params.z + i % mg_params.x];
    mg_out[i] = mg_attended[i] * (1.0 / (1.0 + exp(-gate)));
}

@group(0) @binding(0) var<storage, read> ms_a: array<vec4<f32>>; // a sublayer's output [rows, n]
@group(0) @binding(1) var<storage, read> ms_x: array<vec4<f32>>; // the residual [rows, n]
@group(0) @binding(2) var<storage, read> ms_post: array<vec4<f32>>; // weights of the norm of `a` [n]
@group(0) @binding(3) var<storage, read> ms_pre: array<vec4<f32>>; // weights of the norm of the sum [n]
@group(0) @binding(4) var<storage, read_write> ms_sum: array<vec4<f32>>; // x + norm(a)
@group(0) @binding(5) var<storage, read_write> ms_out: array<vec4<f32>>; // norm(x + norm(a))
@group(0) @binding(6) var<uniform> ms_params: vec4<u32>; // n, rows, eps bits of the norm of `a`, eps bits of the other

const MS_WG: u32 = 256u;
const MS_STEPS: u32 = %MS_STEPS%u; // vec4s of a row that a thread takes: n / 1024, rounded up
// The threads' values, then the sums of 16 threads each.
var<workgroup> ms_red: array<f32, 272>;

// The sum of `v` over the workgroup's threads, in a fixed order.
fn ms_total(lid: u32, v: f32) -> f32 {
    ms_red[lid] = v;
    workgroupBarrier();
    if (lid < 16u) {
        var part = 0.0;
        for (var i = 0u; i < 16u; i++) { part += ms_red[lid * 16u + i]; }
        ms_red[MS_WG + lid] = part;
    }
    workgroupBarrier();
    var total = 0.0;
    for (var i = 0u; i < 16u; i++) { total += ms_red[MS_WG + i]; }
    // The next call writes what the threads read here.
    workgroupBarrier();
    return total;
}

// One workgroup per row. A thread asks for everything it needs at once, so it
// waits for global memory one time, and keeps the sum in registers.
@compute @workgroup_size(256)
fn muse_sandwich(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let row = wg.x + wg.y * nwg.x;
    if (row >= ms_params.y) { return; } // uniform: the whole workgroup exits
    let n4 = ms_params.x / 4u;
    let first = row * n4;
    var a: array<vec4<f32>, MS_STEPS>;
    var x: array<vec4<f32>, MS_STEPS>;
    var post: array<vec4<f32>, MS_STEPS>;
    var pre: array<vec4<f32>, MS_STEPS>;
    for (var s = 0u; s < MS_STEPS; s++) {
        let i = lid + s * MS_WG;
        if (i < n4) {
            a[s] = ms_a[first + i];
            x[s] = ms_x[first + i];
            post[s] = ms_post[i];
            pre[s] = ms_pre[i];
        }
    }
    // A vec4 past the end of the row stays zero and adds nothing.
    var squares = 0.0;
    for (var s = 0u; s < MS_STEPS; s++) { squares += dot(a[s], a[s]); }
    let mean_a = ms_total(lid, squares) / f32(ms_params.x);
    let inv_a = 1.0 / sqrt(mean_a + bitcast<f32>(ms_params.z));
    squares = 0.0;
    for (var s = 0u; s < MS_STEPS; s++) {
        x[s] = x[s] + a[s] * inv_a * post[s];
        squares += dot(x[s], x[s]);
    }
    let mean_sum = ms_total(lid, squares) / f32(ms_params.x);
    let inv_sum = 1.0 / sqrt(mean_sum + bitcast<f32>(ms_params.w));
    for (var s = 0u; s < MS_STEPS; s++) {
        let i = lid + s * MS_WG;
        if (i < n4) {
            ms_sum[first + i] = x[s];
            ms_out[first + i] = x[s] * inv_sum * pre[s];
        }
    }
}
