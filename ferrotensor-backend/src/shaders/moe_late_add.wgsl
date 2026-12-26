// Adds the outputs of late experts to the residual streams, for the sizes the
// kernels of qwen4_moe.wgsl do not have:
//
//   streams[t][g * H + i] += scale * sum_j coef[c(j)][g] * y[r(j)][i]
//
// y[r] is the weighted sum over the experts of one row, l(j) = [r(j), c(j)].

@group(0) @binding(0) var<uniform> la_params: vec4<u32>; // rows in the list, H, bits of the scale, t
@group(0) @binding(1) var<storage, read> la_list: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> la_y: array<f32>;
@group(0) @binding(3) var<storage, read> la_coef: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> la_streams: array<f32>;

@compute @workgroup_size(64)
fn moe_late_add(@builtin(global_invocation_id) id: vec3<u32>) {
    let hidden = la_params.y;
    if (id.x >= hidden) { return; }
    var sum = vec4<f32>(0.0);
    for (var j = 0u; j < la_params.x; j++) {
        sum += la_coef[la_list[j].y] * la_y[la_list[j].x * hidden + id.x];
    }
    sum *= bitcast<f32>(la_params.z);
    for (var g = 0u; g < 4u; g++) { la_streams[(la_params.w * 4u + g) * hidden + id.x] += sum[g]; }
}
