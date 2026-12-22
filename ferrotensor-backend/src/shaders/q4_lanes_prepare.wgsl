// ============================================================================
// THE INPUT OF THE 4-BIT LANE KERNEL (q4_lanes.wgsl)
// ============================================================================
// Takes the %M% rows of x[M, K] (f32, row after row) and writes, for each group of
// 64 inputs and each row, what every column of the product needs of them.
//
// The inputs become halves in the order the kernel decodes the codes: 16 inputs
// are 4 vec4s, inputs 0 4 8 12, then 1 5 9 13, 2 6 10 14 and 3 7 11 15. Each
// group is first multiplied by a power of two that brings its largest value to
// 2^14 .. 2^15, so a small or a large row keeps the 11 bits of a half.
//
// qlp_sums holds per group and row: the sum of x, then two numbers in the scale
// of the halves: the part of the kernel's sum that comes from its code offsets
// (1024 for even inputs, 64 for odd ones), and the way back to the scale of x.
// engine/q4_lanes.rs puts `enable f16` in front and fills in the rows.

@group(0) @binding(0) var<storage, read> qlp_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> qlp_tiles: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read_write> qlp_sums: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> qlp_params: vec4<u32>; // K

@compute @workgroup_size(32)
fn q4_lanes_prepare(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = qlp_params.x;
    let g = id.x / %M%u;
    let row = id.x % %M%u;
    if (g >= (k >> 6u)) { return; }
    let start = (row * k + g * 64u) >> 2u;
    var x: array<vec4<f32>, 16>;
    var top = vec4<f32>(0.0);
    for (var i = 0u; i < 16u; i++) {
        x[i] = qlp_x[start + i];
        top = max(top, abs(x[i]));
    }
    // The exponent of the largest value moves to 141, that of 2^14.
    let e = max(bitcast<u32>(max(max(top.x, top.y), max(top.z, top.w))) >> 23u, 15u);
    let up = bitcast<f32>((268u - e) << 23u);
    let down = bitcast<f32>((e - 14u) << 23u);
    var even = 0.0;
    var odd = 0.0;
    for (var j = 0u; j < 4u; j++) {
        let v = transpose(mat4x4<f32>(x[j * 4u] * up, x[j * 4u + 1u] * up, x[j * 4u + 2u] * up, x[j * 4u + 3u] * up));
        let to = ((g * 4u + j) * %M%u + row) * 4u;
        for (var i = 0u; i < 4u; i++) {
            let h = vec4<f16>(v[i]);
            qlp_tiles[to + i] = h;
            let s = dot(vec4<f32>(h), vec4<f32>(1.0));
            if ((i & 1u) == 0u) { even += s; } else { odd += s; }
        }
    }
    qlp_sums[g * %M%u + row] = vec4<f32>((even + odd) * down, 1024.0 * even + 64.0 * odd, down, 0.0);
}
