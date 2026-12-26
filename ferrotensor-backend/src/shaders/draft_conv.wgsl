// ============================================================================
// THE CONVOLUTIONS OF A DRAFT HEAD
// ============================================================================
// Around each sublayer of a DFlash-2 draft head, row r of a block becomes
// c0 * x[r] + c1 * x[r - 1], channel by channel, where the row before the first of a
// block is zero. A coefficient is the layer's base plus a share that the row sets
// for a group of channels. With a residual, that is added in the same step.

@group(0) @binding(0) var<storage, read> dc_x: array<vec4<f32>>; // [rows, hidden]
@group(0) @binding(1) var<storage, read> dc_share: array<f32>; // [rows, 2 sides, 2 taps, groups]
@group(0) @binding(2) var<storage, read> dc_base: array<vec4<f32>>; // [2 sides, 2 taps, hidden]
@group(0) @binding(3) var<storage, read> dc_residual: array<vec4<f32>>; // [rows, hidden], read when the flag is set
@group(0) @binding(4) var<storage, read_write> dc_out: array<vec4<f32>>; // [rows, hidden]
@group(0) @binding(5) var<uniform> dc_params: array<vec4<u32>, 2>; // [hidden / 4, rows, rows of a block, side], [channels of a group / 4, residual flag, 0, 0]

@compute @workgroup_size(64)
fn draft_conv(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.x + gid.y * nwg.x * 64u;
    let h4 = dc_params[0].x;
    if (i >= dc_params[0].y * h4) { return; }
    let row = i / h4;
    let column = i % h4;
    let side = dc_params[0].w;
    let groups = h4 / dc_params[1].x;
    let share = (row * 4u + side * 2u) * groups + column / dc_params[1].x;
    let base = side * 2u * h4 + column;
    var y = (dc_base[base] + dc_share[share]) * dc_x[i];
    if (row % dc_params[0].z != 0u) {
        y += (dc_base[base + h4] + dc_share[share + groups]) * dc_x[i - h4];
    }
    if (dc_params[1].y != 0u) { y += dc_residual[i]; }
    dc_out[i] = y;
}
