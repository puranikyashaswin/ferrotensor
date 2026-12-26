// The forward persistent loop: a workgroup loads its rows once, runs K steps
// in workgroup memory (sram_loop_common.wgsl) and writes the final state
// once.

// the end of this dispatch's rows, steps, eps (f32 bits), its first chunk
@group(0) @binding(0) var<uniform> sl_p: vec4<u32>;
@group(0) @binding(7) var<storage, read_write> sl_out: array<vec4<f32>>;

@compute @workgroup_size(WG)
fn sram_loop_forward(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) id: vec3<u32>,
    @builtin(num_workgroups) count: vec3<u32>,
) {
    let first = (sl_p.w + id.x + id.y * count.x) * R;
    if first >= sl_p.x {
        return;
    }
    let rows = min(R, sl_p.x - first);
    let base = first * H4;
    for (var e = lane; e < rows * H4; e += WG) {
        w_h[e] = sl_h[base + e];
    }
    workgroupBarrier();
    let eps = bitcast<f32>(sl_p.z);
    for (var k = 0u; k < sl_p.y; k++) {
        sl_step(lane, rows, eps);
    }
    for (var e = lane; e < rows * H4; e += WG) {
        sl_out[base + e] = w_h[e];
    }
}
