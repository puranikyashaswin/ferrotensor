// The forward persistent loop: a workgroup loads its rows once, runs K steps
// in workgroup memory (sram_loop_common.wgsl) and writes the final state
// once. A training forward also saves what its backward reads.

struct SlForward {
    end: u32,   // the end of this dispatch's rows
    steps: u32,
    eps: f32,
    chunk: u32, // this dispatch's first chunk
    rows: u32,  // of the whole call
}
@group(0) @binding(0) var<uniform> sl_p: SlForward;
@group(0) @binding(7) var<storage, read_write> sl_out: array<vec4<f32>>;
//#saved
@group(0) @binding(10) var<storage, read_write> sl_saved: array<vec4<f32>>;

// sl_step for the chunk whose rows start at `base`, which also saves h, a
// and g of step k < SAVED.
fn sl_step_saving(lane: u32, rows: u32, base: u32, k: u32) {
    sl_norm(lane, rows, sl_p.eps);
    let place = sl_p.rows * H4;
    let at = k * KINDS * place + base;
    for (var e = lane; e < rows * H4; e += WG) {
        let u = sl_products(e);
        if k < SAVED {
            sl_saved[at + e] = w_h[e];
            sl_saved[at + place + e] = u.a;
//#gated
            sl_saved[at + 2u * place + e] = u.g;
//#end
        }
        let v = loop_act(sl_input(u));
        w_h[e] = select(v, w_h[e] + v, RESIDUAL);
    }
    workgroupBarrier();
}
//#end

@compute @workgroup_size(WG)
fn sram_loop_forward(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) id: vec3<u32>,
    @builtin(num_workgroups) count: vec3<u32>,
) {
    let first = (sl_p.chunk + id.x + id.y * count.x) * R;
    if first >= sl_p.end {
        return;
    }
    let rows = min(R, sl_p.end - first);
    let base = first * H4;
    for (var e = lane; e < rows * H4; e += WG) {
        w_h[e] = sl_h[base + e];
    }
    workgroupBarrier();
    for (var k = 0u; k < sl_p.steps; k++) {
//#saved
        sl_step_saving(lane, rows, base, k);
//#end
//#unsaved
        sl_step(lane, rows, sl_p.eps);
//#end
    }
    for (var e = lane; e < rows * H4; e += WG) {
        sl_out[base + e] = w_h[e];
    }
}
