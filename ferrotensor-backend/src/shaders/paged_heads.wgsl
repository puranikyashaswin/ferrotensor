// The split of joined projections [.. | q | k | v | ..] into heads, for a cache in
// pages (see paged_rows.wgsl, whose declarations stand before this text): every
// query and key head goes through an RMSNorm with weights and is rotated when the
// layer has positions; q is written out, k and v go to the row's place. With no
// query heads it writes the keys and values of rows that ask nothing.

@group(0) @binding(3) var<storage, read> pm_in: array<vec4<f32>>; // [rows, width]
@group(0) @binding(4) var<storage, read_write> pm_q: array<vec4<f32>>; // [rows, q_heads * head_dim]
@group(0) @binding(5) var<storage, read> pm_norms: array<vec4<f32>>; // [2, head_dim]: the weights of the query and of the key norm
@group(0) @binding(6) var<uniform> pm_params: array<vec4<u32>, 3>; // [head_dim / 8, q_heads, kv_heads, rows], [width / 4, theta bits, RoPE flag, eps bits], [first column / 4, 0, 0, 0]

const PM_WG: u32 = 64u;
// The threads' values, then the sums of 8 threads each.
var<workgroup> pm_red: array<f32, 72>;

// The sum of `v` over the workgroup's threads, in a fixed order.
fn pm_total(lid: u32, v: f32) -> f32 {
    pm_red[lid] = v;
    workgroupBarrier();
    if (lid < 8u) {
        var part = 0.0;
        for (var i = 0u; i < 8u; i++) { part += pm_red[lid * 8u + i]; }
        pm_red[PM_WG + lid] = part;
    }
    workgroupBarrier();
    var total = 0.0;
    for (var i = 0u; i < 8u; i++) { total += pm_red[PM_WG + i]; }
    return total;
}

// One workgroup per query head and per key head of a row, whose threads take four
// rotation pairs at a time; a key head's workgroup also copies the value head
// beside it.
@compute @workgroup_size(64)
fn paged_split_heads(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let h4 = pm_params[0].x; // vec4s of half a head
    let d4 = 2u * h4;
    let q_heads = pm_params[0].y;
    let kv_heads = pm_params[0].z;
    let vectors = q_heads + kv_heads;
    let id = wg.x + wg.y * nwg.x;
    if (id >= pm_params[0].w * vectors) { return; } // uniform: the whole workgroup exits
    let row = id / vectors;
    let head = id % vectors;
    let first = row * pm_params[1].x + pm_params[2].x + head * d4;
    var squares = 0.0;
    for (var i = lid; i < h4; i += PM_WG) {
        let a = pm_in[first + i];
        let b = pm_in[first + h4 + i];
        squares += dot(a, a) + dot(b, b);
    }
    let head_dim = f32(4u * d4);
    let inv_rms = 1.0 / sqrt(pm_total(lid, squares) / head_dim + bitcast<f32>(pm_params[1].w));
    let is_query = head < q_heads;
    let norm = select(d4, 0u, is_query); // where the weights of the head's norm start
    let pos = f32(pr_places[row].x);
    let theta = bitcast<f32>(pm_params[1].y);
    let rotate = pm_params[1].z != 0u;
    for (var i = lid; i < h4; i += PM_WG) {
        var a = pm_in[first + i] * inv_rms * pm_norms[norm + i];
        var b = pm_in[first + h4 + i] * inv_rms * pm_norms[norm + h4 + i];
        if (rotate) {
            let pair = f32(4u * i) + vec4<f32>(0.0, 1.0, 2.0, 3.0);
            let angle = pos * pow(vec4<f32>(theta), -2.0 * pair / head_dim);
            let cos_a = cos(angle);
            let sin_a = sin(angle);
            let turned = a * cos_a - b * sin_a;
            b = a * sin_a + b * cos_a;
            a = turned;
        }
        if (is_query) {
            let at = (row * q_heads + head) * d4 + i;
            pm_q[at] = a;
            pm_q[at + h4] = b;
        } else {
            let at = pr_place(row, head - q_heads, kv_heads, d4) + i;
            pr_store_k(at, a);
            pr_store_k(at + h4, b);
            let value = first + kv_heads * d4 + i;
            pr_store_v(at, pm_in[value]);
            pr_store_v(at + h4, pm_in[value + h4]);
        }
    }
}
