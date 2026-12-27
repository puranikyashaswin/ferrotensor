// Appended to q8_train.wgsl: share the exact scale, code and Philox functions.
// One workgroup owns 32 outputs x one input block. First update in physical
// order, then transpose locally for [n,k] masters. No second master read.
@group(0) @binding(0) var<storage, read_write> aq_weight: array<f32>;
@group(0) @binding(1) var<storage, read> aq_grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> aq_m: array<f32>;
@group(0) @binding(3) var<storage, read_write> aq_v: array<f32>;
@group(0) @binding(4) var<storage, read_write> aq_copy: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> aq_params: array<vec4<u32>, 4>;

var<workgroup> aq_tile: array<u32, 1056>;
var<workgroup> aq_max: array<u32, 128>;
var<workgroup> aq_scale: array<u32, 32>;
var<workgroup> aq_words: array<u32, 288>;

@compute @workgroup_size(128)
fn q8t_adamw(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    let k = aq_params[0].x;
    let n = aq_params[0].y;
    let trans = aq_params[0].z != 0u;
    let p = bitcast<vec4<f32>>(aq_params[2]); // lr, beta1, beta2, eps
    let t = bitcast<vec4<f32>>(aq_params[3]); // decay, inv_bc1, inv_bc2, grad factor
    let x = lane % 32u;
    let part = lane / 32u;
    for (var y = part; y < 32u; y += 4u) {
        let r = select(y, x, trans);
        let c = select(x, y, trans);
        let row = wg.y * 32u + r;
        let col = wg.x * 32u + c;
        var bits = 0u;
        if (row < k && col < n) {
            let i = select(row * n + col, col * k + row, trans);
            let g = aq_grad[i] * t.w;
            let m = aq_m[i] * p.y + (1.0 - p.y) * g;
            let v = aq_v[i] * p.z + (1.0 - p.z) * g * g;
            aq_m[i] = m;
            aq_v[i] = v;
            let w = aq_weight[i];
            let next_w = w - p.x * ((m * t.y) / (sqrt(v * t.z) + p.w) + t.x * w);
            aq_weight[i] = next_w;
            bits = bitcast<u32>(next_w);
        }
        aq_tile[r * 33u + c] = bits;
    }
    workgroupBarrier();

    let col = wg.x * 32u + x;
    let blocks = (k + 31u) >> 5u;
    let b = col * blocks + wg.y;
    let start = part * 8u * 33u + x;
    var peak = 0u;
    for (var j = 0u; j < 8u; j++) {
        peak = max(peak, aq_tile[start + j * 33u] & 0x7fffffffu);
    }
    aq_max[lane] = peak;
    workgroupBarrier();
    if (part == 0u) {
        let s = q8t_scale_bits(max(max(peak, aq_max[x + 32u]), max(aq_max[x + 64u], aq_max[x + 96u])));
        aq_scale[x] = s;
        if (col < n) {
            let at = n * blocks * 8u + (b >> 1u);
            let shift = 16u * (b & 1u);
            atomicAnd(&aq_copy[at], ~(0xffffu << shift));
            atomicOr(&aq_copy[at], s << shift);
        }
    }
    workgroupBarrier();
    if (col < n) {
        let random = q8t_philox(vec4<u32>(wg.y * 4u + part, col, aq_params[1].zw), aq_params[1].xy);
        for (var j = 0u; j < 2u; j++) {
            var word = 0u;
            for (var h = 0u; h < 4u; h++) {
                let idx = j * 4u + h;
                let u = (random[idx / 2u] >> (16u * (idx & 1u))) & 0xffffu;
                let code = q8t_code(aq_tile[start + idx * 33u], aq_scale[x], u);
                word |= (bitcast<u32>(code) & 255u) << (8u * h);
            }
            aq_words[x * 9u + part * 2u + j] = word;
        }
    }
    // Eight neighbours now write one contiguous block, including for
    // masters where the physical stride between columns is long.
    workgroupBarrier();
    for (var i = lane; i < 256u; i += 128u) {
        let c = wg.x * 32u + i / 8u;
        if (c < n) {
            let dst = (c * blocks + wg.y) * 8u + i % 8u;
            atomicStore(&aq_copy[dst], aq_words[i + i / 8u]);
        }
    }
}
