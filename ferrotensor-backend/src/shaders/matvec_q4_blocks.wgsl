// ============================================================================
// ROWS TIMES A 4-BIT WEIGHT IN BLOCKS
// ============================================================================
// out[M, N] = alpha * x[M, K] @ w[K, N] + beta * out, for a weight whose codes stand in
// blocks of 64 columns and 64 codes, 2 KB each (q4.rs, `to_blocks`). The kernels on
// cooperative matrices take two rows or more; this one takes a single row, and any
// number of them where those kernels are off.
//
// A workgroup takes one row and 64 columns. Each of its subgroups' worth of 32 threads
// has a slice of K and reads it block after block, all of a block at once: a thread has
// the same 32 codes of four columns.

@group(0) @binding(0) var<storage, read> mqb_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> mqb_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> mqb_out: array<f32>;
@group(0) @binding(3) var<uniform> mqb_params: vec4<u32>; // K, N, alpha bits, beta bits
@group(0) @binding(4) var<storage, read> mqb_s: array<u32>;

const MQB_LG: u32 = {{LG}}u; // log2 of the codes under a scale, 6 to 8
const MQB_SLICES: u32 = {{SLICES}}u;

var<workgroup> mqb_red: array<vec4<f32>, MQB_SLICES * 32u>;

// The sum of 32 codes times 32 inputs. A code that stays where it is in its word is 1, 16,
// 256 or 4096 times as large, and the inputs come divided by that.
fn mqb_block(w: vec4<u32>, xs: array<vec4<f32>, 8>) -> f32 {
    let m = vec4<u32>(0xFu, 0xF0u, 0xF00u, 0xF000u);
    var s = dot(vec4<f32>(vec4<u32>(w.x) & m), xs[0]) + dot(vec4<f32>(vec4<u32>(w.x >> 16u) & m), xs[1]);
    s += dot(vec4<f32>(vec4<u32>(w.y) & m), xs[2]) + dot(vec4<f32>(vec4<u32>(w.y >> 16u) & m), xs[3]);
    s += dot(vec4<f32>(vec4<u32>(w.z) & m), xs[4]) + dot(vec4<f32>(vec4<u32>(w.z >> 16u) & m), xs[5]);
    s += dot(vec4<f32>(vec4<u32>(w.w) & m), xs[6]) + dot(vec4<f32>(vec4<u32>(w.w >> 16u) & m), xs[7]);
    return s;
}

@compute @workgroup_size(MQB_SLICES * 32u)
fn matvec_q4_blocks(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let k = mqb_params.x;
    let n = mqb_params.y;
    let row = wg.y;
    let column = wg.x * 64u;
    let half = li % 2u;
    let c = li % 32u / 2u * 4u;
    let groups = k >> MQB_LG;
    let each = (groups + MQB_SLICES - 1u) / MQB_SLICES;
    let first = min(li / 32u * each, groups);
    let end = min(first + each, groups);
    // In vec4s, 32 codes each: a block has 128, a column of it 2.
    let blocks = wg.x * k * 2u;
    let scales = (k * n) / 8u + (column + c) * groups;
    var acc = vec4<f32>();
    for (var g = first; g < end; g++) {
        var sum = vec4<f32>();
        var xsum = 0.0;
        for (var b = g << (MQB_LG - 6u); b < (g + 1u) << (MQB_LG - 6u); b++) {
            var xs: array<vec4<f32>, 8>;
            let place = (row * k + b * 64u + half * 32u) / 4u;
            for (var e = 0u; e < 8u; e++) {
                let x = mqb_x[place + e];
                xsum += x.x + x.y + x.z + x.w;
                xs[e] = x * vec4<f32>(1.0, 0.0625, 0.00390625, 0.000244140625);
            }
            let at = blocks + b * 128u + c * 2u + half;
            sum += vec4<f32>(
                mqb_block(mqb_w[at], xs),
                mqb_block(mqb_w[at + 2u], xs),
                mqb_block(mqb_w[at + 4u], xs),
                mqb_block(mqb_w[at + 6u], xs),
            );
        }
        let s0 = unpack2x16float(mqb_s[scales + g]);
        let s1 = unpack2x16float(mqb_s[scales + groups + g]);
        let s2 = unpack2x16float(mqb_s[scales + 2u * groups + g]);
        let s3 = unpack2x16float(mqb_s[scales + 3u * groups + g]);
        acc += vec4<f32>(s0.x, s1.x, s2.x, s3.x) * sum + vec4<f32>(s0.y, s1.y, s2.y, s3.y) * xsum;
    }
    mqb_red[li] = acc;
    workgroupBarrier();
    // The first 16 threads add up the slices of four columns each.
    if (li < 16u) {
        var all = vec4<f32>();
        for (var s = 0u; s < MQB_SLICES; s++) {
            all += mqb_red[s * 32u + 2u * li] + mqb_red[s * 32u + 2u * li + 1u];
        }
        let alpha = bitcast<f32>(mqb_params.z);
        let beta = bitcast<f32>(mqb_params.w);
        for (var e = 0u; e < 4u; e++) {
            let at = row * n + column + li * 4u + e;
            var v = alpha * all[e];
            if (beta != 0.0) { v += beta * mqb_out[at]; }
            mqb_out[at] = v;
        }
    }
}
