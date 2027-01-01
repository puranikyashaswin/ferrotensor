enable f16;
enable wgpu_cooperative_matrix;

// Attention of many rows of one sequence against its pages (paged_attention.wgsl has their
// layout) on 16x16 cooperative matrices: the online softmax of FlashAttention. A workgroup has 32
// rows of one head and goes over the keys in tiles of 64. Its four subgroups of 32 threads share a
// tile and not the rows: each makes the scores of all rows with 16 of the keys, then a quarter of
// the columns of all outputs. So a matrix of keys or values comes from the f16 cache once for 32
// rows; the kernel of a page and a row reads it once for every row. The queries stand in workgroup
// memory.

@group(0) @binding(0) var<storage, read> pc_q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> pc_k: array<f16>;
@group(0) @binding(2) var<storage, read> pc_v: array<f16>;
@group(0) @binding(3) var<storage, read> pc_table: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> pc_pages: array<u32>;
@group(0) @binding(5) var<storage, read_write> pc_out: array<f32>;
// [first row of the span, its rows, heads, KV heads], [its first page, where its pages begin, scale]
@group(0) @binding(6) var<uniform> pc_params: array<vec4<u32>, 2>;
@group(0) @binding(7) var<storage, read_write> pc_overflows: array<atomic<u32>>;

// 32 rows, padded: the queries, then what they lose by the cut; the softmax weights of 64 keys in
// the same way; scores, then outputs.
var<workgroup> pc_a: array<f16, %QLEN%>;
var<workgroup> pc_b: array<f16, 4608>;
var<workgroup> pc_c: array<f32, %CLEN%>;
var<workgroup> pc_red: array<f32, 128>;
var<workgroup> pc_zero: array<f32, 256>;

// `x` cut to the 11 bits that an f16 value has. A query and a weight are the sum of this and the
// rest, two f16 values: rounded to one, a query moves a large score by a thousandth. The cut is by
// the bits, since a compiler may take a conversion there and back for nothing.
fn pc_high(x: vec4<f32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(x) & vec4<u32>(0xffffe000u));
}

@compute @workgroup_size(128)
fn paged_coop(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let span = pc_params[0];
    let first = span.x + wg.y * 32u;
    let rows = min(span.y - wg.y * 32u, 32u);
    let stride = span.z * %D%u;
    let begin = first * stride + wg.z * %D%u;
    let kv_head = wg.z / (span.z / span.w);
    let sg = li / 32u;
    // Four threads share a row.
    let r = li / 4u;
    let lane = li % 4u;
    pc_zero[li] = 0.0;
    pc_zero[li + 128u] = 0.0;
    var overflow = false;
    for (var at = li; at < 8u * %D%u; at += 128u) {
        let row = at / (%D%u / 4u);
        let c = at % (%D%u / 4u);
        var x = vec4<f32>(0.0);
        if (row < rows) { x = pc_q[begin / 4u + row * (stride / 4u) + c]; }
        overflow = overflow || any(!(abs(x) <= vec4<f32>(65504.0)));
        x = clamp(x, vec4<f32>(-65504.0), vec4<f32>(65504.0));
        let y = vec4<f16>(pc_high(x));
        let z = vec4<f16>(x - pc_high(x));
        let o = row * %QS%u + c * 4u;
        let l = o + 32u * %QS%u;
        pc_a[o] = y.x; pc_a[o + 1u] = y.y; pc_a[o + 2u] = y.z; pc_a[o + 3u] = y.w;
        pc_a[l] = z.x; pc_a[l + 1u] = z.y; pc_a[l + 2u] = z.z; pc_a[l + 3u] = z.w;
    }
    // The positions this row sees, and the tiles that some row of the block sees.
    let sees = pc_table[first + min(r, rows - 1u)].xy;
    let t1 = (pc_table[first + rows - 1u].y + 63u) / 64u;
    let written = pc_table[span.x + span.y - 1u].y;
    let begins = pc_table[first].x;
    var top = -3.0e38;
    var total = 0.0;
    var o: array<f32, %D% / 4>;
    workgroupBarrier();
    for (var t = begins / 64u; t < t1; t++) {
        let place = pc_pages[pc_params[1].y + t / 2u - pc_params[1].x];
        let tile = ((place * span.w + kv_head) * 128u + t % 2u * 64u) * %D%u;
        // The values are asked for with the keys, long before they are needed.
%LOADS%
        for (var b = 0u; b < 32u; b += 16u) {
            var acc0 = coopLoadT<coop_mat16x16<f32, C>>(&pc_zero[0], 16u);
%SCORES%
            coopStoreT(acc0, &pc_c[b * 68u + sg * 16u], 68u);
        }
        workgroupBarrier();
        var s: array<f32, 16>;
        var most = -3.0e38;
        for (var e = 0u; e < 16u; e++) {
            let at = t * 64u + 4u * e + lane;
            let score = pc_c[r * 68u + 4u * e + lane] * bitcast<f32>(pc_params[1].z);
            s[e] = select(-3.0e38, score, at >= sees.x && at < sees.y);
            most = max(most, s[e]);
        }
        pc_red[li] = most;
        workgroupBarrier();
        let old = top;
        top = max(top, max(max(pc_red[4u * r], pc_red[4u * r + 1u]), max(pc_red[4u * r + 2u], pc_red[4u * r + 3u])));
        let live = top > -1.0e37;
        let less = select(1.0, exp(old - top), live);
        // Long conversations have thousands of keys whose weights are tiny and count together. So
        // the largest weight is 2^15 and not 1, in the sum as well, since f16 ends at 2^-25; and the
        // weights of a tile are added to each other first, where f32 does not lose them.
        var part = 0.0;
        for (var e = 0u; e < 16u; e++) {
            let p = select(0.0, 32768.0 * exp(s[e] - top), live);
            part += p;
            let high = pc_high(vec4<f32>(p)).x;
            pc_b[r * 72u + 4u * e + lane] = f16(high);
            pc_b[2304u + r * 72u + 4u * e + lane] = f16(p - high);
        }
        total = total * less + part;
        workgroupBarrier();
        if (t * 64u < begins || t * 64u + 64u > written) {
            // Outside of what the rows see a page can hold what an earlier conversation left, also
            // values that are no numbers, and no weight of 0 takes those out of a product. So such
            // a tile is added up value by value.
            for (var e = 0u; e < %D%u / 4u; e++) {
                o[e] *= less;
                for (var at = max(t * 64u, sees.x); at < min(t * 64u + 64u, sees.y); at++) {
                    let n = at % 64u;
                    let p = f32(pc_b[r * 72u + n]) + f32(pc_b[2304u + r * 72u + n]);
                    o[e] += p * f32(pc_v[tile + n * %D%u + 4u * e + lane]);
                }
            }
            workgroupBarrier();
            continue;
        }
        for (var b = 0u; b < 32u; b += 16u) {
%WEIGHTS%
%OUTPUTS%
        }
        workgroupBarrier();
        for (var e = 0u; e < %D%u / 4u; e++) {
            o[e] = o[e] * less + pc_c[r * %CS%u + 4u * e + lane];
        }
        workgroupBarrier();
    }
    pc_red[li] = total;
    workgroupBarrier();
    for (var e = 0u; e < %D%u / 4u && r < rows; e++) {
        let sum = pc_red[4u * r] + pc_red[4u * r + 1u] + pc_red[4u * r + 2u] + pc_red[4u * r + 3u];
        pc_out[begin + r * stride + 4u * e + lane] = o[e] / sum;
    }
    storageBarrier();
    if (overflow) {
        atomicAdd(&pc_overflows[0], 1u);
        pc_out[begin] = bitcast<f32>(0x7fc00000u);
    }
}
