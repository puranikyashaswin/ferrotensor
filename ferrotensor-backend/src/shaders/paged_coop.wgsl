enable f16;
enable wgpu_cooperative_matrix;

// Attention of many rows of one sequence against its pages (paged_attention.wgsl has their
// layout) on 16x16 cooperative matrices: the online softmax of FlashAttention. A workgroup has 64
// rows of one head, 16 for each subgroup of 32 threads, and goes over the keys in tiles of 64. The
// matrices of keys and values come straight from the f16 cache, once for every 16 rows; the kernel
// of a page and a row reads them once for every row.

@group(0) @binding(0) var<storage, read> pc_q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> pc_k: array<f16>;
@group(0) @binding(2) var<storage, read> pc_v: array<f16>;
@group(0) @binding(3) var<storage, read> pc_table: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> pc_pages: array<u32>;
@group(0) @binding(5) var<storage, read_write> pc_out: array<f32>;
// [first row of the span, its rows, heads, KV heads], [its first page, where its pages begin, scale]
@group(0) @binding(6) var<uniform> pc_params: array<vec4<u32>, 2>;
@group(0) @binding(7) var<storage, read_write> pc_overflows: array<atomic<u32>>;

// 64 rows of 64 columns, padded: queries, then softmax weights, and the rest of the weights;
// scores, then outputs.
var<workgroup> pc_a: array<f16, 4608>;
var<workgroup> pc_b: array<f16, 4608>;
var<workgroup> pc_c: array<f32, 4352>;
var<workgroup> pc_red: array<f32, 128>;
var<workgroup> pc_zero: array<f32, 256>;

// `x` cut to the 11 bits that an f16 value has. A query and a weight are the sum of this and the
// rest, two f16 values: rounded to one, a query moves a large score by a thousandth. The cut is by
// the bits, since a compiler may take a conversion there and back for nothing.
fn pc_high(x: vec4<f32>) -> vec4<f32> {
    return bitcast<vec4<f32>>(bitcast<vec4<u32>>(x) & vec4<u32>(0xffffe000u));
}

// Columns `col` to `col` + 63 of the block's queries, which begin at vec4 `base` and are `stride`
// apart, or with `low` what they lose by the cut. Returns whether a value lies outside f16.
fn pc_stage(li: u32, rows: u32, base: u32, stride: u32, col: u32, low: bool) -> bool {
    var bad = false;
    for (var at = li; at < 1024u; at += 128u) {
        var x = vec4<f32>(0.0);
        if (at / 16u < rows) { x = pc_q[base + at / 16u * stride + col / 4u + at % 16u]; }
        bad = bad || any(!(abs(x) <= vec4<f32>(65504.0)));
        let part = select(pc_high(x), x - pc_high(x), low);
        let y = vec4<f16>(clamp(part, vec4<f32>(-65504.0), vec4<f32>(65504.0)));
        let o = at / 16u * 72u + at % 16u * 4u;
        pc_a[o] = y.x; pc_a[o + 1u] = y.y; pc_a[o + 2u] = y.z; pc_a[o + 3u] = y.w;
    }
    return bad;
}

@compute @workgroup_size(128)
fn paged_coop(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let span = pc_params[0];
    let first = span.x + wg.y * 64u;
    let rows = min(span.y - wg.y * 64u, 64u);
    let stride = span.z * %D%u;
    let begin = first * stride + wg.z * %D%u;
    let kv_head = wg.z / (span.z / span.w);
    let rb = li / 32u * 16u;
    // Two threads share a row.
    let r = li / 2u;
    let side = li % 2u;
    pc_zero[li] = 0.0;
    pc_zero[li + 128u] = 0.0;
    var overflow = false;
%QUERIES%
    // The positions this row sees, and the tiles that some row of the block sees.
    let sees = pc_table[first + min(r, rows - 1u)].xy;
    let t1 = (pc_table[first + rows - 1u].y + 63u) / 64u;
    let written = pc_table[span.x + span.y - 1u].y;
    var top = -3.0e38;
    var total = 0.0;
    var o: array<f32, %D% / 2>;
    for (var t = pc_table[first].x / 64u; t < t1; t++) {
        let place = pc_pages[pc_params[1].y + t / 2u - pc_params[1].x];
        let tile = ((place * span.w + kv_head) * 128u + t % 2u * 64u) * %D%u;
        for (var j = 0u; j < 64u; j += 16u) {
            var acc0 = coopLoadT<coop_mat16x16<f32, C>>(&pc_zero[0], 16u);
%SCORES%
            coopStoreT(acc0, &pc_c[rb * 68u + j], 68u);
        }
        workgroupBarrier();
        var s: array<f32, 32>;
        var most = -3.0e38;
        for (var e = 0u; e < 32u; e++) {
            let at = t * 64u + 2u * e + side;
            let score = pc_c[r * 68u + 2u * e + side] * bitcast<f32>(pc_params[1].z);
            s[e] = select(-3.0e38, score, at >= sees.x && at < sees.y);
            most = max(most, s[e]);
        }
        pc_red[li] = most;
        workgroupBarrier();
        let old = top;
        top = max(top, max(pc_red[2u * r], pc_red[2u * r + 1u]));
        let live = top > -1.0e37;
        let less = select(1.0, exp(old - top), live);
        total *= less;
        for (var e = 0u; e < 32u; e++) {
            let p = select(0.0, exp(s[e] - top), live);
            total += p;
            let high = pc_high(vec4<f32>(p)).x;
            pc_a[r * 72u + 2u * e + side] = f16(high);
            pc_b[r * 72u + 2u * e + side] = f16(p - high);
        }
        workgroupBarrier();
%WEIGHTS%
        // Outside of what the rows see a page can hold what an earlier conversation left, also
        // values that are no numbers, and no weight of 0 takes those out of a product. Such a
        // tile goes through the memory of the weights, with zeros in their place.
        let begins = pc_table[first].x;
        let apart = t * 64u < begins || t * 64u + 64u > written;
        for (var col = 0u; col < %D%u; col += 64u) {
            if (apart) {
                workgroupBarrier();
                for (var i = li; i < 4096u; i += 128u) {
                    let at = t * 64u + i / 64u;
                    let x = pc_v[tile + i / 64u * %D%u + col + i % 64u];
                    pc_a[i / 64u * 72u + i % 64u] = select(0.0h, x, at >= begins && at < written);
                }
                workgroupBarrier();
            }
            // One of the two loops runs; naga takes no branch around a load of a matrix.
            for (var n = select(64u, 0u, apart); n < 64u; n += 16u) {
                var acc0 = coopLoadT<coop_mat16x16<f32, C>>(&pc_zero[0], 16u);
%APART%
                coopStoreT(acc0, &pc_c[rb * 68u + n], 68u);
            }
            for (var n = select(0u, 64u, apart); n < 64u; n += 16u) {
                var acc0 = coopLoadT<coop_mat16x16<f32, C>>(&pc_zero[0], 16u);
%OUTPUTS%
                coopStoreT(acc0, &pc_c[rb * 68u + n], 68u);
            }
            workgroupBarrier();
            for (var e = 0u; e < 32u; e++) {
                o[col / 2u + e] = o[col / 2u + e] * less + pc_c[r * 68u + 2u * e + side];
            }
            workgroupBarrier();
        }
    }
    pc_red[li] = total;
    workgroupBarrier();
    for (var e = 0u; e < %D%u / 2u && r < rows; e++) {
        let sum = pc_red[2u * r] + pc_red[2u * r + 1u];
        pc_out[begin + r * stride + 2u * e + side] = o[e] / sum;
    }
    storageBarrier();
    if (overflow) {
        atomicAdd(&pc_overflows[0], 1u);
        pc_out[begin] = bitcast<f32>(0x7fc00000u);
    }
}
