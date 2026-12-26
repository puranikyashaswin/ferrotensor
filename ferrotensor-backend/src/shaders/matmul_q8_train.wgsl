// ============================================================================
// MATMUL WITH THE 8-BIT TRAINING COPY OF A WEIGHT
// ============================================================================
// Wq[K, N] is in the format of q8.rs: int8 codes in [N, KP] order (KP = K
// rounded up to 32), four per word, then one f16 scale per block of 32 codes,
// two per word; block b of column n is block n * KP / 32 + b.
//
//   mqt_forward:    out[M, N] = alpha * a[M, K] @ Wq       + beta * out
//   mqt_input_grad: out[M, K] = alpha * g[M, N] @ Wq^T     + beta * out
//
// The weight gradient a^T @ g does not read the weight, so it has no kernel
// here.
//
// Each 16x16 workgroup computes a 64x64 tile of `out`, each thread 4x4 of it,
// summed in f32. The codes are staged packed and unpacked in registers. The
// scales are decoded with integer code, so no 16-bit float feature is needed
// and a subnormal scale is not flushed. With beta = 0, out is never read.
// M, K and N need not be multiples of anything: what is past them reads as 0
// and is not written.

// a (forward) or g (input gradient).
@group(0) @binding(0) var<storage, read> mqt_x: array<f32>;
@group(0) @binding(1) var<storage, read> mqt_codes: array<u32>;
@group(0) @binding(2) var<storage, read_write> mqt_out: array<f32>;
@group(0) @binding(3) var<uniform> mqt_params: array<vec4<u32>, 2>; // [M, K, N, 0], [alpha, beta, 0, 0]

// Forward: [64 rows][8 vec4 of k]. Input gradient: [32 n][16 vec4 of rows].
var<workgroup> mqt_xs: array<vec4<f32>, 512>;
// Forward: [64 columns][8 words]. Input gradient: [32 n][2 blocks][8 words].
var<workgroup> mqt_ws: array<u32, 512>;
// Forward: [64 columns]. Input gradient: [32 n][2 blocks].
var<workgroup> mqt_ss: array<f32, 64>;

// The scale of block `b`, counted over the whole weight; the scale words
// start at word `base`.
fn mqt_scale(base: u32, b: u32) -> f32 {
    let h = (mqt_codes[base + (b >> 1u)] >> (16u * (b & 1u))) & 0xffffu;
    let e = h >> 10u;
    let m = h & 1023u;
    if (e == 0u) { return f32(m) * (1.0 / 16777216.0); } // m * 2^-24
    var bits = ((e + 112u) << 23u) | (m << 13u);
    if (e == 31u) { bits = 0x7f800000u | (m << 13u); }
    return bitcast<f32>(bits);
}

// The four int8 codes of a word, lowest byte first.
fn mqt_codes4(word: u32) -> vec4<f32> {
    let i = vec4<i32>(bitcast<i32>(word));
    return vec4<f32>((i << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u));
}

fn mqt_store(i: u32, v: f32) {
    let beta = bitcast<f32>(mqt_params[1].y);
    var o = bitcast<f32>(mqt_params[1].x) * v;
    if (beta != 0.0) { o = o + beta * mqt_out[i]; }
    mqt_out[i] = o;
}

// Stores v to out[r, c .. c + 4] of an out[rows, cols], as far as it goes.
fn mqt_store4(r: u32, c: u32, v: vec4<f32>, rows: u32, cols: u32) {
    if (r >= rows) { return; }
    for (var j = 0u; j < 4u; j++) {
        if (c + j < cols) { mqt_store(r * cols + c + j, v[j]); }
    }
}

// x[row, col] of an x[rows, cols], 0 outside it.
fn mqt_load(row: u32, col: u32, rows: u32, cols: u32) -> f32 {
    if (row >= rows || col >= cols) { return 0.0; }
    return mqt_x[row * cols + col];
}

@compute @workgroup_size(16, 16, 1)
fn mqt_forward(
    @builtin(local_invocation_index) lidx: u32,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let m = mqt_params[0].x;
    let k = mqt_params[0].y;
    let n = mqt_params[0].z;
    let row0 = wg.y * 64u;
    let col0 = wg.x * 64u;
    let blocks = (k + 31u) >> 5u; // blocks per column
    let scale_base = n * blocks * 8u;
    let c4 = lid.x * 4u;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var kb = 0u; kb < blocks; kb++) {
        for (var idx = lidx; idx < 512u; idx += 256u) {
            let row = row0 + idx / 8u;
            let gk = kb * 32u + (idx % 8u) * 4u;
            mqt_xs[idx] = vec4<f32>(
                mqt_load(row, gk, m, k),
                mqt_load(row, gk + 1u, m, k),
                mqt_load(row, gk + 2u, m, k),
                mqt_load(row, gk + 3u, m, k),
            );
            let col = col0 + idx / 8u;
            var word = 0u;
            if (col < n) { word = mqt_codes[(col * blocks + kb) * 8u + idx % 8u]; }
            mqt_ws[idx] = word;
        }
        if (lidx < 64u) {
            var s = 0.0;
            if (col0 + lidx < n) { s = mqt_scale(scale_base, (col0 + lidx) * blocks + kb); }
            mqt_ss[lidx] = s;
        }
        workgroupBarrier();

        // This block's sum of a * code; its column's scale comes after.
        var sum0 = vec4<f32>(0.0);
        var sum1 = vec4<f32>(0.0);
        var sum2 = vec4<f32>(0.0);
        var sum3 = vec4<f32>(0.0);
        for (var kk = 0u; kk < 8u; kk++) {
            // Column j of q: the codes of output column c4 + j for 4 inputs.
            let q = mat4x4<f32>(
                mqt_codes4(mqt_ws[c4 * 8u + kk]),
                mqt_codes4(mqt_ws[(c4 + 1u) * 8u + kk]),
                mqt_codes4(mqt_ws[(c4 + 2u) * 8u + kk]),
                mqt_codes4(mqt_ws[(c4 + 3u) * 8u + kk]),
            );
            sum0 += mqt_xs[(lid.y * 4u) * 8u + kk] * q;
            sum1 += mqt_xs[(lid.y * 4u + 1u) * 8u + kk] * q;
            sum2 += mqt_xs[(lid.y * 4u + 2u) * 8u + kk] * q;
            sum3 += mqt_xs[(lid.y * 4u + 3u) * 8u + kk] * q;
        }
        let s = vec4<f32>(mqt_ss[c4], mqt_ss[c4 + 1u], mqt_ss[c4 + 2u], mqt_ss[c4 + 3u]);
        acc0 = fma(sum0, s, acc0);
        acc1 = fma(sum1, s, acc1);
        acc2 = fma(sum2, s, acc2);
        acc3 = fma(sum3, s, acc3);
        workgroupBarrier();
    }

    let r = row0 + lid.y * 4u;
    let c = col0 + c4;
    mqt_store4(r, c, acc0, m, n);
    mqt_store4(r + 1u, c, acc1, m, n);
    mqt_store4(r + 2u, c, acc2, m, n);
    mqt_store4(r + 3u, c, acc3, m, n);
}

@compute @workgroup_size(16, 16, 1)
fn mqt_input_grad(
    @builtin(local_invocation_index) lidx: u32,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let m = mqt_params[0].x;
    let k = mqt_params[0].y;
    let n = mqt_params[0].z;
    let row0 = wg.y * 64u;
    let kb0 = wg.x * 2u; // the tile's two blocks of 32 inputs
    let blocks = (k + 31u) >> 5u;
    let scale_base = n * blocks * 8u;

    // Rows of out; each holds 4 consecutive inputs.
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var n0 = 0u; n0 < n; n0 += 32u) {
        // g transposed: neighbouring threads load neighbouring n of 4 rows.
        for (var idx = lidx; idx < 512u; idx += 256u) {
            let col = n0 + idx % 32u;
            let row = row0 + (idx / 32u) * 4u;
            mqt_xs[(idx % 32u) * 16u + idx / 32u] = vec4<f32>(
                mqt_load(row, col, m, n),
                mqt_load(row + 1u, col, m, n),
                mqt_load(row + 2u, col, m, n),
                mqt_load(row + 3u, col, m, n),
            );
            let gn = n0 + idx / 16u;
            let gb = kb0 + (idx % 16u) / 8u;
            var word = 0u;
            if (gn < n && gb < blocks) { word = mqt_codes[(gn * blocks + gb) * 8u + idx % 8u]; }
            mqt_ws[idx] = word;
        }
        if (lidx < 64u) {
            let gn = n0 + lidx / 2u;
            let gb = kb0 + lidx % 2u;
            var s = 0.0;
            if (gn < n && gb < blocks) { s = mqt_scale(scale_base, gn * blocks + gb); }
            mqt_ss[lidx] = s;
        }
        workgroupBarrier();

        for (var nn = 0u; nn < 32u; nn++) {
            let x = mqt_xs[nn * 16u + lid.y];
            // Inputs 4 * lid.x .. + 4 of the tile, of weight column n0 + nn.
            let w = mqt_codes4(mqt_ws[nn * 16u + lid.x]) * mqt_ss[nn * 2u + lid.x / 8u];
            acc0 = fma(vec4<f32>(x.x), w, acc0);
            acc1 = fma(vec4<f32>(x.y), w, acc1);
            acc2 = fma(vec4<f32>(x.z), w, acc2);
            acc3 = fma(vec4<f32>(x.w), w, acc3);
        }
        workgroupBarrier();
    }

    let r = row0 + lid.y * 4u;
    let c = wg.x * 64u + lid.x * 4u;
    mqt_store4(r, c, acc0, m, k);
    mqt_store4(r + 1u, c, acc1, m, k);
    mqt_store4(r + 2u, c, acc2, m, k);
    mqt_store4(r + 3u, c, acc3, m, k);
}
