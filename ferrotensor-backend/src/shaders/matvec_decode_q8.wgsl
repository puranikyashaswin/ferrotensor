// ============================================================================
// DECODE MATRIX-VECTOR PRODUCT, 8-BIT WEIGHTS
// ============================================================================
// out[N] = x[K] @ w[K, N] with w in the format of q8.rs: int8 codes in
// [N, KP] order (KP = K rounded up to 32), four per word, then one f16 scale
// per block of 32 codes, two per word. A column's blocks are contiguous.
//
// A thread owns one output column and one slice of its blocks: workgroup
// (32, 8, 1) covers 32 columns, thread (c, s) takes blocks s, s + 8, s + 16,
// ... of column c. All 32 threads of a row read the same 32 values of x (one
// broadcast), and each reads its own 32 bytes of the column, one sector. The
// 8 slices of a column are added in workgroup memory in slice order, so a
// product gives the same bits on every run.
//
// Per block: the integer codes of 8 words times x, summed in f32, then one
// multiplication by the block's scale. Codes are read with extractBits (a
// sign-extending 8-bit field), which needs no packed-dot-product support.
//
// Two entry points share the code: matvec_decode_q8 covers all of K and
// stores alpha * sum + beta * out; matvec_decode_q8_split workgroup (x, y)
// covers the blocks of the K range y * R .. (y + 1) * R, R = mq8_params.z in
// elements (a multiple of 32), and stores the unscaled sum in
// mq8_out[y * N + column] for matmul_split_reduce to add. K is a multiple
// of 4 (the host checks), so x reads as vec4s; values of x past K read as 0.

const MQ8_COLS: u32 = 32u;    // output columns per workgroup
const MQ8_SLICES: u32 = 8u;   // block slices per column

@group(0) @binding(0) var<storage, read> mq8_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> mq8_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> mq8_out: array<f32>;
@group(0) @binding(3) var<uniform> mq8_params: vec4<u32>; // K, N, alpha bits or rows per split, beta bits or unused

var<workgroup> mq8_part: array<f32, 256>; // [MQ8_SLICES][MQ8_COLS]

// x[4 * i .. 4 * i + 3], or zeros from `kx` vec4s on.
fn mq8_x4(i: u32, kx: u32) -> vec4<f32> {
    if (i < kx) { return mq8_x[i]; }
    return vec4<f32>(0.0);
}

// The four int8 codes of `word` times x.
fn mq8_dot4(word: u32, x: vec4<f32>) -> f32 {
    let i = bitcast<i32>(word);
    let q = vec4<f32>(
        f32(extractBits(i, 0u, 8u)),
        f32(extractBits(i, 8u, 8u)),
        f32(extractBits(i, 16u, 8u)),
        f32(extractBits(i, 24u, 8u)),
    );
    return dot(q, x);
}

// The f16 scale of block `b`, counted over the whole weight.
fn mq8_scale(scale_base: u32, b: u32) -> f32 {
    let w = scale_base + (b >> 1u);
    let word = mq8_w[w >> 2u][w & 3u];
    return unpack2x16float(word)[b & 1u];
}

// The sum over blocks lo, lo + 1, ... of column `col` that fall to `slice`
// (every MQ8_SLICES-th block from lo + slice) and are before `hi`.
fn mq8_slice_sum(col: u32, slice: u32, lo: u32, hi: u32) -> f32 {
    let k = mq8_params.x;
    let n = mq8_params.y;
    let kp = (k + 31u) & ~31u;
    let blocks = kp >> 5u;               // blocks per column
    let scale_base = (n * kp) >> 2u;     // first scale word
    let kx = k >> 2u;                    // vec4s of x
    var acc = 0.0;
    for (var b = lo + slice; b < hi; b += MQ8_SLICES) {
        let base = col * (kp >> 4u) + b * 2u;
        let w0 = mq8_w[base];
        let w1 = mq8_w[base + 1u];
        let xi = b * 8u;
        var s = mq8_dot4(w0.x, mq8_x4(xi, kx));
        s += mq8_dot4(w0.y, mq8_x4(xi + 1u, kx));
        s += mq8_dot4(w0.z, mq8_x4(xi + 2u, kx));
        s += mq8_dot4(w0.w, mq8_x4(xi + 3u, kx));
        s += mq8_dot4(w1.x, mq8_x4(xi + 4u, kx));
        s += mq8_dot4(w1.y, mq8_x4(xi + 5u, kx));
        s += mq8_dot4(w1.z, mq8_x4(xi + 6u, kx));
        s += mq8_dot4(w1.w, mq8_x4(xi + 7u, kx));
        acc = fma(mq8_scale(scale_base, col * blocks + b), s, acc);
    }
    return acc;
}

// The sum over the 8 slices of column `lid.x`, taken in slice order by the
// threads of slice 0. Every thread of the workgroup must call this: it holds
// a barrier.
fn mq8_reduce(lid: vec3<u32>, acc: f32) -> f32 {
    mq8_part[lid.y * MQ8_COLS + lid.x] = acc;
    workgroupBarrier();
    var sum = 0.0;
    for (var s = 0u; s < MQ8_SLICES; s++) {
        sum += mq8_part[s * MQ8_COLS + lid.x];
    }
    return sum;
}

@compute @workgroup_size(32, 8, 1)
fn matvec_decode_q8(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let k = mq8_params.x;
    let n = mq8_params.y;
    // Grids wider than 65535 workgroups spill into y.
    let col = (wg.x + wg.y * nwg.x) * MQ8_COLS + lid.x;
    var acc = 0.0;
    if (col < n) {
        acc = mq8_slice_sum(col, lid.y, 0u, ((k + 31u) & ~31u) >> 5u);
    }
    let sum = mq8_reduce(lid, acc);
    if (lid.y == 0u && col < n) {
        let beta = bitcast<f32>(mq8_params.w);
        var o = bitcast<f32>(mq8_params.z) * sum;
        if (beta != 0.0) { o = o + beta * mq8_out[col]; }
        mq8_out[col] = o;
    }
}

@compute @workgroup_size(32, 8, 1)
fn matvec_decode_q8_split(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let k = mq8_params.x;
    let n = mq8_params.y;
    let col = wg.x * MQ8_COLS + lid.x;
    let blocks = ((k + 31u) & ~31u) >> 5u;
    // The blocks of this split. A range past the end of K is empty.
    let lo = min(blocks, wg.y * (mq8_params.z >> 5u));
    let hi = min(blocks, lo + (mq8_params.z >> 5u));
    var acc = 0.0;
    if (col < n) {
        acc = mq8_slice_sum(col, lid.y, lo, hi);
    }
    let sum = mq8_reduce(lid, acc);
    if (lid.y == 0u && col < n) {
        mq8_out[wg.y * n + col] = sum;
    }
}
