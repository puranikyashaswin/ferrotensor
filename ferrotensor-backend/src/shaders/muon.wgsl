// ============================================================================
// MUON: DIVIDE AN UPDATE BY ITS FROBENIUS NORM
// ============================================================================
// Muon divides each update by its Frobenius norm before the Newton-Schulz
// iterations. Reading the norm back would make the CPU wait for the GPU in
// every optimizer step, so the norm stays on the device: muon_finish_norms
// adds the chunk sums of every matrix of one shape, which the momentum pass or
// sum_squares_partial of kernels.wgsl wrote, and stores 1 / (norm + eps) of
// each (muon_inverse_norm does so for one matrix), and muon_scale_into writes
// an update times its factor into one slot of the stack of matrices the
// iteration runs on.
// The kernels take their sizes from the parameters, so they do not depend on
// the size of a pooled buffer.

@group(0) @binding(0) var<storage, read> muon_sums: array<f32>;
@group(0) @binding(1) var<storage, read_write> muon_inverse: array<f32>;
@group(0) @binding(2) var<uniform> muon_norm_params: vec4<u32>; // chunks, bits of eps, 0, 0

// One invocation: a matrix of 2^28 elements has 65,536 chunk sums.
@compute @workgroup_size(1)
fn muon_inverse_norm() {
    var sum = 0.0;
    for (var i = 0u; i < muon_norm_params.x; i++) {
        sum += muon_sums[i];
    }
    muon_inverse[0] = 1.0 / (sqrt(sum) + bitcast<f32>(muon_norm_params.y));
}

// One workgroup per matrix of a batch of equal-shaped matrices; lane 0
// writes inverse[matrix] = 1 / (sqrt(sum of the matrix's partials) + eps).
@group(0) @binding(0) var<storage, read> mfn_partials: array<f32>;
@group(0) @binding(1) var<storage, read_write> mfn_inverse: array<f32>;
@group(0) @binding(2) var<uniform> mfn_params: vec4<u32>; // chunks per matrix, matrices, bits of eps, 0

var<workgroup> muon_lanes: array<f32, 256>;

// The sum over a workgroup of 256 of one value per lane, in eight levels.
fn muon_lane_sum(lid: u32, v: f32) -> f32 {
    muon_lanes[lid] = v;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) { muon_lanes[lid] += muon_lanes[lid + s]; }
        workgroupBarrier();
    }
    return muon_lanes[0];
}

@compute @workgroup_size(256)
fn muon_finish_norms(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let matrix = wg.x + wg.y * nwg.x;
    if (matrix >= mfn_params.y) { return; } // uniform: whole workgroup exits
    let chunks = mfn_params.x;
    let off = matrix * chunks;
    var acc = 0.0;
    for (var i = lid; i < chunks; i += 256u) {
        acc += mfn_partials[off + i];
    }
    let sum = muon_lane_sum(lid, acc);
    if (lid == 0u) {
        mfn_inverse[matrix] = 1.0 / (sqrt(sum) + bitcast<f32>(mfn_params.z));
    }
}

@group(0) @binding(0) var<storage, read> muon_factor: array<f32>;
@group(0) @binding(1) var<storage, read> muon_x: array<f32>;
@group(0) @binding(2) var<storage, read_write> muon_stack: array<f32>;
@group(0) @binding(3) var<uniform> muon_scale_params: vec4<u32>; // elements, first of the slot, place of the factor, 0

@compute @workgroup_size(64)
fn muon_scale_into(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= muon_scale_params.x) { return; }
    muon_stack[muon_scale_params.y + i] = muon_x[i] * muon_factor[muon_scale_params.z];
}

// ============================================================================
// MUON: THE UPDATE OF ONE WEIGHT
// ============================================================================
// weight = beta * weight + alpha * update, the decoupled weight decay and the
// step in one pass, with the update read from one slot of a stack.

@group(0) @binding(0) var<storage, read> muon_results: array<f32>;
@group(0) @binding(1) var<storage, read_write> muon_weight: array<f32>;
@group(0) @binding(2) var<uniform> muon_update_params: vec4<u32>; // elements, first of the slot, bits of alpha, bits of beta

@compute @workgroup_size(64)
fn muon_update(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= muon_update_params.x) { return; }
    let alpha = bitcast<f32>(muon_update_params.z);
    let beta = bitcast<f32>(muon_update_params.w);
    muon_weight[i] = beta * muon_weight[i] + alpha * muon_results[muon_update_params.y + i];
}

// ============================================================================
// MUON: THE MOMENTUM PASS
// ============================================================================
// buffer = mu * buffer + grad, then grad = grad + mu * buffer (Nesterov) or
// grad = buffer, and the sum of the squares of the new grad: one pass over
// both tensors. One workgroup per chunk of MUON_CHUNK elements; chunk c's sum
// goes to muon_partials[first + c], as sum_squares_partial of kernels.wgsl
// would write it.

const MUON_CHUNK: u32 = 4096u; // SUM_SQUARES_CHUNK

@group(0) @binding(0) var<storage, read_write> muon_buffer: array<f32>;
@group(0) @binding(1) var<storage, read_write> muon_grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> muon_partials: array<f32>;
@group(0) @binding(3) var<uniform> muon_momentum_params: vec4<u32>; // elements, bits of mu, nesterov, first

@compute @workgroup_size(256)
fn muon_momentum(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let chunk = wg.x + wg.y * nwg.x;
    let n = muon_momentum_params.x;
    let start = chunk * MUON_CHUNK;
    if (start >= n) { return; } // uniform: whole workgroup exits
    let end = min(start + MUON_CHUNK, n);
    let mu = bitcast<f32>(muon_momentum_params.y);
    var acc = 0.0;
    for (var i = start + lid; i < end; i += 256u) {
        let g = muon_grad[i];
        let b = mu * muon_buffer[i] + g;
        muon_buffer[i] = b;
        var u = b;
        if (muon_momentum_params.z != 0u) {
            u = g + mu * b;
        }
        muon_grad[i] = u;
        acc += u * u;
    }
    let sum = muon_lane_sum(lid, acc);
    if (lid == 0u) {
        muon_partials[muon_momentum_params.w + chunk] = sum;
    }
}

// ============================================================================
// MUON: THE PRODUCTS OF THE NEWTON-SCHULZ ITERATIONS
// ============================================================================
// out[M, N] = alpha * op(a) @ op(b) + beta * src for row-major f32 matrices,
// plus mp_params[1].w on the diagonal, where mp_params[0].w selects the operand
// layout:
//   0: a is [M, K], b is [K, N]
//   1: a is [M, K], b is [N, K]   (a @ b^T)
//   2: a is [K, M], b is [K, N]   (a^T @ b)
// The tile, the register blocking and the order of the additions are those of
// matmul_blocked (matmul.wgsl). Two things differ.
//   * Each operand is staged along its storage order, so that neighbouring
//     threads read neighbouring elements in every layout.
//   * With mp_params[1].z set the product is symmetric (x @ x^T, x^T @ x, or
//     the product of two symmetric matrices that commute). Only the tiles on
//     and below the diagonal are computed, and those below it are written to
//     their mirrored places too. The result is that of the full product, to
//     rounding when the two matrices differ.
// With beta = 0 the kernel never reads src.
// The z of the dispatch counts the matrices of a stack. Every operand holds
// them one after another, and each z computes one of them.

const MP_BM: u32 = 64u;
const MP_BN: u32 = 64u;
const MP_BK: u32 = 16u;
const MP_BS_ROW: u32 = 17u;

@group(0) @binding(0) var<storage, read> mp_a: array<f32>;
@group(0) @binding(1) var<storage, read> mp_b: array<f32>;
@group(0) @binding(2) var<storage, read> mp_src: array<f32>;
@group(0) @binding(3) var<storage, read_write> mp_out: array<f32>;
@group(0) @binding(4) var<uniform> mp_params: array<vec4<u32>, 2>; // [M, K, N, mode], [alpha, beta, symmetric, diagonal]

var<workgroup> mp_as4: array<vec4<f32>, 256>; // [MP_BK][MP_BM / 4]
var<workgroup> mp_bs4: array<vec4<f32>, 272>; // [MP_BK][MP_BS_ROW], last vec4 unused

fn mp_store(i: u32, v: f32, add: f32) {
    let beta = bitcast<f32>(mp_params[1].y);
    var o = bitcast<f32>(mp_params[1].x) * v;
    if (beta != 0.0) { o = o + beta * mp_src[i]; }
    mp_out[i] = o + add;
}

// `base` is where the operand's matrix of this z starts.
fn mp_load_a(base: u32, gm: u32, gk: u32, m: u32, k: u32, mode: u32) -> f32 {
    if (gm >= m || gk >= k) { return 0.0; }
    if (mode == 2u) { return mp_a[base + gk * m + gm]; }
    return mp_a[base + gm * k + gk];
}

fn mp_load_b(base: u32, gk: u32, gn: u32, k: u32, n: u32, mode: u32) -> f32 {
    if (gn >= n || gk >= k) { return 0.0; }
    if (mode == 1u) { return mp_b[base + gn * k + gk]; }
    return mp_b[base + gk * n + gn];
}

@compute @workgroup_size(16, 16, 1)
fn muon_product(
    @builtin(local_invocation_index) lidx: u32,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let m = mp_params[0].x;
    let k = mp_params[0].y;
    let n = mp_params[0].z;
    let mode = mp_params[0].w;
    let symmetric = mp_params[1].z != 0u;
    // The tiles above the diagonal of a symmetric product are written by the
    // tiles below it.
    if (symmetric && wg.x > wg.y) { return; }
    let mirror = symmetric && wg.x < wg.y;
    // Whether consecutive k of one row are adjacent in the operand's storage.
    let a_k_inner = mode != 2u;
    let b_k_inner = mode == 1u;
    let row0 = wg.y * MP_BM;
    let col0 = wg.x * MP_BN;
    let base_a = wg.z * m * k;
    let base_b = wg.z * k * n;
    let base_out = wg.z * m * n;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var k0 = 0u; k0 < k; k0 += MP_BK) {
        for (var idx = lidx; idx < MP_BK * MP_BM / 4u; idx += 256u) {
            var kk = idx / (MP_BM / 4u);
            var m4 = (idx % (MP_BM / 4u)) * 4u;
            if (a_k_inner) {
                kk = idx % MP_BK;
                m4 = (idx / MP_BK) * 4u;
            }
            let gk = k0 + kk;
            let gm = row0 + m4;
            mp_as4[kk * (MP_BM / 4u) + m4 / 4u] = vec4<f32>(
                mp_load_a(base_a, gm, gk, m, k, mode),
                mp_load_a(base_a, gm + 1u, gk, m, k, mode),
                mp_load_a(base_a, gm + 2u, gk, m, k, mode),
                mp_load_a(base_a, gm + 3u, gk, m, k, mode),
            );
        }
        for (var idx = lidx; idx < MP_BK * MP_BN / 4u; idx += 256u) {
            var kk = idx / (MP_BN / 4u);
            var n4 = (idx % (MP_BN / 4u)) * 4u;
            if (b_k_inner) {
                kk = idx % MP_BK;
                n4 = (idx / MP_BK) * 4u;
            }
            let gk = k0 + kk;
            let gn = col0 + n4;
            mp_bs4[kk * MP_BS_ROW + n4 / 4u] = vec4<f32>(
                mp_load_b(base_b, gk, gn, k, n, mode),
                mp_load_b(base_b, gk, gn + 1u, k, n, mode),
                mp_load_b(base_b, gk, gn + 2u, k, n, mode),
                mp_load_b(base_b, gk, gn + 3u, k, n, mode),
            );
        }
        workgroupBarrier();

        for (var kk = 0u; kk < MP_BK; kk++) {
            let a0 = mp_as4[kk * (MP_BM / 4u) + lid.y];
            let b0 = mp_bs4[kk * MP_BS_ROW + lid.x];
            acc0 = fma(vec4<f32>(a0.x), b0, acc0);
            acc1 = fma(vec4<f32>(a0.y), b0, acc1);
            acc2 = fma(vec4<f32>(a0.z), b0, acc2);
            acc3 = fma(vec4<f32>(a0.w), b0, acc3);
        }
        workgroupBarrier();
    }

    var acc = array<vec4<f32>, 4>(acc0, acc1, acc2, acc3);
    let col = col0 + lid.x * 4u;
    for (var i = 0u; i < 4u; i++) {
        let r = row0 + lid.y * 4u + i;
        if (r >= m) { break; }
        for (var j = 0u; j < 4u; j++) {
            let c = col + j;
            if (c >= n) { break; }
            let v = acc[i][j];
            // A mirrored value is off the diagonal, so it takes no addition.
            var add = 0.0;
            if (r == c) { add = bitcast<f32>(mp_params[1].w); }
            mp_store(base_out + r * n + c, v, add);
            if (mirror) { mp_store(base_out + c * n + r, v, add); }
        }
    }
}
