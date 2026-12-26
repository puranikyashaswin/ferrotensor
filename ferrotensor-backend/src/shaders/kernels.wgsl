// --- Dispatch ---
// 1-D kernels may be launched on a 2-D grid when they need more than 65535
// workgroups; they rebuild a linear index from gid.x + gid.y * grid width.

// --- Bindings ---
// We use generic bindings (0,1,2,3) to reuse layouts across pipelines where possible

// --- Row reductions ---
// Row kernels run one 256-thread workgroup per row (row = wg.x + wg.y *
// grid width) and reduce through workgroup memory.
const ROW_WG: u32 = 256u;
var<workgroup> row_red: array<f32, 256>;

fn row_index(wg: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return wg.x + wg.y * nwg.x;
}

fn row_sum(lid: u32, v: f32) -> f32 {
    row_red[lid] = v;
    workgroupBarrier();
    for (var s = ROW_WG / 2u; s > 0u; s = s >> 1u) {
        if (lid < s) { row_red[lid] += row_red[lid + s]; }
        workgroupBarrier();
    }
    let r = row_red[0];
    workgroupBarrier();
    return r;
}

fn row_max(lid: u32, v: f32) -> f32 {
    row_red[lid] = v;
    workgroupBarrier();
    for (var s = ROW_WG / 2u; s > 0u; s = s >> 1u) {
        if (lid < s) { row_red[lid] = max(row_red[lid], row_red[lid + s]); }
        workgroupBarrier();
    }
    let r = row_red[0];
    workgroupBarrier();
    return r;
}

// --- 1. Matrix multiplication lives in matmul.wgsl ---

// --- 2. Rotary Positional Embeddings (RoPE) ---
@group(0) @binding(0) var<storage, read_write> rope_data: array<ACT>;
@group(0) @binding(1) var<storage, read> rope_inv_freq: array<f32>; // head_dim / 2 inverse frequencies, read when the table flag is set
@group(0) @binding(2) var<uniform> rope_params: array<vec4<u32>, 2>; // [head_dim, seq, pos, heads], [theta bits, inverse, table flag, element count]

@compute @workgroup_size(64)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let idx = global_id.x;
    let head_dim = rope_params[0].x;
    let half_dim = head_dim / 2u;
    let token_idx = idx / half_dim;
    let dim_idx = idx % half_dim;
    let seq_len = rope_params[0].y;
    let base_pos = rope_params[0].z;
    let heads = max(rope_params[0].w, 1u); // head vectors per token
    let pos = f32(base_pos + (token_idx / heads) % seq_len);
    let freq_exp = -2.0 * f32(dim_idx) / f32(head_dim);
    // inverse = 1 rotates by -angle: the transposed rotation, i.e. the backward pass.
    let dir = select(1.0, -1.0, rope_params[1].y != 0u);
    // The table (scaled RoPE) replaces theta^(-2i/d); without it the angle is as before.
    var inv_freq = 0.0;
    if (rope_params[1].z != 0u) {
        inv_freq = rope_inv_freq[dim_idx];
    } else {
        inv_freq = pow(bitcast<f32>(rope_params[1].x), freq_exp);
    }
    let angle = dir * pos * inv_freq;
    let cos_a = cos(angle);
    let sin_a = sin(angle);
    let idx1 = token_idx * head_dim + dim_idx;
    let idx2 = idx1 + half_dim;
    if (idx1 >= act_len_or(arrayLength(&rope_data), rope_params[1].w)) { return; }
    let v1 = act_load(rope_data[idx1]);
    let v2 = act_load(rope_data[idx2]);
    rope_data[idx1] = act_store(v1 * cos_a - v2 * sin_a);
    rope_data[idx2] = act_store(v1 * sin_a + v2 * cos_a);
}

// Out of place: rotates ropo_src into ropo_dst, so an autograd op needs no
// copy of its input (forward) or of the upstream gradient (backward). The
// math is rope's, line for line, so both give the same bits. Its uniform
// comes last, as in every other kernel here: a version with the uniform at
// binding 1 between the two buffers wrote nothing on Metal and lost the
// device on DX12 (WARP), while software Vulkan passed. The table of scaled
// RoPE sits before the uniform for the same reason.
@group(0) @binding(0) var<storage, read> ropo_src: array<ACT>;
@group(0) @binding(1) var<storage, read_write> ropo_dst: array<ACT>;
@group(0) @binding(2) var<storage, read> ropo_inv_freq: array<f32>; // as rope_inv_freq
@group(0) @binding(3) var<uniform> ropo_params: array<vec4<u32>, 2>; // as rope_params

@compute @workgroup_size(64)
fn rope_out(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let idx = global_id.x;
    let head_dim = ropo_params[0].x;
    let half_dim = head_dim / 2u;
    let token_idx = idx / half_dim;
    let dim_idx = idx % half_dim;
    let seq_len = ropo_params[0].y;
    let base_pos = ropo_params[0].z;
    let heads = max(ropo_params[0].w, 1u);
    let pos = f32(base_pos + (token_idx / heads) % seq_len);
    let freq_exp = -2.0 * f32(dim_idx) / f32(head_dim);
    let dir = select(1.0, -1.0, ropo_params[1].y != 0u);
    var inv_freq = 0.0;
    if (ropo_params[1].z != 0u) {
        inv_freq = ropo_inv_freq[dim_idx];
    } else {
        inv_freq = pow(bitcast<f32>(ropo_params[1].x), freq_exp);
    }
    let angle = dir * pos * inv_freq;
    let cos_a = cos(angle);
    let sin_a = sin(angle);
    let idx1 = token_idx * head_dim + dim_idx;
    let idx2 = idx1 + half_dim;
    if (idx1 >= act_len_or(arrayLength(&ropo_dst), ropo_params[1].w)) { return; }
    let v1 = act_load(ropo_src[idx1]);
    let v2 = act_load(ropo_src[idx2]);
    ropo_dst[idx1] = act_store(v1 * cos_a - v2 * sin_a);
    ropo_dst[idx2] = act_store(v1 * sin_a + v2 * cos_a);
}

// --- 3. RMSNorm ---
@group(0) @binding(0) var<storage, read> rms_input: array<ACT>;
@group(0) @binding(1) var<storage, read> rms_weight: array<f32>;
@group(0) @binding(2) var<storage, read_write> rms_out: array<ACT>;
@group(0) @binding(3) var<uniform> rms_params: vec4<u32>; // size, rows, eps bits, 0

@compute @workgroup_size(256)
fn rms_norm(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
            @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = row_index(wg, nwg);
    let size = rms_params.x;
    if (row >= rms_params.y) { return; } // uniform: whole workgroup exits
    let off = row * size;
    var ss = 0.0;
    for (var i = lid; i < size; i += ROW_WG) {
        let v = act_load(rms_input[off + i]);
        ss += v * v;
    }
    ss = row_sum(lid, ss);
    let inv_rms = 1.0 / sqrt(ss / f32(size) + bitcast<f32>(rms_params.z));
    for (var i = lid; i < size; i += ROW_WG) {
        rms_out[off + i] = act_store(act_load(rms_input[off + i]) * inv_rms * rms_weight[i]);
    }
}

// Residual add and RMSNorm in one pass, one workgroup per row:
// sum = a + b (written to arn_sum) and out = sum / rms(sum) * weight. Each lane
// adds, squares and reduces its elements in the order of `add` followed by
// `rms_norm`, so both outputs have the bits of the two kernels run one after
// the other: the sum is squared as it is stored. The second pass reads back the
// values this lane wrote itself.
@group(0) @binding(0) var<storage, read> arn_a: array<ACT>;
@group(0) @binding(1) var<storage, read> arn_b: array<ACT>;
@group(0) @binding(2) var<storage, read> arn_weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> arn_sum: array<ACT>;
@group(0) @binding(4) var<storage, read_write> arn_out: array<ACT>;
@group(0) @binding(5) var<uniform> arn_params: vec4<u32>; // size, rows, eps bits, 0

@compute @workgroup_size(256)
fn add_rms_norm(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
                @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = row_index(wg, nwg);
    let size = arn_params.x;
    if (row >= arn_params.y) { return; } // uniform: whole workgroup exits
    let off = row * size;
    var ss = 0.0;
    for (var i = lid; i < size; i += ROW_WG) {
        let stored = act_store(act_load(arn_a[off + i]) + act_load(arn_b[off + i]));
        arn_sum[off + i] = stored;
        let v = act_load(stored);
        ss += v * v;
    }
    ss = row_sum(lid, ss);
    let inv_rms = 1.0 / sqrt(ss / f32(size) + bitcast<f32>(arn_params.z));
    for (var i = lid; i < size; i += ROW_WG) {
        arn_out[off + i] = act_store(act_load(arn_sum[off + i]) * inv_rms * arn_weight[i]);
    }
}

// RMSNorm backward, one workgroup per row. With inv = 1 / rms(x):
// grad_x = g * w * inv - x * inv^3 * sum(g * w * x) / size.
// Each row's inv is kept for rms_norm_backward_weight. With beta != 0 the result
// is added to grad_x's earlier contents (beta * grad_x + the gradient); with
// beta = 0 grad_x is never read.
@group(0) @binding(0) var<storage, read> rmsb_x: array<ACT>;
@group(0) @binding(1) var<storage, read> rmsb_g: array<ACT>;
@group(0) @binding(2) var<storage, read> rmsb_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> rmsb_gx: array<ACT>;
@group(0) @binding(4) var<storage, read_write> rmsb_inv: array<f32>;
@group(0) @binding(5) var<uniform> rmsb_params: vec4<u32>; // size, rows, eps bits, beta bits

var<workgroup> norm_red2: array<vec2<f32>, 256>;

fn norm_sum2(lid: u32, v: vec2<f32>) -> vec2<f32> {
    norm_red2[lid] = v;
    workgroupBarrier();
    for (var s = ROW_WG / 2u; s > 0u; s = s >> 1u) {
        if (lid < s) { norm_red2[lid] += norm_red2[lid + s]; }
        workgroupBarrier();
    }
    let r = norm_red2[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(256)
fn rms_norm_backward(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
                     @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = row_index(wg, nwg);
    let size = rmsb_params.x;
    if (row >= rmsb_params.y) { return; } // uniform: whole workgroup exits
    let off = row * size;
    var ss = 0.0;
    var gwx = 0.0;
    for (var i = lid; i < size; i += ROW_WG) {
        let xv = act_load(rmsb_x[off + i]);
        ss += xv * xv;
        gwx += act_load(rmsb_g[off + i]) * rmsb_w[i] * xv;
    }
    let sums = norm_sum2(lid, vec2<f32>(ss, gwx));
    let inv = 1.0 / sqrt(sums.x / f32(size) + bitcast<f32>(rmsb_params.z));
    let coef = sums.y * inv * inv * inv / f32(size);
    let beta = bitcast<f32>(rmsb_params.w);
    for (var i = lid; i < size; i += ROW_WG) {
        let gv = act_load(rmsb_g[off + i]) * rmsb_w[i] * inv - act_load(rmsb_x[off + i]) * coef;
        if (beta == 0.0) {
            rmsb_gx[off + i] = act_store(gv);
        } else {
            rmsb_gx[off + i] = act_store(beta * act_load(rmsb_gx[off + i]) + gv);
        }
    }
    if (lid == 0u) { rmsb_inv[row] = inv; }
}

// grad_w[i] = sum over rows of g * x * inv, 64 features x 4 row stripes per workgroup.
@group(0) @binding(0) var<storage, read> rmsw_x: array<ACT>;
@group(0) @binding(1) var<storage, read> rmsw_g: array<ACT>;
@group(0) @binding(2) var<storage, read> rmsw_inv: array<f32>;
@group(0) @binding(3) var<storage, read_write> rmsw_gw: array<f32>;
@group(0) @binding(4) var<uniform> rmsw_params: vec4<u32>; // size, rows, 0, 0

@compute @workgroup_size(64, 4, 1)
fn rms_norm_backward_weight(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = wg.x * 64u + lid.x + wg.y * nwg.x * 64u;
    let size = rmsw_params.x;
    var acc = 0.0;
    if (i < size) {
        for (var r = lid.y; r < rmsw_params.y; r += 4u) {
            acc += act_load(rmsw_g[r * size + i]) * act_load(rmsw_x[r * size + i]) * rmsw_inv[r];
        }
    }
    norm_red2[lid.y * 64u + lid.x] = vec2<f32>(acc, 0.0);
    workgroupBarrier();
    if (lid.y == 0u && i < size) {
        rmsw_gw[i] = norm_red2[lid.x].x
            + norm_red2[64u + lid.x].x
            + norm_red2[128u + lid.x].x
            + norm_red2[192u + lid.x].x;
    }
}
// --- 3b. LayerNorm ---
// y = (x - mean) * rstd * w + b over each row, one workgroup per row. The
// variance is the mean of (x - mean)^2 from a second pass over the row: the
// one-pass form E[x^2] - mean^2 loses every digit of it when the mean is
// large against the spread. Each row's mean and rstd = 1 / sqrt(var + eps) go
// to ln_stats at [2 * row] and [2 * row + 1] for the backward kernels.
@group(0) @binding(0) var<storage, read> ln_input: array<ACT>;
@group(0) @binding(1) var<storage, read> ln_weight: array<f32>;
@group(0) @binding(2) var<storage, read> ln_bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> ln_out: array<ACT>;
@group(0) @binding(4) var<storage, read_write> ln_stats: array<f32>;
@group(0) @binding(5) var<uniform> ln_params: vec4<u32>; // size, rows, eps bits, 0

@compute @workgroup_size(256)
fn layer_norm(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
              @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = row_index(wg, nwg);
    let size = ln_params.x;
    if (row >= ln_params.y) { return; } // uniform: whole workgroup exits
    let off = row * size;
    var total = 0.0;
    for (var i = lid; i < size; i += ROW_WG) {
        total += act_load(ln_input[off + i]);
    }
    let mean = row_sum(lid, total) / f32(size);
    var sq = 0.0;
    for (var i = lid; i < size; i += ROW_WG) {
        let d = act_load(ln_input[off + i]) - mean;
        sq += d * d;
    }
    let rstd = 1.0 / sqrt(row_sum(lid, sq) / f32(size) + bitcast<f32>(ln_params.z));
    for (var i = lid; i < size; i += ROW_WG) {
        ln_out[off + i] =
            act_store((act_load(ln_input[off + i]) - mean) * rstd * ln_weight[i] + ln_bias[i]);
    }
    if (lid == 0u) {
        ln_stats[2u * row] = mean;
        ln_stats[2u * row + 1u] = rstd;
    }
}

// LayerNorm backward for the input, one workgroup per row. With xhat =
// (x - mean) * rstd and gw = g * w:
// grad_x = rstd * (gw - mean(gw) - xhat * mean(gw * xhat)).
@group(0) @binding(0) var<storage, read> lnb_x: array<ACT>;
@group(0) @binding(1) var<storage, read> lnb_g: array<ACT>;
@group(0) @binding(2) var<storage, read> lnb_w: array<f32>;
@group(0) @binding(3) var<storage, read> lnb_stats: array<f32>;
@group(0) @binding(4) var<storage, read_write> lnb_gx: array<ACT>;
@group(0) @binding(5) var<uniform> lnb_params: vec4<u32>; // size, rows, 0, 0

@compute @workgroup_size(256)
fn layer_norm_backward(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
                       @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = row_index(wg, nwg);
    let size = lnb_params.x;
    if (row >= lnb_params.y) { return; } // uniform: whole workgroup exits
    let off = row * size;
    let mean = lnb_stats[2u * row];
    let rstd = lnb_stats[2u * row + 1u];
    var s1 = 0.0;
    var s2 = 0.0;
    for (var i = lid; i < size; i += ROW_WG) {
        let gw = act_load(lnb_g[off + i]) * lnb_w[i];
        s1 += gw;
        s2 += gw * (act_load(lnb_x[off + i]) - mean) * rstd;
    }
    let sums = norm_sum2(lid, vec2<f32>(s1, s2)) / f32(size);
    for (var i = lid; i < size; i += ROW_WG) {
        let gw = act_load(lnb_g[off + i]) * lnb_w[i];
        let xhat = (act_load(lnb_x[off + i]) - mean) * rstd;
        lnb_gx[off + i] = act_store(rstd * (gw - sums.x - xhat * sums.y));
    }
}

// grad_w[i] = sum over rows of g * xhat and grad_b[i] = sum over rows of g,
// 64 features x 4 row stripes per workgroup. Bit 0 of params.z asks for grad_w
// and bit 1 for grad_b; a frozen one is not read or written.
@group(0) @binding(0) var<storage, read> lnw_x: array<ACT>;
@group(0) @binding(1) var<storage, read> lnw_g: array<ACT>;
@group(0) @binding(2) var<storage, read> lnw_stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> lnw_gw: array<f32>;
@group(0) @binding(4) var<storage, read_write> lnw_gb: array<f32>;
@group(0) @binding(5) var<uniform> lnw_params: vec4<u32>; // size, rows, flags, 0

@compute @workgroup_size(64, 4, 1)
fn layer_norm_backward_affine(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = wg.x * 64u + lid.x + wg.y * nwg.x * 64u;
    let size = lnw_params.x;
    let want_w = (lnw_params.z & 1u) != 0u;
    let want_b = (lnw_params.z & 2u) != 0u;
    var acc_w = 0.0;
    var acc_b = 0.0;
    if (i < size) {
        for (var r = lid.y; r < lnw_params.y; r += 4u) {
            let g = act_load(lnw_g[r * size + i]);
            if (want_w) {
                let x = act_load(lnw_x[r * size + i]);
                acc_w += g * (x - lnw_stats[2u * r]) * lnw_stats[2u * r + 1u];
            }
            if (want_b) {
                acc_b += g;
            }
        }
    }
    norm_red2[lid.y * 64u + lid.x] = vec2<f32>(acc_w, acc_b);
    workgroupBarrier();
    if (lid.y == 0u && i < size) {
        let total = norm_red2[lid.x]
            + norm_red2[64u + lid.x]
            + norm_red2[128u + lid.x]
            + norm_red2[192u + lid.x];
        if (want_w) { lnw_gw[i] = total.x; }
        if (want_b) { lnw_gb[i] = total.y; }
    }
}

// --- 4. SiLU ---
@group(0) @binding(0) var<storage, read> silu_input: array<ACT>;
@group(0) @binding(1) var<storage, read_write> silu_out: array<ACT>;
@compute @workgroup_size(64)
fn silu(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&silu_out))) { return; }
    let x = act_load(silu_input[i]);
    silu_out[i] = act_store(x * (1.0 / (1.0 + exp(-x))));
}

// --- 5. Softmax ---
@group(0) @binding(0) var<storage, read> sm_input: array<ACT>;
@group(0) @binding(1) var<storage, read_write> sm_out: array<ACT>;
@group(0) @binding(2) var<uniform> sm_params: vec2<u32>;

@compute @workgroup_size(256)
fn softmax(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
           @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = row_index(wg, nwg);
    let len = sm_params.x;
    if (row >= sm_params.y) { return; } // uniform: whole workgroup exits
    let off = row * len;
    var mx = -3.4e38;
    var sum = 0.0;
    for (var i = lid; i < len; i += ROW_WG) {
        let x = act_load(sm_input[off + i]);
        if (x > mx) {
            sum = sum * exp(mx - x) + 1.0;
            mx = x;
        } else {
            sum += exp(x - mx);
        }
    }
    let m_global = row_max(lid, mx);
    let scaled_sum = sum * exp(mx - m_global);
    let inv = 1.0 / row_sum(lid, scaled_sum);
    for (var i = lid; i < len; i += ROW_WG) {
        sm_out[off + i] = act_store(exp(act_load(sm_input[off + i]) - m_global) * inv);
    }
}
// --- 6. Add & Mul ---
@group(0) @binding(0) var<storage, read> bin_a: array<ACT>;
@group(0) @binding(1) var<storage, read> bin_b: array<ACT>;
@group(0) @binding(2) var<storage, read_write> bin_out: array<ACT>;

@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&bin_out))) { return; }
    bin_out[i] = act_store(act_load(bin_a[i]) + act_load(bin_b[i]));
}

@compute @workgroup_size(64)
fn mul(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&bin_out))) { return; }
    bin_out[i] = act_store(act_load(bin_a[i]) * act_load(bin_b[i]));
}

// --- 7. Dequantize ---
@group(0) @binding(0) var<storage, read> deq_in: array<u32>;
@group(0) @binding(1) var<storage, read_write> deq_out: array<f32>;
@compute @workgroup_size(64)
fn dequantize(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    let base = i * 4u;
    if (i >= arrayLength(&deq_in)) { return; }
    let p = deq_in[i];
    if (base < arrayLength(&deq_out)) { deq_out[base] = f32(p & 0xFFu); }
    if (base+1u < arrayLength(&deq_out)) { deq_out[base+1u] = f32((p >> 8u) & 0xFFu); }
    if (base+2u < arrayLength(&deq_out)) { deq_out[base+2u] = f32((p >> 16u) & 0xFFu); }
    if (base+3u < arrayLength(&deq_out)) { deq_out[base+3u] = f32((p >> 24u) & 0xFFu); }
}

// --- 8. Top-K Sampling ---
@group(0) @binding(0) var<storage, read> tk_input: array<ACT>;
@group(0) @binding(1) var<storage, read_write> tk_out_idx: array<u32>;
// x = k, y = the number of values in tk_input: what lies past them in its
// buffer is not read.
@group(0) @binding(2) var<uniform> tk_params: vec4<u32>;

var<workgroup> tk_found: array<u32, 256>;
var<workgroup> tk_val: array<f32, 256>;
var<workgroup> tk_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn top_k(@builtin(local_invocation_index) lid: u32) {
    // Each iteration scans tk_input across 256 threads and reduces in workgroup
    // memory, keeping the previous pick in registers/workgroup memory without
    // reading back from tk_out_idx. Order: larger value first, then lower index.
    let k = tk_params.x;
    let len = tk_params.y;
    var prev_v = 0.0;
    var prev_idx = 0u;
    for (var i = 0u; i < k; i = i + 1u) {
        var found = false;
        var max_v = 0.0;
        var max_idx = 0u;
        for (var j = lid; j < len; j += ROW_WG) {
            let v = act_load(tk_input[j]);
            let after_prev = i == 0u || v < prev_v || (v == prev_v && j > prev_idx);
            if (after_prev && (!found || v > max_v || (v == max_v && j < max_idx))) {
                found = true;
                max_v = v;
                max_idx = j;
            }
        }
        tk_found[lid] = select(0u, 1u, found);
        tk_val[lid] = max_v;
        tk_idx[lid] = max_idx;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s >>= 1u) {
            if (lid < s && tk_found[lid + s] != 0u) {
                let rv = tk_val[lid + s];
                let ri = tk_idx[lid + s];
                if (tk_found[lid] == 0u || rv > tk_val[lid] || (rv == tk_val[lid] && ri < tk_idx[lid])) {
                    tk_found[lid] = 1u;
                    tk_val[lid] = rv;
                    tk_idx[lid] = ri;
                }
            }
            workgroupBarrier();
        }
        if (lid == 0u) {
            tk_out_idx[i] = tk_idx[0];
        }
        prev_v = tk_val[0];
        prev_idx = tk_idx[0];
        workgroupBarrier();
    }
}

// --- Argmax per row ---
// One workgroup per row of [rows, am_len]. Values are compared as
// f32::total_cmp orders them and the last of equal maxima wins, as in the
// host `argmax` greedy decoding used before; reading raw bits keeps a NaN's
// sign and payload.
@group(0) @binding(0) var<storage, read> am_bits: array<u32>;
@group(0) @binding(1) var<storage, read_write> am_out: array<u32>;
@group(0) @binding(2) var<uniform> am_len: u32;

var<workgroup> am_key: array<u32, 256>;
var<workgroup> am_idx: array<u32, 256>;

// A key whose unsigned order is f32::total_cmp's order of the bits.
fn am_order_key(bits: u32) -> u32 {
    if ((bits & 0x80000000u) != 0u) { return ~bits; }
    return bits | 0x80000000u;
}

@compute @workgroup_size(256)
fn argmax_rows(@builtin(local_invocation_index) lid: u32,
               @builtin(workgroup_id) wg: vec3<u32>,
               @builtin(num_workgroups) nwg: vec3<u32>) {
    let len = am_len;
    let base = row_index(wg, nwg) * len;
    // A thread with no elements keeps (0, 0), which never beats a real
    // element: 0 is the lowest key, and on equal keys the larger index wins.
    var key = 0u;
    var idx = 0u;
    for (var i = lid; i < len; i += ROW_WG) {
        let ki = act_argmax_key(base + i);
        if (ki >= key) { key = ki; idx = i; }
    }
    am_key[lid] = key;
    am_idx[lid] = idx;
    workgroupBarrier();
    for (var s = ROW_WG / 2u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            let other_key = am_key[lid + s];
            let other_idx = am_idx[lid + s];
            if (other_key > am_key[lid] || (other_key == am_key[lid] && other_idx > am_idx[lid])) {
                am_key[lid] = other_key;
                am_idx[lid] = other_idx;
            }
        }
        workgroupBarrier();
    }
    if (lid == 0u) { am_out[row_index(wg, nwg)] = am_idx[0]; }
}

// --- 9. Backward Kernels (Clean: No Accumulation) ---
@group(0) @binding(3) var<storage, read> add_grad_out: array<ACT>;
@group(0) @binding(4) var<storage, read_write> add_grad_a: array<ACT>;
@group(0) @binding(5) var<storage, read_write> add_grad_b: array<ACT>;
@compute @workgroup_size(64)
fn add_backward(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&add_grad_out))) { return; }
    let g = act_load(add_grad_out[i]);
    add_grad_a[i] = act_store(g);
    add_grad_b[i] = act_store(g);
}

@group(0) @binding(3) var<storage, read> mul_grad_out: array<ACT>;
@group(0) @binding(4) var<storage, read> mul_in_a: array<ACT>;
@group(0) @binding(5) var<storage, read> mul_in_b: array<ACT>;
@group(0) @binding(6) var<storage, read_write> mul_grad_a: array<ACT>;
@group(0) @binding(7) var<storage, read_write> mul_grad_b: array<ACT>;
@compute @workgroup_size(64)
fn mul_backward(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&mul_grad_out))) { return; }
    let g = act_load(mul_grad_out[i]);
    mul_grad_a[i] = act_store(g * act_load(mul_in_b[i]));
    mul_grad_b[i] = act_store(g * act_load(mul_in_a[i]));
}

@group(0) @binding(3) var<storage, read> silu_bk_grad_out: array<ACT>;
@group(0) @binding(4) var<storage, read> silu_bk_input: array<ACT>;
@group(0) @binding(5) var<storage, read_write> silu_bk_grad_in: array<ACT>;
@compute @workgroup_size(64)
fn silu_backward_real(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&silu_bk_grad_out))) { return; }
    let x = act_load(silu_bk_input[i]);
    let s = 1.0 / (1.0 + exp(-x));
    silu_bk_grad_in[i] = act_store(act_load(silu_bk_grad_out[i]) * s * (1.0 + x * (1.0 - s)));
}

// --- 4b. GELU ---
// Both forms are element-wise.
// tanh form (GPT-2 "gelu_new", BLOOM, Gemma): 0.5 x (1 + tanh(u)) with
// u = sqrt(2/pi) (x + 0.044715 x^3). WGSL's tanh becomes HLSL tanh on DX12,
// which WARP computes about 1e-3 off, so tanh is built from exp alone. The
// argument of the polynomial is clamped to +-50, far past the point where tanh
// is exactly +-1 in f32, so x^3 and x^2 never overflow.
// erf form (GPT-NeoX, "gelu"): x * Phi(x) with Phi the standard normal CDF.
// WGSL has no erf, so Phi comes from Abramowitz and Stegun 7.1.26 (erfc(z) =
// (a1 t + ... + a5 t^5) exp(-z^2), t = 1 / (1 + p z), z >= 0), whose absolute
// error is at most 1.5e-7. The tail is formed from erfc directly, which avoids
// the cancellation of 1 + erf(x) for a large negative x. The fit has only
// absolute accuracy, so the relative error of Phi grows in the tail: about
// 4.7e-4 at -4, 1e-2 at -8 and 3.1e-2 at -12. Measured against an f64 erf
// (before f32 rounding), Phi is within 7e-8 and x * Phi within 2.1e-7 in
// absolute terms on [-12, 12].
fn gelu_tanh_exp(x: f32) -> f32 {
    let ax = abs(x);
    if (ax < 0.0625) {
        // Taylor series; (1 - e) / (1 + e) loses relative precision near 0.
        let x2 = x * x;
        return x * (1.0 - x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0)));
    }
    let e = exp(-2.0 * ax);
    return sign(x) * (1.0 - e) / (1.0 + e);
}

fn gelu_tanh_value(x: f32) -> f32 {
    let xc = clamp(x, -50.0, 50.0);
    return 0.5 * x * (1.0 + gelu_tanh_exp(0.7978845608028654 * (xc + 0.044715 * xc * xc * xc)));
}

fn gelu_tanh_slope(x: f32) -> f32 {
    let xc = clamp(x, -50.0, 50.0);
    let t = gelu_tanh_exp(0.7978845608028654 * (xc + 0.044715 * xc * xc * xc));
    let dt = (1.0 - t * t) * 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * xc * xc);
    return 0.5 * (1.0 + t) + 0.5 * x * dt;
}

fn gelu_phi(x: f32) -> f32 {
    let z = abs(x) * 0.7071067811865476;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t);
    let tail = 0.5 * poly * exp(-z * z); // 1 - Phi(|x|)
    return select(tail, 1.0 - tail, x >= 0.0);
}

@group(0) @binding(0) var<storage, read> gelu_tanh_input: array<ACT>;
@group(0) @binding(1) var<storage, read_write> gelu_tanh_out: array<ACT>;
@compute @workgroup_size(64)
fn gelu_tanh(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= act_len(arrayLength(&gelu_tanh_out))) { return; }
    gelu_tanh_out[i] = act_store(gelu_tanh_value(act_load(gelu_tanh_input[i])));
}

@group(0) @binding(3) var<storage, read> gelu_tanh_bk_grad_out: array<ACT>;
@group(0) @binding(4) var<storage, read> gelu_tanh_bk_input: array<ACT>;
@group(0) @binding(5) var<storage, read_write> gelu_tanh_bk_grad_in: array<ACT>;
@compute @workgroup_size(64)
fn gelu_tanh_backward(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= act_len(arrayLength(&gelu_tanh_bk_grad_out))) { return; }
    let g = act_load(gelu_tanh_bk_grad_out[i]);
    gelu_tanh_bk_grad_in[i] = act_store(g * gelu_tanh_slope(act_load(gelu_tanh_bk_input[i])));
}

@group(0) @binding(0) var<storage, read> gelu_erf_input: array<ACT>;
@group(0) @binding(1) var<storage, read_write> gelu_erf_out: array<ACT>;
@compute @workgroup_size(64)
fn gelu_erf(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= act_len(arrayLength(&gelu_erf_out))) { return; }
    let x = act_load(gelu_erf_input[i]);
    gelu_erf_out[i] = act_store(x * gelu_phi(x));
}

// d/dx x Phi(x) = Phi(x) + x phi(x), phi the standard normal density.
@group(0) @binding(3) var<storage, read> gelu_erf_bk_grad_out: array<ACT>;
@group(0) @binding(4) var<storage, read> gelu_erf_bk_input: array<ACT>;
@group(0) @binding(5) var<storage, read_write> gelu_erf_bk_grad_in: array<ACT>;
@compute @workgroup_size(64)
fn gelu_erf_backward(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= act_len(arrayLength(&gelu_erf_bk_grad_out))) { return; }
    let x = act_load(gelu_erf_bk_input[i]);
    let pdf = 0.3989422804014327 * exp(-0.5 * x * x);
    gelu_erf_bk_grad_in[i] = act_store(act_load(gelu_erf_bk_grad_out[i]) * (gelu_phi(x) + x * pdf));
}

// --- 9b. Gates and norms of linear attention (Qwen3-Next and Qwen4 style) ---
// Forward passes only: the decode and prefill paths of a frozen model use them.
// sigmoid(x) = 1 / (1 + e^-x). A large negative x makes exp overflow to inf and
// the quotient 0, which is the right limit.
fn sigmoid_value(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

// softplus(x) = ln(1 + e^x) = max(x, 0) + ln(1 + e), with e = e^-|x| in (0, 1].
// WGSL has no log1p, and the GPU log is not accurate near 1 (a plain log of
// 1 + e returns 0 below x = -16.6 and was 5e-5 off at x = -8), so ln(1 + e)
// comes from the series 2 (s + s^3 / 3 + s^5 / 5 + ...) with s = e / (2 + e).
// Since s <= 1/3 the first eight terms leave a truncation error near 1e-9
// relative, and the form has no cancellation for any e.
fn softplus_value(x: f32) -> f32 {
    let e = exp(-abs(x));
    let s = e / (2.0 + e);
    let s2 = s * s;
    var p = 1.0 / 15.0;
    p = p * s2 + 1.0 / 13.0;
    p = p * s2 + 1.0 / 11.0;
    p = p * s2 + 1.0 / 9.0;
    p = p * s2 + 1.0 / 7.0;
    p = p * s2 + 1.0 / 5.0;
    p = p * s2 + 1.0 / 3.0;
    p = p * s2 + 1.0;
    return max(x, 0.0) + 2.0 * s * p;
}

@group(0) @binding(0) var<storage, read> sigmoid_input: array<ACT>;
@group(0) @binding(1) var<storage, read_write> sigmoid_out: array<ACT>;
@compute @workgroup_size(64)
fn sigmoid(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= act_len(arrayLength(&sigmoid_out))) { return; }
    sigmoid_out[i] = act_store(sigmoid_value(act_load(sigmoid_input[i])));
}

@group(0) @binding(0) var<storage, read> softplus_input: array<ACT>;
@group(0) @binding(1) var<storage, read_write> softplus_out: array<ACT>;
@compute @workgroup_size(64)
fn softplus(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= act_len(arrayLength(&softplus_out))) { return; }
    softplus_out[i] = act_store(softplus_value(act_load(softplus_input[i])));
}

// L2 normalisation of each row: out = x / sqrt(sum(x^2) + eps), as the
// l2norm of the Gated DeltaNet reference (x * rsqrt(sum(x^2) + eps)). One
// workgroup per row.
@group(0) @binding(0) var<storage, read> l2_input: array<ACT>;
@group(0) @binding(1) var<storage, read_write> l2_out: array<ACT>;
@group(0) @binding(2) var<uniform> l2_params: vec4<u32>; // size, rows, eps bits, 0

@compute @workgroup_size(256)
fn l2_norm(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
           @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = row_index(wg, nwg);
    let size = l2_params.x;
    if (row >= l2_params.y) { return; } // uniform: whole workgroup exits
    let off = row * size;
    var ss = 0.0;
    for (var i = lid; i < size; i += ROW_WG) {
        let v = act_load(l2_input[off + i]);
        ss += v * v;
    }
    let inv = 1.0 / sqrt(row_sum(lid, ss) + bitcast<f32>(l2_params.z));
    for (var i = lid; i < size; i += ROW_WG) {
        l2_out[off + i] = act_store(act_load(l2_input[off + i]) * inv);
    }
}

// Exp gate: the per-head decay of Gated DeltaNet,
// out = exp(-exp(a_log[h]) * softplus(a + dt_bias[h])) with h = i % heads, the
// last index of `a`. The value is in (0, 1]; a large step size gives 0.
@group(0) @binding(0) var<storage, read> gate_a: array<ACT>;
@group(0) @binding(1) var<storage, read> gate_a_log: array<f32>;
@group(0) @binding(2) var<storage, read> gate_dt_bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> gate_out: array<ACT>;
@group(0) @binding(4) var<uniform> gate_params: vec4<u32>; // heads, count, 0, 0
@compute @workgroup_size(64)
fn exp_gate(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= act_len_or(arrayLength(&gate_out), gate_params.y)) { return; }
    let h = i % gate_params.x;
    let step = softplus_value(act_load(gate_a[i]) + gate_dt_bias[h]);
    gate_out[i] = act_store(exp(-exp(gate_a_log[h]) * step));
}

// --- 10. Optimizer Kernels ---
@group(0) @binding(0) var<storage, read_write> opt_weight: array<f32>;
@group(0) @binding(1) var<storage, read> opt_grad: array<f32>;
@group(0) @binding(2) var<uniform> opt_lr: f32;

@compute @workgroup_size(64)
fn sgd_update(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= arrayLength(&opt_weight)) { return; }
    opt_weight[i] = opt_weight[i] - (opt_lr * opt_grad[i]);
}

@group(0) @binding(3) var<storage, read_write> adam_m: array<f32>;
@group(0) @binding(4) var<storage, read_write> adam_v: array<f32>;
struct AdamParams {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    inv_bc1: f32,
    inv_bc2: f32,
    // The elements the dispatch updates: start <= i < end.
    start: u32,
    end: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};
@group(0) @binding(5) var<uniform> adam_params: AdamParams;

@compute @workgroup_size(64)
fn adamw_update(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = adam_params.start + global_id.x;
    if (i >= adam_params.end || i >= arrayLength(&opt_weight)) { return; }

    let g = opt_grad[i];
    let m = adam_m[i] * adam_params.beta1 + (1.0 - adam_params.beta1) * g;
    let v = adam_v[i] * adam_params.beta2 + (1.0 - adam_params.beta2) * g * g;

    adam_m[i] = m;
    adam_v[i] = v;

    let m_hat = m * adam_params.inv_bc1;
    let v_hat = v * adam_params.inv_bc2;

    // AdamW: weight decay applied directly to weight
    var w = opt_weight[i];
    w = w - adam_params.lr * (m_hat / (sqrt(v_hat) + adam_params.eps) + adam_params.weight_decay * w);
    opt_weight[i] = w;
}

@compute @workgroup_size(64)
fn sub(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&bin_out))) { return; }
    bin_out[i] = act_store(act_load(bin_a[i]) - act_load(bin_b[i]));
}

@group(0) @binding(3) var<storage, read> sub_grad_out: array<ACT>;
@group(0) @binding(4) var<storage, read_write> sub_grad_a: array<ACT>;
@group(0) @binding(5) var<storage, read_write> sub_grad_b: array<ACT>;
@compute @workgroup_size(64)
fn sub_backward(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&sub_grad_out))) { return; }
    let g = act_load(sub_grad_out[i]);
    sub_grad_a[i] = act_store(g);
    sub_grad_b[i] = act_store(-g);
}

// --- 11. Loss Kernels ---
@group(0) @binding(0) var<storage, read> mse_pred: array<ACT>;
@group(0) @binding(1) var<storage, read> mse_target: array<ACT>;
@group(0) @binding(2) var<storage, read_write> mse_out: array<f32>;
@compute @workgroup_size(64)
fn mse_loss(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&mse_out))) { return; }
    let diff = act_load(mse_pred[i]) - act_load(mse_target[i]);
    mse_out[i] = 0.5 * diff * diff;
}

@group(0) @binding(3) var<storage, read_write> mse_grad_in: array<ACT>;
@compute @workgroup_size(64)
fn mse_loss_backward(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&mse_pred))) { return; }
    mse_grad_in[i] = act_store(act_load(mse_pred[i]) - act_load(mse_target[i]));
}

// --- 12. Relu ---
@group(0) @binding(0) var<storage, read> relu_input_f: array<ACT>;
@group(0) @binding(1) var<storage, read_write> relu_out_f: array<ACT>;
@compute @workgroup_size(64)
fn relu(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&relu_out_f))) { return; }
    relu_out_f[i] = act_store(max(0.0, act_load(relu_input_f[i])));
}

@group(0) @binding(3) var<storage, read> relu_grad_out: array<ACT>;
@group(0) @binding(4) var<storage, read> relu_in: array<ACT>;
@group(0) @binding(5) var<storage, read_write> relu_grad_in: array<ACT>;
@compute @workgroup_size(64)
fn relu_backward(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&relu_grad_out))) { return; }
    if (act_load(relu_in[i]) > 0.0) {
        relu_grad_in[i] = act_store(act_load(relu_grad_out[i]));
    } else {
        relu_grad_in[i] = act_store(0.0);
    }
}

@group(0) @binding(3) var<storage, read> sm_grad_out: array<ACT>;
@group(0) @binding(4) var<storage, read> sm_final_out: array<ACT>;
@group(0) @binding(5) var<storage, read_write> sm_grad_in: array<ACT>;
// sm_size is at binding 2
@compute @workgroup_size(256)
fn softmax_backward(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
                    @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = row_index(wg, nwg);
    let len = sm_params.x;
    if (row >= sm_params.y) { return; } // uniform: whole workgroup exits
    let off = row * len;
    var dot = 0.0;
    for (var i = lid; i < len; i += ROW_WG) {
        dot += act_load(sm_grad_out[off + i]) * act_load(sm_final_out[off + i]);
    }
    dot = row_sum(lid, dot);
    for (var i = lid; i < len; i += ROW_WG) {
        let sv = act_load(sm_final_out[off + i]);
        sm_grad_in[off + i] = act_store(sv * (act_load(sm_grad_out[off + i]) - dot));
    }
}
// --- 13. Affine Dequantize (8-bit) ---
@group(0) @binding(0) var<storage, read> q_weight: array<u32>;
@group(0) @binding(1) var<storage, read> q_scales: array<f32>;
@group(0) @binding(2) var<storage, read> q_biases: array<f32>;
@group(0) @binding(3) var<storage, read_write> q_out: array<f32>;

@compute @workgroup_size(64)
fn affine_dequantize(@builtin(global_invocation_id) global_id: vec3<u32>,
                     @builtin(num_workgroups) num_wg: vec3<u32>) {
    let out_idx = global_id.y * num_wg.x * 64u + global_id.x;
    if (out_idx >= arrayLength(&q_out)) { return; }
    
    let u32_idx = out_idx / 4u;
    let byte_inner = out_idx % 4u;
    let val_u32 = q_weight[u32_idx];
    let val_u8 = f32((val_u32 >> (byte_inner * 8u)) & 0xFFu);
    
    let group_idx = out_idx / 64u; // MLX default group_size=64
    let scale = q_scales[group_idx];
    let bias = q_biases[group_idx];
    
    q_out[out_idx] = val_u8 * scale + bias;
}

// --- 14. Conv1D (Width 3) ---
@group(0) @binding(0) var<storage, read> conv_in: array<ACT>;
@group(0) @binding(1) var<storage, read> conv_weight: array<f32>; // [dim, kernel_size]
@group(0) @binding(2) var<storage, read_write> conv_out: array<ACT>;
@group(0) @binding(3) var<storage, read> conv_bias_v: array<f32>;

struct ConvParams {
    dim: u32,
    seq_len: u32,
};
@group(0) @binding(4) var<uniform> conv_p: ConvParams;

@compute @workgroup_size(64)
fn conv1d(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let idx = global_id.x;
    let total = conv_p.dim * conv_p.seq_len;
    if (idx >= total) { return; }
    
    let d = idx / conv_p.seq_len;
    let s = idx % conv_p.seq_len;
    
    var res = conv_bias_v[d];
    
    // Depthwise conv1d (kernel_size=3)
    for (var k = 0u; k < 3u; k = k + 1u) {
        let i = s + k;
        if (i >= 1u && i - 1u < conv_p.seq_len) {
            let in_val = act_load(conv_in[d * conv_p.seq_len + (i - 1u)]);
            res = res + in_val * conv_weight[d * 3u + k];
        }
    }
    
    conv_out[idx] = act_store(res);
}

// Conv1D backward, one 256-thread workgroup per channel so loads/stores along
// seq_len are coalesced and parallelized. With
// out[d, s] = b[d] + sum_k w[d, k] * x[d, s + k - 1]:
// gx[d, s] = sum_k g[d, s + 1 - k] * w[d, k],
// gw[d, k] = sum_s g[d, s] * x[d, s + k - 1], gb[d] = sum_s g[d, s].
@group(0) @binding(0) var<storage, read> convb_x: array<ACT>;
@group(0) @binding(1) var<storage, read> convb_w: array<f32>;
@group(0) @binding(2) var<storage, read> convb_g: array<ACT>;
@group(0) @binding(3) var<storage, read_write> convb_gx: array<ACT>;
@group(0) @binding(4) var<storage, read_write> convb_gw: array<f32>;
@group(0) @binding(5) var<storage, read_write> convb_gb: array<f32>;
@group(0) @binding(6) var<uniform> convb_p: ConvParams;

@compute @workgroup_size(256)
fn conv1d_backward(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
                   @builtin(num_workgroups) nwg: vec3<u32>) {
    let d = row_index(wg, nwg);
    if (d >= convb_p.dim) { return; } // uniform: whole workgroup exits
    let len = convb_p.seq_len;
    let off = d * len;
    let w_off = d * 3u;
    let w0 = convb_w[w_off];
    let w1 = convb_w[w_off + 1u];
    let w2 = convb_w[w_off + 2u];
    var gw0 = 0.0;
    var gw1 = 0.0;
    var gw2 = 0.0;
    var gb = 0.0;
    for (var s = lid; s < len; s += ROW_WG) {
        let g = act_load(convb_g[off + s]);
        gb += g;
        var gx = g * w1;
        gw1 += g * act_load(convb_x[off + s]);
        if (s > 0u) {
            gw0 += g * act_load(convb_x[off + s - 1u]);
            gx += act_load(convb_g[off + s - 1u]) * w2;
        }
        if (s + 1u < len) {
            gw2 += g * act_load(convb_x[off + s + 1u]);
            gx += act_load(convb_g[off + s + 1u]) * w0;
        }
        convb_gx[off + s] = act_store(gx);
    }
    let total_gw0 = row_sum(lid, gw0);
    let total_gw1 = row_sum(lid, gw1);
    let total_gw2 = row_sum(lid, gw2);
    let total_gb = row_sum(lid, gb);
    if (lid == 0u) {
        convb_gw[w_off] = total_gw0;
        convb_gw[w_off + 1u] = total_gw1;
        convb_gw[w_off + 2u] = total_gw2;
        convb_gb[d] = total_gb;
    }
}

// --- 15. Cross-Entropy Loss (for LLM Training) ---
// Forward: CE(logits, target) = -log(softmax(logits)[target])
// Inputs: logits[vocab_size], target (single u32 index)
// Output: scalar loss
@group(0) @binding(0) var<storage, read> ce_logits: array<ACT>;
@group(0) @binding(1) var<storage, read_write> ce_loss_out: array<f32>; // single element
@group(0) @binding(2) var<uniform> ce_params: vec4<u32>; // [target_idx, vocab_size, 0, 0]

@compute @workgroup_size(256)
fn cross_entropy_loss(@builtin(local_invocation_index) lid: u32) {
    let target_idx = ce_params.x;
    let vocab_size = ce_params.y;

    var max_val = -3.4e38;
    for (var i = lid; i < vocab_size; i += ROW_WG) {
        max_val = max(max_val, act_load(ce_logits[i]));
    }
    max_val = row_max(lid, max_val);

    var sum_exp = 0.0;
    for (var i = lid; i < vocab_size; i += ROW_WG) {
        sum_exp += exp(act_load(ce_logits[i]) - max_val);
    }
    sum_exp = row_sum(lid, sum_exp);

    if (lid == 0u) {
        let log_softmax_target = act_load(ce_logits[target_idx]) - max_val - log(sum_exp);
        ce_loss_out[0] = -log_softmax_target;
    }
}

// Backward: gradient = softmax(logits) - one_hot(target)
// Single 256-thread workgroup reduction: O(vocab_size / 256) per thread.
@group(0) @binding(0) var<storage, read> ce_bw_logits: array<ACT>;
@group(0) @binding(1) var<storage, read_write> ce_bw_grad: array<ACT>;
@group(0) @binding(2) var<uniform> ce_bw_params: vec4<u32>; // [target_idx, vocab_size, 0, 0]

@compute @workgroup_size(256)
fn cross_entropy_backward(@builtin(local_invocation_index) lid: u32) {
    let target_idx = ce_bw_params.x;
    let vocab_size = ce_bw_params.y;

    var max_val = -3.4e38;
    for (var i = lid; i < vocab_size; i += ROW_WG) {
        max_val = max(max_val, act_load(ce_bw_logits[i]));
    }
    max_val = row_max(lid, max_val);

    var sum_exp = 0.0;
    for (var i = lid; i < vocab_size; i += ROW_WG) {
        sum_exp += exp(act_load(ce_bw_logits[i]) - max_val);
    }
    sum_exp = row_sum(lid, sum_exp);
    let log_z = max_val + log(sum_exp);

    for (var i = lid; i < vocab_size; i += ROW_WG) {
        var gv = exp(act_load(ce_bw_logits[i]) - log_z);
        if (i == target_idx) { gv -= 1.0; }
        ce_bw_grad[i] = act_store(gv);
    }
}

// --- 16. Gradient Norm (for gradient clipping) ---
// Computes sum of squares of all gradients (partial reduction)
@group(0) @binding(0) var<storage, read> gnorm_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> gnorm_out: array<f32>;

@compute @workgroup_size(64)
fn gradient_norm_squared(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let idx = global_id.x;
    if (idx >= arrayLength(&gnorm_in)) { return; }
    let val = gnorm_in[idx];
    gnorm_out[idx] = val * val;
}

// Masked cross-entropy over [rows, vocab] logits, one workgroup per row.
// mce_targets[row] is the target id, or MCE_SKIP for a row outside the loss.
// Writes the row's loss (log-sum-exp minus the target logit; 0 when skipped)
// and its gradient (softmax - onehot) * mce_weights[row].
const MCE_SKIP: u32 = 0xffffffffu;
@group(0) @binding(0) var<storage, read> mce_logits: array<ACT>;
@group(0) @binding(1) var<storage, read> mce_targets: array<u32>;
@group(0) @binding(2) var<storage, read_write> mce_grad: array<ACT>;
@group(0) @binding(3) var<storage, read_write> mce_loss: array<f32>;
@group(0) @binding(4) var<uniform> mce_params: vec4<u32>; // vocab, rows, 0, 0
@group(0) @binding(5) var<storage, read> mce_weights: array<f32>;

@compute @workgroup_size(256)
fn masked_cross_entropy(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
                        @builtin(num_workgroups) nwg: vec3<u32>) {
    let row = row_index(wg, nwg);
    let vocab = mce_params.x;
    if (row >= mce_params.y) { return; } // uniform: whole workgroup exits
    let off = row * vocab;
    let tgt = mce_targets[row];
    if (tgt == MCE_SKIP) { // uniform: one target per row
        for (var i = lid; i < vocab; i += ROW_WG) { mce_grad[off + i] = act_store(0.0); }
        if (lid == 0u) { mce_loss[row] = 0.0; }
        return;
    }
    var m = -3.4e38;
    var se = 0.0;
    for (var i = lid; i < vocab; i += ROW_WG) {
        let x = act_load(mce_logits[off + i]);
        if (x > m) {
            se = se * exp(m - x) + 1.0;
            m = x;
        } else {
            se += exp(x - m);
        }
    }
    let m_global = row_max(lid, m);
    let scaled_se = se * exp(m - m_global);
    let se_global = row_sum(lid, scaled_se);
    let log_z = m_global + log(se_global);
    let inv = mce_weights[row];
    for (var i = lid; i < vocab; i += ROW_WG) {
        var gv = exp(act_load(mce_logits[off + i]) - log_z) * inv;
        if (i == tgt) { gv -= inv; }
        mce_grad[off + i] = act_store(gv);
    }
    if (lid == 0u) { mce_loss[row] = log_z - act_load(mce_logits[off + tgt]); }
}

// Sum of squares of sq_in in chunks of SQ_CHUNK elements, one workgroup per
// chunk; chunk b's sum goes to sq_out[offset + b].
const SQ_CHUNK: u32 = 4096u;
@group(0) @binding(0) var<storage, read> sq_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> sq_out: array<f32>;
@group(0) @binding(2) var<uniform> sq_params: vec4<u32>; // n, offset, 0, 0

@compute @workgroup_size(256)
fn sum_squares_partial(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wg: vec3<u32>,
                       @builtin(num_workgroups) nwg: vec3<u32>) {
    let block = row_index(wg, nwg);
    let n = sq_params.x;
    let start = block * SQ_CHUNK;
    if (start >= n) { return; } // uniform: whole workgroup exits
    let end = min(start + SQ_CHUNK, n);
    var acc = 0.0;
    for (var i = start + lid; i < end; i += ROW_WG) {
        let v = sq_in[i];
        acc += v * v;
    }
    acc = row_sum(lid, acc);
    if (lid == 0u) { sq_out[sq_params.y + block] = acc; }
}

// --- 18. Fused SiLU-Gate (for Llama MLP) ---
// out = SiLU(up) * gate = (up * sigmoid(up)) * gate
// Reduces memory bandwidth by 2x compared to separate ops
@group(0) @binding(0) var<storage, read> fused_up: array<ACT>;
@group(0) @binding(1) var<storage, read> fused_gate: array<ACT>;
@group(0) @binding(2) var<storage, read_write> fused_silu_gate_out: array<ACT>;

@compute @workgroup_size(64)
fn silu_gate_fused(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&fused_silu_gate_out))) { return; }
    let up = act_load(fused_up[i]);
    let gate = act_load(fused_gate[i]);
    let silu_up = up * (1.0 / (1.0 + exp(-up)));
    fused_silu_gate_out[i] = act_store(silu_up * gate);
}

// Backward for fused SiLU-Gate
@group(0) @binding(3) var<storage, read> fused_grad_out: array<ACT>;
@group(0) @binding(4) var<storage, read_write> fused_grad_up: array<ACT>;
@group(0) @binding(5) var<storage, read_write> fused_grad_gate: array<ACT>;

@compute @workgroup_size(64)
fn silu_gate_backward(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len(arrayLength(&fused_grad_out))) { return; }

    let up = act_load(fused_up[i]);
    let gate = act_load(fused_gate[i]);
    let g = act_load(fused_grad_out[i]);

    let s = 1.0 / (1.0 + exp(-up));
    let silu_up = up * s;
    
    // d(silu_up * gate)/d_gate = silu_up
    fused_grad_gate[i] = act_store(g * silu_up);

    // d(silu_up * gate)/d_up = gate * d(silu)/d_up
    // d(silu)/d_up = s * (1 + up*(1-s))
    let dsilu = s * (1.0 + up * (1.0 - s));
    fused_grad_up[i] = act_store(g * gate * dsilu);
}

// --- 19. Fused RMSNorm + Residual Add ---
// out = RMSNorm(x + residual) * weight
// Common in Llama attention/MLP blocks
@group(0) @binding(0) var<storage, read> fused_rms_x: array<ACT>;
@group(0) @binding(1) var<storage, read> fused_rms_residual: array<ACT>;
@group(0) @binding(2) var<storage, read> fused_rms_weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> fused_rms_out: array<ACT>;
@group(0) @binding(4) var<uniform> fused_rms_size: u32;

@compute @workgroup_size(256)
fn rms_norm_residual(@builtin(local_invocation_index) lid: u32) {
    let size = fused_rms_size;

    var ss = 0.0;
    for (var i = lid; i < size; i += ROW_WG) {
        let val = act_load(fused_rms_x[i]) + act_load(fused_rms_residual[i]);
        ss += val * val;
    }
    ss = row_sum(lid, ss);
    let inv_rms = 1.0 / sqrt(ss / f32(size) + 1e-5);

    for (var i = lid; i < size; i += ROW_WG) {
        let val = act_load(fused_rms_x[i]) + act_load(fused_rms_residual[i]);
        fused_rms_out[i] = act_store(val * inv_rms * fused_rms_weight[i]);
    }
}

// --- 20. Gradient Accumulation ---
// Accumulates gradients in-place: grad += new_grad
// Essential for micro-batching on memory-constrained devices
@group(0) @binding(0) var<storage, read_write> accum_grad: array<f32>;
@group(0) @binding(1) var<storage, read> accum_new_grad: array<f32>;

@compute @workgroup_size(64)
fn gradient_accumulate(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= arrayLength(&accum_grad)) { return; }
    accum_grad[i] = accum_grad[i] + accum_new_grad[i];
}

// --- 21. Scale Gradients (for gradient accumulation averaging) ---
@group(0) @binding(0) var<storage, read_write> scale_grad: array<ACT>;
// x = the bits of the f32 factor, y = the number of values in scale_grad.
@group(0) @binding(1) var<uniform> scale_params: vec4<u32>;

@compute @workgroup_size(64)
fn gradient_scale(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let global_id = vec3<u32>(gid.x + gid.y * nwg.x * 64u, 0u, 0u);
    let i = global_id.x;
    if (i >= act_len_or(arrayLength(&scale_grad), scale_params.y)) { return; }
    scale_grad[i] = act_store(act_load(scale_grad[i]) * bitcast<f32>(scale_params.x));
}
// Embedding lookup, the forward of Tensor::embedding_gpu:
// emb_out[p * hidden + c] = emb_table[emb_ids[p] * hidden + c], and zero for
// an id outside the table, as the host lookup does.
@group(0) @binding(0) var<storage, read> emb_table: array<f32>;
@group(0) @binding(1) var<storage, read> emb_ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> emb_out: array<ACT>;
@group(0) @binding(3) var<uniform> emb_params: vec4<u32>; // hidden, vocab, values of emb_out, 0

@compute @workgroup_size(64)
fn embedding_gather(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= act_len_or(arrayLength(&emb_out), emb_params.z)) { return; }
    let hidden = emb_params.x;
    let id = emb_ids[i / hidden];
    if (id >= emb_params.y) {
        emb_out[i] = act_store(0.0);
        return;
    }
    emb_out[i] = act_store(emb_table[id * hidden + i % hidden]);
}

// Gradient of embedding_gather without atomics: one thread per table
// element sums the output-gradient rows of the positions that looked its row
// up, in position order, so the result is the host scatter-add bit for bit.
// embg_index holds, one after the other: per table row the slot of its
// unique id or EMBG_NONE (vocab entries), the start of each slot's positions
// (slots + 1 entries), and the positions grouped by slot.
const EMBG_NONE: u32 = 0xFFFFFFFFu;
@group(0) @binding(0) var<storage, read> embg_grad: array<ACT>;
@group(0) @binding(1) var<storage, read> embg_index: array<u32>;
@group(0) @binding(2) var<storage, read_write> embg_out: array<f32>;
@group(0) @binding(3) var<uniform> embg_params: vec4<u32>; // hidden, vocab, slots, values of embg_out

@compute @workgroup_size(64)
fn embedding_scatter(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    if (i >= act_len_or(arrayLength(&embg_out), embg_params.w)) { return; }
    let hidden = embg_params.x;
    let vocab = embg_params.y;
    let slot = embg_index[i / hidden];
    var sum = 0.0;
    if (slot != EMBG_NONE) {
        let col = i % hidden;
        let positions = vocab + embg_params.z + 1u;
        let end = embg_index[vocab + slot + 1u];
        for (var k = embg_index[vocab + slot]; k < end; k = k + 1u) {
            sum = sum + act_load(embg_grad[embg_index[positions + k] * hidden + col]);
        }
    }
    embg_out[i] = sum;
}

// The [rows, width] matrix whose columns are those of up to four [rows, w]
// sources side by side, the matrix FusedA::Sources reads in place: column c
// comes from the first source whose end in pc_params[1] is above c. Unused
// source slots are bound to the first source and never read.
@group(0) @binding(0) var<storage, read> pc_s0: array<ACT>;
@group(0) @binding(1) var<storage, read> pc_s1: array<ACT>;
@group(0) @binding(2) var<storage, read> pc_s2: array<ACT>;
@group(0) @binding(3) var<storage, read> pc_s3: array<ACT>;
@group(0) @binding(4) var<storage, read_write> pc_out: array<ACT>;
@group(0) @binding(5) var<uniform> pc_params: array<vec4<u32>, 2>; // [rows, width, 0, 0], the column end of each source

@compute @workgroup_size(64)
fn pack_columns(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    let width = pc_params[0].y;
    if (i >= pc_params[0].x * width) { return; }
    let r = i / width;
    let c = i % width;
    let e = pc_params[1];
    var v: f32;
    if (c < e.x) {
        v = act_load(pc_s0[r * e.x + c]);
    } else if (c < e.y) {
        v = act_load(pc_s1[r * (e.y - e.x) + c - e.x]);
    } else if (c < e.z) {
        v = act_load(pc_s2[r * (e.z - e.y) + c - e.y]);
    } else {
        v = act_load(pc_s3[r * (e.w - e.z) + c - e.z]);
    }
    pc_out[i] = act_store(v);
}
