// ============================================================================
// QWEN4 FULL ATTENTION (head_dim up to 256, forward only, one sequence)
// ============================================================================
// The full-attention layer of Qwen4 differs from the Llama layer in four ways
// that the other attention kernels do not cover:
//   * head_dim is 256, above the 128 of the flash and split-decode kernels;
//   * q_proj is twice as wide: each head's row is [query (D) | gate (D)], and
//     the attention output is multiplied by sigmoid(gate) before o_proj;
//   * q and k go through a per-head RMSNorm with weight (1 + w) before RoPE;
//   * RoPE turns only the first rot_dim (64) dimensions, rotate_half style
//     (dimension i pairs with i + rot_dim / 2). For text the three M-RoPE
//     positions are equal, so this is the whole rule.
//
// qwen4_prep_q / qwen4_prep_k: one workgroup per (head, token). They norm and
// rotate a row, and prep_q also copies the gate half out. The host computes
// cos and sin in f64 (qwen4_rope_table), so no sin or cos runs on the device.
//
// qwen4_scores, qwen4_softmax, qwen4_pv: the plain path for a prefill, which
// reads the f16 KV cache like the decode path. Scores [heads, q_rows, keys]
// are written with the causal mask applied (masked entries are QA_NEG), then
// softmaxed in place, then multiplied into the values and the sigmoid gate.
//
// qwen4_decode / qwen4_decode_reduce: one query row per head against the f16
// cache, with the keys cut into chunks of QA_CHUNK so that a long cache fills
// the GPU. A workgroup is one (chunk, KV head) and serves every query head of
// the KV head, so a key row is read once for all of them. A thread owns one
// key of the chunk in the score phase and one pair of output dimensions in
// the value phase. With one chunk the result is final; with more,
// qwen4_decode_reduce combines the partials. Both apply the sigmoid gate.
// With `use_idx` set, the keys of the decode are not the cache rows 0..n but
// the n positions listed in qa_idx (the sparse indexer of qwen4_index.wgsl,
// ascending); key j of the chunk is cache row qa_idx[j], and the rest is the
// same arithmetic.
//
// The cache is f16: two values per u32 word, the first in the low half, laid
// out [seq, kv_heads, head_dim]. All arithmetic is f32.
//
// Workgroup memory of qwen4_decode: 8192 + 4096 + 64 bytes, under 16 KB.

const QA_THREADS: u32 = 128u;
const QA_MAX_D4: u32 = 64u;  // vec4s of head_dim
const QA_MAX_G: u32 = 8u;    // query heads per KV head
const QA_CHUNK: u32 = 128u;  // keys per chunk: QA_THREADS
// A sentinel below every score.
const QA_NEG: f32 = -1.0e30;

struct QaParams {
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    rot_dim: u32,
    // Keys visible to the last query: positions 0 .. keys - 1 of the cache.
    keys: u32,
    // Absolute position of query row 0 of the whole call.
    pos0: u32,
    // First query row of this block, and rows in it (scores and pv).
    q_first: u32,
    q_rows: u32,
    chunk: u32,
    chunks: u32,
    eps: f32,
    scale: f32,
    // Nonzero when qa_idx lists the cache positions of the keys (the decode
    // kernel only); zero when the keys are positions 0 .. keys - 1.
    use_idx: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
};
@group(0) @binding(0) var<uniform> qa_params: QaParams;

// prep: the row source (q_proj output or k), the norm weight, cos|sin of each
// token [token, rot_dim], the rotated output and the gate copy.
@group(0) @binding(1) var<storage, read> qa_in: array<f32>;
@group(0) @binding(2) var<storage, read> qa_w: array<f32>;
@group(0) @binding(3) var<storage, read> qa_cs: array<f32>;
@group(0) @binding(4) var<storage, read_write> qa_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> qa_gate: array<f32>;

// attention: queries, the f16 cache, the raw gate, the output, and the
// partial results of the chunked decode and the scores of the plain path.
@group(0) @binding(6) var<storage, read> qa_q: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> qa_k: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read> qa_v: array<u32>;
@group(0) @binding(9) var<storage, read> qa_gate_in: array<f32>;
@group(0) @binding(10) var<storage, read_write> qa_o: array<f32>;
@group(0) @binding(11) var<storage, read_write> qa_opart: array<f32>;
@group(0) @binding(12) var<storage, read_write> qa_ml: array<f32>;
@group(0) @binding(13) var<storage, read_write> qa_scores: array<f32>;
// The cache position of key j of the decode kernel, when use_idx is set.
@group(0) @binding(14) var<storage, read> qa_idx: array<u32>;

// 1 / (1 + exp(-x)) with x held to +-40 so that no exp overflows.
fn qa_sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-clamp(x, -40.0, 40.0)));
}

// The cache position of key j of the decode kernel.
fn qa_key(j: u32) -> u32 {
    if (qa_params.use_idx != 0u) {
        return qa_idx[j];
    }
    return j;
}

var<workgroup> qa_row: array<f32, 256>;
var<workgroup> qa_red: array<f32, 128>;

// Norm and rotate one row of head_dim values: `in_base` is where the row
// starts in qa_in, `out_base` in qa_out and `cs_base` where its cos|sin start.
fn qa_prep_row(lid: u32, in_base: u32, out_base: u32, cs_base: u32) {
    let d_len = qa_params.head_dim;
    var ss = 0.0;
    for (var i = lid; i < d_len; i += QA_THREADS) {
        let x = qa_in[in_base + i];
        qa_row[i] = x;
        ss += x * x;
    }
    qa_red[lid] = ss;
    workgroupBarrier();
    for (var s = QA_THREADS / 2u; s > 0u; s >>= 1u) {
        if (lid < s) { qa_red[lid] += qa_red[lid + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(qa_red[0] / f32(d_len) + qa_params.eps);
    for (var i = lid; i < d_len; i += QA_THREADS) {
        qa_row[i] = qa_row[i] * inv * (1.0 + qa_w[i]);
    }
    workgroupBarrier();
    let half = qa_params.rot_dim / 2u;
    for (var i = lid; i < d_len; i += QA_THREADS) {
        var y = qa_row[i];
        if (i < half) {
            y = y * qa_cs[cs_base + i] - qa_row[i + half] * qa_cs[cs_base + half + i];
        } else if (i < qa_params.rot_dim) {
            let j = i - half;
            y = y * qa_cs[cs_base + j] + qa_row[j] * qa_cs[cs_base + half + j];
        }
        qa_out[out_base + i] = y;
    }
}

// qa_in is [token, heads, 2 * head_dim]; the output [token, heads, head_dim].
@compute @workgroup_size(128, 1, 1)
fn qwen4_prep_q(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let d_len = qa_params.head_dim;
    let row = wg.y * qa_params.heads + wg.x;
    for (var i = lid; i < d_len; i += QA_THREADS) {
        qa_gate[row * d_len + i] = qa_in[row * 2u * d_len + d_len + i];
    }
    qa_prep_row(lid, row * 2u * d_len, row * d_len, wg.y * qa_params.rot_dim);
}

// qa_in is [token, kv_heads, head_dim]; the output has the same shape.
@compute @workgroup_size(128, 1, 1)
fn qwen4_prep_k(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let d_len = qa_params.head_dim;
    let row = wg.y * qa_params.kv_heads + wg.x;
    qa_prep_row(lid, row * d_len, row * d_len, wg.y * qa_params.rot_dim);
}

// ---- plain path ------------------------------------------------------------

var<workgroup> qa_score_q: array<vec4<f32>, 64>;

// One thread per (key, query row, head): the scaled dot product, or QA_NEG
// past the query's own position. Scores are [head, q_row, key].
@compute @workgroup_size(64, 1, 1)
fn qwen4_scores(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = qa_params;
    let d4 = p.head_dim / 4u;
    let i = p.q_first + wg.y;
    let h = wg.z;
    let q_row = (i * p.heads + h) * d4;
    let cache_q = d4 <= QA_MAX_D4;
    if (cache_q && lid < d4) {
        qa_score_q[lid] = qa_q[q_row + lid];
    }
    workgroupBarrier();
    let j = wg.x * 64u + lid;
    if (j >= p.keys) { return; }
    let at = (h * p.q_rows + wg.y) * p.keys + j;
    if (j > p.pos0 + i) {
        qa_scores[at] = QA_NEG;
        return;
    }
    let kv = h / (p.heads / p.kv_heads);
    let k_row = (j * p.kv_heads + kv) * d4;
    var dot_sum = 0.0;
    if (cache_q) {
        for (var c = 0u; c < d4; c++) {
            let w = qa_k[k_row + c];
            let kk = vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
            dot_sum += dot(qa_score_q[c], kk);
        }
    } else {
        for (var c = 0u; c < d4; c++) {
            let w = qa_k[k_row + c];
            let kk = vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
            dot_sum += dot(qa_q[q_row + c], kk);
        }
    }
    qa_scores[at] = dot_sum * p.scale;
}

var<workgroup> qa_sm: array<f32, 128>;
var<workgroup> qa_sm_l: array<f32, 128>;

// One workgroup per (head, query row) row of `keys` scores, softmaxed in place
// using online softmax (two global reads and one global write per element).
@compute @workgroup_size(128, 1, 1)
fn qwen4_softmax(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = qa_params;
    let base = (wg.y * p.q_rows + wg.x) * p.keys;
    var m = QA_NEG;
    var l = 0.0;
    for (var j = lid; j < p.keys; j += QA_THREADS) {
        let x = qa_scores[base + j];
        if (x > m) {
            l = fma(l, exp(m - x), 1.0);
            m = x;
        } else {
            l += exp(x - m);
        }
    }
    qa_sm[lid] = m;
    qa_sm_l[lid] = l;
    workgroupBarrier();
    for (var s = QA_THREADS / 2u; s > 0u; s >>= 1u) {
        if (lid < s) {
            let m_a = qa_sm[lid];
            let m_b = qa_sm[lid + s];
            let m_new = max(m_a, m_b);
            qa_sm_l[lid] = qa_sm_l[lid] * exp(m_a - m_new)
                + qa_sm_l[lid + s] * exp(m_b - m_new);
            qa_sm[lid] = m_new;
        }
        workgroupBarrier();
    }
    let row_max = qa_sm[0];
    let inv = 1.0 / qa_sm_l[0];
    for (var j = lid; j < p.keys; j += QA_THREADS) {
        qa_scores[base + j] = exp(qa_scores[base + j] - row_max) * inv;
    }
}

var<workgroup> qa_pv_p: array<f32, 64>;

// One thread per (dimension pair, query row, head): the weighted sum of the
// values over the keys up to the query's position, times sigmoid(gate).
// Output and gate are [token, heads, head_dim].
@compute @workgroup_size(64, 1, 1)
fn qwen4_pv(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = qa_params;
    let d0 = (wg.x * 64u + lid) * 2u;
    let in_dim = d0 < p.head_dim;
    let i = p.q_first + wg.y;
    let h = wg.z;
    let kv = h / (p.heads / p.kv_heads);
    let visible = min(p.pos0 + i + 1u, p.keys);
    let base = (h * p.q_rows + wg.y) * p.keys;
    var acc = vec2<f32>(0.0, 0.0);
    for (var j0 = 0u; j0 < visible; j0 += 64u) {
        let tile_len = min(64u, visible - j0);
        if (lid < tile_len) {
            qa_pv_p[lid] = qa_scores[base + j0 + lid];
        }
        workgroupBarrier();
        if (in_dim) {
            for (var dj = 0u; dj < tile_len; dj++) {
                let j = j0 + dj;
                let v = unpack2x16float(qa_v[((j * p.kv_heads + kv) * p.head_dim + d0) >> 1u]);
                acc += qa_pv_p[dj] * v;
            }
        }
        workgroupBarrier();
    }
    if (!in_dim) { return; }
    let o = (i * p.heads + h) * p.head_dim + d0;
    qa_o[o] = acc.x * qa_sigmoid(qa_gate_in[o]);
    qa_o[o + 1u] = acc.y * qa_sigmoid(qa_gate_in[o + 1u]);
}

// ---- decode path -----------------------------------------------------------

// The scaled queries of the KV head's query heads: [QA_MAX_G][QA_MAX_D4].
var<workgroup> qa_qs: array<vec4<f32>, 512>;
// Scores, then softmax weights: [QA_MAX_G][QA_CHUNK].
var<workgroup> qa_sc: array<f32, 1024>;
var<workgroup> qa_m: array<f32, 8>;
var<workgroup> qa_l: array<f32, 8>;

@compute @workgroup_size(128, 1, 1)
fn qwen4_decode(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = qa_params;
    let d_len = p.head_dim;
    let d4 = d_len / 4u;
    let g_n = p.heads / p.kv_heads;
    let kv = wg.y;
    let chunk_start = wg.x * p.chunk;
    let chunk_len = min(p.chunk, p.keys - chunk_start);
    let q_row0 = kv * g_n;

    for (var i = lid; i < g_n * d4; i += QA_THREADS) {
        let g = i / d4;
        let c = i % d4;
        qa_qs[g * QA_MAX_D4 + c] = qa_q[(q_row0 + g) * d4 + c] * p.scale;
    }
    workgroupBarrier();

    // Scores: thread lid owns key lid of the chunk.
    if (lid < chunk_len) {
        var dots: array<f32, 8>;
        let row = (qa_key(chunk_start + lid) * p.kv_heads + kv) * d4;
        for (var c = 0u; c < d4; c++) {
            let w = qa_k[row + c];
            let kk = vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));
            for (var g = 0u; g < g_n; g++) {
                dots[g] += dot(qa_qs[g * QA_MAX_D4 + c], kk);
            }
        }
        for (var g = 0u; g < g_n; g++) {
            qa_sc[g * QA_CHUNK + lid] = dots[g];
        }
    }
    workgroupBarrier();

    if (lid < g_n) {
        var m = QA_NEG;
        for (var j = 0u; j < chunk_len; j++) {
            m = max(m, qa_sc[lid * QA_CHUNK + j]);
        }
        qa_m[lid] = m;
    }
    workgroupBarrier();
    for (var i = lid; i < g_n * chunk_len; i += QA_THREADS) {
        let g = i / chunk_len;
        let j = i % chunk_len;
        qa_sc[g * QA_CHUNK + j] = exp(qa_sc[g * QA_CHUNK + j] - qa_m[g]);
    }
    workgroupBarrier();
    if (lid < g_n) {
        var total = 0.0;
        for (var j = 0u; j < chunk_len; j++) {
            total += qa_sc[lid * QA_CHUNK + j];
        }
        qa_l[lid] = total;
    }
    workgroupBarrier();

    // Values: thread lid owns the dimension pair 2 lid, 2 lid + 1.
    let d0 = lid * 2u;
    if (d0 < d_len) {
        var acc: array<vec2<f32>, 8>;
        for (var j = 0u; j < chunk_len; j++) {
            let v = unpack2x16float(qa_v[((qa_key(chunk_start + j) * p.kv_heads + kv) * d_len + d0) >> 1u]);
            for (var g = 0u; g < g_n; g++) {
                acc[g] += qa_sc[g * QA_CHUNK + j] * v;
            }
        }
        for (var g = 0u; g < g_n; g++) {
            let bh = q_row0 + g;
            if (p.chunks == 1u) {
                let inv = 1.0 / qa_l[g];
                let at = bh * d_len + d0;
                qa_o[at] = acc[g].x * inv * qa_sigmoid(qa_gate_in[at]);
                qa_o[at + 1u] = acc[g].y * inv * qa_sigmoid(qa_gate_in[at + 1u]);
            } else {
                let at = (bh * p.chunks + wg.x) * d_len + d0;
                qa_opart[at] = acc[g].x;
                qa_opart[at + 1u] = acc[g].y;
            }
        }
    }
    if (p.chunks > 1u && lid < g_n) {
        let at = ((q_row0 + lid) * p.chunks + wg.x) * 2u;
        qa_ml[at] = qa_m[lid];
        qa_ml[at + 1u] = qa_l[lid];
    }
}

// One workgroup per head: out = sum_c exp(m_c - M) o_c / sum_c exp(m_c - M) l_c,
// times sigmoid(gate).
@compute @workgroup_size(128, 1, 1)
fn qwen4_decode_reduce(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = qa_params;
    let d0 = lid * 2u;
    if (d0 >= p.head_dim) { return; }
    let bh = wg.x;
    var m = QA_NEG;
    for (var c = 0u; c < p.chunks; c++) {
        m = max(m, qa_ml[(bh * p.chunks + c) * 2u]);
    }
    var l_sum = 0.0;
    var o = vec2<f32>(0.0, 0.0);
    for (var c = 0u; c < p.chunks; c++) {
        let at = (bh * p.chunks + c) * 2u;
        let w = exp(qa_ml[at] - m);
        l_sum = fma(qa_ml[at + 1u], w, l_sum);
        let part = (bh * p.chunks + c) * p.head_dim + d0;
        o += vec2<f32>(qa_opart[part], qa_opart[part + 1u]) * w;
    }
    let inv_l = 1.0 / l_sum;
    let at = bh * p.head_dim + d0;
    qa_o[at] = o.x * inv_l * qa_sigmoid(qa_gate_in[at]);
    qa_o[at + 1u] = o.y * inv_l * qa_sigmoid(qa_gate_in[at + 1u]);
}
