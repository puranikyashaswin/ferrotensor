// ============================================================================
// FLASH ATTENTION V2 - forward pass
// ============================================================================
// Layout: q/out [batch, seq_q, num_heads, head_dim],
//         k/v   [batch, seq_k, num_kv_heads, head_dim] (GQA when kv < heads).
// Query i sits at absolute position i + causal_offset (for decoding against
// a KV cache). Key j is visible when j < seq_k, j <= i + causal_offset if
// causal, and |i + causal_offset - j| < window if window > 0. An additive mask
// with broadcast strides and attention dropout are also supported.
// head_dim <= 128.
//
// With has_mask == 2 the mask binding holds a segment table instead, (begin,
// end) of the segment of every key position, [batch, seq_k, 2], and a query
// attends only inside its own segment (several sequences packed into one row).
//
// A workgroup covers FA_TILE_Q queries of one (batch, head) and streams K/V
// through workgroup memory FA_TILE_K keys at a time as vec4s, keeping a
// running max / sum (online softmax) so the full score matrix is never
// materialised. FA_TPR threads share a query row: each owns every FA_TPR-th
// vec4 of head_dim, a score is the sum of their partial dot products, and
// each keeps its own part of the output. Small query blocks give short
// sequences enough workgroups to fill the GPU. The tiles take 12 KB of
// workgroup memory, under the 16 KB every WebGPU adapter offers.
//
// With write_stats set, each query row's log-sum-exp of its scores goes to
// flash_v2_stats[2 * row + 1] (row = (batch * num_heads + head) * seq_q + q),
// the layout of the backward kernels' stats, so backward need not recompute
// it. Slot 2 * row is left for the backward pass.

const FA_TILE_Q: u32 = 16u;
const FA_TILE_K: u32 = 8u;
const FA_MAX_D: u32 = 128u;
const FA_THREADS: u32 = 128u; // FA_TILE_Q * FA_TPR
const FA_TPR: u32 = 8u;       // threads per query row
const FA_SLICES: u32 = 4u;    // vec4s of head_dim per thread: FA_MAX_D / 4 / FA_TPR
// Scores at or below this are treated as masked out (-inf).
const FA_MASKED: f32 = -1.0e30;

@group(0) @binding(0) var<storage, read> flash_v2_q: array<f32>;
@group(0) @binding(1) var<storage, read> flash_v2_k: array<f32>;
@group(0) @binding(2) var<storage, read> flash_v2_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> flash_v2_out: array<f32>;

struct FlashV2Params {
    batch_size: u32,
    num_heads: u32,
    seq_q: u32,
    seq_k: u32,
    head_dim: u32,
    causal: u32,
    scale: f32,
    num_kv_heads: u32,
    dropout_prob: f32,
    seed_val: u32,
    has_mask: u32,
    causal_offset: u32,
    // Mask strides; 0 broadcasts that dimension.
    mask_stride_b: u32,
    mask_stride_h: u32,
    mask_stride_q: u32,
    mask_stride_k: u32,
    window: u32,
    seed_hi: u32,
    write_stats: u32,
    _pad2: u32,
};
@group(0) @binding(4) var<uniform> flash_v2_params: FlashV2Params;
@group(0) @binding(5) var<storage, read> flash_v2_mask: array<f32>;
// Per (batch, head, query) row: [unused here, LSE]; only flash_attention_v2_metal binds it.
@group(0) @binding(6) var<storage, read_write> flash_v2_stats: array<f32>;

// Simple 3D hash for dropout RNG. Shared with the backward kernels, which
// must regenerate exactly the same keep/drop decisions.
fn hash3(x: u32, y: u32, z: u32) -> f32 {
    var a = x; var b = y; var c = z;
    a = a * 1664525u + 1013904223u;
    b = b * 1664525u + 1013904223u;
    c = c * 1664525u + 1013904223u;
    a = a + b * c;
    b = b + c * a;
    c = c + a * b;
    a = a ^ (a >> 16u);
    b = b ^ (b >> 16u);
    c = c ^ (c >> 16u);
    return f32(a + b + c) * 2.3283064365386963e-10; // * 1/2^32
}

// Murmur3 32-bit finalizer.
fn fmix32(v: u32) -> u32 {
    var h = v;
    h = h ^ (h >> 16u);
    h = h * 0x85ebca6bu;
    h = h ^ (h >> 13u);
    h = h * 0xc2b2ae35u;
    h = h ^ (h >> 16u);
    return h;
}

// Dropout multiplier for attention weight (bh, q, k): 0 if dropped,
// 1 / (1 - p) if kept. Both halves of the 64-bit seed are mixed into one
// key that enters the hash as its own term, so nearby seeds do not give
// shifted copies of one pattern.
fn dropout_scale(prob: f32, seed_lo: u32, seed_hi: u32, bh: u32, q_idx: u32, k_idx: u32) -> f32 {
    if (prob <= 0.0) { return 1.0; }
    let key = fmix32(seed_lo ^ fmix32(seed_hi ^ 0x9e3779b9u));
    let r = hash3(bh ^ key, q_idx, k_idx);
    return select(0.0, 1.0 / (1.0 - prob), r >= prob);
}

// Whether key `kp` is visible to query `q_idx` (causal, window, bounds).
fn fa_visible(p: FlashV2Params, q_idx: u32, kp: u32) -> bool {
    let qa = q_idx + p.causal_offset;
    if (kp >= p.seq_k) { return false; }
    if (p.causal == 1u && kp > qa) { return false; }
    if (p.window > 0u) {
        let dist = select(kp - qa, qa - kp, qa >= kp);
        if (dist >= p.window) { return false; }
    }
    return true;
}

// The segment [begin, end) holding position `pos` of batch row `b`; the whole
// row without a segment table.
fn fa_segment(p: FlashV2Params, b: u32, pos: u32) -> vec2<u32> {
    if (p.has_mask != 2u) { return vec2<u32>(0u, p.seq_k); }
    let at = (b * p.seq_k + pos) * 2u;
    return vec2<u32>(u32(flash_v2_mask[at]), u32(flash_v2_mask[at + 1u]));
}

fn fa_in_segment(seg: vec2<u32>, pos: u32) -> bool {
    return pos >= seg.x && pos < seg.y;
}

// K/V tiles as vec4s: [FA_TILE_K][FA_MAX_D / 4].
var<workgroup> fa_k_tile: array<vec4<f32>, 256>;
var<workgroup> fa_v_tile: array<vec4<f32>, 256>;
// Each thread's partial query . key products: [FA_TILE_K][FA_THREADS].
var<workgroup> fa_part: array<f32, 1024>;

// vec4 c4 of a head_dim-long row starting at `base` (zero past the end),
// fast-pathed when all four lanes lie inside head_dim.
fn fa_ld4(buf_sel: u32, base: u32, c4: u32, d_len: u32) -> vec4<f32> {
    let c = c4 * 4u;
    let at = base + c;
    if (c + 3u < d_len) {
        if (buf_sel == 0u) {
            return vec4<f32>(flash_v2_q[at], flash_v2_q[at + 1u], flash_v2_q[at + 2u], flash_v2_q[at + 3u]);
        }
        if (buf_sel == 1u) {
            return vec4<f32>(flash_v2_k[at], flash_v2_k[at + 1u], flash_v2_k[at + 2u], flash_v2_k[at + 3u]);
        }
        return vec4<f32>(flash_v2_v[at], flash_v2_v[at + 1u], flash_v2_v[at + 2u], flash_v2_v[at + 3u]);
    }
    var r = vec4<f32>(0.0);
    if (buf_sel == 0u) {
        if (c < d_len) { r.x = flash_v2_q[at]; }
        if (c + 1u < d_len) { r.y = flash_v2_q[at + 1u]; }
        if (c + 2u < d_len) { r.z = flash_v2_q[at + 2u]; }
    } else if (buf_sel == 1u) {
        if (c < d_len) { r.x = flash_v2_k[at]; }
        if (c + 1u < d_len) { r.y = flash_v2_k[at + 1u]; }
        if (c + 2u < d_len) { r.z = flash_v2_k[at + 2u]; }
    } else {
        if (c < d_len) { r.x = flash_v2_v[at]; }
        if (c + 1u < d_len) { r.y = flash_v2_v[at + 1u]; }
        if (c + 2u < d_len) { r.z = flash_v2_v[at + 2u]; }
    }
    return r;
}

@compute @workgroup_size(128, 1, 1)
fn flash_attention_v2_metal(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let p = flash_v2_params;
    let d_len = p.head_dim;
    let d4 = (d_len + 3u) / 4u;
    let batch_idx = wg_id.z / p.num_heads;
    let head_idx = wg_id.z % p.num_heads;
    let kv_head_idx = head_idx / (p.num_heads / p.num_kv_heads);

    let lid = local_id.x;
    let row = lid / FA_TPR;
    let lane = lid % FA_TPR;
    let row_first = row * FA_TPR;
    // This thread's vec4s of head_dim are lane, lane + FA_TPR, ...
    var n_sl = 0u;
    if (lane < d4) { n_sl = (d4 - lane + FA_TPR - 1u) / FA_TPR; }

    let q_start = wg_id.y * FA_TILE_Q;
    let q_idx = q_start + row;
    let valid = q_idx < p.seq_q;

    var q_reg: array<vec4<f32>, 4>;
    var acc: array<vec4<f32>, 4>;
    let q_base = ((batch_idx * p.seq_q + q_idx) * p.num_heads + head_idx) * d_len;
    for (var i = 0u; i < FA_SLICES; i++) {
        acc[i] = vec4<f32>(0.0);
        q_reg[i] = vec4<f32>(0.0);
        if (valid && i < n_sl) { q_reg[i] = fa_ld4(0u, q_base, lane + i * FA_TPR, d_len) * p.scale; }
    }

    var m_run = FA_MASKED; // running max
    var l_run = 0.0;       // running sum of exp(score - m_run)

    // Range of keys this workgroup can see (uniform across the workgroup).
    let q_first_abs = q_start + p.causal_offset;
    let q_last_abs = min(q_start + FA_TILE_Q, p.seq_q) - 1u + p.causal_offset;
    var k_end = p.seq_k;
    if (p.causal == 1u) { k_end = min(p.seq_k, q_last_abs + 1u); }
    var k_begin = 0u;
    if (p.window > 0u) {
        if (q_first_abs + 1u > p.window) { k_begin = q_first_abs + 1u - p.window; }
        if (p.causal == 0u) { k_end = min(k_end, q_last_abs + p.window); }
    }
    if (p.has_mask == 2u) {
        // The workgroup's queries are consecutive, so none sees a key before
        // the first one's segment or past the last one's.
        k_begin = max(k_begin, fa_segment(p, batch_idx, q_first_abs).x);
        k_end = min(k_end, fa_segment(p, batch_idx, q_last_abs).y);
    }
    var seg = vec2<u32>(0u, p.seq_k);
    if (valid) { seg = fa_segment(p, batch_idx, q_idx + p.causal_offset); }

    let bh = batch_idx * p.num_heads + head_idx;
    let mask_base = batch_idx * p.mask_stride_b + head_idx * p.mask_stride_h + q_idx * p.mask_stride_q;

    for (var k_start = k_begin; k_start < k_end; k_start += FA_TILE_K) {
        // Cooperative load of FA_TILE_K rows of K and V.
        for (var i = lid; i < FA_TILE_K * d4; i += FA_THREADS) {
            let r = i / d4;
            let c = i % d4;
            let kp = k_start + r;
            var kv = vec4<f32>(0.0);
            var vv = vec4<f32>(0.0);
            if (kp < p.seq_k) {
                let base = ((batch_idx * p.seq_k + kp) * p.num_kv_heads + kv_head_idx) * d_len;
                kv = fa_ld4(1u, base, c, d_len);
                vv = fa_ld4(2u, base, c, d_len);
            }
            fa_k_tile[r * (FA_MAX_D / 4u) + c] = kv;
            fa_v_tile[r * (FA_MAX_D / 4u) + c] = vv;
        }
        workgroupBarrier();

        // Only the threads of the same row read a thread's partials, so a
        // row past seq_q or a masked key skips them.
        if (valid) {
            for (var j = 0u; j < FA_TILE_K; j++) {
                if (!fa_visible(p, q_idx, k_start + j) || !fa_in_segment(seg, k_start + j)) { continue; }
                var dot4 = vec4<f32>(0.0);
                for (var i = 0u; i < n_sl; i++) {
                    dot4 = fma(q_reg[i], fa_k_tile[j * (FA_MAX_D / 4u) + lane + i * FA_TPR], dot4);
                }
                fa_part[j * FA_THREADS + lid] = dot4.x + dot4.y + dot4.z + dot4.w;
            }
        }
        workgroupBarrier();

        if (valid) {
            // Every thread of a row adds the same partials in the same
            // order, so they agree on the scores, the max and the sum.
            var s: array<f32, 8>; // FA_TILE_K
            var tile_max = FA_MASKED;
            for (var j = 0u; j < FA_TILE_K; j++) {
                let kp = k_start + j;
                var sc = FA_MASKED;
                if (fa_visible(p, q_idx, kp) && fa_in_segment(seg, kp)) {
                    sc = 0.0;
                    for (var t = 0u; t < FA_TPR; t++) { sc += fa_part[j * FA_THREADS + row_first + t]; }
                    if (p.has_mask == 1u) {
                        sc += flash_v2_mask[mask_base + kp * p.mask_stride_k];
                    }
                }
                s[j] = sc;
                tile_max = max(tile_max, sc);
            }

            if (tile_max > FA_MASKED) {
                let m_new = max(m_run, tile_max);
                let corr = exp(m_run - m_new);
                l_run *= corr;
                for (var i = 0u; i < n_sl; i++) { acc[i] *= corr; }
                for (var j = 0u; j < FA_TILE_K; j++) {
                    if (s[j] > FA_MASKED) {
                        let pj = exp(s[j] - m_new);
                        l_run += pj;
                        let w = pj * dropout_scale(p.dropout_prob, p.seed_val, p.seed_hi, bh, q_idx, k_start + j);
                        for (var i = 0u; i < n_sl; i++) {
                            acc[i] = fma(vec4<f32>(w), fa_v_tile[j * (FA_MAX_D / 4u) + lane + i * FA_TPR], acc[i]);
                        }
                    }
                }
                m_run = m_new;
            }
        }
        workgroupBarrier();
    }

    if (valid) {
        var inv = 0.0;
        if (l_run > 0.0) { inv = 1.0 / l_run; }
        if (p.write_stats == 1u && lane == 0u) {
            // A fully masked row has no probability mass; this LSE makes
            // every backward P_ij zero, as the backward's own sweep does.
            var lse = 3.0e38;
            if (l_run > 0.0) { lse = m_run + log(l_run); }
            flash_v2_stats[2u * (bh * p.seq_q + q_idx) + 1u] = lse;
        }
        for (var i = 0u; i < n_sl; i++) {
            let o = acc[i] * inv;
            let d = (lane + i * FA_TPR) * 4u;
            flash_v2_out[q_base + d] = o.x;
            if (d + 1u < d_len) { flash_v2_out[q_base + d + 1u] = o.y; }
            if (d + 2u < d_len) { flash_v2_out[q_base + d + 2u] = o.z; }
            if (d + 3u < d_len) { flash_v2_out[q_base + d + 3u] = o.w; }
        }
    }
}

// ----------------------------------------------------------------------------
// One query (seq_q == 1, decoding against a KV cache): the kernel above
// would give the whole cache to 8 of its 128 threads. Here a workgroup
// per (batch, head) takes FA_DEC_KEYS keys at a time, one score per thread,
// then each thread below head_dim adds one output dimension over those keys.
// Same bindings, parameters and maths as flash_attention_v2_metal.

const FA_DEC_KEYS: u32 = 128u;

var<workgroup> fa_dec_q: array<vec4<f32>, 32>; // [FA_MAX_D / 4]
var<workgroup> fa_dec_w: array<f32, 128>;      // [FA_DEC_KEYS]
var<workgroup> fa_dec_red: array<f32, 128>;

// Max (or sum) of `v` over the workgroup.
fn fa_dec_reduce(lid: u32, v: f32, take_max: bool) -> f32 {
    fa_dec_red[lid] = v;
    workgroupBarrier();
    for (var s = FA_DEC_KEYS / 2u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            let a = fa_dec_red[lid];
            let b = fa_dec_red[lid + s];
            fa_dec_red[lid] = select(a + b, max(a, b), take_max);
        }
        workgroupBarrier();
    }
    let r = fa_dec_red[0];
    workgroupBarrier();
    return r;
}

@compute @workgroup_size(128, 1, 1)
fn flash_attention_decode(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg_id: vec3<u32>,
) {
    let p = flash_v2_params;
    let d_len = p.head_dim;
    let d4 = (d_len + 3u) / 4u;
    let batch_idx = wg_id.z / p.num_heads;
    let head_idx = wg_id.z % p.num_heads;
    let kv_head_idx = head_idx / (p.num_heads / p.num_kv_heads);
    let q_base = (batch_idx * p.num_heads + head_idx) * d_len;
    if (lid < d4) { fa_dec_q[lid] = fa_ld4(0u, q_base, lid, d_len) * p.scale; }
    workgroupBarrier();

    let qa = p.causal_offset;
    var k_end = p.seq_k;
    if (p.causal == 1u) { k_end = min(p.seq_k, qa + 1u); }
    var k_begin = 0u;
    if (p.window > 0u) {
        if (qa + 1u > p.window) { k_begin = qa + 1u - p.window; }
        if (p.causal == 0u) { k_end = min(k_end, qa + p.window); }
    }

    let bh = batch_idx * p.num_heads + head_idx;
    let mask_base = batch_idx * p.mask_stride_b + head_idx * p.mask_stride_h;
    var m_run = FA_MASKED;
    var l_run = 0.0;
    var acc = 0.0;
    for (var k_start = k_begin; k_start < k_end; k_start += FA_DEC_KEYS) {
        let kp = k_start + lid;
        var sc = FA_MASKED;
        if (fa_visible(p, 0u, kp)) {
            let base = ((batch_idx * p.seq_k + kp) * p.num_kv_heads + kv_head_idx) * d_len;
            var dot4 = vec4<f32>(0.0);
            for (var c = 0u; c < d4; c++) {
                dot4 = fma(fa_dec_q[c], fa_ld4(1u, base, c, d_len), dot4);
            }
            sc = dot4.x + dot4.y + dot4.z + dot4.w;
            if (p.has_mask == 1u) {
                sc += flash_v2_mask[mask_base + kp * p.mask_stride_k];
            }
        }
        // A tile with every key masked leaves m_new = m_run, corr = 1 and
        // all weights 0, which is the other kernel's skip.
        let m_new = max(m_run, fa_dec_reduce(lid, sc, true));
        let corr = exp(m_run - m_new);
        var pj = 0.0;
        if (sc > FA_MASKED) { pj = exp(sc - m_new); }
        fa_dec_w[lid] = pj * dropout_scale(p.dropout_prob, p.seed_val, p.seed_hi, bh, 0u, kp);
        l_run = l_run * corr + fa_dec_reduce(lid, pj, false);
        if (lid < d_len) {
            acc *= corr;
            let keys = min(FA_DEC_KEYS, k_end - k_start);
            for (var j = 0u; j < keys; j++) {
                let v_row = ((batch_idx * p.seq_k + k_start + j) * p.num_kv_heads + kv_head_idx) * d_len;
                acc = fma(fa_dec_w[j], flash_v2_v[v_row + lid], acc);
            }
        }
        m_run = m_new;
        workgroupBarrier();
    }

    if (lid < d_len) {
        var inv = 0.0;
        if (l_run > 0.0) { inv = 1.0 / l_run; }
        flash_v2_out[q_base + lid] = acc * inv;
    }
}
