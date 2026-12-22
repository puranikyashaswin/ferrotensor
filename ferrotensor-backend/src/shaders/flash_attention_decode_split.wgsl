// ============================================================================
// SPLIT-SEQUENCE DECODE ATTENTION (flash-decoding)
// ============================================================================
// One query row per head, or a few, against a KV cache, with the key range cut
// into chunks so that a long cache fills the GPU. Layout: q/out
// [batch, rows, num_heads, head_dim], k/v [batch, seq_k, num_kv_heads, head_dim];
// head_dim is a multiple of 4 and at most 128. The query heads of a KV head are
// taken in `parts` equal parts of at most FDS_MAX_G heads. The host passes the
// key range [k_begin, k_end) that row 0 sees (causal offset and window already
// applied); several rows are causal, and row r sees keys up to k_end + r, the
// last `window` of them when there is a window. So no key in a chunk is masked,
// and a row with fewer keys than the last one can have an empty last chunk. No
// mask and no dropout. k and v are f32, or f16 pairs in u32 words (two values
// per word, the first in the low half, as UnifiedTensor::from_f32_as_f16 stores
// them) and widened on load; the arithmetic is f32 either way.
//
// flash_attention_decode_split: one workgroup per (chunk, part of a KV head's
// query heads, query row). It reads each key and value row once for all query
// heads of its part.
// A key row is read by FDS_LANES neighbouring threads, one vec4 each, so
// the loads of a pass are contiguous; the lanes' partial dot products are
// added through workgroup memory. The chunk's scores stay in workgroup
// memory, the chunk max and sum are taken, then each thread below head_dim
// adds one output dimension (a value row is read by threads across
// head_dim). With one chunk the result is written to the output; with more,
// the unnormalised partial output goes to fds_opart and the chunk max and
// sum to fds_ml.
//
// flash_attention_decode_reduce: one workgroup per (head, query row) combines
// the chunks: out = sum_c exp(m_c - M) o_c / sum_c exp(m_c - M) l_c.
//
// Workgroup memory: 4096 + 4096 + 4096 + 512 + 64 bytes, under the 16 KB
// every WebGPU adapter offers.

const FDS_THREADS: u32 = 128u;
const FDS_LANES: u32 = 8u;   // threads that share a key row
const FDS_KEYS: u32 = 16u;   // keys per pass: FDS_THREADS / FDS_LANES
const FDS_MAX_G: u32 = 8u;   // query heads per workgroup
const FDS_MAX_C: u32 = 128u; // keys per chunk
const FDS_MAX_D4: u32 = 32u; // vec4s of head_dim
// A sentinel below every score (the maximum of an empty set).
const FDS_NEG: f32 = -1.0e30;

@group(0) @binding(0) var<storage, read> fds_q_in: array<vec4<f32>>;
// Bindings 1 and 2 (k and v) and the loads fds_load_k and fds_load_v are
// written by decode_split.rs: f32 values, or f16 pairs packed in u32 words.
%FDS_KV%
@group(0) @binding(3) var<storage, read_write> fds_out: array<f32>;

struct FdsParams {
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    seq_k: u32,
    k_begin: u32,
    k_end: u32,
    chunk: u32,
    chunks: u32,
    scale: f32,
    parts: u32, // workgroups that share a KV head's query heads
    rows: u32, // query rows of one batch
    window: u32, // keys a row sees at most, 0 for all; read with several rows
};
@group(0) @binding(4) var<uniform> fds_params: FdsParams;
// Unnormalised partial outputs [batch * rows, num_heads, chunks, head_dim].
@group(0) @binding(5) var<storage, read_write> fds_opart: array<f32>;
// Chunk max and sum [batch * rows, num_heads, chunks, 2].
@group(0) @binding(6) var<storage, read_write> fds_ml: array<f32>;

// The scaled queries of the part's heads: [FDS_MAX_G][FDS_MAX_D4].
var<workgroup> fds_q: array<vec4<f32>, 256>;
// Scores, then softmax weights: [FDS_MAX_G][FDS_MAX_C].
var<workgroup> fds_sc: array<f32, 1024>;
// The lanes' partial dot products [FDS_MAX_G][FDS_KEYS][FDS_LANES]; later the
// partial outputs of the value threads [parts][query heads][head_dim].
var<workgroup> fds_part: array<f32, 1024>;
var<workgroup> fds_red: array<f32, 128>;
var<workgroup> fds_m: array<f32, 8>;
var<workgroup> fds_l: array<f32, 8>;

@compute @workgroup_size(128, 1, 1)
fn flash_attention_decode_split(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = fds_params;
    let d_len = p.head_dim;
    let d4 = d_len / 4u;
    let gsize = p.num_heads / (p.num_kv_heads * p.parts);
    let batch_idx = wg.z / p.rows;
    let kv_idx = wg.y / p.parts;
    // The part's first query head.
    let head0 = wg.z * p.num_heads + wg.y * gsize;
    // The keys of this query row. `&` and `select` keep the flow uniform.
    let k_end = p.k_end + wg.z % p.rows;
    let full = (p.window > 0u) & (k_end > p.window);
    let k_begin = select(select(0u, k_end - p.window, full), p.k_begin, p.rows == 1u);
    let chunk_start = k_begin + wg.x * p.chunk;
    let chunk_len = select(0u, min(p.chunk, k_end - chunk_start), chunk_start < k_end);

    // The part's queries, scaled once.
    for (var i = lid; i < gsize * d4; i += FDS_THREADS) {
        let g = i / d4;
        let c = i % d4;
        fds_q[g * FDS_MAX_D4 + c] = fds_q_in[(head0 + g) * d4 + c] * p.scale;
    }
    workgroupBarrier();

    // Scores, FDS_KEYS keys per pass.
    let slot = lid / FDS_LANES;
    let lane = lid % FDS_LANES;
    let red_head = lid / FDS_KEYS;
    let red_slot = lid % FDS_KEYS;
    for (var base = 0u; base < chunk_len; base += FDS_KEYS) {
        let j = base + slot;
        var dots: array<f32, 8>;
        if (j < chunk_len) {
            let row = ((batch_idx * p.seq_k + chunk_start + j) * p.num_kv_heads + kv_idx) * d4;
            for (var c = lane; c < d4; c += FDS_LANES) {
                let kv = fds_load_k(row + c);
                for (var g = 0u; g < gsize; g++) {
                    dots[g] += dot(fds_q[g * FDS_MAX_D4 + c], kv);
                }
            }
        }
        for (var g = 0u; g < gsize; g++) {
            fds_part[(g * FDS_KEYS + slot) * FDS_LANES + lane] = dots[g];
        }
        workgroupBarrier();
        let rj = base + red_slot;
        if (red_head < gsize && rj < chunk_len) {
            var total = 0.0;
            for (var l = 0u; l < FDS_LANES; l++) {
                total += fds_part[(red_head * FDS_KEYS + red_slot) * FDS_LANES + l];
            }
            fds_sc[red_head * FDS_MAX_C + rj] = total;
        }
        workgroupBarrier();
    }

    // Chunk max of each head: 16 threads scan a head's scores, one adds up.
    var local_max = FDS_NEG;
    if (red_head < gsize) {
        for (var j = red_slot; j < chunk_len; j += FDS_KEYS) {
            local_max = max(local_max, fds_sc[red_head * FDS_MAX_C + j]);
        }
    }
    fds_red[lid] = local_max;
    workgroupBarrier();
    if (lid < gsize) {
        var m = FDS_NEG;
        for (var s = 0u; s < FDS_KEYS; s++) {
            m = max(m, fds_red[lid * FDS_KEYS + s]);
        }
        fds_m[lid] = m;
    }
    workgroupBarrier();

    // Weights exp(score - max) in place, and their sum.
    var local_sum = 0.0;
    if (red_head < gsize) {
        let m = fds_m[red_head];
        for (var j = red_slot; j < chunk_len; j += FDS_KEYS) {
            let e = exp(fds_sc[red_head * FDS_MAX_C + j] - m);
            fds_sc[red_head * FDS_MAX_C + j] = e;
            local_sum += e;
        }
    }
    fds_red[lid] = local_sum;
    workgroupBarrier();
    if (lid < gsize) {
        var l_sum = 0.0;
        for (var s = 0u; s < FDS_KEYS; s++) {
            l_sum += fds_red[lid * FDS_KEYS + s];
        }
        fds_l[lid] = l_sum;
    }

    // Weighted values. Thread lid owns dimension vd of keys vp, vp + parts, ...
    let parts = FDS_THREADS / d_len;
    let vd = lid % d_len;
    let vp = lid / d_len;
    if (vp < parts) {
        var acc: array<f32, 8>;
        for (var j = vp; j < chunk_len; j += parts) {
            let v = fds_load_v(((batch_idx * p.seq_k + chunk_start + j) * p.num_kv_heads + kv_idx) * d_len + vd);
            for (var g = 0u; g < gsize; g++) {
                acc[g] = fma(fds_sc[g * FDS_MAX_C + j], v, acc[g]);
            }
        }
        for (var g = 0u; g < gsize; g++) {
            fds_part[(vp * gsize + g) * d_len + vd] = acc[g];
        }
    }
    workgroupBarrier();

    if (lid < d_len) {
        for (var g = 0u; g < gsize; g++) {
            var total = 0.0;
            for (var i = 0u; i < parts; i++) {
                total += fds_part[(i * gsize + g) * d_len + lid];
            }
            let bh = head0 + g;
            if (p.chunks == 1u) {
                fds_out[bh * d_len + lid] = total / fds_l[g];
            } else {
                fds_opart[(bh * p.chunks + wg.x) * d_len + lid] = total;
            }
        }
    }
    if (lid < gsize && p.chunks > 1u) {
        let bh = head0 + lid;
        let at = (bh * p.chunks + wg.x) * 2u;
        fds_ml[at] = fds_m[lid];
        fds_ml[at + 1u] = fds_l[lid];
    }
}

@compute @workgroup_size(128, 1, 1)
fn flash_attention_decode_reduce(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = fds_params;
    let d_len = p.head_dim;
    if (lid >= d_len) { return; }
    let bh = wg.y * p.num_heads + wg.x;
    var m = FDS_NEG;
    for (var c = 0u; c < p.chunks; c++) {
        m = max(m, fds_ml[(bh * p.chunks + c) * 2u]);
    }
    var l_sum = 0.0;
    var o = 0.0;
    for (var c = 0u; c < p.chunks; c++) {
        let at = (bh * p.chunks + c) * 2u;
        let w = exp(fds_ml[at] - m);
        l_sum = fma(fds_ml[at + 1u], w, l_sum);
        o = fma(fds_opart[(bh * p.chunks + c) * d_len + lid], w, o);
    }
    fds_out[bh * d_len + lid] = o / l_sum;
}
