// ============================================================================
// SPLIT-SEQUENCE DECODE ATTENTION (flash-decoding)
// ============================================================================
// One query row per head, or a few, against a KV cache, with the key range cut
// into chunks so that a long cache fills the GPU. Layout: q/out
// [batch, rows, num_heads, head_dim], k/v [batch, seq_k, num_kv_heads, head_dim];
// head_dim is a multiple of 4 and at most 128. The query heads of a KV head are
// taken in `parts` equal parts of FDS_G heads, at most 8. The host passes the
// key range [k_begin, k_end) that row 0 sees (causal offset and window already
// applied); several rows are causal, and row r sees keys up to k_end + r, the
// last `window` of them when there is a window. So no key in a chunk is masked,
// and a row with fewer keys than the last one can have an empty last chunk. No
// mask and no dropout. k and v are f32, or f16 pairs in u32 words (two values
// per word, the first in the low half, as UnifiedTensor::from_f32_as_f16 stores
// them) and widened on load; the arithmetic is f32 either way.
//
// A thread that waits for one load before it asks for the next spends its time
// on the latency of global memory, which is hundreds of cycles. So the loops
// over keys and values ask for FDS_STEP vec4s at once, and the sizes they run
// over (FDS_G heads, FDS_D4 vec4s of a head) are constants of the module, which
// lets the compiler unroll them.
//
// A call with many query rows runs in passes, each from query row query0 on, so
// that the partial outputs stay small. Query rows are the fastest index of the grid: the workgroups that run
// side by side then read the same keys and values.
//
// flash_attention_decode_split: one workgroup per (query row, part of a KV
// head's query heads, chunk). Each thread takes one key of the chunk: it reads the
// key's row and has its scores for all heads of the part. The scores stay in
// workgroup memory, the chunk max and sum are taken, then each thread adds up
// one vec4 of the outputs over every FDS_P-th value row, and FDS_P partial sums
// make the chunk's. With one chunk the result is written to the output; with
// more, the unnormalised partial output goes to fds_opart and the chunk max and
// sum to fds_ml.
//
// flash_attention_decode_reduce: one workgroup per (head, query row of the pass)
// combines the chunks: out = sum_c exp(m_c - M) o_c / sum_c exp(m_c - M) l_c.
//
// Workgroup memory in bytes, with G heads of D4 vec4s and P partial sums:
// 16 G D4 (queries), 512 G (scores), 16 max(P G D4, 128) (partial sums), 576.

const FDS_THREADS: u32 = 128u;
const FDS_MAX_C: u32 = 128u; // keys per chunk
const FDS_STEP: u32 = 8u; // vec4s a thread asks global memory for at once
// A sentinel below every score (the maximum of an empty set).
const FDS_NEG: f32 = -1.0e30;
// FDS_G, FDS_D4 and FDS_P: written by decode_split.rs.
%FDS_SHAPE%
const FDS_RED: u32 = max(FDS_P * FDS_G * FDS_D4, FDS_THREADS);

@group(0) @binding(0) var<storage, read> fds_q_in: array<vec4<f32>>;
// Bindings 1 and 2 (k and v) and the loads fds_load_k and fds_load_v of one
// vec4 are written by decode_split.rs: f32 values, or f16 pairs in u32 words.
%FDS_KV%
@group(0) @binding(3) var<storage, read_write> fds_out: array<vec4<f32>>;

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
    query0: u32, // the pass's first query row, over all batches
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};
@group(0) @binding(4) var<uniform> fds_params: FdsParams;
// Unnormalised partial outputs [query rows of the pass, num_heads, chunks, head_dim].
@group(0) @binding(5) var<storage, read_write> fds_opart: array<vec4<f32>>;
// Chunk max and sum [query rows of the pass, num_heads, chunks].
@group(0) @binding(6) var<storage, read_write> fds_ml: array<vec2<f32>>;

// The scaled queries of the part's heads: [FDS_G][FDS_D4].
var<workgroup> fds_q: array<vec4<f32>, FDS_G * FDS_D4>;
// Scores, then softmax weights: [FDS_G][FDS_MAX_C].
var<workgroup> fds_sc: array<f32, FDS_G * FDS_MAX_C>;
// Partial sums of the outputs: [FDS_P][FDS_G][FDS_D4], or in the reduction
// [128 / FDS_D4][FDS_D4].
var<workgroup> fds_part: array<vec4<f32>, FDS_RED>;
var<workgroup> fds_red: array<f32, 128>;
var<workgroup> fds_m: array<f32, 8>;
var<workgroup> fds_l: array<f32, 8>;

@compute @workgroup_size(128, 1, 1)
fn flash_attention_decode_split(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = fds_params;
    let query = p.query0 + wg.x;
    let batch_idx = query / p.rows;
    let kv_idx = wg.y / p.parts;
    // The part's first query head, in the pass and over all query rows.
    let head0 = wg.x * p.num_heads + wg.y * FDS_G;
    let all0 = p.query0 * p.num_heads + head0;
    // The keys of this query row. `&` and `select` keep the flow uniform.
    let k_end = p.k_end + query % p.rows;
    let full = (p.window > 0u) & (k_end > p.window);
    let k_begin = select(select(0u, k_end - p.window, full), p.k_begin, p.rows == 1u);
    let chunk_start = k_begin + wg.z * p.chunk;
    let chunk_len = select(0u, min(p.chunk, k_end - chunk_start), chunk_start < k_end);
    // The first vec4 of the chunk's first key or value row, and from one row to
    // the next.
    let row0 = ((batch_idx * p.seq_k + chunk_start) * p.num_kv_heads + kv_idx) * FDS_D4;
    let row_step = p.num_kv_heads * FDS_D4;

    // The part's queries, scaled once.
    for (var s = 0u; s < (FDS_G * FDS_D4 + FDS_THREADS - 1u) / FDS_THREADS; s++) {
        let i = lid + s * FDS_THREADS;
        if (i < FDS_G * FDS_D4) {
            fds_q[i] = fds_q_in[all0 * FDS_D4 + i] * p.scale;
        }
    }
    workgroupBarrier();

    // Scores: thread lid has key lid of the chunk.
    var dots: array<f32, FDS_G>;
    if (lid < chunk_len) {
        let row = row0 + lid * row_step;
        for (var c0 = 0u; c0 < FDS_D4; c0 += FDS_STEP) {
            var keys: array<vec4<f32>, FDS_STEP>;
            for (var s = 0u; s < FDS_STEP; s++) {
                if (c0 + s < FDS_D4) { keys[s] = fds_load_k(row + c0 + s); }
            }
            for (var g = 0u; g < FDS_G; g++) {
                for (var s = 0u; s < FDS_STEP; s++) {
                    if (c0 + s < FDS_D4) {
                        dots[g] += dot(fds_q[g * FDS_D4 + c0 + s], keys[s]);
                    }
                }
            }
        }
        for (var g = 0u; g < FDS_G; g++) { fds_sc[g * FDS_MAX_C + lid] = dots[g]; }
    }
    workgroupBarrier();

    // Chunk max of each head: 16 threads scan a head's scores, one adds up.
    let head = lid / 16u;
    let slot = lid % 16u;
    var local_max = FDS_NEG;
    if (head < FDS_G) {
        for (var s = 0u; s < FDS_MAX_C / 16u; s++) {
            let j = slot + s * 16u;
            if (j < chunk_len) { local_max = max(local_max, fds_sc[head * FDS_MAX_C + j]); }
        }
    }
    fds_red[lid] = local_max;
    workgroupBarrier();
    if (lid < FDS_G) {
        var m = FDS_NEG;
        for (var s = 0u; s < 16u; s++) { m = max(m, fds_red[lid * 16u + s]); }
        fds_m[lid] = m;
    }
    workgroupBarrier();

    // Weights exp(score - max) in place, and their sum.
    var local_sum = 0.0;
    if (head < FDS_G) {
        let m = fds_m[head];
        for (var s = 0u; s < FDS_MAX_C / 16u; s++) {
            let j = slot + s * 16u;
            if (j < chunk_len) {
                let e = exp(fds_sc[head * FDS_MAX_C + j] - m);
                fds_sc[head * FDS_MAX_C + j] = e;
                local_sum += e;
            }
        }
    }
    fds_red[lid] = local_sum;
    workgroupBarrier();
    if (lid < FDS_G) {
        var l_sum = 0.0;
        for (var s = 0u; s < 16u; s++) { l_sum += fds_red[lid * 16u + s]; }
        fds_l[lid] = l_sum;
    }

    // Weighted values: thread lid adds up vec4 vd of the rows vp, vp + FDS_P, ...
    let vd = lid % FDS_D4;
    let vp = lid / FDS_D4;
    if (vp < FDS_P) {
        var acc: array<vec4<f32>, FDS_G>;
        for (var j0 = vp; j0 < chunk_len; j0 += FDS_STEP * FDS_P) {
            var values: array<vec4<f32>, FDS_STEP>;
            for (var s = 0u; s < FDS_STEP; s++) {
                let j = j0 + s * FDS_P;
                if (j < chunk_len) { values[s] = fds_load_v(row0 + j * row_step + vd); }
            }
            for (var g = 0u; g < FDS_G; g++) {
                for (var s = 0u; s < FDS_STEP; s++) {
                    let j = j0 + s * FDS_P;
                    if (j < chunk_len) {
                        acc[g] += fds_sc[g * FDS_MAX_C + j] * values[s];
                    }
                }
            }
        }
        for (var g = 0u; g < FDS_G; g++) {
            fds_part[(vp * FDS_G + g) * FDS_D4 + vd] = acc[g];
        }
    }
    workgroupBarrier();

    for (var s = 0u; s < (FDS_G * FDS_D4 + FDS_THREADS - 1u) / FDS_THREADS; s++) {
        let i = lid + s * FDS_THREADS;
        if (i < FDS_G * FDS_D4) {
            var total = vec4<f32>(0.0);
            for (var r = 0u; r < FDS_P; r++) { total += fds_part[r * FDS_G * FDS_D4 + i]; }
            let g = i / FDS_D4;
            let c = i % FDS_D4;
            if (p.chunks == 1u) {
                fds_out[(all0 + g) * FDS_D4 + c] = total / fds_l[g];
            } else {
                fds_opart[((head0 + g) * p.chunks + wg.z) * FDS_D4 + c] = total;
            }
        }
    }
    if (lid < FDS_G && p.chunks > 1u) {
        fds_ml[(head0 + lid) * p.chunks + wg.z] = vec2<f32>(fds_m[lid], fds_l[lid]);
    }
}

@compute @workgroup_size(128, 1, 1)
fn flash_attention_decode_reduce(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = fds_params;
    let first = (wg.y * p.num_heads + wg.x) * p.chunks;

    // The largest chunk max.
    var m = FDS_NEG;
    for (var c = lid; c < p.chunks; c += FDS_THREADS) { m = max(m, fds_ml[first + c].x); }
    fds_red[lid] = m;
    workgroupBarrier();
    if (lid < 8u) {
        var part = FDS_NEG;
        for (var s = 0u; s < 16u; s++) { part = max(part, fds_red[lid * 16u + s]); }
        fds_m[lid] = part;
    }
    workgroupBarrier();
    var top = FDS_NEG;
    for (var s = 0u; s < 8u; s++) { top = max(top, fds_m[s]); }

    // Thread lid adds up vec4 vd of the chunks vp, vp + each, ...
    let each = FDS_THREADS / FDS_D4;
    let vd = lid % FDS_D4;
    let vp = lid / FDS_D4;
    var acc = vec4<f32>(0.0);
    var l_sum = 0.0;
    if (vp < each) {
        for (var c0 = vp; c0 < p.chunks; c0 += FDS_STEP * each) {
            var ml: array<vec2<f32>, FDS_STEP>;
            var o: array<vec4<f32>, FDS_STEP>;
            for (var s = 0u; s < FDS_STEP; s++) {
                let c = c0 + s * each;
                if (c < p.chunks) {
                    ml[s] = fds_ml[first + c];
                    o[s] = fds_opart[(first + c) * FDS_D4 + vd];
                }
            }
            for (var s = 0u; s < FDS_STEP; s++) {
                if (c0 + s * each < p.chunks) {
                    let w = exp(ml[s].x - top);
                    l_sum += w * ml[s].y;
                    acc += w * o[s];
                }
            }
        }
    }
    fds_part[lid] = acc;
    fds_red[lid] = l_sum;
    workgroupBarrier();
    if (lid < FDS_D4) {
        var total = vec4<f32>(0.0);
        var l_total = 0.0;
        for (var r = 0u; r < each; r++) {
            total += fds_part[r * FDS_D4 + lid];
            l_total += fds_red[r * FDS_D4 + lid];
        }
        fds_out[((p.query0 + wg.y) * p.num_heads + wg.x) * FDS_D4 + lid] = total / l_total;
    }
}
