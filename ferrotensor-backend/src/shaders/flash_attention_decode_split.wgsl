// ============================================================================
// SPLIT-SEQUENCE DECODE ATTENTION (flash-decoding)
// ============================================================================
// One query row per head, a few, or a whole prompt, against a KV cache, with the
// key range cut into chunks so that a long cache fills the GPU. Layout: q/out
// [batch, rows, num_heads, head_dim], k/v [batch, seq_k, num_kv_heads, head_dim];
// head_dim is a multiple of 4 and at most 128. The query heads of a KV head are
// taken in `parts` equal parts of FDS_G heads, at most 8. The host passes the
// key range [k_begin, k_end) that row 0 sees (causal offset and window already
// applied); several rows are causal, and row r sees keys up to k_end + r, the
// last `window` of them when there is a window. No mask and no dropout. k and v
// are f32, or f16 pairs in u32 words (two values per word, the first in the low
// half, as UnifiedTensor::from_f32_as_f16 stores them) and widened on load; the
// arithmetic is f32 either way.
//
// flash_attention_decode_split: one workgroup per (FDS_R query rows, part of a KV
// head's query heads, chunk of keys), so that keys and values are read once for
// all FDS_V = FDS_R * FDS_G query vectors. The chunks of a workgroup's rows start
// at the first key its first row sees; a key that a row does not see gets no
// weight there. Each thread takes one key of the chunk: it reads the key's row and
// has its scores for all the vectors. The scores stay in workgroup memory, the
// chunk max and sum are taken, then each thread adds up one vec4 of the outputs
// over every FDS_P-th value row, and FDS_P partial sums make the chunk's. The
// partial sums go through workgroup memory FDS_B vectors at a time, where the
// queries were. With one chunk the result is written to the output; with more, the
// unnormalised partial output goes to fds_opart and the chunk max and sum to
// fds_ml.
//
// flash_attention_decode_reduce: one workgroup per (head, query row of the pass)
// combines the chunks: out = sum_c exp(m_c - M) o_c / sum_c exp(m_c - M) l_c.
//
// A thread that waits for one load before it asks for the next spends its time
// on the latency of global memory, which is hundreds of cycles. So the loops
// over keys and values ask for several vec4s at once, and the sizes they run
// over are constants of the module, which lets the compiler unroll them.
//
// A call with many query rows runs in passes, each from query row query0 on, so
// that the partial outputs stay small. Query rows are the fastest index of the
// grid: the workgroups that run side by side then read the same keys and values.
//
// Workgroup memory in bytes, with V vectors of D4 vec4s, P partial sums and B
// vectors at a time: 16 max(V, P B) D4 (queries, then sums; at least 2048),
// 512 V (scores), 512 and 8 V.

const FDS_THREADS: u32 = 128u;
const FDS_MAX_C: u32 = 128u; // keys per chunk
const FDS_KEY_STEP: u32 = 16u; // vec4s of a key a thread asks for at once
const FDS_STEP: u32 = 8u; // vec4s of values or of partial outputs
// A sentinel below every score (the maximum of an empty set).
const FDS_NEG: f32 = -1.0e30;
// FDS_G, FDS_R, FDS_D4, FDS_P and FDS_B: written by decode_split.rs.
%FDS_SHAPE%
const FDS_V: u32 = FDS_G * FDS_R;
const FDS_W: u32 = FDS_THREADS / FDS_V; // threads that reduce a vector's scores
const FDS_TILE: u32 = max(max(FDS_V, FDS_P * FDS_B) * FDS_D4, FDS_THREADS);
// Vec4s a thread loads of the queries, and writes of FDS_B outputs, at most.
const FDS_QUERIES: u32 = (FDS_V * FDS_D4 + FDS_THREADS - 1u) / FDS_THREADS;
const FDS_OUTPUTS: u32 = (FDS_B * FDS_D4 + FDS_THREADS - 1u) / FDS_THREADS;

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
    queries: u32, // query rows of all batches
    _pad0: u32,
    _pad1: u32,
};
@group(0) @binding(4) var<uniform> fds_params: FdsParams;
// Unnormalised partial outputs [query rows of the pass, num_heads, chunks, head_dim].
@group(0) @binding(5) var<storage, read_write> fds_opart: array<vec4<f32>>;
// Chunk max and sum [query rows of the pass, num_heads, chunks].
@group(0) @binding(6) var<storage, read_write> fds_ml: array<vec2<f32>>;

// The scaled queries [FDS_V][FDS_D4], then partial sums of the outputs
// [FDS_P][FDS_B][FDS_D4], or in the reduction [128 / FDS_D4][FDS_D4].
var<workgroup> fds_tile: array<vec4<f32>, FDS_TILE>;
// Scores, then softmax weights: [FDS_V][FDS_MAX_C].
var<workgroup> fds_sc: array<f32, FDS_V * FDS_MAX_C>;
var<workgroup> fds_red: array<f32, 128>;
var<workgroup> fds_m: array<f32, max(FDS_V, 8u)>;
var<workgroup> fds_l: array<f32, max(FDS_V, 8u)>;

// The first key that row `row` of a batch sees. `&` and `select` keep the flow
// uniform.
fn fds_begin(row: u32) -> u32 {
    let p = fds_params;
    let k_end = p.k_end + row;
    let full = (p.window > 0u) & (k_end > p.window);
    return select(select(0u, k_end - p.window, full), p.k_begin, p.rows == 1u);
}

@compute @workgroup_size(128, 1, 1)
fn flash_attention_decode_split(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = fds_params;
    // The workgroup's first query row, over all batches and in its own, and how
    // many of its rows there are.
    let query = p.query0 + wg.x * FDS_R;
    let row0 = query % p.rows;
    let rows = min(FDS_R, p.queries - query);
    let batch_idx = query / p.rows;
    let kv_idx = wg.y / p.parts;
    let first_head = wg.y * FDS_G;
    let chunk_start = fds_begin(row0) + wg.z * p.chunk;
    let k_end = p.k_end + row0 + rows - 1u;
    let chunk_len = select(0u, min(p.chunk, k_end - chunk_start), chunk_start < k_end);
    // The first vec4 of the chunk's first key or value row, and from one row to
    // the next.
    let kv0 = ((batch_idx * p.seq_k + chunk_start) * p.num_kv_heads + kv_idx) * FDS_D4;
    let kv_step = p.num_kv_heads * FDS_D4;

    // The queries, scaled once.
    var queries: array<vec4<f32>, FDS_QUERIES>;
    for (var s = 0u; s < FDS_QUERIES; s++) {
        let i = lid + s * FDS_THREADS;
        let r = i / (FDS_G * FDS_D4);
        if (i < FDS_V * FDS_D4 && r < rows) {
            let at = ((query + r) * p.num_heads + first_head) * FDS_D4 + i % (FDS_G * FDS_D4);
            queries[s] = fds_q_in[at];
        }
    }
    for (var s = 0u; s < FDS_QUERIES; s++) {
        let i = lid + s * FDS_THREADS;
        if (i < FDS_V * FDS_D4) { fds_tile[i] = queries[s] * p.scale; }
    }
    workgroupBarrier();

    // Scores: thread lid has key lid of the chunk.
    if (lid < chunk_len) {
        var dots: array<f32, FDS_V>;
        let key = kv0 + lid * kv_step;
        for (var c0 = 0u; c0 < FDS_D4; c0 += FDS_KEY_STEP) {
            var keys: array<vec4<f32>, FDS_KEY_STEP>;
            for (var s = 0u; s < FDS_KEY_STEP; s++) {
                if (c0 + s < FDS_D4) { keys[s] = fds_load_k(key + c0 + s); }
            }
            for (var v = 0u; v < FDS_V; v++) {
                for (var s = 0u; s < FDS_KEY_STEP; s++) {
                    if (c0 + s < FDS_D4) {
                        dots[v] += dot(fds_tile[v * FDS_D4 + c0 + s], keys[s]);
                    }
                }
            }
        }
        let at = chunk_start + lid;
        for (var r = 0u; r < FDS_R; r++) {
            let row = row0 + r;
            let seen = (r < rows) & (at >= fds_begin(row)) & (at < p.k_end + row);
            for (var g = 0u; g < FDS_G; g++) {
                let v = r * FDS_G + g;
                fds_sc[v * FDS_MAX_C + lid] = select(FDS_NEG, dots[v], seen);
            }
        }
    }
    workgroupBarrier();

    // Chunk max of each vector: FDS_W threads scan its scores, one adds up.
    let vector = lid / FDS_W;
    let slot = lid % FDS_W;
    var local_max = FDS_NEG;
    if (vector < FDS_V) {
        for (var j = slot; j < FDS_MAX_C; j += FDS_W) {
            if (j < chunk_len) {
                local_max = max(local_max, fds_sc[vector * FDS_MAX_C + j]);
            }
        }
    }
    fds_red[lid] = local_max;
    workgroupBarrier();
    if (lid < FDS_V) {
        var m = FDS_NEG;
        for (var s = 0u; s < FDS_W; s++) { m = max(m, fds_red[lid * FDS_W + s]); }
        fds_m[lid] = m;
    }
    workgroupBarrier();

    // Weights exp(score - max) in place, none for a key its row does not see, and
    // their sum.
    var local_sum = 0.0;
    if (vector < FDS_V) {
        let m = fds_m[vector];
        for (var j = slot; j < FDS_MAX_C; j += FDS_W) {
            if (j < chunk_len) {
                let score = fds_sc[vector * FDS_MAX_C + j];
                let e = select(0.0, exp(score - m), score > FDS_NEG);
                fds_sc[vector * FDS_MAX_C + j] = e;
                local_sum += e;
            }
        }
    }
    fds_red[lid] = local_sum;
    workgroupBarrier();
    if (lid < FDS_V) {
        var l_sum = 0.0;
        for (var s = 0u; s < FDS_W; s++) { l_sum += fds_red[lid * FDS_W + s]; }
        fds_l[lid] = l_sum;
    }

    // Weighted values: thread lid adds up vec4 vd of the rows vp, vp + FDS_P, ...
    let vd = lid % FDS_D4;
    let vp = lid / FDS_D4;
    var acc: array<vec4<f32>, FDS_V>;
    if (vp < FDS_P) {
        for (var j0 = vp; j0 < chunk_len; j0 += FDS_STEP * FDS_P) {
            var values: array<vec4<f32>, FDS_STEP>;
            for (var s = 0u; s < FDS_STEP; s++) {
                let j = j0 + s * FDS_P;
                if (j < chunk_len) { values[s] = fds_load_v(kv0 + j * kv_step + vd); }
            }
            for (var v = 0u; v < FDS_V; v++) {
                for (var s = 0u; s < FDS_STEP; s++) {
                    let j = j0 + s * FDS_P;
                    if (j < chunk_len) {
                        acc[v] += fds_sc[v * FDS_MAX_C + j] * values[s];
                    }
                }
            }
        }
    }

    // The partial sums, FDS_B vectors at a time: written by decode_split.rs.
%FDS_SUMS%
    if (lid < FDS_V && p.chunks > 1u) {
        let r = lid / FDS_G;
        if (r < rows) {
            let head = (wg.x * FDS_R + r) * p.num_heads + first_head + lid % FDS_G;
            fds_ml[head * p.chunks + wg.z] = vec2<f32>(fds_m[lid], fds_l[lid]);
        }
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
    fds_tile[lid] = acc;
    fds_red[lid] = l_sum;
    workgroupBarrier();
    if (lid < FDS_D4) {
        var total = vec4<f32>(0.0);
        var l_total = 0.0;
        for (var r = 0u; r < each; r++) {
            total += fds_tile[r * FDS_D4 + lid];
            l_total += fds_red[r * FDS_D4 + lid];
        }
        fds_out[((p.query0 + wg.y) * p.num_heads + wg.x) * FDS_D4 + lid] = total / l_total;
    }
}
