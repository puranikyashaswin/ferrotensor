// ============================================================================
// SELECTED-KEY ATTENTION OVER A PAGED CACHE (ONE QUERY ROW, HEAD_DIM <= 256)
// ============================================================================
// Attends one query row [heads, head_dim] against `keys` logical positions
// listed in `ps_idx`, mapped to physical pages through `ps_pages[pos >> 7]`
// in a [pool_pages, kv_heads, 128, head_dim] f16 or f32 cache. Entries whose
// logical page index is >= `num_pages` or whose physical page id is >=
// `pool_pages` are masked out without reading out of bounds.

const PS_THREADS: u32 = 128u;
const PS_CHUNK: u32 = 128u;
const PS_MAX_D4: u32 = 64u;
const PS_MAX_G: u32 = 8u;
const PS_NEG_MAX: f32 = -3.4028234e38;

@group(0) @binding(0) var<uniform> ps_params: array<vec4<u32>, 3>;
%PS_KV%
@group(0) @binding(3) var<storage, read> ps_q: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> ps_idx: array<u32>;
@group(0) @binding(5) var<storage, read> ps_pages: array<u32>;
@group(0) @binding(6) var<storage, read_write> ps_o: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> ps_opart: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> ps_ml: array<vec2<f32>>;

var<workgroup> ps_qs: array<vec4<f32>, 512>;
var<workgroup> ps_sc: array<f32, 1024>;
var<workgroup> ps_m: array<f32, 8>;
var<workgroup> ps_l: array<f32, 8>;
var<workgroup> ps_ok: array<u32, 128>;
var<workgroup> ps_any: u32;

// True for any non-zero or NaN denominator, false only for exact +/-0.0 written
// by chunks with zero valid keys.
fn ps_chunk_valid(l: f32) -> bool {
    return (bitcast<u32>(l) & 0x7fffffffu) != 0u;
}

@compute @workgroup_size(128, 1, 1)
fn paged_selected_decode(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let heads = ps_params[0].x;
    let kv_heads = ps_params[0].y;
    let d4 = ps_params[0].z;
    let g_n = ps_params[0].w;
    let parts = ps_params[1].x;
    let keys = ps_params[1].y;
    let chunk = ps_params[1].z;
    let chunks = ps_params[1].w;
    let scale = bitcast<f32>(ps_params[2].x);
    let num_pages = ps_params[2].y;
    let pool_pages = ps_params[2].z;

    let kv = wg.y / parts;
    let part = wg.y % parts;
    let chunk_start = wg.x * chunk;
    let chunk_len = min(chunk, keys - chunk_start);
    let q_row0 = kv * (heads / kv_heads) + part * g_n;

    for (var i = lid; i < g_n * d4; i += PS_THREADS) {
        let g = i / d4;
        let c = i % d4;
        ps_qs[g * PS_MAX_D4 + c] = ps_q[(q_row0 + g) * d4 + c] * scale;
    }
    workgroupBarrier();

    if (lid < chunk_len) {
        let pos = ps_idx[chunk_start + lid];
        let page_idx = pos >> 7u;
        var valid = page_idx < num_pages;
        var page = 0u;
        if (valid) {
            page = ps_pages[page_idx];
            valid = page < pool_pages;
        }
        ps_ok[lid] = select(0u, 1u, valid);
        if (valid) {
            var dots: array<f32, 8>;
            for (var g = 0u; g < PS_MAX_G; g++) {
                dots[g] = 0.0;
            }
            let slot = pos & 127u;
            let base = ((page * kv_heads + kv) * 128u + slot) * d4;
            for (var c = 0u; c < d4; c++) {
                let kk = ps_load_k(base + c);
                for (var g = 0u; g < g_n; g++) {
                    dots[g] += dot(ps_qs[g * PS_MAX_D4 + c], kk);
                }
            }
            for (var g = 0u; g < g_n; g++) {
                ps_sc[g * PS_CHUNK + lid] = dots[g];
            }
        }
    }
    workgroupBarrier();

    if (lid < g_n) {
        var found = false;
        var m = PS_NEG_MAX;
        for (var j = 0u; j < chunk_len; j++) {
            if (ps_ok[j] != 0u) {
                let s = ps_sc[lid * PS_CHUNK + j];
                if (!found) {
                    m = s;
                    found = true;
                } else {
                    m = max(m, s);
                }
            }
        }
        ps_m[lid] = m;
        if (lid == 0u) {
            ps_any = select(0u, 1u, found);
        }
    }
    workgroupBarrier();

    for (var i = lid; i < g_n * chunk_len; i += PS_THREADS) {
        let g = i / chunk_len;
        let j = i % chunk_len;
        if (ps_ok[j] != 0u) {
            let s = ps_sc[g * PS_CHUNK + j];
            ps_sc[g * PS_CHUNK + j] = select(exp(s - ps_m[g]), 0.0, bitcast<u32>(s) == 0xff800000u);
        } else {
            ps_sc[g * PS_CHUNK + j] = 0.0;
        }
    }
    workgroupBarrier();

    if (lid < g_n) {
        var total = 0.0;
        for (var j = 0u; j < chunk_len; j++) {
            total += ps_sc[lid * PS_CHUNK + j];
        }
        ps_l[lid] = total;
    }
    workgroupBarrier();

    if (lid < d4) {
        var acc: array<vec4<f32>, 8>;
        for (var g = 0u; g < PS_MAX_G; g++) {
            acc[g] = vec4<f32>(0.0);
        }
        for (var j = 0u; j < chunk_len; j++) {
            if (ps_ok[j] != 0u) {
                let pos = ps_idx[chunk_start + j];
                let page = ps_pages[pos >> 7u];
                let slot = pos & 127u;
                let vv = ps_load_v(((page * kv_heads + kv) * 128u + slot) * d4 + lid);
                for (var g = 0u; g < g_n; g++) {
                    acc[g] += ps_sc[g * PS_CHUNK + j] * vv;
                }
            }
        }
        for (var g = 0u; g < g_n; g++) {
            let bh = q_row0 + g;
            if (chunks == 1u) {
                ps_o[bh * d4 + lid] = select(vec4<f32>(0.0), acc[g] / ps_l[g], ps_any != 0u);
            } else {
                ps_opart[(bh * chunks + wg.x) * d4 + lid] = acc[g];
            }
        }
    }
    if (chunks > 1u && lid < g_n) {
        ps_ml[(q_row0 + lid) * chunks + wg.x] = select(
            vec2<f32>(PS_NEG_MAX, 0.0),
            vec2<f32>(ps_m[lid], ps_l[lid]),
            ps_any != 0u,
        );
    }
}

@compute @workgroup_size(64, 1, 1)
fn paged_selected_reduce(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let d4 = ps_params[0].z;
    let chunks = ps_params[1].w;
    if (lid >= d4) { return; }
    let bh = wg.x;
    var found = false;
    var seen_neg_inf = false;
    var m = PS_NEG_MAX;
    for (var c = 0u; c < chunks; c++) {
        let ml = ps_ml[bh * chunks + c];
        if (ps_chunk_valid(ml.y)) {
            if (!found) {
                m = ml.x;
                found = true;
            } else {
                m = max(m, ml.x);
            }
        } else if (bitcast<u32>(ml.x) == 0xff800000u) {
            seen_neg_inf = true;
        }
    }
    var l_sum = 0.0;
    var o = vec4<f32>(0.0);
    if (found) {
        for (var c = 0u; c < chunks; c++) {
            let ml = ps_ml[bh * chunks + c];
            if (ps_chunk_valid(ml.y)) {
                let w = exp(ml.x - m);
                l_sum = fma(ml.y, w, l_sum);
                o += ps_opart[(bh * chunks + c) * d4 + lid] * w;
            }
        }
    }
    let nan_bits = 0x7fc00000u | (ps_params[1].w & 0u);
    let fallback = bitcast<vec4<f32>>(select(vec4<u32>(0u), vec4<u32>(nan_bits), vec4<bool>(seen_neg_inf)));
    ps_o[bh * d4 + lid] = select(fallback, o / l_sum, found);
}
