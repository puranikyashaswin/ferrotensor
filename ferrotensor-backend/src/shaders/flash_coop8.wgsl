// ============================================================================
// FLASH ATTENTION ON 8x8 COOPERATIVE MATRICES (forward, dQ, dK/dV)
// ============================================================================
// The Metal variant of flash_coop.wgsl, for Apple GPUs whose hardware fragment
// is 8x8 (f16 inputs, f32 accumulators, 32-wide simdgroups). head_dim 64, f32
// buffers, causal or full attention without mask, dropout or window; the host
// routes only those calls here (engine/flash_coop.rs). The 16x16 file is not
// changed by this one; the two differ in the fragment size and in the tiles.
//
// A workgroup is 4 simdgroups of 32 threads and covers FC_BR = 32 rows (query
// rows in fwd and dq, key rows in dk_dv); K/V (or Q/dO) tiles also have 32
// rows, so a score tile is 32 x 32. Simdgroup w = 2 * rb + wh owns the 16 rows
// of row block rb as two 8-row fragment blocks, and a half of every product
// (wh): two of the four 8-column blocks of a 32-column score product, four of
// the eight 8-column blocks of a 64-column product. Tiles are f16 in workgroup
// memory with a row stride of 72 halfs, the f32 exchange tile (`fc_ss`) has 68
// floats per row, because the scalar phases (softmax, dS) need element access.
// Those phases give FC_LPR = 4 lanes to each row: lane q of a row owns the
// columns 4 * e + q. The whole file needs 23,552 bytes of workgroup memory, so
// it fits the 32,768 bytes of an Apple GPU.
//
// RoPE, the f16 rounding with its overflow counter, the saved log-sum-exp and
// the poisoned first output element work as in flash_coop.wgsl.
//
// Every barrier and cooperative-matrix op sits in uniform control flow: loop
// bounds are `let`s of workgroup ids and parameters or constants, and the
// lane-dependent `if`s guard only scalar code. Every workgroup array is a
// multiple of 16 bytes.

enable f16;
enable wgpu_cooperative_matrix;

const FC_SH: u32 = 72u;          // f16 tile row stride in halfs
const FC_SF: u32 = 68u;          // f32 tile row stride in floats
const FC_F16_MAX: f32 = 65504.0;
const FC_NONE: f32 = -3.0e38;    // a score that is masked out
const FC_NONE_LIMIT: f32 = -1.0e37;

// Rows per workgroup and how the 4 subgroups cover them.
const FC_BR: u32 = 32u;
const FC_LPR: u32 = 4u;            // lanes per row in the scalar phases
const FC_NS: u32 = 8u;             // score columns per lane (32 / FC_LPR)
const FC_NC: u32 = 16u;            // output columns per lane (64 / FC_LPR)
const FC_DE: u32 = 4u;             // vec4s of a row per lane (Delta)
const FC_QE: u32 = 2u;             // staging items per thread for a tile of 32 rows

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
    mask_stride_b: u32,
    mask_stride_h: u32,
    mask_stride_q: u32,
    mask_stride_k: u32,
    window: u32,
    seed_hi: u32,
    write_stats: u32,
    rope: u32,           // bit 0: rotate Q and K from fc_rot_tab
};

struct FlashBwdParams {
    batch_size: u32,
    num_heads: u32,
    seq_q: u32,
    seq_k: u32,
    head_dim: u32,
    num_kv_heads: u32,
    scale: f32,
    dropout_prob: f32,
    seed: u32,
    causal: u32,
    has_mask: u32,
    causal_offset: u32,
    mask_stride_b: u32,
    mask_stride_h: u32,
    mask_stride_q: u32,
    mask_stride_k: u32,
    window: u32,
    seed_hi: u32,
    lse_saved: u32,      // bit 0: the LSE is saved; bit 1: RoPE as in the forward
    dkv_direct: u32,
};

// Bindings (each entry point binds only what it reads; numbers match the
// scalar kernels where they share a name).
@group(0) @binding(0) var<storage, read> fc_q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> fc_k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fc_v: array<vec4<f32>>;
// fwd: the output (f32 scalars); dq: the saved forward output (vec4s).
@group(0) @binding(3) var<storage, read_write> fc_out: array<f32>;
@group(0) @binding(4) var<uniform> fc_fp: FlashV2Params;
@group(0) @binding(6) var<storage, read_write> fc_stats: array<f32>;
@group(0) @binding(7) var<storage, read_write> fc_overflows: array<atomic<u32>>;

@group(0) @binding(13) var<storage, read> fc_o4: array<vec4<f32>>;
@group(0) @binding(14) var<storage, read> fc_do: array<vec4<f32>>;
@group(0) @binding(15) var<storage, read_write> fc_dq: array<f32>;
@group(0) @binding(16) var<storage, read_write> fc_dk: array<f32>;
@group(0) @binding(17) var<storage, read_write> fc_dv: array<f32>;
@group(0) @binding(8) var<uniform> fc_bp: FlashBwdParams;
// Per (batch, head, query) row: [Delta, LSE].
@group(0) @binding(10) var<storage, read_write> fc_stats2: array<vec2<f32>>;
@group(0) @binding(11) var<storage, read_write> fc_overflows2: array<atomic<u32>>;
// RoPE: per position, 8 vec4s of cosines then 8 vec4s of sines for the 32
// frequencies (dims d and d + 32 form a pair). A 16-byte dummy when RoPE is off.
@group(0) @binding(18) var<storage, read> fc_rot_tab: array<vec4<f32>>;

// Three f16 tiles of 32 rows (Q-side, K or K/V, V or dO), one f32 tile (32 x
// 68), the lane exchange, the zero source for fresh accumulators, and per-row
// LSE and Delta.
var<workgroup> fc_ta: array<f16, 2304>;
var<workgroup> fc_tb: array<f16, 2304>;
var<workgroup> fc_tc: array<f16, 2304>;
var<workgroup> fc_ss: array<f32, 2176>;
var<workgroup> fc_pm: array<f32, 128>;
var<workgroup> fc_zs: array<f32, 64>;
var<workgroup> fc_sl: array<f32, 32>;
var<workgroup> fc_sd: array<f32, 32>;

fn fc_bad(v: vec4<f32>) -> bool {
    return any(!(abs(v) <= vec4<f32>(FC_F16_MAX)));
}

fn fc_half(v: vec4<f32>) -> vec4<f16> {
    return vec4<f16>(clamp(v, vec4<f32>(-FC_F16_MAX), vec4<f32>(FC_F16_MAX)));
}

struct FcPair {
    a: vec4<f32>,
    b: vec4<f32>,
}

// Rotates dims 4 * c4 .. +3 (`va`) and their partners 32 further on (`vb`) of
// the row at table position `pos`, as rotate-half RoPE does.
fn fc_rot(pos: u32, c4: u32, va: vec4<f32>, vb: vec4<f32>) -> FcPair {
    let cs = fc_rot_tab[pos * 16u + c4];
    let sn = fc_rot_tab[pos * 16u + 8u + c4];
    return FcPair(va * cs - vb * sn, va * sn + vb * cs);
}

// The transposed rotation of the pair (g1 at dim d, g2 at dim d + 32), d < 32.
fn fc_inv_rot(pos: u32, d: u32, g1: f32, g2: f32) -> vec2<f32> {
    let cs = fc_rot_tab[pos * 16u + d / 4u][d % 4u];
    let sn = fc_rot_tab[pos * 16u + 8u + d / 4u][d % 4u];
    return vec2<f32>(g1 * cs + g2 * sn, g2 * cs - g1 * sn);
}

// ---------------------------------------------------------------------------
// Forward. Dispatch: (1, ceil(seq_q / 32), batch * num_heads).
// Per (query block, head) the K/V blocks stream through ta..tc as
//   ta: Q, then P    tb: K    tc: V
// with the online softmax in f32 registers and O kept in f32 registers (a
// fragment cannot be scaled per row, so O = O * corr + PV is done on lanes).
// ---------------------------------------------------------------------------
@compute @workgroup_size(128)
fn flash_coop_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let p = fc_fp;
    let n_qb = (p.seq_q + FC_BR - 1u) / FC_BR;
    let qb = n_qb - 1u - wg.y; // the longest causal blocks start first
    let b = wg.z / p.num_heads;
    let h = wg.z % p.num_heads;
    let kvh = h / (p.num_heads / p.num_kv_heads);
    let warp = li / 32u;
    let rb = warp / 2u;              // the 16-row block this subgroup's fragments cover
    let wh = warp % 2u;              // its half of every product
    let rl = li / FC_LPR;            // this lane's row of the block
    let q = li % FC_LPR;             // its lane within the row
    let gb = li - q;                 // first lane of the row
    let i = qb * FC_BR + rl;         // its query
    let scale = p.scale;
    let rope = (p.rope & 1u) != 0u;

    if (li < 64u) { fc_zs[li] = 0.0; }
    var overflow = false;
    for (var e = 0u; e < FC_QE; e++) {
        let idx = li + e * 128u;
        let r = idx / 8u;
        let c4 = idx % 8u;
        let row = qb * FC_BR + r;
        var lo = vec4<f32>(0.0);
        var hi = vec4<f32>(0.0);
        if (row < p.seq_q) {
            let base = ((b * p.seq_q + row) * p.num_heads + h) * 16u + c4;
            lo = fc_q[base];
            hi = fc_q[base + 8u];
            if (rope) {
                let rp = fc_rot(row, c4, lo, hi);
                lo = rp.a;
                hi = rp.b;
            }
        }
        if (fc_bad(lo) || fc_bad(hi)) { overflow = true; }
        let hl = fc_half(lo);
        let hh = fc_half(hi);
        let o = r * FC_SH + c4 * 4u;
        fc_ta[o] = hl.x; fc_ta[o + 1u] = hl.y; fc_ta[o + 2u] = hl.z; fc_ta[o + 3u] = hl.w;
        fc_ta[o + 32u] = hh.x; fc_ta[o + 33u] = hh.y; fc_ta[o + 34u] = hh.z; fc_ta[o + 35u] = hh.w;
    }
    workgroupBarrier();
    let fq0_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 0u], FC_SH);
    let fq0_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 8u], FC_SH);
    let fq0_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 16u], FC_SH);
    let fq0_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 24u], FC_SH);
    let fq0_4 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 32u], FC_SH);
    let fq0_5 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 40u], FC_SH);
    let fq0_6 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 48u], FC_SH);
    let fq0_7 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 56u], FC_SH);
    let fq1_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 0u], FC_SH);
    let fq1_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 8u], FC_SH);
    let fq1_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 16u], FC_SH);
    let fq1_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 24u], FC_SH);
    let fq1_4 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 32u], FC_SH);
    let fq1_5 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 40u], FC_SH);
    let fq1_6 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 48u], FC_SH);
    let fq1_7 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 56u], FC_SH);
    workgroupBarrier();

    var m_run = FC_NONE;
    var l_run = 0.0;
    var o_acc: array<f32, 16>;

    let n_kv_all = (p.seq_k + 31u) / 32u;
    let n_kv_causal = min(n_kv_all, (qb * FC_BR + FC_BR - 1u + p.causal_offset) / 32u + 1u);
    let n_kv = select(n_kv_all, n_kv_causal, p.causal == 1u);
    for (var t = 0u; t < n_kv; t++) {
        let k0 = t * 32u;
        for (var e = 0u; e < FC_QE; e++) {
            let idx = li + e * 128u;
            let r = idx / 8u;
            let c4 = idx % 8u;
            let row = k0 + r;
            var k_lo = vec4<f32>(0.0);
            var k_hi = vec4<f32>(0.0);
            var v_lo = vec4<f32>(0.0);
            var v_hi = vec4<f32>(0.0);
            if (row < p.seq_k) {
                let base = ((b * p.seq_k + row) * p.num_kv_heads + kvh) * 16u + c4;
                k_lo = fc_k[base];
                k_hi = fc_k[base + 8u];
                v_lo = fc_v[base];
                v_hi = fc_v[base + 8u];
                if (rope) {
                    let rp = fc_rot(row, c4, k_lo, k_hi);
                    k_lo = rp.a;
                    k_hi = rp.b;
                }
            }
            if (fc_bad(k_lo) || fc_bad(k_hi) || fc_bad(v_lo) || fc_bad(v_hi)) { overflow = true; }
            let kl = fc_half(k_lo);
            let kh = fc_half(k_hi);
            let vl = fc_half(v_lo);
            let vh = fc_half(v_hi);
            let o = r * FC_SH + c4 * 4u;
            fc_tb[o] = kl.x; fc_tb[o + 1u] = kl.y; fc_tb[o + 2u] = kl.z; fc_tb[o + 3u] = kl.w;
            fc_tb[o + 32u] = kh.x; fc_tb[o + 33u] = kh.y; fc_tb[o + 34u] = kh.z; fc_tb[o + 35u] = kh.w;
            fc_tc[o] = vl.x; fc_tc[o + 1u] = vl.y; fc_tc[o + 2u] = vl.z; fc_tc[o + 3u] = vl.w;
            fc_tc[o + 32u] = vh.x; fc_tc[o + 33u] = vh.y; fc_tc[o + 34u] = vh.z; fc_tc[o + 35u] = vh.w;
        }
        workgroupBarrier();
        // S = Q K^T: this subgroup's two 8-column blocks of its 16 rows.
        for (var jj = 0u; jj < 2u; jj++) {
            let j8 = wh * 2u + jj;
            var s0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            var s1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 0u], FC_SH);
                s0 = coopMultiplyAdd(fq0_0, fb, s0);
                s1 = coopMultiplyAdd(fq1_0, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 8u], FC_SH);
                s0 = coopMultiplyAdd(fq0_1, fb, s0);
                s1 = coopMultiplyAdd(fq1_1, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 16u], FC_SH);
                s0 = coopMultiplyAdd(fq0_2, fb, s0);
                s1 = coopMultiplyAdd(fq1_2, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 24u], FC_SH);
                s0 = coopMultiplyAdd(fq0_3, fb, s0);
                s1 = coopMultiplyAdd(fq1_3, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 32u], FC_SH);
                s0 = coopMultiplyAdd(fq0_4, fb, s0);
                s1 = coopMultiplyAdd(fq1_4, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 40u], FC_SH);
                s0 = coopMultiplyAdd(fq0_5, fb, s0);
                s1 = coopMultiplyAdd(fq1_5, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 48u], FC_SH);
                s0 = coopMultiplyAdd(fq0_6, fb, s0);
                s1 = coopMultiplyAdd(fq1_6, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 56u], FC_SH);
                s0 = coopMultiplyAdd(fq0_7, fb, s0);
                s1 = coopMultiplyAdd(fq1_7, fb, s1);
            }
            coopStoreT(s0, &fc_ss[(rb * 16u) * FC_SF + j8 * 8u], FC_SF);
            coopStoreT(s1, &fc_ss[(rb * 16u + 8u) * FC_SF + j8 * 8u], FC_SF);
        }
        workgroupBarrier();
        // Online softmax over this lane's columns of its row.
        var x: array<f32, 8>;
        var mx = FC_NONE;
        for (var e = 0u; e < FC_NS; e++) {
            let c = FC_LPR * e + q;
            var xv = fc_ss[rl * FC_SF + c] * scale;
            let kc = k0 + c;
            if (kc >= p.seq_k || (p.causal == 1u && kc > i + p.causal_offset)) { xv = FC_NONE; }
            x[e] = xv;
            mx = max(mx, xv);
        }
        fc_pm[li] = mx;
        workgroupBarrier();
        for (var k = 0u; k < FC_LPR; k++) { mx = max(mx, fc_pm[gb + k]); }
        let m_new = max(m_run, mx);
        let live = m_new > FC_NONE_LIMIT;
        let corr = select(1.0, exp(m_run - m_new), live);
        var psum = 0.0;
        for (var e = 0u; e < FC_NS; e++) {
            let pe = select(0.0, exp(x[e] - m_new), live);
            psum += pe;
            fc_ta[rl * FC_SH + FC_LPR * e + q] = f16(pe);
        }
        l_run = l_run * corr + psum;
        m_run = m_new;
        workgroupBarrier();
        // PV
        let fp0_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 0u], FC_SH);
        let fp0_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 8u], FC_SH);
        let fp0_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 16u], FC_SH);
        let fp0_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 24u], FC_SH);
        let fp1_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 0u], FC_SH);
        let fp1_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 8u], FC_SH);
        let fp1_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 16u], FC_SH);
        let fp1_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 24u], FC_SH);
        for (var nn = 0u; nn < 4u; nn++) {
            let n8 = wh * 4u + nn;
            var pv0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            var pv1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            {
                let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[0u * FC_SH + n8 * 8u], FC_SH);
                pv0 = coopMultiplyAdd(fp0_0, fb, pv0);
                pv1 = coopMultiplyAdd(fp1_0, fb, pv1);
            }
            {
                let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[8u * FC_SH + n8 * 8u], FC_SH);
                pv0 = coopMultiplyAdd(fp0_1, fb, pv0);
                pv1 = coopMultiplyAdd(fp1_1, fb, pv1);
            }
            {
                let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[16u * FC_SH + n8 * 8u], FC_SH);
                pv0 = coopMultiplyAdd(fp0_2, fb, pv0);
                pv1 = coopMultiplyAdd(fp1_2, fb, pv1);
            }
            {
                let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[24u * FC_SH + n8 * 8u], FC_SH);
                pv0 = coopMultiplyAdd(fp0_3, fb, pv0);
                pv1 = coopMultiplyAdd(fp1_3, fb, pv1);
            }
            coopStoreT(pv0, &fc_ss[(rb * 16u) * FC_SF + n8 * 8u], FC_SF);
            coopStoreT(pv1, &fc_ss[(rb * 16u + 8u) * FC_SF + n8 * 8u], FC_SF);
        }
        workgroupBarrier();
        for (var e = 0u; e < FC_NC; e++) {
            o_acc[e] = o_acc[e] * corr + fc_ss[rl * FC_SF + FC_LPR * e + q];
        }
        workgroupBarrier();
    }

    // The lanes of a row each summed a share of its columns.
    fc_pm[li] = l_run;
    workgroupBarrier();
    var l = 0.0;
    for (var k = 0u; k < FC_LPR; k++) { l += fc_pm[gb + k]; }
    if (i < p.seq_q) {
        let ob = ((b * p.seq_q + i) * p.num_heads + h) * 64u;
        for (var e = 0u; e < FC_NC; e++) {
            fc_out[ob + FC_LPR * e + q] = select(0.0, o_acc[e] / l, l > 0.0);
        }
        if (p.write_stats == 1u && q == 0u) {
            // A row that saw no visible key keeps 3.0e38, which makes its P zero in backward.
            fc_stats[2u * ((b * p.num_heads + h) * p.seq_q + i) + 1u] = select(3.0e38, m_run + log(l), l > 0.0);
        }
    }
    // After the writes above, so the poison is the last write to that element.
    storageBarrier();
    if (overflow) {
        atomicAdd(&fc_overflows[0], 1u);
        fc_out[((b * p.seq_q + qb * FC_BR) * p.num_heads + h) * 64u] = bitcast<f32>(0x7fc00000u);
    }
}

// ---------------------------------------------------------------------------
// Backward, dQ. Dispatch: (1, ceil(seq_q / 32), batch * num_heads).
//   ta: Q, then dS    tb: dO, then K    tc: V
// Writes Delta = dO . O (f32, from the saved O) into stats .x, reads the
// forward pass's LSE from stats .y. dS carries the softmax scale. With RoPE
// the dQ written is the gradient of the un-rotated Q.
// ---------------------------------------------------------------------------
@compute @workgroup_size(128)
fn flash_coop_bwd_dq(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let p = fc_bp;
    let n_qb = (p.seq_q + FC_BR - 1u) / FC_BR;
    let qb = n_qb - 1u - wg.y;
    let b = wg.z / p.num_heads;
    let h = wg.z % p.num_heads;
    let kvh = h / (p.num_heads / p.num_kv_heads);
    let warp = li / 32u;
    let rb = warp / 2u;
    let wh = warp % 2u;
    let rl = li / FC_LPR;
    let q = li % FC_LPR;
    let gb = li - q;
    let i = qb * FC_BR + rl;
    let scale = p.scale;
    let rope = (p.lse_saved & 2u) != 0u;
    let row_id = (b * p.num_heads + h) * p.seq_q + i;
    let cq = wh * 32u;         // the columns of this subgroup's dQ accumulators

    if (li < 64u) { fc_zs[li] = 0.0; }
    var overflow = false;
    // Delta from the unrounded O and dO; the lanes of a row split its 16 vec4s.
    var dsum = 0.0;
    if (i < p.seq_q) {
        let ob4 = ((b * p.seq_q + i) * p.num_heads + h) * 16u;
        for (var e = 0u; e < FC_DE; e++) {
            let c4 = q * FC_DE + e;
            dsum += dot(fc_o4[ob4 + c4], fc_do[ob4 + c4]);
        }
    }
    fc_pm[li] = dsum;
    workgroupBarrier();
    var delta = 0.0;
    for (var k = 0u; k < FC_LPR; k++) { delta += fc_pm[gb + k]; }
    if (q == 0u) {
        var lse = 3.0e38;
        var del = 0.0;
        if (i < p.seq_q) {
            lse = fc_stats2[row_id].y;
            del = delta;
            fc_stats2[row_id].x = delta;
        }
        fc_sl[rl] = lse;
        fc_sd[rl] = del;
    }
    for (var e = 0u; e < FC_QE; e++) {
        let idx = li + e * 128u;
        let r = idx / 8u;
        let c4 = idx % 8u;
        let row = qb * FC_BR + r;
        var q_lo = vec4<f32>(0.0);
        var q_hi = vec4<f32>(0.0);
        var g_lo = vec4<f32>(0.0);
        var g_hi = vec4<f32>(0.0);
        if (row < p.seq_q) {
            let base = ((b * p.seq_q + row) * p.num_heads + h) * 16u + c4;
            q_lo = fc_q[base];
            q_hi = fc_q[base + 8u];
            g_lo = fc_do[base];
            g_hi = fc_do[base + 8u];
            if (rope) {
                let rp = fc_rot(row, c4, q_lo, q_hi);
                q_lo = rp.a;
                q_hi = rp.b;
            }
        }
        if (fc_bad(q_lo) || fc_bad(q_hi) || fc_bad(g_lo) || fc_bad(g_hi)) { overflow = true; }
        let ql = fc_half(q_lo);
        let qh = fc_half(q_hi);
        let gl = fc_half(g_lo);
        let gh = fc_half(g_hi);
        let o = r * FC_SH + c4 * 4u;
        fc_ta[o] = ql.x; fc_ta[o + 1u] = ql.y; fc_ta[o + 2u] = ql.z; fc_ta[o + 3u] = ql.w;
        fc_ta[o + 32u] = qh.x; fc_ta[o + 33u] = qh.y; fc_ta[o + 34u] = qh.z; fc_ta[o + 35u] = qh.w;
        fc_tb[o] = gl.x; fc_tb[o + 1u] = gl.y; fc_tb[o + 2u] = gl.z; fc_tb[o + 3u] = gl.w;
        fc_tb[o + 32u] = gh.x; fc_tb[o + 33u] = gh.y; fc_tb[o + 34u] = gh.z; fc_tb[o + 35u] = gh.w;
    }
    workgroupBarrier();
    let fq0_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 0u], FC_SH);
    let fq0_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 8u], FC_SH);
    let fq0_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 16u], FC_SH);
    let fq0_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 24u], FC_SH);
    let fq0_4 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 32u], FC_SH);
    let fq0_5 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 40u], FC_SH);
    let fq0_6 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 48u], FC_SH);
    let fq0_7 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 56u], FC_SH);
    let fq1_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 0u], FC_SH);
    let fq1_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 8u], FC_SH);
    let fq1_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 16u], FC_SH);
    let fq1_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 24u], FC_SH);
    let fq1_4 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 32u], FC_SH);
    let fq1_5 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 40u], FC_SH);
    let fq1_6 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 48u], FC_SH);
    let fq1_7 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 56u], FC_SH);
    let fg0_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 0u], FC_SH);
    let fg0_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 8u], FC_SH);
    let fg0_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 16u], FC_SH);
    let fg0_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 24u], FC_SH);
    let fg0_4 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 32u], FC_SH);
    let fg0_5 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 40u], FC_SH);
    let fg0_6 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 48u], FC_SH);
    let fg0_7 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 56u], FC_SH);
    let fg1_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 0u], FC_SH);
    let fg1_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 8u], FC_SH);
    let fg1_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 16u], FC_SH);
    let fg1_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 24u], FC_SH);
    let fg1_4 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 32u], FC_SH);
    let fg1_5 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 40u], FC_SH);
    let fg1_6 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 48u], FC_SH);
    let fg1_7 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 56u], FC_SH);
    workgroupBarrier();

    var dq0_0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dq0_1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dq0_2 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dq0_3 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dq1_0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dq1_1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dq1_2 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dq1_3 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    let lse_r = fc_sl[rl];
    let del_r = fc_sd[rl];

    let n_kv_all = (p.seq_k + 31u) / 32u;
    let n_kv_causal = min(n_kv_all, (qb * FC_BR + FC_BR - 1u + p.causal_offset) / 32u + 1u);
    let n_kv = select(n_kv_all, n_kv_causal, p.causal == 1u);
    for (var t = 0u; t < n_kv; t++) {
        let k0 = t * 32u;
        for (var e = 0u; e < FC_QE; e++) {
            let idx = li + e * 128u;
            let r = idx / 8u;
            let c4 = idx % 8u;
            let row = k0 + r;
            var k_lo = vec4<f32>(0.0);
            var k_hi = vec4<f32>(0.0);
            var v_lo = vec4<f32>(0.0);
            var v_hi = vec4<f32>(0.0);
            if (row < p.seq_k) {
                let base = ((b * p.seq_k + row) * p.num_kv_heads + kvh) * 16u + c4;
                k_lo = fc_k[base];
                k_hi = fc_k[base + 8u];
                v_lo = fc_v[base];
                v_hi = fc_v[base + 8u];
                if (rope) {
                    let rp = fc_rot(row, c4, k_lo, k_hi);
                    k_lo = rp.a;
                    k_hi = rp.b;
                }
            }
            if (fc_bad(k_lo) || fc_bad(k_hi) || fc_bad(v_lo) || fc_bad(v_hi)) { overflow = true; }
            let kl = fc_half(k_lo);
            let kh = fc_half(k_hi);
            let vl = fc_half(v_lo);
            let vh = fc_half(v_hi);
            let o = r * FC_SH + c4 * 4u;
            fc_tb[o] = kl.x; fc_tb[o + 1u] = kl.y; fc_tb[o + 2u] = kl.z; fc_tb[o + 3u] = kl.w;
            fc_tb[o + 32u] = kh.x; fc_tb[o + 33u] = kh.y; fc_tb[o + 34u] = kh.z; fc_tb[o + 35u] = kh.w;
            fc_tc[o] = vl.x; fc_tc[o + 1u] = vl.y; fc_tc[o + 2u] = vl.z; fc_tc[o + 3u] = vl.w;
            fc_tc[o + 32u] = vh.x; fc_tc[o + 33u] = vh.y; fc_tc[o + 34u] = vh.z; fc_tc[o + 35u] = vh.w;
        }
        workgroupBarrier();
        // S = Q K^T
        for (var jj = 0u; jj < 2u; jj++) {
            let j8 = wh * 2u + jj;
            var s0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            var s1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 0u], FC_SH);
                s0 = coopMultiplyAdd(fq0_0, fb, s0);
                s1 = coopMultiplyAdd(fq1_0, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 8u], FC_SH);
                s0 = coopMultiplyAdd(fq0_1, fb, s0);
                s1 = coopMultiplyAdd(fq1_1, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 16u], FC_SH);
                s0 = coopMultiplyAdd(fq0_2, fb, s0);
                s1 = coopMultiplyAdd(fq1_2, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 24u], FC_SH);
                s0 = coopMultiplyAdd(fq0_3, fb, s0);
                s1 = coopMultiplyAdd(fq1_3, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 32u], FC_SH);
                s0 = coopMultiplyAdd(fq0_4, fb, s0);
                s1 = coopMultiplyAdd(fq1_4, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 40u], FC_SH);
                s0 = coopMultiplyAdd(fq0_5, fb, s0);
                s1 = coopMultiplyAdd(fq1_5, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 48u], FC_SH);
                s0 = coopMultiplyAdd(fq0_6, fb, s0);
                s1 = coopMultiplyAdd(fq1_6, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 56u], FC_SH);
                s0 = coopMultiplyAdd(fq0_7, fb, s0);
                s1 = coopMultiplyAdd(fq1_7, fb, s1);
            }
            coopStoreT(s0, &fc_ss[(rb * 16u) * FC_SF + j8 * 8u], FC_SF);
            coopStoreT(s1, &fc_ss[(rb * 16u + 8u) * FC_SF + j8 * 8u], FC_SF);
        }
        workgroupBarrier();
        var pr: array<f32, 8>;
        for (var e = 0u; e < FC_NS; e++) {
            let c = FC_LPR * e + q;
            let kc = k0 + c;
            var pe = exp(fc_ss[rl * FC_SF + c] * scale - lse_r);
            if (i >= p.seq_q || kc >= p.seq_k || (p.causal == 1u && kc > i + p.causal_offset)) { pe = 0.0; }
            pr[e] = pe;
        }
        workgroupBarrier();
        // dP = dO V^T
        for (var jj = 0u; jj < 2u; jj++) {
            let j8 = wh * 2u + jj;
            var s0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            var s1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 0u], FC_SH);
                s0 = coopMultiplyAdd(fg0_0, fb, s0);
                s1 = coopMultiplyAdd(fg1_0, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 8u], FC_SH);
                s0 = coopMultiplyAdd(fg0_1, fb, s0);
                s1 = coopMultiplyAdd(fg1_1, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 16u], FC_SH);
                s0 = coopMultiplyAdd(fg0_2, fb, s0);
                s1 = coopMultiplyAdd(fg1_2, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 24u], FC_SH);
                s0 = coopMultiplyAdd(fg0_3, fb, s0);
                s1 = coopMultiplyAdd(fg1_3, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 32u], FC_SH);
                s0 = coopMultiplyAdd(fg0_4, fb, s0);
                s1 = coopMultiplyAdd(fg1_4, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 40u], FC_SH);
                s0 = coopMultiplyAdd(fg0_5, fb, s0);
                s1 = coopMultiplyAdd(fg1_5, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 48u], FC_SH);
                s0 = coopMultiplyAdd(fg0_6, fb, s0);
                s1 = coopMultiplyAdd(fg1_6, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 56u], FC_SH);
                s0 = coopMultiplyAdd(fg0_7, fb, s0);
                s1 = coopMultiplyAdd(fg1_7, fb, s1);
            }
            coopStoreT(s0, &fc_ss[(rb * 16u) * FC_SF + j8 * 8u], FC_SF);
            coopStoreT(s1, &fc_ss[(rb * 16u + 8u) * FC_SF + j8 * 8u], FC_SF);
        }
        workgroupBarrier();
        // dS = P (dP - Delta) scale, as f16 for the dQ product.
        for (var e = 0u; e < FC_NS; e++) {
            let c = FC_LPR * e + q;
            let ds = pr[e] * (fc_ss[rl * FC_SF + c] - del_r) * scale;
            if (!(abs(ds) <= FC_F16_MAX)) { overflow = true; }
            fc_ta[rl * FC_SH + c] = f16(clamp(ds, -FC_F16_MAX, FC_F16_MAX));
        }
        workgroupBarrier();
        // dQ += dS K
        let fd0_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 0u], FC_SH);
        let fd0_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 8u], FC_SH);
        let fd0_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 16u], FC_SH);
        let fd0_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 24u], FC_SH);
        let fd1_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 0u], FC_SH);
        let fd1_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 8u], FC_SH);
        let fd1_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 16u], FC_SH);
        let fd1_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 24u], FC_SH);
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[0u * FC_SH + cq + 0u], FC_SH);
            dq0_0 = coopMultiplyAdd(fd0_0, fb, dq0_0);
            dq1_0 = coopMultiplyAdd(fd1_0, fb, dq1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[8u * FC_SH + cq + 0u], FC_SH);
            dq0_0 = coopMultiplyAdd(fd0_1, fb, dq0_0);
            dq1_0 = coopMultiplyAdd(fd1_1, fb, dq1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[16u * FC_SH + cq + 0u], FC_SH);
            dq0_0 = coopMultiplyAdd(fd0_2, fb, dq0_0);
            dq1_0 = coopMultiplyAdd(fd1_2, fb, dq1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[24u * FC_SH + cq + 0u], FC_SH);
            dq0_0 = coopMultiplyAdd(fd0_3, fb, dq0_0);
            dq1_0 = coopMultiplyAdd(fd1_3, fb, dq1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[0u * FC_SH + cq + 8u], FC_SH);
            dq0_1 = coopMultiplyAdd(fd0_0, fb, dq0_1);
            dq1_1 = coopMultiplyAdd(fd1_0, fb, dq1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[8u * FC_SH + cq + 8u], FC_SH);
            dq0_1 = coopMultiplyAdd(fd0_1, fb, dq0_1);
            dq1_1 = coopMultiplyAdd(fd1_1, fb, dq1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[16u * FC_SH + cq + 8u], FC_SH);
            dq0_1 = coopMultiplyAdd(fd0_2, fb, dq0_1);
            dq1_1 = coopMultiplyAdd(fd1_2, fb, dq1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[24u * FC_SH + cq + 8u], FC_SH);
            dq0_1 = coopMultiplyAdd(fd0_3, fb, dq0_1);
            dq1_1 = coopMultiplyAdd(fd1_3, fb, dq1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[0u * FC_SH + cq + 16u], FC_SH);
            dq0_2 = coopMultiplyAdd(fd0_0, fb, dq0_2);
            dq1_2 = coopMultiplyAdd(fd1_0, fb, dq1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[8u * FC_SH + cq + 16u], FC_SH);
            dq0_2 = coopMultiplyAdd(fd0_1, fb, dq0_2);
            dq1_2 = coopMultiplyAdd(fd1_1, fb, dq1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[16u * FC_SH + cq + 16u], FC_SH);
            dq0_2 = coopMultiplyAdd(fd0_2, fb, dq0_2);
            dq1_2 = coopMultiplyAdd(fd1_2, fb, dq1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[24u * FC_SH + cq + 16u], FC_SH);
            dq0_2 = coopMultiplyAdd(fd0_3, fb, dq0_2);
            dq1_2 = coopMultiplyAdd(fd1_3, fb, dq1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[0u * FC_SH + cq + 24u], FC_SH);
            dq0_3 = coopMultiplyAdd(fd0_0, fb, dq0_3);
            dq1_3 = coopMultiplyAdd(fd1_0, fb, dq1_3);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[8u * FC_SH + cq + 24u], FC_SH);
            dq0_3 = coopMultiplyAdd(fd0_1, fb, dq0_3);
            dq1_3 = coopMultiplyAdd(fd1_1, fb, dq1_3);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[16u * FC_SH + cq + 24u], FC_SH);
            dq0_3 = coopMultiplyAdd(fd0_2, fb, dq0_3);
            dq1_3 = coopMultiplyAdd(fd1_2, fb, dq1_3);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[24u * FC_SH + cq + 24u], FC_SH);
            dq0_3 = coopMultiplyAdd(fd0_3, fb, dq0_3);
            dq1_3 = coopMultiplyAdd(fd1_3, fb, dq1_3);
        }
        workgroupBarrier();
    }

    coopStoreT(dq0_0, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 0u], FC_SF);
    coopStoreT(dq0_1, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 8u], FC_SF);
    coopStoreT(dq0_2, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 16u], FC_SF);
    coopStoreT(dq0_3, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 24u], FC_SF);
    coopStoreT(dq1_0, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 0u], FC_SF);
    coopStoreT(dq1_1, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 8u], FC_SF);
    coopStoreT(dq1_2, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 16u], FC_SF);
    coopStoreT(dq1_3, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 24u], FC_SF);
    workgroupBarrier();
    if (i < p.seq_q) {
        let ob = ((b * p.seq_q + i) * p.num_heads + h) * 64u;
        if (rope) {
            // The pair (c, c + 32) sits in one lane, since 32 is a multiple of FC_LPR.
            for (var e = 0u; e < FC_NC / 2u; e++) {
                let c = FC_LPR * e + q;
                let g = fc_inv_rot(i, c, fc_ss[rl * FC_SF + c], fc_ss[rl * FC_SF + c + 32u]);
                fc_dq[ob + c] = g.x;
                fc_dq[ob + c + 32u] = g.y;
            }
        } else {
            for (var e = 0u; e < FC_NC; e++) {
                fc_dq[ob + FC_LPR * e + q] = fc_ss[rl * FC_SF + FC_LPR * e + q];
            }
        }
    }
    storageBarrier();
    if (overflow) {
        atomicAdd(&fc_overflows2[0], 1u);
        fc_dq[((b * p.seq_q + qb * FC_BR) * p.num_heads + h) * 64u] = bitcast<f32>(0x7fc00000u);
    }
}

// ---------------------------------------------------------------------------
// Backward, dK and dV. Dispatch: (1, ceil(seq_k / 32), batch * num_heads):
// one workgroup per (key block, query head), so a group of query heads that
// share a KV head runs in parallel. With dkv_direct (one query head per KV
// head) the result goes straight to dK/dV [batch, seq_k, kv heads, 64];
// otherwise to per-query-head partials [batch, seq_k, heads, 64] that
// flash_group_sum adds up. With RoPE the dK written is the gradient of the
// un-rotated K.
//   ta: K, then P^T, then dS^T    tb: V, then Q    tc: dO
// Row block rb holds key rows rb*16..rb*16+15 and the columns are queries.
// ---------------------------------------------------------------------------
@compute @workgroup_size(128)
fn flash_coop_bwd_dkdv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let p = fc_bp;
    let kb = wg.y; // the blocks with the most query tiles start first
    let b = wg.z / p.num_heads;
    let h = wg.z % p.num_heads;
    let kvh = h / (p.num_heads / p.num_kv_heads);
    let warp = li / 32u;
    let rb = warp / 2u;
    let wh = warp % 2u;
    let rl = li / FC_LPR;
    let q = li % FC_LPR;
    let k0 = kb * FC_BR;
    let kr = k0 + rl; // this lane's key
    let scale = p.scale;
    let rope = (p.lse_saved & 2u) != 0u;
    let cq = wh * 32u;

    if (li < 64u) { fc_zs[li] = 0.0; }
    var overflow = false;
    for (var e = 0u; e < FC_QE; e++) {
        let idx = li + e * 128u;
        let r = idx / 8u;
        let c4 = idx % 8u;
        let row = k0 + r;
        var k_lo = vec4<f32>(0.0);
        var k_hi = vec4<f32>(0.0);
        var v_lo = vec4<f32>(0.0);
        var v_hi = vec4<f32>(0.0);
        if (row < p.seq_k) {
            let base = ((b * p.seq_k + row) * p.num_kv_heads + kvh) * 16u + c4;
            k_lo = fc_k[base];
            k_hi = fc_k[base + 8u];
            v_lo = fc_v[base];
            v_hi = fc_v[base + 8u];
            if (rope) {
                let rp = fc_rot(row, c4, k_lo, k_hi);
                k_lo = rp.a;
                k_hi = rp.b;
            }
        }
        if (fc_bad(k_lo) || fc_bad(k_hi) || fc_bad(v_lo) || fc_bad(v_hi)) { overflow = true; }
        let kl = fc_half(k_lo);
        let kh = fc_half(k_hi);
        let vl = fc_half(v_lo);
        let vh = fc_half(v_hi);
        let o = r * FC_SH + c4 * 4u;
        fc_ta[o] = kl.x; fc_ta[o + 1u] = kl.y; fc_ta[o + 2u] = kl.z; fc_ta[o + 3u] = kl.w;
        fc_ta[o + 32u] = kh.x; fc_ta[o + 33u] = kh.y; fc_ta[o + 34u] = kh.z; fc_ta[o + 35u] = kh.w;
        fc_tb[o] = vl.x; fc_tb[o + 1u] = vl.y; fc_tb[o + 2u] = vl.z; fc_tb[o + 3u] = vl.w;
        fc_tb[o + 32u] = vh.x; fc_tb[o + 33u] = vh.y; fc_tb[o + 34u] = vh.z; fc_tb[o + 35u] = vh.w;
    }
    workgroupBarrier();
    let fk0_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 0u], FC_SH);
    let fk0_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 8u], FC_SH);
    let fk0_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 16u], FC_SH);
    let fk0_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 24u], FC_SH);
    let fk0_4 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 32u], FC_SH);
    let fk0_5 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 40u], FC_SH);
    let fk0_6 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 48u], FC_SH);
    let fk0_7 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 56u], FC_SH);
    let fk1_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 0u], FC_SH);
    let fk1_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 8u], FC_SH);
    let fk1_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 16u], FC_SH);
    let fk1_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 24u], FC_SH);
    let fk1_4 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 32u], FC_SH);
    let fk1_5 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 40u], FC_SH);
    let fk1_6 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 48u], FC_SH);
    let fk1_7 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 56u], FC_SH);
    let fv0_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 0u], FC_SH);
    let fv0_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 8u], FC_SH);
    let fv0_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 16u], FC_SH);
    let fv0_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 24u], FC_SH);
    let fv0_4 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 32u], FC_SH);
    let fv0_5 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 40u], FC_SH);
    let fv0_6 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 48u], FC_SH);
    let fv0_7 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 0u) * FC_SH + 56u], FC_SH);
    let fv1_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 0u], FC_SH);
    let fv1_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 8u], FC_SH);
    let fv1_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 16u], FC_SH);
    let fv1_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 24u], FC_SH);
    let fv1_4 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 32u], FC_SH);
    let fv1_5 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 40u], FC_SH);
    let fv1_6 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 48u], FC_SH);
    let fv1_7 = coopLoadT<coop_mat8x8<f16, A>>(&fc_tb[(rb * 16u + 8u) * FC_SH + 56u], FC_SH);
    workgroupBarrier();

    var dk0_0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dk0_1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dk0_2 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dk0_3 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dk1_0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dk1_1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dk1_2 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dk1_3 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dv0_0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dv0_1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dv0_2 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dv0_3 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dv1_0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dv1_1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dv1_2 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
    var dv1_3 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);

    // Query tiles that can see this key block: from the one holding the first query that sees its first key when causal.
    let n_qt = (p.seq_q + 31u) / 32u;
    let qt0 = select(0u, (k0 - min(k0, p.causal_offset)) / 32u, p.causal == 1u);
    for (var qt = qt0; qt < n_qt; qt++) {
        let q0 = qt * 32u;
        for (var e = 0u; e < FC_QE; e++) {
            let idx = li + e * 128u;
            let r = idx / 8u;
            let c4 = idx % 8u;
            let row = q0 + r;
            var q_lo = vec4<f32>(0.0);
            var q_hi = vec4<f32>(0.0);
            var g_lo = vec4<f32>(0.0);
            var g_hi = vec4<f32>(0.0);
            if (row < p.seq_q) {
                let base = ((b * p.seq_q + row) * p.num_heads + h) * 16u + c4;
                q_lo = fc_q[base];
                q_hi = fc_q[base + 8u];
                g_lo = fc_do[base];
                g_hi = fc_do[base + 8u];
                if (rope) {
                    let rp = fc_rot(row, c4, q_lo, q_hi);
                    q_lo = rp.a;
                    q_hi = rp.b;
                }
            }
            if (fc_bad(q_lo) || fc_bad(q_hi) || fc_bad(g_lo) || fc_bad(g_hi)) { overflow = true; }
            let ql = fc_half(q_lo);
            let qh = fc_half(q_hi);
            let gl = fc_half(g_lo);
            let gh = fc_half(g_hi);
            let o = r * FC_SH + c4 * 4u;
            fc_tb[o] = ql.x; fc_tb[o + 1u] = ql.y; fc_tb[o + 2u] = ql.z; fc_tb[o + 3u] = ql.w;
            fc_tb[o + 32u] = qh.x; fc_tb[o + 33u] = qh.y; fc_tb[o + 34u] = qh.z; fc_tb[o + 35u] = qh.w;
            fc_tc[o] = gl.x; fc_tc[o + 1u] = gl.y; fc_tc[o + 2u] = gl.z; fc_tc[o + 3u] = gl.w;
            fc_tc[o + 32u] = gh.x; fc_tc[o + 33u] = gh.y; fc_tc[o + 34u] = gh.z; fc_tc[o + 35u] = gh.w;
        }
        if (li < 32u) {
            // A row past the sequence gets LSE 3.0e38, so its P is 0.
            var lse = 3.0e38;
            var del = 0.0;
            if (q0 + li < p.seq_q) {
                let st = fc_stats2[(b * p.num_heads + h) * p.seq_q + q0 + li];
                del = st.x;
                lse = st.y;
            }
            fc_sl[li] = lse;
            fc_sd[li] = del;
        }
        workgroupBarrier();
        // S^T = K Q^T (keys x queries)
        for (var jj = 0u; jj < 2u; jj++) {
            let j8 = wh * 2u + jj;
            var s0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            var s1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 0u], FC_SH);
                s0 = coopMultiplyAdd(fk0_0, fb, s0);
                s1 = coopMultiplyAdd(fk1_0, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 8u], FC_SH);
                s0 = coopMultiplyAdd(fk0_1, fb, s0);
                s1 = coopMultiplyAdd(fk1_1, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 16u], FC_SH);
                s0 = coopMultiplyAdd(fk0_2, fb, s0);
                s1 = coopMultiplyAdd(fk1_2, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 24u], FC_SH);
                s0 = coopMultiplyAdd(fk0_3, fb, s0);
                s1 = coopMultiplyAdd(fk1_3, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 32u], FC_SH);
                s0 = coopMultiplyAdd(fk0_4, fb, s0);
                s1 = coopMultiplyAdd(fk1_4, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 40u], FC_SH);
                s0 = coopMultiplyAdd(fk0_5, fb, s0);
                s1 = coopMultiplyAdd(fk1_5, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 48u], FC_SH);
                s0 = coopMultiplyAdd(fk0_6, fb, s0);
                s1 = coopMultiplyAdd(fk1_6, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tb[(j8 * 8u) * FC_SH + 56u], FC_SH);
                s0 = coopMultiplyAdd(fk0_7, fb, s0);
                s1 = coopMultiplyAdd(fk1_7, fb, s1);
            }
            coopStoreT(s0, &fc_ss[(rb * 16u) * FC_SF + j8 * 8u], FC_SF);
            coopStoreT(s1, &fc_ss[(rb * 16u + 8u) * FC_SF + j8 * 8u], FC_SF);
        }
        workgroupBarrier();
        var pr: array<f32, 8>;
        for (var e = 0u; e < FC_NS; e++) {
            let c = FC_LPR * e + q;
            let qc = q0 + c;
            var pe = exp(fc_ss[rl * FC_SF + c] * scale - fc_sl[c]);
            if (qc >= p.seq_q || kr >= p.seq_k || (p.causal == 1u && kr > qc + p.causal_offset)) { pe = 0.0; }
            pr[e] = pe;
            fc_ta[rl * FC_SH + c] = f16(pe);
        }
        workgroupBarrier();
        // dV += P^T dO
        let fp0_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 0u], FC_SH);
        let fp0_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 8u], FC_SH);
        let fp0_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 16u], FC_SH);
        let fp0_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 24u], FC_SH);
        let fp1_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 0u], FC_SH);
        let fp1_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 8u], FC_SH);
        let fp1_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 16u], FC_SH);
        let fp1_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 24u], FC_SH);
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[0u * FC_SH + cq + 0u], FC_SH);
            dv0_0 = coopMultiplyAdd(fp0_0, fb, dv0_0);
            dv1_0 = coopMultiplyAdd(fp1_0, fb, dv1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[8u * FC_SH + cq + 0u], FC_SH);
            dv0_0 = coopMultiplyAdd(fp0_1, fb, dv0_0);
            dv1_0 = coopMultiplyAdd(fp1_1, fb, dv1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[16u * FC_SH + cq + 0u], FC_SH);
            dv0_0 = coopMultiplyAdd(fp0_2, fb, dv0_0);
            dv1_0 = coopMultiplyAdd(fp1_2, fb, dv1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[24u * FC_SH + cq + 0u], FC_SH);
            dv0_0 = coopMultiplyAdd(fp0_3, fb, dv0_0);
            dv1_0 = coopMultiplyAdd(fp1_3, fb, dv1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[0u * FC_SH + cq + 8u], FC_SH);
            dv0_1 = coopMultiplyAdd(fp0_0, fb, dv0_1);
            dv1_1 = coopMultiplyAdd(fp1_0, fb, dv1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[8u * FC_SH + cq + 8u], FC_SH);
            dv0_1 = coopMultiplyAdd(fp0_1, fb, dv0_1);
            dv1_1 = coopMultiplyAdd(fp1_1, fb, dv1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[16u * FC_SH + cq + 8u], FC_SH);
            dv0_1 = coopMultiplyAdd(fp0_2, fb, dv0_1);
            dv1_1 = coopMultiplyAdd(fp1_2, fb, dv1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[24u * FC_SH + cq + 8u], FC_SH);
            dv0_1 = coopMultiplyAdd(fp0_3, fb, dv0_1);
            dv1_1 = coopMultiplyAdd(fp1_3, fb, dv1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[0u * FC_SH + cq + 16u], FC_SH);
            dv0_2 = coopMultiplyAdd(fp0_0, fb, dv0_2);
            dv1_2 = coopMultiplyAdd(fp1_0, fb, dv1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[8u * FC_SH + cq + 16u], FC_SH);
            dv0_2 = coopMultiplyAdd(fp0_1, fb, dv0_2);
            dv1_2 = coopMultiplyAdd(fp1_1, fb, dv1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[16u * FC_SH + cq + 16u], FC_SH);
            dv0_2 = coopMultiplyAdd(fp0_2, fb, dv0_2);
            dv1_2 = coopMultiplyAdd(fp1_2, fb, dv1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[24u * FC_SH + cq + 16u], FC_SH);
            dv0_2 = coopMultiplyAdd(fp0_3, fb, dv0_2);
            dv1_2 = coopMultiplyAdd(fp1_3, fb, dv1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[0u * FC_SH + cq + 24u], FC_SH);
            dv0_3 = coopMultiplyAdd(fp0_0, fb, dv0_3);
            dv1_3 = coopMultiplyAdd(fp1_0, fb, dv1_3);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[8u * FC_SH + cq + 24u], FC_SH);
            dv0_3 = coopMultiplyAdd(fp0_1, fb, dv0_3);
            dv1_3 = coopMultiplyAdd(fp1_1, fb, dv1_3);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[16u * FC_SH + cq + 24u], FC_SH);
            dv0_3 = coopMultiplyAdd(fp0_2, fb, dv0_3);
            dv1_3 = coopMultiplyAdd(fp1_2, fb, dv1_3);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tc[24u * FC_SH + cq + 24u], FC_SH);
            dv0_3 = coopMultiplyAdd(fp0_3, fb, dv0_3);
            dv1_3 = coopMultiplyAdd(fp1_3, fb, dv1_3);
        }
        // dP^T = V dO^T
        for (var jj = 0u; jj < 2u; jj++) {
            let j8 = wh * 2u + jj;
            var s0 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            var s1 = coopLoadT<coop_mat8x8<f32, C>>(&fc_zs[0], 8u);
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 0u], FC_SH);
                s0 = coopMultiplyAdd(fv0_0, fb, s0);
                s1 = coopMultiplyAdd(fv1_0, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 8u], FC_SH);
                s0 = coopMultiplyAdd(fv0_1, fb, s0);
                s1 = coopMultiplyAdd(fv1_1, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 16u], FC_SH);
                s0 = coopMultiplyAdd(fv0_2, fb, s0);
                s1 = coopMultiplyAdd(fv1_2, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 24u], FC_SH);
                s0 = coopMultiplyAdd(fv0_3, fb, s0);
                s1 = coopMultiplyAdd(fv1_3, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 32u], FC_SH);
                s0 = coopMultiplyAdd(fv0_4, fb, s0);
                s1 = coopMultiplyAdd(fv1_4, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 40u], FC_SH);
                s0 = coopMultiplyAdd(fv0_5, fb, s0);
                s1 = coopMultiplyAdd(fv1_5, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 48u], FC_SH);
                s0 = coopMultiplyAdd(fv0_6, fb, s0);
                s1 = coopMultiplyAdd(fv1_6, fb, s1);
            }
            {
                let fb = coopLoad<coop_mat8x8<f16, B>>(&fc_tc[(j8 * 8u) * FC_SH + 56u], FC_SH);
                s0 = coopMultiplyAdd(fv0_7, fb, s0);
                s1 = coopMultiplyAdd(fv1_7, fb, s1);
            }
            coopStoreT(s0, &fc_ss[(rb * 16u) * FC_SF + j8 * 8u], FC_SF);
            coopStoreT(s1, &fc_ss[(rb * 16u + 8u) * FC_SF + j8 * 8u], FC_SF);
        }
        workgroupBarrier();
        // dS^T = P^T (dP^T - Delta) scale; the dV loads of ta above are done.
        for (var e = 0u; e < FC_NS; e++) {
            let c = FC_LPR * e + q;
            let ds = pr[e] * (fc_ss[rl * FC_SF + c] - fc_sd[c]) * scale;
            if (!(abs(ds) <= FC_F16_MAX)) { overflow = true; }
            fc_ta[rl * FC_SH + c] = f16(clamp(ds, -FC_F16_MAX, FC_F16_MAX));
        }
        workgroupBarrier();
        // dK += dS^T Q
        let fd0_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 0u], FC_SH);
        let fd0_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 8u], FC_SH);
        let fd0_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 16u], FC_SH);
        let fd0_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 0u) * FC_SH + 24u], FC_SH);
        let fd1_0 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 0u], FC_SH);
        let fd1_1 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 8u], FC_SH);
        let fd1_2 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 16u], FC_SH);
        let fd1_3 = coopLoadT<coop_mat8x8<f16, A>>(&fc_ta[(rb * 16u + 8u) * FC_SH + 24u], FC_SH);
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[0u * FC_SH + cq + 0u], FC_SH);
            dk0_0 = coopMultiplyAdd(fd0_0, fb, dk0_0);
            dk1_0 = coopMultiplyAdd(fd1_0, fb, dk1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[8u * FC_SH + cq + 0u], FC_SH);
            dk0_0 = coopMultiplyAdd(fd0_1, fb, dk0_0);
            dk1_0 = coopMultiplyAdd(fd1_1, fb, dk1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[16u * FC_SH + cq + 0u], FC_SH);
            dk0_0 = coopMultiplyAdd(fd0_2, fb, dk0_0);
            dk1_0 = coopMultiplyAdd(fd1_2, fb, dk1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[24u * FC_SH + cq + 0u], FC_SH);
            dk0_0 = coopMultiplyAdd(fd0_3, fb, dk0_0);
            dk1_0 = coopMultiplyAdd(fd1_3, fb, dk1_0);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[0u * FC_SH + cq + 8u], FC_SH);
            dk0_1 = coopMultiplyAdd(fd0_0, fb, dk0_1);
            dk1_1 = coopMultiplyAdd(fd1_0, fb, dk1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[8u * FC_SH + cq + 8u], FC_SH);
            dk0_1 = coopMultiplyAdd(fd0_1, fb, dk0_1);
            dk1_1 = coopMultiplyAdd(fd1_1, fb, dk1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[16u * FC_SH + cq + 8u], FC_SH);
            dk0_1 = coopMultiplyAdd(fd0_2, fb, dk0_1);
            dk1_1 = coopMultiplyAdd(fd1_2, fb, dk1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[24u * FC_SH + cq + 8u], FC_SH);
            dk0_1 = coopMultiplyAdd(fd0_3, fb, dk0_1);
            dk1_1 = coopMultiplyAdd(fd1_3, fb, dk1_1);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[0u * FC_SH + cq + 16u], FC_SH);
            dk0_2 = coopMultiplyAdd(fd0_0, fb, dk0_2);
            dk1_2 = coopMultiplyAdd(fd1_0, fb, dk1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[8u * FC_SH + cq + 16u], FC_SH);
            dk0_2 = coopMultiplyAdd(fd0_1, fb, dk0_2);
            dk1_2 = coopMultiplyAdd(fd1_1, fb, dk1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[16u * FC_SH + cq + 16u], FC_SH);
            dk0_2 = coopMultiplyAdd(fd0_2, fb, dk0_2);
            dk1_2 = coopMultiplyAdd(fd1_2, fb, dk1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[24u * FC_SH + cq + 16u], FC_SH);
            dk0_2 = coopMultiplyAdd(fd0_3, fb, dk0_2);
            dk1_2 = coopMultiplyAdd(fd1_3, fb, dk1_2);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[0u * FC_SH + cq + 24u], FC_SH);
            dk0_3 = coopMultiplyAdd(fd0_0, fb, dk0_3);
            dk1_3 = coopMultiplyAdd(fd1_0, fb, dk1_3);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[8u * FC_SH + cq + 24u], FC_SH);
            dk0_3 = coopMultiplyAdd(fd0_1, fb, dk0_3);
            dk1_3 = coopMultiplyAdd(fd1_1, fb, dk1_3);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[16u * FC_SH + cq + 24u], FC_SH);
            dk0_3 = coopMultiplyAdd(fd0_2, fb, dk0_3);
            dk1_3 = coopMultiplyAdd(fd1_2, fb, dk1_3);
        }
        {
            let fb = coopLoadT<coop_mat8x8<f16, B>>(&fc_tb[24u * FC_SH + cq + 24u], FC_SH);
            dk0_3 = coopMultiplyAdd(fd0_3, fb, dk0_3);
            dk1_3 = coopMultiplyAdd(fd1_3, fb, dk1_3);
        }
        workgroupBarrier();
    }

    var out_off = ((b * p.seq_k + kr) * p.num_heads + h) * 64u;
    if (p.dkv_direct == 1u) { out_off = ((b * p.seq_k + kr) * p.num_kv_heads + kvh) * 64u; }
    coopStoreT(dk0_0, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 0u], FC_SF);
    coopStoreT(dk0_1, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 8u], FC_SF);
    coopStoreT(dk0_2, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 16u], FC_SF);
    coopStoreT(dk0_3, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 24u], FC_SF);
    coopStoreT(dk1_0, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 0u], FC_SF);
    coopStoreT(dk1_1, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 8u], FC_SF);
    coopStoreT(dk1_2, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 16u], FC_SF);
    coopStoreT(dk1_3, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 24u], FC_SF);
    workgroupBarrier();
    if (kr < p.seq_k) {
        if (rope) {
            for (var e = 0u; e < FC_NC / 2u; e++) {
                let c = FC_LPR * e + q;
                let g = fc_inv_rot(kr, c, fc_ss[rl * FC_SF + c], fc_ss[rl * FC_SF + c + 32u]);
                fc_dk[out_off + c] = g.x;
                fc_dk[out_off + c + 32u] = g.y;
            }
        } else {
            for (var e = 0u; e < FC_NC; e++) {
                fc_dk[out_off + FC_LPR * e + q] = fc_ss[rl * FC_SF + FC_LPR * e + q];
            }
        }
    }
    workgroupBarrier();
    coopStoreT(dv0_0, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 0u], FC_SF);
    coopStoreT(dv0_1, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 8u], FC_SF);
    coopStoreT(dv0_2, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 16u], FC_SF);
    coopStoreT(dv0_3, &fc_ss[(rb * 16u + 0u) * FC_SF + cq + 24u], FC_SF);
    coopStoreT(dv1_0, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 0u], FC_SF);
    coopStoreT(dv1_1, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 8u], FC_SF);
    coopStoreT(dv1_2, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 16u], FC_SF);
    coopStoreT(dv1_3, &fc_ss[(rb * 16u + 8u) * FC_SF + cq + 24u], FC_SF);
    workgroupBarrier();
    if (kr < p.seq_k) {
        for (var e = 0u; e < FC_NC; e++) {
            fc_dv[out_off + FC_LPR * e + q] = fc_ss[rl * FC_SF + FC_LPR * e + q];
        }
    }
    storageBarrier();
    if (overflow) {
        atomicAdd(&fc_overflows2[0], 1u);
        var first = ((b * p.seq_k + k0) * p.num_heads + h) * 64u;
        if (p.dkv_direct == 1u) { first = ((b * p.seq_k + k0) * p.num_kv_heads + kvh) * 64u; }
        fc_dk[first] = bitcast<f32>(0x7fc00000u);
    }
}
