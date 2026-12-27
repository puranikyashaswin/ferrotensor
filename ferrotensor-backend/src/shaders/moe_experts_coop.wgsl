enable f16;
enable wgpu_cooperative_matrix;

// ============================================================================
// COOPERATIVE-MATRIX 4-BIT MOE ROWS KERNELS (16x16x16 f16 -> f32)
// ============================================================================
// Computes Q4 expert feed-forward over sorted entry tiles of up to 16 rows
// (see moe_sort_rows_16 in moe_sort_rows.wgsl):
//   - moe_gate_up_q4_coop_rows: BM=16, BN=32 fused gate+up (64 weight rows),
//     BK=64, 128 threads (4 subgroups of 32), SwiGLU in f32 into mo_act_w.
//   - moe_down_q4_coop_rows:    BM=16, BN=64 hidden cols, BK=64, 128 threads
//     (4 subgroups of 32), f32 output into mo_part.
//
// Sparse tiles (1 <= n < 16) pad rows n..16 with 0.0h in shared memory, read
// the expert's weights once, execute uniform 16x16 MMA, and guard stores with
// r < n. Out-of-f16-range or non-finite inputs/decoded weights clamp before
// f16 conversion, increment mo_ov[0] once per overflowing tile, and poison the
// tile's first valid output element with NaN.

const MC_BM: u32 = 16u;
const MC_BK: u32 = 64u;
const MC_AP4: u32 = 18u; // 72 f16s = 18 vec4<f16> = 144 B/row (16B aligned)
const MC_CP4: u32 = 17u; // 68 f32s = 17 vec4<f32> = 272 B/row (16B aligned)
const MC_F16_MAX: f32 = 65504.0;
const MC_F16_MAX_BITS: u32 = 0x477fe000u;
const MC_INF_BITS: u32 = 0x7f800000u;
const MC_NAN_BITS: u32 = 0x7fc00000u;

struct MoParams {
    hidden: u32,
    inter: u32,
    experts: u32,
    x_off: u32,
    out_off: u32,
    accumulate: u32,
    group: u32,
    slot_words: u32,
    up_words: u32,
    down_words: u32,
    table_off: u32,
    tile0: u32,
    swiglu_limit: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> mo_params: MoParams;
@group(0) @binding(1) var<storage, read> mo_x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> mo_act_w: array<f32>;
@group(0) @binding(5) var<storage, read> mo_act_r: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> mo_qw: array<u32>;
@group(0) @binding(11) var<storage, read> mo_tab: array<u32>;
@group(0) @binding(12) var<storage, read_write> mo_part: array<f32>;
@group(0) @binding(13) var<storage, read_write> mo_ov: array<atomic<u32>>;

// Every workgroup array is a multiple of 16 bytes (15,888 bytes total).
var<workgroup> mc_sa: array<vec4<f16>, 288>; // 16 * 18 * 8 = 2,304 B
var<workgroup> mc_sb: array<vec4<f16>, 1152>; // 64 * 18 * 8 = 9,216 B
var<workgroup> mc_sc: array<vec4<f32>, 272>; // 16 * 17 * 16 = 4,352 B
var<workgroup> mc_ov: array<atomic<u32>, 4>; // 16 B

fn mc_bad4(v: vec4<f32>) -> bool {
    let ab = bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu);
    return any(ab > vec4<u32>(MC_F16_MAX_BITS));
}

fn mc_clamp4(v: vec4<f32>) -> vec4<f16> {
    let ab = bitcast<vec4<u32>>(v) & vec4<u32>(0x7fffffffu);
    let clean = select(v, vec4<f32>(0.0), ab > vec4<u32>(MC_INF_BITS));
    return vec4<f16>(clamp(clean, vec4<f32>(-MC_F16_MAX), vec4<f32>(MC_F16_MAX)));
}

fn mc_silu(g: f32) -> f32 {
    return g / (1.0 + exp(-clamp(g, -40.0, 40.0)));
}

fn mc_swiglu(g: f32, u: f32) -> f32 {
    let lim = mo_params.swiglu_limit;
    if (lim > 0.0) {
        return mc_silu(min(g, lim)) * clamp(u, -lim, lim);
    }
    return mc_silu(g) * u;
}

@compute @workgroup_size(128, 1, 1)
fn moe_gate_up_q4_coop_rows(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let tile = (p.tile0 + wg.y) * 3u;
    let n = mo_tab[tile + 2u];
    if (n == 0u) { return; }

    let base = mo_tab[tile] * p.slot_words;
    let start = mo_tab[tile + 1u];
    let row_words = p.hidden / 8u;
    let codes = p.inter * row_words;
    let h4 = p.hidden / 4u;
    let group_shift = countTrailingZeros(p.group);
    let col0 = wg.x * 32u;
    let warp = li / 32u;
    let lane = li % 32u;

    // Explicit zeroing of the 16x16 zero template (64 vec4<f32>) and overflow flag (nozeroinit safe).
    if (li < 64u) {
        mc_sc[li] = vec4<f32>(0.0);
    }
    if (li < 4u) {
        atomicStore(&mc_ov[li], 0u);
    }
    workgroupBarrier();

    let zero = coopLoad<coop_mat16x16<f32, C>>(&mc_sc[0], 4u);
    var acc0 = zero;
    var bad = 0u;

    let steps = (p.hidden + MC_BK - 1u) / MC_BK;
    for (var step = 0u; step < steps; step++) {
        let k0 = step * MC_BK;
        // Stage mc_sa[16, 16 vec4<f16>]: 256 vec4s across 128 threads (2 per thread).
        for (var s = 0u; s < 2u; s++) {
            let idx = li + s * 128u;
            let r = idx / 16u;
            let c4 = idx % 16u;
            let gk = k0 + c4 * 4u;
            var h = vec4<f16>(0.0h);
            if (r < n && gk < p.hidden) {
                let row_x = mo_tab[p.table_off + start + r];
                let v = mo_x[row_x * h4 + gk / 4u];
                if (mc_bad4(v)) { bad = 1u; }
                h = mc_clamp4(v);
            }
            mc_sa[r * MC_AP4 + c4] = h;
        }
        // Stage mc_sb[64, 16 vec4<f16>] (0..32 gate, 32..64 up): 512 u32 words across 128 threads.
        for (var s = 0u; s < 4u; s++) {
            let widx = li + s * 128u;
            let row_sb = widx / 8u;
            let c8 = widx % 8u;
            let gk = k0 + c8 * 8u;
            let is_up = row_sb >= 32u;
            let col = col0 + select(row_sb, row_sb - 32u, is_up);
            let sec = base + select(0u, p.up_words, is_up);
            var h0 = vec4<f16>(0.0h);
            var h1 = vec4<f16>(0.0h);
            if (col < p.inter && gk < p.hidden) {
                let word = col * row_words + gk / 8u;
                let qw = mo_qw[sec + word];
                let sc = unpack2x16float(mo_qw[sec + codes + ((word * 8u) >> group_shift)]);
                let q0 = vec4<f32>(
                    f32(qw & 15u), f32((qw >> 4u) & 15u), f32((qw >> 8u) & 15u), f32((qw >> 12u) & 15u));
                let q1 = vec4<f32>(
                    f32((qw >> 16u) & 15u), f32((qw >> 20u) & 15u), f32((qw >> 24u) & 15u), f32(qw >> 28u));
                let v0 = q0 * sc.x + vec4<f32>(sc.y);
                let v1 = q1 * sc.x + vec4<f32>(sc.y);
                if (mc_bad4(v0) || mc_bad4(v1)) { bad = 1u; }
                h0 = mc_clamp4(v0);
                h1 = mc_clamp4(v1);
            }
            let sb_off = row_sb * MC_AP4 + c8 * 2u;
            mc_sb[sb_off] = h0;
            mc_sb[sb_off + 1u] = h1;
        }
        workgroupBarrier();
        {
            let fa0 = coopLoadT<coop_mat16x16<f16, A>>(&mc_sa[0u], MC_AP4);
            let fb0 = coopLoad<coop_mat16x16<f16, B>>(&mc_sb[(warp * 16u) * MC_AP4 + 0u], MC_AP4);
            acc0 = coopMultiplyAdd(fa0, fb0, acc0);
        }
        {
            let fa0 = coopLoadT<coop_mat16x16<f16, A>>(&mc_sa[4u], MC_AP4);
            let fb0 = coopLoad<coop_mat16x16<f16, B>>(&mc_sb[(warp * 16u) * MC_AP4 + 4u], MC_AP4);
            acc0 = coopMultiplyAdd(fa0, fb0, acc0);
        }
        {
            let fa0 = coopLoadT<coop_mat16x16<f16, A>>(&mc_sa[8u], MC_AP4);
            let fb0 = coopLoad<coop_mat16x16<f16, B>>(&mc_sb[(warp * 16u) * MC_AP4 + 8u], MC_AP4);
            acc0 = coopMultiplyAdd(fa0, fb0, acc0);
        }
        {
            let fa0 = coopLoadT<coop_mat16x16<f16, A>>(&mc_sa[12u], MC_AP4);
            let fb0 = coopLoad<coop_mat16x16<f16, B>>(&mc_sb[(warp * 16u) * MC_AP4 + 12u], MC_AP4);
            acc0 = coopMultiplyAdd(fa0, fb0, acc0);
        }
        workgroupBarrier();
    }

    if (bad != 0u) {
        atomicStore(&mc_ov[0], 1u);
    }
    coopStoreT(acc0, &mc_sc[warp * 4u], MC_CP4);
    workgroupBarrier();

    // 16 * 32 = 512 output elements across 128 threads (4 per thread).
    for (var e = 0u; e < 4u; e++) {
        let idx = li + e * 128u;
        let r = idx / 32u;
        let dc = idx % 32u;
        let col = col0 + dc;
        if (r < n && col < p.inter) {
            let g = mc_sc[r * MC_CP4 + dc / 4u][dc % 4u];
            let u = mc_sc[r * MC_CP4 + 8u + dc / 4u][dc % 4u];
            mo_act_w[(start + r) * p.inter + col] = mc_swiglu(g, u);
        }
    }
    if (li == 0u && atomicLoad(&mc_ov[0]) != 0u) {
        atomicAdd(&mo_ov[0], 1u);
        if (col0 < p.inter) {
            mo_act_w[start * p.inter + col0] = bitcast<f32>(MC_NAN_BITS);
        }
    }
}

@compute @workgroup_size(128, 1, 1)
fn moe_down_q4_coop_rows(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let p = mo_params;
    let tile = (p.tile0 + wg.y) * 3u;
    let n = mo_tab[tile + 2u];
    if (n == 0u) { return; }

    let base = mo_tab[tile] * p.slot_words + p.down_words;
    let start = mo_tab[tile + 1u];
    let row_words = p.inter / 8u;
    let codes = p.hidden * row_words;
    let i4 = p.inter / 4u;
    let group_shift = countTrailingZeros(p.group);
    let col0 = wg.x * 64u;
    let warp = li / 32u;
    let lane = li % 32u;

    if (li < 64u) {
        mc_sc[li] = vec4<f32>(0.0);
    }
    if (li < 4u) {
        atomicStore(&mc_ov[li], 0u);
    }
    workgroupBarrier();

    let zero = coopLoad<coop_mat16x16<f32, C>>(&mc_sc[0], 4u);
    var acc0 = zero;
    var bad = 0u;

    let steps = (p.inter + MC_BK - 1u) / MC_BK;
    for (var step = 0u; step < steps; step++) {
        let k0 = step * MC_BK;
        // Stage mc_sa[16, 16 vec4<f16>] from mo_act_r: 256 vec4s across 128 threads.
        for (var s = 0u; s < 2u; s++) {
            let idx = li + s * 128u;
            let r = idx / 16u;
            let c4 = idx % 16u;
            let gk = k0 + c4 * 4u;
            var h = vec4<f16>(0.0h);
            if (r < n && gk < p.inter) {
                let v = mo_act_r[(start + r) * i4 + gk / 4u];
                if (mc_bad4(v)) { bad = 1u; }
                h = mc_clamp4(v);
            }
            mc_sa[r * MC_AP4 + c4] = h;
        }
        // Stage mc_sb[64, 16 vec4<f16>] from down Q4 weights: 512 u32 words across 128 threads.
        for (var s = 0u; s < 4u; s++) {
            let widx = li + s * 128u;
            let row_sb = widx / 8u;
            let c8 = widx % 8u;
            let gk = k0 + c8 * 8u;
            let col = col0 + row_sb;
            var h0 = vec4<f16>(0.0h);
            var h1 = vec4<f16>(0.0h);
            if (col < p.hidden && gk < p.inter) {
                let word = col * row_words + gk / 8u;
                let qw = mo_qw[base + word];
                let sc = unpack2x16float(mo_qw[base + codes + ((word * 8u) >> group_shift)]);
                let q0 = vec4<f32>(
                    f32(qw & 15u), f32((qw >> 4u) & 15u), f32((qw >> 8u) & 15u), f32((qw >> 12u) & 15u));
                let q1 = vec4<f32>(
                    f32((qw >> 16u) & 15u), f32((qw >> 20u) & 15u), f32((qw >> 24u) & 15u), f32(qw >> 28u));
                let v0 = q0 * sc.x + vec4<f32>(sc.y);
                let v1 = q1 * sc.x + vec4<f32>(sc.y);
                if (mc_bad4(v0) || mc_bad4(v1)) { bad = 1u; }
                h0 = mc_clamp4(v0);
                h1 = mc_clamp4(v1);
            }
            let sb_off = row_sb * MC_AP4 + c8 * 2u;
            mc_sb[sb_off] = h0;
            mc_sb[sb_off + 1u] = h1;
        }
        workgroupBarrier();
        {
            let fa0 = coopLoadT<coop_mat16x16<f16, A>>(&mc_sa[0u], MC_AP4);
            let fb0 = coopLoad<coop_mat16x16<f16, B>>(&mc_sb[(warp * 16u) * MC_AP4 + 0u], MC_AP4);
            acc0 = coopMultiplyAdd(fa0, fb0, acc0);
        }
        {
            let fa0 = coopLoadT<coop_mat16x16<f16, A>>(&mc_sa[4u], MC_AP4);
            let fb0 = coopLoad<coop_mat16x16<f16, B>>(&mc_sb[(warp * 16u) * MC_AP4 + 4u], MC_AP4);
            acc0 = coopMultiplyAdd(fa0, fb0, acc0);
        }
        {
            let fa0 = coopLoadT<coop_mat16x16<f16, A>>(&mc_sa[8u], MC_AP4);
            let fb0 = coopLoad<coop_mat16x16<f16, B>>(&mc_sb[(warp * 16u) * MC_AP4 + 8u], MC_AP4);
            acc0 = coopMultiplyAdd(fa0, fb0, acc0);
        }
        {
            let fa0 = coopLoadT<coop_mat16x16<f16, A>>(&mc_sa[12u], MC_AP4);
            let fb0 = coopLoad<coop_mat16x16<f16, B>>(&mc_sb[(warp * 16u) * MC_AP4 + 12u], MC_AP4);
            acc0 = coopMultiplyAdd(fa0, fb0, acc0);
        }
        workgroupBarrier();
    }

    if (bad != 0u) {
        atomicStore(&mc_ov[0], 1u);
    }
    coopStoreT(acc0, &mc_sc[warp * 4u], MC_CP4);
    workgroupBarrier();

    // 16 * 64 = 1,024 output elements across 128 threads (8 per thread).
    for (var e = 0u; e < 8u; e++) {
        let idx = li + e * 128u;
        let r = idx / 64u;
        let dc = idx % 64u;
        let col = col0 + dc;
        if (r < n && col < p.hidden) {
            mo_part[(start + r) * p.hidden + col] = mc_sc[r * MC_CP4 + dc / 4u][dc % 4u];
        }
    }
    if (li == 0u && atomicLoad(&mc_ov[0]) != 0u) {
        atomicAdd(&mo_ov[0], 1u);
        if (col0 < p.hidden) {
            mo_part[start * p.hidden + col0] = bitcast<f32>(MC_NAN_BITS);
        }
    }
}
