//! Parameterized WGSL generator for cooperative-matrix FlashAttention
//! (forward, dQ, and dK/dV for `head_dim = 64`).
//!
//! Replaces the duplicated `flash_coop.wgsl` (16x16) and `flash_coop8.wgsl`
//! (8x8) shaders with a single tile-parameterized emitter covering both
//! 16x16 fragments (`rows = 32` or `64`, Vulkan/DX12) and 8x8 fragments
//! (`rows = 32`, Apple Metal). Either takes a segment table of packed
//! sequences: each query then sees the keys of its own segment only.

use super::coop::Frag;
use std::fmt::Write as _;

/// Added to the tests that hide key `kc` from the query of this thread.
const SEGMENT_KEY_TEST: &str = " || kc < seg.x || kc >= seg.y";
/// Added to the tests that hide key `kr` from query `qc`.
const SEGMENT_QUERY_TEST: &str =
    " || qc + p.causal_offset < seg.x || qc + p.causal_offset >= seg.y";

/// The segment table of packed sequences, `[batch, seq_k, 2]` f32 holding
/// each position's segment as [begin, end).
const SEGMENT_HEADER: &str = "
@group(0) @binding(19) var<storage, read> fc_seg: array<f32>;

fn fc_segment(b: u32, pos: u32, seq_k: u32) -> vec2<u32> {
    let at = (b * seq_k + pos) * 2u;
    return vec2<u32>(u32(fc_seg[at]), u32(fc_seg[at + 1u]));
}
";

/// [`emit_key_loop`] with a segment table. The queries of a workgroup are
/// consecutive, so none sees a key before the first one's segment or past the
/// last one's.
const SEGMENT_KEY_LOOP: &str = "    var seg = vec2<u32>(0u, p.seq_k);
    if (i < p.seq_q) { seg = fc_segment(b, i + p.causal_offset, p.seq_k); }
    let seg_first = fc_segment(b, qb * FC_BR + p.causal_offset, p.seq_k);
    let seg_last = fc_segment(b, min(qb * FC_BR + FC_BR, p.seq_q) - 1u + p.causal_offset, p.seq_k);
    let n_kv_causal_or_all = select(n_kv_all, n_kv_causal, p.causal == 1u);
    let n_kv = min(n_kv_causal_or_all, (seg_last.y + FC_BC - 1u) / FC_BC);
    for (var t = seg_first.x / FC_BC; t < n_kv; t++) {
";

/// The loop over the query tiles of the dK/dV kernel with a segment table: a
/// query sees key `kr` exactly when it lies in `kr`'s segment, so the
/// workgroup reads the queries of its keys' segments only.
const SEGMENT_QUERY_LOOP: &str = "
    var seg = vec2<u32>(0u, p.seq_k);
    if (kr < p.seq_k) { seg = fc_segment(b, kr, p.seq_k); }
    let q_lo = fc_segment(b, k0, p.seq_k).x;
    let q_hi = fc_segment(b, min(k0 + FC_BR, p.seq_k) - 1u, p.seq_k).y;
    let n_qt = (min(p.seq_q, q_hi - min(q_hi, p.causal_offset)) + FC_BC - 1u) / FC_BC;
    let qt_causal = select(0u, (k0 - min(k0, p.causal_offset)) / FC_BC, p.causal == 1u);
    let qt0 = max(qt_causal, (q_lo - min(q_lo, p.causal_offset)) / FC_BC);
    for (var qt = qt0; qt < n_qt; qt++) {
";

/// Geometry of one cooperative-matrix FlashAttention shader variant.
#[derive(Clone, Copy)]
struct Config {
    /// Hardware cooperative fragment edge (`8` or `16`).
    frag: u32,
    /// Query rows (fwd/dQ) or key rows (dK/dV) per workgroup (`32` or `64`).
    br: u32,
    /// Key/value (fwd/dQ) or query (dK/dV) tile rows (`32` for 8x8, `64` for 16x16).
    bc: u32,
    /// Whether the kernels read a segment table of packed sequences.
    segments: bool,
}

impl Config {
    fn new(frag: Frag, rows: u32, segments: bool) -> Self {
        match frag {
            Frag::Eight => Self {
                frag: 8,
                br: 32,
                bc: 32,
                segments,
            },
            Frag::Sixteen => Self {
                frag: 16,
                br: rows,
                bc: 64,
                segments,
            },
        }
    }

    /// `test` when the kernels read a segment table, else nothing.
    fn segment_test(self, test: &'static str) -> &'static str {
        if self.segments {
            test
        } else {
            ""
        }
    }

    /// The RoPE position of row `row` of Q or K: the row itself, or with a
    /// segment table its place inside its own segment, so that every packed
    /// sequence starts at position 0. A rotating call with a table has its
    /// queries and keys at the same rows.
    fn rope_pos(self, row: &str) -> String {
        if self.segments {
            format!("{row} - fc_segment(b, {row}, p.seq_k).x")
        } else {
            row.to_owned()
        }
    }

    /// 16-row blocks covered by the 4 subgroups of 32 threads.
    fn rb(self) -> u32 {
        self.br / 16
    }

    /// Subgroups sharing each 16-row block (`1` at BR=64, `2` at BR=32).
    fn wpr(self) -> u32 {
        4 / self.rb()
    }

    /// Fragment rows per 16-row block (`1` for 16x16, `2` for 8x8).
    fn m_sub(self) -> u32 {
        16 / self.frag
    }

    /// Lanes per row in scalar phases (`128 / br`).
    fn lpr(self) -> u32 {
        128 / self.br
    }

    /// Score columns per lane (`bc / lpr`).
    fn ns(self) -> u32 {
        self.bc / self.lpr()
    }

    /// Head-dim (64) columns per lane (`64 / lpr`).
    fn nc(self) -> u32 {
        64 / self.lpr()
    }

    /// Vec4s per lane for `Delta = dO . O` (`16 / lpr`).
    fn de(self) -> u32 {
        16 / self.lpr()
    }

    /// Staging items per thread for a `br`-row tile (`br / 16`).
    fn qe(self) -> u32 {
        self.br / 16
    }

    /// Staging items per thread for a `bc`-row tile (`bc / 16`).
    fn te(self) -> u32 {
        self.bc / 16
    }

    /// Score-tile column blocks (`bc / frag`) per subgroup (`(bc / frag) / wpr`).
    fn score_n_blocks(self) -> u32 {
        (self.bc / self.frag) / self.wpr()
    }

    /// Head-dim (64) column blocks (`64 / frag`) per subgroup.
    fn out_n_blocks(self) -> u32 {
        (64 / self.frag) / self.wpr()
    }

    /// Fragment type name for role `role` (`A`, `B`, or `C`) and element type `ty`.
    fn mat(self, ty: &str, role: &str) -> String {
        format!("coop_mat{}x{}<{ty}, {role}>", self.frag, self.frag)
    }
}

/// Emits the WGSL source containing `flash_coop_fwd`, `flash_coop_bwd_dq`,
/// and `flash_coop_bwd_dkdv` for hardware fragment `frag` and `rows` rows per
/// workgroup (`32` or `64` for 16x16; `32` for 8x8). With `segments` they take
/// a segment table of packed sequences at binding 19.
pub(super) fn generate(frag: Frag, rows: u32, segments: bool) -> String {
    let cfg = Config::new(frag, rows, segments);
    let mut w = String::with_capacity(28_000);
    emit_header(&mut w, cfg);
    if segments {
        w.push_str(SEGMENT_HEADER);
    }
    emit_fwd(&mut w, cfg);
    emit_bwd_dq(&mut w, cfg);
    emit_bwd_dkdv(&mut w, cfg);
    w
}

fn emit_header(w: &mut String, c: Config) {
    let ta = c.br * 72;
    let tb = c.bc * 72;
    let ss = c.br * 68;
    let zs = c.frag * c.frag;
    let sl = c.bc;
    let _ = write!(
        w,
        "\
enable f16;
enable wgpu_cooperative_matrix;

const FC_SH: u32 = 72u;
const FC_SF: u32 = 68u;
const FC_F16_MAX: f32 = 65504.0;
const FC_NONE: f32 = -3.0e38;
const FC_NONE_LIMIT: f32 = -1.0e37;

const FC_BR: u32 = {br}u;
const FC_BC: u32 = {bc}u;
const FC_WPR: u32 = {wpr}u;
const FC_LPR: u32 = {lpr}u;
const FC_NS: u32 = {ns}u;
const FC_NC: u32 = {nc}u;
const FC_DE: u32 = {de}u;
const FC_QE: u32 = {qe}u;
const FC_TE: u32 = {te}u;

struct FlashV2Params {{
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
    rope: u32,
}};

struct FlashBwdParams {{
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
    lse_saved: u32,
    dkv_direct: u32,
}};

@group(0) @binding(0) var<storage, read> fc_q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> fc_k: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> fc_v: array<vec4<f32>>;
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
@group(0) @binding(10) var<storage, read_write> fc_stats2: array<vec2<f32>>;
@group(0) @binding(11) var<storage, read_write> fc_overflows2: array<atomic<u32>>;
@group(0) @binding(18) var<storage, read> fc_rot_tab: array<vec4<f32>>;

var<workgroup> fc_ta: array<f16, {ta}>;
var<workgroup> fc_tb: array<f16, {tb}>;
var<workgroup> fc_tc: array<f16, {tb}>;
var<workgroup> fc_ss: array<f32, {ss}>;
var<workgroup> fc_pm: array<f32, 128>;
var<workgroup> fc_zs: array<f32, {zs}>;
var<workgroup> fc_sl: array<f32, {sl}>;
var<workgroup> fc_sd: array<f32, {sl}>;

fn fc_bad(v: vec4<f32>) -> bool {{
    return any(!(abs(v) <= vec4<f32>(FC_F16_MAX)));
}}

fn fc_half(v: vec4<f32>) -> vec4<f16> {{
    return vec4<f16>(clamp(v, vec4<f32>(-FC_F16_MAX), vec4<f32>(FC_F16_MAX)));
}}

struct FcPair {{
    a: vec4<f32>,
    b: vec4<f32>,
}}

fn fc_rot(pos: u32, c4: u32, va: vec4<f32>, vb: vec4<f32>) -> FcPair {{
    let cs = fc_rot_tab[pos * 16u + c4];
    let sn = fc_rot_tab[pos * 16u + 8u + c4];
    return FcPair(va * cs - vb * sn, va * sn + vb * cs);
}}

fn fc_inv_rot(pos: u32, d: u32, g1: f32, g2: f32) -> vec2<f32> {{
    let cs = fc_rot_tab[pos * 16u + d / 4u][d % 4u];
    let sn = fc_rot_tab[pos * 16u + 8u + d / 4u][d % 4u];
    return vec2<f32>(g1 * cs + g2 * sn, g2 * cs - g1 * sn);
}}
",
        br = c.br,
        bc = c.bc,
        wpr = c.wpr(),
        lpr = c.lpr(),
        ns = c.ns(),
        nc = c.nc(),
        de = c.de(),
        qe = c.qe(),
        te = c.te(),
    );
}

fn emit_zero_init(w: &mut String, c: Config) {
    let zs = c.frag * c.frag;
    if zs <= 128 {
        let _ = writeln!(w, "    if (li < {zs}u) {{ fc_zs[li] = 0.0; }}");
    } else {
        let _ = writeln!(
            w,
            "    for (var z = li; z < {zs}u; z += 128u) {{ fc_zs[z] = 0.0; }}"
        );
    }
}

/// Emits `let {prefix}_{m}_{k} = coopLoadT<A>(&{buf}[(rb * 16u + m*F) * FC_SH + k*F], FC_SH);`.
fn emit_load_a(w: &mut String, c: Config, indent: &str, prefix: &str, buf: &str, k_dim: u32) {
    let mat_a = c.mat("f16", "A");
    let f = c.frag;
    for m in 0..c.m_sub() {
        for k in 0..(k_dim / f) {
            let _ = writeln!(
                w,
                "{indent}let {prefix}_{m}_{k} = coopLoadT<{mat_a}>(&{buf}[(rb * 16u + {}u) * FC_SH + {}u], FC_SH);",
                m * f,
                k * f,
            );
        }
    }
}

fn acc_name(c: Config, prefix: &str, m: u32, n: u32) -> String {
    if c.m_sub() == 1 {
        format!("{prefix}{n}")
    } else {
        format!("{prefix}{m}_{n}")
    }
}

/// Emits `var {name} = coopLoadT<C>(&fc_zs[0], F);` for persistent accumulators.
fn emit_zero_accs(w: &mut String, c: Config, prefix: &str) {
    let mat_c = c.mat("f32", "C");
    let f = c.frag;
    for m in 0..c.m_sub() {
        for n in 0..c.out_n_blocks() {
            let name = acc_name(c, prefix, m, n);
            let _ = writeln!(w, "    var {name} = coopLoadT<{mat_c}>(&fc_zs[0], {f}u);");
        }
    }
}

/// Emits a loop storing `A @ B^T` (`transpose_b = true`, `coopLoad`) or `A @ B`
/// (`transpose_b = false`, `coopLoadT`) into `fc_ss`.
#[allow(clippy::too_many_arguments)]
fn emit_tile_product(
    w: &mut String,
    c: Config,
    a_prefix: &str,
    b_buf: &str,
    k_dim: u32,
    n_blocks: u32,
    transpose_b: bool,
) {
    let f = c.frag;
    let mat_b = c.mat("f16", "B");
    let mat_c = c.mat("f32", "C");
    let _ = writeln!(w, "        for (var jj = 0u; jj < {n_blocks}u; jj++) {{");
    let _ = writeln!(w, "            let j = wh * {n_blocks}u + jj;");
    for m in 0..c.m_sub() {
        let _ = writeln!(
            w,
            "            var acc_{m} = coopLoadT<{mat_c}>(&fc_zs[0], {f}u);"
        );
    }
    for k in 0..(k_dim / f) {
        let ko = k * f;
        let load = if transpose_b {
            format!("coopLoad<{mat_b}>(&{b_buf}[(j * {f}u) * FC_SH + {ko}u], FC_SH)")
        } else {
            format!("coopLoadT<{mat_b}>(&{b_buf}[{ko}u * FC_SH + j * {f}u], FC_SH)")
        };
        let _ = writeln!(w, "            {{");
        let _ = writeln!(w, "                let fb = {load};");
        for m in 0..c.m_sub() {
            let _ = writeln!(
                w,
                "                acc_{m} = coopMultiplyAdd({a_prefix}_{m}_{k}, fb, acc_{m});"
            );
        }
        let _ = writeln!(w, "            }}");
    }
    for m in 0..c.m_sub() {
        let _ = writeln!(
            w,
            "            coopStoreT(acc_{m}, &fc_ss[(rb * 16u + {}u) * FC_SF + j * {f}u], FC_SF);",
            m * f,
        );
    }
    let _ = writeln!(w, "        }}");
}

/// Emits persistent accumulation `{acc}_{m}_{n} += {a}_{m}_{k} @ {b_buf}[k*F, cq + n*F]`.
fn emit_accum_product(
    w: &mut String,
    c: Config,
    acc_prefix: &str,
    a_prefix: &str,
    b_buf: &str,
    k_dim: u32,
) {
    let f = c.frag;
    let mat_b = c.mat("f16", "B");
    for n in 0..c.out_n_blocks() {
        let no = n * f;
        for k in 0..(k_dim / f) {
            let ko = k * f;
            let _ = writeln!(w, "        {{");
            let _ = writeln!(
                w,
                "            let fb = coopLoadT<{mat_b}>(&{b_buf}[{ko}u * FC_SH + cq + {no}u], FC_SH);"
            );
            for m in 0..c.m_sub() {
                let name = acc_name(c, acc_prefix, m, n);
                let _ = writeln!(
                    w,
                    "            {name} = coopMultiplyAdd({a_prefix}_{m}_{k}, fb, {name});"
                );
            }
            let _ = writeln!(w, "        }}");
        }
    }
}

/// Stores persistent accumulators `{acc}_{m}_{n}` into `fc_ss`.
fn emit_store_accs(w: &mut String, c: Config, acc_prefix: &str) {
    let f = c.frag;
    for m in 0..c.m_sub() {
        for n in 0..c.out_n_blocks() {
            let name = acc_name(c, acc_prefix, m, n);
            let _ = writeln!(
                w,
                "    coopStoreT({name}, &fc_ss[(rb * 16u + {}u) * FC_SF + cq + {}u], FC_SF);",
                m * f,
                n * f,
            );
        }
    }
}

/// Emits staging of a pair of `[seq, heads, 64]` tensors (`src1` optionally RoPE-rotated)
/// into `dst1` and `dst2` in workgroup f16 memory.
#[allow(clippy::too_many_arguments)]
fn emit_stage_pair(
    w: &mut String,
    c: Config,
    indent: &str,
    count_const: &str,
    row0: &str,
    seq_bound: &str,
    heads_expr: &str,
    head_idx: &str,
    src1: &str,
    src2: &str,
    dst1: &str,
    dst2: &str,
) {
    let _ = write!(
        w,
        "\
{indent}for (var e = 0u; e < {count_const}; e++) {{
{indent}    let idx = li + e * 128u;
{indent}    let r = idx / 8u;
{indent}    let c4 = idx % 8u;
{indent}    let row = {row0} + r;
{indent}    var a_lo = vec4<f32>(0.0);
{indent}    var a_hi = vec4<f32>(0.0);
{indent}    var b_lo = vec4<f32>(0.0);
{indent}    var b_hi = vec4<f32>(0.0);
{indent}    if (row < {seq_bound}) {{
{indent}        let base = ((b * {seq_bound} + row) * {heads_expr} + {head_idx}) * 16u + c4;
{indent}        a_lo = {src1}[base];
{indent}        a_hi = {src1}[base + 8u];
{indent}        b_lo = {src2}[base];
{indent}        b_hi = {src2}[base + 8u];
{indent}        if (rope) {{
{indent}            let rp = fc_rot({pos}, c4, a_lo, a_hi);
{indent}            a_lo = rp.a;
{indent}            a_hi = rp.b;
{indent}        }}
{indent}    }}
{indent}    if (fc_bad(a_lo) || fc_bad(a_hi) || fc_bad(b_lo) || fc_bad(b_hi)) {{ overflow = true; }}
{indent}    let al = fc_half(a_lo);
{indent}    let ah = fc_half(a_hi);
{indent}    let bl = fc_half(b_lo);
{indent}    let bh = fc_half(b_hi);
{indent}    let o = r * FC_SH + c4 * 4u;
{indent}    {dst1}[o] = al.x; {dst1}[o + 1u] = al.y; {dst1}[o + 2u] = al.z; {dst1}[o + 3u] = al.w;
{indent}    {dst1}[o + 32u] = ah.x; {dst1}[o + 33u] = ah.y; {dst1}[o + 34u] = ah.z; {dst1}[o + 35u] = ah.w;
{indent}    {dst2}[o] = bl.x; {dst2}[o + 1u] = bl.y; {dst2}[o + 2u] = bl.z; {dst2}[o + 3u] = bl.w;
{indent}    {dst2}[o + 32u] = bh.x; {dst2}[o + 33u] = bh.y; {dst2}[o + 34u] = bh.z; {dst2}[o + 35u] = bh.w;
{indent}}}
",
        pos = c.rope_pos("row"),
    );
}

/// Emits the start of the fwd and dQ loop over the key tiles the workgroup's
/// queries can see.
fn emit_key_loop(w: &mut String, c: Config) {
    w.push_str(
        "    let n_kv_all = (p.seq_k + FC_BC - 1u) / FC_BC;
    let n_kv_causal = min(n_kv_all, (qb * FC_BR + FC_BR - 1u + p.causal_offset) / FC_BC + 1u);
",
    );
    w.push_str(if c.segments {
        SEGMENT_KEY_LOOP
    } else {
        "    let n_kv = select(n_kv_all, n_kv_causal, p.causal == 1u);
    for (var t = 0u; t < n_kv; t++) {
"
    });
    w.push_str("        let k0 = t * FC_BC;\n");
}

/// Emits the start of the dK/dV loop over the query tiles that can see the
/// workgroup's keys.
fn emit_query_loop(w: &mut String, c: Config) {
    w.push_str(if c.segments {
        SEGMENT_QUERY_LOOP
    } else {
        "
    let n_qt = (p.seq_q + FC_BC - 1u) / FC_BC;
    let qt0 = select(0u, (k0 - min(k0, p.causal_offset)) / FC_BC, p.causal == 1u);
    for (var qt = qt0; qt < n_qt; qt++) {
"
    });
    w.push_str("        let q0 = qt * FC_BC;\n");
}

fn emit_fwd(w: &mut String, c: Config) {
    let _ = write!(
        w,
        "\
@compute @workgroup_size(128)
fn flash_coop_fwd(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let p = fc_fp;
    let n_qb = (p.seq_q + FC_BR - 1u) / FC_BR;
    let qb = n_qb - 1u - wg.y;
    let b = wg.z / p.num_heads;
    let h = wg.z % p.num_heads;
    let kvh = h / (p.num_heads / p.num_kv_heads);
    let warp = li / 32u;
    let rb = warp / FC_WPR;
    let wh = warp % FC_WPR;
    let rl = li / FC_LPR;
    let q = li % FC_LPR;
    let gb = li - q;
    let i = qb * FC_BR + rl;
    let scale = p.scale;
    let rope = (p.rope & 1u) != 0u;
"
    );
    emit_zero_init(w, c);
    let _ = write!(
        w,
        "\
    var overflow = false;
    for (var e = 0u; e < FC_QE; e++) {{
        let idx = li + e * 128u;
        let r = idx / 8u;
        let c4 = idx % 8u;
        let row = qb * FC_BR + r;
        var lo = vec4<f32>(0.0);
        var hi = vec4<f32>(0.0);
        if (row < p.seq_q) {{
            let base = ((b * p.seq_q + row) * p.num_heads + h) * 16u + c4;
            lo = fc_q[base];
            hi = fc_q[base + 8u];
            if (rope) {{
                let rp = fc_rot({pos}, c4, lo, hi);
                lo = rp.a;
                hi = rp.b;
            }}
        }}
        if (fc_bad(lo) || fc_bad(hi)) {{ overflow = true; }}
        let hl = fc_half(lo);
        let hh = fc_half(hi);
        let o = r * FC_SH + c4 * 4u;
        fc_ta[o] = hl.x; fc_ta[o + 1u] = hl.y; fc_ta[o + 2u] = hl.z; fc_ta[o + 3u] = hl.w;
        fc_ta[o + 32u] = hh.x; fc_ta[o + 33u] = hh.y; fc_ta[o + 34u] = hh.z; fc_ta[o + 35u] = hh.w;
    }}
    workgroupBarrier();
",
        pos = c.rope_pos("row"),
    );
    emit_load_a(w, c, "    ", "fq", "fc_ta", 64);
    let _ = write!(
        w,
        "\
    workgroupBarrier();

    var m_run = FC_NONE;
    var l_run = 0.0;
    var o_acc: array<f32, {nc}>;

",
        nc = c.nc(),
    );
    emit_key_loop(w, c);
    emit_stage_pair(
        w,
        c,
        "        ",
        "FC_TE",
        "k0",
        "p.seq_k",
        "p.num_kv_heads",
        "kvh",
        "fc_k",
        "fc_v",
        "fc_tb",
        "fc_tc",
    );
    let _ = writeln!(w, "        workgroupBarrier();");
    emit_tile_product(w, c, "fq", "fc_tb", 64, c.score_n_blocks(), true);
    let _ = write!(
        w,
        "\
        workgroupBarrier();
        var x: array<f32, {ns}>;
        var mx = FC_NONE;
        for (var e = 0u; e < FC_NS; e++) {{
            let c = FC_LPR * e + q;
            var xv = fc_ss[rl * FC_SF + c] * scale;
            let kc = k0 + c;
            if (kc >= p.seq_k || (p.causal == 1u && kc > i + p.causal_offset){seg}) {{ xv = FC_NONE; }}
            x[e] = xv;
            mx = max(mx, xv);
        }}
        fc_pm[li] = mx;
        workgroupBarrier();
        for (var k = 0u; k < FC_LPR; k++) {{ mx = max(mx, fc_pm[gb + k]); }}
        let m_new = max(m_run, mx);
        let live = m_new > FC_NONE_LIMIT;
        let corr = select(1.0, exp(m_run - m_new), live);
        var psum = 0.0;
        for (var e = 0u; e < FC_NS; e++) {{
            let pe = select(0.0, exp(x[e] - m_new), live);
            psum += pe;
            fc_ta[rl * FC_SH + FC_LPR * e + q] = f16(pe);
        }}
        l_run = l_run * corr + psum;
        m_run = m_new;
        workgroupBarrier();
",
        ns = c.ns(),
        seg = c.segment_test(SEGMENT_KEY_TEST),
    );
    emit_load_a(w, c, "        ", "fp", "fc_ta", c.bc);
    emit_tile_product(w, c, "fp", "fc_tc", c.bc, c.out_n_blocks(), false);
    let _ = write!(
        w,
        "\
        workgroupBarrier();
        for (var e = 0u; e < FC_NC; e++) {{
            o_acc[e] = o_acc[e] * corr + fc_ss[rl * FC_SF + FC_LPR * e + q];
        }}
        workgroupBarrier();
    }}

    fc_pm[li] = l_run;
    workgroupBarrier();
    var l = 0.0;
    for (var k = 0u; k < FC_LPR; k++) {{ l += fc_pm[gb + k]; }}
    if (i < p.seq_q) {{
        let ob = ((b * p.seq_q + i) * p.num_heads + h) * 64u;
        for (var e = 0u; e < FC_NC; e++) {{
            fc_out[ob + FC_LPR * e + q] = select(0.0, o_acc[e] / l, l > 0.0);
        }}
        if (p.write_stats == 1u && q == 0u) {{
            fc_stats[2u * ((b * p.num_heads + h) * p.seq_q + i) + 1u] = select(3.0e38, m_run + log(l), l > 0.0);
        }}
    }}
    storageBarrier();
    if (overflow) {{
        atomicAdd(&fc_overflows[0], 1u);
        fc_out[((b * p.seq_q + qb * FC_BR) * p.num_heads + h) * 64u] = bitcast<f32>(0x7fc00000u);
    }}
}}
"
    );
}

fn emit_bwd_dq(w: &mut String, c: Config) {
    let cq_stride = c.out_n_blocks() * c.frag;
    let _ = write!(
        w,
        "\
@compute @workgroup_size(128)
fn flash_coop_bwd_dq(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let p = fc_bp;
    let n_qb = (p.seq_q + FC_BR - 1u) / FC_BR;
    let qb = n_qb - 1u - wg.y;
    let b = wg.z / p.num_heads;
    let h = wg.z % p.num_heads;
    let kvh = h / (p.num_heads / p.num_kv_heads);
    let warp = li / 32u;
    let rb = warp / FC_WPR;
    let wh = warp % FC_WPR;
    let rl = li / FC_LPR;
    let q = li % FC_LPR;
    let gb = li - q;
    let i = qb * FC_BR + rl;
    let scale = p.scale;
    let rope = (p.lse_saved & 2u) != 0u;
    let row_id = (b * p.num_heads + h) * p.seq_q + i;
    let cq = wh * {cq_stride}u;
"
    );
    emit_zero_init(w, c);
    let _ = write!(
        w,
        "\
    var overflow = false;
    var dsum = 0.0;
    if (i < p.seq_q) {{
        let ob4 = ((b * p.seq_q + i) * p.num_heads + h) * 16u;
        for (var e = 0u; e < FC_DE; e++) {{
            let c4 = q * FC_DE + e;
            dsum += dot(fc_o4[ob4 + c4], fc_do[ob4 + c4]);
        }}
    }}
    fc_pm[li] = dsum;
    workgroupBarrier();
    var delta = 0.0;
    for (var k = 0u; k < FC_LPR; k++) {{ delta += fc_pm[gb + k]; }}
    if (q == 0u) {{
        var lse = 3.0e38;
        var del = 0.0;
        if (i < p.seq_q) {{
            lse = fc_stats2[row_id].y;
            del = delta;
            fc_stats2[row_id].x = delta;
        }}
        fc_sl[rl] = lse;
        fc_sd[rl] = del;
    }}
"
    );
    emit_stage_pair(
        w,
        c,
        "    ",
        "FC_QE",
        "qb * FC_BR",
        "p.seq_q",
        "p.num_heads",
        "h",
        "fc_q",
        "fc_do",
        "fc_ta",
        "fc_tb",
    );
    let _ = writeln!(w, "    workgroupBarrier();");
    emit_load_a(w, c, "    ", "fq", "fc_ta", 64);
    emit_load_a(w, c, "    ", "fg", "fc_tb", 64);
    let _ = writeln!(w, "    workgroupBarrier();");
    emit_zero_accs(w, c, "dq");
    let _ = write!(
        w,
        "\
    let lse_r = fc_sl[rl];
    let del_r = fc_sd[rl];

"
    );
    emit_key_loop(w, c);
    emit_stage_pair(
        w,
        c,
        "        ",
        "FC_TE",
        "k0",
        "p.seq_k",
        "p.num_kv_heads",
        "kvh",
        "fc_k",
        "fc_v",
        "fc_tb",
        "fc_tc",
    );
    let _ = writeln!(w, "        workgroupBarrier();");
    emit_tile_product(w, c, "fq", "fc_tb", 64, c.score_n_blocks(), true);
    let _ = write!(
        w,
        "\
        workgroupBarrier();
        var pr: array<f32, {ns}>;
        for (var e = 0u; e < FC_NS; e++) {{
            let c = FC_LPR * e + q;
            let kc = k0 + c;
            var pe = exp(fc_ss[rl * FC_SF + c] * scale - lse_r);
            if (i >= p.seq_q || kc >= p.seq_k || (p.causal == 1u && kc > i + p.causal_offset){seg}) {{ pe = 0.0; }}
            pr[e] = pe;
        }}
        workgroupBarrier();
",
        ns = c.ns(),
        seg = c.segment_test(SEGMENT_KEY_TEST),
    );
    emit_tile_product(w, c, "fg", "fc_tc", 64, c.score_n_blocks(), true);
    let _ = write!(
        w,
        "\
        workgroupBarrier();
        for (var e = 0u; e < FC_NS; e++) {{
            let c = FC_LPR * e + q;
            let ds = pr[e] * (fc_ss[rl * FC_SF + c] - del_r) * scale;
            if (!(abs(ds) <= FC_F16_MAX)) {{ overflow = true; }}
            fc_ta[rl * FC_SH + c] = f16(clamp(ds, -FC_F16_MAX, FC_F16_MAX));
        }}
        workgroupBarrier();
"
    );
    emit_load_a(w, c, "        ", "fd", "fc_ta", c.bc);
    emit_accum_product(w, c, "dq", "fd", "fc_tb", c.bc);
    let _ = write!(
        w,
        "\
        workgroupBarrier();
    }}
"
    );
    emit_store_accs(w, c, "dq");
    let _ = write!(
        w,
        "\
    workgroupBarrier();
    if (i < p.seq_q) {{
        let ob = ((b * p.seq_q + i) * p.num_heads + h) * 64u;
        if (rope) {{
            for (var e = 0u; e < FC_NC / 2u; e++) {{
                let c = FC_LPR * e + q;
                let g = fc_inv_rot({pos}, c, fc_ss[rl * FC_SF + c], fc_ss[rl * FC_SF + c + 32u]);
                fc_dq[ob + c] = g.x;
                fc_dq[ob + c + 32u] = g.y;
            }}
        }} else {{
            for (var e = 0u; e < FC_NC; e++) {{
                fc_dq[ob + FC_LPR * e + q] = fc_ss[rl * FC_SF + FC_LPR * e + q];
            }}
        }}
    }}
    storageBarrier();
    if (overflow) {{
        atomicAdd(&fc_overflows2[0], 1u);
        fc_dq[((b * p.seq_q + qb * FC_BR) * p.num_heads + h) * 64u] = bitcast<f32>(0x7fc00000u);
    }}
}}
",
        pos = c.rope_pos("i"),
    );
}

fn emit_bwd_dkdv(w: &mut String, c: Config) {
    let cq_stride = c.out_n_blocks() * c.frag;
    let _ = write!(
        w,
        "\
@compute @workgroup_size(128)
fn flash_coop_bwd_dkdv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {{
    let p = fc_bp;
    let kb = wg.y;
    let b = wg.z / p.num_heads;
    let h = wg.z % p.num_heads;
    let kvh = h / (p.num_heads / p.num_kv_heads);
    let warp = li / 32u;
    let rb = warp / FC_WPR;
    let wh = warp % FC_WPR;
    let rl = li / FC_LPR;
    let q = li % FC_LPR;
    let k0 = kb * FC_BR;
    let kr = k0 + rl;
    let scale = p.scale;
    let rope = (p.lse_saved & 2u) != 0u;
    let cq = wh * {cq_stride}u;
"
    );
    emit_zero_init(w, c);
    let _ = writeln!(w, "    var overflow = false;");
    emit_stage_pair(
        w,
        c,
        "    ",
        "FC_QE",
        "k0",
        "p.seq_k",
        "p.num_kv_heads",
        "kvh",
        "fc_k",
        "fc_v",
        "fc_ta",
        "fc_tb",
    );
    let _ = writeln!(w, "    workgroupBarrier();");
    emit_load_a(w, c, "    ", "fk", "fc_ta", 64);
    emit_load_a(w, c, "    ", "fv", "fc_tb", 64);
    let _ = writeln!(w, "    workgroupBarrier();");
    emit_zero_accs(w, c, "dk");
    emit_zero_accs(w, c, "dv");
    emit_query_loop(w, c);
    emit_stage_pair(
        w,
        c,
        "        ",
        "FC_TE",
        "q0",
        "p.seq_q",
        "p.num_heads",
        "h",
        "fc_q",
        "fc_do",
        "fc_tb",
        "fc_tc",
    );
    let _ = write!(
        w,
        "\
        if (li < FC_BC) {{
            var lse = 3.0e38;
            var del = 0.0;
            if (q0 + li < p.seq_q) {{
                let st = fc_stats2[(b * p.num_heads + h) * p.seq_q + q0 + li];
                del = st.x;
                lse = st.y;
            }}
            fc_sl[li] = lse;
            fc_sd[li] = del;
        }}
        workgroupBarrier();
"
    );
    emit_tile_product(w, c, "fk", "fc_tb", 64, c.score_n_blocks(), true);
    let _ = write!(
        w,
        "\
        workgroupBarrier();
        var pr: array<f32, {ns}>;
        for (var e = 0u; e < FC_NS; e++) {{
            let c = FC_LPR * e + q;
            let qc = q0 + c;
            var pe = exp(fc_ss[rl * FC_SF + c] * scale - fc_sl[c]);
            if (qc >= p.seq_q || kr >= p.seq_k || (p.causal == 1u && kr > qc + p.causal_offset){seg}) {{ pe = 0.0; }}
            pr[e] = pe;
            fc_ta[rl * FC_SH + c] = f16(pe);
        }}
        workgroupBarrier();
",
        ns = c.ns(),
        seg = c.segment_test(SEGMENT_QUERY_TEST),
    );
    emit_load_a(w, c, "        ", "fp", "fc_ta", c.bc);
    emit_accum_product(w, c, "dv", "fp", "fc_tc", c.bc);
    emit_tile_product(w, c, "fv", "fc_tc", 64, c.score_n_blocks(), true);
    let _ = write!(
        w,
        "\
        workgroupBarrier();
        for (var e = 0u; e < FC_NS; e++) {{
            let c = FC_LPR * e + q;
            let ds = pr[e] * (fc_ss[rl * FC_SF + c] - fc_sd[c]) * scale;
            if (!(abs(ds) <= FC_F16_MAX)) {{ overflow = true; }}
            fc_ta[rl * FC_SH + c] = f16(clamp(ds, -FC_F16_MAX, FC_F16_MAX));
        }}
        workgroupBarrier();
"
    );
    emit_load_a(w, c, "        ", "fd", "fc_ta", c.bc);
    emit_accum_product(w, c, "dk", "fd", "fc_tb", c.bc);
    let _ = write!(
        w,
        "\
        workgroupBarrier();
    }}

    var out_off = ((b * p.seq_k + kr) * p.num_heads + h) * 64u;
    if (p.dkv_direct == 1u) {{ out_off = ((b * p.seq_k + kr) * p.num_kv_heads + kvh) * 64u; }}
"
    );
    emit_store_accs(w, c, "dk");
    let _ = write!(
        w,
        "\
    workgroupBarrier();
    if (kr < p.seq_k) {{
        if (rope) {{
            for (var e = 0u; e < FC_NC / 2u; e++) {{
                let c = FC_LPR * e + q;
                let g = fc_inv_rot({pos}, c, fc_ss[rl * FC_SF + c], fc_ss[rl * FC_SF + c + 32u]);
                fc_dk[out_off + c] = g.x;
                fc_dk[out_off + c + 32u] = g.y;
            }}
        }} else {{
            for (var e = 0u; e < FC_NC; e++) {{
                fc_dk[out_off + FC_LPR * e + q] = fc_ss[rl * FC_SF + FC_LPR * e + q];
            }}
        }}
    }}
    workgroupBarrier();
",
        pos = c.rope_pos("kr"),
    );
    emit_store_accs(w, c, "dv");
    let _ = write!(
        w,
        "\
    workgroupBarrier();
    if (kr < p.seq_k) {{
        for (var e = 0u; e < FC_NC; e++) {{
            fc_dv[out_off + FC_LPR * e + q] = fc_ss[rl * FC_SF + FC_LPR * e + q];
        }}
    }}
    storageBarrier();
    if (overflow) {{
        atomicAdd(&fc_overflows2[0], 1u);
        var first = ((b * p.seq_k + k0) * p.num_heads + h) * 64u;
        if (p.dkv_direct == 1u) {{ first = ((b * p.seq_k + k0) * p.num_kv_heads + kvh) * 64u; }}
        fc_dk[first] = bitcast<f32>(0x7fc00000u);
    }}
}}
"
    );
}
