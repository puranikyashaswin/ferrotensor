//! Parameterized WGSL generator for all f32/f16 decode matvec kernels
//! (`[K, N]` single, `[K, N]` split-K, `[K, N]` wide column tiles, `[N, K]`
//! 128-slice, and `[N, K]` few-lanes).
//!
//! Replaces five separate `.wgsl` template files (`matvec_decode.wgsl`,
//! `matvec_decode_split.wgsl`, `matvec_decode_wide.wgsl`,
//! `matvec_decode_nk.wgsl`, and `matvec_decode_nk_lanes.wgsl`) with one
//! generator sharing bindings, row loaders, unrolled accumulation, and
//! `alpha * sum + beta * out` epilogues.

use std::fmt::Write as _;

const THREADS: u32 = 128;
const SINGLE_COLS: u32 = 16;

/// Row loader for f32 weights (shared with multirow).
pub(super) const ROW_F32: &str = "\
fn mvd_row(k: u32, n8: u32, c: u32) -> MvdRow {
    let i = (k * n8 + c) * 2u;
    return MvdRow(mvd_w[i], mvd_w[i + 1u]);
}";

/// Row loader for f16 weights packed as 8 f16 per `vec4<u32>` (shared with multirow).
pub(super) const ROW_F16: &str = "\
fn mvd_row(k: u32, n8: u32, c: u32) -> MvdRow {
    let v = mvd_w[k * n8 + c];
    return MvdRow(
        vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)),
        vec4<f32>(unpack2x16float(v.z), unpack2x16float(v.w)),
    );
}";

fn emit_bindings_and_row(w: &mut String, half_w: bool, out_name: &str) {
    let w_ty = if half_w { "vec4<u32>" } else { "vec4<f32>" };
    let row_fn = if half_w { ROW_F16 } else { ROW_F32 };
    let _ = write!(
        w,
        "\
@group(0) @binding(0) var<storage, read> mvd_x: array<f32>;
@group(0) @binding(1) var<storage, read> mvd_w: array<{w_ty}>;
@group(0) @binding(2) var<storage, read_write> {out_name}: array<f32>;
@group(0) @binding(3) var<uniform> mvd_params: vec4<u32>;

struct MvdRow {{
    first: vec4<f32>,
    second: vec4<f32>,
}}
{row_fn}
"
    );
}

/// Emits unrolled `fn {fn_name}(r, n8, c, acc)` issuing `rows` loads before FMA.
pub(super) fn emit_accumulate(fn_name: &str, rows: u32) -> String {
    let row_expr = |i: u32| {
        if i == 0 {
            "r".to_string()
        } else {
            format!("r + {i}u")
        }
    };
    let mut s = format!("fn {fn_name}(r: u32, n8: u32, c: u32, acc: MvdRow) -> MvdRow {{\n");
    for i in 0..rows {
        let _ = writeln!(s, "    let w{i} = mvd_row({}, n8, c);", row_expr(i));
    }
    s.push_str("    var a = acc.first;\n    var b = acc.second;\n");
    for i in 0..rows {
        let re = row_expr(i);
        let _ = writeln!(s, "    a = fma(vec4<f32>(mvd_x[{re}]), w{i}.first, a);");
        let _ = writeln!(s, "    b = fma(vec4<f32>(mvd_x[{re}]), w{i}.second, b);");
    }
    s.push_str("    return MvdRow(a, b);\n}\n");
    s
}

fn emit_epilogue_store(w: &mut String) {
    let _ = write!(
        w,
        "\
            let beta = bitcast<f32>(mvd_params.w);
            var o = bitcast<f32>(mvd_params.z) * sum;
            if (beta != 0.0) {{ o = o + beta * mvd_out[col]; }}
            mvd_out[col] = o;
"
    );
}

fn emit_nk_dot(w: &mut String) {
    let _ = write!(
        w,
        "\
fn mvn_dot(w: MvdRow, i: u32) -> f32 {{
    let x0 = vec4<f32>(mvd_x[i * 8u], mvd_x[i * 8u + 1u], mvd_x[i * 8u + 2u], mvd_x[i * 8u + 3u]);
    let x1 = vec4<f32>(mvd_x[i * 8u + 4u], mvd_x[i * 8u + 5u], mvd_x[i * 8u + 6u], mvd_x[i * 8u + 7u]);
    return dot(w.first, x0) + dot(w.second, x1);
}}
"
    );
}

/// Emits `matvec_decode` (`split = false`) or `matvec_decode_split` (`split = true`).
pub(super) fn single_or_split(subgroup: Option<u32>, half_w: bool, split: bool) -> String {
    let mut w = String::with_capacity(4096);
    let _ = write!(
        w,
        "const MVD_COLS: u32 = {SINGLE_COLS}u;\nconst MVD_SLICES: u32 = 64u;\n"
    );
    emit_bindings_and_row(&mut w, half_w, if split { "mvd_parts" } else { "mvd_out" });
    let slots = match subgroup {
        Some(size) => {
            let s = THREADS / size;
            let _ = writeln!(
                w,
                "var<workgroup> mvd_slots: array<f32, {}>;",
                s * SINGLE_COLS
            );
            s
        }
        None => {
            let _ = writeln!(
                w,
                "var<workgroup> mvd_raw: array<f32, {}>;\nvar<workgroup> mvd_slots: array<f32, {}>;",
                THREADS * 8,
                8 * SINGLE_COLS
            );
            8
        }
    };
    w.push_str(&emit_accumulate("mvd_accumulate4", 4));
    let entry = if split {
        "matvec_decode_split"
    } else {
        "matvec_decode"
    };
    let nwg_arg = if split {
        ""
    } else {
        "    @builtin(num_workgroups) nwg: vec3<u32>,\n"
    };
    let sg_args = if subgroup.is_some() {
        "    @builtin(subgroup_invocation_id) sg_id: u32,\n    @builtin(subgroup_id) sg_index: u32,\n"
    } else {
        ""
    };
    let _ = write!(
        w,
        "\
@compute @workgroup_size(128, 1, 1)
fn {entry}(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
{nwg_arg}{sg_args}) {{
    let k = mvd_params.x;
    let n = mvd_params.y;
    let n8 = n >> 3u;
    let block = lid & 1u;
    let slice = lid >> 1u;
"
    );
    if split {
        let _ = write!(
            w,
            "\
    let col0 = wg.x * MVD_COLS;
    let c = (col0 >> 3u) + block;
    let lo = wg.y * mvd_params.z;
    let hi = min(k, lo + mvd_params.z);
    var acc = MvdRow(vec4<f32>(0.0), vec4<f32>(0.0));
    if (c < n8) {{
        for (var g = slice; lo + g * 4u < hi; g += MVD_SLICES) {{
            let r = lo + g * 4u;
            if (r + 4u <= hi) {{
                acc = mvd_accumulate4(r, n8, c, acc);
            }} else {{
                for (var j = 0u; r + j < hi; j++) {{
                    let w = mvd_row(r + j, n8, c);
                    let xj = vec4<f32>(mvd_x[r + j]);
                    acc = MvdRow(fma(xj, w.first, acc.first), fma(xj, w.second, acc.second));
                }}
            }}
        }}
    }}
"
        );
    } else {
        let _ = write!(
            w,
            "\
    let col0 = (wg.x + wg.y * nwg.x) * MVD_COLS;
    let c = (col0 >> 3u) + block;
    var acc = MvdRow(vec4<f32>(0.0), vec4<f32>(0.0));
    if (c < n8) {{
        for (var g = slice; g * 4u < k; g += MVD_SLICES) {{
            let r = g * 4u;
            if (r + 4u <= k) {{
                acc = mvd_accumulate4(r, n8, c, acc);
            }} else {{
                for (var j = 0u; r + j < k; j++) {{
                    let w = mvd_row(r + j, n8, c);
                    let xj = vec4<f32>(mvd_x[r + j]);
                    acc = MvdRow(fma(xj, w.first, acc.first), fma(xj, w.second, acc.second));
                }}
            }}
        }}
    }}
"
        );
    }
    if subgroup.is_some() {
        let _ = write!(
            w,
            "\
    let odd = block == 1u;
    let zero = vec4<f32>(0.0);
    let lo_first = subgroupAdd(select(acc.first, zero, odd));
    let lo_second = subgroupAdd(select(acc.second, zero, odd));
    let hi_first = subgroupAdd(select(zero, acc.first, odd));
    let hi_second = subgroupAdd(select(zero, acc.second, odd));
    if (sg_id == 0u) {{
        let slot = sg_index * MVD_COLS;
        mvd_slots[slot] = lo_first.x;
        mvd_slots[slot + 1u] = lo_first.y;
        mvd_slots[slot + 2u] = lo_first.z;
        mvd_slots[slot + 3u] = lo_first.w;
        mvd_slots[slot + 4u] = lo_second.x;
        mvd_slots[slot + 5u] = lo_second.y;
        mvd_slots[slot + 6u] = lo_second.z;
        mvd_slots[slot + 7u] = lo_second.w;
        mvd_slots[slot + 8u] = hi_first.x;
        mvd_slots[slot + 9u] = hi_first.y;
        mvd_slots[slot + 10u] = hi_first.z;
        mvd_slots[slot + 11u] = hi_first.w;
        mvd_slots[slot + 12u] = hi_second.x;
        mvd_slots[slot + 13u] = hi_second.y;
        mvd_slots[slot + 14u] = hi_second.z;
        mvd_slots[slot + 15u] = hi_second.w;
    }}
"
        );
    } else {
        let _ = write!(
            w,
            "\
    let base = lid * 8u;
    mvd_raw[base] = acc.first.x;
    mvd_raw[base + 1u] = acc.first.y;
    mvd_raw[base + 2u] = acc.first.z;
    mvd_raw[base + 3u] = acc.first.w;
    mvd_raw[base + 4u] = acc.second.x;
    mvd_raw[base + 5u] = acc.second.y;
    mvd_raw[base + 6u] = acc.second.z;
    mvd_raw[base + 7u] = acc.second.w;
    workgroupBarrier();
    {{
        let q = lid & 15u;
        let part = lid >> 4u;
        var total = 0.0;
        for (var u = 0u; u < 8u; u++) {{
            let slice_of_part = part * 8u + u;
            total += mvd_raw[((q >> 3u) + 2u * slice_of_part) * 8u + (q & 7u)];
        }}
        mvd_slots[part * MVD_COLS + q] = total;
    }}
"
        );
    }
    let _ = write!(
        w,
        "\
    workgroupBarrier();
    if (lid < MVD_COLS) {{
        var sum = 0.0;
        for (var i = 0u; i < {slots}u; i++) {{
            sum += mvd_slots[i * MVD_COLS + lid];
        }}
        let col = col0 + lid;
        if (col < n) {{
"
    );
    if split {
        w.push_str("            mvd_parts[wg.y * n + col] = sum;\n");
    } else {
        emit_epilogue_store(&mut w);
    }
    w.push_str("        }\n    }\n}\n");
    w
}

/// Emits `matvec_decode_wide` for `(cols, lanes, rows, stride, parts)` and `half_w`.
pub(super) fn wide(
    cols: u32,
    lanes: u32,
    rows: u32,
    stride: u32,
    parts: u32,
    half_w: bool,
) -> String {
    let mut w = String::with_capacity(4096);
    let _ = write!(
        w,
        "\
const MVW_COLS: u32 = {cols}u;
const MVW_LANES: u32 = {lanes}u;
const MVW_ROWS: u32 = {rows}u;
const MVW_STRIDE: u32 = {stride}u;
const MVW_PARTS: u32 = {parts}u;
"
    );
    emit_bindings_and_row(&mut w, half_w, "mvd_out");
    w.push_str(
        "var<workgroup> mvd_raw: array<f32, 1024>;\nvar<workgroup> mvd_slots: array<f32, 128>;\n",
    );
    w.push_str(&emit_accumulate("mvd_accumulate", rows));
    let _ = write!(
        w,
        "\
@compute @workgroup_size(128, 1, 1)
fn matvec_decode_wide(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let k = mvd_params.x;
    let n = mvd_params.y;
    let n8 = n >> 3u;
    let lane = lid & (MVW_LANES - 1u);
    let slice = lid / MVW_LANES;
    let col0 = (wg.x + wg.y * nwg.x) * MVW_COLS;
    let c = (col0 >> 3u) + lane;
    var acc = MvdRow(vec4<f32>(0.0), vec4<f32>(0.0));
    if (c < n8) {{
        let full = (k / MVW_STRIDE) * MVW_STRIDE;
        for (var base = 0u; base < full; base += MVW_STRIDE) {{
            acc = mvd_accumulate(base + slice * MVW_ROWS, n8, c, acc);
        }}
        for (var r = full + slice * MVW_ROWS; r < k; r += MVW_STRIDE) {{
            for (var j = 0u; j < MVW_ROWS && r + j < k; j++) {{
                let w = mvd_row(r + j, n8, c);
                let xj = vec4<f32>(mvd_x[r + j]);
                acc = MvdRow(fma(xj, w.first, acc.first), fma(xj, w.second, acc.second));
            }}
        }}
    }}
    let base8 = lid * 8u;
    mvd_raw[base8] = acc.first.x;
    mvd_raw[base8 + 1u] = acc.first.y;
    mvd_raw[base8 + 2u] = acc.first.z;
    mvd_raw[base8 + 3u] = acc.first.w;
    mvd_raw[base8 + 4u] = acc.second.x;
    mvd_raw[base8 + 5u] = acc.second.y;
    mvd_raw[base8 + 6u] = acc.second.z;
    mvd_raw[base8 + 7u] = acc.second.w;
    workgroupBarrier();
    {{
        let q = lid & (MVW_COLS - 1u);
        let part = lid / MVW_COLS;
        var total = 0.0;
        for (var u = 0u; u < 8u; u++) {{
            let s = part * 8u + u;
            total += mvd_raw[(s * MVW_LANES + (q >> 3u)) * 8u + (q & 7u)];
        }}
        mvd_slots[part * MVW_COLS + q] = total;
    }}
    workgroupBarrier();
    if (lid < MVW_COLS) {{
        var sum = 0.0;
        for (var i = 0u; i < MVW_PARTS; i++) {{
            sum += mvd_slots[i * MVW_COLS + lid];
        }}
        let col = col0 + lid;
        if (col < n) {{
"
    );
    emit_epilogue_store(&mut w);
    w.push_str("        }\n    }\n}\n");
    w
}

/// Emits `matvec_decode_nk` for `[N, K]` weights (128 threads over 4 columns).
pub(super) fn nk(half_w: bool) -> String {
    let mut w = String::with_capacity(4096);
    w.push_str("const MVN_COLS: u32 = 4u;\nconst MVN_THREADS: u32 = 128u;\n");
    emit_bindings_and_row(&mut w, half_w, "mvd_out");
    w.push_str(
        "var<workgroup> mvn_raw: array<f32, 512>;\nvar<workgroup> mvn_mid: array<f32, 128>;\nvar<workgroup> mvn_top: array<f32, 16>;\n",
    );
    emit_nk_dot(&mut w);
    let _ = write!(
        w,
        "\
@compute @workgroup_size(128, 1, 1)
fn matvec_decode_nk(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let k8 = mvd_params.x >> 3u;
    let n = mvd_params.y;
    let col0 = (wg.x + wg.y * nwg.x) * MVN_COLS;
    let last = n - 1u;
    let c0 = min(col0, last);
    let c1 = min(col0 + 1u, last);
    let c2 = min(col0 + 2u, last);
    let c3 = min(col0 + 3u, last);
    var s = vec4<f32>(0.0);
    let pairs = k8 / (2u * MVN_THREADS);
    for (var t = 0u; t < pairs; t++) {{
        let i0 = t * 2u * MVN_THREADS + lid;
        let i1 = i0 + MVN_THREADS;
        let a0 = mvd_row(c0, k8, i0);
        let a1 = mvd_row(c1, k8, i0);
        let a2 = mvd_row(c2, k8, i0);
        let a3 = mvd_row(c3, k8, i0);
        let b0 = mvd_row(c0, k8, i1);
        let b1 = mvd_row(c1, k8, i1);
        let b2 = mvd_row(c2, k8, i1);
        let b3 = mvd_row(c3, k8, i1);
        s += vec4<f32>(mvn_dot(a0, i0), mvn_dot(a1, i0), mvn_dot(a2, i0), mvn_dot(a3, i0));
        s += vec4<f32>(mvn_dot(b0, i1), mvn_dot(b1, i1), mvn_dot(b2, i1), mvn_dot(b3, i1));
    }}
    for (var i = pairs * 2u * MVN_THREADS + lid; i < k8; i += MVN_THREADS) {{
        s += vec4<f32>(
            mvn_dot(mvd_row(c0, k8, i), i),
            mvn_dot(mvd_row(c1, k8, i), i),
            mvn_dot(mvd_row(c2, k8, i), i),
            mvn_dot(mvd_row(c3, k8, i), i),
        );
    }}
    mvn_raw[lid * 4u] = s.x;
    mvn_raw[lid * 4u + 1u] = s.y;
    mvn_raw[lid * 4u + 2u] = s.z;
    mvn_raw[lid * 4u + 3u] = s.w;
    workgroupBarrier();
    {{
        let j = lid & 3u;
        let p = lid >> 2u;
        var total = 0.0;
        for (var u = 0u; u < 4u; u++) {{
            total += mvn_raw[(p * 4u + u) * 4u + j];
        }}
        mvn_mid[p * 4u + j] = total;
    }}
    workgroupBarrier();
    if (lid < 16u) {{
        let j = lid & 3u;
        let q = lid >> 2u;
        var total = 0.0;
        for (var u = 0u; u < 8u; u++) {{
            total += mvn_mid[(q * 8u + u) * 4u + j];
        }}
        mvn_top[q * 4u + j] = total;
    }}
    workgroupBarrier();
    if (lid < MVN_COLS) {{
        var sum = 0.0;
        for (var q = 0u; q < 4u; q++) {{
            sum += mvn_top[q * 4u + lid];
        }}
        let col = col0 + lid;
        if (col < n) {{
"
    );
    emit_epilogue_store(&mut w);
    w.push_str("        }\n    }\n}\n");
    w
}

/// Emits `matvec_decode_nk_lanes` for `[N, K]` f16 weights with `lanes` threads per column.
pub(super) fn nk_lanes(lanes: u32) -> String {
    let mut w = String::with_capacity(2048);
    let _ = write!(
        w,
        "const MVL_LANES: u32 = {lanes}u;\nconst MVL_COLS: u32 = 128u / MVL_LANES;\n"
    );
    emit_bindings_and_row(&mut w, true, "mvd_out");
    w.push_str("var<workgroup> mvl_raw: array<f32, 128>;\n");
    emit_nk_dot(&mut w);
    let _ = write!(
        w,
        "\
@compute @workgroup_size(128, 1, 1)
fn matvec_decode_nk_lanes(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {{
    let k8 = mvd_params.x >> 3u;
    let n = mvd_params.y;
    let lane = lid % MVL_LANES;
    let slot = lid / MVL_LANES;
    let col0 = (wg.x + wg.y * nwg.x) * MVL_COLS;
    let c = min(col0 + slot, n - 1u);
    var s = 0.0;
    let quad = 4u * MVL_LANES;
    let full = (k8 / quad) * quad;
    for (var base = 0u; base < full; base += quad) {{
        let i0 = base + lane;
        let w0 = mvd_row(c, k8, i0);
        let w1 = mvd_row(c, k8, i0 + MVL_LANES);
        let w2 = mvd_row(c, k8, i0 + 2u * MVL_LANES);
        let w3 = mvd_row(c, k8, i0 + 3u * MVL_LANES);
        s += (mvn_dot(w0, i0) + mvn_dot(w1, i0 + MVL_LANES))
            + (mvn_dot(w2, i0 + 2u * MVL_LANES) + mvn_dot(w3, i0 + 3u * MVL_LANES));
    }}
    for (var i = full + lane; i < k8; i += MVL_LANES) {{
        s += mvn_dot(mvd_row(c, k8, i), i);
    }}
    mvl_raw[lid] = s;
    workgroupBarrier();
    if (lid < MVL_COLS) {{
        var sum = 0.0;
        for (var u = 0u; u < MVL_LANES; u++) {{
            sum += mvl_raw[lid * MVL_LANES + u];
        }}
        let col = col0 + lid;
        if (col < n) {{
"
    );
    emit_epilogue_store(&mut w);
    w.push_str("        }\n    }\n}\n");
    w
}
