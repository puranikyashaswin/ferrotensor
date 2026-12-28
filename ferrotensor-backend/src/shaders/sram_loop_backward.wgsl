// The backward persistent loop, with memory constant in K. For k = K - 1 down
// to 0 a workgroup gets h_k and the linear outputs a_k and g_k, takes the local
// gradients of step k, adds the weight gradients into its own slice of sl_part
// and passes lambda, the gradient of the state, back. One dispatch of
// `sram_loop_reduce` then adds the slices into the weight gradients.
//
// The `saved` kernel reads h_k, a_k and g_k from what the training forward
// wrote, for K up to SAVED; where the factors of every step fit in workgroup
// memory, it writes each weight gradient once a chunk, after the last step,
// instead of once a step. The other stores no state per step: h0 comes from
// storage, up to SLOTS later states are kept in workgroup memory, the rest are
// recomputed with the forward's own step (sram_loop_common.wgsl), and a_k and
// g_k are taken again.

struct SlLoop {
    rows: u32,
    steps: u32,
    eps: f32,
    stride: u32,      // steps between the kept states
    slices: u32,      // workgroups of the dispatch, one slice of sl_part each
    chunk_first: u32, // this dispatch runs the chunks [chunk_first, chunk_end)
    chunk_end: u32,
    clear: u32,       // 1 in the first dispatch, where the slices start empty
}
@group(0) @binding(0) var<uniform> sl_p: SlLoop;
@group(0) @binding(7) var<storage, read> sl_dy: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> sl_dh: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> sl_part: array<vec4<f32>>;
//#saved
@group(0) @binding(10) var<storage, read> sl_saved: array<vec4<f32>>;
//#end

//#slots
var<workgroup> w_ck: array<vec4<f32>, SLOTS * R * H4>;
//#end
var<workgroup> w_lam: array<vec4<f32>, R * H4>;
//#once
// The factors of the weight gradients of every step: the normed rows and the
// gradients of the linear outputs of step k start at sl_place(k). ds is summed
// into w_ds step by step.
var<workgroup> w_nk: array<vec4<f32>, SAVED * R * H4>;
var<workgroup> w_da: array<vec4<f32>, SAVED * R * H4>;
//#gated
var<workgroup> w_dg: array<vec4<f32>, SAVED * R * H4>;
//#end
var<workgroup> w_ds: array<vec4<f32>, H4>;
//#end
//#stepwise
var<workgroup> w_da: array<vec4<f32>, R * H4>;
//#gated
var<workgroup> w_dg: array<vec4<f32>, R * H4>;
//#end
//#end
//#perrow
var<workgroup> w_dot: array<f32, R>;
//#end
//#spread
// One part of a row's sum from each lane that takes one.
var<workgroup> w_part: array<f32, WG>;
//#end

// A slice of sl_part, in vec4s: dW, (dWg,) ds, db, (dbg). The host splits it
// the same way for sram_loop_reduce.
const AT_DWG: u32 = H * H4;
//#gated
const AT_DS: u32 = 2u * H * H4;
//#end
//#plain
const AT_DS: u32 = H * H4;
//#end
const AT_DB: u32 = AT_DS + H4;
const AT_DBG: u32 = AT_DB + H4;
//#gated
const SLICE: u32 = AT_DBG + H4;
//#end
//#plain
const SLICE: u32 = AT_DB + H4;
//#end

// Zeroes this workgroup's slice, each element by the lane that adds to it.
fn sl_zero(lane: u32, at: u32) {
    for (var q = lane; q < H * H4; q += WG) {
        sl_part[at + q] = vec4<f32>(0.0);
//#gated
        sl_part[at + AT_DWG + q] = vec4<f32>(0.0);
//#end
    }
    for (var j = lane; j < H4; j += WG) {
        sl_part[at + AT_DS + j] = vec4<f32>(0.0);
        sl_part[at + AT_DB + j] = vec4<f32>(0.0);
//#gated
        sl_part[at + AT_DBG + j] = vec4<f32>(0.0);
//#end
    }
}

// Where step k's factors start in w_da and w_dg: each step has its own place
// where they are summed once, else every step uses the first.
fn sl_place(k: u32) -> u32 {
//#once
    return k * R * H4;
//#end
//#stepwise
    return 0u;
//#end
}

// Adds into the slice dW[i, j] += sum over rows of n[r, i] da[r, j] and
// db[j] += sum over rows of da[r, j], and the same for the gate: of this step,
// or of every step of the chunk where they are written once, ds with them.
fn sl_sums(lane: u32, at: u32, rows: u32) {
//#once
    let steps = sl_p.steps;
//#end
//#stepwise
    let steps = 1u;
//#end
    for (var q = lane; q < H * H4; q += WG) {
        let i = q / H4;
        let j = q % H4;
        var dw = vec4<f32>(0.0);
//#gated
        var dwg = vec4<f32>(0.0);
//#end
        for (var k = 0u; k < steps; k++) {
            for (var r = 0u; r < rows; r++) {
                let e = sl_place(k) + r * H4;
//#once
                let n = w_nk[e + i / 4u][i % 4u];
//#end
//#stepwise
                let n = w_n[e + i / 4u][i % 4u];
//#end
                dw += n * w_da[e + j];
//#gated
                dwg += n * w_dg[e + j];
//#end
            }
        }
        sl_part[at + q] += dw;
//#gated
        sl_part[at + AT_DWG + q] += dwg;
//#end
    }
    for (var j = lane; j < H4; j += WG) {
        var db = vec4<f32>(0.0);
//#gated
        var dbg = vec4<f32>(0.0);
//#end
        for (var k = 0u; k < steps; k++) {
            for (var r = 0u; r < rows; r++) {
                let e = sl_place(k) + r * H4;
                db += w_da[e + j];
//#gated
                dbg += w_dg[e + j];
//#end
            }
        }
        sl_part[at + AT_DB + j] += db;
//#gated
        sl_part[at + AT_DBG + j] += dbg;
//#end
//#once
        sl_part[at + AT_DS + j] += w_ds[j];
//#end
    }
}

// One part of element e of dn = da W^T (+ dg Wg^T): four columns i of one
// row, from the da and dg of the step that start at `place`. The parts
// 0 .. share - 1 add up to the element.
fn sl_pull(place: u32, e: u32, part: u32, share: u32) -> vec4<f32> {
    let row = place + (e / H4) * H4;
    let i = (e % H4) * 4u;
    var dn = vec4<f32>(0.0);
    for (var j = part; j < H4; j += share) {
        let at = i * H4 + j;
        let da = w_da[row + j];
        dn += vec4<f32>(dot(sl_w[at], da), dot(sl_w[at + H4], da), dot(sl_w[at + 2u * H4], da), dot(sl_w[at + 3u * H4], da));
//#gated
        let dg = w_dg[row + j];
        dn += vec4<f32>(dot(sl_gw[at], dg), dot(sl_gw[at + H4], dg), dot(sl_gw[at + 2u * H4], dg), dot(sl_gw[at + 3u * H4], dg));
//#end
    }
    return dn;
}

// a and g of step k for element e of the chunk whose rows start at `base`:
// saved by the forward, or taken again from the normed rows.
fn sl_linear(e: u32, k: u32, base: u32) -> SlUpdate {
//#saved
    let place = sl_p.rows * H4;
    let at = (k * KINDS + 1u) * place + base + e;
    var u = SlUpdate(sl_saved[at], vec4<f32>(0.0));
//#gated
    u.g = sl_saved[at + place];
//#end
    return u;
//#end
//#unsaved
    return sl_products(e);
//#end
}

//#spread
// The factor of `row` from the `parts` sums of squares that w_part holds.
fn sl_factor(row: u32, rows: u32, parts: u32, eps: f32) -> f32 {
    var squares = 0.0;
    for (var t = 0u; t < parts; t++) {
        squares += w_part[t * rows + row];
    }
    return 1.0 / sqrt(squares / f32(H) + eps);
}

// What sl_norm does, with `parts` lanes summing the squares of each row.
fn sl_norm_spread(lane: u32, rows: u32, parts: u32, eps: f32) {
    if lane < rows * parts {
        let row = (lane % rows) * H4;
        var squares = 0.0;
        for (var j = lane / rows; j < H4; j += parts) {
            let v = w_h[row + j];
            squares += dot(v, v);
        }
        w_part[lane] = squares;
    }
    workgroupBarrier();
    if lane < rows {
        w_m[lane] = sl_factor(lane, rows, parts, eps);
    }
    for (var e = lane; e < rows * H4; e += WG) {
        w_n[e] = w_h[e] * sl_factor(e / H4, rows, parts, eps) * sl_s[e % H4];
    }
    workgroupBarrier();
}
//#end

// The backward of step k, whose input state is in w_h: lambda (w_lam) goes
// from the gradient of its output to the gradient of its input, and the
// weight gradients join the slice.
fn sl_step_back(lane: u32, at: u32, rows: u32, base: u32, k: u32) {
    let size = rows * H4;
    let place = sl_place(k);
//#perrow
    sl_norm(lane, rows, sl_p.eps);
//#end
//#spread
    // Lanes that sum one row together.
    let parts = clamp(WG / rows, 1u, H4);
    sl_norm_spread(lane, rows, parts, sl_p.eps);
//#end
    // da and dg: the gradients of the two linear outputs.
    for (var e = lane; e < size; e += WG) {
        let u = sl_linear(e, k, base);
        let dz = loop_back(w_lam[e], sl_input(u));
//#once
        w_nk[place + e] = w_n[e];
//#end
//#gated
        w_da[place + e] = dz * sl_silu(u.g);
        w_dg[place + e] = dz * sl_silu_slope(u.g) * u.a;
//#end
//#plain
        w_da[place + e] = dz;
//#end
    }
    workgroupBarrier();
//#stepwise
    sl_sums(lane, at, rows);
    workgroupBarrier();
//#end
    // dn takes over w_n and q = m h takes over w_h: neither the normed rows
    // nor the state is needed again. Where the rows of a chunk have fewer
    // elements than the group has lanes, `share` lanes take a part of each
    // element of dn, and its owner adds the parts.
    let share = clamp(min(WG, R * H4) / size, 1u, H4);
    for (var l = lane; l < size * share; l += WG) {
        w_n[l] = sl_pull(place, l % size, l / size, share);
    }
    for (var e = lane; e < size; e += WG) {
        w_h[e] *= w_m[e / H4];
    }
    workgroupBarrier();
    if share > 1u {
        for (var e = lane; e < size; e += WG) {
            var dn = w_n[e];
            for (var t = 1u; t < share; t++) {
                dn += w_n[t * size + e];
            }
            w_n[e] = dn;
        }
        workgroupBarrier();
    }
    // ds[j] += sum over rows of q dn, and each row's sum of s q dn.
    for (var j = lane; j < H4; j += WG) {
        var ds = vec4<f32>(0.0);
        for (var r = 0u; r < rows; r++) {
            ds += w_h[r * H4 + j] * w_n[r * H4 + j];
        }
//#once
        w_ds[j] += ds;
//#end
//#stepwise
        sl_part[at + AT_DS + j] += ds;
//#end
    }
//#perrow
    if lane < rows {
        var sqdn = 0.0;
        for (var j = 0u; j < H4; j++) {
            sqdn += dot(sl_s[j] * w_h[lane * H4 + j], w_n[lane * H4 + j]);
        }
        w_dot[lane] = sqdn;
    }
//#end
//#spread
    if lane < rows * parts {
        let row = (lane % rows) * H4;
        var sqdn = 0.0;
        for (var j = lane / rows; j < H4; j += parts) {
            sqdn += dot(sl_s[j] * w_h[row + j], w_n[row + j]);
        }
        w_part[lane] = sqdn;
    }
//#end
    workgroupBarrier();
    // dh = m (s dn - q sum(s q dn) / H), plus lambda itself if residual. A
    // compiler may regroup the factors of one product (Metal compiles with
    // fast math), and m^3 is below f32 for rows of about 4e12 and more: as
    // m (m h) (m sum(s h dn)) / H the second term came out as 0 on Apple
    // silicon. Here q and the sum come from memory, so a product holds one m,
    // or two if q is forwarded, and m^2 is a normal f32 for every row whose
    // sum of squares f32 holds.
    for (var e = lane; e < size; e += WG) {
        let r = e / H4;
//#perrow
        let sqdn = w_dot[r];
//#end
//#spread
        var sqdn = 0.0;
        for (var t = 0u; t < parts; t++) {
            sqdn += w_part[t * rows + r];
        }
//#end
        let dh = w_m[r] * (sl_s[e % H4] * w_n[e] - w_h[e] * sqdn / f32(H));
        w_lam[e] = select(dh, w_lam[e] + dh, RESIDUAL);
    }
}

//#unsaved
// Puts the kept state of `slot` (the input of step slot * stride) into w_h.
fn sl_reload(lane: u32, size: u32, base: u32, slot: u32) {
//#slots
    if slot > 0u {
        for (var e = lane; e < size; e += WG) {
            w_h[e] = w_ck[(slot - 1u) * R * H4 + e];
        }
        return;
    }
//#end
    for (var e = lane; e < size; e += WG) {
        w_h[e] = sl_h[base + e];
    }
}
//#end

// Back-propagates the rows of one chunk into this workgroup's slice.
fn sl_chunk(lane: u32, at: u32, chunk: u32) {
    let first = chunk * R;
    let rows = min(R, sl_p.rows - first);
    let size = rows * H4;
    let base = first * H4;
//#unsaved
    let eps = sl_p.eps;
    let stride = sl_p.stride;
//#end
    for (var e = lane; e < size; e += WG) {
        w_lam[e] = sl_dy[base + e];
    }
//#once
    // Each element of w_ds is added to by its own lane only.
    for (var j = lane; j < H4; j += WG) {
        w_ds[j] = vec4<f32>(0.0);
    }
//#end
//#slots
    // Keeps the inputs of steps stride, 2 stride, ... below K.
    sl_reload(lane, size, base, 0u);
    workgroupBarrier();
    let kept = (sl_p.steps - 1u) / stride;
    for (var s = 0u; s < kept; s++) {
        for (var t = 0u; t < stride; t++) {
            sl_step(lane, rows, eps);
        }
        for (var e = lane; e < size; e += WG) {
            w_ck[s * R * H4 + e] = w_h[e];
        }
    }
//#end
    for (var i = 0u; i < sl_p.steps; i++) {
        let k = sl_p.steps - 1u - i;
//#saved
        let h_k = k * KINDS * sl_p.rows * H4 + base;
        for (var e = lane; e < size; e += WG) {
            w_h[e] = sl_saved[h_k + e];
        }
        workgroupBarrier();
//#end
//#unsaved
        let slot = k / stride;
        sl_reload(lane, size, base, slot);
        workgroupBarrier();
        for (var t = slot * stride; t < k; t++) {
            sl_step(lane, rows, eps);
        }
//#end
        sl_step_back(lane, at, rows, base, k);
    }
//#once
    sl_sums(lane, at, rows);
//#end
    for (var e = lane; e < size; e += WG) {
        sl_dh[base + e] = w_lam[e];
    }
}

@compute @workgroup_size(WG)
fn sram_loop_backward(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) id: vec3<u32>,
    @builtin(num_workgroups) count: vec3<u32>,
) {
    let slice_id = id.x + id.y * count.x;
    if slice_id >= sl_p.slices {
        return;
    }
    let at = slice_id * SLICE;
    if sl_p.clear == 1u {
        sl_zero(lane, at);
    }
    // Chunk c goes to slice c % slices in every dispatch, so each slice adds
    // its chunks in the same order however they are split into dispatches.
    let ahead = sl_p.chunk_first % sl_p.slices;
    let skip = (slice_id + sl_p.slices - ahead) % sl_p.slices;
    for (var c = sl_p.chunk_first + skip; c < sl_p.chunk_end; c += sl_p.slices) {
        sl_chunk(lane, at, c);
    }
}

// The sums: binding 1 holds `slices` slices of SLICE vec4s, and one dispatch
// adds them into the gradient of each weight, at the places AT_* name.
@group(0) @binding(0) var<uniform> sl_r: vec4<u32>; // x = slices
@group(0) @binding(1) var<storage, read> sl_sum_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> sl_sum_w: array<vec4<f32>>;
//#gated
@group(0) @binding(3) var<storage, read_write> sl_sum_wg: array<vec4<f32>>;
//#end
@group(0) @binding(4) var<storage, read_write> sl_sum_s: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> sl_sum_b: array<vec4<f32>>;
//#gated
@group(0) @binding(6) var<storage, read_write> sl_sum_bg: array<vec4<f32>>;
//#end

@compute @workgroup_size(WG)
fn sram_loop_reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) count: vec3<u32>,
) {
    let q = gid.x + gid.y * count.x * WG;
    if q >= SLICE {
        return;
    }
    var acc = vec4<f32>(0.0);
    for (var s = 0u; s < sl_r.x; s++) {
        acc += sl_sum_in[s * SLICE + q];
    }
    if q >= AT_DB {
//#gated
        if q >= AT_DBG {
            sl_sum_bg[q - AT_DBG] = acc;
            return;
        }
//#end
        sl_sum_b[q - AT_DB] = acc;
    } else if q >= AT_DS {
        sl_sum_s[q - AT_DS] = acc;
    } else {
//#gated
        if q >= AT_DWG {
            sl_sum_wg[q - AT_DWG] = acc;
            return;
        }
//#end
        sl_sum_w[q] = acc;
    }
}
