// The recursive step both kernels of the persistent loop run, with the state
// kept in workgroup memory: norm, linear or gated update, activation.
//
// A workgroup owns R consecutive rows of the state. An element of the
// workgroup arrays is four columns of one row, e = row * H4 + j, and lane
// `lane` owns the elements e = lane, lane + WG, ... Only its owner writes an
// element, and a workgroupBarrier separates every write from the reads of
// other lanes.
//
// Generated in front of this file (engine/sram_loop.rs): H (row width, a
// multiple of 4), H4 = H / 4, R (rows per workgroup), WG (lanes), RESIDUAL,
// SAVED (the steps a training forward saves), KINDS (what it saves of each: h,
// a and, gated, g), and the activation `loop_act` with its backward
// `loop_back`. Lines from a `//#gated`, `//#plain`, `//#slots`, `//#saved`,
// `//#unsaved`, `//#once`, `//#stepwise`, `//#spread` or `//#perrow` marker to
// its `//#end` are kept only for the matching kernel; the blocks nest.
//
// The saved steps are one buffer of SAVED x KINDS places, each a state-sized
// block of every row of the call: h, a and g of step k are the places
// k * KINDS, k * KINDS + 1 and k * KINDS + 2.

@group(0) @binding(1) var<storage, read> sl_h: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> sl_s: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> sl_w: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> sl_b: array<vec4<f32>>;
//#gated
@group(0) @binding(5) var<storage, read> sl_gw: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> sl_gb: array<vec4<f32>>;
//#end

var<workgroup> w_h: array<vec4<f32>, R * H4>;
var<workgroup> w_n: array<vec4<f32>, R * H4>;
var<workgroup> w_m: array<f32, R>;

// The activations, as the ordinary kernels compute them.
fn sl_sigmoid(x: vec4<f32>) -> vec4<f32> {
    return 1.0 / (1.0 + exp(-x));
}

fn sl_silu(x: vec4<f32>) -> vec4<f32> {
    return x * sl_sigmoid(x);
}

fn sl_silu_slope(x: vec4<f32>) -> vec4<f32> {
    let s = sl_sigmoid(x);
    return s * (1.0 + x * (1.0 - s));
}

fn sl_relu(x: vec4<f32>) -> vec4<f32> {
    return max(vec4<f32>(0.0), x);
}

// tanh through exp: the built-in is much less accurate on some backends.
fn sl_tanh(x: vec4<f32>) -> vec4<f32> {
    let x2 = x * x;
    let series = x * (1.0 - x2 * (1.0 / 3.0 - x2 * (2.0 / 15.0)));
    let e = exp(-2.0 * abs(x));
    let ratio = sign(x) * (1.0 - e) / (1.0 + e);
    return select(ratio, series, abs(x) < vec4<f32>(0.0625));
}

fn sl_gelu_tanh(x: vec4<f32>) -> vec4<f32> {
    let xc = clamp(x, vec4<f32>(-50.0), vec4<f32>(50.0));
    return 0.5 * x * (1.0 + sl_tanh(0.7978845608028654 * (xc + 0.044715 * xc * xc * xc)));
}

fn sl_gelu_tanh_slope(x: vec4<f32>) -> vec4<f32> {
    let xc = clamp(x, vec4<f32>(-50.0), vec4<f32>(50.0));
    let t = sl_tanh(0.7978845608028654 * (xc + 0.044715 * xc * xc * xc));
    let dt = (1.0 - t * t) * 0.7978845608028654 * (1.0 + 3.0 * 0.044715 * xc * xc);
    return 0.5 * (1.0 + t) + 0.5 * x * dt;
}

// The standard normal CDF behind the exact GELU.
fn sl_phi(x: vec4<f32>) -> vec4<f32> {
    let z = abs(x) * 0.7071067811865476;
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t);
    let tail = 0.5 * poly * exp(-z * z);
    return select(tail, 1.0 - tail, x >= vec4<f32>(0.0));
}

fn sl_gelu_erf(x: vec4<f32>) -> vec4<f32> {
    return x * sl_phi(x);
}

fn sl_gelu_erf_slope(x: vec4<f32>) -> vec4<f32> {
    return sl_phi(x) + x * (0.3989422804014327 * exp(-0.5 * x * x));
}

// RMSNorm of every row of w_h into w_n; each row's factor stays in w_m.
fn sl_norm(lane: u32, rows: u32, eps: f32) {
    if lane < rows {
        var squares = 0.0;
        for (var j = 0u; j < H4; j++) {
            let v = w_h[lane * H4 + j];
            squares += dot(v, v);
        }
        w_m[lane] = 1.0 / sqrt(squares / f32(H) + eps);
    }
    workgroupBarrier();
    for (var e = lane; e < rows * H4; e += WG) {
        w_n[e] = w_h[e] * w_m[e / H4] * sl_s[e % H4];
    }
    workgroupBarrier();
}

struct SlUpdate {
    a: vec4<f32>,
    g: vec4<f32>,
}

// The linear part of element e from the normed rows: a = n W + b and, with a
// gate, g = n Wg + bg, four columns of one row. Each weight is read once per
// row. Every component of n has a sum of its own and its products are fused where
// the device can: adding each group of four products to one sum had 1.33 times
// the error of the ordinary matmul on DX12.
fn sl_products(e: u32) -> SlUpdate {
    let row = (e / H4) * H4;
    let j = e % H4;
    var a: array<vec4<f32>, 4>;
//#gated
    var g: array<vec4<f32>, 4>;
//#end
    for (var i = 0u; i < H4; i++) {
        let n = w_n[row + i];
        let at = i * 4u * H4 + j;
        a[0] = fma(vec4<f32>(n.x), sl_w[at], a[0]);
        a[1] = fma(vec4<f32>(n.y), sl_w[at + H4], a[1]);
        a[2] = fma(vec4<f32>(n.z), sl_w[at + 2u * H4], a[2]);
        a[3] = fma(vec4<f32>(n.w), sl_w[at + 3u * H4], a[3]);
//#gated
        g[0] = fma(vec4<f32>(n.x), sl_gw[at], g[0]);
        g[1] = fma(vec4<f32>(n.y), sl_gw[at + H4], g[1]);
        g[2] = fma(vec4<f32>(n.z), sl_gw[at + 2u * H4], g[2]);
        g[3] = fma(vec4<f32>(n.w), sl_gw[at + 3u * H4], g[3]);
//#end
    }
    var u: SlUpdate;
    u.a = ((a[0] + a[1]) + (a[2] + a[3])) + sl_b[j];
//#gated
    u.g = ((g[0] + g[1]) + (g[2] + g[3])) + sl_gb[j];
//#end
    return u;
}

// What the activation is applied to.
fn sl_input(u: SlUpdate) -> vec4<f32> {
//#gated
    return sl_silu(u.g) * u.a;
//#end
//#plain
    return u.a;
//#end
}

// One recursive step over every row of the workgroup.
fn sl_step(lane: u32, rows: u32, eps: f32) {
    sl_norm(lane, rows, eps);
    for (var e = lane; e < rows * H4; e += WG) {
        let v = loop_act(sl_input(sl_products(e)));
        w_h[e] = select(v, w_h[e] + v, RESIDUAL);
    }
    workgroupBarrier();
}
