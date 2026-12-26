// Grouped LoRA kernels: one dispatch serves up to three projections that
// share an input (q, k and v). This file is a template read by
// engine/lora_group.rs, which, for one kernel and one group size, prepends
// the constants COUNT and RANK, the binding declarations and the parameter
// declaration, then expands every block between `//#repeat` and `//#end`
// once per projection g, replacing `$g` with g, `$t0` with 2 g and `$t1`
// with 2 g + 1. `$g` is always followed by `u` or a name suffix, so `$gu`
// becomes the literal `0u` and `b$g` becomes `b0`.
//
// Parameters, as array<vec4<u32>, 3> unless said otherwise:
//   [0] = (rows, ..), [1] = (cols of projection 0, 1, 2, 0),
//   [2] = (scale bits of projection 0, 1, 2, 0).
//
// x, u, du, dy and y are activations: those a kernel only reads are ACT_IN,
// those it writes ACT (act_in_*.wgsl, act_*.wgsl). B, the gradients and the
// partial sums are f32, and so is every sum.

//#kernel ub
// Y_g += s_g * U[:, g * RANK ..][rows, RANK] @ B_g[RANK, n_g], for every row
// of Y_g. U has row length params[0].y. A workgroup is 4 rows by 64 columns
// of one projection (workgroup_id.z); a thread past the projection's width
// does nothing.
@compute @workgroup_size(256)
fn lora_ub(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let m = params[0].x;
  let ld = params[0].y;
  let g = wg.z;
  let row = wg.y * 4u + li / 64u;
  let col = wg.x * 64u + li % 64u;
  if (row >= m) { return; }
//#repeat
  if (g == $gu) {
    let n = params[1][$gu];
    if (col < n) {
      var acc = 0.0;
      for (var j = 0u; j < RANK; j += 1u) {
        acc = fma(act_in_load(u[row * ld + $gu * RANK + j]), b$g[j * n + col], acc);
      }
      let i = row * n + col;
      y$g[i] = act_store(act_load(y$g[i]) + bitcast<f32>(params[2][$gu]) * acc);
    }
  }
//#end
}

//#kernel du
// dU[:, g * RANK ..] = s_g * dY_g[rows, n_g] @ B_g^T, with B_g stored
// [RANK, n_g]. A workgroup is 4 rows of one projection; the 64 lanes of a row
// split n_g, read dY_g along n_g, and a tree in workgroup memory adds their
// sums in a fixed order, so every run gives the same bits.
var<workgroup> red: array<f32, RED_LEN>;

@compute @workgroup_size(256)
fn lora_du(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let m = params[0].x;
  let ld = params[0].y;
  let g = wg.z;
  let r = li / 64u;
  let lane = li % 64u;
  // Rows past the end read the last one; their sums are not stored.
  let row = min(wg.y * 4u + r, m - 1u);
  var acc: array<f32, RANK>;
  for (var j = 0u; j < RANK; j += 1u) { acc[j] = 0.0; }
//#repeat
  if (g == $gu) {
    let n = params[1][$gu];
    for (var c = lane; c < n; c += 64u) {
      let v = act_in_load(dy$g[row * n + c]);
      for (var j = 0u; j < RANK; j += 1u) {
        acc[j] = fma(v, b$g[j * n + c], acc[j]);
      }
    }
  }
//#end
  for (var j = 0u; j < RANK; j += 1u) { red[j * 256u + li] = acc[j]; }
  workgroupBarrier();
  for (var s = 32u; s > 0u; s = s / 2u) {
    if (lane < s) {
      for (var j = 0u; j < RANK; j += 1u) {
        red[j * 256u + li] += red[j * 256u + li + s];
      }
    }
    workgroupBarrier();
  }
  let out_row = wg.y * 4u + r;
  if (lane < RANK && out_row < m) {
    du[out_row * ld + g * RANK + lane] =
      act_store(bitcast<f32>(params[2][g]) * red[lane * 256u + r * 64u]);
  }
}

//#kernel grads
// Per-tile partial sums of two products per projection, each a sum over the
// rows (tokens):
//   dA_g[k, RANK] = x^T @ dU[:, g * RANK ..]
//   dB_g[RANK, n_g] = U[:, g * RANK ..]^T @ dY_g
// x is [rows, k]; U and dU have row length params[0].z. Task t =
// workgroup_id.z is dA of projection t / 2 when even and dB when odd. The
// rows are cut into tiles of params[1].w rows (a multiple of 8), tile =
// workgroup_id.y. A workgroup is 32 output rows of the gradient (columns of
// x or dY_g) by 8 lanes that split the rows of its tile, added by a tree in
// a fixed order. Its sums go to part[tile * params[4].z + task_off(task) +
// the element's index in the gradient's own layout]; lora_grads_reduce adds
// the tiles. Nothing depends on the order workgroups run in, so every run
// gives the same bits. params[0] = (rows, k, ld of U and dU, beta bits),
// params[3] = (offsets of tasks 0 to 3), params[4] = (offsets of tasks 4
// and 5, floats per tile, tiles, 0).
var<workgroup> red: array<f32, RED_LEN>;

fn task_off(t: u32) -> u32 {
  if (t < 4u) { return params[3][t]; }
  return params[4][t - 4u];
}

@compute @workgroup_size(256)
fn lora_grads(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let m = params[0].x;
  let k = params[0].y;
  let ld = params[0].z;
  let task = wg.z;
  let cl = li % 32u;
  let lane = li / 32u;
  let c0 = wg.x * 32u + cl;
  let r0 = wg.y * params[1].w;
  let r1 = min(r0 + params[1].w, m);
  var acc: array<f32, RANK>;
  for (var j = 0u; j < RANK; j += 1u) { acc[j] = 0.0; }
//#repeat
  if (task == $t0) {
    // Columns past the end read the last one; their sums are not stored.
    let cc = min(c0, k - 1u);
    for (var r = r0 + lane; r < r1; r += 8u) {
      let p = act_in_load(x[r * k + cc]);
      for (var j = 0u; j < RANK; j += 1u) {
        acc[j] = fma(p, act_in_load(du[r * ld + $gu * RANK + j]), acc[j]);
      }
    }
  }
  if (task == $t1) {
    let n = params[1][$gu];
    let cc = min(c0, n - 1u);
    for (var r = r0 + lane; r < r1; r += 8u) {
      let p = act_in_load(dy$g[r * n + cc]);
      for (var j = 0u; j < RANK; j += 1u) {
        acc[j] = fma(p, act_in_load(u[r * ld + $gu * RANK + j]), acc[j]);
      }
    }
  }
//#end
  for (var j = 0u; j < RANK; j += 1u) { red[j * 256u + li] = acc[j]; }
  workgroupBarrier();
  for (var s = 4u; s > 0u; s = s / 2u) {
    if (lane < s) {
      for (var j = 0u; j < RANK; j += 1u) {
        red[j * 256u + li] += red[j * 256u + li + s * 32u];
      }
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let base = wg.y * params[4].z + task_off(task);
//#repeat
    if (task == $t0 && c0 < k) {
      for (var j = 0u; j < RANK; j += 1u) {
        part[base + c0 * RANK + j] = red[j * 256u + li];
      }
    }
    if (task == $t1 && c0 < params[1][$gu]) {
      for (var j = 0u; j < RANK; j += 1u) {
        part[base + j * params[1][$gu] + c0] = red[j * 256u + li];
      }
    }
//#end
  }
}

//#kernel gradsr
// The gradients from the tile sums of the `grads` kernel, one thread per
// element of one task (workgroup_id.z), the tiles added in order 0, 1, ...:
//   grad_A_g = beta * grad_A_g + sum of tiles
//   grad_B_g = beta * grad_B_g + s_g * sum of tiles
// (a beta of 0 never reads the gradient). Parameters as for `grads`;
// params[4].w is the number of tiles.
fn task_off(t: u32) -> u32 {
  if (t < 4u) { return params[3][t]; }
  return params[4][t - 4u];
}

@compute @workgroup_size(256)
fn lora_grads_reduce(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let k = params[0].y;
  let beta = bitcast<f32>(params[0].w);
  let task = wg.z;
  let i = wg.x * 256u + li;
  let off = task_off(task);
  let per_tile = params[4].z;
  let tiles = params[4].w;
//#repeat
  if (task == $t0 && i < k * RANK) {
    var sum = part[off + i];
    for (var t = 1u; t < tiles; t += 1u) { sum += part[t * per_tile + off + i]; }
    if (beta != 0.0) { sum = sum + beta * ga$g[i]; }
    ga$g[i] = sum;
  }
  if (task == $t1 && i < params[1][$gu] * RANK) {
    var sum = part[off + i];
    for (var t = 1u; t < tiles; t += 1u) { sum += part[t * per_tile + off + i]; }
    var o = bitcast<f32>(params[2][$gu]) * sum;
    if (beta != 0.0) { o = o + beta * gb$g[i]; }
    gb$g[i] = o;
  }
//#end
}

//#kernel mirror
// The f16 bits of the f32 whose bits are `x`, rounded to nearest even exactly
// like half::f16::from_f32 (the conversion of UnifiedTensor::from_f32_as_f16):
// ties go to the even mantissa, f16 subnormals are kept, a value that rounds
// past 65504 and an infinity become an infinity, a zero or a value below half
// the smallest subnormal becomes a zero of the same sign, and a NaN keeps its
// sign and top ten payload bits with the quiet bit set. WGSL leaves the
// rounding of f32 to f16 (pack2x16float) to the device, which may take either
// neighbour and flush subnormals, so this works on the bits with integer
// operations only.
fn f16_bits_rne(x: u32) -> u32 {
  let sign = (x >> 16u) & 0x8000u;
  let mag = x & 0x7fffffffu;
  if (mag > 0x7f800000u) { return sign | 0x7e00u | ((mag >> 13u) & 0x3ffu); }
  // The f32 exponent is 143 or more: 65536 and up, or an infinity. 65520 up
  // to 65536 reach the infinity by the carry in the normal case below.
  if (mag >= 0x47800000u) { return sign | 0x7c00u; }
  if (mag < 0x38800000u) {
    // Below the smallest f16 normal (f32 exponent 112 or less).
    let e = mag >> 23u;
    if (e < 102u) { return sign; }
    let man = (mag & 0x7fffffu) | 0x800000u;
    let shift = 126u - e;
    let round_bit = 1u << (shift - 1u);
    var h = man >> shift;
    if ((man & round_bit) != 0u && (man & (3u * round_bit - 1u)) != 0u) { h += 1u; }
    return sign | h;
  }
  // A normal f16: rebias the exponent and drop 13 mantissa bits. A carry out
  // of the mantissa rounds up into the exponent, and past 65504 into infinity.
  var h = (mag - 0x38000000u) >> 13u;
  if ((mag & 0x1000u) != 0u && (mag & 0x2fffu) != 0u) { h += 1u; }
  return sign | h;
}

// Copies f32 A_g[rows, RANK] into the f16 columns col0_g .. col0_g + RANK of
// the row-major f16 matrix `dst` of row length params[0].y, which is stored
// as pairs of halves packed in u32 words (the first in the low half). The row
// length, every col0 and RANK are even, so a thread owns one whole word and
// no two threads share one. A_g is bound as u32 words so that no float load
// touches the bits; the rounding is f16_bits_rne, equal to
// UnifiedTensor::from_f32_as_f16 on every device. Parameters, as
// array<vec4<u32>, 2>:
// [0] = (rows, row length of dst, RANK, 0), [1] = (col0 of projection 0, 1, 2, 0).
@compute @workgroup_size(64)
fn lora_mirror(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
  let rows = params[0].x;
  let ld = params[0].y;
  let half_rank = RANK / 2u;
  let idx = (wg.y * 65535u + wg.x) * 64u + li;
  let g = wg.z;
  if (idx >= rows * half_rank) { return; }
  let row = idx / half_rank;
  let w = idx % half_rank;
//#repeat
  if (g == $gu) {
    let s = row * RANK + 2u * w;
    let e = row * ld + params[1][$gu] + 2u * w;
    dst[e / 2u] = f16_bits_rne(a$g[s]) | (f16_bits_rne(a$g[s + 1u]) << 16u);
  }
//#end
}
