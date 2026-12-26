// ============================================================================
// 8-BIT TRAINING COPY: QUANTISE AND DEQUANTISE
// ============================================================================
// The int8 copy of an f32 weight, in the format of q8.rs: a logical [k, n]
// weight, codes in [n, kp] order (kp = k rounded up to 32), four per word,
// then one f16 scale per block of 32 codes, two per word.
//
// q8t_quantize rounds stochastically: with x = v / scale the code's magnitude
// is floor(|x|), or one more with probability the fraction of |x|, so the mean
// code is x to within 2^-16. All of it is integer arithmetic on the f32 bits:
// no f32 division, no 16-bit float feature, no subnormal a GPU could flush,
// and the same codes on every device. The scale of a block is the smallest
// f16 >= amax / 127, so |x| <= 127 and nothing is clamped.
//
// The random bits are Philox4x32-10 (Salmon et al., "Parallel random numbers:
// as easy as 1, 2, 3", 2011) with key = the seed and counter = (k / 8, n,
// step, stream): weight (k, n) takes half k % 2 of output word (k % 8) / 2.
//
// Rounding to nearest, ties away from zero, is the same rounding with every
// random number at one half: the magnitude goes up when the fraction is at
// least a half. Evaluation reads such a copy, which the weights alone fix.
//
// Both entry points: thread c of workgroup (x, y) owns block y (the 32 inputs
// from 32 * y on) of output column 64 * x + c. No two threads write one code
// word; two blocks share a scale word, so each sets its own half atomically.
// Neighbouring threads read neighbouring columns, so the loads of a [k, n]
// master are contiguous across a subgroup.
//
// q8t_params: [k, n, master is [n, k], round to nearest],
//             [seed low, seed high, step, stream]

const PHILOX_M0: u32 = 0xD2511F53u;
const PHILOX_M1: u32 = 0xCD9E8D57u;
const PHILOX_W0: u32 = 0x9E3779B9u;
const PHILOX_W1: u32 = 0xBB67AE85u;

@group(0) @binding(0) var<storage, read> q8t_master: array<u32>; // f32 bits
@group(0) @binding(1) var<storage, read_write> q8t_copy: array<atomic<u32>>;
@group(0) @binding(2) var<uniform> q8t_params: array<vec4<u32>, 2>;
@group(0) @binding(3) var<storage, read> q8t_codes: array<u32>;
@group(0) @binding(4) var<storage, read_write> q8t_out: array<f32>;

// The high 32 bits of a * b.
fn q8t_mulhi(a: u32, b: u32) -> u32 {
    let al = a & 0xffffu;
    let ah = a >> 16u;
    let bl = b & 0xffffu;
    let bh = b >> 16u;
    let u = ah * bl + ((al * bl) >> 16u);
    let v = al * bh + (u & 0xffffu);
    return ah * bh + (u >> 16u) + (v >> 16u);
}

// Philox4x32 with 10 rounds.
fn q8t_philox(counter: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
    var c = counter;
    var k = key;
    for (var r = 0u; r < 10u; r++) {
        let hi0 = q8t_mulhi(PHILOX_M0, c.x);
        let hi1 = q8t_mulhi(PHILOX_M1, c.z);
        c = vec4<u32>(hi1 ^ c.y ^ k.x, PHILOX_M1 * c.z, hi0 ^ c.w ^ k.y, PHILOX_M0 * c.x);
        k += vec2<u32>(PHILOX_W0, PHILOX_W1);
    }
    return c;
}

// The value of the f16 bit pattern `h` of a scale (never negative), exact and
// built from integers: unpack2x16float may flush a subnormal scale to 0.
fn q8t_f16(h: u32) -> f32 {
    let e = h >> 10u;
    let m = h & 1023u;
    if (e == 0u) { return f32(m) * (1.0 / 16777216.0); } // m * 2^-24
    var bits = ((e + 112u) << 23u) | (m << 13u);
    if (e == 31u) { bits = 0x7f800000u | (m << 13u); }
    return bitcast<f32>(bits);
}

// The f16 bits of the smallest f16 >= amax / 127, from the f32 bits `a` of
// amax >= 0: 0 for an all-zero block, NaN for a non-finite one, and the
// largest f16 when amax is above 127 times it.
fn q8t_scale_bits(a: u32) -> u32 {
    if (a == 0u) { return 0u; }
    if (a >= 0x7f800000u) { return 0x7e00u; }
    let e = a >> 23u;
    if (e == 0u) { return 1u; } // a subnormal f32: the smallest f16
    // amax / 127 = (q + r / 127) * 2^(e - 158), q in [2^24, 2^26).
    let m = ((a & 0x7fffffu) | 0x800000u) << 8u;
    let q = m / 127u;
    let r = m % 127u;
    let top = firstLeadingBit(q); // 24 or 25
    var exponent = i32(top + e) - 158;
    if (exponent >= -14) {
        // A normal f16: 11 significant bits, rounded up.
        let shift = top - 10u;
        var sig = q >> shift;
        if ((q & ((1u << shift) - 1u)) != 0u || r != 0u) { sig += 1u; }
        if (sig == 2048u) {
            sig = 1024u;
            exponent += 1;
        }
        if (exponent > 15) { return 0x7bffu; }
        return (u32(exponent + 15) << 10u) | (sig - 1024u);
    }
    // A subnormal f16, in steps of 2^-24, rounded up; 1024 steps are the
    // smallest normal, whose bits are 1024 too. The shift is at least 15.
    let shift = 134u - e;
    if (shift >= 32u) { return 1u; }
    var sig = q >> shift;
    if ((q & ((1u << shift) - 1u)) != 0u || r != 0u) { sig += 1u; }
    return sig;
}

// The code of the weight with f32 bits `v` in a block with f16 scale bits `s`:
// v / scale, its magnitude rounded down or up, up when the uniform 16-bit `u`
// is below the fraction in units of 2^-16.
fn q8t_code(v: u32, s: u32, u: u32) -> i32 {
    if (s == 0u || s >= 0x7c00u) { return 0; }
    let magnitude = v & 0x7fffffffu;
    var code = 127u;
    if (magnitude < bitcast<u32>(127.0 * q8t_f16(s))) {
        let e = magnitude >> 23u;
        if (e == 0u) { return 0; } // below 2^-102 scales
        // |v| / scale * 2^16 = p / sig * 2^(d - 8), floored into x < 2^23.
        let exp5 = s >> 10u;
        var sig = s & 1023u;
        if (exp5 != 0u) { sig |= 1024u; }
        let d = i32(e) - 134 - (i32(max(exp5, 1u)) - 25);
        let p = ((magnitude & 0x7fffffu) | 0x800000u) << 8u;
        var x = 0u;
        if (d >= 8) {
            // At most 2 bits up while |v| < 127 scales.
            let up = u32(d - 8);
            x = ((p / sig) << up) + (((p % sig) << up) / sig);
        } else if (d > -24) {
            x = (p / sig) >> u32(8 - d);
        }
        code = x >> 16u;
        if (u < (x & 0xffffu)) { code += 1u; }
    }
    if ((v & 0x80000000u) != 0u) { return -i32(code); }
    return i32(code);
}

@compute @workgroup_size(64)
fn q8t_quantize(
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let k = q8t_params[0].x;
    let n = q8t_params[0].y;
    let n_major = q8t_params[0].z != 0u;
    let nearest = q8t_params[0].w != 0u;
    let col = wg.x * 64u + lidx;
    if (col >= n) { return; }
    let block = wg.y;
    var values: array<u32, 32>;
    var amax = 0u;
    for (var i = 0u; i < 32u; i++) {
        let row = block * 32u + i;
        var bits = 0u; // padding past k
        if (row < k) {
            if (n_major) {
                bits = q8t_master[col * k + row];
            } else {
                bits = q8t_master[row * n + col];
            }
        }
        values[i] = bits;
        // Without the sign, the order of the bits is the order of the values.
        amax = max(amax, bits & 0x7fffffffu);
    }
    let scale = q8t_scale_bits(amax);
    let blocks = (k + 31u) >> 5u; // blocks per column
    let b = col * blocks + block;
    var random = vec4<u32>(0x7fff7fffu); // one half, for rounding to nearest
    for (var w = 0u; w < 8u; w++) {
        // 128 random bits serve 8 weights, two code words.
        if (!nearest && (w & 1u) == 0u) {
            random = q8t_philox(
                vec4<u32>(block * 4u + w / 2u, col, q8t_params[1].z, q8t_params[1].w),
                q8t_params[1].xy,
            );
        }
        var word = 0u;
        for (var t = 0u; t < 4u; t++) {
            let u = (random[2u * (w & 1u) + t / 2u] >> (16u * (t & 1u))) & 0xffffu;
            let code = q8t_code(values[4u * w + t], scale, u);
            word |= (bitcast<u32>(code) & 0xffu) << (8u * t);
        }
        atomicStore(&q8t_copy[8u * b + w], word);
    }
    // The scale words follow the n * kp / 4 code words.
    let scale_word = n * blocks * 8u + (b >> 1u);
    let shift = 16u * (b & 1u);
    atomicAnd(&q8t_copy[scale_word], ~(0xffffu << shift));
    atomicOr(&q8t_copy[scale_word], scale << shift);
}

// out = codes * scales, exact in f32, in the master's layout.
@compute @workgroup_size(64)
fn q8t_dequantize(
    @builtin(local_invocation_index) lidx: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let k = q8t_params[0].x;
    let n = q8t_params[0].y;
    let n_major = q8t_params[0].z != 0u;
    let col = wg.x * 64u + lidx;
    if (col >= n) { return; }
    let block = wg.y;
    let blocks = (k + 31u) >> 5u;
    let b = col * blocks + block;
    let word = q8t_codes[n * blocks * 8u + (b >> 1u)];
    let scale = q8t_f16((word >> (16u * (b & 1u))) & 0xffffu);
    for (var i = 0u; i < 32u; i++) {
        let row = block * 32u + i;
        if (row >= k) { break; }
        let codes = bitcast<i32>(q8t_codes[8u * b + i / 4u]);
        let value = f32(extractBits(codes, 8u * (i & 3u), 8u)) * scale;
        if (n_major) {
            q8t_out[col * k + row] = value;
        } else {
            q8t_out[row * n + col] = value;
        }
    }
}
