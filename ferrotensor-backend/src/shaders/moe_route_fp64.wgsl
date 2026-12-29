// ============================================================================
// 64-BIT FIXED-POINT EXPONENTIAL AND DIVISION FOR GPU MOE ROUTING
// ============================================================================
// Shared between moe_route_resident.wgsl (shift = 4, up to 16 terms) and
// moe_sort_rows.wgsl (shift = 9, up to 256 terms). A 64-bit unsigned integer
// is stored as vec2<u32>(low_word, high_word).

fn fp64_mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xffffu;
    let a1 = a >> 16u;
    let b0 = b & 0xffffu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let mid = a1 * b0 + (p00 >> 16u);
    let mid2 = a0 * b1 + (mid & 0xffffu);
    return vec2<u32>(
        (mid2 << 16u) | (p00 & 0xffffu),
        a1 * b1 + (mid >> 16u) + (mid2 >> 16u),
    );
}

fn fp64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

fn fp64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

// Whether a >= b.
fn fp64_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y > b.y || (a.y == b.y && a.x >= b.x);
}

// a << s for s in 0 .. 31.
fn fp64_shl(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return a; }
    return vec2<u32>(a.x << s, (a.y << s) | (a.x >> (32u - s)));
}

// a >> s for any s.
fn fp64_shr(a: vec2<u32>, s: u32) -> vec2<u32> {
    if (s == 0u) { return a; }
    if (s >= 64u) { return vec2<u32>(0u, 0u); }
    if (s >= 32u) { return vec2<u32>(a.y >> (s - 32u), 0u); }
    return vec2<u32>((a.x >> s) | (a.y << (32u - s)), a.y >> s);
}

// One step of Horner's rule for exp(-r): c - r * acc, with r in units of
// 2^-64 and c and acc in units of 2^-63. The product of the low words is
// left out; it is below two units.
fn fp64_step(c_lo: u32, c_hi: u32, r: vec2<u32>, acc: vec2<u32>) -> vec2<u32> {
    let a = fp64_mul32(r.y, acc.x);
    let b = fp64_mul32(r.x, acc.y);
    let carry = select(0u, 1u, a.x + b.x < a.x);
    let cross = fp64_add(vec2<u32>(a.y, 0u), vec2<u32>(b.y, 0u));
    let product = fp64_add(fp64_mul32(r.y, acc.y), fp64_add(cross, vec2<u32>(carry, 0u)));
    return fp64_sub(vec2<u32>(c_lo, c_hi), product);
}

// exp(-x) for the f32 x >= 0 with bits `key`, as vec3(m_lo, m_hi, n):
// m * 2^-63 * 2^-n with m a 64-bit number, 0 or in 0.49 * 2^63 ..= 2^63.
fn fp64_exp(key: u32) -> vec3<u32> {
    // From 110 on the weight is below every f32.
    if (key >= 0x42dc0000u) { return vec3<u32>(0u, 0u, 0u); }
    // The fraction of x in units of 2^-64; its whole part is not needed.
    let exponent = key >> 23u;
    let mantissa = select((key & 0x7fffffu) | 0x800000u, 0u, exponent == 0u);
    var x = vec2<u32>(0u, 0u);
    if (exponent >= 118u) {
        x.y = mantissa << (exponent - 118u);
    } else if (exponent > 86u) {
        let s = exponent - 86u;
        x = vec2<u32>(mantissa << s, mantissa >> (32u - s));
    } else {
        x.x = mantissa >> min(86u - exponent, 31u);
    }
    // x = n * ln 2 + r. n is rounded down with a margin, so r is in 0 .. 0.71.
    let n = u32(max(bitcast<f32>(key) * 1.442695 - 0.01, 0.0));
    let low = fp64_add(fp64_mul32(n, 0xd1cf79abu), vec2<u32>(fp64_mul32(n, 0xc9e3b398u).y, 0u));
    let nln2 = fp64_add(low, vec2<u32>(0u, n * 0xb17217f7u));
    let r = fp64_sub(x, nln2);
    // The series to r^18 / 18!: 1 / k! in units of 2^-63, the last first.
    var m = fp64_step(0x0000654bu, 0u, r, vec2<u32>(0x000005a1u, 0u));
    m = fp64_step(0x0006b9fdu, 0u, r, m);
    m = fp64_step(0x006b9fd0u, 0u, r, m);
    m = fp64_step(0x064e5d2au, 0u, r, m);
    m = fp64_step(0x5849184fu, 0u, r, m);
    m = fp64_step(0x7bb63bfeu, 0x00000004u, r, m);
    m = fp64_step(0xcc8acfebu, 0x00000035u, r, m);
    m = fp64_step(0xc9f6ef14u, 0x0000024fu, r, m);
    m = fp64_step(0xe3a556c7u, 0x0000171du, r, m);
    m = fp64_step(0x00d00d01u, 0x0000d00du, r, m);
    m = fp64_step(0x06806807u, 0x00068068u, r, m);
    m = fp64_step(0x2d82d82eu, 0x002d82d8u, r, m);
    m = fp64_step(0x11111111u, 0x01111111u, r, m);
    m = fp64_step(0x55555555u, 0x05555555u, r, m);
    m = fp64_step(0x55555555u, 0x15555555u, r, m);
    m = fp64_step(0x00000000u, 0x40000000u, r, m);
    m = fp64_step(0x00000000u, 0x80000000u, r, m);
    m = fp64_step(0x00000000u, 0x80000000u, r, m);
    return vec3<u32>(m, n);
}

// An exponential shifted right by `shift` bits (units of 2^-(63 - shift)) so
// summing up to 2^shift terms fits in 64 bits without overflow.
fn fp64_term(e: vec3<u32>, shift: u32) -> vec2<u32> {
    return fp64_shr(e.xy, shift + e.z);
}

// The f32 bits of e / sum, rounded to nearest, with `sum` in units of
// 2^-(63 - shift).
fn fp64_weight(e: vec3<u32>, sum: vec2<u32>, shift: u32) -> u32 {
    if (e.y == 0u || sum.y == 0u) { return 0u; }
    // Both with the top bit set, so the quotient is in 0.5 .. 2.
    let up_e = countLeadingZeros(e.y);
    let up_s = countLeadingZeros(sum.y);
    let num = fp64_shl(e.xy, up_e);
    let den = fp64_shl(sum, up_s);
    var exponent = i32(up_s) - i32(up_e) - i32(shift) - i32(e.z);
    var rem = num;
    if (fp64_ge(num, den)) {
        rem = fp64_sub(num, den);
    } else {
        // 2 * num - den, which fits although 2 * num may not.
        rem = fp64_sub(fp64_shl(num, 1u), den);
        exponent -= 1;
    }
    if (exponent < -126) { return 0u; }
    // The leading 1 is taken; the other 23 bits by long division.
    var bits = 0u;
    for (var i = 0u; i < 23u; i++) {
        let carry = (rem.y >> 31u) == 1u;
        rem = fp64_shl(rem, 1u);
        bits <<= 1u;
        if (carry || fp64_ge(rem, den)) {
            rem = fp64_sub(rem, den);
            bits |= 1u;
        }
    }
    let half_up = (rem.y >> 31u) == 1u || fp64_ge(fp64_shl(rem, 1u), den);
    // A carry out of the mantissa raises the exponent, as it should.
    return (u32(exponent + 127) << 23u) + bits + select(0u, 1u, half_up);
}
