// The power of two of a group, the `group`th byte after the codes of a section (E8M0).
fn mo_4bit_scale(codes_end: u32, group: u32) -> u32 {
    return (mo_qw[codes_end + group / 4u] >> (8u * (group % 4u))) & 0xffu;
}

// Four E2M1 values: a sign, two bits of exponent, one of mantissa. Below 1 they are 0 and
// 0.5; the others have the bits of an f32 with the exponent moved.
fn mo_fp4(n: vec4<u32>) -> vec4<f32> {
    let low = n & vec4<u32>(7u);
    let normal = (((low >> vec4<u32>(1u)) + 126u) << vec4<u32>(23u)) | ((low & vec4<u32>(1u)) << vec4<u32>(22u));
    let bits = select(normal, low * 0x3f000000u, low < vec4<u32>(2u));
    return bitcast<vec4<f32>>(bits | ((n & vec4<u32>(8u)) << vec4<u32>(28u)));
}

// The dot product of x (eight values, two vec4) with the eight values of word `w` times
// their power of two (E8M0: 0 -> 2^-127 subnormal, 255 -> NaN, else 2^(scale - 127)).
fn mo_4bit_dot(w: u32, scale: u32, x0: vec4<f32>, x1: vec4<f32>, x_sum: f32) -> f32 {
    let q0 = mo_fp4((vec4<u32>(w) >> vec4<u32>(0u, 4u, 8u, 12u)));
    let q1 = mo_fp4((vec4<u32>(w) >> vec4<u32>(16u, 20u, 24u, 28u)));
    let sbits = select(
        select(scale << 23u, 0x00400000u, scale == 0u),
        0x7fc00000u | (mo_params._pad0 & 1u),
        scale == 255u,
    );
    return (dot(x0, q0) + dot(x1, q1)) * bitcast<f32>(sbits);
}
