// The scale and minimum word of a group, the `group`th after the codes of a section.
fn mo_4bit_scale(codes_end: u32, group: u32) -> u32 {
    return mo_qw[codes_end + group];
}

// The dot product of x (eight values, two vec4, with precomputed sum `x_sum`)
// with the eight codes of word `w`, decoded with the scale and minimum word `sm`.
fn mo_4bit_dot(w: u32, sm: u32, x0: vec4<f32>, x1: vec4<f32>, x_sum: f32) -> f32 {
    let sc = unpack2x16float(sm);
    let q0 = vec4<f32>(
        f32(w & 15u), f32((w >> 4u) & 15u), f32((w >> 8u) & 15u), f32((w >> 12u) & 15u));
    let q1 = vec4<f32>(
        f32((w >> 16u) & 15u), f32((w >> 20u) & 15u), f32((w >> 24u) & 15u), f32(w >> 28u));
    return (dot(x0, q0) + dot(x1, q1)) * sc.x + x_sum * sc.y;
}
