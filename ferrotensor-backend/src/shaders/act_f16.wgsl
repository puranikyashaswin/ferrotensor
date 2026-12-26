// --- Activation storage, 16-bit module ---
// The same names as act_f32.wgsl for activations stored as halves. A load is
// exact and every store goes through the checked rounding below, so all sums
// and products stay in f32.
alias ACT = f16;

// x = the element count of a kernel with no parameters of its own.
@group(0) @binding(8) var<uniform> act_params: vec4<u32>;

fn act_load(x: ACT) -> f32 { return f32(x); }

// `v` rounded to the nearest half, ties to even, worked on its bits: a size
// above 65504 becomes infinity with its sign, so no overflow is clamped in
// silence and none is left to the device's conversion, whose result for a
// value out of range differs between devices. A NaN stays a NaN. The result is
// exactly representable in 16 bits, so the conversion after it is exact.
fn act_round(v: f32) -> f32 {
    let bits = bitcast<u32>(v);
    let sign = bits & 0x80000000u;
    let mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) { return v; }
    // Above 65504.0.
    if (mag > 0x477fe000u) { return bitcast<f32>(sign | 0x7f800000u); }
    // Below 2^-14 halves are multiples of 2^-24.
    if (mag < 0x38800000u) {
        let e = mag >> 23u;
        // Below 2^-25 the nearest is zero.
        if (e < 102u) { return bitcast<f32>(sign); }
        let mant = (mag & 0x7fffffu) | 0x800000u;
        let shift = 126u - e;
        let mid = 1u << (shift - 1u);
        let low = mant & ((1u << shift) - 1u);
        var units = mant >> shift;
        if (low > mid || (low == mid && (units & 1u) != 0u)) { units += 1u; }
        // 0x33800000 is 2^-24.
        return bitcast<f32>(sign | bitcast<u32>(f32(units) * bitcast<f32>(0x33800000u)));
    }
    // A half keeps 10 of the 23 mantissa bits: drop 13, ties to even.
    return bitcast<f32>(sign | ((mag + 0x0fffu + ((mag >> 13u) & 1u)) & 0xffffe000u));
}

fn act_store(v: f32) -> ACT { return f16(act_round(v)); }

fn act_len(buffer_len: u32) -> u32 { return act_params.x; }

fn act_len_or(buffer_len: u32, count: u32) -> u32 { return count; }

// argmax_rows binds its logits as raw words, two halves to a word, so that a
// NaN keeps its sign and payload. The key of half i has the same order as
// total_cmp's over the values.
fn act_argmax_key(i: u32) -> u32 {
    let b = (am_bits[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu;
    if ((b & 0x8000u) != 0u) { return (~b) & 0xffffu; }
    return b | 0x8000u;
}
