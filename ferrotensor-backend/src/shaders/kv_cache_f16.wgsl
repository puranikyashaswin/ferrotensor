// ============================================================================
// F16 KEY-VALUE CACHE: STORE AND WIDEN
// ============================================================================
// A KV cache in f16 holds two values per 32-bit word, the first in the low
// half, like UnifiedTensor::from_f32_as_f16. Rows are `width` values long and
// `width` is even, so a pair never crosses a row.
//
// kv_store_f16: packs f32 values into the words of the cache from word
// kv_params.dst_word on. The source is bound as u32 words so that no float
// load touches the bits, and the rounding is f16_bits_rne, equal to
// UnifiedTensor::from_f32_as_f16 on every device (WGSL leaves the rounding of
// pack2x16float to the device).
//
// kv_widen_f16: copies the first dst_rows rows of each of the cache's
// batches into an f32 tensor, for the attention kernels that read f32. The
// unpack is exact.
//
// Both kernels loop over pairs with a stride of the whole grid, so the grid
// can stay under the 65,535 limit however large the cache is.

const KV_THREADS: u32 = 256u;

struct KvParams {
    // Pairs of values to move.
    pairs: u32,
    // Values per row (even).
    width: u32,
    // Rows per batch in the source and in the destination (widen).
    src_rows: u32,
    dst_rows: u32,
    // First destination word of the cache (store).
    dst_word: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};
@group(0) @binding(4) var<uniform> kv_params: KvParams;

@group(0) @binding(0) var<storage, read> kvs_src: array<u32>;
@group(0) @binding(1) var<storage, read_write> kvs_dst: array<u32>;

@group(0) @binding(2) var<storage, read> kvw_src: array<u32>;
@group(0) @binding(3) var<storage, read_write> kvw_dst: array<f32>;

// The f16 bits of the f32 whose bits are `x`, rounded to nearest even exactly
// like half::f16::from_f32: ties go to the even mantissa, f16 subnormals are
// kept, a zero or a value below half the smallest subnormal becomes a zero of
// the same sign, and a NaN keeps its sign and top ten payload bits with the
// quiet bit set. It differs from f16_bits_rne in lora_group.wgsl in one way:
// a finite value that rounds past 65504 is stored as +-65504 and not as an
// infinity, since an infinite key or value turns the whole attention row into
// NaN. An infinity stays an infinity.
fn kv_f16_bits_rne(x: u32) -> u32 {
    let sign = (x >> 16u) & 0x8000u;
    let mag = x & 0x7fffffffu;
    if (mag > 0x7f800000u) { return sign | 0x7e00u | ((mag >> 13u) & 0x3ffu); }
    if (mag >= 0x47800000u) {
        if (mag == 0x7f800000u) { return sign | 0x7c00u; }
        return sign | 0x7bffu;
    }
    if (mag < 0x38800000u) {
        let e = mag >> 23u;
        if (e < 102u) { return sign; }
        let man = (mag & 0x7fffffu) | 0x800000u;
        let shift = 126u - e;
        let round_bit = 1u << (shift - 1u);
        var h = man >> shift;
        if ((man & round_bit) != 0u && (man & (3u * round_bit - 1u)) != 0u) { h += 1u; }
        return sign | h;
    }
    var h = (mag - 0x38000000u) >> 13u;
    if ((mag & 0x1000u) != 0u && (mag & 0x2fffu) != 0u) { h += 1u; }
    // 65520 up to 65536 round up to the infinity by the carry; keep 65504.
    return sign | min(h, 0x7bffu);
}

@compute @workgroup_size(256, 1, 1)
fn kv_store_f16(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let p = kv_params;
    let stride = nwg.x * KV_THREADS;
    for (var i = gid.x; i < p.pairs; i += stride) {
        kvs_dst[p.dst_word + i] =
            kv_f16_bits_rne(kvs_src[2u * i]) | (kv_f16_bits_rne(kvs_src[2u * i + 1u]) << 16u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn kv_widen_f16(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let p = kv_params;
    let stride = nwg.x * KV_THREADS;
    for (var i = gid.x; i < p.pairs; i += stride) {
        let e = 2u * i;
        // Row of the destination across all batches, and the batch it is in.
        let row = e / p.width;
        let col = e % p.width;
        let b = row / p.dst_rows;
        let r = row % p.dst_rows;
        let s = (b * p.src_rows + r) * p.width + col;
        let h = unpack2x16float(kvw_src[s / 2u]);
        kvw_dst[e] = h.x;
        kvw_dst[e + 1u] = h.y;
    }
}
