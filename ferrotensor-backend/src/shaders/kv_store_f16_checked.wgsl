// The checked store of an operand into f16, appended to kv_cache_f16.wgsl to
// make a module of its own (so the module of the cache kernels is the same
// text as before). It reuses that file's kv_params, kvs_src, kvs_dst and
// kv_f16_bits_rne.
//
// kv_store_f16_checked is kv_store_f16 for a value that is not a cache entry
// but an operand of a product (the output gradient of an f16-mixed weight
// gradient). It differs in one way: a value f16 cannot hold (above 65504, an
// infinity or a NaN) is not clamped. A finite one is stored as an infinity so
// that the product is not finite, and a thread that met one counts itself once
// in kvs_overflows, the counter of the cooperative-matrix matmul, so that the
// overflow shows in `coop_f16_overflows` like one in an `a` operand.

@group(0) @binding(5) var<storage, read_write> kvs_overflows: array<atomic<u32>>;

// 65504 as f32 bits: a magnitude above it, an infinity or a NaN is out of
// range, the test of the staging loader of the cooperative-matrix matmul.
const KV_F16_MAX_BITS: u32 = 0x477fe000u;

// kv_f16_bits_rne, except that a finite value above 65504 gives an infinity.
fn kv_f16_bits_checked(x: u32) -> u32 {
    let mag = x & 0x7fffffffu;
    if (mag > KV_F16_MAX_BITS && mag <= 0x7f800000u) {
        return ((x >> 16u) & 0x8000u) | 0x7c00u;
    }
    return kv_f16_bits_rne(x);
}

@compute @workgroup_size(256, 1, 1)
fn kv_store_f16_checked(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let p = kv_params;
    let stride = nwg.x * KV_THREADS;
    var overflow = false;
    for (var i = gid.x; i < p.pairs; i += stride) {
        let lo = kvs_src[2u * i];
        let hi = kvs_src[2u * i + 1u];
        if ((lo & 0x7fffffffu) > KV_F16_MAX_BITS || (hi & 0x7fffffffu) > KV_F16_MAX_BITS) {
            overflow = true;
        }
        kvs_dst[p.dst_word + i] = kv_f16_bits_checked(lo) | (kv_f16_bits_checked(hi) << 16u);
    }
    if (overflow) {
        atomicAdd(&kvs_overflows[0], 1u);
    }
}
