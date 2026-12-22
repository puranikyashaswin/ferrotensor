// ============================================================================
// MATRIX-VECTOR PRODUCT, 4-BIT WEIGHTS IN GROUPS OF 64, LOOPS WRITTEN OUT
// ============================================================================
// The product and the thread layout of matvec_q4_fast.wgsl with one 16-byte
// block of codes per thread and step. The 32 values of x are split once into
// their even and odd elements, the codes of a column are unpacked a word at a
// time, and the columns of a simdgroup are written out instead of looped over.
// engine/matvec_q4_fast.rs fills the %MARKERS%.

@group(0) @binding(0) var<storage, read> mqo_x: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> mqo_w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> mqo_out: array<f32>;
@group(0) @binding(3) var<uniform> mqo_params: vec4<u32>; // K, N, unused, unused
// The same buffer as words, for the scales: their count need not fill a vec4.
@group(0) @binding(4) var<storage, read> mqo_s: array<u32>;

@compute @workgroup_size(%THREADS%, 1, 1)
fn matvec_q4_open(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_id: u32,
) {
    let k = mqo_params.x;
    let n = mqo_params.y;
    let col0 = ((wg.x + wg.y * nwg.x) * %SG%u + (lid >> 5u)) * %R%u;
    let scales = (k * n) >> 3u;
%SUMS%
    for (var i = (lid & 31u) * 32u; i < k; i += 1024u) {
        let b = i >> 2u;
%INPUT%
%COLUMNS%
    }
%REDUCE%
}
