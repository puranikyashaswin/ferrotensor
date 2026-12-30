// ============================================================================
// THE ROWS OF A STEP AND THE PAGES THEY ARE WRITTEN TO
// ============================================================================
// Every row of a step has a position in its own sequence and a place in the
// cache, page * 128 + slot (pr_places, from the host; see paged_attention.wgsl
// for the layout of a page). paged_rope rotates rows by their positions, and
// paged_store writes the keys and values of rows to their places. engine/paged/shaders.rs writes
// the declarations of the cache and pr_store_k and pr_store_v, which take one
// vec4, for a cache in f32 or in f16 pairs.

const PR_KEYS: u32 = 128u; // positions of a page
%PR_KV%
@group(0) @binding(2) var<storage, read> pr_places: array<vec2<u32>>; // [position, place]

// The first vec4 of the place of `row` for KV head `head` of `heads`.
fn pr_place(row: u32, head: u32, heads: u32, d4: u32) -> u32 {
    let place = pr_places[row].y;
    return ((place / PR_KEYS * heads + head) * PR_KEYS + place % PR_KEYS) * d4;
}

@group(0) @binding(3) var<storage, read> prs_key: array<vec4<f32>>; // [rows, KV heads, head_dim]
@group(0) @binding(4) var<storage, read> prs_value: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> prs_params: vec4<u32>; // rows, KV heads, head_dim / 4, 0

@compute @workgroup_size(64)
fn paged_store(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.x + gid.y * nwg.x * 64u;
    let heads = prs_params.y;
    let d4 = prs_params.z;
    if (i >= prs_params.x * heads * d4) { return; }
    let vector = i / d4;
    let at = pr_place(vector / heads, vector % heads, heads, d4) + i % d4;
    pr_store_k(at, prs_key[i]);
    pr_store_v(at, prs_value[i]);
}

@group(0) @binding(3) var<storage, read> prr_in: array<f32>; // [rows, heads, head_dim]
@group(0) @binding(4) var<storage, read_write> prr_out: array<f32>;
@group(0) @binding(5) var<storage, read> prr_inv_freq: array<f32>; // head_dim / 2 inverse frequencies, read when the table flag is set
@group(0) @binding(6) var<uniform> prr_params: array<vec4<u32>, 2>; // [rows, heads, head_dim, 0], [theta bits, table flag, 0, 0]

// The arithmetic is that of rope in kernels.wgsl.
@compute @workgroup_size(64)
fn paged_rope(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let i = gid.x + gid.y * nwg.x * 64u;
    let heads = prr_params[0].y;
    let head_dim = prr_params[0].z;
    let half_dim = head_dim / 2u;
    let vector = i / half_dim;
    let pair = i % half_dim;
    if (vector >= prr_params[0].x * heads) { return; }
    var inv_freq = 0.0;
    if (prr_params[1].y != 0u) {
        inv_freq = prr_inv_freq[pair];
    } else {
        inv_freq = pow(bitcast<f32>(prr_params[1].x), -2.0 * f32(pair) / f32(head_dim));
    }
    let angle = f32(pr_places[vector / heads].x) * inv_freq;
    let cos_a = cos(angle);
    let sin_a = sin(angle);
    let at = vector * head_dim + pair;
    let a = prr_in[at];
    let b = prr_in[at + half_dim];
    prr_out[at] = a * cos_a - b * sin_a;
    prr_out[at + half_dim] = a * sin_a + b * cos_a;
}
