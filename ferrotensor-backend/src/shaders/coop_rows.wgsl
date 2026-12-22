// ============================================================================
// THE ROWS OF A PRODUCT WITH 4-BIT CODES
// ============================================================================
// Rounds the rows of `a` to f16 once, for the kernel that multiplies the codes of a
// weight (coop/codes.rs). That kernel adds in f16, so the values of a row in a group
// of K are divided by a power of two that leaves none above 1, and the group keeps
// that factor. A value that is no number, or an infinity, makes the factor one that is
// no number, which reaches every output of the row.
//
// One workgroup takes four rows and a group of K; a thread has a vec4 of each row.

@group(0) @binding(0) var<storage, read> rw_a: array<vec4<f32>>; // [m, k]
// f16 [m, k]: 16 values that follow each other are stored as the rows of a 4 x 4 matrix
// whose columns they are, the order in which that kernel holds the codes.
@group(0) @binding(1) var<storage, read_write> rw_rows: array<vec2<u32>>;
// [ceil(m / 4), k / GROUP, 2]: the factors of four rows, then the sums of their
// rounded values.
@group(0) @binding(2) var<storage, read_write> rw_sums: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> rw_params: vec4<u32>; // m, k

const GROUP: u32 = {{GROUP}}u;
const THREADS: u32 = GROUP / 4u;

var<workgroup> rw_each: array<vec4<f32>, THREADS>;
var<workgroup> rw_eight: array<vec4<f32>, 8>;
var<workgroup> rw_part: array<vec4<f32>, GROUP>;

// `v`, at most 4 in magnitude, rounded to the 11 significant bits of an f16, to nearest
// and ties to even. By bits: a compiler may drop a conversion to f16 and back, and the
// sums need the values that the products see. (Below 2^-14 an f16 has fewer bits and
// the conversion rounds again, by at most 2^-25.)
fn rw_rounded(v: vec4<f32>) -> vec4<f32> {
    let b = bitcast<vec4<u32>>(v);
    let up = vec4<u32>(0xFFFu) + ((b >> vec4<u32>(13u)) & vec4<u32>(1u));
    return bitcast<vec4<f32>>((b + up) & vec4<u32>(0xFFFFE000u));
}

fn rw_largest(v: vec4<f32>) -> f32 {
    let a = abs(v);
    let most = max(max(a.x, a.y), max(a.z, a.w));
    // A maximum may lose a value that is no number.
    let finite = all((bitcast<vec4<u32>>(v) & vec4<u32>(0x7F800000u)) != vec4<u32>(0x7F800000u));
    return select(bitcast<f32>(0x7F7FFFFFu), most, finite);
}

@compute @workgroup_size(THREADS)
fn coop_rows(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let m = rw_params.x;
    let k = rw_params.y;
    let row = wg.y * 4u;
    let first = wg.x * GROUP + li * 4u;
    var x: array<vec4<f32>, 4>;
    var most = vec4<f32>();
    for (var r = 0u; r < 4u; r++) {
        if (row + r < m) {
            x[r] = rw_a[((row + r) * k + first) / 4u];
            most[r] = rw_largest(x[r]);
        }
    }
    rw_each[li] = most;
    workgroupBarrier();
    if (li < 8u) {
        var some = vec4<f32>();
        for (var i = li; i < THREADS; i += 8u) { some = max(some, rw_each[i]); }
        rw_eight[li] = some;
    }
    workgroupBarrier();
    most = vec4<f32>();
    for (var i = 0u; i < 8u; i++) { most = max(most, rw_eight[i]); }

    // Twice the power of two at or below the largest value. The bits of a power of two
    // and of its inverse add up to twice those of 1.
    let bits = bitcast<vec4<u32>>(most);
    let exponent = clamp((bits >> vec4<u32>(23u)) + vec4<u32>(1u), vec4<u32>(27u), vec4<u32>(253u));
    let factor = bitcast<vec4<f32>>(exponent << vec4<u32>(23u));
    let inverse = bitcast<vec4<f32>>((vec4<u32>(254u) - exponent) << vec4<u32>(23u));
    var sum = vec4<f32>();
    for (var r = 0u; r < 4u; r++) {
        let v = rw_rounded(x[r] * inverse[r]);
        rw_part[li * 4u + r] = v;
        sum[r] = (v.x + v.y) + (v.z + v.w);
    }
    rw_each[li] = sum;
    workgroupBarrier();
    let block = (li / 4u) * 16u;
    let lane = li % 4u;
    for (var r = 0u; r < 4u; r++) {
        if (row + r < m) {
            let v = vec4<f32>(
                rw_part[block + r][lane],
                rw_part[block + 4u + r][lane],
                rw_part[block + 8u + r][lane],
                rw_part[block + 12u + r][lane],
            );
            rw_rows[((row + r) * k + first) / 4u] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
        }
    }
    if (li < 8u) {
        var some = vec4<f32>();
        for (var i = li; i < THREADS; i += 8u) { some += rw_each[i]; }
        rw_eight[li] = some;
    }
    workgroupBarrier();
    if (li == 0u) {
        var all = vec4<f32>();
        for (var i = 0u; i < 8u; i++) { all += rw_eight[i]; }
        let beyond = (bits & vec4<u32>(0x7FFFFFFFu)) >= vec4<u32>(0x7F7FFFFFu);
        let known = select(factor, bitcast<vec4<f32>>(vec4<u32>(0x7FC00000u)), beyond);
        let at = 2u * (wg.y * (k / GROUP) + wg.x);
        rw_sums[at] = known;
        rw_sums[at + 1u] = all * known;
    }
}
