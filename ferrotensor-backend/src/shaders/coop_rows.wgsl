// ============================================================================
// THE ROWS OF A PRODUCT WITH 4-BIT CODES
// ============================================================================
// Rounds the rows of `a` to f16 once, for the kernel that multiplies the codes of a
// weight (coop/codes.rs). That kernel adds in f16, so the values of a row in a group
// of K are divided by a power of two that leaves none above 1, and the group keeps
// that factor. A value that is no number, or an infinity, makes the factor one that is
// no number, which reaches every output of the row.
//
// One workgroup takes RW_ROWS rows and a group of K; a thread has a vec4 of each row.
// codes.rs writes out what stands between FOR and END, once for every row r, where q is
// its set of four and c its place in it, or for every set q: a compiler that does not
// unroll a loop keeps its arrays in memory.

@group(0) @binding(0) var<storage, read> rw_a: array<vec4<f32>>; // [m, k]
// f16 [m, k]: 16 values that follow each other are stored as the rows of a 4 x 4 matrix
// whose columns they are, the order in which that kernel holds the codes.
@group(0) @binding(1) var<storage, read_write> rw_rows: array<vec2<u32>>;
// [ceil(m / 4), k / GROUP, 2]: the factors of four rows, then the sums of their
// rounded values.
@group(0) @binding(2) var<storage, read_write> rw_sums: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> rw_params: vec4<u32>; // m, k

const GROUP: u32 = %GROUP%u;
const THREADS: u32 = GROUP / 4u;
const RW_ROWS: u32 = 16u;

// Of every thread and set of four rows, and of eighths of the threads.
var<workgroup> rw_each: array<vec4<f32>, THREADS * 4u>;
var<workgroup> rw_eight: array<vec4<f32>, 8u * 4u>;
var<workgroup> rw_part: array<vec4<f32>, THREADS * RW_ROWS>;

// `v`, at most 4 in magnitude, rounded to the 11 significant bits of an f16, to nearest
// and ties to even. By bits: a compiler may drop a conversion to f16 and back, and the
// sums need the values that the products see. (Below 2^-14 an f16 has fewer bits and
// the conversion rounds again, by at most 2^-25.)
fn rw_rounded(v: vec4<f32>) -> vec4<f32> {
    let b = bitcast<vec4<u32>>(v);
    let up = vec4<u32>(0xFFFu) + ((b >> vec4<u32>(13u)) & vec4<u32>(1u));
    return bitcast<vec4<f32>>((b + up) & vec4<u32>(0xFFFFE000u));
}

// The largest magnitude in `v`, or that of the largest f32 when a value is not finite:
// a maximum may lose one that is no number.
fn rw_largest(v: vec4<f32>) -> f32 {
    let a = abs(v);
    let most = max(max(a.x, a.y), max(a.z, a.w));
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
    let row = wg.y * RW_ROWS;
    let first = wg.x * GROUP + li * 4u;
%FOR ROW
    var x$r = vec4<f32>();
    if (row + $ru < m) { x$r = rw_a[((row + $ru) * k + first) / 4u]; }
%END
%FOR SET
    rw_each[li * 4u + $qu] = vec4<f32>(rw_largest(x$0), rw_largest(x$1), rw_largest(x$2), rw_largest(x$3));
%END
    workgroupBarrier();
    // Eight threads for each set of rows.
    let eighth = li % 8u;
    let its = li / 8u;
    if (its < 4u) {
        var some = vec4<f32>();
        for (var i = eighth; i < THREADS; i += 8u) { some = max(some, rw_each[i * 4u + its]); }
        rw_eight[its * 8u + eighth] = some;
    }
    // A workgroup of fewer than 32 threads takes the sets one after the other.
    for (var four = max(THREADS / 8u, 1u); four < 4u; four++) {
        var some = vec4<f32>();
        for (var i = eighth; i < THREADS; i += 8u) { some = max(some, rw_each[i * 4u + four]); }
        if (li < 8u) { rw_eight[four * 8u + eighth] = some; }
    }
    workgroupBarrier();

    // Twice the power of two at or below the largest value. The bits of a power of two
    // and of its inverse add up to twice those of 1.
%FOR SET
    let most$q = max(
        max(max(rw_eight[$qu * 8u], rw_eight[$qu * 8u + 1u]), max(rw_eight[$qu * 8u + 2u], rw_eight[$qu * 8u + 3u])),
        max(max(rw_eight[$qu * 8u + 4u], rw_eight[$qu * 8u + 5u]), max(rw_eight[$qu * 8u + 6u], rw_eight[$qu * 8u + 7u])),
    );
    let bits$q = bitcast<vec4<u32>>(most$q);
    let exponent$q = clamp((bits$q >> vec4<u32>(23u)) + vec4<u32>(1u), vec4<u32>(27u), vec4<u32>(253u));
    let inverse$q = bitcast<vec4<f32>>((vec4<u32>(254u) - exponent$q) << vec4<u32>(23u));
%END
%FOR ROW
    let v$r = rw_rounded(x$r * inverse$q[$c]);
    rw_part[li * RW_ROWS + $ru] = v$r;
%END
%FOR SET
    rw_each[li * 4u + $qu] = vec4<f32>(dot(v$0, vec4<f32>(1.0)), dot(v$1, vec4<f32>(1.0)), dot(v$2, vec4<f32>(1.0)), dot(v$3, vec4<f32>(1.0)));
%END
    workgroupBarrier();
    let block = li / 4u * 4u * RW_ROWS;
    let lane = li % 4u;
%FOR ROW
    if (row + $ru < m) {
        let h = vec4<f32>(
            rw_part[block + $ru][lane],
            rw_part[block + RW_ROWS + $ru][lane],
            rw_part[block + 2u * RW_ROWS + $ru][lane],
            rw_part[block + 3u * RW_ROWS + $ru][lane],
        );
        rw_rows[((row + $ru) * k + first) / 4u] = vec2<u32>(pack2x16float(h.xy), pack2x16float(h.zw));
    }
%END
    if (its < 4u) {
        var some = vec4<f32>();
        for (var i = eighth; i < THREADS; i += 8u) { some += rw_each[i * 4u + its]; }
        rw_eight[its * 8u + eighth] = some;
    }
    for (var four = max(THREADS / 8u, 1u); four < 4u; four++) {
        var some = vec4<f32>();
        for (var i = eighth; i < THREADS; i += 8u) { some += rw_each[i * 4u + four]; }
        if (li < 8u) { rw_eight[four * 8u + eighth] = some; }
    }
    workgroupBarrier();
    if (li < 4u && row + li * 4u < m) {
        var all = vec4<f32>();
        for (var i = 0u; i < 8u; i++) { all += rw_eight[li * 8u + i]; }
        var most = most0;
        var exponent = exponent0;
%FOR SET
        if (li == $qu) { most = most$q; exponent = exponent$q; }
%END
        let beyond = bitcast<vec4<u32>>(most) >= vec4<u32>(0x7F7FFFFFu);
        let factor = bitcast<vec4<f32>>(exponent << vec4<u32>(23u));
        let known = select(factor, bitcast<vec4<f32>>(vec4<u32>(0x7FC00000u)), beyond);
        let at = 2u * ((wg.y * 4u + li) * (k / GROUP) + wg.x);
        rw_sums[at] = known;
        rw_sums[at + 1u] = all * known;
    }
}
