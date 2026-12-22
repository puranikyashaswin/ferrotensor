// ============================================================================
// THE ROWS OF A PRODUCT WITH 4-BIT CODES
// ============================================================================
// Rounds the rows of `a` once, for the kernel that multiplies the codes of a weight
// (coop/codes.rs), to one of two kinds of number:
//
// - f16. That kernel adds in f16, so the values of a row in a group of K are divided by
//   a power of two that leaves none above 1.
// - 8-bit whole numbers: the values of a row in a group of K are divided by the 127th
//   part of their largest magnitude.
//
// The group keeps what it was divided by. A value that is no number, or an infinity,
// makes that no number either, which reaches every output of the row.
//
// The rows of a tile of that kernel are stored side by side, step after step of its loop
// over K: a workgroup of it reads one block of memory for a step, not a few values of
// each of its rows, which are kilobytes apart.
//
// One workgroup takes RW_ROWS rows and a group of K; a thread has a vec4 of each row.
// codes.rs writes out what stands between FOR and END, once for every row r, where q is
// its set of four and c its place in it, or for every set q: a compiler that does not
// unroll a loop keeps its arrays in memory. The other names between % signs are the
// lines that differ between the two kinds.

@group(0) @binding(0) var<storage, read> rw_a: array<vec4<f32>>; // [m, k]
// [ceil(m / TILE), k / STEP, TILE, STEP], and the values of a step in the order in which
// that kernel holds the codes. In f16, 16 values that
// follow each other are stored as the rows of a 4 x 4 matrix whose columns they are. In
// 8 bits, 32 values are stored as those with an even place and then the others.
@group(0) @binding(1) var<storage, read_write> rw_rows: array<%STORED%>;
// [ceil(m / 4), k / GROUP, 2]: the factors of four rows, then the sums of their
// rounded values.
@group(0) @binding(2) var<storage, read_write> rw_sums: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> rw_params: vec4<u32>; // m, k, TILE, STEP

const GROUP: u32 = %GROUP%u;
const THREADS: u32 = GROUP / 4u;
const RW_ROWS: u32 = 16u;

// Of every thread and set of four rows, and of eighths of the threads.
var<workgroup> rw_each: array<vec4<f32>, THREADS * 4u>;
var<workgroup> rw_eight: array<vec4<f32>, 8u * 4u>;
var<workgroup> rw_part: array<vec4<f32>, THREADS * RW_ROWS>;

// Where the values of `row` from `at` on, a multiple of 16, are stored.
fn rw_place(row: u32, at: u32) -> u32 {
    let tile = rw_params.z;
    let step = rw_params.w;
    let before = row / tile * tile * rw_params.y + at / step * step * tile;
    return before + row % tile * step + at % step;
}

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

%FOR SET
    let most$q = max(
        max(max(rw_eight[$qu * 8u], rw_eight[$qu * 8u + 1u]), max(rw_eight[$qu * 8u + 2u], rw_eight[$qu * 8u + 3u])),
        max(max(rw_eight[$qu * 8u + 4u], rw_eight[$qu * 8u + 5u]), max(rw_eight[$qu * 8u + 6u], rw_eight[$qu * 8u + 7u])),
    );
%SCALE%
%END
%FOR ROW
    let v$r = %ROUND%(x$r * inverse$q[$c]);
    rw_part[li * RW_ROWS + $ru] = v$r;
%END
%FOR SET
    rw_each[li * 4u + $qu] = vec4<f32>(dot(v$0, vec4<f32>(1.0)), dot(v$1, vec4<f32>(1.0)), dot(v$2, vec4<f32>(1.0)), dot(v$3, vec4<f32>(1.0)));
%END
    workgroupBarrier();
%FOR ROW
    if (row + $ru < m) {
%STORE%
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
        var factor = factor0;
%FOR SET
        if (li == $qu) { most = most$q; factor = factor$q; }
%END
        let beyond = bitcast<vec4<u32>>(most) >= vec4<u32>(0x7F7FFFFFu);
        let known = select(factor, bitcast<vec4<f32>>(vec4<u32>(0x7FC00000u)), beyond);
        let at = 2u * ((wg.y * 4u + li) * (k / GROUP) + wg.x);
        rw_sums[at] = known;
        rw_sums[at + 1u] = all * known;
    }
}
