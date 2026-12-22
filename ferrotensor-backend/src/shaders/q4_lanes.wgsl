// ============================================================================
// PRODUCT OF 1 TO 4 ROWS WITH 4-BIT WEIGHTS IN GROUPS OF 64, A GROUP A THREAD
// ============================================================================
// out[M, N] = x[M, K] @ w[K, N]. A thread takes whole groups of 64 codes of QL_R
// columns, so it reads one scale per group and adds the group up before it
// scales. The rows share the decoded codes.
//
// A code becomes a float without a conversion: under the exponent bits 0x6400
// the low four bits of a half read as 1024 + code, and under 0x5400 the next
// four read as 64 + code. The offsets and the minimum of the group come off
// once, from the sums q4_lanes_prepare.wgsl made for all columns; the tiles of x
// come from there too.
//
// A team of QL_TEAM threads shares the K of its columns; with QL_SPLIT > 1 the
// teams of as many simdgroups do. Apple GPUs only: a simdgroup is 32 threads.
// engine/q4_lanes.rs puts `enable f16` in front, fills the %MARKERS% and writes
// the lines that repeat for each row and column.

const QL_M: u32 = %M%u;         // rows
const QL_R: u32 = %R%u;         // columns of a team
const QL_TEAM: u32 = %TEAM%u;   // threads of a team
const QL_SPLIT: u32 = %SPLIT%u; // simdgroups that split K
const QL_SG: u32 = %SG%u;       // simdgroups with columns of their own
const QL_TEAMS: u32 = 32u / QL_TEAM;

@group(0) @binding(0) var<storage, read> ql_x: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> ql_w: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> ql_out: array<f32>;
@group(0) @binding(3) var<uniform> ql_params: vec4<u32>; // K, N, 4
@group(0) @binding(4) var<storage, read> ql_s: array<u32>;
@group(0) @binding(5) var<storage, read> ql_sums: array<vec4<f32>>;

%SHARED%

fn ql_halves(v: vec2<u32>) -> vec4<f32> {
    return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
}

// The sum of v over the threads of a team.
fn ql_team(v: f32) -> f32 {
    var t = v;
%TEAM_SUM%
    return t;
}

@compute @workgroup_size(%THREADS%, 1, 1)
fn matvec_q4_lanes(
    @builtin(local_invocation_index) lid: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let k = ql_params.x;
    let n = ql_params.y;
    let lane = lid & 31u;
    let sg = lid >> 5u;
    let own = sg / QL_SPLIT;
    let team = lane / QL_TEAM;
    let member = lane % QL_TEAM + (sg % QL_SPLIT) * QL_TEAM;
    let col0 = ((wg.x * QL_SG + own) * QL_TEAMS + team) * QL_R;
    let scales = (k * n) >> 3u;
%SUMS%
    for (var g = member; g < (k >> 6u); g += QL_TEAM * QL_SPLIT) {
%GROUP%
        // The bound is 4 and has to come from the parameters: written out, or
        // with a bound the compiler sees, the kernel is 3 to 10 times slower on
        // an Apple M2 (22 December 2026).
        for (var j = 0u; j < ql_params.z; j++) {
%STEP%
        }
%SCALE%
    }
%STORE%
}
