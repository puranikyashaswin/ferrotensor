//! The tiles of the cooperative-matrix kernel and the configurations built
//! from them.

/// f16 elements of padding after each staged row, against bank conflicts.
pub(super) const PAD: u32 = 8;
/// Threads per subgroup the kernel is written for.
pub(super) const SUBGROUP: u32 = 32;

/// A workgroup's output tile `bm x bn`, split into one `wm x wn` block per
/// subgroup, stepping through K `bk` at a time with one staging buffer or
/// two (`double`: the next step's loads overlap this step's multiplies, and
/// each step needs one barrier instead of two). With `prefetch` the loads of
/// the next step go to registers before this step's multiplies and reach
/// workgroup memory after them, so the multiplies hide the global-memory
/// latency whatever the compiler does with the order of the code.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoopTile {
    /// Output rows per workgroup.
    pub bm: u32,
    /// Output columns per workgroup.
    pub bn: u32,
    /// Output rows per subgroup.
    pub wm: u32,
    /// Output columns per subgroup.
    pub wn: u32,
    /// K per staged step, 32 or 64.
    pub bk: u32,
    /// Two staging buffers.
    pub double: bool,
    /// Register prefetch of the next K step (see [`CoopTile`]).
    pub prefetch: bool,
    /// 0, or for a 4-bit weight whose codes are multiplied as they are (see
    /// `codes.rs`), how many K steps of codes are loaded at once: 1, 2, 4 or 8.
    pub codes: u32,
}

impl CoopTile {
    const fn new(bm: u32, bn: u32, (wm, wn): (u32, u32), bk: u32, double: bool) -> Self {
        Self {
            bm,
            bn,
            wm,
            wn,
            bk,
            double,
            prefetch: false,
            codes: 0,
        }
    }

    /// As [`new`](Self::new), with register prefetch.
    const fn prefetching(bm: u32, bn: u32, (wm, wn): (u32, u32), bk: u32, double: bool) -> Self {
        Self {
            prefetch: true,
            ..Self::new(bm, bn, (wm, wn), bk, double)
        }
    }

    /// A tile that multiplies 4-bit codes and loads `codes` K steps of them at
    /// once.
    const fn multiplying_codes(
        bm: u32,
        bn: u32,
        (wm, wn): (u32, u32),
        bk: u32,
        codes: u32,
    ) -> Self {
        Self {
            codes,
            ..Self::prefetching(bm, bn, (wm, wn), bk, false)
        }
    }

    /// The 128x64 tile of 64x32 per subgroup, K 32, one staging buffer.
    pub(super) const T128X64_W64X32_K32: Self = Self::new(128, 64, (64, 32), 32, false);

    /// The 64x64 tile of 32x32 per subgroup, K 32, one staging buffer.
    pub(super) const T64X64_W32X32_K32: Self = Self::new(64, 64, (32, 32), 32, false);

    /// The 32x32 tile of 16x16 per subgroup, K 32, one staging buffer.
    pub(super) const T32X32_W16X16_K32: Self = Self::new(32, 32, (16, 16), 32, false);

    /// The 64x32 tile of 32x16 per subgroup, K 32, one staging buffer.
    pub(super) const T64X32_W32X16_K32: Self = Self::new(64, 32, (32, 16), 32, false);

    /// The 128x64 tile of 64x32 per subgroup, K 32, two staging buffers.
    pub(super) const T128X64_W64X32_K32_DB: Self = Self::new(128, 64, (64, 32), 32, true);

    /// The 64x64 tile of 32x32 per subgroup, K 32, two staging buffers.
    pub(super) const T64X64_W32X32_K32_DB: Self = Self::new(64, 64, (32, 32), 32, true);

    /// The 128x64 tile of 32x32 per subgroup, K 32, two staging buffers.
    pub(super) const T128X64_W32X32_K32_DB: Self = Self::new(128, 64, (32, 32), 32, true);

    /// The 64x64 tile of 16x32 per subgroup, K 32, two staging buffers.
    pub(super) const T64X64_W16X32_K32_DB: Self = Self::new(64, 64, (16, 32), 32, true);

    /// The 64x128 tile of 32x64 per subgroup, K 32, two staging buffers.
    pub(super) const T64X128_W32X64_K32_DB: Self = Self::new(64, 128, (32, 64), 32, true);

    /// The 32x64 tile of 16x16 per subgroup, K 64, two staging buffers.
    pub(super) const T32X64_W16X16_K64_DB: Self = Self::new(32, 64, (16, 16), 64, true);

    /// The 64x32 tile of 32x16 per subgroup, K 32, two staging buffers.
    pub(super) const T64X32_W32X16_K32_DB: Self = Self::new(64, 32, (32, 16), 32, true);

    /// The 32x64 tile of 16x32 per subgroup, K 32, two staging buffers.
    pub(super) const T32X64_W16X32_K32_DB: Self = Self::new(32, 64, (16, 32), 32, true);

    /// The 32x32 tile of 16x16 per subgroup, K 64, two staging buffers.
    pub(super) const T32X32_W16X16_K64_DB: Self = Self::new(32, 32, (16, 16), 64, true);

    /// The 64x64 tile of 32x32 per subgroup, K 32, two staging buffers, register prefetch.
    pub(super) const T64X64_W32X32_K32_PF: Self = Self::prefetching(64, 64, (32, 32), 32, true);

    /// The 128x64 tile of 32x32 per subgroup, K 32, two staging buffers, register prefetch.
    pub(super) const T128X64_W32X32_K32_PF: Self = Self::prefetching(128, 64, (32, 32), 32, true);

    /// The 128x64 tile of 64x32 per subgroup, K 32, two staging buffers, register prefetch.
    pub(super) const T128X64_W64X32_K32_PF: Self = Self::prefetching(128, 64, (64, 32), 32, true);

    /// The 128x128 tile of 64x32 per subgroup (8 subgroups), K 32, two staging
    /// buffers, register prefetch.
    pub(super) const T128X128_W64X32_K32_PF: Self = Self::prefetching(128, 128, (64, 32), 32, true);

    /// The 128x128 tile of 64x64 per subgroup (4 subgroups), K 32, two staging
    /// buffers, register prefetch.
    pub(super) const T128X128_W64X64_K32_PF: Self = Self::prefetching(128, 128, (64, 64), 32, true);

    /// The 128x256 tile of 64x64 per subgroup (8 subgroups), K 32, one staging
    /// buffer, register prefetch.
    pub(super) const T128X256_W64X64_K32_PF1: Self =
        Self::prefetching(128, 256, (64, 64), 32, false);

    /// The 256x128 tile of 64x64 per subgroup (8 subgroups), K 32, one staging
    /// buffer, register prefetch.
    pub(super) const T256X128_W64X64_K32_PF1: Self =
        Self::prefetching(256, 128, (64, 64), 32, false);

    /// The 128x128 tile of 32x32 per subgroup (16 subgroups), K 32, one
    /// staging buffer, register prefetch.
    pub(super) const T128X128_W32X32_K32_PF1: Self =
        Self::prefetching(128, 128, (32, 32), 32, false);

    /// The 128x128 tile of 64x32 per subgroup (8 subgroups), K 64, one staging
    /// buffer, register prefetch.
    pub(super) const T128X128_W64X32_K64_PF1: Self =
        Self::prefetching(128, 128, (64, 32), 64, false);

    /// The 128x128 tile of 64x32 per subgroup (8 subgroups), K 32, one staging
    /// buffer, register prefetch.
    pub(super) const T128X128_W64X32_K32_PF1: Self =
        Self::prefetching(128, 128, (64, 32), 32, false);

    /// The tiles with register prefetch, for the tests, the tuning bench and
    /// the router. They are kept apart from [`ALL`](Self::ALL), whose order
    /// the older tests and table rows count on.
    pub const PIPELINED: [Self; 10] = [
        Self::T64X64_W32X32_K32_PF,
        Self::T128X64_W32X32_K32_PF,
        Self::T128X64_W64X32_K32_PF,
        Self::T128X128_W64X32_K32_PF,
        Self::T128X128_W64X64_K32_PF,
        Self::T128X256_W64X64_K32_PF1,
        Self::T256X128_W64X64_K32_PF1,
        Self::T128X128_W32X32_K32_PF1,
        Self::T128X128_W64X32_K64_PF1,
        Self::T128X128_W64X32_K32_PF1,
    ];

    /// Every tile the generator is tested with, for tests and the tuning
    /// bench. The first three are the tiles of the first coop kernel.
    pub const ALL: [Self; 14] = [
        Self::T128X64_W64X32_K32,
        Self::T64X64_W32X32_K32,
        Self::T32X32_W16X16_K32,
        Self::T128X64_W64X32_K32_DB,
        Self::T64X64_W32X32_K32_DB,
        Self::new(128, 128, (64, 64), 32, true),
        Self::T128X64_W32X32_K32_DB,
        Self::T64X128_W32X64_K32_DB,
        Self::new(64, 64, (32, 32), 64, true),
        Self::T64X32_W32X16_K32_DB,
        Self::T32X64_W16X32_K32_DB,
        Self::T64X64_W16X32_K32_DB,
        Self::T32X64_W16X16_K64_DB,
        Self::T32X32_W16X16_K64_DB,
    ];

    /// The 16x64 tile of 16x16 per subgroup, K 64, one staging buffer, register
    /// prefetch.
    pub(super) const T16X64_W16X16_K64_PF1: Self = Self::prefetching(16, 64, (16, 16), 64, false);

    /// The 32x256 tile of 32x64 per subgroup, K 32, one staging buffer, register
    /// prefetch.
    pub(super) const T32X256_W32X64_K32_PF1: Self = Self::prefetching(32, 256, (32, 64), 32, false);

    /// The tiles for products of up to 32 rows against a 4-bit weight, such as
    /// a pass that checks a block of drafted tokens. Such a product reads the
    /// weight once for all its rows: the tiles are 16 or 32 rows high and wide
    /// in N, hold little workgroup memory for the codes they load, and prefetch.
    /// They are kept apart from [`ALL`](Self::ALL) as
    /// [`PIPELINED`](Self::PIPELINED) is.
    pub const FEW_ROWS: [Self; 8] = [
        Self::prefetching(16, 128, (16, 32), 32, true),
        Self::prefetching(16, 128, (16, 32), 32, false),
        Self::prefetching(16, 256, (16, 64), 32, false),
        Self::T16X64_W16X16_K64_PF1,
        Self::prefetching(16, 128, (16, 32), 64, false),
        Self::prefetching(16, 256, (16, 32), 64, false),
        Self::prefetching(32, 128, (32, 32), 32, false),
        Self::T32X256_W32X64_K32_PF1,
    ];

    /// The 16x64 tile of 16x16 per subgroup, K 64, that multiplies codes and loads
    /// them four steps at a time.
    pub(super) const T16X64_W16X16_K64_C4: Self = Self::multiplying_codes(16, 64, (16, 16), 64, 4);
    /// The 32x64 tile of 32x16 per subgroup, K 64, that does the same.
    pub(super) const T32X64_W32X16_K64_C4: Self = Self::multiplying_codes(32, 64, (32, 16), 64, 4);
    /// The 64x64 tile of 32x32 per subgroup, K 64, that does the same.
    pub(super) const T64X64_W32X32_K64_C4: Self = Self::multiplying_codes(64, 64, (32, 32), 64, 4);
    /// The 64x128 tile of 32x64 per subgroup, K 64, that does the same.
    pub(super) const T64X128_W32X64_K64_C4: Self =
        Self::multiplying_codes(64, 128, (32, 64), 64, 4);
    /// The 128x64 tile of 32x64 per subgroup, K 64, that does the same.
    pub(super) const T128X64_W32X64_K64_C4: Self =
        Self::multiplying_codes(128, 64, (32, 64), 64, 4);

    /// The tiles that multiply the codes of a 4-bit weight. They run against no other
    /// weight, so [`every`](Self::every) leaves them out.
    pub const CODES: [Self; 32] = [
        Self::multiplying_codes(16, 64, (16, 16), 64, 1),
        Self::multiplying_codes(16, 64, (16, 16), 64, 2),
        Self::T16X64_W16X16_K64_C4,
        Self::multiplying_codes(16, 64, (16, 16), 64, 8),
        Self::multiplying_codes(16, 64, (16, 32), 64, 1),
        Self::multiplying_codes(16, 64, (16, 32), 64, 4),
        Self::multiplying_codes(16, 64, (16, 32), 64, 8),
        Self::multiplying_codes(16, 128, (16, 32), 32, 2),
        Self::multiplying_codes(16, 128, (16, 32), 32, 4),
        Self::multiplying_codes(16, 128, (16, 32), 32, 8),
        Self::multiplying_codes(16, 128, (16, 32), 64, 2),
        Self::multiplying_codes(16, 128, (16, 32), 64, 4),
        Self::multiplying_codes(16, 128, (16, 64), 32, 4),
        Self::multiplying_codes(16, 32, (16, 32), 64, 4),
        Self::T32X64_W32X16_K64_C4,
        Self::multiplying_codes(32, 128, (32, 32), 32, 4),
        Self::multiplying_codes(32, 128, (32, 32), 64, 4),
        Self::multiplying_codes(32, 128, (32, 64), 32, 4),
        Self::multiplying_codes(32, 128, (32, 64), 32, 8),
        Self::T64X64_W32X32_K64_C4,
        Self::multiplying_codes(64, 64, (32, 32), 64, 8),
        Self::multiplying_codes(64, 64, (64, 32), 64, 4),
        Self::multiplying_codes(64, 64, (64, 16), 64, 4),
        Self::multiplying_codes(64, 128, (32, 64), 32, 4),
        Self::multiplying_codes(64, 128, (32, 64), 32, 8),
        Self::multiplying_codes(64, 128, (64, 32), 32, 4),
        Self::multiplying_codes(64, 128, (64, 64), 32, 4),
        Self::T64X128_W32X64_K64_C4,
        Self::multiplying_codes(64, 128, (32, 32), 64, 4),
        Self::multiplying_codes(64, 128, (64, 32), 64, 4),
        Self::multiplying_codes(128, 64, (64, 32), 64, 4),
        Self::T128X64_W32X64_K64_C4,
    ];

    /// The tiles the Metal router can pick that are in neither
    /// [`ALL`](Self::ALL) nor [`PIPELINED`](Self::PIPELINED). They are kept
    /// apart because the pinned source hashes of the NVIDIA kernels walk `ALL`
    /// in order. The tests and the cache lookup by name visit them as they do
    /// the other two lists.
    pub const METAL_ONLY: [Self; 1] = [Self::T64X32_W32X16_K32];

    /// Every tile of `ALL`, `PIPELINED`, `FEW_ROWS` and `METAL_ONLY`.
    pub fn every() -> impl Iterator<Item = Self> {
        Self::ALL
            .into_iter()
            .chain(Self::PIPELINED)
            .chain(Self::FEW_ROWS)
            .chain(Self::METAL_ONLY)
    }

    /// The tile with `name` (see [`name`](Self::name)), if any list has one.
    pub fn by_name(name: &str) -> Option<Self> {
        Self::every().chain(Self::CODES).find(|t| t.name() == name)
    }

    /// A short name such as `128x64/w64x32/k32/db`, or `16x64/w16x16/k64/c2` for
    /// a tile that multiplies codes.
    pub fn name(self) -> String {
        if self.codes > 0 {
            return format!(
                "{}x{}/w{}x{}/k{}/c{}",
                self.bm, self.bn, self.wm, self.wn, self.bk, self.codes
            );
        }
        format!(
            "{}x{}/w{}x{}/k{}{}{}",
            self.bm,
            self.bn,
            self.wm,
            self.wn,
            self.bk,
            if self.double { "/db" } else { "" },
            if self.prefetch { "/pf" } else { "" }
        )
    }

    pub(super) fn warps(self) -> u32 {
        (self.bm / self.wm) * (self.bn / self.wn)
    }

    pub(super) fn threads(self) -> u32 {
        SUBGROUP * self.warps()
    }

    fn stages(self) -> u32 {
        if self.double {
            2
        } else {
            1
        }
    }

    /// f16 elements of one staged `a` tile.
    pub(super) fn a_len(self) -> u32 {
        self.bm * (self.bk + PAD)
    }

    /// f16 elements of one staged `b` tile: `[n][k]` rows for `b[N, K]`,
    /// `[k][n]` rows for `b[K, N]`.
    pub(super) fn b_len(self, transposed_b: bool) -> u32 {
        if transposed_b {
            self.bn * (self.bk + PAD)
        } else {
            self.bk * (self.bn + PAD)
        }
    }

    /// Workgroup memory in bytes: the staged `a` and `b` tiles in f16 (two
    /// of each when double-buffered) and one 16x16 f32 staging fragment per
    /// subgroup.
    pub fn workgroup_bytes(self, transposed_b: bool) -> u32 {
        if self.codes > 0 {
            return super::codes::workgroup_bytes(self, super::codes::Rows::Half);
        }
        self.stages() * (self.a_len() + self.b_len(transposed_b)) * 2 + self.warps() * 256 * 4
    }

    pub(super) fn groups(self, m: u32, n: u32) -> (u32, u32) {
        (n.div_ceil(self.bn), m.div_ceil(self.bm))
    }
}

/// A tile and how many slices K is split into; with more than one slice the
/// kernel writes partial sums and a second pass adds them.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CoopConfig {
    /// The tile.
    pub tile: CoopTile,
    /// Slices of K (1: no reduction pass).
    pub split: u32,
}

#[cfg(test)]
mod tests {
    use super::{CoopTile, PAD};

    #[test]
    fn tiles_split_evenly_over_their_threads() {
        for t in CoopTile::every() {
            let nt = t.threads();
            let bk = t.bk;
            assert!(bk == 32 || bk == 64, "{t:?}");
            assert_eq!(t.bm % t.wm, 0, "{t:?}");
            assert_eq!(t.bn % t.wn, 0, "{t:?}");
            assert_eq!(t.wm % 16, 0, "{t:?}");
            assert_eq!(t.wn % 16, 0, "{t:?}");
            // Every staging loop gives each thread the same nonzero count.
            assert_eq!(t.bm * (bk / 4) % nt, 0, "{t:?} a vec4");
            assert_eq!(t.bm * bk % nt, 0, "{t:?} a");
            assert_eq!(bk * t.bn / 8 % nt, 0, "{t:?} b vec8");
            assert_eq!(bk * t.bn % nt, 0, "{t:?} b");
            assert!(t.bm * (bk / 4) >= nt, "{t:?} a vec4 count");
            assert!(bk * t.bn / 8 >= nt, "{t:?} b vec8 count");
            // NVIDIA's 48 KiB of workgroup memory holds every tile.
            assert!(t.workgroup_bytes(true) <= 48 * 1024, "{t:?}");
            assert!(t.workgroup_bytes(false) <= 48 * 1024, "{t:?}");
            // Each workgroup array (sa, sb either way, cs) is a multiple of
            // 16 bytes, so the packed arrays all start 16-byte aligned.
            assert_eq!(t.bm * (bk + PAD) * 2 % 16, 0, "{t:?} sa");
            assert_eq!(t.bn * (bk + PAD) * 2 % 16, 0, "{t:?} sb transposed");
            assert_eq!(bk * (t.bn + PAD) * 2 % 16, 0, "{t:?} sb");
            assert_eq!(t.warps() * 256 * 4 % 16, 0, "{t:?} cs");
            // Row strides in bytes keep every fragment 16-byte aligned.
            assert_eq!((bk + PAD) * 2 % 16, 0);
            assert_eq!((t.bn + PAD) * 2 % 16, 0, "{t:?}");
        }
        assert_eq!(CoopTile::ALL[0].threads(), 128);
        assert_eq!(CoopTile::ALL[6].threads(), 256);
        assert_eq!(CoopTile::ALL[0].name(), "128x64/w64x32/k32");
        assert_eq!(CoopTile::ALL[3].name(), "128x64/w64x32/k32/db");
        assert_eq!(
            CoopTile::T128X128_W64X32_K32_PF.name(),
            "128x128/w64x32/k32/db/pf"
        );
        assert_eq!(
            CoopTile::T128X256_W64X64_K32_PF1.name(),
            "128x256/w64x64/k32/pf"
        );
    }

    #[test]
    fn metal_only_tiles_are_new_and_distinct_from_every_other_tile() {
        for t in CoopTile::METAL_ONLY {
            assert!(!CoopTile::ALL.contains(&t) && !CoopTile::PIPELINED.contains(&t));
        }
        let names: Vec<String> = CoopTile::every().map(CoopTile::name).collect();
        for (i, name) in names.iter().enumerate() {
            assert!(!names[..i].contains(name), "{name} is in two lists");
            assert_eq!(
                CoopTile::by_name(name).map(CoopTile::name),
                Some(name.clone())
            );
        }
        assert_eq!(CoopTile::by_name("no such tile"), None);
    }

    #[test]
    fn pipelined_tiles_are_new_and_distinct() {
        for (i, t) in CoopTile::PIPELINED.iter().enumerate() {
            assert!(t.prefetch, "{t:?}");
            assert!(!CoopTile::ALL.contains(t), "{t:?}");
            assert!(CoopTile::ALL.iter().all(|a| !a.prefetch));
            for u in &CoopTile::PIPELINED[..i] {
                assert_ne!(t.name(), u.name());
            }
        }
    }
}
