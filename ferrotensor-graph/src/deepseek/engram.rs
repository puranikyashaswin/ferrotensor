//! The bucket layout and the n-gram hashing of DeepSeek-V4's Engram layers.
//!
//! An Engram layer looks up rows of a large table by hashing the n-grams that
//! end at each position. Token ids first go through a compressed vocabulary
//! (tokens that normalise alike share an id). Each position is hashed as its
//! 2-gram up to its `max_ngram`-gram, each n-gram size over `heads` heads.
//! Every (n-gram size, head) pair owns a bucket range of prime size in the
//! layer's table; the primes are the smallest unused primes above
//! `vocab - 1`, drawn in order (layer, n-gram size, head) and never reused,
//! so the ranges are disjoint. A layer's table has as many rows as its primes
//! add up to, which [`EngramLayout::new`] checks against the checkpoint's
//! configuration.
//!
//! The hash: with `c[s]` the compressed id `s` positions back (the pad id at
//! and beyond the start of the sequence or a dead token, and for every larger
//! look-back after one), the running value is `c[0] * m[0]`, then
//! `xor`ed with `c[s] * m[s]` for `s = 1, 2, ...`; after step `s` it is the
//! hash of the `(s + 1)`-gram, which lands at `offset + value % prime` of
//! its (n-gram size, head) range. The multipliers `m` are odd and small
//! enough that no product overflows an `i64`.

/// DeepSeek-V4.1-Flash's hash multipliers, one row per Engram layer (layers 1
/// and 14), one value per look-back. The reference draws them with NumPy:
/// `numpy.random.default_rng(10007 * layer_id).integers(0, bound, size=4,
/// dtype=int64) * 2 + 1`, where `bound = (i64::MAX / 99_092) / 2` and 99,092 is
/// the compressed vocabulary size ([`ferrotensor_loader::engram_vocab`]).
/// Odd, and small enough that `id * multiplier` fits in an `i64` for every
/// compressed id.
pub const DEEPSEEK_V41_FLASH_MULTIPLIERS: [[i64; 4]; 2] = [
    [
        76_632_096_046_245,
        4_839_876_093_313,
        35_959_672_319_349,
        73_987_337_458_391,
    ],
    [
        67_716_810_739_261,
        51_510_806_800_915,
        30_921_347_202_721,
        82_619_226_485_591,
    ],
];

/// One layer of the Engram bucket layout.
#[derive(Debug, Clone, PartialEq)]
pub struct EngramLayer {
    /// The decoder layer this Engram layer sits in.
    pub layer_id: usize,
    /// The prime of each (n-gram size, head) pair, n-gram size major:
    /// `primes[(n - 2) * heads + head]`.
    pub primes: Vec<u64>,
    /// Where each pair's range starts in the layer's table (the running sum
    /// of the primes before it).
    pub offsets: Vec<u64>,
}

/// The bucket layout of all Engram layers of a model.
#[derive(Debug, Clone, PartialEq)]
pub struct EngramLayout {
    /// Largest n-gram hashed (4 in DeepSeek-V4.1); sizes 2 to this are hashed.
    pub max_ngram: usize,
    /// Heads per n-gram size.
    pub heads: usize,
    /// The layers, in the order of the configuration.
    pub layers: Vec<EngramLayer>,
}

/// Deterministic primality for every `u64` (Miller-Rabin with the first 12
/// primes as bases, which is exact below 3.3e24).
#[must_use]
pub fn is_prime(n: u64) -> bool {
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    if n < 2 {
        return false;
    }
    for p in BASES {
        if n.is_multiple_of(p) {
            return n == p;
        }
    }
    let mul = |a: u64, b: u64| (u128::from(a) * u128::from(b) % u128::from(n)) as u64;
    let pow = |mut b: u64, mut e: u64| {
        let mut r = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                r = mul(r, b);
            }
            b = mul(b, b);
            e >>= 1;
        }
        r
    };
    let (mut d, mut s) = (n - 1, 0);
    while d.is_multiple_of(2) {
        d /= 2;
        s += 1;
    }
    'bases: for a in BASES {
        let mut x = pow(a, d);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul(x, x);
            if x == n - 1 {
                continue 'bases;
            }
        }
        return false;
    }
    true
}

impl EngramLayout {
    /// The layout of `layer_ids` as the reference builds it, checked against
    /// the table sizes of the configuration (`engram_num_embeddings`).
    ///
    /// # Errors
    ///
    /// Returns an error when `max_ngram` is below 2, `heads` or `vocab` is
    /// zero, the layer ids and table sizes differ in number, or a layer's
    /// primes do not add up to its table size.
    pub fn new(
        layer_ids: &[usize],
        max_ngram: usize,
        heads: usize,
        vocab: u64,
        num_embeddings: &[u64],
    ) -> Result<Self, String> {
        if max_ngram < 2 || heads == 0 || vocab == 0 {
            return Err(format!(
                "an Engram layout needs max_ngram >= 2, heads and vocab above 0 (got {max_ngram}, {heads}, {vocab})"
            ));
        }
        if layer_ids.len() != num_embeddings.len() {
            return Err(format!(
                "{} Engram layers but {} table sizes",
                layer_ids.len(),
                num_embeddings.len()
            ));
        }
        let mut seen = std::collections::HashSet::new();
        let mut layers = Vec::with_capacity(layer_ids.len());
        for (&layer_id, &rows) in layer_ids.iter().zip(num_embeddings) {
            let mut primes = Vec::new();
            let mut total = 0u64;
            for _ in 0..max_ngram - 1 {
                let mut current = vocab - 1;
                for _ in 0..heads {
                    let mut next = || {
                        current = current.checked_add(1)?;
                        Some(current)
                    };
                    let prime = loop {
                        match next() {
                            Some(n) if is_prime(n) && !seen.contains(&n) => break Some(n),
                            Some(_) => {}
                            None => break None,
                        }
                    };
                    let sum = prime.and_then(|p| total.checked_add(p));
                    total = sum.filter(|sum| *sum <= rows).ok_or_else(|| {
                        format!("Engram layer {layer_id}: the primes add up to more than the {rows} rows of the configuration")
                    })?;
                    seen.insert(current);
                    primes.push(current);
                }
            }
            let offsets: Vec<u64> = primes
                .iter()
                .scan(0u64, |acc, &p| {
                    let start = *acc;
                    *acc += p;
                    Some(start)
                })
                .collect();
            if total != rows {
                return Err(format!(
                    "Engram layer {layer_id}: the primes add up to {total} rows, the configuration says {rows}"
                ));
            }
            layers.push(EngramLayer {
                layer_id,
                primes,
                offsets,
            });
        }
        Ok(Self {
            max_ngram,
            heads,
            layers,
        })
    }

    /// Hash ids per position and layer: `(max_ngram - 1) * heads`.
    #[must_use]
    pub fn cols(&self) -> usize {
        (self.max_ngram - 1) * self.heads
    }

    /// The table rows the n-grams ending at each position of `compressed`
    /// select, `[positions][layers][cols]` flattened. `compressed` holds the
    /// compressed ids of the whole sequence from its start, a negative id for
    /// a dead token (an image span), which no n-gram may cross; `pad` is the
    /// compressed id that fills missing look-back. `multipliers[l]` has one
    /// odd multiplier per look-back for layer `l`. Only positions
    /// `from..compressed.len()` are hashed, so decoding can pass the
    /// sequence so far.
    ///
    /// # Panics
    ///
    /// When `multipliers` does not have one row of `max_ngram` values per
    /// layer.
    #[must_use]
    pub fn hash(
        &self,
        compressed: &[i64],
        from: usize,
        pad: i64,
        multipliers: &[Vec<i64>],
    ) -> Vec<u64> {
        assert_eq!(
            multipliers.len(),
            self.layers.len(),
            "one multiplier row per Engram layer"
        );
        assert!(
            multipliers.iter().all(|m| m.len() == self.max_ngram),
            "max_ngram multipliers per layer"
        );
        let cols = self.cols();
        let mut out =
            Vec::with_capacity(compressed.len().saturating_sub(from) * self.layers.len() * cols);
        let mut window = vec![0i64; self.max_ngram];
        for pos in from..compressed.len() {
            let mut blocked = false;
            for (shift, slot) in window.iter_mut().enumerate() {
                let source = if pos >= shift {
                    compressed[pos - shift]
                } else {
                    -1
                };
                blocked = blocked || pos < shift || source < 0;
                *slot = if blocked { pad } else { source };
            }
            for (layer, m) in self.layers.iter().zip(multipliers) {
                let mut rolling = window[0].wrapping_mul(m[0]);
                for i in 1..self.max_ngram {
                    rolling ^= window[i].wrapping_mul(m[i]);
                    let value = rolling as u64; // non-negative: products of non-negatives xored
                    for head in 0..self.heads {
                        let col = (i - 1) * self.heads + head;
                        out.push(layer.offsets[col] + value % layer.primes[col]);
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn primality_agrees_with_trial_division() {
        let trial = |n: u64| {
            n >= 2
                && (2..)
                    .take_while(|d: &u64| d * d <= n)
                    .all(|d| !n.is_multiple_of(d))
        };
        for n in 0..20_000u64 {
            assert_eq!(is_prime(n), trial(n), "{n}");
        }
        for n in 16_000_000..16_000_600u64 {
            assert_eq!(is_prime(n), trial(n), "{n}");
        }
        assert!(is_prime(18_446_744_073_709_551_557)); // the largest prime below 2^64
        assert!(!is_prime(3_215_031_751)); // a strong pseudoprime to bases 2, 3, 5 and 7
    }

    #[test]
    fn deepseek_v41_flash_layout_matches_its_table_sizes() {
        // config.json: engram_layer_ids [1, 14], engram_max_ngram_size 4, engram_n_heads 8,
        // engram_vocab_size 16000000, engram_num_embeddings [384006168, 384016682].
        let l = EngramLayout::new(&[1, 14], 4, 8, 16_000_000, &[384_006_168, 384_016_682]).unwrap();
        assert_eq!(l.cols(), 24);
        assert_eq!(
            &l.layers[0].primes[..3],
            &[16_000_057, 16_000_079, 16_000_081]
        );
        assert_eq!(
            &l.layers[1].primes[..3],
            &[16_000_477, 16_000_487, 16_000_499]
        );
        assert_eq!(l.layers[0].offsets[0], 0);
        assert_eq!(l.layers[0].offsets[1], 16_000_057);
        assert!(
            EngramLayout::new(&[1, 14], 4, 8, 16_000_000, &[384_006_168, 384_016_683]).is_err()
        );
    }

    #[test]
    fn hashing_follows_the_rolling_xor_with_pads_and_dead_tokens() {
        // A tiny layout: n-grams 2 and 3, two heads, primes above 100.
        let rows: u64 = [101u64, 103, 107, 109].iter().sum();
        let l = EngramLayout::new(&[0], 3, 2, 100, &[rows]).unwrap();
        assert_eq!(l.layers[0].primes, vec![101, 103, 107, 109]);
        let m = vec![vec![3i64, 5, 7]];
        let pad = 9;
        let ids = [4i64, 6, -1, 8, 2];
        let got = l.hash(&ids, 0, pad, &m);
        assert_eq!(got.len(), ids.len() * 4);
        let expect = |c0: i64, c1: i64, c2: i64| -> Vec<u64> {
            let r2 = ((c0 * 3) ^ (c1 * 5)) as u64;
            let r3 = r2 ^ (c2 * 7) as u64;
            vec![r2 % 101, 101 + r2 % 103, 204 + r3 % 107, 311 + r3 % 109]
        };
        assert_eq!(&got[0..4], &expect(4, pad, pad)[..]); // start of the sequence
        assert_eq!(&got[4..8], &expect(6, 4, pad)[..]);
        assert_eq!(&got[8..12], &expect(pad, pad, pad)[..]); // a dead token blocks everything
        assert_eq!(&got[12..16], &expect(8, pad, pad)[..]); // and the look-back across it
        assert_eq!(&got[16..20], &expect(2, 8, pad)[..]);
        // hashing from a later position gives the same rows for those positions
        assert_eq!(l.hash(&ids, 3, pad, &m), got[12..].to_vec());
    }

    #[test]
    fn the_deepseek_multipliers_are_odd_and_cannot_overflow() {
        let vocab: i64 = 99_092;
        let bound = (i64::MAX / vocab) / 2;
        for row in DEEPSEEK_V41_FLASH_MULTIPLIERS {
            for m in row {
                assert_eq!(m % 2, 1, "{m}");
                assert!(m < 2 * bound + 1, "{m}");
                assert!((vocab - 1).checked_mul(m).is_some(), "{m}");
            }
        }
    }

    #[test]
    fn engram_layout_rejects_huge_head_count_without_panicking() {
        let err = EngramLayout::new(&[1], 4, 1usize << 60, 50, &[1_000]).unwrap_err();
        assert!(err.contains("primes add up to more than"), "{err}");
    }
}
