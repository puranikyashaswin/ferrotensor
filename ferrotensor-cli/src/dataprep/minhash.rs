//! MinHash signatures with DataTrove 0.11.0's `MinhashConfig()`: 5-word shingles hashed with
//! XXH64, 14 bands of 8 hashes, and permutations `(a * s + b) mod (2^61 - 1)` whose `a` and `b`
//! come from numpy's legacy `RandomState(1).randint`, with numpy's 64-bit wrapping arithmetic.

use super::xxh64::xxh64;

/// Words per shingle.
pub(crate) const SHINGLE: usize = 5;
/// Bands of the signature.
pub(crate) const BANDS: usize = 14;
/// Hashes per band.
pub(crate) const ROWS: usize = 8;
/// Hashes in a signature.
pub(crate) const HASHES: usize = BANDS * ROWS;
const SEED: u32 = 1;
const MERSENNE: u64 = (1 << 61) - 1;

/// numpy's MT19937 as `RandomState(seed)` seeds it.
struct Mt19937 {
    key: [u32; 624],
    pos: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut key = [0u32; 624];
        key[0] = seed;
        for i in 1..624 {
            let prev = key[i - 1];
            key[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Self { key, pos: 624 }
    }

    fn twist(&mut self) {
        const UPPER: u32 = 0x8000_0000;
        const LOWER: u32 = 0x7FFF_FFFF;
        const MATRIX: u32 = 0x9908_B0DF;
        for i in 0..624 {
            let y = (self.key[i] & UPPER) | (self.key[(i + 1) % 624] & LOWER);
            let mix = if y & 1 == 1 { MATRIX } else { 0 };
            self.key[i] = self.key[(i + 397) % 624] ^ (y >> 1) ^ mix;
        }
        self.pos = 0;
    }

    fn next_u32(&mut self) -> u32 {
        if self.pos == 624 {
            self.twist();
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^ (y >> 18)
    }

    fn next_u64(&mut self) -> u64 {
        let high = u64::from(self.next_u32());
        (high << 32) | u64::from(self.next_u32())
    }

    /// `randint(low, high, dtype=np.uint64)` of the legacy generator: masked rejection.
    fn randint(&mut self, low: u64, high: u64) -> u64 {
        let range = high - 1 - low;
        let mask = u64::MAX.checked_shr(range.leading_zeros()).unwrap_or(0);
        loop {
            let value = self.next_u64() & mask;
            if value <= range {
                return low + value;
            }
        }
    }
}

/// The permutations of a signature: `a` and `b` of each hash.
pub(crate) struct Permutations {
    a: [u64; HASHES],
    b: [u64; HASHES],
}

/// Sorted, deduplicated XXH64 hashes of the 5-word shingles of `words`.
pub(crate) fn shingles(words: &[&str]) -> Vec<u64> {
    if words.len() < SHINGLE {
        return Vec::new();
    }
    let mut buf = String::new();
    let mut out = Vec::with_capacity(words.len() - SHINGLE + 1);
    for w in words.windows(SHINGLE) {
        buf.clear();
        for (i, word) in w.iter().enumerate() {
            if i != 0 {
                buf.push(' ');
            }
            buf.push_str(word);
        }
        out.push(xxh64(buf.as_bytes()));
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Sorted, deduplicated 5-word shingles of a prompt and response with a NUL boundary token
/// between them so moving words across the border changes the shingles.
pub(crate) fn exchange_shingles(prompt_words: &[&str], response_words: &[&str]) -> Vec<u64> {
    if prompt_words.len() + response_words.len() < SHINGLE {
        return Vec::new();
    }
    let mut combined = Vec::with_capacity(prompt_words.len() + 1 + response_words.len());
    combined.extend_from_slice(prompt_words);
    combined.push("\0");
    combined.extend_from_slice(response_words);
    shingles(&combined)
}

impl Permutations {
    /// DataTrove's `MinhashDedupSignature.parameters` for the default config.
    pub(crate) fn new() -> Self {
        let mut rng = Mt19937::new(SEED);
        let mut a = [0; HASHES];
        let mut b = [0; HASHES];
        for x in &mut a {
            *x = rng.randint(1, MERSENNE);
        }
        for x in &mut b {
            *x = rng.randint(0, MERSENNE);
        }
        Self { a, b }
    }

    /// The signature of `words`, or `None` when there are fewer words than a shingle holds.
    pub(crate) fn signature(&self, words: &[&str]) -> Option<[u64; HASHES]> {
        self.signature_from_shingles(&shingles(words))
    }

    /// The signature of precomputed shingle hashes, or `None` when empty.
    pub(crate) fn signature_from_shingles(&self, shingles: &[u64]) -> Option<[u64; HASHES]> {
        if shingles.is_empty() {
            return None;
        }
        let mut sig = [u64::MAX; HASHES];
        for (k, slot) in sig.iter_mut().enumerate() {
            let (a, b) = (self.a[k], self.b[k]);
            for &s in shingles {
                // numpy multiplies and adds uint64 with wrapping, then takes the remainder.
                let v = s.wrapping_mul(a).wrapping_add(b) % MERSENNE;
                *slot = (*slot).min(v);
            }
        }
        Some(sig)
    }
}

/// One key per band: equal bands have equal keys.
pub(crate) fn band_keys(sig: &[u64; HASHES]) -> [u64; BANDS] {
    let mut keys = [0; BANDS];
    for (key, band) in keys.iter_mut().zip(sig.as_chunks::<ROWS>().0) {
        let mut bytes = [0u8; ROWS * 8];
        for (out, v) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(band) {
            *out = v.to_le_bytes();
        }
        *key = xxh64(&bytes);
    }
    keys
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn permutations_are_numpys() {
        // np.random.RandomState(1).randint(1, 2**61 - 1, dtype=np.uint64, size=(1, 112)), then
        // randint(0, 2**61 - 1, ...) on the same generator, numpy 2.6.0.
        let p = Permutations::new();
        assert_eq!(
            p.a[..3],
            [
                775_169_054_918_279_404,
                1_758_426_461_858_698_313,
                2_109_959_069_025_162
            ]
        );
        assert_eq!(p.a[111], 223_865_076_026_037_746);
        assert_eq!(
            p.b[..3],
            [
                1_062_448_801_025_099_917,
                1_324_811_268_927_594_100,
                1_217_488_311_597_731_462
            ]
        );
        assert_eq!(p.b[111], 1_097_409_548_522_419_201);
        assert_eq!(Mt19937::new(1).next_u32(), 1_791_095_845);
    }
}
