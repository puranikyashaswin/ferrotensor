//! A digest that is the same in every build and release, for what a checkpoint
//! records and a later run compares. It tells apart files and data that differ
//! by accident; it is no defence against someone who wants a collision.

/// FNV-1a with a 64-bit state.
#[derive(Clone, Copy, Debug)]
pub struct Digest(u64);

impl Default for Digest {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Digest {
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    /// Adds `bytes`, one at a time, as FNV-1a does.
    pub fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(Self::PRIME);
        }
    }

    /// Adds one number in a single step.
    pub fn write_u64(&mut self, value: u64) {
        self.0 = (self.0 ^ value).wrapping_mul(Self::PRIME);
    }

    /// Adds the length of `ids` and then the ids, two to a step.
    // A data set can hold billions of them.
    pub fn write_ids(&mut self, ids: &[u32]) {
        self.write_u64(ids.len() as u64);
        let (pairs, rest) = ids.as_chunks::<2>();
        for &[low, high] in pairs {
            self.write_u64(u64::from(low) | u64::from(high) << 32);
        }
        for &id in rest {
            self.write_u64(u64::from(id));
        }
    }

    /// Adds the length of `bytes` and then the bytes, eight to a step.
    pub fn write_long(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        let (words, rest) = bytes.as_chunks::<8>();
        for &word in words {
            self.write_u64(u64::from_le_bytes(word));
        }
        self.write(rest);
    }

    /// The digest of everything added.
    pub fn finish(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::Digest;

    fn of(bytes: &[u8]) -> u64 {
        let mut digest = Digest::default();
        digest.write(bytes);
        digest.finish()
    }

    /// The published FNV-1a test values: a checkpoint written by one build is
    /// compared by another, so the function cannot change.
    #[test]
    fn bytes_give_the_published_fnv_1a_values() {
        assert_eq!(of(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(of(b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(of(b"foobar"), 0x8594_4171_f739_67e8);
        let mut byte = Digest::default();
        byte.write_u64(u64::from(b'a'));
        assert_eq!(byte.finish(), of(b"a"));
    }
}
