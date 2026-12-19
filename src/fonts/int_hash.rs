//! A hasher for the font tables keyed by character codes, CIDs and glyph
//! ids.
//!
//! These maps are filled once per font and read once per glyph, and their
//! keys are integers of at most four bytes. The standard library's SipHash
//! costs more than the lookup it serves there. This hasher is one folded
//! multiplication per key (the product of the key and a multiplier, its two
//! halves combined) and one more by a fixed constant at the end, so that
//! every bit of the key reaches the bits a table picks its slot with. The
//! multiplier and the starting state are drawn
//! once per process, so a file cannot be written to put its codes in one
//! slot.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};

/// A `HashMap` keyed by small integers, hashed with [`IntHasher`].
pub(crate) type IntMap<K, V> = HashMap<K, V, IntHashBuilder>;

/// Builds [`IntHasher`]s with this process's seeds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IntHashBuilder {
    seed: u64,
    multiplier: u64,
}

impl Default for IntHashBuilder {
    fn default() -> Self {
        static SEEDS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
        let &(seed, multiplier) = SEEDS.get_or_init(|| {
            let random = std::collections::hash_map::RandomState::new();
            (random.hash_one(0x5EED_u64), random.hash_one(0xC0DE_u64) | 1)
        });
        Self { seed, multiplier }
    }
}

impl BuildHasher for IntHashBuilder {
    type Hasher = IntHasher;

    fn build_hasher(&self) -> IntHasher {
        IntHasher {
            state: self.seed,
            multiplier: self.multiplier,
        }
    }
}

/// One folded multiplication per integer written; see the module.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IntHasher {
    state: u64,
    multiplier: u64,
}

impl IntHasher {
    #[inline]
    fn mix(&mut self, value: u64) {
        let product = u128::from(self.state ^ value) * u128::from(self.multiplier);
        self.state = (product as u64) ^ ((product >> 64) as u64);
    }
}

impl Hasher for IntHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.mix(u64::from_le_bytes(word));
        }
        self.mix(bytes.len() as u64);
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    /// A last folded multiplication by a fixed odd constant (the 64-bit
    /// golden ratio), so the low bits a table picks its slot with depend on
    /// every bit of the state whatever multiplier the process drew: one
    /// round alone leaves keys that differ only in their high bits in few
    /// slots for some multipliers.
    #[inline]
    fn finish(&self) -> u64 {
        const SPREAD: u64 = 0x9E37_79B9_7F4A_7C15;
        let product = u128::from(self.state) * u128::from(SPREAD);
        (product as u64) ^ ((product >> 64) as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Codes that differ only in their high bits — every multiple of 65 536,
    /// which a multiplication alone would send to one slot of a table of
    /// 65 536 — spread over the slots a table picks with the low bits, for
    /// every seed a process may draw, not only for most of them.
    #[test]
    fn test_codes_differing_in_their_high_bits_take_different_slots_for_every_seed() {
        // A fixed sequence of seeds and multipliers (splitmix64), so the test
        // reads the same draws on every run.
        let mut x: u64 = 0x0123_4567_89AB_CDEF;
        let mut next = || {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for _ in 0..256 {
            let builder = IntHashBuilder {
                seed: next(),
                multiplier: next() | 1,
            };
            let slots: std::collections::HashSet<u64> = (0..4096u32)
                .map(|k| builder.hash_one(k << 16) & 0xFFFF)
                .collect();
            assert!(
                slots.len() > 3500,
                "{} slots of 4096 keys with seed {:#x} and multiplier {:#x}",
                slots.len(),
                builder.seed,
                builder.multiplier
            );
        }
    }

    /// A map with this hasher finds every key it holds and no other.
    #[test]
    fn test_an_int_map_reads_back_what_it_holds() {
        let mut map: IntMap<u32, u32> = IntMap::default();
        for k in (0..100_000u32).step_by(7) {
            map.insert(k, k * 2);
        }
        for k in 0..100_000u32 {
            assert_eq!(map.get(&k).copied(), (k % 7 == 0).then_some(k * 2));
        }
    }
}
