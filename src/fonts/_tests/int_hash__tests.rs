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
