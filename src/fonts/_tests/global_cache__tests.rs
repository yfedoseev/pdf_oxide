use super::*;
use crate::fonts::font_dict::Encoding;
use std::collections::HashMap;

/// Create a minimal FontInfo for testing.
fn make_test_font(name: &str) -> FontInfo {
    FontInfo {
        base_font: name.to_string(),
        subtype: "Type1".to_string(),
        encoding: Encoding::Standard("WinAnsiEncoding".to_string()),
        to_unicode: None,
        font_weight: None,
        flags: None,
        stem_v: None,
        ascent: crate::model::text::DEFAULT_ASCENT_EM,
        declared_ascent: None,
        declared_descent: None,
        descent: crate::model::text::DEFAULT_DESCENT_EM,
        embedded_font_data: None,
        truetype_cmap: std::sync::OnceLock::new(),
        embedded_glyph_names: std::sync::OnceLock::new(),
        cid_unicode_guessed: std::sync::OnceLock::new(),
        load_warnings: Vec::new(),
        cid_codes_are_glyph_ids: std::sync::OnceLock::new(),
        cid_font_described: false,
        names_font_program: false,
        is_truetype_font: false,
        cid_to_gid_map: None,
        cid_system_info: None,
        cid_font_type: None,
        widths: None,
        first_char: None,
        last_char: None,
        font_matrix_a: 0.001,
        type3_em: None,
        default_width: 600.0,
        cid_widths: None,
        cid_default_width: 1000.0,
        has_explicit_dw: false,
        cff_gid_map: None,
        cff_cid_to_gid: None,
        encoding_cmap: None,
        multi_char_map: HashMap::new(),
        byte_to_char_table: std::sync::OnceLock::new(),
        glyph_tables: Default::default(),
        type0_unicode_memo: std::sync::Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )),
        byte_to_width_table: std::sync::OnceLock::new(),
        weight_memo: std::sync::OnceLock::new(),
        italic_memo: std::sync::OnceLock::new(),
        std14_memo: std::sync::OnceLock::new(),
        name_flags_memo: std::sync::OnceLock::new(),
        space_width_memo: std::sync::OnceLock::new(),
        diff_glyph_names: std::collections::HashMap::new(),
        base_encoding: None,
        wmode: 0,
        cid_vertical_metrics: None,
        cid_default_vertical_metrics: crate::fonts::VerticalMetrics::SPEC_DEFAULT,
        cjk_substitution: None,
        missing_width: None,
    }
}

// ---- Unit tests for FifoFontCache (no global state, safe for parallel execution) ----

#[test]
fn test_fifo_cache_insert_and_get() {
    let mut cache = FifoFontCache::new(16, usize::MAX);
    let font = Arc::new(make_test_font("Helvetica"));

    assert!(cache.get(100).is_none());

    cache.insert(100, Arc::clone(&font));
    let cached = cache.get(100);
    assert!(cached.is_some());
    assert_eq!(cached.unwrap().base_font, "Helvetica");
}

#[test]
fn test_fifo_cache_eviction() {
    let mut cache = FifoFontCache::new(3, usize::MAX);

    cache.insert(10, Arc::new(make_test_font("F1")));
    cache.insert(20, Arc::new(make_test_font("F2")));
    cache.insert(30, Arc::new(make_test_font("F3")));

    // Reads do not affect eviction order (FIFO, not LRU).
    cache.get(10);

    // Insert F4 — evicts F1 (first in).
    cache.insert(40, Arc::new(make_test_font("F4")));

    assert!(cache.get(10).is_none(), "F1 (oldest) should have been evicted");
    assert!(cache.get(20).is_some(), "F2 should still be cached");
    assert!(cache.get(30).is_some(), "F3 should still be cached");
    assert!(cache.get(40).is_some(), "F4 should be cached");
}

#[test]
fn test_fifo_cache_clear() {
    let mut cache = FifoFontCache::new(16, usize::MAX);
    cache.insert(1, Arc::new(make_test_font("A")));
    cache.insert(2, Arc::new(make_test_font("B")));
    assert_eq!(cache.len(), 2);

    cache.clear();
    assert_eq!(cache.len(), 0);
    assert!(cache.get(1).is_none());
}

#[test]
fn test_fifo_cache_set_capacity() {
    let mut cache = FifoFontCache::new(16, usize::MAX);

    for i in 0..5 {
        cache.insert(i, Arc::new(make_test_font(&format!("Font{}", i))));
    }
    assert_eq!(cache.len(), 5);

    // Shrink to 2 — evicts the 3 oldest entries (0,1,2); 3,4 survive.
    cache.set_capacity(2);
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.capacity(), 2);
    assert!(cache.get(3).is_some());
    assert!(cache.get(4).is_some());
}

#[test]
fn test_fifo_cache_duplicate_key_update() {
    let mut cache = FifoFontCache::new(16, usize::MAX);

    cache.insert(50, Arc::new(make_test_font("OldFont")));
    assert_eq!(cache.get(50).unwrap().base_font, "OldFont");

    cache.insert(50, Arc::new(make_test_font("NewFont")));
    assert_eq!(cache.get(50).unwrap().base_font, "NewFont");
    assert_eq!(cache.len(), 1, "Duplicate key should not increase size");
}

#[test]
fn test_fifo_cache_eviction_order_is_insertion_order() {
    let mut cache = FifoFontCache::new(3, usize::MAX);
    cache.insert(1, Arc::new(make_test_font("A")));
    cache.insert(2, Arc::new(make_test_font("B")));
    cache.insert(3, Arc::new(make_test_font("C")));

    // Reads don't change order; inserting evicts the first-inserted key.
    cache.get(1);
    cache.get(3);
    cache.insert(4, Arc::new(make_test_font("D")));
    assert!(cache.get(1).is_none(), "Key 1 (first in) should be evicted");
    assert!(cache.get(2).is_some());
    assert!(cache.get(3).is_some());
    assert!(cache.get(4).is_some());
}

#[test]
fn test_a_cached_font_is_served_only_for_the_digest_it_was_stored_with() {
    let mut cache = FifoFontCache::new(16, usize::MAX);
    let a = FontDigest([0xA0; 32]);
    let mut b_bytes = [0xA0; 32];
    b_bytes[31] = 0xB0;
    let b = FontDigest(b_bytes);
    // Same 64-bit key, different fonts.
    assert_eq!(a.key(), b.key());
    let key = a.key();

    cache.insert_checked(key, a, Arc::new(make_test_font("FontA")));
    assert_eq!(cache.get_checked(key, &a).unwrap().base_font, "FontA");
    assert!(cache.get_checked(key, &b).is_none(), "a colliding key must not hit");

    cache.insert_checked(key, b, Arc::new(make_test_font("FontB")));
    assert_eq!(cache.get_checked(key, &b).unwrap().base_font, "FontB");
    assert!(cache.get_checked(key, &a).is_none(), "the replaced font must miss");
    assert_eq!(cache.len(), 1);
}

#[test]
fn test_a_key_only_entry_never_satisfies_a_digest_checked_lookup() {
    let mut cache = FifoFontCache::new(16, usize::MAX);
    let d = FontDigest([0x11; 32]);
    cache.insert(d.key(), Arc::new(make_test_font("Unchecked")));
    assert!(cache.get(d.key()).is_some());
    assert!(cache.get_checked(d.key(), &d).is_none());
}

#[test]
fn test_font_digest_hasher_is_sha256_of_the_bytes_written() {
    use std::hash::Hasher;
    let mut h = FontDigestHasher::new();
    h.write(b"abc");
    let d = h.digest();
    // SHA-256("abc"), FIPS 180-2 appendix B.1.
    assert_eq!(&d.0[..8], &[0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea]);
    assert_eq!(d.key(), 0xba78_16bf_8f01_cfea);
}

/// Integer writes are fixed-width little-endian, `usize` as 64 bits, so
/// the digest is the same on every platform. The expected bytes are
/// written out by hand, not produced by the hasher under test.
#[test]
fn test_font_digest_hasher_writes_integers_as_fixed_little_endian_bytes() {
    use std::hash::Hasher;
    let digest_of = |bytes: &[u8]| {
        let mut h = FontDigestHasher::new();
        h.update(bytes);
        h.digest()
    };
    let mut h = FontDigestHasher::new();
    h.write_u16(0x0102);
    h.write_u32(0x0304_0506);
    h.write_usize(7);
    h.write_i64(-2);
    assert_eq!(
        h.digest(),
        digest_of(&[
            0x02, 0x01, // u16
            0x06, 0x05, 0x04, 0x03, // u32
            7, 0, 0, 0, 0, 0, 0, 0, // usize, as u64
            0xFE, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, // i64 -2
        ])
    );
    let mut h = FontDigestHasher::new();
    h.update_len_prefixed(b"ab");
    assert_eq!(h.digest(), digest_of(&[2, 0, 0, 0, 0, 0, 0, 0, b'a', b'b']));
}

// ---- Integration test for global API (single test to avoid parallel interference) ----

#[test]
#[allow(deprecated)]
fn test_global_api_insert_get_clear_stats() {
    // Use very high unique keys to avoid collisions with other tests
    let key_base = 9_000_000u64;

    // Insert
    let font = Arc::new(make_test_font("GlobalTestFont"));
    global_font_cache_insert(key_base, Arc::clone(&font));

    // Get (hit)
    let cached = global_font_cache_get(key_base);
    assert!(cached.is_some());
    assert_eq!(cached.unwrap().base_font, "GlobalTestFont");

    // Get (miss)
    assert!(global_font_cache_get(key_base + 999).is_none());

    // Stats: size should be at least 1
    let (size, cap) = global_font_cache_stats();
    assert!(size >= 1);
    assert!(cap > 0);

    // Clear and verify
    clear_global_font_cache();
    assert!(global_font_cache_get(key_base).is_none());

    let (size_after, _) = global_font_cache_stats();
    assert_eq!(size_after, 0);

    // Restore capacity in case another test changed it
    set_global_font_cache_capacity(DEFAULT_MAX_ENTRIES);
}
