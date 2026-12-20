//! Process-level cross-document font cache.
//!
//! When processing multiple PDFs in sequence or parallel, the same font programs
//! (e.g., Helvetica, Times-Roman, Arial) appear repeatedly across documents.
//! This module provides a global LRU cache keyed by font identity hash so that
//! already-parsed `FontInfo` instances can be reused across documents without
//! re-parsing.
//!
//! The cache is safe for concurrent access from multiple threads and uses an
//! LRU eviction policy to bound memory usage.
//!
//! # Usage
//!
//! The cache is integrated automatically into `PdfDocument::load_fonts()`.
//! For explicit memory management, call `clear_global_font_cache` between
//! batches or when reclaiming memory.
//!
//! ```no_run
//! use pdf_oxide::fonts::global_cache::{clear_global_font_cache, global_font_cache_stats};
//!
//! // Process many PDFs... fonts are cached automatically
//!
//! // Check cache statistics
//! let (size, capacity) = global_font_cache_stats();
//! println!("Global font cache: {}/{} entries", size, capacity);
//!
//! // Clear when done to free memory
//! clear_global_font_cache();
//! ```

use super::FontInfo;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, OnceLock, RwLock};

/// Default maximum number of entries in the global font cache.
/// 1024 fonts covers typical batch processing workloads (most documents use
/// 5-15 fonts, so this handles ~70-200 unique documents before eviction).
const DEFAULT_MAX_ENTRIES: usize = 1024;

/// Default budget for the bytes the cache retains, 256 MiB.
///
/// Every cached font keeps its embedded program alive, and a CJK program
/// runs to tens of megabytes, so an entry count alone is size-blind: a
/// process that had met heavy documents held their fonts for the rest of
/// its life and reached 4.15 GB resident after 250 documents while no single
/// document peaked above 51 MB. The budget is the bound the
/// cache was always meant to be; the entry count stays as a second one.
const DEFAULT_MAX_BYTES: usize = 256 * 1024 * 1024;

/// The SHA-256 digest of a font's resolved object graph: its full identity.
///
/// A 64-bit cache key alone cannot tell two fonts apart once their keys
/// collide, and with a public, unkeyed hash a collision can be produced on
/// purpose. The digest is stored with each cached font and must match on a
/// hit, so a cached font is only ever served for a font with the same content.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FontDigest(pub(crate) [u8; 32]);

impl FontDigest {
    /// The 64-bit cache key: the digest's first eight bytes, big-endian.
    pub(crate) fn key(&self) -> u64 {
        let mut head = [0u8; 8];
        head.copy_from_slice(&self.0[..8]);
        u64::from_be_bytes(head)
    }
}

/// A SHA-256 accumulator that produces a [`FontDigest`].
///
/// The font identity walk feeds it explicit bytes through [`Self::update`]
/// and [`Self::update_len_prefixed`]. It also implements
/// [`std::hash::Hasher`]; every integer write is overridden to feed fixed
/// little-endian bytes (`usize`/`isize` as 64-bit), so a digest never
/// depends on the platform's endianness or pointer width. A `str` written
/// through `Hash` goes through the standard library's unstable `write_str`
/// default; feed strings with [`Self::update_len_prefixed`] instead.
#[derive(Default)]
pub(crate) struct FontDigestHasher(sha2::Sha256);

impl FontDigestHasher {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Feed `bytes` as they are.
    pub(crate) fn update(&mut self, bytes: &[u8]) {
        use sha2::Digest;
        self.0.update(bytes);
    }

    /// Feed `bytes` behind their length as a little-endian `u64`, so two
    /// adjacent fields can never run together.
    pub(crate) fn update_len_prefixed(&mut self, bytes: &[u8]) {
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    /// The digest of everything written so far.
    pub(crate) fn digest(self) -> FontDigest {
        use sha2::Digest;
        let out = self.0.finalize();
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&out[..]);
        FontDigest(bytes)
    }
}

impl std::hash::Hasher for FontDigestHasher {
    fn write(&mut self, bytes: &[u8]) {
        use sha2::Digest;
        self.0.update(bytes);
    }

    fn write_u8(&mut self, i: u8) {
        self.update(&[i]);
    }

    fn write_u16(&mut self, i: u16) {
        self.update(&i.to_le_bytes());
    }

    fn write_u32(&mut self, i: u32) {
        self.update(&i.to_le_bytes());
    }

    fn write_u64(&mut self, i: u64) {
        self.update(&i.to_le_bytes());
    }

    fn write_u128(&mut self, i: u128) {
        self.update(&i.to_le_bytes());
    }

    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }

    fn write_i8(&mut self, i: i8) {
        self.update(&i.to_le_bytes());
    }

    fn write_i16(&mut self, i: i16) {
        self.update(&i.to_le_bytes());
    }

    fn write_i32(&mut self, i: i32) {
        self.update(&i.to_le_bytes());
    }

    fn write_i64(&mut self, i: i64) {
        self.update(&i.to_le_bytes());
    }

    fn write_i128(&mut self, i: i128) {
        self.update(&i.to_le_bytes());
    }

    fn write_isize(&mut self, i: isize) {
        self.write_i64(i as i64);
    }

    fn finish(&self) -> u64 {
        FontDigestHasher(self.0.clone()).digest().key()
    }
}

/// A cached font and the digest it was stored under, if any.
struct CachedFont {
    /// `None` for an entry stored through the public, key-only
    /// [`global_font_cache_insert`]; such an entry never satisfies a
    /// digest-checked lookup.
    digest: Option<FontDigest>,
    font: Arc<FontInfo>,
}

/// A bounded font cache with FIFO eviction.
///
/// Lookups are read-only (`&self`) so the cache can live behind an `RwLock`
/// and serve concurrent readers without contention — font loading is read-heavy
/// (one insert per unique font, many hits). Eviction is first-in-first-out
/// rather than LRU; the cache is correctness-neutral (a miss just re-parses the
/// same font to the same result), so the policy only affects memory/perf.
struct FifoFontCache {
    entries: HashMap<u64, CachedFont>,
    /// Keys in insertion order, for FIFO eviction.
    order: VecDeque<u64>,
    max_entries: usize,
    /// Bytes the cached fonts retain, by [`FontInfo::retained_bytes`].
    bytes: usize,
    max_bytes: usize,
}

impl FifoFontCache {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(max_entries.min(512)),
            order: VecDeque::new(),
            max_entries,
            bytes: 0,
            max_bytes,
        }
    }

    fn get(&self, key: u64) -> Option<Arc<FontInfo>> {
        self.entries.get(&key).map(|e| Arc::clone(&e.font))
    }

    /// The font under `key` only when it was stored with `digest`; an entry
    /// under the same key with another digest (or none) is a miss.
    fn get_checked(&self, key: u64, digest: &FontDigest) -> Option<Arc<FontInfo>> {
        self.entries
            .get(&key)
            .filter(|e| e.digest.as_ref() == Some(digest))
            .map(|e| Arc::clone(&e.font))
    }

    fn insert(&mut self, key: u64, font: Arc<FontInfo>) {
        self.insert_entry(key, None, font);
    }

    fn insert_checked(&mut self, key: u64, digest: FontDigest, font: Arc<FontInfo>) {
        self.insert_entry(key, Some(digest), font);
    }

    fn insert_entry(&mut self, key: u64, digest: Option<FontDigest>, font: Arc<FontInfo>) {
        // A present key is replaced in place, keeping its FIFO position; a new
        // key gets an `order` entry and may evict the oldest while either
        // bound is exceeded.
        let size = font.retained_bytes();
        if let Some(previous) = self.entries.insert(key, CachedFont { digest, font }) {
            self.bytes = self.bytes - previous.font.retained_bytes() + size;
            self.evict_to_bounds();
            return;
        }
        self.bytes += size;
        self.order.push_back(key);
        self.evict_to_bounds();
    }

    /// Drop the oldest entries until both the entry and the byte bound hold.
    fn evict_to_bounds(&mut self) {
        while self.entries.len() > self.max_entries || self.bytes > self.max_bytes {
            match self.order.pop_front() {
                Some(old) => {
                    if let Some(entry) = self.entries.remove(&old) {
                        self.bytes = self.bytes.saturating_sub(entry.font.retained_bytes());
                    }
                },
                None => break,
            }
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn capacity(&self) -> usize {
        self.max_entries
    }

    fn clear(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.bytes = 0;
    }

    fn set_capacity(&mut self, new_max: usize) {
        self.max_entries = new_max;
        self.evict_to_bounds();
    }

    fn set_byte_budget(&mut self, new_max: usize) {
        self.max_bytes = new_max;
        self.evict_to_bounds();
    }
}

/// Global singleton font cache, initialized on first access.
static GLOBAL_FONT_CACHE: OnceLock<RwLock<FifoFontCache>> = OnceLock::new();

/// Get or initialize the global font cache.
fn cache() -> &'static RwLock<FifoFontCache> {
    GLOBAL_FONT_CACHE
        .get_or_init(|| RwLock::new(FifoFontCache::new(DEFAULT_MAX_ENTRIES, DEFAULT_MAX_BYTES)))
}

/// Look up a font in the global cross-document cache by a bare 64-bit key.
///
/// Returns the entry stored under `identity_hash`, whatever font it is: the
/// key is not checked against the font's content. Document loading does not
/// use this function; it looks fonts up by their full SHA-256 identity, and
/// an entry stored through [`global_font_cache_insert`] is never served to it.
#[deprecated(
    since = "0.3.80",
    note = "unchecked 64-bit key; document loading looks fonts up by their full SHA-256 \
            identity and never reads entries stored through `global_font_cache_insert`"
)]
pub fn global_font_cache_get(identity_hash: u64) -> Option<Arc<FontInfo>> {
    // Concurrent read lock; on poison (another thread panicked) skip the cache
    // rather than propagating the panic — font loading should still work.
    cache().read().ok()?.get(identity_hash)
}

/// Insert a font into the global cross-document cache under a bare 64-bit
/// key, replacing any entry under that key.
///
/// The entry carries no content digest, so document loading — which looks
/// fonts up by their full SHA-256 identity — never serves it; only
/// [`global_font_cache_get`] reads it back. It does count toward the cache's
/// entry and byte bounds.
#[deprecated(
    since = "0.3.80",
    note = "unchecked 64-bit key; document loading never serves an entry stored here, \
            it caches fonts by their full SHA-256 identity itself"
)]
pub fn global_font_cache_insert(identity_hash: u64, font: Arc<FontInfo>) {
    if let Ok(mut guard) = cache().write() {
        guard.insert(identity_hash, font);
    }
}

/// Look up a font whose full identity is `digest`: a hit requires the entry
/// under `digest.key()` to have been stored with the same digest, so two
/// different fonts whose 64-bit keys collide never share an entry.
pub(crate) fn global_font_cache_get_checked(digest: &FontDigest) -> Option<Arc<FontInfo>> {
    cache().read().ok()?.get_checked(digest.key(), digest)
}

/// Insert a parsed font under `digest.key()`, recording `digest` so that only
/// a lookup for the same font content can hit it. A previous entry under the
/// same key is replaced.
pub(crate) fn global_font_cache_insert_checked(digest: FontDigest, font: Arc<FontInfo>) {
    if let Ok(mut guard) = cache().write() {
        guard.insert_checked(digest.key(), digest, font);
    }
}

/// Clear all entries from the global font cache.
///
/// Call this between batch processing runs or when you need to reclaim memory.
/// Subsequent `PdfDocument` operations will rebuild the cache as fonts are
/// encountered.
///
/// # Example
///
/// ```no_run
/// use pdf_oxide::fonts::global_cache::clear_global_font_cache;
///
/// // After processing a batch of PDFs
/// clear_global_font_cache();
/// ```
pub fn clear_global_font_cache() {
    if let Ok(mut guard) = cache().write() {
        guard.clear();
    }
}

/// Return the current size and capacity of the global font cache.
///
/// Returns `(current_entries, max_capacity)`.
///
/// # Example
///
/// ```no_run
/// use pdf_oxide::fonts::global_cache::global_font_cache_stats;
///
/// let (size, capacity) = global_font_cache_stats();
/// println!("Global font cache: {}/{} entries", size, capacity);
/// ```
pub fn global_font_cache_stats() -> (usize, usize) {
    cache()
        .read()
        .map(|guard| (guard.len(), guard.capacity()))
        .unwrap_or((0, 0))
}

/// Set the maximum number of entries in the global font cache.
///
/// If `max_entries` is smaller than the current cache size, the least-recently-used
/// entries are evicted immediately. Setting this to 0 effectively disables caching
/// (all inserts are immediately evicted).
///
/// # Example
///
/// ```no_run
/// use pdf_oxide::fonts::global_cache::set_global_font_cache_capacity;
///
/// // Increase cache for large batch processing
/// set_global_font_cache_capacity(4096);
/// ```
pub fn set_global_font_cache_capacity(max_entries: usize) {
    if let Ok(mut guard) = cache().write() {
        guard.set_capacity(max_entries);
    }
}

/// The bytes the global font cache currently retains, and its byte budget.
///
/// The size counts each font's embedded program and its larger tables
/// ([`FontInfo::retained_bytes`]); it is an estimate of heap use, not a
/// measurement. The budget defaults to 256 MiB.
pub fn global_font_cache_byte_stats() -> (usize, usize) {
    cache()
        .read()
        .map(|guard| (guard.bytes, guard.max_bytes))
        .unwrap_or((0, 0))
}

/// Set the byte budget of the global font cache.
///
/// The oldest fonts are evicted at once until the retained size fits. A
/// long-lived service that meets heavy CJK documents wants this bound, not
/// the entry count: a thousand fonts of a few kilobytes and a thousand of
/// twenty megabytes are the same number of entries. Setting
/// it to 0 disables caching.
///
/// # Example
///
/// ```no_run
/// use pdf_oxide::fonts::global_cache::set_global_font_cache_byte_budget;
///
/// // A worker with 2 GB to spend keeps fonts to 64 MiB of it.
/// set_global_font_cache_byte_budget(64 * 1024 * 1024);
/// ```
pub fn set_global_font_cache_byte_budget(max_bytes: usize) {
    if let Ok(mut guard) = cache().write() {
        guard.set_byte_budget(max_bytes);
    }
}

#[cfg(test)]
mod tests {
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
}
