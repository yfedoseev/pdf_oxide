//! ToUnicode CMap parser with optimized state machine and binary search.
//!
//! CMap (Character Map) streams define the mapping from character codes
//! to Unicode characters. This is essential for text extraction when fonts
//! use custom encodings.
//!
//! Phase 4, Task 4.4
//! Phase 4.1: Advanced CMap Directives support
//!   - beginnotdefrange sections (fallback for unmapped characters)
//!   - Escape sequences for special characters (space, tab, newline, etc.)
//!   - Flexible whitespace in CMap syntax
//!
//! Phase 5.2: Global CMap Caching System
//!   - Global cache prevents re-parsing of identical CMaps across fonts
//!   - Reference counting with `Arc<CMap>` for efficient sharing
//!   - Cache keyed by stream hash for fast lookup
//!   - Thread-safe design using Mutex and Arc
//!
//! Phase 5.3: Optimized CMap Parsing
//!   - State machine parser replacing regex-based approach
//!   - Binary search for O(log n) range lookups
//!   - Support for 100k+ entry CMaps
//!   - 20-40% faster parsing performance

use super::int_hash::IntMap;
use crate::cache::MutexExt;
use crate::error::Result;
use regex::Regex;
use std::sync::{Arc, Mutex};

/// A range entry for efficient binary search lookups.
///
/// Stores start and end character codes with the corresponding target Unicode.
/// Used for fast O(log n) range lookups in large CMaps.
#[derive(Clone, Debug)]
struct RangeEntry {
    start: u32,
    end: u32,
    target: u32,
}

/// A character map from character codes to Unicode strings.
///
/// Optimized storage for efficient lookups:
/// - `chars`: a map (integer-keyed hash) for the codes mapped one at a time:
///   bfchar entries, short or non-sequential bfrange entries, and any code a
///   definition read after a run gave its own value (direct lookup O(1))
/// - `ranges`: sorted, non-overlapping runs of codes mapped in sequence, for
///   binary search (O(log n))
/// - `notdef_ranges`: Sorted Vec for fallback mappings
/// - `code_width`: Maximum code width in bytes (1 or 2), from `begincodespacerange`
///
/// Keys are character codes (typically 1-4 bytes), values are Unicode strings.
/// We use u32 to support multi-byte character codes found in CID fonts.
#[derive(Clone, Debug)]
pub struct CMap {
    /// Codes mapped one at a time (see the type's documentation)
    chars: IntMap<u32, String>,
    /// Range mappings for O(log n) binary search lookups
    ranges: Vec<RangeEntry>,
    /// Undefined range fallbacks for unmapped codes
    notdef_ranges: Vec<RangeEntry>,
    /// Maximum character code width in bytes, derived from `begincodespacerange`.
    ///
    /// - `1` (default) means single-byte codes (standard simple fonts).
    /// - `2` means two-byte codes (CJK composite fonts, Identity-H CMaps).
    ///
    /// Set during parsing if any codespace entry has a 2-byte (4-hex-digit) hex string.
    /// Used by the text extractor to decide whether to read 1 or 2 bytes per character
    /// from the PDF content stream (§9.7.5 "CMaps").
    pub code_width: u8,
    /// Writing mode declared by the CMap stream via `/WMode 0 def` or `/WMode 1 def`.
    ///
    /// - `0` (default): horizontal writing — per-glyph advance is along the x-axis.
    /// - `1`: vertical writing — per-glyph advance is along the y-axis and the
    ///   per-CID vertical-origin offset `(v_x, v_y)` shifts the glyph from its
    ///   horizontal origin to its vertical origin before painting.
    ///
    /// Populated by `parse_tounicode_cmap` when the CMap source contains a
    /// `/WMode <int> def` directive (ISO 32000-1:2008 §9.7.5.4 / Adobe CMap and
    /// CIDFont Files Specification §7.2). Predefined PDF CMaps whose names end
    /// in `-V` (Identity-V, UniJIS-UTF16-V, UniGB-UTF16-V, UniCNS-UTF16-V,
    /// UniKS-UTF16-V) and the bare legacy `V` are detected separately on
    /// `FontInfo` from the encoding name; this field is the authoritative
    /// signal for *embedded* CMap streams which may carry `/WMode 1` even when
    /// their `/CMapName` does not advertise a `-V` suffix.
    pub wmode: u8,
    /// The lowest code mapped to U+0020, found once: the space width is
    /// asked for at every seam between runs, and a table of many entries
    /// scanned each time made that cost grow with the table.
    space_code: std::sync::OnceLock<Option<u32>>,
    /// Whether parsing stopped short of the CMap's mappings at the read
    /// budget, leaving the rest unmapped. Kept on the map, which caches share
    /// between documents, so each extraction using it can report it.
    cut: bool,
}

impl CMap {
    /// Whether the CMap maps more codes than were read (see
    /// `MAX_TOUNICODE_CODES`): the codes past the budget are unmapped.
    pub fn is_cut(&self) -> bool {
        self.cut
    }

    /// Approximate heap bytes of the parsed tables.
    pub fn retained_bytes(&self) -> usize {
        // A `HashMap<u32, String>` entry is the key, the String header and
        // its bytes, plus table overhead; ranges are three words each.
        self.chars
            .values()
            .map(|v| 4 + 24 + v.len() + 8)
            .sum::<usize>()
            + (self.ranges.len() + self.notdef_ranges.len()) * 3 * 4
    }

    /// Unicode string for a character code.
    ///
    /// 1. `chars` (codes mapped one at a time) — O(1), borrowed.
    /// 2. `ranges` (runs of codes mapped in sequence) — O(log n) binary
    ///    search; the value is computed (`target + (code - start)`), so owned.
    /// 3. `notdef_ranges` fallback.
    ///
    /// `chars` is checked first and holds the document-order-correct value for
    /// any code a definition read after a run redefined (§9.10.3); a run never
    /// holds a code an entry read after it defined.
    pub fn get(&self, code: &u32) -> Option<std::borrow::Cow<'_, str>> {
        if let Some(s) = self.chars.get(code) {
            return Some(std::borrow::Cow::Borrowed(s));
        }

        if let Some(ch) = self.range_char(*code) {
            return Some(std::borrow::Cow::Owned(ch.to_string()));
        }

        for range in &self.notdef_ranges {
            if range.start <= *code && *code <= range.end {
                if let Some(s) = self.chars.get(&range.target) {
                    return Some(std::borrow::Cow::Borrowed(s));
                }
            }
        }

        None
    }

    /// Every code the CMap maps to exactly one character, with that
    /// character, as [`Self::get`] reads it; each code once.
    pub(crate) fn single_char_mappings(&self) -> impl Iterator<Item = (u32, char)> + '_ {
        // Ranges may overlap: walked in order of their starts, each code
        // past the furthest end seen so far.
        let mut spans: Vec<(u32, u32)> = self.ranges.iter().map(|r| (r.start, r.end)).collect();
        spans.sort_unstable();
        let mut next = 0u64;
        let range_codes = spans
            .into_iter()
            .flat_map(move |(start, end)| {
                let from = u64::from(start).max(next);
                next = next.max(u64::from(end) + 1);
                (from..=u64::from(end)).filter_map(|code| u32::try_from(code).ok())
            })
            .filter(|code| !self.chars.contains_key(code));
        self.chars
            .keys()
            .copied()
            .chain(range_codes)
            .filter_map(move |code| {
                let text = self.get(&code)?;
                let mut chars = text.chars();
                let c = chars.next()?;
                chars.next().is_none().then_some((code, c))
            })
    }

    /// The lowest character code that maps to exactly `ch`, if any.
    pub fn lowest_code_for(&self, ch: char) -> Option<u32> {
        let mut buf = [0u8; 4];
        let target: &str = ch.encode_utf8(&mut buf);
        let in_chars = self
            .chars
            .iter()
            .filter(|(_, v)| v.as_str() == target)
            .map(|(&c, _)| c)
            .min();
        let cp = ch as u32;
        let in_ranges = self
            .ranges
            .iter()
            .filter(|r| cp >= r.target && cp - r.target <= r.end - r.start)
            .map(|r| r.start + (cp - r.target))
            // A code `chars` redefined does not take the range's value.
            .filter(|c| !self.chars.contains_key(c))
            .min();
        in_chars.into_iter().chain(in_ranges).min()
    }

    /// Collapse long contiguous runs in `chars` into `ranges`, cutting the
    /// persistent memory of large sequential bfranges (e.g. `<0000><FFFF>`
    /// expands to ~65 536 `String`s, shared via `Arc` in the global cache).
    ///
    /// Operates on the *final* `chars` state, so any code a later definition
    /// redefined already holds the document-order-correct value (§9.10.3)
    /// — compressing it cannot change semantics. A run is collapsed only when
    /// both the code and its single-char codepoint are contiguous and the run
    /// is long enough to be worth it; multi-char (ligature) values and
    /// notdef-range targets are left in `chars`.
    fn compress_sequential_ranges(&mut self) {
        const MIN_RUN: usize = MIN_RANGE_RUN;

        let notdef_targets: std::collections::HashSet<u32> =
            self.notdef_ranges.iter().map(|r| r.target).collect();

        // (code, codepoint) for single-char entries, sorted by code. A code
        // inside a run kept as a range holds a later definition's value,
        // which the run's must not take back: it stays as it is.
        let mut singles: Vec<(u32, u32)> = self
            .chars
            .iter()
            .filter(|(c, _)| !notdef_targets.contains(c))
            .filter(|(&c, _)| self.range_covering(c).is_none())
            .filter_map(|(&c, s)| {
                let mut it = s.chars();
                match (it.next(), it.next()) {
                    (Some(ch), None) => Some((c, ch as u32)),
                    _ => None,
                }
            })
            .collect();
        if singles.len() < MIN_RUN {
            return;
        }
        singles.sort_unstable_by_key(|&(c, _)| c);

        let mut i = 0;
        while i < singles.len() {
            let mut j = i;
            while j + 1 < singles.len()
                && singles[j + 1].0 == singles[j].0 + 1
                && singles[j + 1].1 == singles[j].1 + 1
            {
                j += 1;
            }
            if j - i + 1 >= MIN_RUN {
                self.ranges.push(RangeEntry {
                    start: singles[i].0,
                    end: singles[j].0,
                    target: singles[i].1,
                });
                for &(c, _) in &singles[i..=j] {
                    self.chars.remove(&c);
                }
            }
            i = j + 1;
        }
        self.ranges.sort_unstable_by_key(|r| r.start);
    }

    /// The run kept as a range that covers `code`, if any. The runs are
    /// sorted by their first code and do not overlap.
    fn range_covering(&self, code: u32) -> Option<&RangeEntry> {
        let pos = self.ranges.binary_search_by(|r| {
            if r.end < code {
                std::cmp::Ordering::Less
            } else if r.start > code {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
        pos.ok().map(|pos| &self.ranges[pos])
    }

    /// The character a run kept as a range gives `code`: the run's first
    /// character counted up by the code's place in it (§9.10.3). A place
    /// past the last scalar or in the surrogates maps nothing, as the code
    /// mapped nothing when the run was read a code at a time.
    fn range_char(&self, code: u32) -> Option<char> {
        let r = self.range_covering(code)?;
        char::from_u32(r.target.wrapping_add(code - r.start))
    }

    /// Define the codes of one sequential `bfrange` as one run, after every
    /// entry read before it: the codes it covers lose what those entries
    /// gave them, the earlier runs it overlaps are cut back to the codes it
    /// leaves them, and an entry read after it takes its code back from it
    /// (`chars` is looked in first). The runs are sorted afterwards.
    fn define_run(&mut self, run: RangeEntry) {
        let covered = (run.end - run.start) as usize + 1;
        if self.chars.len() <= covered {
            self.chars.retain(|c, _| *c < run.start || *c > run.end);
        } else {
            for c in run.start..=run.end {
                self.chars.remove(&c);
            }
        }
        let mut kept = Vec::with_capacity(self.ranges.len() + 2);
        for r in self.ranges.drain(..) {
            if r.end < run.start || r.start > run.end {
                kept.push(r);
                continue;
            }
            if r.start < run.start {
                kept.push(RangeEntry {
                    start: r.start,
                    end: run.start - 1,
                    target: r.target,
                });
            }
            if r.end > run.end {
                kept.push(RangeEntry {
                    start: run.end + 1,
                    end: r.end,
                    target: r.target.wrapping_add(run.end + 1 - r.start),
                });
            }
        }
        kept.push(run);
        self.ranges = kept;
    }

    /// Check if the CMap is empty.
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty() && self.ranges.is_empty() && self.notdef_ranges.is_empty()
    }

    /// Get the number of mappings.
    pub fn len(&self) -> usize {
        self.chars.len() + self.ranges.len() + self.notdef_ranges.len()
    }

    /// Create a new empty CMap.
    fn new() -> Self {
        CMap {
            chars: IntMap::default(),
            ranges: Vec::new(),
            notdef_ranges: Vec::new(),
            code_width: 1,
            wmode: 0,
            space_code: std::sync::OnceLock::new(),
            cut: false,
        }
    }

    /// The lowest character code mapped to a space (U+0020), computed once.
    pub fn space_code(&self) -> Option<u32> {
        *self.space_code.get_or_init(|| self.lowest_code_for(' '))
    }

    /// Insert individual character mapping.
    fn insert(&mut self, code: u32, unicode: String) {
        #[cfg(test)]
        let before = self.chars.capacity();
        self.chars.insert(code, unicode);
        #[cfg(test)]
        if before != 0 && self.chars.capacity() != before {
            CODE_MAP_GROWTHS.with(|g| g.set(g.get() + 1));
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Read every sequential range a code at a time, as before runs were
    /// kept, for the tests that compare the two readings.
    static RUNS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// How many times a ToUnicode code map grew while it was filled, past its
    /// first allocation, for the tests that pin that it is sized first.
    static CODE_MAP_GROWTHS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Key for indexing into the global CMap cache.
///
/// CMap streams are cached by the hash of their raw bytes.
/// This allows identical CMaps (even with different object IDs) to share
/// a single parsed instance, reducing memory usage and parsing overhead
/// in documents with repeated font definitions.
///
/// # Why Stream Hash?
/// - Deterministic: Same stream content = same hash
/// - Fast: O(n) to compute, O(1) to lookup
/// - Reliable: Collisions extremely unlikely for real PDFs
/// - Flexible: Doesn't require PDF object metadata
#[derive(Hash, Eq, PartialEq, Clone, Copy, Debug)]
pub struct CMapKey(u64);

/// A hash of the raw CMap stream bytes, the slot the stream's parsed CMap
/// takes in the global cache.
///
/// It only finds the slot: a hit is taken only when the stored stream's bytes
/// are the same as the ones looked up (see [`CachedCMap`]), so two streams
/// that hash alike never share a parsed CMap. The hash reads the stream a
/// word at a time; the keyed hasher it replaces cost a few percent of
/// reading a short document, for a key that needed no strength.
fn compute_stream_hash(data: &[u8]) -> CMapKey {
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut h: u64 = 0xCBF2_9CE4_8422_2325 ^ data.len() as u64;
    let (words, rest) = data.as_chunks::<8>();
    for &word in words {
        h = (h ^ u64::from_le_bytes(word))
            .wrapping_mul(PRIME)
            .rotate_left(29);
    }
    for &b in rest {
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    CMapKey(h ^ (h >> 32))
}

/// A parsed CMap in the global cache, with the stream it was parsed from: a
/// lookup takes it only for those same bytes.
#[derive(Debug)]
struct CachedCMap {
    source: Arc<[u8]>,
    cmap: Arc<CMap>,
}

// Global CMap cache for deduplicating parsed CMaps.
//
// Design:
// - Maps from stream hash to Arc<CMap> (reference-counted parsed CMap)
// - Arc allows efficient sharing without cloning
// - Mutex ensures thread-safe access
// - Bounded at MAX_CMAP_CACHE_ENTRIES with LRU-style eviction (`get` promotes hot entries)
//
// Usage:
// When a LazyCMap is first accessed, it checks this cache before parsing.
// If the same stream bytes appear in multiple fonts, only one CMap is
// parsed and shared via Arc reference counting.
//
// Thread Safety:
// Multiple threads can safely:
// - Check cache simultaneously (read-only Arc clones)
// - Parse and insert new entries (Mutex serializes writes)
// - Access shared CMaps concurrently (Arc is thread-safe)

/// Maximum number of entries in the global CMap cache.
const MAX_CMAP_CACHE_ENTRIES: usize = 1024;
/// Byte budget for the parsed CMaps the cache retains, 64 MiB. A CJK
/// ToUnicode can carry tens of thousands of mappings, so the entry count is
/// not a memory bound on its own.
const MAX_CMAP_CACHE_BYTES: usize = 64 * 1024 * 1024;

type CMapCache = crate::cache::BoundedEntryCache<CMapKey, CachedCMap>;

static CMAP_CACHE: std::sync::LazyLock<Mutex<CMapCache>> = std::sync::LazyLock::new(|| {
    Mutex::new(crate::cache::BoundedEntryCache::with_byte_budget(
        MAX_CMAP_CACHE_ENTRIES,
        MAX_CMAP_CACHE_BYTES,
        |c: &CachedCMap| c.cmap.retained_bytes() + c.source.len(),
    ))
});

/// Clear the global CMap cache.
///
/// Call this to reclaim memory in long-lived processes (MCP servers,
/// Python REPLs, Node.js services) that process many different PDFs.
pub fn clear_cmap_cache() {
    CMAP_CACHE.lock_or_recover().clear();
}

/// Returns the current number of entries in the global CMap cache.
pub fn cmap_cache_size() -> usize {
    CMAP_CACHE.lock_or_recover().len()
}

/// The bytes the global CMap cache retains, as `CMap::retained_bytes`
/// estimates them, and its 64 MiB budget.
pub fn cmap_cache_byte_stats() -> (usize, usize) {
    (CMAP_CACHE.lock_or_recover().bytes(), MAX_CMAP_CACHE_BYTES)
}

/// Lazy-loaded ToUnicode CMap wrapper.
///
/// Defers parsing of ToUnicode CMap streams until first character lookup,
/// improving performance during initial font loading. After first access,
/// the parsed CMap is cached and reused for subsequent lookups.
///
/// # Two-Level Caching
/// - **Local cache** (`parsed`): Caches result in this LazyCMap instance
/// - **Global cache**: Deduplicates identical CMaps across fonts (Phase 5.2)
///
/// # Design
/// - **raw_stream**: Stores unparsed CMap stream bytes
/// - **cache_key**: Hash of stream bytes for global cache lookup
/// - **parsed**: Mutex-protected optional Arc of parsed CMap
///   - Arc: Thread-safe sharing of the parsed result
///   - Mutex: Thread-safe mutable access to the Option
///   - Option: Tracks whether parsing has occurred
///
/// # Thread Safety
/// Multiple threads can safely call `get()` concurrently:
/// - Parse happens once, even with concurrent access
/// - Cached result is shared via `Arc<CMap>` globally
/// - Mutex ensures atomic updates to cached state
///
/// # Performance Impact
/// - Font creation: 30-40% faster (skips CMap parsing)
/// - First lookup: Slightly slower (parse + store cost, amortized across fonts)
/// - Subsequent lookups: Same speed (cached result)
/// - Multi-font documents: Significant improvement (50-70% for repeated fonts)
/// - Global cache: Deduplicates identical CMaps across fonts
#[derive(Debug, Clone)]
pub struct LazyCMap {
    /// Raw CMap stream bytes (not yet parsed)
    raw_stream: Vec<u8>,

    /// Cache key derived from stream hash
    cache_key: CMapKey,

    /// Parsed CMap, lazily loaded on first access.
    /// Uses Arc for efficient sharing between threads.
    /// Uses Mutex for thread-safe mutable access.
    parsed: Arc<Mutex<Option<Arc<CMap>>>>,
}

impl LazyCMap {
    /// Bytes this CMap keeps resident: the raw stream, and the parsed map
    /// once it exists. An estimate for the font cache's byte budget.
    pub fn retained_bytes(&self) -> usize {
        let parsed = self
            .parsed
            .lock()
            .ok()
            .and_then(|p| p.as_ref().map(|c| c.retained_bytes()))
            .unwrap_or(0);
        self.raw_stream.len() + parsed
    }

    /// Create a new lazy CMap from raw stream bytes.
    ///
    /// # Arguments
    /// * `raw_stream` - Unparsed CMap stream bytes
    ///
    /// # Returns
    /// A new LazyCMap that will parse on first access via `get()`
    ///
    /// # Performance
    /// This is O(n) where n is the size of raw_stream (for hashing).
    /// Parsing is deferred until first call to `get()`.
    pub fn new(raw_stream: Vec<u8>) -> Self {
        let cache_key = compute_stream_hash(&raw_stream);
        LazyCMap {
            raw_stream,
            cache_key,
            parsed: Arc::new(Mutex::new(None)),
        }
    }

    /// Get a reference to the parsed CMap.
    ///
    /// On first call, checks global cache, then parses if needed.
    /// On subsequent calls, returns the cached `Arc<CMap>`.
    ///
    /// # Caching Strategy
    /// 1. Check local `parsed` cache (fastest, no lock contention)
    /// 2. Check global `CMAP_CACHE` (fast, shared across fonts)
    /// 3. Parse and populate both caches on miss
    ///
    /// # Returns
    /// `Some(Arc<CMap>)` if parsing succeeded, `None` if parsing failed or stream was empty
    /// Get the raw CMap stream bytes.
    pub fn raw_data(&self) -> &[u8] {
        &self.raw_stream
    }

    /// Return the character code width (1 or 2) declared by `begincodespacerange`.
    ///
    /// Parses and caches the CMap if not already done.
    /// Returns `1` when the CMap is missing or unparseable (safe default for simple fonts).
    /// Returns `2` when the codespace declares 2-byte codes, indicating a CJK composite font
    /// whose content stream must be read two bytes at a time.
    pub fn code_width(&self) -> u8 {
        self.get().map(|cmap| cmap.code_width).unwrap_or(1)
    }

    /// Return the writing mode declared by the underlying CMap stream.
    ///
    /// Parses and caches the CMap if not already done.
    /// Returns `0` (horizontal) when the CMap is missing, unparseable, or does
    /// not contain an explicit `/WMode` directive — matching the spec default.
    /// Returns `1` when the CMap declares `/WMode 1 def` (vertical writing).
    pub fn wmode(&self) -> u8 {
        self.get().map(|cmap| cmap.wmode).unwrap_or(0)
    }

    /// The parsed CMap if some access has already parsed it; never parses.
    pub fn get_if_parsed(&self) -> Option<Arc<CMap>> {
        self.parsed.lock_or_recover().as_ref().map(Arc::clone)
    }

    /// Returns the parsed CMap, loading and caching it on first access.
    pub fn get(&self) -> Option<Arc<CMap>> {
        // Step 1: Check local cache
        let mut parsed_guard = self.parsed.lock_or_recover();

        if let Some(cached) = parsed_guard.as_ref() {
            // Already parsed locally, return immediately
            return Some(Arc::clone(cached));
        }

        // Step 2: Check global cache
        {
            let mut global = CMAP_CACHE.lock_or_recover();
            if let Some(cached) = global
                .get(&self.cache_key)
                .filter(|c| *c.source == *self.raw_stream)
            {
                let arc = Arc::clone(&cached.cmap);
                // Update local cache for next access
                *parsed_guard = Some(Arc::clone(&arc));
                log::debug!("CMap cache hit (global) for stream hash {:?}", self.cache_key);
                return Some(arc);
            }
        }

        // Step 3: Parse on miss
        match parse_tounicode_cmap(&self.raw_stream) {
            Ok(cmap) => {
                let cmap_arc = Arc::new(cmap);

                // Update local cache
                *parsed_guard = Some(Arc::clone(&cmap_arc));

                // Update global cache
                {
                    let mut global = CMAP_CACHE.lock_or_recover();
                    global.insert(
                        self.cache_key,
                        CachedCMap {
                            source: Arc::from(self.raw_stream.as_slice()),
                            cmap: Arc::clone(&cmap_arc),
                        },
                    );
                }

                log::debug!("CMap parsed and cached (stream hash {:?})", self.cache_key);
                Some(cmap_arc)
            },
            Err(e) => {
                log::warn!("Failed to parse lazy CMap: {}", e);
                None
            },
        }
    }
}

/// Parse an escape sequence token like `<space>`, `<tab>`, etc.
///
/// These are symbolic names for special characters in CMap files.
/// Supported sequences:
/// - `<space>` -> U+0020 (space)
/// - `<tab>` -> U+0009 (tab)
/// - `<newline>` -> U+000A (newline)
/// - `<carriage return>` -> U+000D (carriage return)
///
/// # Arguments
///
/// * `token` - A string token from the CMap (should be enclosed in angle brackets)
///
/// # Returns
///
/// Some(String) containing the mapped character, or None if not an escape sequence
fn parse_escape_sequence(token: &str) -> Option<String> {
    // Remove angle brackets and trim whitespace
    let token = token.trim();
    let token = if token.starts_with('<') && token.ends_with('>') {
        &token[1..token.len() - 1]
    } else {
        token
    };

    let token_lower = token.to_lowercase();
    match token_lower.trim() {
        "space" => Some(" ".to_string()),
        "tab" => Some("\t".to_string()),
        "newline" => Some("\n".to_string()),
        "carriage return" => Some("\r".to_string()),
        _ => None,
    }
}

/// The hexadecimal digits of a CMap string `<...>`, white space removed.
///
/// A hexadecimal string holds only hex digits and white space (ISO 32000-1
/// §7.3.4.3; the white-space characters are those of Table 1: NUL, tab, line
/// feed, form feed, carriage return, space). Anything else (an invalid byte
/// read as U+FFFD, a multi-byte character, a sign that `u32::from_str_radix`
/// would accept) makes the entry unparseable, so it maps nothing instead of a
/// code it never wrote. The result is ASCII, so it may be sliced at any offset.
fn hex_digits(raw: &str) -> Option<String> {
    let digits: String = raw
        .chars()
        .filter(|c| !matches!(c, '\0' | '\t' | '\n' | '\x0c' | '\r' | ' '))
        .collect();
    digits
        .bytes()
        .all(|b| b.is_ascii_hexdigit())
        .then_some(digits)
}

/// The code a CMap string `<...>` writes: [`hex_digits`] read as a
/// hexadecimal number, `None` when they are not hex digits, none at all, or
/// more than a `u32` holds. Read from the characters, without building the
/// digit string.
fn hex_code(raw: &str) -> Option<u32> {
    let mut value: u32 = 0;
    let mut any = false;
    for c in raw.chars() {
        if matches!(c, '\0' | '\t' | '\n' | '\x0c' | '\r' | ' ') {
            continue;
        }
        let digit = c.to_digit(16)?;
        value = value.checked_mul(16)?.checked_add(digit)?;
        any = true;
    }
    any.then_some(value)
}

/// Decode an eight-hex-digit ToUnicode destination, `value`.
///
/// The destination is UTF-16BE (ISO 32000-1 §9.10.3), so eight digits are
/// two code units: a surrogate pair (`D835DF0C` is U+1D70C) or two BMP
/// characters (`00660066` is `ff`). Read as one 32-bit scalar, the second
/// kind became a supplementary character (`00010041` gave U+10041) or, past
/// U+10FFFF, nothing. A first unit of zero is padding and is dropped
/// (`00000041` is `A`).
fn decode_utf16_surrogate_pair(value: u32) -> Option<String> {
    if value <= 0xFFFF {
        return char::from_u32(value).map(String::from);
    }
    decode_utf16_hex(&format!("{value:08X}"))
}

/// Decode a ToUnicode destination of more than one UTF-16 code unit.
///
/// The destination is UTF-16BE (ISO 32000-1 §9.10.3): four hex digits a
/// unit, with a supplementary character written as a surrogate pair. Read
/// four digits at a time as scalars, the halves of a pair are not scalars
/// and were lost. A unit that is not hex, or a half pair with no partner,
/// is skipped; `None` when nothing is left.
fn decode_utf16_hex(hex: &str) -> Option<String> {
    let units = hex
        .as_bytes()
        .chunks(4)
        .filter_map(|c| u16::from_str_radix(std::str::from_utf8(c).ok()?, 16).ok());
    let text: String = char::decode_utf16(units).filter_map(|r| r.ok()).collect();
    (!text.is_empty()).then_some(text)
}

/// Parse a ToUnicode CMap stream with optimized state machine parser.
///
/// ToUnicode CMaps contain mappings in two formats:
/// - `bfchar`: Single character mappings
/// - `bfrange`: Range mappings
///
/// # Format Examples
///
/// ```text
/// beginbfchar
/// <0041> <0041>  % Maps 0x41 to Unicode U+0041 ('A')
/// <0042> <0042>  % Maps 0x42 to Unicode U+0042 ('B')
/// endbfchar
///
/// beginbfrange
/// <0020> <007E> <0020>  % Maps 0x20-0x7E to U+0020-U+007E (ASCII printable)
/// endbfrange
/// ```
///
/// # Phase 5.3 Optimization
///
/// Uses state machine parsing for 20-40% faster performance:
/// - State transitions: HEADER -> CODESPACE -> BFCHAR/BFRANGE/NOTDEFRANGE -> FOOTER
/// - Sequential token processing without full buffering
/// - Binary search on sorted ranges for O(log n) lookups
/// - Direct insertion into HashMap for bfchar entries
///
/// # Arguments
///
/// * `data` - Raw CMap stream data (should be decoded/decompressed first)
///
/// # Returns
///
/// A CMap with optimized storage for O(1) direct lookup and O(log n) range lookup.
///
/// # Examples
///
/// ```
/// use pdf_oxide::fonts::cmap::parse_tounicode_cmap;
///
/// let cmap_data = b"beginbfchar\n<0041> <0041>\nendbfchar";
/// let cmap = parse_tounicode_cmap(cmap_data).unwrap();
/// assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
/// ```
pub fn parse_tounicode_cmap(data: &[u8]) -> Result<CMap> {
    parse_tounicode_with::<CMapScanner>(data)
}

/// [`parse_tounicode_cmap`] with the entry shapes matched by `P`.
fn parse_tounicode_with<P: ToUnicodePatterns>(data: &[u8]) -> Result<CMap> {
    let mut cmap = CMap::new();
    let content = String::from_utf8_lossy(data);

    // Parse `/WMode N def` directive (Adobe CMap & CIDFont Files Spec §7.2, ISO
    // 32000-1 §9.7.5.4). `N` is `0` (horizontal) or `1` (vertical). The
    // directive appears at the top level of the CMap stream, outside any
    // `begin…end` block, so a substring + integer scan is sufficient and
    // avoids a second tokenizer pass.
    if let Some(parsed_wmode) = parse_wmode_directive::<P>(&content) {
        cmap.wmode = parsed_wmode;
        if parsed_wmode == 1 {
            log::trace!("CMap declares /WMode 1 (vertical writing)");
        }
    }

    // Parse begincodespacerange sections (PDF Spec §9.7.5 / §9.10.3)
    //
    // The codespace range declares the valid domain of character codes and,
    // critically, **their byte width**.  A range like `<00> <FF>` is 1-byte;
    // `<0000> <FFFF>` is 2-byte.  We use the widest range found to set
    // `cmap.code_width`, which the text extractor uses to decide how many
    // bytes to consume per character from the PDF content stream.
    //
    // Without this, any CJK ToUnicode CMap that does not use one of the
    // well-known encoding names (Identity-H, EUC, GBK, …) would be read
    // one byte at a time, splitting every 2-byte CID into two wrong codes.
    for section in extract_sections(&content, "begincodespacerange", "endcodespacerange") {
        for line in section.lines() {
            let width = parse_codespacerange_line_width::<P>(line);
            if width > cmap.code_width {
                cmap.code_width = width;
                log::trace!("ToUnicode codespacerange: code_width set to {}", cmap.code_width);
            }
        }
    }

    // Parse bfchar and bfrange sections in document order so that later entries
    // overwrite earlier ones for the same code (ISO 32000-1:2008 §9.10.3).
    // pdf.js, MuPDF, and Poppler all use this last-wins, document-order semantics.
    //
    // Entries are read from the whole section, not line by line. A CMap is
    // PostScript (ISO 32000-1:2008 §9.7.5.4, Adobe TN #5014), and its
    // whitespace is not significant: a producer may put every entry of a
    // `beginbfrange` block on one line — `100 beginbfrange<0bb9> <0bb9>
    // <788d><0bba> <0bba> <7231>…` is how one Chinese typesetter's export
    // writes 8,961 bytes of mappings — or break one entry across two lines.
    // Reading one entry per line kept the first of a hundred and lost the
    // other ninety-nine, so every glyph of a font whose CIDSystemInfo names
    // a private collection (no predefined CMap to fall back on) came out
    // as U+FFFD and the page as nothing at all.
    // One budget for the whole CMap, spent as ranges are expanded: a range is
    // expanded only as far as the budget reaches, and parsing stops when it
    // is spent, so neither memory nor time grows past it.
    let mut budget = MAX_TOUNICODE_CODES;
    let mut cut = false;
    // The mappings are read first, in document order, and the map is sized
    // once from their number before it is filled: grown as it filled, a map
    // of thousands of codes was rehashed at each doubling. Counting the
    // sections in a pass of their own cost more than the rehashing did.
    // A sequential range of one code unit and many codes is kept as one
    // run, not a string per code: a font's `<0000> <FFFF> <0000>` is read
    // as one entry. It keeps its place in the document order.
    let mut mapped: Vec<(u32, String)> = Vec::new();
    let mut runs: Vec<(usize, RangeEntry)> = Vec::new();
    'sections: for (kind, section) in bf_sections_in_document_order(&content) {
        match kind {
            BfSectionKind::Char => {
                // Format: <srcCode> <dstString>
                for (src, dst) in bfchar_pairs::<P>(section) {
                    if budget == 0 {
                        cut = true;
                        break 'sections;
                    }
                    budget -= 1;
                    log::trace!("ToUnicode bfchar: 0x{:02X} -> {:?}", src, dst);
                    mapped.push((src, dst));
                }
            },
            BfSectionKind::Range => {
                // Format: <srcCodeLo> <srcCodeHi> [<dstString0> <dstString1> ... <dstStringN>]
                //     or: <srcCodeLo> <srcCodeHi> <dstString>
                for entry in P::bfrange_entries(section) {
                    if budget == 0 {
                        cut = true;
                        break 'sections;
                    }
                    let limit = MAX_RANGE_CODES.min(u32::try_from(budget).unwrap_or(u32::MAX));
                    cut |= bfrange_bounds::<P>(entry)
                        .is_some_and(|(lo, hi)| range_exceeds(lo, hi, limit));
                    if let Some((entry_runs, codes)) = bfrange_runs::<P>(entry, limit) {
                        budget = budget.saturating_sub(codes);
                        runs.extend(entry_runs.into_iter().map(|run| (mapped.len(), run)));
                    } else if let Some(mappings) = bfrange_mappings::<P>(entry, limit) {
                        log::trace!("ToUnicode bfrange: {} mappings parsed", mappings.len());
                        budget = budget.saturating_sub(mappings.len());
                        mapped.extend(mappings);
                    }
                }
            },
        }
    }

    // Later entries replace earlier ones for the same code: inserted in order,
    // each run defined where it stood among them.
    cmap.chars.reserve(mapped.len());
    let mut runs = runs.into_iter().peekable();
    for (at, (src, dst)) in mapped.into_iter().enumerate() {
        while let Some((_, run)) = runs.next_if(|(before, _)| *before == at) {
            cmap.define_run(run);
        }
        cmap.insert(src, dst);
    }
    for (_, run) in runs {
        cmap.define_run(run);
    }
    cmap.ranges.sort_unstable_by_key(|r| r.start);

    // Parse beginnotdefrange sections (Phase 4.1)
    // Format: <srcCodeLo> <srcCodeHi> <dstString>
    // Maps a range of codes to a single Unicode character (fallback for unmapped codes)
    'notdef: for section in extract_sections(&content, "beginnotdefrange", "endnotdefrange") {
        for entry in P::bfrange_entries(section) {
            if budget == 0 {
                cut = true;
                break 'notdef;
            }
            let limit = MAX_RANGE_CODES.min(u32::try_from(budget).unwrap_or(u32::MAX));
            cut |= bfrange_bounds::<P>(entry).is_some_and(|(lo, hi)| range_exceeds(lo, hi, limit));
            if let Some(mappings) = notdefrange_mappings::<P>(entry, limit) {
                budget = budget.saturating_sub(mappings.len());
                log::trace!("ToUnicode notdefrange: {} mappings parsed", mappings.len());
                for (src, dst) in mappings {
                    // Only insert if not already mapped (normal mappings take precedence)
                    // For notdefrange, we need to check if source is already mapped
                    if !cmap.chars.contains_key(&src) && cmap.range_char(src).is_none() {
                        cmap.insert(src, dst);
                    }
                }
            }
        }
    }

    // Reported by each extraction that uses the map, not here: a parse
    // happens once for every document sharing the map through a cache.
    cmap.cut = cut;

    cmap.compress_sequential_ranges();
    Ok(cmap)
}

/// The diagnostic for a font whose embedded CMap has notdef mappings past
/// [`MAX_NOTDEF_ENTRIES`] ([`CidCMap::notdef_cut`]).
pub(crate) fn notdef_cut_warning(base_font: &str) -> crate::extractors::warnings::Warning {
    crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::Font,
        page: None,
        message: format!(
            "font '{base_font}': its embedded CMap has more than {MAX_NOTDEF_ENTRIES} notdef \
             mappings; the first {MAX_NOTDEF_ENTRIES} are read"
        ),
        spec_section: Some("9.7.6.3"),
    }
}

/// The diagnostic for a font whose ToUnicode CMap ([`CMap::is_cut`]) maps
/// more codes than are read.
pub(crate) fn tounicode_cut_warning(base_font: &str) -> crate::extractors::warnings::Warning {
    crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::Font,
        page: None,
        message: format!(
            "font '{base_font}': its ToUnicode CMap maps more codes than are read (a range of \
             more than {MAX_RANGE_CODES}, or more than {MAX_TOUNICODE_CODES} in all); the rest \
             are left unmapped"
        ),
        spec_section: Some("9.10.3"),
    }
}

/// The source codes `<lo> <hi>` a `bfrange` or `notdefrange` entry begins
/// with.
fn bfrange_bounds<P: ToUnicodePatterns>(entry: &str) -> Option<(u32, u32)> {
    let (lo, hi) = P::first_pair(entry)?;
    Some((hex_code(lo)?, hex_code(hi)?))
}

enum BfSectionKind {
    Char,
    Range,
}

/// Yield `beginbfchar` and `beginbfrange` sections in the order they appear in
/// the CMap stream, so that callers can process them with document-order,
/// last-wins semantics (matching pdf.js, MuPDF, and Poppler).
fn bf_sections_in_document_order(content: &str) -> impl Iterator<Item = (BfSectionKind, &str)> {
    let mut remaining = content;
    std::iter::from_fn(move || {
        loop {
            let pos = remaining.find("beginbf")?;
            let after = &remaining[pos + "beginbf".len()..];

            if let Some(body) = after.strip_prefix("char") {
                if let Some(end) = body.find("endbfchar") {
                    remaining = &body[end + "endbfchar".len()..];
                    return Some((BfSectionKind::Char, &body[..end]));
                }
            } else if let Some(body) = after.strip_prefix("range") {
                if let Some(end) = body.find("endbfrange") {
                    remaining = &body[end + "endbfrange".len()..];
                    return Some((BfSectionKind::Range, &body[..end]));
                }
            }
            // Unrecognised "beginbf…" token or missing end marker; skip past it.
            remaining = after;
        }
    })
}

/// Extract sections between begin and end markers.
fn extract_sections<'a>(content: &'a str, begin: &str, end: &str) -> Vec<&'a str> {
    let mut sections = Vec::new();
    let mut remaining = content;

    while let Some(begin_pos) = remaining.find(begin) {
        let after_begin = &remaining[begin_pos + begin.len()..];
        if let Some(end_pos) = after_begin.find(end) {
            sections.push(&after_begin[..end_pos]);
            remaining = &after_begin[end_pos + end.len()..];
        } else {
            break;
        }
    }

    sections
}

/// Parse a `/WMode N def` directive from a CMap source string.
///
/// Returns `Some(0)` for explicit horizontal, `Some(1)` for explicit vertical,
/// and `None` when no directive is present (caller keeps the spec default of
/// `0`). Per Adobe CMap & CIDFont Files Spec §7.2 and ISO 32000-1 §9.7.5.4,
/// `/WMode` must precede `begincmap` but in practice all writers we have seen
/// place it within the prologue before `begincodespacerange`. A direct lexical
/// scan is robust to either ordering.
///
/// Only matches values `0` or `1`; any other integer is treated as a malformed
/// directive and ignored (returns `None`).
pub(crate) fn parse_wmode_directive_public(content: &str) -> Option<u8> {
    parse_wmode_directive::<CMapScanner>(content)
}

fn parse_wmode_directive<P: ToUnicodePatterns>(content: &str) -> Option<u8> {
    // Stripping comments only removes text, so with no `/WMode` there is
    // none to find.
    if !content.contains("/WMode") {
        return None;
    }
    // PostScript comments run from `%` to end-of-line (Adobe PostScript
    // Language Reference §3.3.1). Strip them so a commented-out directive
    // like `% /WMode 1 def` does not flip the writing mode. Keep newlines
    // intact so any subsequent legitimate `/WMode` on a later line is
    // still matched. Without a `%` the stripped text differs only in line
    // ends, which are white space either way.
    let cleaned: std::borrow::Cow<'_, str> = if content.contains('%') {
        content
            .lines()
            .map(|line| match line.find('%') {
                Some(idx) => &line[..idx],
                None => line,
            })
            .collect::<Vec<_>>()
            .join("\n")
            .into()
    } else {
        content.into()
    };
    let value: u32 = P::wmode_digits(&cleaned)?.parse().ok()?;
    match value {
        0 => Some(0),
        1 => Some(1),
        // M6: non-spec values (e.g. `/WMode 2 def`) surface a warning so
        // producer bugs are diagnosable. We still return None and let
        // the caller fall back to the horizontal default — the spec
        // (§9.7.5.4) only defines values 0 and 1.
        other => {
            log::warn!(
                "Non-standard /WMode {} in CMap stream; falling back to horizontal (WMode 0)",
                other
            );
            None
        },
    }
}

/// Parse a `begincodespacerange` line and return the maximum code byte-width found.
///
/// Each entry is a pair of hex strings: `<lo> <hi>`.  The number of hex digits
/// in each string determines the byte width of the character codes:
/// - 2 hex digits  → 1-byte code  (e.g. `<00> <FF>`)
/// - 4 hex digits  → 2-byte code  (e.g. `<0000> <FFFF>`)
///
/// Returns 1 if the line does not contain a valid codespace pair, or 2 if at
/// least one 2-byte (4-hex-digit) entry is found.
fn parse_codespacerange_line_width<P: ToUnicodePatterns>(line: &str) -> u8 {
    let mut max_width: u8 = 1;
    for (lo, hi) in P::pairs(line) {
        // 4 or more hex digits mean ≥2-byte codes.
        if spaced_hex_len(lo) >= 4 || spaced_hex_len(hi) >= 4 {
            max_width = 2;
        }
    }
    max_width
}

/// Parse a bfchar line, returning all `<src> <dst>` pairs found on the line.
///
/// Example: `<0041> <0041>` maps character code 0x41 to Unicode U+0041.
/// Example: `<0003> <00410042>` maps character code 0x03 to Unicode "AB" (multi-char mapping).
/// Example: `<01> <0041> <02> <0042>` maps two character codes on one line.
///
/// Supports multiple pairs per line, hex code points, ligatures, escape sequences,
/// and flexible whitespace inside angle brackets.
#[cfg(test)]
fn parse_bfchar_line(line: &str) -> Vec<(u32, String)> {
    bfchar_pairs::<CMapScanner>(line)
}

/// The `<src> <dst>` mappings of a `bfchar` section, as
/// [`parse_bfchar_line`] describes.
fn bfchar_pairs<P: ToUnicodePatterns>(line: &str) -> Vec<(u32, String)> {
    let mut results = Vec::new();

    for (src_str, dst_str) in P::pairs(line) {
        let parsed = (|| -> Option<(u32, String)> {
            let src = hex_code(src_str)?;

            // A word such as `<space>` is no hexadecimal string, and a
            // hexadecimal string is no such word.
            let dst = if let Some(dst_hex) = hex_digits(dst_str) {
                if dst_hex.len() <= 4 {
                    let dst_code = u32::from_str_radix(&dst_hex, 16).ok()?;
                    char::from_u32(dst_code)?.to_string()
                } else if dst_hex.len() <= 6 {
                    // 5-6 hex digits: direct supplementary Unicode code point (e.g., 020BB7 = U+20BB7)
                    let dst_code = u32::from_str_radix(&dst_hex, 16).ok()?;
                    char::from_u32(dst_code)?.to_string()
                } else if dst_hex.len() == 8 {
                    let dst_code = u32::from_str_radix(&dst_hex, 16).ok()?;
                    if let Some(decoded) = decode_utf16_surrogate_pair(dst_code) {
                        decoded
                    } else {
                        // Not a surrogate pair — try as two BMP characters
                        let mut result = String::new();
                        if let Ok(code1) = u32::from_str_radix(&dst_hex[0..4], 16) {
                            if let Some(ch) = char::from_u32(code1) {
                                result.push(ch);
                            }
                        }
                        if let Ok(code2) = u32::from_str_radix(&dst_hex[4..8], 16) {
                            if let Some(ch) = char::from_u32(code2) {
                                result.push(ch);
                            }
                        }
                        if result.is_empty() {
                            return None;
                        }
                        result
                    }
                } else {
                    decode_utf16_hex(&dst_hex)?
                }
            } else {
                parse_escape_sequence(&format!("<{dst_str}>"))?
            };

            Some((src, dst))
        })();

        if let Some(pair) = parsed {
            results.push(pair);
        }
    }

    results
}

/// Parse a bfrange line: `<start> <end> <dst>`
///
/// Example: `<0020> <007E> <0020>` maps codes 0x20-0x7E to Unicode U+0020-U+007E.
///
/// There are two formats:
/// 1. `<start> <end> <dst>` - Sequential mapping starting at dst
/// 2. `<start> <end> [<dst1> <dst2> ...]` - Array of individual destinations
///
/// This function supports both formats and flexible whitespace within angle brackets.
/// How many notdef mappings one CMap keeps (ours): real CMaps have a handful,
/// and a lookup's cost grows with overlapping ones.
const MAX_NOTDEF_ENTRIES: usize = 4096;

/// How many codes one `bfrange` or `notdefrange` maps at most.
///
/// **This limit is ours, not the specification's.** §9.10.3 keeps a range
/// within its last byte (256 codes), but producers write wider ones
/// (`<4E00> <9FA5>`); 65 536 is every two-byte code. A wider range is cut
/// there and the cut reported.
const MAX_RANGE_CODES: u32 = 1 << 16;

/// The fewest codes a run of one sequential mapping is kept as one range
/// for, rather than a string per code.
const MIN_RANGE_RUN: usize = 256;

/// How many codes one ToUnicode CMap maps at most (ours): short ranges are
/// stored code by code, so this bounds the memory a CMap of many wide ranges
/// takes, well inside the CMap cache's byte budget, and the time one takes to
/// read. Real CMaps map fewer than 65 536.
const MAX_TOUNICODE_CODES: usize = 1 << 17;

/// The last code `start ..= end` maps within `limit` codes (at least one).
/// `None` for a reversed range, which maps nothing.
fn bounded_range_end(start: u32, end: u32, limit: u32) -> Option<u32> {
    if end < start {
        return None;
    }
    Some(end.min(start.saturating_add(limit.max(1) - 1)))
}

/// Whether `start ..= end` maps more codes than `limit`.
fn range_exceeds(start: u32, end: u32, limit: u32) -> bool {
    end >= start && end - start >= limit
}

/// [`parse_bfrange_line_within`] with the per-range bound alone.
#[cfg(test)]
fn parse_bfrange_line(line: &str) -> Option<Vec<(u32, String)>> {
    bfrange_mappings::<CMapScanner>(line, MAX_RANGE_CODES)
}

/// The mappings of one `bfrange` entry, at most `limit` of them: a range is
/// expanded only as far as the caller's budget reaches, never in full first.
fn bfrange_mappings<P: ToUnicodePatterns>(line: &str, limit: u32) -> Option<Vec<(u32, String)>> {
    // Try format 2 first (array format)
    // Example: <005F> <0061> [<00660066> <00660069> <00660066006C>]
    // Maps codes 0x5F, 0x60, 0x61 to "ff", "fi", "ffl" respectively
    if let Some((start_str, end_str, members)) = P::first_array(line) {
        let start = hex_code(start_str)?;
        let end = hex_code(end_str)?;

        // Each destination can be a single Unicode code point OR multiple
        // code points (for ligatures). A member that is not hexadecimal
        // keeps its slot and maps nothing: the members after it still stand
        // at their own codes.
        let dst_hexes: Vec<Option<String>> = members
            .into_iter()
            .map(|member| hex_digits(member).filter(|s| !s.is_empty()))
            .collect();

        let mut result = Vec::new();
        // Both ends come from the file: a reversed range maps nothing, and
        // `<00000000> <FFFFFFFF>` must not overflow the count.
        if end < start {
            return None;
        }
        let range_size = usize::try_from(end - start).map_or(usize::MAX, |n| n.saturating_add(1));

        // SPEC VALIDATION: PDF Spec ISO 32000-1:2008, Section 9.10.3
        // The array must have exactly (end - start + 1) entries.
        // Current behavior (lenient): Use what's available, ignore extras/missing.
        // Proper strict mode: Should fail if array size doesn't match range_size.
        if dst_hexes.len() != range_size {
            log::warn!(
                "ToUnicode bfrange array size mismatch: expected {} entries for range 0x{:X}-0x{:X}, got {}",
                range_size,
                start,
                end,
                dst_hexes.len()
            );
        }

        for (i, dst_hex) in dst_hexes
            .iter()
            .take(range_size.min(limit as usize))
            .enumerate()
        {
            let Some(src) = u32::try_from(i).ok().and_then(|i| start.checked_add(i)) else {
                break;
            };

            let Some(dst_hex) = dst_hex.as_deref() else {
                continue;
            };

            // Parse destination - could be one Unicode code point, UTF-16 surrogate, or multiple (ligature)
            let dst = if dst_hex.len() <= 4 {
                // Single Unicode code point (BMP)
                let dst_code = u32::from_str_radix(dst_hex, 16).ok()?;
                // A lone surrogate is no character: that member maps nothing.
                let Some(ch) = char::from_u32(dst_code) else {
                    continue;
                };
                ch.to_string()
            } else if dst_hex.len() <= 6 {
                // 5-6 hex digits: supplementary Unicode code point (e.g., 020BB7 = U+20BB7)
                let dst_code = u32::from_str_radix(dst_hex, 16).ok()?;
                if let Some(ch) = char::from_u32(dst_code) {
                    ch.to_string()
                } else {
                    continue;
                }
            } else if dst_hex.len() == 8 {
                // 8 hex digits - try UTF-16 surrogate pair first
                let dst_code = u32::from_str_radix(dst_hex, 16).ok()?;
                if let Some(decoded) = decode_utf16_surrogate_pair(dst_code) {
                    decoded
                } else {
                    // Fall back to two separate code points (ligature)
                    let mut unicode_string = String::new();
                    if let Ok(code) = u32::from_str_radix(&dst_hex[0..4], 16) {
                        if let Some(ch) = char::from_u32(code) {
                            unicode_string.push(ch);
                        }
                    }
                    if let Ok(code) = u32::from_str_radix(&dst_hex[4..8], 16) {
                        if let Some(ch) = char::from_u32(code) {
                            unicode_string.push(ch);
                        }
                    }
                    if unicode_string.is_empty() {
                        continue;
                    }
                    unicode_string
                }
            } else {
                // Several code units: a ligature ("ffi") or surrogate pairs.
                let Some(text) = decode_utf16_hex(dst_hex) else {
                    continue;
                };
                text
            };

            result.push((src, dst));
        }
        return Some(result);
    }

    // Try format 1 (sequential format)
    if let Some((start_str, end_str, dst_start_str)) = P::first_triple(line) {
        let start = hex_code(start_str)?;
        let end = hex_code(end_str)?;
        let dst_start_str = hex_digits(dst_start_str)?;

        let mut result = Vec::new();
        // §9.10.3: every code of the range maps; a reversed range, none.
        let range_size = bounded_range_end(start, end, limit)? - start;

        // A destination of two or more code units: §9.10.3 counts up its
        // last unit; here its last character, so a trailing surrogate pair
        // counts as one. A first unit of zero is padding (`00000041`).
        let multi_unit = dst_start_str.len() > 8
            || (dst_start_str.len() == 8 && !dst_start_str.starts_with("0000"));
        if multi_unit {
            let text = decode_utf16_hex(&dst_start_str)?;
            let mut chars = text.chars();
            let last = chars.next_back()? as u32;
            let prefix = chars.as_str();
            for i in 0..=range_size {
                if let Some(ch) = char::from_u32(last.wrapping_add(i)) {
                    result.push((start.wrapping_add(i), format!("{prefix}{ch}")));
                }
            }
            return Some(result);
        }
        let dst_start = u32::from_str_radix(&dst_start_str, 16).ok()?;

        // One unit, or (five or six digits) a scalar written directly.
        for i in 0..=range_size {
            if let Some(ch) = char::from_u32(dst_start.wrapping_add(i)) {
                result.push((start.wrapping_add(i), ch.to_string()));
            }
        }
        return Some(result);
    }

    None
}

/// A sequential `bfrange` entry of one code unit and at least
/// [`MIN_RANGE_RUN`] codes, as the runs of its codes that map to a character,
/// with their number of codes (what reading it a code at a time spends of
/// the budget). A code whose place falls in the surrogates or past the last
/// scalar maps nothing and is in no run, so an earlier definition of it
/// stands, as it does when the range is read a code at a time. `None` for an
/// entry of any other form, or one with a stretch of valid codes shorter than
/// [`MIN_RANGE_RUN`], which is read a code at a time.
fn bfrange_runs<P: ToUnicodePatterns>(line: &str, limit: u32) -> Option<(Vec<RangeEntry>, usize)> {
    #[cfg(test)]
    if RUNS_OFF.with(std::cell::Cell::get) {
        return None;
    }
    if P::first_array(line).is_some() {
        return None;
    }
    let (start_str, end_str, dst_start_str) = P::first_triple(line)?;
    let start = hex_code(start_str)?;
    let end = hex_code(end_str)?;
    let dst_start_str = hex_digits(dst_start_str)?;
    let range_size = bounded_range_end(start, end, limit)? - start;
    let multi_unit =
        dst_start_str.len() > 8 || (dst_start_str.len() == 8 && !dst_start_str.starts_with("0000"));
    if multi_unit || (range_size as usize) < MIN_RANGE_RUN - 1 {
        return None;
    }
    let target = u32::from_str_radix(&dst_start_str, 16).ok()?;
    let mut runs = Vec::new();
    let mut codes = 0usize;
    let mut open: Option<u32> = None;
    for i in 0..=range_size {
        let maps = char::from_u32(target.wrapping_add(i)).is_some();
        match (maps, open) {
            (true, None) => open = Some(i),
            (false, Some(first)) => {
                runs.push(RangeEntry {
                    start: start + first,
                    end: start + i - 1,
                    target: target.wrapping_add(first),
                });
                open = None;
            },
            _ => {},
        }
        codes += usize::from(maps);
    }
    if let Some(first) = open {
        runs.push(RangeEntry {
            start: start + first,
            end: start + range_size,
            target: target.wrapping_add(first),
        });
    }
    // Every run is long: each spends [`MIN_RANGE_RUN`] codes of the budget
    // at least, so a map holds a bounded number of runs however its ranges
    // fall, and defining one, which rebuilds the runs, stays cheap. A range
    // whose valid codes come in shorter stretches is read a code at a time.
    if runs
        .iter()
        .any(|r| ((r.end - r.start) as usize) < MIN_RANGE_RUN - 1)
    {
        return None;
    }
    Some((runs, codes))
}

/// Parse a notdefrange line: `<start> <end> <dst>`
///
/// Phase 4.1 addition: Support for beginnotdefrange sections
///
/// Example: `<0000> <0040> <FFFD>` maps codes 0x0000-0x0040 to U+FFFD (replacement character)
/// for unmapped character codes (fallback/notdef handling).
///
/// Unlike bfrange, notdefrange only supports the sequential format (not arrays).
/// Notdefrange mappings are applied only to codes not already mapped by bfchar/bfrange.
#[cfg(test)]
fn parse_notdefrange_line(line: &str, limit: u32) -> Option<Vec<(u32, String)>> {
    notdefrange_mappings::<CMapScanner>(line, limit)
}

/// The mappings of one `notdefrange` entry, at most `limit` of them, as
/// [`parse_notdefrange_line`] describes.
fn notdefrange_mappings<P: ToUnicodePatterns>(
    line: &str,
    limit: u32,
) -> Option<Vec<(u32, String)>> {
    if let Some((start_str, end_str, dst_str)) = P::first_triple(line) {
        let start = hex_code(start_str)?;
        let end = hex_code(end_str)?;

        // Parse destination: a hexadecimal string, else an escape word (a
        // word such as `<space>` is no hexadecimal string, and a
        // hexadecimal string is no such word).
        let dst = if let Some(dst_hex) = hex_digits(dst_str) {
            let dst_code = u32::from_str_radix(&dst_hex, 16).ok()?;
            if dst_hex.len() == 8 {
                decode_utf16_surrogate_pair(dst_code)?
            } else {
                char::from_u32(dst_code)?.to_string()
            }
        } else {
            parse_escape_sequence(&format!("<{dst_str}>"))?
        };

        let mut result = Vec::new();
        let range_size = bounded_range_end(start, end, limit)? - start;
        for i in 0..=range_size {
            let src = start.wrapping_add(i);
            result.push((src, dst.clone()));
        }
        return Some(result);
    }

    None
}

/// A code → CID mapping: an embedded `/Encoding` CMap stream, or one of the
/// predefined CMaps of Table 118.
///
/// ISO 32000-1:2008 §9.7.5 defines the CMap as the mapping "from character
/// codes to a character selector (CID)"; §9.7.4.2's `/CIDToGIDMap` and Table
/// 117's `/W` are then indexed by that CID, not by the code. The `cidchar`
/// and `cidrange` sections are read, over the base the CMap uses — an
/// embedded stream, or a predefined CMap by name. A code no entry covers has
/// no CID here; under a predefined CMap that is CID 0 (§9.7.6.3), and under
/// an embedded one alone the caller falls back to its own convention.
#[derive(Clone, Debug, Default)]
pub struct CidCMap {
    chars: IntMap<u32, u16>,
    /// `(lo, hi, cid_of_lo)`, sorted by `lo`.
    ranges: Vec<(u32, u32, u16)>,
    /// Widest code declared by `begincodespacerange`, in bytes (1 or 2).
    pub code_width: u8,
    /// Whether every `begincodespacerange` entry is at least two bytes wide,
    /// so a show string is read two bytes per code without a lead-byte rule.
    pub all_codes_two_byte: bool,
    /// The codespace ranges as declared: `(byte length, low, high)`. A
    /// mixed-width codespace segments a show string by §9.7.6.2 — see
    /// [`CidCMap::code_len_at`].
    pub codespaces: Vec<(u8, u32, u32)>,
    /// The CMap this one names with `/UseCMap` (Table 120): it specifies
    /// only the mappings that differ, and every other code is the base's.
    base: Option<std::sync::Arc<CidCMap>>,
    /// `(lo, hi, cid)` notdef mappings (§9.7.6.3): the CID a code that no
    /// character mapping covers selects. Sorted by `lo`; see
    /// [`CidCMap::notdef_cid`].
    notdef: Vec<(u32, u32, u16)>,
    /// The largest `hi` of `notdef[..=i]`, so a lookup stops walking back as
    /// soon as no earlier range can reach the code.
    notdef_reach: Vec<u32>,
    /// The name of this CMap when it is one of the predefined CMaps of
    /// Table 118, which are complete for their character collections: a code
    /// one does not map selects CID 0 (§9.7.6.3). An embedded stream may be
    /// partial, and its callers keep their own convention for the codes it
    /// leaves out.
    predefined: Option<&'static str>,
    /// Whether notdef mappings past [`MAX_NOTDEF_ENTRIES`] were left
    /// unread. The font that loads the map reports it.
    notdef_cut: bool,
}

impl CidCMap {
    /// Whether notdef mappings were left unread at the cap.
    pub fn notdef_cut(&self) -> bool {
        self.notdef_cut
    }

    /// Whether the codespace declares codes of more than one byte length,
    /// so that neither "one byte each" nor "two bytes each" reads a show
    /// string correctly and the ranges themselves must segment it.
    pub fn has_mixed_codespaces(&self) -> bool {
        let mut lens: Vec<u8> = self.codespaces.iter().map(|c| c.0).collect();
        lens.sort_unstable();
        lens.dedup();
        lens.len() > 1
    }

    /// How many bytes the code at the start of `bytes` takes, by §9.7.6.2:
    /// the codespace range whose bytes all contain the corresponding bytes of
    /// the string is the code's. An invalid code — no range matches fully —
    /// is sized by §9.7.6.3's best partial match: where no range's first byte
    /// matches, the range with the shortest codes; otherwise the range
    /// matching the most leading bytes, the shortest such on a tie. Never
    /// more bytes than remain; one byte when there is no codespace.
    pub fn code_len_at(&self, bytes: &[u8]) -> usize {
        if bytes.is_empty() {
            return 0;
        }
        self.code_len_wanted(bytes).min(bytes.len()).max(1)
    }

    /// [`Self::code_len_at`] before it is cut to the bytes that remain: the
    /// length of the codes in the chosen codespace range (§9.7.6.2), which
    /// exceeds `bytes.len()` when the string ends part-way through a code.
    /// One when there is no codespace; zero for no bytes.
    pub(crate) fn code_len_wanted(&self, bytes: &[u8]) -> usize {
        if bytes.is_empty() {
            return 0;
        }
        // How many leading bytes of the string fall within the range's bytes.
        let matched = |n: u8, lo: u32, hi: u32| {
            (0..n as u32)
                .take(bytes.len())
                .take_while(|&k| {
                    let sh = 8 * (n as u32 - 1 - k);
                    let b = bytes[k as usize];
                    ((lo >> sh) & 0xFF) as u8 <= b && b <= ((hi >> sh) & 0xFF) as u8
                })
                .count()
        };
        // (bytes matched, code length): a full match wins outright, then the
        // longest partial match, then the shortest codes.
        let best = self
            .codespaces
            .iter()
            .map(|&(n, lo, hi)| (matched(n, lo, hi), n))
            .max_by(|a, b| {
                let full = |m: &(usize, u8)| m.0 == m.1 as usize;
                full(a)
                    .cmp(&full(b))
                    .then(a.0.cmp(&b.0))
                    .then(b.1.cmp(&a.1))
            });
        best.map_or(1, |(_, n)| n as usize).max(1)
    }

    /// A predefined CMap (Table 118) from its codespace ranges, its
    /// `(lo, hi, cid_of_lo)` runs sorted by `lo` and not overlapping, and the
    /// CMap it uses, whose codespace it shares when it declares none.
    pub(crate) fn predefined(
        name: &'static str,
        codespaces: Vec<(u8, u32, u32)>,
        ranges: Vec<(u32, u32, u16)>,
        notdef: Vec<(u32, u32, u16)>,
        base: Option<std::sync::Arc<CidCMap>>,
    ) -> Self {
        let codespaces = match (&base, codespaces.is_empty()) {
            (Some(b), true) => b.codespaces.clone(),
            _ => codespaces,
        };
        let mut map = CidCMap {
            chars: IntMap::default(),
            ranges,
            code_width: codespaces.iter().map(|c| c.0).max().unwrap_or(1).min(2),
            all_codes_two_byte: !codespaces.is_empty() && codespaces.iter().all(|c| c.0 == 2),
            codespaces,
            notdef,
            notdef_reach: Vec::new(),
            base,
            predefined: Some(name),
            notdef_cut: false,
        };
        map.index_notdef();
        map
    }

    /// Whether this is a predefined CMap (Table 118), or a CMap over one,
    /// so that a code no entry maps is CID 0 rather than left to the
    /// caller's convention.
    pub fn is_predefined(&self) -> bool {
        self.predefined_name().is_some()
    }

    /// The Table 118 CMap this CMap is, or reads its unmapped codes through.
    pub(crate) fn predefined_name(&self) -> Option<&'static str> {
        self.predefined
            .or_else(|| self.base.as_ref().and_then(|b| b.predefined_name()))
    }

    /// The notdef CID (§9.7.6.3) for a code no character mapping covers,
    /// from this CMap's notdef mappings or its base's.
    pub(crate) fn notdef_cid(&self, code: u32) -> Option<u16> {
        let end = self.notdef.partition_point(|&(lo, _, _)| lo <= code);
        (0..end)
            .rev()
            .take_while(|&i| self.notdef_reach[i] >= code)
            .find_map(|i| {
                let (_, hi, cid) = self.notdef[i];
                (code <= hi).then_some(cid)
            })
            .or_else(|| self.base.as_ref()?.notdef_cid(code))
    }

    /// Sort the notdef mappings and record how far each prefix reaches, for
    /// [`Self::notdef_cid`]. At most [`MAX_NOTDEF_ENTRIES`] are kept.
    fn index_notdef(&mut self) {
        if self.notdef.len() > MAX_NOTDEF_ENTRIES {
            self.notdef_cut = true;
            self.notdef.truncate(MAX_NOTDEF_ENTRIES);
        }
        self.notdef.sort_by_key(|&(lo, _, _)| lo);
        let mut reach = 0;
        self.notdef_reach = self
            .notdef
            .iter()
            .map(|&(_, hi, _)| {
                reach = reach.max(hi);
                reach
            })
            .collect();
    }

    /// The CID for a character code, or `None` when no entry covers it —
    /// here or in the base this CMap names.
    pub fn cid(&self, code: u32) -> Option<u16> {
        self.own_cid(code).or_else(|| self.base.as_ref()?.cid(code))
    }

    fn own_cid(&self, code: u32) -> Option<u16> {
        if let Some(&cid) = self.chars.get(&code) {
            return Some(cid);
        }
        let idx = self.ranges.partition_point(|&(lo, _, _)| lo <= code);
        let &(lo, hi, cid) = self.ranges[..idx].last()?;
        (code <= hi).then(|| cid.saturating_add((code - lo).min(u32::from(u16::MAX)) as u16))
    }

    /// This CMap over the base it names with `/UseCMap`: its own entries
    /// win, every other code is the base's, and a CMap that declares no
    /// codespace of its own takes the base's.
    pub fn with_base(self, base: CidCMap) -> Self {
        self.with_shared_base(std::sync::Arc::new(base))
    }

    /// [`Self::with_base`] over a base shared with other CMaps, such as a
    /// predefined one.
    pub(crate) fn with_shared_base(mut self, base: std::sync::Arc<CidCMap>) -> Self {
        if self.codespaces.is_empty() {
            self.codespaces = base.codespaces.clone();
            self.code_width = base.code_width;
            self.all_codes_two_byte = base.all_codes_two_byte;
        }
        self.base = Some(base);
        self
    }

    /// Whether this CMap reads unmapped codes through a base.
    pub(crate) fn has_base(&self) -> bool {
        self.base.is_some()
    }

    /// Whether the stream carried any entry at all, here or in its base.
    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
            && self.ranges.is_empty()
            && self.base.as_ref().is_none_or(|b| b.is_empty())
    }

    /// Approximate heap bytes of the tables.
    pub fn retained_bytes(&self) -> usize {
        self.chars.len() * 16
            + self.ranges.len() * 12
            + self.base.as_ref().map_or(0, |b| b.retained_bytes())
    }
}

/// The CMap a CMap program names with the `usecmap` operator
/// (`/90ms-RKSJ-H usecmap`), which the stream dictionary may also give as
/// `/UseCMap` (Table 120).
///
/// The operand is the first `/name` followed by white space and the word
/// `usecmap`: a name runs to white space or one of `/<>[]()`, and the word
/// ends where a word character (`\w`) does not follow.
pub(crate) fn usecmap_operand(data: &[u8]) -> Option<String> {
    const WORD: &str = "usecmap";
    // Reading the bytes as UTF-8 only replaces invalid ones, so a stream
    // without the word has no operand.
    memchr::memmem::find(data, WORD.as_bytes())?;
    let text = String::from_utf8_lossy(data);
    let s: &str = &text;
    let is_name_char = |c: char| !c.is_whitespace() && !"/<>[]()".contains(c);
    let mut from = 0;
    while let Some(offset) = memchr::memchr(b'/', &s.as_bytes()[from..]) {
        let name_start = from + offset + 1;
        let name_len: usize = s[name_start..]
            .chars()
            .take_while(|&c| is_name_char(c))
            .map(char::len_utf8)
            .sum();
        let name_end = name_start + name_len;
        // The next match starts at a later `/`, which no name holds.
        from = name_end;
        if name_len == 0 {
            continue;
        }
        let word_at = skip_white_space(s, name_end);
        if word_at == name_end || !s[word_at..].starts_with(WORD) {
            continue;
        }
        let after = &s[word_at + WORD.len()..];
        if after.chars().next().is_none_or(|c| !is_word_char(c)) {
            return Some(s[name_start..name_end].to_string());
        }
    }
    None
}

/// Whether `c` is a word character, `\w`: a letter, a mark, a decimal
/// digit (`Nd`), a connector punctuation or a join control.
fn is_word_char(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    // The Unicode classes are those of the regular-expression engine,
    // consulted only for a character outside ASCII.
    static WORD: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"^\w$").expect("a valid class"));
    WORD.is_match(c.encode_utf8(&mut [0; 4]))
}

/// Every match of an entry matcher in `section`, with the byte offset it
/// starts at. Each CMap entry opens with `<`, so the matcher is tried at
/// every `<` in order, and the search resumes after a match — the matches a
/// leftmost-first regular expression finds, without one.
///
/// A matcher that fails reports where the next match can start at the
/// earliest: the scan resumes there, so no stretch of the section is read
/// again for each `<` in it.
fn scan_cmap_entries<'a, T>(
    section: &'a str,
    mut entry_at: impl FnMut(&'a str, usize) -> std::result::Result<(T, usize), usize>,
) -> Vec<(usize, T)> {
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(offset) = section
        .as_bytes()
        .get(from..)
        .and_then(|rest| memchr::memchr(b'<', rest))
    {
        let at = from + offset;
        match entry_at(section, at) {
            Ok((entry, end)) => {
                found.push((at, entry));
                from = end;
            },
            Err(resume) => from = resume.max(at + 1),
        }
    }
    found
}

/// The body of the `<…>` that opens at `at`, and the offset after its `>`.
/// With `hex_only`, every character inside must be a hex digit or white
/// space.
fn angle_body(s: &str, at: usize, hex_only: bool) -> Option<(&str, usize)> {
    let body_start = at + 1;
    let rest = s.get(body_start..)?;
    if !hex_only {
        let k = memchr::memchr(b'>', rest.as_bytes())?;
        return Some((&rest[..k], body_start + k + 1));
    }
    for (k, c) in rest.char_indices() {
        if c == '>' {
            return Some((&rest[..k], body_start + k + 1));
        }
        if hex_only && !(c.is_ascii_hexdigit() || c.is_whitespace()) {
            return None;
        }
    }
    None
}

/// The offset of the first character at or after `at` that is not white
/// space.
fn skip_white_space(s: &str, at: usize) -> usize {
    let rest = &s[at..];
    at + (rest.len() - rest.trim_start().len())
}

/// Whether `c` is a decimal digit, `\d`: Unicode general category `Nd`.
fn is_decimal_digit(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    // The class of the regular-expression engine, consulted only for a
    // character outside ASCII.
    static DIGIT: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"^\d$").expect("a valid class"));
    DIGIT.is_match(c.encode_utf8(&mut [0; 4]))
}

/// A run of one or more decimal digits (`\d`, general category `Nd`) at
/// `at`, and the offset after it.
fn digit_run(s: &str, at: usize) -> Option<(&str, usize)> {
    let rest = &s[at..];
    let len: usize = rest
        .chars()
        .take_while(|&c| is_decimal_digit(c))
        .map(char::len_utf8)
        .sum();
    (len > 0).then(|| (&rest[..len], at + len))
}

/// `<low> <high>`, a codespace range.
///
/// The low code's body runs to the next `>`, whichever `<` before it the
/// match starts at, and what follows that `>` decides the match. So when a
/// match fails, every `<` before that `>` fails too, and the next match can
/// start after it at the earliest; with no `>` left, there is none.
fn codespace_pair_at(s: &str, at: usize) -> std::result::Result<((&str, &str), usize), usize> {
    let Some((low, after)) = angle_body(s, at, false) else {
        return Err(s.len());
    };
    let next = skip_white_space(s, after);
    if !s[next..].starts_with('<') {
        return Err(after);
    }
    match angle_body(s, next, false) {
        Some((high, end)) => Ok(((low, high), end)),
        None => Err(s.len()),
    }
}

/// The first match of an entry matcher in `s`, found as
/// [`scan_cmap_entries`] finds each.
fn first_cmap_entry<'a, T>(
    s: &'a str,
    entry_at: impl Fn(&'a str, usize) -> std::result::Result<(T, usize), usize>,
) -> Option<T> {
    let mut from = 0;
    while let Some(offset) = s
        .as_bytes()
        .get(from..)
        .and_then(|rest| memchr::memchr(b'<', rest))
    {
        let at = from + offset;
        match entry_at(s, at) {
            Ok((entry, _)) => return Some(entry),
            Err(resume) => from = resume.max(at + 1),
        }
    }
    None
}

/// The next `byte` at or after an offset, remembering the last answer: a
/// scan that asks again from a later offset the answer still holds for
/// reads nothing again, so asking at every `<` of a section stays linear.
struct NextByte {
    byte: u8,
    /// `(asked from, found at)` of the last search.
    last: Option<(usize, Option<usize>)>,
}

impl NextByte {
    fn new(byte: u8) -> Self {
        Self { byte, last: None }
    }

    fn find(&mut self, s: &str, from: usize) -> Option<usize> {
        if let Some((asked, found)) = self.last {
            if asked <= from && found.is_none_or(|f| f >= from) {
                return found;
            }
        }
        let found = s
            .as_bytes()
            .get(from..)
            .and_then(|rest| memchr::memchr(self.byte, rest))
            .map(|k| from + k);
        self.last = Some((from, found));
        found
    }
}

/// `<a> <b> <c>`, a sequential `bfrange` or a `notdefrange` entry. As for
/// [`codespace_pair_at`], every `<` before the first `>` meets the same
/// continuation, so a failed match resumes after it.
fn hex_triple_at(s: &str, at: usize) -> std::result::Result<((&str, &str, &str), usize), usize> {
    let Some((a, after)) = angle_body(s, at, false) else {
        return Err(s.len());
    };
    let next = skip_white_space(s, after);
    if !s[next..].starts_with('<') {
        return Err(after);
    }
    let Some((b, after_b)) = angle_body(s, next, false) else {
        return Err(after);
    };
    let next = skip_white_space(s, after_b);
    if !s[next..].starts_with('<') {
        return Err(after);
    }
    match angle_body(s, next, false) {
        Some((c, end)) => Ok(((a, b, c), end)),
        None => Err(after),
    }
}

/// A `bfrange` entry, `<lo> <hi>` and then a bracketed array `[…]` (to the
/// first `]`) or one string `<dst>`; the entry's text. `close` finds the
/// `]`, so a section of many `[` with none closed is read once.
fn bfrange_entry_at<'a>(
    s: &'a str,
    at: usize,
    close: &mut NextByte,
) -> std::result::Result<(&'a str, usize), usize> {
    let Some((_, after)) = angle_body(s, at, false) else {
        return Err(s.len());
    };
    let next = skip_white_space(s, after);
    if !s[next..].starts_with('<') {
        return Err(after);
    }
    let Some((_, after_b)) = angle_body(s, next, false) else {
        return Err(after);
    };
    let next = skip_white_space(s, after_b);
    let end = match s.as_bytes().get(next) {
        Some(b'[') => close.find(s, next + 1).map(|k| k + 1),
        Some(b'<') => angle_body(s, next, false).map(|(_, end)| end),
        _ => None,
    };
    match end {
        Some(end) => Ok((&s[at..end], end)),
        None => Err(after),
    }
}

/// `<lo> <hi> [<d0> <d1> …]`, an array `bfrange` entry of at least one
/// member, each member a non-empty `<…>`; the bodies of the members in
/// order.
fn bfrange_array_at(
    s: &str,
    at: usize,
) -> std::result::Result<((&str, &str, Vec<&str>), usize), usize> {
    let Some((lo, after)) = angle_body(s, at, false) else {
        return Err(s.len());
    };
    let next = skip_white_space(s, after);
    if !s[next..].starts_with('<') {
        return Err(after);
    }
    let Some((hi, after_hi)) = angle_body(s, next, false) else {
        return Err(after);
    };
    let mut pos = skip_white_space(s, after_hi);
    if s.as_bytes().get(pos) != Some(&b'[') {
        return Err(after);
    }
    pos += 1;
    let mut members = Vec::new();
    loop {
        pos = skip_white_space(s, pos);
        match s.as_bytes().get(pos) {
            Some(b'<') => match angle_body(s, pos, false) {
                Some((member, end)) if !member.is_empty() => {
                    members.push(member);
                    pos = end;
                },
                _ => return Err(after),
            },
            Some(b']') if !members.is_empty() => return Ok(((lo, hi, members), pos + 1)),
            _ => return Err(after),
        }
    }
}

/// The entry shapes the ToUnicode reader matches, each found where a
/// leftmost-first regular expression finds it: [`CMapScanner`] for
/// extraction, and in tests the expressions it replaced, as an oracle.
trait ToUnicodePatterns {
    /// Every `<a> <b>` in turn (`<([^>]*)>\s*<([^>]*)>`).
    fn pairs(s: &str) -> Vec<(&str, &str)>;
    /// The first `<a> <b>`.
    fn first_pair(s: &str) -> Option<(&str, &str)>;
    /// The first `<a> <b> <c>`.
    fn first_triple(s: &str) -> Option<(&str, &str, &str)>;
    /// Split a `bfrange` / `notdefrange` section into its entries, wherever
    /// the producer put its line breaks.
    ///
    /// An entry is `<lo> <hi>` followed by either one destination string or
    /// a bracketed array of them. Matching the entry shape rather than a
    /// line means a block written on one line yields every entry and an
    /// entry written across two lines still yields one.
    fn bfrange_entries(s: &str) -> Vec<&str>;
    /// The first array entry `<lo> <hi> [<d0> …]` and its members' bodies.
    fn first_array(s: &str) -> Option<(&str, &str, Vec<&str>)>;
    /// The digits of the first `/WMode N def`.
    fn wmode_digits(s: &str) -> Option<&str>;
}

/// The CMap reader's matcher: one pass over the text, no expression.
struct CMapScanner;

impl ToUnicodePatterns for CMapScanner {
    fn pairs(s: &str) -> Vec<(&str, &str)> {
        scan_cmap_entries(s, codespace_pair_at)
            .into_iter()
            .map(|(_, pair)| pair)
            .collect()
    }

    fn first_pair(s: &str) -> Option<(&str, &str)> {
        first_cmap_entry(s, codespace_pair_at)
    }

    fn first_triple(s: &str) -> Option<(&str, &str, &str)> {
        first_cmap_entry(s, hex_triple_at)
    }

    fn bfrange_entries(s: &str) -> Vec<&str> {
        let mut close = NextByte::new(b']');
        scan_cmap_entries(s, |s, at| bfrange_entry_at(s, at, &mut close))
            .into_iter()
            .map(|(_, entry)| entry)
            .collect()
    }

    fn first_array(s: &str) -> Option<(&str, &str, Vec<&str>)> {
        first_cmap_entry(s, bfrange_array_at)
    }

    fn wmode_digits(s: &str) -> Option<&str> {
        const KEY: &str = "/WMode";
        let mut from = 0;
        while let Some(offset) = s[from..].find(KEY) {
            let at = from + offset + KEY.len();
            from = at;
            let digits_at = skip_white_space(s, at);
            let digits_len = s[digits_at..]
                .bytes()
                .take_while(u8::is_ascii_digit)
                .count();
            if digits_at == at || digits_len == 0 {
                continue;
            }
            let after = digits_at + digits_len;
            let def_at = skip_white_space(s, after);
            if def_at > after && s[def_at..].starts_with("def") {
                return Some(&s[digits_at..after]);
            }
        }
        None
    }
}

/// The regular expressions the ToUnicode reader matched with, kept to check
/// [`CMapScanner`] against.
#[cfg(test)]
struct CMapRegexOracle;

#[cfg(test)]
impl ToUnicodePatterns for CMapRegexOracle {
    fn pairs(s: &str) -> Vec<(&str, &str)> {
        static RE: std::sync::LazyLock<Regex> =
            std::sync::LazyLock::new(|| Regex::new(r"<([^>]*)>\s*<([^>]*)>").unwrap());
        RE.captures_iter(s)
            .map(|c| (c.get(1).unwrap().as_str(), c.get(2).unwrap().as_str()))
            .collect()
    }

    fn first_pair(s: &str) -> Option<(&str, &str)> {
        Self::pairs(s).into_iter().next()
    }

    fn first_triple(s: &str) -> Option<(&str, &str, &str)> {
        static RE: std::sync::LazyLock<Regex> =
            std::sync::LazyLock::new(|| Regex::new(r"<([^>]*)>\s*<([^>]*)>\s*<([^>]*)>").unwrap());
        let c = RE.captures(s)?;
        Some((
            c.get(1).unwrap().as_str(),
            c.get(2).unwrap().as_str(),
            c.get(3).unwrap().as_str(),
        ))
    }

    fn bfrange_entries(s: &str) -> Vec<&str> {
        static RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
            Regex::new(r"<[^>]*>\s*<[^>]*>\s*(?:\[[^\]]*\]|<[^>]*>)").unwrap()
        });
        RE.find_iter(s).map(|m| m.as_str()).collect()
    }

    fn first_array(s: &str) -> Option<(&str, &str, Vec<&str>)> {
        static RE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
            Regex::new(r"<([^>]*)>\s*<([^>]*)>\s*\[((?:\s*<[^>]+>\s*)+)\]").unwrap()
        });
        static RE_HEX: std::sync::LazyLock<Regex> =
            std::sync::LazyLock::new(|| Regex::new(r"<([^>]*)>").unwrap());
        let c = RE.captures(s)?;
        let members = RE_HEX
            .captures_iter(c.get(3).unwrap().as_str())
            .map(|m| m.get(1).unwrap().as_str())
            .collect();
        Some((c.get(1).unwrap().as_str(), c.get(2).unwrap().as_str(), members))
    }

    fn wmode_digits(s: &str) -> Option<&str> {
        static RE: std::sync::LazyLock<Regex> =
            std::sync::LazyLock::new(|| Regex::new(r"/WMode\s+([0-9]+)\s+def").unwrap());
        Some(RE.captures(s)?.get(1).unwrap().as_str())
    }
}

/// The `usecmap` operand as the regular expression the reader used found it.
#[cfg(test)]
fn usecmap_operand_regex(data: &[u8]) -> Option<String> {
    static RE: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"/([^\s/<>\[\]()]+)\s+usecmap\b").unwrap());
    RE.captures(&String::from_utf8_lossy(data))
        .map(|c| c[1].to_string())
}

/// `<low> <high> cid`, a `cidrange` or `notdefrange` entry. A hex body stops
/// at the first character that is not a hex digit or white space, so a
/// failed match has read nothing a later `<` will read again.
fn cid_range_at(s: &str, at: usize) -> std::result::Result<((&str, &str, &str), usize), usize> {
    let fail = at + 1;
    let (low, after) = angle_body(s, at, true).ok_or(fail)?;
    let next = skip_white_space(s, after);
    if !s[next..].starts_with('<') {
        return Err(fail);
    }
    let (high, after) = angle_body(s, next, true).ok_or(fail)?;
    let (cid, end) = digit_run(s, skip_white_space(s, after)).ok_or(fail)?;
    Ok(((low, high, cid), end))
}

/// `<code> cid`, a `cidchar` or `notdefchar` entry.
fn cid_char_at(s: &str, at: usize) -> std::result::Result<((&str, &str), usize), usize> {
    let fail = at + 1;
    let (code, after) = angle_body(s, at, true).ok_or(fail)?;
    let (cid, end) = digit_run(s, skip_white_space(s, after)).ok_or(fail)?;
    Ok(((code, cid), end))
}

/// The value of the hexadecimal number `h` writes with white space
/// anywhere in it, as `u32::from_str_radix` reads `h` with its white space
/// removed (a leading `+` included), without building that string.
fn spaced_hex_value(h: &str) -> Option<u32> {
    let mut chars = h.chars().filter(|c| !c.is_whitespace()).peekable();
    if chars.peek() == Some(&'+') {
        chars.next();
    }
    let mut value: u32 = 0;
    let mut any = false;
    for c in chars {
        value = value.checked_mul(16)?.checked_add(c.to_digit(16)?)?;
        any = true;
    }
    any.then_some(value)
}

/// The byte length of `h` with its white space removed.
fn spaced_hex_len(h: &str) -> usize {
    h.chars()
        .filter(|c| !c.is_whitespace())
        .map(char::len_utf8)
        .sum()
}

/// Read the `cidchar` / `cidrange` entries of an embedded CMap stream.
///
/// Entries are matched by shape across each section, as the ToUnicode parser
/// does, so a block written on one line or an entry split over two yields
/// the same map. A later entry replaces an earlier one for the codes they
/// share, in program order, whatever their kinds (§9.7.5).
pub fn parse_cid_cmap(data: &[u8]) -> CidCMap {
    let content = String::from_utf8_lossy(data);
    let mut map = CidCMap {
        code_width: 1,
        ..CidCMap::default()
    };
    let mut saw_range = false;
    let mut all_two = true;
    let hex = spaced_hex_value;
    for section in extract_sections(&content, "begincodespacerange", "endcodespacerange") {
        for (_, (low, high)) in scan_cmap_entries(section, codespace_pair_at) {
            saw_range = true;
            let digits = spaced_hex_len(low);
            if digits >= 4 {
                map.code_width = 2;
            }
            // A four-byte codespace is not a two-byte one.
            if digits != 4 {
                all_two = false;
            }
            if let (Some(lo), Some(hi)) = (hex(low), hex(high)) {
                let bytes = digits.div_ceil(2).clamp(1, 4) as u8;
                map.codespaces.push((bytes, lo, hi));
            }
        }
    }
    map.all_codes_two_byte = saw_range && all_two;
    // §9.7.6.3: `notdefrange` and `notdefchar` give the CID a code that no
    // character mapping covers selects.
    for section in extract_sections(&content, "beginnotdefrange", "endnotdefrange") {
        for (_, (low, high, cid)) in scan_cmap_entries(section, cid_range_at) {
            if let (Some(lo), Some(hi), Ok(cid)) = (hex(low), hex(high), cid.parse::<u16>()) {
                if lo <= hi && map.notdef.len() <= MAX_NOTDEF_ENTRIES {
                    map.notdef.push((lo, hi, cid));
                }
            }
        }
    }
    for section in extract_sections(&content, "beginnotdefchar", "endnotdefchar") {
        for (_, (code, cid)) in scan_cmap_entries(section, cid_char_at) {
            if let (Some(code), Ok(cid)) = (hex(code), cid.parse::<u16>()) {
                if map.notdef.len() <= MAX_NOTDEF_ENTRIES {
                    map.notdef.push((code, code, cid));
                }
            }
        }
    }
    map.index_notdef();
    // Every mapping with its place in the program. A CMap is a PostScript
    // program whose mapping operators take effect in order (§9.7.5), so a
    // later definition of a code replaces an earlier one — whether either
    // is a `cidchar` or a `cidrange`, and whichever starts higher.
    let offset_of = |section: &str| section.as_ptr() as usize - content.as_ptr() as usize;
    // (position in the program, lo, hi, CID of lo, from a `cidchar`)
    let mut entries: Vec<(usize, u32, u32, u16, bool)> = Vec::new();
    for section in extract_sections(&content, "begincidrange", "endcidrange") {
        let at = offset_of(section);
        for (start, (low, high, cid)) in scan_cmap_entries(section, cid_range_at) {
            if let (Some(lo), Some(hi), Ok(cid)) = (hex(low), hex(high), cid.parse::<u16>()) {
                if lo <= hi {
                    let pos = at + start;
                    entries.push((pos, lo, hi, cid, false));
                }
            }
        }
    }
    for section in extract_sections(&content, "begincidchar", "endcidchar") {
        let at = offset_of(section);
        for (start, (code, cid)) in scan_cmap_entries(section, cid_char_at) {
            if let (Some(code), Ok(cid)) = (hex(code), cid.parse::<u16>()) {
                let pos = at + start;
                entries.push((pos, code, code, cid, true));
            }
        }
    }
    entries.sort_by_key(|e| e.0);
    // A `cidchar` entry is one code of the map: sized once, from their count.
    map.chars.reserve(entries.iter().filter(|e| e.4).count());
    // Latest first, each entry keeps only the codes no later entry has
    // claimed, so the result is disjoint and a lookup needs no order.
    let mut claimed: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    let mut ranges: Vec<(u32, u32, u16)> = Vec::new();
    for &(_, lo, hi, cid, from_char) in entries.iter().rev() {
        for (a, b) in claim_unclaimed(&mut claimed, u64::from(lo), u64::from(hi)) {
            let first_cid =
                cid.saturating_add(u16::try_from(a - u64::from(lo)).unwrap_or(u16::MAX));
            // `a` and `b` lie within `lo..=hi`, so they fit a u32.
            let (a, b) = (a as u32, b as u32);
            if from_char {
                map.chars.insert(a, first_cid);
            } else {
                ranges.push((a, b, first_cid));
            }
        }
    }
    ranges.sort_by_key(|&(lo, _, _)| lo);
    map.ranges = ranges;
    map
}

#[cfg(test)]
pub(crate) fn parse_cid_cmap_regex(data: &[u8]) -> CidCMap {
    static RE_CHAR: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"<([0-9A-Fa-f\s]*)>\s*(\d+)").unwrap());
    static RE_RANGE: std::sync::LazyLock<Regex> = std::sync::LazyLock::new(|| {
        Regex::new(r"<([0-9A-Fa-f\s]*)>\s*<([0-9A-Fa-f\s]*)>\s*(\d+)").unwrap()
    });
    let content = String::from_utf8_lossy(data);
    static RE_PAIR: std::sync::LazyLock<Regex> =
        std::sync::LazyLock::new(|| Regex::new(r"<([^>]*)>\s*<([^>]*)>").unwrap());
    let mut map = CidCMap {
        code_width: 1,
        ..CidCMap::default()
    };
    let mut saw_range = false;
    let mut all_two = true;
    let hex = |h: &str| u32::from_str_radix(&h.replace(char::is_whitespace, ""), 16).ok();
    for section in extract_sections(&content, "begincodespacerange", "endcodespacerange") {
        for caps in RE_PAIR.captures_iter(section) {
            saw_range = true;
            let digits = caps[1].replace(char::is_whitespace, "").len();
            if digits >= 4 {
                map.code_width = 2;
            }
            // A four-byte codespace is not a two-byte one.
            if digits != 4 {
                all_two = false;
            }
            if let (Some(lo), Some(hi)) = (hex(&caps[1]), hex(&caps[2])) {
                let bytes = digits.div_ceil(2).clamp(1, 4) as u8;
                map.codespaces.push((bytes, lo, hi));
            }
        }
    }
    map.all_codes_two_byte = saw_range && all_two;
    // §9.7.6.3: `notdefrange` and `notdefchar` give the CID a code that no
    // character mapping covers selects.
    for section in extract_sections(&content, "beginnotdefrange", "endnotdefrange") {
        for caps in RE_RANGE.captures_iter(section) {
            if let (Some(lo), Some(hi), Ok(cid)) =
                (hex(&caps[1]), hex(&caps[2]), caps[3].parse::<u16>())
            {
                if lo <= hi && map.notdef.len() <= MAX_NOTDEF_ENTRIES {
                    map.notdef.push((lo, hi, cid));
                }
            }
        }
    }
    for section in extract_sections(&content, "beginnotdefchar", "endnotdefchar") {
        for caps in RE_CHAR.captures_iter(section) {
            if let (Some(code), Ok(cid)) = (hex(&caps[1]), caps[2].parse::<u16>()) {
                if map.notdef.len() <= MAX_NOTDEF_ENTRIES {
                    map.notdef.push((code, code, cid));
                }
            }
        }
    }
    map.index_notdef();
    // Every mapping with its place in the program. A CMap is a PostScript
    // program whose mapping operators take effect in order (§9.7.5), so a
    // later definition of a code replaces an earlier one — whether either
    // is a `cidchar` or a `cidrange`, and whichever starts higher.
    let offset_of = |section: &str| section.as_ptr() as usize - content.as_ptr() as usize;
    // (position in the program, lo, hi, CID of lo, from a `cidchar`)
    let mut entries: Vec<(usize, u32, u32, u16, bool)> = Vec::new();
    for section in extract_sections(&content, "begincidrange", "endcidrange") {
        let at = offset_of(section);
        for caps in RE_RANGE.captures_iter(section) {
            if let (Some(lo), Some(hi), Ok(cid)) =
                (hex(&caps[1]), hex(&caps[2]), caps[3].parse::<u16>())
            {
                if lo <= hi {
                    let pos = at + caps.get(0).map_or(0, |m| m.start());
                    entries.push((pos, lo, hi, cid, false));
                }
            }
        }
    }
    for section in extract_sections(&content, "begincidchar", "endcidchar") {
        let at = offset_of(section);
        for caps in RE_CHAR.captures_iter(section) {
            if let (Some(code), Ok(cid)) = (hex(&caps[1]), caps[2].parse::<u16>()) {
                let pos = at + caps.get(0).map_or(0, |m| m.start());
                entries.push((pos, code, code, cid, true));
            }
        }
    }
    entries.sort_by_key(|e| e.0);
    // Latest first, each entry keeps only the codes no later entry has
    // claimed, so the result is disjoint and a lookup needs no order.
    let mut claimed: std::collections::BTreeMap<u64, u64> = std::collections::BTreeMap::new();
    let mut ranges: Vec<(u32, u32, u16)> = Vec::new();
    for &(_, lo, hi, cid, from_char) in entries.iter().rev() {
        for (a, b) in claim_unclaimed(&mut claimed, u64::from(lo), u64::from(hi)) {
            let first_cid =
                cid.saturating_add(u16::try_from(a - u64::from(lo)).unwrap_or(u16::MAX));
            // `a` and `b` lie within `lo..=hi`, so they fit a u32.
            let (a, b) = (a as u32, b as u32);
            if from_char {
                map.chars.insert(a, first_cid);
            } else {
                ranges.push((a, b, first_cid));
            }
        }
    }
    ranges.sort_by_key(|&(lo, _, _)| lo);
    map.ranges = ranges;
    map
}

/// The parts of `lo..=hi` that no interval of `claimed` holds, in order;
/// `lo..=hi` is then added to `claimed`. `claimed` holds disjoint intervals,
/// each keyed by its first code, merged as they are added, so each call
/// costs the intervals it meets and these are folded into one.
fn claim_unclaimed(
    claimed: &mut std::collections::BTreeMap<u64, u64>,
    lo: u64,
    hi: u64,
) -> Vec<(u64, u64)> {
    let first = claimed
        .range(..=lo)
        .next_back()
        .filter(|&(_, &end)| end >= lo)
        .map_or(lo, |(&start, _)| start);
    let met: Vec<(u64, u64)> = claimed.range(first..=hi).map(|(&a, &b)| (a, b)).collect();
    let mut pieces = Vec::new();
    let mut cursor = lo;
    for &(a, b) in &met {
        if a > cursor {
            pieces.push((cursor, a - 1));
        }
        cursor = cursor.max(b + 1);
    }
    if cursor <= hi {
        pieces.push((cursor, hi));
    }
    let merged_lo = met.first().map_or(lo, |&(a, _)| a.min(lo));
    let merged_hi = met.last().map_or(hi, |&(_, b)| b.max(hi));
    for (a, _) in &met {
        claimed.remove(a);
    }
    claimed.insert(merged_lo, merged_hi);
    pieces
}

/// Parse a CID to Unicode mapping (simplified version for CID fonts).
///
/// This is a wrapper around `parse_tounicode_cmap` for consistency.
pub fn parse_cid_to_unicode(data: &[u8]) -> Result<CMap> {
    parse_tounicode_cmap(data)
}

#[cfg(test)]
mod tests {

    /// Two CMap streams that land on one slot of the global cache never
    /// share a parsed CMap: a hit is taken only for the same bytes.
    #[test]
    fn test_two_cmaps_on_one_cache_slot_keep_their_own_mappings() {
        let a = LazyCMap::new(b"beginbfchar\n<41> <0058>\nendbfchar".to_vec());
        let mut b = LazyCMap::new(b"beginbfchar\n<41> <0059>\nendbfchar".to_vec());
        b.cache_key = a.cache_key;
        assert_eq!(a.get().expect("a").get(&0x41).as_deref(), Some("X"));
        assert_eq!(b.get().expect("b").get(&0x41).as_deref(), Some("Y"));
        // And a stream read again takes its own entry from the cache.
        let again = LazyCMap::new(b"beginbfchar\n<41> <0058>\nendbfchar".to_vec());
        assert_eq!(again.get().expect("again").get(&0x41).as_deref(), Some("X"));
    }

    /// The slot depends on every byte of the stream and on its length.
    #[test]
    fn test_the_cache_slot_reads_every_byte_of_the_stream() {
        let base = compute_stream_hash(b"beginbfchar <41> <0058> endbfchar");
        assert_ne!(base, compute_stream_hash(b"beginbfchar <41> <0059> endbfchar"));
        assert_ne!(base, compute_stream_hash(b"beginbfchar <41> <0058> endbfchar "));
        assert_eq!(base, compute_stream_hash(b"beginbfchar <41> <0058> endbfchar"));
    }
    /// A ToUnicode CMap that maps the whole two-byte code space through a
    /// few sequential ranges keeps them as ranges, with no table of a
    /// string per code left behind: a font's `<0000> <00ff> <0000>` and
    /// the like are read as runs.
    #[test]
    fn test_a_tounicode_map_of_whole_sequential_ranges_keeps_no_per_code_table() {
        let data = "1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
                    3 beginbfrange\n<0000> <00ff> <0000>\n<0100> <01ff> <0100>\n\
                    <0200> <ffff> <0200>\nendbfrange\n";
        let cmap = super::parse_tounicode_cmap(data.as_bytes()).expect("parse");
        assert_eq!(cmap.get(&0x0041).as_deref(), Some("A"));
        assert_eq!(cmap.get(&0x4E2D).as_deref(), Some("\u{4E2D}"));
        assert!(
            cmap.chars.capacity() < 1024,
            "a table of {} entries was kept for the ranges",
            cmap.chars.capacity()
        );
    }

    /// Kept as runs or read a code at a time, a ToUnicode CMap maps every
    /// code alike, the later of two definitions of a code winning
    /// (§9.10.3): a run over earlier entries, an entry over an earlier run,
    /// overlapping runs, a run crossing the surrogates or past the last
    /// scalar, a notdef range falling back on a code a run maps, and a map
    /// cut at its budget.
    #[test]
    fn test_a_tounicode_map_read_as_runs_maps_every_code_as_read_code_by_code() {
        let space = "1 begincodespacerange <0000> <FFFF> endcodespacerange\n";
        let cases = [
            "1 beginbfrange\n<0000> <0fff> <0000>\nendbfrange\n\
             2 beginbfchar\n<0041> <0062>\n<0800> <4e2d>\nendbfchar\n",
            "2 beginbfchar\n<0041> <0062>\n<0800> <4e2d>\nendbfchar\n\
             1 beginbfrange\n<0000> <0fff> <0000>\nendbfrange\n",
            "2 beginbfrange\n<0000> <0fff> <0000>\n<0800> <17ff> <3000>\nendbfrange\n\
             1 beginbfrange\n<0400> <04ff> <0100>\nendbfrange\n",
            "1 beginbfrange\n<1000> <1fff> <0100>\nendbfrange\n\
             1 beginbfrange\n<0000> <2fff> <0000>\nendbfrange\n\
             1 beginbfchar\n<1800> <00410042>\nendbfchar\n",
            "1 beginbfrange\n<d000> <e8ff> <d000>\nendbfrange\n",
            "1 beginbfrange\n<0000> <03ff> <10fe00>\nendbfrange\n",
            "1 beginbfrange\n<0000> <00ff> <0000>\nendbfrange\n\
             1 beginnotdefrange\n<f000> <f0ff> <0041>\nendnotdefrange\n",
            "1 beginbfrange\n<0000> <0fff> <0000>\nendbfrange\n\
             1 beginbfrange\n<0100> <0102> [<0066> <00660069> <0067>]\nendbfrange\n",
            "4 beginbfrange\n<0000> <ffff> <0000>\n<0000> <ffff> <1000>\n\
             <0000> <ffff> <2000>\n<0000> <ffff> <3000>\nendbfrange\n",
        ];
        for (i, case) in cases.iter().enumerate() {
            let data = format!("{space}{case}");
            let as_runs = super::parse_tounicode_cmap(data.as_bytes()).expect("parse");
            super::RUNS_OFF.with(|off| off.set(true));
            let by_code = super::parse_tounicode_cmap(data.as_bytes()).expect("parse");
            super::RUNS_OFF.with(|off| off.set(false));
            assert_eq!(as_runs.is_cut(), by_code.is_cut(), "case {i}: the cut");
            for code in 0..=0xFFFFu32 {
                assert_eq!(as_runs.get(&code), by_code.get(&code), "case {i}: code {code:#06x}");
            }
            for ch in ['A', 'b', ' ', '\u{4E2D}', '\u{3000}', '\u{0100}'] {
                assert_eq!(
                    as_runs.lowest_code_for(ch),
                    by_code.lowest_code_for(ch),
                    "case {i}: the lowest code for {ch:?}"
                );
            }
        }
    }

    /// A CMap of many ranges, each mapping only a few valid characters (a
    /// target just below the last scalar), keeps no run for them: every run
    /// spends at least [`MIN_RANGE_RUN`] codes of the budget, so the number
    /// of runs a map holds is bounded whatever its ranges, and such ranges
    /// are read a code at a time, mapping as they always did.
    #[test]
    fn test_ranges_of_a_few_valid_codes_each_keep_no_runs() {
        let mut data = String::from("1 begincodespacerange <0000> <FFFF> endcodespacerange\n");
        data.push_str("100 beginbfrange\n");
        for k in 0..100u32 {
            let lo = k * 0x100;
            data.push_str(&format!("<{lo:04x}> <{:04x}> <10fffe>\n", lo + 0xff));
        }
        data.push_str("endbfrange\n");
        let cmap = super::parse_tounicode_cmap(data.as_bytes()).expect("parse");
        assert!(cmap.ranges.is_empty(), "{} runs kept", cmap.ranges.len());
        assert_eq!(cmap.get(&0x0000).as_deref(), Some("\u{10FFFE}"));
        assert_eq!(cmap.get(&0x0001).as_deref(), Some("\u{10FFFF}"));
        assert_eq!(cmap.get(&0x0002), None);
    }

    /// A ToUnicode CMap whose mappings come in several `bfchar` sections and
    /// `bfrange` entries is sized once, from the number of mappings read,
    /// and does not grow while it is filled.
    #[test]
    fn test_a_tounicode_map_is_sized_once_from_the_mappings_it_reads() {
        let mut data = String::from("1 begincodespacerange <0000> <FFFF> endcodespacerange\n");
        for block in 0..3u32 {
            data.push_str("100 beginbfchar\n");
            for k in 0..100u32 {
                // Targets out of code order, so no run is folded into a range.
                let code = 0x4000 + block * 100 + k;
                data.push_str(&format!("<{code:04X}> <{:04X}>\n", 0x9FFF - (k * 37 % 1000)));
            }
            data.push_str("endbfchar\n");
        }
        data.push_str("8 beginbfrange\n");
        for r in 0..8u32 {
            let lo = 0x100 + r * 0x200;
            let hi = lo + 0x1FF;
            let mut dst = String::from("[");
            for k in 0..=0x1FFu32 {
                dst.push_str(&format!("<{:04X}>", 0x6000 + (k * 61) % 0x1000));
            }
            dst.push(']');
            data.push_str(&format!("<{lo:04X}> <{hi:04X}> {dst}\n"));
        }
        data.push_str("endbfrange\n");
        CODE_MAP_GROWTHS.with(|g| g.set(0));
        let cmap = parse_tounicode_cmap(data.as_bytes()).expect("parse");
        assert_eq!(cmap.get(&0x4005).as_deref(), Some("\u{9F46}"));
        assert_eq!(CODE_MAP_GROWTHS.with(std::cell::Cell::get), 0, "growths while filling");
    }

    use super::*;

    #[test]
    fn test_lowest_code_for_reads_chars_and_ranges() {
        let cmap = parse_tounicode_cmap(
            b"1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
              2 beginbfchar\n<0030> <0020>\n<0005> <0041>\n endbfchar\n",
        )
        .unwrap();
        assert_eq!(cmap.lowest_code_for(' '), Some(0x30));
        // The space code is found once and kept.
        assert_eq!(cmap.space_code(), Some(0x30));
        assert_eq!(cmap.space_code(), Some(0x30));
        assert_eq!(cmap.lowest_code_for('A'), Some(5));
        assert_eq!(cmap.lowest_code_for('B'), None);
        // A long contiguous run is kept as a range; its codes are found too.
        let cmap = parse_tounicode_cmap(
            b"1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
              1 beginbfrange\n<0100> <04FF> <0000>\n endbfrange\n",
        )
        .unwrap();
        assert_eq!(cmap.lowest_code_for(' '), Some(0x120));
    }

    #[test]
    fn cid_cmap_reads_cidrange_and_cidchar_entries() {
        let data = b"1 begincodespacerange <0000> <ffff> endcodespacerange\n\
            2 begincidrange <0041> <0050> 19 <0052> <0057> 35 endcidrange\n\
            1 begincidchar <2019> 70 endcidchar";
        let m = parse_cid_cmap(data);
        assert_eq!(m.code_width, 2);
        assert!(m.all_codes_two_byte);
        assert_eq!(m.cid(0x41), Some(19));
        assert_eq!(m.cid(0x50), Some(34));
        assert_eq!(m.cid(0x51), None);
        assert_eq!(m.cid(0x54), Some(37));
        assert_eq!(m.cid(0x2019), Some(70));
        assert_eq!(m.cid(0x60), None);
    }

    /// A later mapping replaces an earlier one for the codes they share, in
    /// program order, whether either is a `cidchar` or a `cidrange` and
    /// whichever range starts higher.
    #[test]
    fn test_a_later_cmap_mapping_replaces_an_earlier_one_for_the_codes_they_share() {
        let cid_of = |body: &str, code: u32| {
            let data = format!("1 begincodespacerange <0000> <FFFF> endcodespacerange\n{body}");
            parse_cid_cmap(data.as_bytes()).cid(code)
        };
        // A later wide range over an earlier narrow one.
        let wide_last = "1 begincidrange <0010> <001F> 50 endcidrange\n\
                         1 begincidrange <0000> <00FF> 20 endcidrange";
        assert_eq!(cid_of(wide_last, 0x15), Some(41));
        assert_eq!(cid_of(wide_last, 0x05), Some(25));
        assert_eq!(cid_of(wide_last, 0x30), Some(68));
        // A later narrow range over an earlier wide one, which keeps the
        // codes on either side.
        let narrow_last = "1 begincidrange <0000> <00FF> 20 endcidrange\n\
                           1 begincidrange <0010> <001F> 50 endcidrange";
        assert_eq!(cid_of(narrow_last, 0x15), Some(55));
        assert_eq!(cid_of(narrow_last, 0x0F), Some(35));
        assert_eq!(cid_of(narrow_last, 0x20), Some(52));
        // A range after a cidchar replaces it; a cidchar after a range
        // replaces the range at its code.
        let range_last = "1 begincidchar <0015> 50 endcidchar\n\
                          1 begincidrange <0000> <00FF> 20 endcidrange";
        assert_eq!(cid_of(range_last, 0x15), Some(41));
        let char_last = "1 begincidrange <0000> <00FF> 20 endcidrange\n\
                         1 begincidchar <0015> 50 endcidchar";
        assert_eq!(cid_of(char_last, 0x15), Some(50));
        assert_eq!(cid_of(char_last, 0x16), Some(42));
        // Within one section, the later entry wins too.
        let one_section = "2 begincidrange <0010> <001F> 50 <0000> <00FF> 20 endcidrange";
        assert_eq!(cid_of(one_section, 0x15), Some(41));
    }

    #[test]
    fn cid_cmap_entries_on_one_line_and_split_lines_are_read() {
        let data = b"begincidrange<0001> <0002> 5<0010>\n<0011> 9 endcidrange";
        let m = parse_cid_cmap(data);
        assert_eq!(m.cid(0x02), Some(6));
        assert_eq!(m.cid(0x11), Some(10));
        assert!(!m.is_empty());
        assert!(!m.all_codes_two_byte, "no codespace declared");
        let mixed = b"2 begincodespacerange <00> <80> <8140> <9ffc> endcodespacerange";
        assert!(!parse_cid_cmap(mixed).all_codes_two_byte);
    }

    #[test]
    fn test_parse_bfchar_single() {
        let data = b"beginbfchar\n<0041> <0041>\nendbfchar";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
    }

    #[test]
    fn test_parse_bfchar_multiple() {
        let data = b"beginbfchar\n<0041> <0041>\n<0042> <0042>\n<0043> <0043>\nendbfchar";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
        assert_eq!(cmap.get(&0x42).as_deref(), Some("B"));
        assert_eq!(cmap.get(&0x43).as_deref(), Some("C"));
    }

    #[test]
    fn a_bfrange_array_written_over_several_lines_is_read_whole() {
        // §9.10.3: a bfrange destination may be an array of strings, one per
        // code. A CMap is PostScript and its line breaks are white space, so
        // an array whose elements stand on lines of their own is one entry.
        let data = b"beginbfrange\n<0010> <0012> [\n<0041>\n<00660069>\n<0043>\n]\nendbfrange";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x10).as_deref(), Some("A"));
        assert_eq!(cmap.get(&0x11).as_deref(), Some("fi"));
        assert_eq!(cmap.get(&0x12).as_deref(), Some("C"));
    }

    #[test]
    fn bfrange_entries_written_on_one_line_are_all_read() {
        // A CMap is PostScript; its whitespace is not significant. One
        // typesetter's export puts a hundred entries on one line and glues
        // the first to the operator.
        let data = b"1 begincodespacerange <0000> <ffff> endcodespacerange\
                     3 beginbfrange<0bb9> <0bb9> <788d><0bba> <0bba> <7231><0bbe> <0bbe> <5b89>endbfrange";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x0bb9).as_deref(), Some("\u{788d}"));
        assert_eq!(cmap.get(&0x0bba).as_deref(), Some("\u{7231}"), "second entry on the line");
        assert_eq!(cmap.get(&0x0bbe).as_deref(), Some("\u{5b89}"), "third entry on the line");
        assert_eq!(cmap.code_width, 2);
    }

    #[test]
    fn bfrange_entry_broken_across_lines_is_one_entry() {
        let data = b"beginbfrange\n<0100>\n<0102>\n<0041>\nendbfrange";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x100).as_deref(), Some("A"));
        assert_eq!(cmap.get(&0x102).as_deref(), Some("C"));
    }

    #[test]
    fn bfrange_array_entries_on_one_line_are_all_read() {
        let data = b"beginbfrange <0001> <0002> [<0041> <0042>] <0003> <0003> [<0043>] endbfrange";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&1).as_deref(), Some("A"));
        assert_eq!(cmap.get(&2).as_deref(), Some("B"));
        assert_eq!(cmap.get(&3).as_deref(), Some("C"), "second array entry on the line");
    }

    #[test]
    fn bfchar_pair_broken_across_lines_is_one_pair() {
        let data = b"beginbfchar\n<0041>\n<0061>\n<0042> <0062>\nendbfchar";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x41).as_deref(), Some("a"));
        assert_eq!(cmap.get(&0x42).as_deref(), Some("b"));
    }

    #[test]
    fn test_large_bfrange_compresses_and_resolves() {
        // A 513-code contiguous range collapses into `ranges`, leaving `chars`
        // empty, and still resolves via computed range lookup.
        let data = b"beginbfrange\n<0100> <0300> <0500>\nendbfrange";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert!(!cmap.ranges.is_empty(), "large contiguous range should compress");
        assert!(cmap.chars.is_empty(), "compressed codes should leave `chars`");
        assert_eq!(cmap.get(&0x100).as_deref(), Some("\u{0500}"));
        assert_eq!(cmap.get(&0x300).as_deref(), Some("\u{0700}"));
        assert_eq!(cmap.get(&0x0FF), None);
        assert_eq!(cmap.get(&0x301), None);
    }

    #[test]
    fn test_bfchar_override_survives_range_compression() {
        // A bfchar after a bfrange wins for that code (§9.10.3); compression must
        // not swallow it (it breaks contiguity and stays in `chars`).
        let data = b"beginbfrange\n<0100> <0300> <0500>\nendbfrange\n\
                     beginbfchar\n<0200> <0041>\nendbfchar";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x200).as_deref(), Some("A"), "later bfchar must win");
        assert_eq!(cmap.get(&0x1FF).as_deref(), Some("\u{05FF}"));
        assert_eq!(cmap.get(&0x201).as_deref(), Some("\u{0601}"));
    }

    #[test]
    fn test_parse_bfchar_non_ascii() {
        let data = b"beginbfchar\n<00E9> <00E9>\nendbfchar"; // é
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0xE9).as_deref(), Some("é"));
    }

    #[test]
    fn test_parse_bfrange_simple() {
        let data = b"beginbfrange\n<0041> <0043> <0041>\nendbfrange";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
        assert_eq!(cmap.get(&0x42).as_deref(), Some("B"));
        assert_eq!(cmap.get(&0x43).as_deref(), Some("C"));
    }

    #[test]
    fn test_parse_bfrange_ascii_printable() {
        let data = b"beginbfrange\n<0020> <007E> <0020>\nendbfrange";
        let cmap = parse_tounicode_cmap(data).unwrap();

        // Check space
        assert_eq!(cmap.get(&0x20).as_deref(), Some(" "));
        // Check '0'
        assert_eq!(cmap.get(&0x30).as_deref(), Some("0"));
        // Check 'A'
        assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
        // Check 'z'
        assert_eq!(cmap.get(&0x7A).as_deref(), Some("z"));
        // Check '~'
        assert_eq!(cmap.get(&0x7E).as_deref(), Some("~"));
    }

    #[test]
    fn test_parse_mixed_bfchar_bfrange() {
        let data = b"beginbfchar\n<0041> <0058>\nendbfchar\nbeginbfrange\n<0042> <0044> <0042>\nendbfrange";
        let cmap = parse_tounicode_cmap(data).unwrap();

        assert_eq!(cmap.get(&0x41).as_deref(), Some("X")); // Custom mapping
        assert_eq!(cmap.get(&0x42).as_deref(), Some("B")); // Range mapping
        assert_eq!(cmap.get(&0x43).as_deref(), Some("C"));
        assert_eq!(cmap.get(&0x44).as_deref(), Some("D"));
    }

    #[test]
    fn test_parse_empty_cmap() {
        let data = b"";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert!(cmap.is_empty());
    }

    #[test]
    fn test_parse_cmap_with_whitespace() {
        let data = b"beginbfchar\n  <0041>    <0041>  \n  <0042>  <0042>\nendbfchar";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
        assert_eq!(cmap.get(&0x42).as_deref(), Some("B"));
    }

    #[test]
    fn test_parse_bfchar_line() {
        assert_eq!(parse_bfchar_line("<0041> <0041>"), vec![(0x41, "A".to_string())]);
        assert_eq!(parse_bfchar_line("<00E9> <00E9>"), vec![(0xE9, "é".to_string())]);
        assert!(parse_bfchar_line("invalid line").is_empty());
    }

    #[test]
    fn test_parse_bfchar_multiple_pairs_per_line() {
        let result = parse_bfchar_line("<01> <0041> <02> <0042> <03> <0043>");
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], (0x01, "A".to_string()));
        assert_eq!(result[1], (0x02, "B".to_string()));
        assert_eq!(result[2], (0x03, "C".to_string()));
    }

    #[test]
    fn test_a_notdefrange_destination_that_is_not_hex_maps_nothing() {
        assert_eq!(
            parse_notdefrange_line("<0001> <0002> <FFFD>", 16),
            Some(vec![(1, "\u{FFFD}".to_string()), (2, "\u{FFFD}".to_string())])
        );
        for bad in [
            "<0001> <0002> <+FFD>",
            "<0001> <0002> <FF\u{FFFD}D>",
            "<0001> <0002> <\u{A0}FFFD>",
        ] {
            assert_eq!(parse_notdefrange_line(bad, 16), None, "{bad:?}");
        }
    }

    #[test]
    fn test_pdf_white_space_inside_a_hex_string_is_ignored_and_other_space_is_not() {
        assert_eq!(hex_digits("00 4\n1\t\r\x0c\0"), Some("0041".to_string()));
        assert_eq!(hex_digits("00\u{A0}41"), None);
        assert_eq!(hex_digits("00\u{3000}41"), None);
        assert_eq!(hex_digits(""), Some(String::new()));
    }

    /// §9.7.6.2–3: a four-byte codespace is four bytes long, and notdef
    /// mappings give the CID of a code no character mapping covers.
    #[test]
    fn test_cid_cmap_four_byte_codespace_and_notdef() {
        let map = parse_cid_cmap(
            b"1 begincodespacerange <00000000> <FFFFFFFF> endcodespacerange \
              1 begincidrange <00000041> <0000005A> 34 endcidrange \
              1 beginnotdefrange <00000000> <0000001F> 1 endnotdefrange \
              1 beginnotdefchar <00000060> 2 endnotdefchar",
        );
        assert!(!map.all_codes_two_byte, "four bytes is not two");
        assert_eq!(map.code_len_at(&[0, 0, 0, 0x41]), 4);
        assert_eq!(map.cid(0x41), Some(34));
        assert_eq!(map.cid(0x05), None);
        assert_eq!(map.notdef_cid(0x05), Some(1));
        assert_eq!(map.notdef_cid(0x60), Some(2));
        assert_eq!(map.notdef_cid(0x61), None);
    }

    /// A CMap of many wide ranges is expanded only as far as its budget:
    /// the mappings stop at the budget, and no range is built past it.
    #[test]
    fn test_tounicode_expansion_stops_at_its_budget() {
        let mut data = String::from("1 begincodespacerange <0000> <FFFF> endcodespacerange\n");
        data.push_str("100 beginbfrange\n");
        for _ in 0..100 {
            data.push_str("<0000> <FFFF> <0041>\n");
        }
        data.push_str("endbfrange\n");
        let started = crate::test_clock::thread_cpu();
        let cmap = parse_tounicode_cmap(data.as_bytes()).unwrap();
        assert!(cmap.len() <= 0x10000, "one code space's worth: {}", cmap.len());
        assert!(
            crate::test_clock::thread_cpu().saturating_sub(started)
                < std::time::Duration::from_secs(20)
        );
    }

    /// Overlapping notdef ranges: the lookup finds a covering range however
    /// they are ordered and nested.
    #[test]
    fn test_notdef_lookup_with_overlapping_ranges() {
        let map = parse_cid_cmap(
            b"1 begincodespacerange <00> <FF> endcodespacerange \
              3 beginnotdefrange <00> <FF> 1 <10> <1F> 2 <40> <41> 3 endnotdefrange",
        );
        assert!(map.notdef_cid(0x05).is_some());
        assert!(map.notdef_cid(0x15).is_some());
        assert!(map.notdef_cid(0x80).is_some(), "only the wide range reaches 0x80");
        assert_eq!(map.notdef_cid(0x80), Some(1));
        assert_eq!(map.notdef_cid(0x41), Some(3));
    }

    #[test]
    fn test_bfrange_maps_every_code_of_a_wide_range() {
        // §9.10.3: every code maps, past the first 10 001 too.
        let m = parse_bfrange_line("<4E00> <9FA5> <4E00>").unwrap();
        assert_eq!(m.len(), 0x9FA5 - 0x4E00 + 1);
        assert_eq!(m.last(), Some(&(0x9FA5, "\u{9FA5}".to_string())));
        // A reversed range maps nothing.
        assert!(parse_bfrange_line("<0058> <0041> <0058>")
            .unwrap_or_default()
            .is_empty());
        // A range wider than every two-byte code is cut there.
        // (Destinations in the surrogate block have no character and are
        // left out.)
        let m = parse_bfrange_line("<00000000> <FFFFFFFF> <0041>").unwrap();
        assert_eq!(m.last().map(|e| e.0), Some(MAX_RANGE_CODES - 1));
    }

    #[test]
    fn test_parse_bfrange_line() {
        let result = parse_bfrange_line("<0041> <0043> <0041>").unwrap();
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], (0x41, "A".to_string()));
        assert_eq!(result[1], (0x42, "B".to_string()));
        assert_eq!(result[2], (0x43, "C".to_string()));
    }

    /// An eight-digit destination is two UTF-16 units: two BMP characters,
    /// counted up in the last one, or a surrogate pair; a zero first unit
    /// is padding.
    #[test]
    fn test_eight_digit_bfrange_destination_is_two_units() {
        let pairs = |line| parse_bfrange_line(line).unwrap();
        assert_eq!(
            pairs("<0041> <0043> <00660066>"),
            vec![
                (0x41, "ff".into()),
                (0x42, "fg".into()),
                (0x43, "fh".into())
            ]
        );
        assert_eq!(pairs("<0041> <0041> <00010041>"), vec![(0x41, "\u{1}A".into())]);
        assert_eq!(
            pairs("<0050> <0051> <D835DC00>"),
            vec![(0x50, "\u{1D400}".into()), (0x51, "\u{1D401}".into())]
        );
        assert_eq!(pairs("<0041> <0042> <00000041>"), vec![(0x41, "A".into()), (0x42, "B".into())]);
        assert_eq!(decode_utf16_surrogate_pair(0x0066_0069).as_deref(), Some("fi"));
    }

    #[test]
    fn test_parse_bfrange_line_single_char() {
        let result = parse_bfrange_line("<0041> <0041> <0041>").unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], (0x41, "A".to_string()));
    }

    #[test]
    fn test_parse_bfrange_line_invalid() {
        assert!(parse_bfrange_line("invalid").is_none());
    }

    #[test]
    fn test_extract_sections() {
        let content =
            "before\nbeginbfchar\ndata1\nendbfchar\nmiddle\nbeginbfchar\ndata2\nendbfchar\nafter";
        let sections = extract_sections(content, "beginbfchar", "endbfchar");
        assert_eq!(sections.len(), 2);
        assert!(sections[0].contains("data1"));
        assert!(sections[1].contains("data2"));
    }

    #[test]
    fn test_extract_sections_none() {
        let content = "no sections here";
        let sections = extract_sections(content, "beginbfchar", "endbfchar");
        assert_eq!(sections.len(), 0);
    }

    #[test]
    fn test_parse_cid_to_unicode() {
        let data = b"beginbfchar\n<0041> <0041>\nendbfchar";
        let cmap = parse_cid_to_unicode(data).unwrap();
        assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
    }

    #[test]
    fn test_parse_hex_case_insensitive() {
        let data = b"beginbfchar\n<00aB> <00Ab>\nendbfchar";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0xAB).as_deref(), Some("«"));
    }

    #[test]
    fn test_parse_multiple_sections() {
        let data = b"beginbfchar\n<0041> <0041>\nendbfchar\nbeginbfchar\n<0042> <0042>\nendbfchar";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.len(), 2);
        assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
        assert_eq!(cmap.get(&0x42).as_deref(), Some("B"));
    }

    #[test]
    fn test_parse_bfchar_ligature() {
        // Test single glyph to multiple characters (ligature expansion)
        let data = b"beginbfchar\n<000C> <00660069>\nendbfchar"; // fi ligature
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x0C).as_deref(), Some("fi"));
    }

    #[test]
    fn test_parse_bfchar_multiple_ligatures() {
        // Test multiple ligature mappings
        let data =
            b"beginbfchar\n<000B> <00660066>\n<000C> <00660069>\n<000D> <0066006C>\nendbfchar";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x0B).as_deref(), Some("ff")); // ff
        assert_eq!(cmap.get(&0x0C).as_deref(), Some("fi")); // fi
        assert_eq!(cmap.get(&0x0D).as_deref(), Some("fl")); // fl
    }

    /// The array form of `bfrange` computed `end - start + 1` and `start + i`
    /// unchecked, as the sequential form no longer did: a reversed range
    /// underflowed and `<00000000> <FFFFFFFF>` overflowed the `+ 1`.
    #[test]
    fn test_a_reversed_bfrange_array_maps_nothing() {
        assert!(parse_bfrange_line("<0005> <0001> [<0041> <0042>]").is_none_or(|m| m.is_empty()));
    }

    #[test]
    fn test_a_full_width_bfrange_array_maps_only_its_entries() {
        let m = parse_bfrange_line("<00000000> <FFFFFFFF> [<0041> <0042>]").unwrap();
        assert_eq!(m, vec![(0, "A".to_string()), (1, "B".to_string())]);
    }

    #[test]
    fn test_a_bfrange_array_ending_at_the_last_code_stops_there() {
        let m = parse_bfrange_line("<FFFFFFFE> <FFFFFFFF> [<0041> <0042> <0043>]").unwrap();
        assert_eq!(
            m,
            vec![
                (0xFFFF_FFFE, "A".to_string()),
                (0xFFFF_FFFF, "B".to_string())
            ]
        );
    }

    #[test]
    fn test_parse_bfrange_array_ligatures() {
        // Test bfrange with array format containing ligature mappings
        // Example from PDF spec: <005F> <0061> [<00660066> <00660069> <00660066006C>]
        let data =
            b"beginbfrange\n<005F> <0061> [<00660066> <00660069> <00660066006C>]\nendbfrange";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x5F).as_deref(), Some("ff")); // code 0x5F -> "ff"
        assert_eq!(cmap.get(&0x60).as_deref(), Some("fi")); // code 0x60 -> "fi"
        assert_eq!(cmap.get(&0x61).as_deref(), Some("ffl")); // code 0x61 -> "ffl"
    }

    #[test]
    fn test_parse_bfrange_array_mixed() {
        // Test bfrange with array containing both single and multi-character mappings
        let data = b"beginbfrange\n<0010> <0012> [<0041> <00660069> <0043>]\nendbfrange";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.get(&0x10).as_deref(), Some("A")); // code 0x10 -> "A"
        assert_eq!(cmap.get(&0x11).as_deref(), Some("fi")); // code 0x11 -> "fi"
        assert_eq!(cmap.get(&0x12).as_deref(), Some("C")); // code 0x12 -> "C"
    }

    #[test]
    fn test_parse_zekat_cmap() {
        let cmap_data = r#"
/CIDInit /ProcSet findresource begin
19 dict begin
begincmap
/CIDSystemInfo
<< /Registry (Adobe)
/Ordering (UCS)
/Supplement 0
>> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfrange
<0003> <0004> <0020>
endbfrange
3 beginbfchar
<000F> <002C>
<0011> <002E>
<0024> <0041>
endbfchar
1 beginbfrange
<0027> <0029> <0044>
endbfrange
2 beginbfchar
<002C> <0049>
<002E> <004B>
endbfchar
2 beginbfrange
<0030> <0032> <004D>
<0035> <0037> <0052>
endbfrange
2 beginbfchar
<0039> <0056>
<003D> <005A>
endbfchar
5 beginbfrange
<0044> <0048> <0061>
<004A> <004C> <0067>
<004E> <0053> <006B>
<0055> <0059> <0072>
<005C> <005D> <0079>
endbfrange
5 beginbfchar
<006B> <00E2>
<006F> <00E7>
<007C> <00F6>
<0081> <00FC>
<00AB> <2026>
endbfchar
1 beginbfrange
<00B3> <00B4> <201C>
endbfrange
4 beginbfchar
<00C6> <00C2>
<00D5> <0131>
<00F7> <011F>
<00FA> <015F>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end
"#
        .as_bytes();

        let cmap = parse_tounicode_cmap(cmap_data).expect("Failed to parse CMap");

        // Letters at their offset codes
        assert_eq!(cmap.get(&0x3D).as_deref(), Some("Z"));
        assert_eq!(cmap.get(&0x24).as_deref(), Some("A"));
        assert_eq!(cmap.get(&0xC6).as_deref(), Some("\u{00C2}")); // Â
    }

    /// `/WMode 1 def` on a CMap stream marks the font as vertical writing,
    /// even when the CMap name does not advertise a `-V` suffix. This is the
    /// authoritative signal per ISO 32000-1 §9.7.5.4 and is required for
    /// embedded CMap streams used by tategaki layouts where the writer keeps
    /// a horizontal-shaped CMap name but flips the writing mode internally.
    #[test]
    fn test_parse_wmode_vertical() {
        let data = b"\
/CIDInit /ProcSet findresource begin
12 dict begin
begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /Adobe-Identity-UCS def
/CMapType 2 def
/WMode 1 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0041> <0041>
endbfchar
endcmap
CMapName currentdict /CMap defineresource pop
end
end
";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.wmode, 1, "explicit /WMode 1 def must set vertical writing");
        // Sanity: rest of the CMap still parses correctly.
        assert_eq!(cmap.get(&0x41).as_deref(), Some("A"));
        assert_eq!(cmap.code_width, 2);
    }

    /// Default WMode is `0` (horizontal) when the directive is absent. Most
    /// ToUnicode CMaps for horizontal text omit `/WMode` entirely; this
    /// guards the dominant code path.
    #[test]
    fn test_parse_wmode_default_horizontal() {
        let data = b"beginbfchar\n<0041> <0041>\nendbfchar";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.wmode, 0, "missing /WMode must default to horizontal");
    }

    /// `/WMode 0 def` is a no-op but must be parsed without warning.
    #[test]
    fn test_parse_wmode_explicit_horizontal() {
        let data = b"\
begincmap
/WMode 0 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0041> <0041>
endbfchar
endcmap
";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.wmode, 0);
    }

    /// M5: a `/WMode N def` directive that lives inside a PostScript
    /// comment (`%` to end-of-line, §3.3.1) must NOT flip the writing
    /// mode. Without comment-stripping, this commented-out producer
    /// debug line would silently switch a horizontal CMap to vertical.
    #[test]
    fn test_parse_wmode_ignored_inside_postscript_comment() {
        // First-line commented-out directive — must be ignored.
        let data = b"\
begincmap
% /WMode 1 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0041> <0041>
endbfchar
endcmap
";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.wmode, 0, "/WMode 1 def inside a PostScript comment must be ignored");
    }

    /// M5 corollary: a legitimate `/WMode 1 def` on a later line is
    /// still picked up even when an earlier line carries an unrelated
    /// comment.
    #[test]
    fn test_parse_wmode_after_comment_still_seen() {
        let data = b"\
begincmap
% some prologue comment unrelated to wmode
/WMode 1 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0041> <0041>
endbfchar
endcmap
";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(cmap.wmode, 1);
    }

    /// M6: a non-standard `/WMode 2 def` must NOT silently flip writing
    /// mode; the spec only defines 0 and 1 (§9.7.5.4). Parser returns
    /// None (callers fall back to horizontal default) and emits a warn
    /// log so producer bugs are diagnosable.
    #[test]
    fn test_parse_wmode_non_standard_value_falls_back() {
        let data = b"\
begincmap
/WMode 2 def
1 begincodespacerange
<0000> <FFFF>
endcodespacerange
1 beginbfchar
<0041> <0041>
endbfchar
endcmap
";
        let cmap = parse_tounicode_cmap(data).unwrap();
        assert_eq!(
            cmap.wmode, 0,
            "/WMode 2 def is non-standard; parser must fall back to horizontal"
        );
    }

    /// The fields of a CID CMap in a fixed order, for comparing two maps.
    fn cid_cmap_fields(m: &CidCMap) -> String {
        let mut chars: Vec<_> = m.chars.iter().map(|(k, v)| (*k, *v)).collect();
        chars.sort_unstable();
        format!(
            "{chars:?}|{:?}|{}|{}|{:?}|{:?}|{:?}|{:?}|{}|{}",
            m.ranges,
            m.code_width,
            m.all_codes_two_byte,
            m.codespaces,
            m.notdef,
            m.notdef_reach,
            m.predefined,
            m.notdef_cut,
            m.base.is_some(),
        )
    }

    /// The scanner that reads `cidrange`, `cidchar`, `notdef…` and codespace
    /// entries builds the same map the regular-expression reader built, on
    /// well-formed programs and on generated malformed ones: stray brackets,
    /// non-hex characters inside `<…>`, white space inside codes, digits of
    /// other scripts and numerals that are no decimal digits (superscripts,
    /// fractions, Roman numerals, circled digits) after a CID, codes and
    /// CIDs past their range, sections left open.
    #[test]
    fn test_the_cid_cmap_scanner_reads_what_the_regex_reader_read() {
        let mut cases: Vec<String> = vec![
            "begincodespacerange <00> <FF> endcodespacerange".into(),
            "begincodespacerange <0000> <FFFF> endcodespacerange \
             begincidrange <0000> <00FF> 1 <0100> <01FF> 300 endcidrange \
             begincidchar <0041> 65 <0042> 70000 endcidchar"
                .into(),
            "begincodespacerange <00> <80> <8140> <FFFF> endcodespacerange \
             begincidrange <0 0> <0 F> 10 endcidrange \
             beginnotdefrange <00> <1F> 1 endnotdefrange \
             beginnotdefchar <7F> 2 endnotdefchar"
                .into(),
            "begincidrange <00> <0G> 5 <10> <1F> 7 endcidrange".into(),
            "begincidchar <<41> 3 <42> x <43> \u{663} <44>\u{a0}9 endcidchar".into(),
            "begincidrange <20> <10> 1 <30> <40> endcidrange <50> <60> 2".into(),
            "begincodespacerange <0000> foo <FFFF> <00> <FF> endcodespacerange".into(),
            "begincidchar <123456789> 1 <41> 65536 endcidchar".into(),
            "begincidchar <41> 12\u{b3} endcidchar".into(),
            "begincidrange <41> <42> 7\u{bd} <43> <44> 3\u{2163} endcidrange".into(),
            "begincidchar <41> 1\u{2460} <42> 4\u{663} <43> \u{967}2 endcidchar".into(),
        ];
        let pieces = [
            "<",
            ">",
            "00",
            "0A",
            "ff",
            "FFFF",
            "8140",
            " ",
            "\n",
            "\t",
            "1",
            "12",
            "65535",
            "70000",
            "x",
            "<<",
            ">>",
            "\u{663}",
            "\u{967}",
            "\u{b3}",
            "\u{b2}",
            "\u{bd}",
            "\u{2163}",
            "\u{2460}",
            "\u{a0}",
            "[",
            "]",
            "begincidrange",
            "endcidrange",
            "begincidchar",
            "endcidchar",
            "begincodespacerange",
            "endcodespacerange",
            "beginnotdefrange",
            "endnotdefrange",
            "beginnotdefchar",
            "endnotdefchar",
        ];
        let mut state: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        for _ in 0..4000 {
            let len = 4 + next(80);
            cases.push((0..len).map(|_| pieces[next(pieces.len())]).collect());
        }
        for case in &cases {
            assert_eq!(
                cid_cmap_fields(&parse_cid_cmap(case.as_bytes())),
                cid_cmap_fields(&parse_cid_cmap_regex(case.as_bytes())),
                "{case:?}"
            );
        }
    }

    /// A section of hundreds of thousands of `<`, with and without a `>`
    /// after them, is read in time linear in its length.
    #[test]
    fn test_a_section_of_open_brackets_is_read_in_linear_time() {
        let opens = "<".repeat(400_000);
        for tail in ["", ">", "> x", "> <", "<41"] {
            for section in ["codespacerange", "cidrange", "cidchar"] {
                let program = format!("begin{section} {opens}{tail} end{section}");
                let started = std::time::Instant::now();
                let _ = parse_cid_cmap(program.as_bytes());
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(5),
                    "{section} {tail:?}: {:?}",
                    started.elapsed()
                );
            }
        }
    }

    /// The fields of a ToUnicode CMap in a fixed order, for comparing two
    /// maps.
    fn tounicode_fields(m: &CMap) -> String {
        let mut chars: Vec<_> = m.chars.iter().map(|(k, v)| (*k, v.clone())).collect();
        chars.sort_unstable();
        format!(
            "{chars:?}|{:?}|{:?}|{}|{}|{}",
            m.ranges, m.notdef_ranges, m.code_width, m.wmode, m.cut
        )
    }

    /// `/WMode` as the reader found it with a regular expression, comments
    /// stripped from every stream.
    fn wmode_by_regex(content: &str) -> Option<u8> {
        let cleaned: String = content
            .lines()
            .map(|line| match line.find('%') {
                Some(idx) => &line[..idx],
                None => line,
            })
            .collect::<Vec<_>>()
            .join("\n");
        match CMapRegexOracle::wmode_digits(&cleaned)?
            .parse::<u32>()
            .ok()?
        {
            0 => Some(0),
            1 => Some(1),
            _ => None,
        }
    }

    /// Programs for the reader oracles: hand-written ones, then `count`
    /// generated from `pieces` with a fixed seed.
    fn generated_programs(seed: u64, pieces: &[&str], count: usize) -> Vec<String> {
        let mut state = seed;
        let mut next = move |n: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % n as u64) as usize
        };
        (0..count)
            .map(|_| {
                let len = 4 + next(90);
                (0..len).map(|_| pieces[next(pieces.len())]).collect()
            })
            .collect()
    }

    /// The scanner that reads a ToUnicode CMap — codespace widths, `bfchar`,
    /// `bfrange` in both forms, `notdefrange` and `/WMode` — builds the map
    /// the regular-expression reader built, on well-formed programs and on
    /// generated malformed ones: stray and nested brackets, arrays left
    /// open or empty, words for destinations, white space of other scripts,
    /// comments, sections left open.
    #[test]
    fn test_the_tounicode_scanner_reads_what_the_regex_reader_read() {
        let mut cases: Vec<String> = vec![
            "begincodespacerange <00> <FF> endcodespacerange beginbfchar <41> <0041> \
             endbfchar"
                .into(),
            "begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n2 beginbfchar\n<01> \
             <0041><02> <00660066>\nendbfchar\nbeginbfrange <10> <12> [<0061> <0062> <0063>] \
             <20> <22> <0030> <30> <31> [<> <0041>] <40> <41> [ ] endbfrange"
                .into(),
            "/WMode 1 def beginbfrange <00> <02> <D835DF0C> endbfrange".into(),
            "% /WMode 1 def\n/WMode\t0  def beginbfchar <41> <space> <42> <Tab> endbfchar".into(),
            "beginnotdefrange <00> <1F> <FFFD> <20> <21> <space> endnotdefrange".into(),
            "beginbfrange <0 1> <0 3> [<00 41> <0042>\n<0043>] <<50> <51> <0050> endbfrange".into(),
            "beginbfrange <60> <62> [<0061> <0062> endbfrange beginbfrange <70> <71> \
             <0070> endbfrange"
                .into(),
            "beginbfchar <41>\u{a0}<0041> <42>\u{2028}<0042> <4\u{663}> <0043> endbfchar".into(),
            "beginbfrange <00> <01> [<0041>]] <02> <03> [[<0041> <0042>] endbfrange".into(),
        ];
        let pieces = [
            "<",
            ">",
            "<>",
            "[",
            "]",
            "00",
            "01",
            "1F",
            "41",
            "0041",
            "0062",
            "01FF",
            "D835",
            "DF0C",
            "00660066",
            "space",
            "Tab",
            "x",
            " ",
            "  ",
            "\n",
            "\r\n",
            "\t",
            "\u{a0}",
            "\u{2028}",
            "\u{663}",
            "%",
            "/WMode",
            "0",
            "1",
            "2",
            "def",
            "beginbfchar",
            "endbfchar",
            "beginbfrange",
            "endbfrange",
            "beginnotdefrange",
            "endnotdefrange",
            "begincodespacerange",
            "endcodespacerange",
        ];
        cases.extend(generated_programs(0x9e37_79b9_7f4a_7c15, &pieces, 4000));
        for case in &cases {
            let scanned = parse_tounicode_with::<CMapScanner>(case.as_bytes()).unwrap();
            let matched = parse_tounicode_with::<CMapRegexOracle>(case.as_bytes()).unwrap();
            assert_eq!(tounicode_fields(&scanned), tounicode_fields(&matched), "{case:?}");
            assert_eq!(parse_wmode_directive_public(case), wmode_by_regex(case), "{case:?}");
        }
    }

    /// The `usecmap` operand is found where the regular expression found it:
    /// the first name followed by white space and the whole word, whatever
    /// script the characters around it are in.
    #[test]
    fn test_the_usecmap_scanner_finds_what_the_regex_found() {
        let mut cases: Vec<String> = vec![
            "/90ms-RKSJ-H usecmap".into(),
            "/CMapName /Custom def /Base-H\nusecmap begincmap".into(),
            "/A usecmapX /B usecmap".into(),
            "/A usecmap_ /B usecmap\u{301} /C usecmap\u{b2}".into(),
            "//A  usecmap".into(),
            "/A(usecmap /B usecmap(".into(),
            "/\u{e9}t\u{e9}\u{a0}usecmap".into(),
        ];
        let pieces = [
            "/", "A", "Base-H", "\u{e9}", " ", "\n", "\u{a0}", "usecmap", "usecmap", "X", "_",
            "\u{301}", "\u{b2}", "\u{663}", "(", ")", "<", ">", "[", "]", ".", "\u{2028}",
        ];
        cases.extend(generated_programs(0x2545_f491_4f6c_dd1d, &pieces, 4000));
        for case in &cases {
            assert_eq!(
                usecmap_operand(case.as_bytes()),
                usecmap_operand_regex(case.as_bytes()),
                "{case:?}"
            );
        }
    }

    /// A `bfrange` or `bfchar` section of hundreds of thousands of `<`, or
    /// of entries whose arrays are never closed, is read in time linear in
    /// its length.
    #[test]
    fn test_a_tounicode_section_of_open_brackets_is_read_in_linear_time() {
        let opens = "<".repeat(400_000);
        let unclosed = "<00> <01> [".repeat(100_000);
        for body in [
            opens.clone(),
            format!("{opens}>"),
            format!("{opens}> <"),
            unclosed,
        ] {
            for section in ["bfrange", "bfchar", "notdefrange", "codespacerange"] {
                let program = format!("begin{section} {body} end{section}");
                let started = std::time::Instant::now();
                let _ = parse_tounicode_cmap(program.as_bytes());
                assert!(
                    started.elapsed() < std::time::Duration::from_secs(5),
                    "{section}: {:?}",
                    started.elapsed()
                );
            }
        }
    }

    /// The code readers that work on characters give what the string
    /// readers they replaced gave, on generated strings of hex digits,
    /// white space of both kinds, signs and other characters.
    #[test]
    fn test_hex_codes_read_from_characters_match_the_string_readers() {
        let pieces = [
            "0", "7", "9", "a", "F", "f", "1F", " ", "\t", "\n", "\u{a0}", "\u{2028}", "+", "-",
            "x", "\u{663}", "FFFFFFFF", "1", "\0", "\x0c",
        ];
        let strings = generated_programs(0x1234_5678_9abc_def1, &pieces, 20_000);
        for h in strings
            .iter()
            .map(|s| s.chars().take(12).collect::<String>())
        {
            let h = h.as_str();
            assert_eq!(
                hex_code(h),
                hex_digits(h).and_then(|d| u32::from_str_radix(&d, 16).ok()),
                "{h:?}"
            );
            assert_eq!(
                spaced_hex_value(h),
                u32::from_str_radix(&h.replace(char::is_whitespace, ""), 16).ok(),
                "{h:?}"
            );
            assert_eq!(spaced_hex_len(h), h.replace(char::is_whitespace, "").len(), "{h:?}");
        }
    }
}
