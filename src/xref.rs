//! Cross-reference table parser.
//!
//! The xref table maps object numbers to byte offsets in the PDF file,
//! enabling random access to PDF objects.
//!
//! Supports both traditional xref tables (PDF 1.0-1.4) and
//! cross-reference streams (PDF 1.5+).

// Values read from the file enter here: a cast that truncates, wraps or drops
// a sign turns an out-of-range value into a plausible wrong one.
#![deny(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
use crate::error::{Error, Result};
use crate::object::Object;
use crate::parser::parse_object;
use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};

/// Cross-reference table entry type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XRefEntryType {
    /// Entry for a free object
    Free,
    /// Entry for an uncompressed object (traditional)
    Uncompressed,
    /// Entry for an object in an object stream (PDF 1.5+)
    Compressed,
}

/// Cross-reference table entry.
///
/// Each entry contains information about where to find an object.
/// Supports both traditional entries (byte offset) and compressed entries
/// (object stream reference).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XRefEntry {
    /// Type of entry
    pub entry_type: XRefEntryType,
    /// Byte offset (for uncompressed) or object stream number (for compressed)
    pub offset: u64,
    /// Generation number (for uncompressed) or index within stream (for compressed)
    pub generation: u16,
    /// Whether the object is in use (for traditional entries only)
    pub in_use: bool,
}

impl XRefEntry {
    /// Create a new cross-reference entry (traditional format).
    pub fn new(offset: u64, generation: u16, in_use: bool) -> Self {
        Self {
            entry_type: if in_use {
                XRefEntryType::Uncompressed
            } else {
                XRefEntryType::Free
            },
            offset,
            generation,
            in_use,
        }
    }

    /// Create a new uncompressed entry.
    pub fn uncompressed(offset: u64, generation: u16) -> Self {
        Self {
            entry_type: XRefEntryType::Uncompressed,
            offset,
            generation,
            in_use: true,
        }
    }

    /// Create a new compressed entry (object in object stream).
    pub fn compressed(stream_obj_num: u64, index_in_stream: u16) -> Self {
        Self {
            entry_type: XRefEntryType::Compressed,
            offset: stream_obj_num,
            generation: index_in_stream,
            in_use: true,
        }
    }

    /// The index of an object whose place in its stream is not known: of several with its
    /// number, the last that can be read is it.
    pub(crate) const NO_INDEX: u16 = u16::MAX;

    /// Create a new free entry.
    pub fn free(next_free: u64, generation: u16) -> Self {
        Self {
            entry_type: XRefEntryType::Free,
            offset: next_free,
            generation,
            in_use: false,
        }
    }
}

/// Cross-reference table that maps object numbers to their locations.
#[derive(Debug, Clone)]
pub struct CrossRefTable {
    pub(crate) entries: HashMap<u32, XRefEntry>,
    /// Trailer dictionary (for xref streams, this is the stream dictionary)
    trailer: Option<HashMap<String, Object>>,
    /// Object numbers an incremental update freed: a newer section's free
    /// entry over an older section's in-use one. A free entry with no in-use
    /// one behind it may be a corrupt table's, and the reader still looks
    /// for the object's body.
    freed_by_update: std::collections::HashSet<u32>,
}

impl CrossRefTable {
    /// Create a new empty cross-reference table.
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            trailer: None,
            freed_by_update: std::collections::HashSet::new(),
        }
    }

    /// Set the trailer dictionary.
    pub fn set_trailer(&mut self, trailer: HashMap<String, Object>) {
        self.trailer = Some(trailer);
    }

    /// Get the trailer dictionary if present.
    pub fn trailer(&self) -> Option<&HashMap<String, Object>> {
        self.trailer.as_ref()
    }

    /// Add an entry to the cross-reference table.
    pub fn add_entry(&mut self, object_number: u32, entry: XRefEntry) {
        self.entries.insert(object_number, entry);
    }

    /// Get an entry by object number.
    pub fn get(&self, object_number: u32) -> Option<&XRefEntry> {
        self.entries.get(&object_number)
    }

    /// Check if an object exists in the xref table.
    pub fn contains(&self, object_number: u32) -> bool {
        self.entries.contains_key(&object_number)
    }

    /// Whether `object_number`'s entry is in use (an `n` entry or a compressed
    /// one, §7.5.4, §7.5.8.3), not free.
    pub fn is_in_use(&self, object_number: u32) -> bool {
        self.entries.get(&object_number).is_some_and(|e| e.in_use)
    }

    /// Get all object numbers in the table.
    pub fn all_object_numbers(&self) -> impl Iterator<Item = u32> + '_ {
        self.entries.keys().copied()
    }

    /// The `max` smallest **in-use** object numbers, ascending.
    ///
    /// `entries` is a `HashMap`, so iteration order is nondeterministic; a
    /// bounded scan over an arbitrary subset can miss the target. Selecting
    /// the smallest in-use numbers makes scans deterministic and prioritizes
    /// low-numbered live objects (where the Catalog conventionally lives).
    /// Free entries are excluded so a long low-numbered free list can't
    /// crowd the bounded set. A bounded max-heap keeps this O(n log max)
    /// time / O(max) memory rather than sorting all n on a pathological or
    /// maliciously sparse xref.
    pub(crate) fn smallest_object_numbers(&self, max: usize) -> Vec<u32> {
        if max == 0 {
            return Vec::new();
        }
        let mut heap: std::collections::BinaryHeap<u32> =
            std::collections::BinaryHeap::with_capacity(max + 1);
        // Only live objects are scan candidates. Traditional xref tables
        // store free entries (the free list); a file with more than `max`
        // low-numbered *free* objects would otherwise exhaust the bounded
        // candidate set before any live Catalog is even considered.
        #[expect(
            clippy::iter_over_hash_type,
            reason = "the bounded heap keeps the same smallest numbers in any visit order"
        )]
        for (&n, e) in self.entries.iter() {
            if !e.in_use {
                continue;
            }
            heap.push(n);
            if heap.len() > max {
                heap.pop(); // drop the current largest
            }
        }
        heap.into_sorted_vec()
    }

    /// Merge entries from another xref table.
    ///
    /// Entries in self override entries in other (for incremental updates).
    /// This is used when following /Prev pointers in the trailer.
    pub fn merge_from(&mut self, other: CrossRefTable) {
        // Add entries from other that don't exist in self
        #[expect(
            clippy::iter_over_hash_type,
            reason = "the keys are distinct, and an existing entry is never overwritten"
        )]
        for (obj_num, entry) in other.entries {
            match self.entries.get(&obj_num) {
                // A newer section frees what the older one had in use.
                Some(newer) if !newer.in_use && entry.in_use => {
                    self.freed_by_update.insert(obj_num);
                },
                Some(_) => {},
                None => {
                    self.entries.insert(obj_num, entry);
                },
            }
        }
        // A deletion further back stands while nothing newer defines the
        // number again.
        #[expect(clippy::iter_over_hash_type, reason = "a set union")]
        for obj_num in other.freed_by_update {
            if self.entries.get(&obj_num).is_none_or(|e| !e.in_use) {
                self.freed_by_update.insert(obj_num);
            }
        }

        // If self doesn't have a trailer but other does, use other's trailer
        if self.trailer.is_none() && other.trailer.is_some() {
            self.trailer = other.trailer;
        }
    }

    /// Merge a hybrid-reference file's `/XRefStm` supplement (§7.5.8.4). It
    /// belongs to the same revision as the classic table, whose entries for
    /// the objects it indexes are free by design — "hidden" objects, next
    /// generation 65535 — so an in-use entry of the stream replaces a free
    /// one of the table, and the table's in-use entries are kept.
    pub(crate) fn merge_supplement_from(&mut self, other: CrossRefTable) {
        #[expect(
            clippy::iter_over_hash_type,
            reason = "the keys are distinct, and each is decided on its own"
        )]
        for (obj_num, entry) in other.entries {
            match self.entries.entry(obj_num) {
                // A hidden object: the reader "shall look in the
                // cross-reference stream first ... and shall ignore the free
                // entry".
                std::collections::hash_map::Entry::Occupied(mut held)
                    if !held.get().in_use && entry.in_use =>
                {
                    held.insert(entry);
                },
                std::collections::hash_map::Entry::Occupied(_) => {},
                std::collections::hash_map::Entry::Vacant(slot) => {
                    slot.insert(entry);
                },
            }
        }
        if self.trailer.is_none() && other.trailer.is_some() {
            self.trailer = other.trailer;
        }
    }

    /// Whether an incremental update freed this object number: an older
    /// section of the chain had it in use and a newer one frees it.
    pub(crate) fn freed_by_update(&self, obj_num: u32) -> bool {
        self.freed_by_update.contains(&obj_num)
    }

    /// The objects that a later section of the file freed and that are free still, each with
    /// the generation its number takes next (§7.5.4).
    pub(crate) fn freed_objects(&self) -> impl Iterator<Item = (u32, u16)> + '_ {
        let freed = self.freed_by_update.iter();
        freed.filter_map(|id| {
            let entry = self.entries.get(id)?;
            (!entry.in_use).then_some((*id, entry.generation))
        })
    }

    /// Get the number of entries in the table.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Check if the table is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Shift all uncompressed entry offsets by a delta.
    ///
    /// Used when a PDF has garbage bytes prepended before `%PDF-`:
    /// the xref offsets are relative to the real start of the PDF data,
    /// but byte positions in the file are shifted by `header_offset`.
    pub fn shift_offsets(&mut self, delta: u64) {
        #[expect(
            clippy::iter_over_hash_type,
            reason = "each entry is shifted in place on its own"
        )]
        for entry in self.entries.values_mut() {
            if entry.in_use && entry.entry_type == XRefEntryType::Uncompressed {
                // An offset this close to the limit is wrong either way;
                // it stays wrong rather than wrapping round.
                entry.offset = entry.offset.saturating_add(delta);
            }
        }
    }
}

impl Default for CrossRefTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Find the byte offset of the xref table by scanning from the end of the file.
///
/// Searches for the "startxref" keyword in the last portion of the file,
/// then extracts the offset that follows it.
///
/// # Errors
///
/// Returns `Error::InvalidXref` if:
/// - The "startxref" keyword is not found
/// - The offset following "startxref" cannot be parsed
/// - The file is too small to contain a valid xref reference
pub fn find_xref_offset<R: Read + Seek>(reader: &mut R) -> Result<u64> {
    let file_size = reader.seek(SeekFrom::End(0))?;

    // GROW the tail window until `startxref` is found. A fixed 2 KB window assumes
    // the keyword sits close to the end of the file - and real producers break that
    // assumption constantly by PADDING the file after `%%EOF`:
    //
    //   gov.uscourts.ca2.*  192 KiB exactly, with **5,245 trailing NUL bytes**.
    //
    // Those are valid, readable PDFs (poppler and Acrobat open them), but the last
    // 2 KB is nothing but padding, so `startxref` is not in the window and the whole
    // document is rejected as InvalidXref - a TOTAL loss, not a degradation. Growing
    // the window costs nothing on a well-formed file (the first 2 KB read hits) and
    // recovers the padded ones.
    const WINDOWS: [u64; 5] = [2048, 16 * 1024, 128 * 1024, 1024 * 1024, u64::MAX];
    for &want in WINDOWS.iter() {
        let read_size = std::cmp::min(want, file_size);
        reader.seek(SeekFrom::End(-i64::try_from(read_size).unwrap_or(i64::MAX)))?;

        let mut buf = Vec::new();
        reader.take(read_size).read_to_end(&mut buf)?;
        crate::work::add(crate::work::Work::XrefBufferBytes, buf.capacity());

        // The offset is the number that follows the last keyword (§7.5.5), with
        // the white space and comments any tokens may have between them (§7.2.3);
        // the NULs a padded file leaves behind it are white space too.
        if let Some(pos) = memchr::memmem::rfind(&buf, b"startxref") {
            let digits = match crate::lexer::skip_ws(&buf[pos + 9..]) {
                Ok((rest, _)) => rest,
                Err(_) => return Err(Error::InvalidXref),
            };
            let length = digits.iter().take_while(|b| b.is_ascii_digit()).count();
            if length > 0 {
                return std::str::from_utf8(&digits[..length])
                    .ok()
                    .and_then(|digits| digits.parse().ok())
                    .ok_or(Error::InvalidXref);
            }
            // Keyword found but no offset after it - a wider window will not help.
            return Err(Error::InvalidXref);
        }

        // Whole file already scanned: the keyword genuinely is not there.
        if read_size == file_size {
            break;
        }
    }

    Err(Error::InvalidXref)
}

/// Parse the cross-reference table at the given byte offset.
///
/// Automatically detects whether this is a traditional xref table or
/// a cross-reference stream (PDF 1.5+) and parses accordingly.
///
/// # Errors
///
/// Returns `Error::InvalidXref` if parsing fails for both formats.
pub fn parse_xref<R: Read + Seek>(reader: &mut R, offset: u64) -> Result<CrossRefTable> {
    parse_xref_iterative(reader, offset, 0)
}

/// [`parse_xref`] for a file whose header stands at byte `header_offset`, and how many
/// bytes are to be added to the offsets that lead from section to section.
///
/// Byte offsets are counted from the header (§7.5.5, §7.5.8.4), but a file that was given
/// bytes in front of it and written again may count them from its own start. The section
/// `startxref` leads to tells which.
pub(crate) fn parse_xref_after_header<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    header_offset: u64,
) -> Result<(CrossRefTable, u64)> {
    let from_header = offset.checked_add(header_offset);
    if let Some(shifted) = from_header.filter(|_| header_offset > 0) {
        if is_section_at(reader, shifted)? {
            match parse_xref_iterative(reader, offset, header_offset) {
                Ok(xref) => return Ok((xref, header_offset)),
                Err(e) => log::debug!("no sections at offsets from the header: {e}"),
            }
        }
    }
    Ok((parse_xref_iterative(reader, offset, 0)?, 0))
}

/// Whether a cross-reference table or an object starts at `at`, white space aside.
fn is_section_at<R: Read + Seek>(reader: &mut R, at: u64) -> Result<bool> {
    const BYTES_OF_A_START: u64 = 64;
    reader.seek(SeekFrom::Start(at))?;
    let mut start = Vec::new();
    reader.take(BYTES_OF_A_START).read_to_end(&mut start)?;
    let start = start.trim_ascii_start();
    let mut words = start
        .split(u8::is_ascii_whitespace)
        .filter(|word| !word.is_empty());
    let is_number =
        |word: Option<&[u8]>| word.is_some_and(|word| word.iter().all(u8::is_ascii_digit));
    Ok(start.starts_with(b"xref")
        || (is_number(words.next())
            && is_number(words.next())
            && words.next().is_some_and(|word| word.starts_with(b"obj"))))
}

/// The direct `/Length` of the stream whose object starts `data` (Table 5).
///
/// `None` when the dictionary states none, is cut off, or names an object that
/// holds it: that object is found through the table this stream is read for.
fn find_stream_length(data: &[u8]) -> Option<usize> {
    let dictionary = memchr::memmem::find(data, b"<<")? + 2;
    let (_, dictionary) = crate::parser::parse_dictionary(&data[dictionary..], 0).ok()?;
    usize::try_from(dictionary.as_dict()?.get("Length")?.as_integer()?).ok()
}

/// Try to find the actual xref start near the given offset.
///
/// Some PDF producers miscalculate the startxref offset by a few bytes.
/// This function scans a small window around the given offset to find either
/// the "xref" keyword (traditional table) or an object header like "N 0 obj"
/// (cross-reference stream). This tolerance is common in PDF readers,
/// because startxref misalignment is a well-known PDF producer bug.
fn find_actual_xref_offset<R: Read + Seek>(reader: &mut R, offset: u64) -> Result<u64> {
    // First, check if the offset is already correct
    reader.seek(SeekFrom::Start(offset))?;
    let mut peek = [0u8; 64];
    let n = reader.read(&mut peek)?;
    let peek_str = String::from_utf8_lossy(&peek[..n]);
    let trimmed = peek_str.trim_start();
    if trimmed.starts_with("xref") || trimmed.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        return Ok(offset);
    }

    // Offset is misaligned — scan a window around it.
    // We scan backward (up to 32 bytes) and forward (up to 64 bytes).
    const SCAN_BACK: u64 = 32;
    const SCAN_FWD: u64 = 64;
    let scan_start = offset.saturating_sub(SCAN_BACK);
    let scan_len = usize::try_from(SCAN_BACK + SCAN_FWD).unwrap_or(usize::MAX);

    reader.seek(SeekFrom::Start(scan_start))?;
    let mut buf = vec![0u8; scan_len];
    let bytes_read = reader.read(&mut buf)?;
    buf.truncate(bytes_read);

    // Look for "xref" keyword preceded by a line break or at buffer start
    for i in 0..bytes_read.saturating_sub(3) {
        if &buf[i..i + 4] == b"xref" {
            // Ensure it's at a line boundary (start of buffer, or preceded by CR/LF)
            if i == 0 || buf[i - 1] == b'\r' || buf[i - 1] == b'\n' {
                let found_offset = scan_start + i as u64;
                log::debug!(
                    "Corrected xref offset: {} -> {} (found 'xref' keyword)",
                    offset,
                    found_offset
                );
                return Ok(found_offset);
            }
        }
    }

    // Look for object header pattern at line boundaries: "\r<digits>" or "\n<digits>"
    // followed by " <gen> obj". This handles cross-reference streams.
    for i in 0..bytes_read {
        // Must be at a line boundary
        let at_line_start = i == 0 || buf[i - 1] == b'\r' || buf[i - 1] == b'\n';
        if !at_line_start || !buf[i].is_ascii_digit() {
            continue;
        }

        // Found a digit at a line boundary — check for "N N obj" pattern
        let remaining = &buf[i..bytes_read];
        let remaining_str = String::from_utf8_lossy(remaining);
        if let Some(obj_pos) = remaining_str.find(" obj") {
            let before_obj = &remaining_str[..obj_pos];
            let parts: Vec<&str> = before_obj.split_whitespace().collect();
            if parts.len() == 2
                && parts[0].chars().all(|c| c.is_ascii_digit())
                && parts[1].chars().all(|c| c.is_ascii_digit())
            {
                let found_offset = scan_start + i as u64;
                log::debug!(
                    "Corrected xref offset: {} -> {} (found object header '{} obj')",
                    offset,
                    found_offset,
                    before_obj.trim()
                );
                return Ok(found_offset);
            }
        }
    }

    // Could not find xref nearby — return original offset and let downstream handle the error
    log::debug!("Could not find xref near offset {}, using original", offset);
    Ok(offset)
}

/// Parse xref table iteratively, following /Prev pointers for incremental updates.
/// `base` is added to every offset the sections name one another at.
///
/// Uses a `HashSet` of visited offsets to detect circular /Prev chains instead of
/// an arbitrary depth limit. This supports PDFs with hundreds of incremental saves
/// (e.g., 177+ /Prev links) without falling back to expensive full-file reconstruction.
fn parse_xref_iterative<R: Read + Seek>(
    reader: &mut R,
    start_offset: u64,
    base: u64,
) -> Result<CrossRefTable> {
    // Where in the file a section is that one names at `offset`.
    let in_file = |offset: u64| offset.checked_add(base).ok_or(Error::InvalidXref);
    let mut visited = HashSet::new();
    let length = reader.seek(SeekFrom::End(0))?;
    let sections = SectionBytes::of(length);
    let mut offset = start_offset;
    let mut result_xref: Option<CrossRefTable> = None;

    loop {
        // Cycle detection: stop if we've already visited this offset
        if !visited.insert(offset) {
            log::warn!(
                "Circular /Prev chain detected at offset {}, stopping xref traversal",
                offset
            );
            break;
        }

        // Determine the actual xref offset, tolerating misalignment from PDF producers.
        let actual_offset = find_actual_xref_offset(reader, in_file(offset)?)?;

        reader.seek(SeekFrom::Start(actual_offset))?;

        // Peek at the first few bytes to determine xref type
        let mut peek_buf = [0u8; 64];
        let bytes_read = reader.read(&mut peek_buf)?;
        reader.seek(SeekFrom::Start(actual_offset))?;

        let peek_str = String::from_utf8_lossy(&peek_buf[..bytes_read]);
        let trimmed = peek_str.trim_start();

        log::debug!(
            "Parsing xref at offset {} (original: {}), peek: {:?} [chain depth: {}]",
            actual_offset,
            offset,
            crate::utils::safe_prefix(&peek_str, 15),
            visited.len()
        );

        // Parse the current xref (either traditional or stream)
        let mut xref = if trimmed.starts_with("xref") {
            log::debug!("Detected traditional xref at offset {}", actual_offset);
            parse_table_within(reader, actual_offset, &sections)?
        } else if trimmed.chars().next().is_some_and(|c| c.is_ascii_digit()) {
            match parse_stream_within(reader, actual_offset, &sections) {
                Ok(xref) => xref,
                Err(e) => {
                    log::debug!("Failed to parse as xref stream: {}", e);
                    reader.seek(SeekFrom::Start(actual_offset))?;
                    match parse_table_within(reader, actual_offset, &sections) {
                        Ok(xref) => xref,
                        Err(trad_err) => {
                            log::debug!("Failed to parse as traditional xref: {}", trad_err);
                            return Err(Error::InvalidPdf(format!(
                                "failed to parse xref (stream attempt: {}, traditional attempt: {})",
                                e, trad_err
                            )));
                        },
                    }
                },
            }
        } else {
            log::debug!(
                "Xref at offset {} starts with unexpected data: {:?}",
                actual_offset,
                crate::utils::safe_prefix(trimmed, 20)
            );
            return Err(Error::InvalidXref);
        };

        // Extract /Prev and /XRefStm pointers before `xref` is moved by the merge.
        let prev_offset = xref
            .trailer()
            .and_then(|t| t.get("Prev"))
            .and_then(|o| o.as_integer())
            .and_then(|v| file_offset(v, "/Prev"));
        // Hybrid-reference files (§7.5.8.4): a classic trailer may carry
        // /XRefStm pointing to an xref stream that indexes the compressed
        // (object-stream) objects invisible to the classic table. Without this
        // the compressed objects are unreachable and the reader falls back to
        // full-file reconstruction.
        let xrefstm_offset = xref
            .trailer()
            .and_then(|t| t.get("XRefStm"))
            .and_then(|o| o.as_integer())
            .and_then(|v| file_offset(v, "/XRefStm"));

        // Merge the /XRefStm supplement into its own section first (§7.5.8.4):
        // the stream belongs to this revision, so where it has an object in
        // use that the classic table lists free, the stream's entry is read.
        // Merged into the whole chain instead, an older section's stream
        // would bring back an object a newer update freed. Parsed standalone
        // (its own /Prev, if any, duplicates the classic chain we already
        // follow) and best-effort: a malformed supplement is skipped, not
        // fatal.
        if let Some(stm_off) = xrefstm_offset {
            if visited.insert(stm_off) {
                match in_file(stm_off)
                    .and_then(|stm_off| find_actual_xref_offset(reader, stm_off))
                    .and_then(|actual| parse_stream_within(reader, actual, &sections))
                {
                    Ok(stm_xref) => {
                        log::debug!("Merged /XRefStm supplement at offset {}", stm_off);
                        xref.merge_supplement_from(stm_xref);
                    },
                    Err(e) if sections.are_spent() => return Err(e),
                    Err(e) => {
                        log::debug!("Skipping unparseable /XRefStm at offset {}: {}", stm_off, e)
                    },
                }
            }
        }

        // Merge: most recent xref entries take priority over older ones
        match &mut result_xref {
            Some(result) => result.merge_from(xref),
            None => result_xref = Some(xref),
        }

        // Follow /Prev chain or stop
        match prev_offset {
            Some(prev) => {
                log::debug!(
                    "Following /Prev pointer to offset {} from xref at offset {}",
                    prev,
                    offset
                );
                offset = prev;
            },
            None => break,
        }
    }

    result_xref.ok_or(Error::InvalidXref)
}

/// What the cross-reference sections of a file may come to, each of which a `/Prev` or
/// `/XRefStm` leads to (§7.5.8).
///
/// No two of them share bytes of the file. A chain of links into one large section
/// would read it once for each of them, and the links are short.
struct SectionBytes {
    read: crate::limits::Allowance,
    decoded: crate::limits::Allowance,
}

impl SectionBytes {
    fn of(length: u64) -> Self {
        const LEAST_READ: usize = 1 << 20;
        const LEAST_DECODED: usize = 256 << 20;
        let length = usize::try_from(length).unwrap_or(usize::MAX);
        // A stream that could not be read as one is read as a table as well.
        let read = length.saturating_mul(4).saturating_add(LEAST_READ);
        let decoded = length.saturating_mul(16).saturating_add(LEAST_DECODED);
        Self {
            read: crate::limits::Allowance::of(read),
            decoded: crate::limits::Allowance::of(decoded),
        }
    }

    fn are_spent(&self) -> bool {
        self.read.is_spent() || self.decoded.is_spent()
    }

    fn take_read(&self, bytes: usize) -> Result<()> {
        Self::take(&self.read, bytes)
    }

    fn take_decoded(&self, bytes: usize) -> Result<()> {
        Self::take(&self.decoded, bytes)
    }

    /// An error has the table rebuilt from the objects of the file.
    fn take(allowance: &crate::limits::Allowance, bytes: usize) -> Result<()> {
        if allowance.take(bytes) {
            return Ok(());
        }
        Err(Error::InvalidPdf("the cross-reference sections overlap".to_string()))
    }
}

/// Parse a traditional cross-reference table (PDF 1.0-1.4).
///
/// The xref table format is:
/// ```text
/// xref
/// 0 6             % Start at object 0, 6 entries
/// 0000000000 65535 f   % Object 0 (free)
/// 0000000018 00000 n   % Object 1 at byte 18
/// 0000000154 00000 n   % Object 2 at byte 154
/// ...
/// trailer
/// << /Size 6 /Root 1 0 R >>
/// ```
fn parse_table_within<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    sections: &SectionBytes,
) -> Result<CrossRefTable> {
    log::debug!("parse_traditional_xref: Starting at offset {}", offset);
    reader.seek(SeekFrom::Start(offset))?;

    // Read only until "trailer" or "startxref" instead of the entire remaining file.
    // For linearized PDFs, the first xref may be near byte 0, and read_to_end would
    // load the entire file (e.g., 375MB) just to parse an 8-entry xref table.
    let (lines, trailer_dict_bytes) = read_until_trailer(reader).map_err(|e| {
        log::error!("Failed to read xref lines: {}", e);
        Error::InvalidXref
    })?;

    sections.take_read(lines.text.len())?;
    log::debug!("parse_traditional_xref: Read {} lines", lines.len());

    let mut xref = CrossRefTable::new();
    let mut line_idx = 0;

    // Find "xref" keyword, skipping leading whitespace and stray data lines
    // Some PDFs have garbage bytes or comments before the xref keyword
    let mut skipped_lines = 0;
    const MAX_SKIP_LINES: usize = 10;
    loop {
        // An offset that is off by a few bytes leads past the keyword of a short section: a
        // table read from there would be empty, and all older sections lost.
        if line_idx >= lines.len() {
            return Err(Error::InvalidXref);
        }
        let trimmed = lines[line_idx].trim();
        if trimmed.is_empty() {
            line_idx += 1;
            continue; // Skip empty lines (don't count toward limit)
        }
        if trimmed.starts_with("xref") {
            line_idx += 1;
            break; // Found xref keyword
        }
        // Tolerate a few unexpected lines before xref
        skipped_lines += 1;
        if skipped_lines > MAX_SKIP_LINES {
            return Err(Error::InvalidXref);
        }
        log::debug!("Skipping unexpected line before xref: {:?}", trimmed);
        line_idx += 1;
    }

    // Whatever follows the `trailer` keyword on its own line. §7.5.5 puts the
    // dictionary after the keyword; it does not require a line break between
    // them, and a writer that emits `trailer<</Size 6/Root 1 0 R/Prev 1234>>`
    // on one line is conforming. Breaking on the keyword and reading the
    // dictionary from the *following* lines lost that dictionary whole — and
    // with it `/Prev`, so an incrementally updated file whose last section
    // lists only the catalog was read as its first revision: three pages
    // reported as one, and the added pages unreachable.
    let mut trailer_rest: &str = "";

    // What the section's own trailer says about it: whether it updates an
    // earlier section (`/Prev`, §7.5.6) and how many objects the file has
    // (`/Size`). Only a whole table can be misnumbered from its first entry.
    let trailer_has_prev = trailer_dict_bytes
        .as_deref()
        .is_some_and(|b| b.windows(5).any(|w| w == b"/Prev"));
    let trailer_size: Option<u64> = trailer_dict_bytes.as_deref().and_then(|b| {
        let at = b.windows(5).position(|w| w == b"/Size")? + 5;
        let digits: Vec<u8> = b[at..]
            .iter()
            .skip_while(|c| c.is_ascii_whitespace())
            .take_while(|c| c.is_ascii_digit())
            .copied()
            .collect();
        std::str::from_utf8(&digits).ok()?.parse().ok()
    });
    let mut first_subsection = true;

    // Parse subsections
    while line_idx < lines.len() {
        let trimmed = lines[line_idx].trim();
        line_idx += 1;

        // End of xref table
        if let Some(rest) = trimmed.strip_prefix("trailer") {
            trailer_rest = rest;
            break;
        }

        // Skip empty lines and comments
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }

        // Parse subsection header: "start_obj count"
        let parts: Vec<&str> = trimmed.split_whitespace().collect();
        if parts.len() != 2 {
            continue; // Skip malformed lines
        }

        let mut start_obj: u32 = parts[0].parse().map_err(|_| Error::InvalidXref)?;
        let count: u32 = parts[1].parse().map_err(|_| Error::InvalidXref)?;

        // No cap on `count`: nothing is sized by it — the entry loop below
        // reads at most the lines the section has, and warns when a header
        // claims more than are there. Annex C (Table C.1) has a reader
        // accommodate 8,388,607 objects, and §7.5.4 bounds a subsection only
        // by the object-number range, checked next.
        // §7.5.4: entry i is object `start_obj + i`. A subsection that runs
        // past the largest object number names objects no file can hold; its
        // entries wrapped round to object 0 and upwards.
        if start_obj.checked_add(count).is_none() {
            return Err(Error::InvalidPdf(format!(
                "xref subsection {start_obj} {count} runs past the largest object number"
            )));
        }
        check_object_range(start_obj, count, "xref subsection")?;
        // Room for the subsection's entries, at most one per line left: the
        // table is made at its size, not doubled up to it.
        xref.entries
            .reserve((count as usize).min(lines.len().saturating_sub(line_idx)));

        // A subsection headed `1 N` whose first entry is the object-0 free-list
        // head is object 0 mislabelled; read it as starting at 0.
        //
        // The file carries its own correction. `pdf.md:3451` reserves
        // `0000000000 65535 f` for object 0 alone: "The first entry in the
        // table (object number 0) shall always be free and shall have a
        // generation number of 65,535; it is shall be the head of the linked
        // list of free objects." So a `65535 f` entry in the first position of
        // a subsection headed `1 N` cannot be object 1.
        //
        // **Gated on the free-head signature exactly, not on `start_obj > 0`.**
        // `pdf.md:3366` permits a later subsection of an incrementally updated
        // file to begin at any object number, so a bare `start_obj > 0` test
        // would corrupt every legitimate incremental update. The signature —
        // offset 0, generation 65535, type `f`, in the *first* entry — is what
        // makes this a correction rather than a guess.
        //
        // Without this the identity check in `validate_object_at_offset` still
        // saves the file, by rejecting the misaligned catalog and falling back
        // to a full-file reconstruction. This turns that rescan into a correct
        // parse; it is a fidelity and cost improvement on a file that already
        // opens.
        //
        // Only the first subsection of a whole table headed exactly `1 N` is
        // corrected, and only where the table proves it misnumbered: it updates
        // nothing (no `/Prev`), or it runs past `/Size` by the one entry the
        // header lost. An update may list any object first — a free entry
        // `0000000000 65535 f` for an object it deletes (§7.5.4), or a hidden
        // object of a hybrid-reference file whose `/XRefStm` stream holds it
        // (§7.5.8.4) — and re-basing such a subsection shifted every entry onto
        // the objects below it and freed them, the catalog's page tree among
        // them.
        let whole_table_misnumbered = first_subsection
            && (!trailer_has_prev || trailer_size.is_some_and(|size| 1 + u64::from(count) > size));
        first_subsection = false;
        if start_obj == 1 && whole_table_misnumbered {
            if let Some(first) = lines.get(line_idx).map(|l| l.trim()) {
                let f: Vec<&str> = first.split_whitespace().collect();
                let is_free_head = f.len() >= 3
                    && f[0].parse::<u64>() == Ok(0)
                    && f[1].parse::<u32>() == Ok(65535)
                    && f[2].starts_with('f');
                if is_free_head {
                    log::warn!(
                        "xref subsection header says {start_obj} but its first entry is the \
                         object-0 free-list head (0000000000 65535 f); reading the subsection \
                         as starting at 0"
                    );
                    start_obj = 0;
                }
            }
        }

        // Parse entries in this subsection
        let mut i = 0;
        while i < count && line_idx < lines.len() {
            let trimmed = lines[line_idx].trim();
            line_idx += 1;

            // Skip empty lines (don't increment counter)
            if trimmed.is_empty() {
                continue;
            }

            // Check if we've hit the trailer (end of xref)
            if trimmed.starts_with("trailer") {
                // We expected more entries but hit trailer early
                log::warn!("Expected {} entries but only found {} before trailer", count, i);
                line_idx -= 1; // Back up so outer loop can process trailer
                break;
            }

            // Parse entry: "nnnnnnnnnn ggggg f/n"
            // Be flexible with whitespace and format
            // The first three fields read in place, the rest only counted:
            // no list is made per entry.
            let mut fields = trimmed.split_whitespace();
            let parts = [
                fields.next().unwrap_or(""),
                fields.next().unwrap_or(""),
                fields.next().unwrap_or(""),
            ];
            let field_count = parts.iter().filter(|p| !p.is_empty()).count() + fields.count();

            // Try to handle various malformed formats
            if field_count < 3 {
                // Try to parse with different separators or formats
                log::warn!("Malformed xref entry (too few parts) at index {}: {:?}", i, trimmed);

                // Still increment counter to maintain object numbering
                // Add a placeholder free entry to maintain object number sequence
                let entry = XRefEntry::free(0, 65535);
                xref.add_entry(start_obj + i, entry);
                i += 1;
                continue;
            }

            // Allow extra parts (some PDFs have trailing data)
            if field_count > 3 {
                log::debug!("XRef entry has {} parts (expected 3): {:?}", field_count, trimmed);
            }

            // An entry that says `n` is an object the file has, whatever else
            // of the entry is damaged. Reading it as free made the object
            // null, and a save, which lists the objects in use, dropped it.
            let says_in_use = field_count == 3 && parts[2].starts_with(['n', 'N']);

            let offset: u64 = match parts[0].parse() {
                Ok(v) => v,
                Err(_) if says_in_use => {
                    log::warn!(
                        "Failed to parse offset at index {i}: {:?}; the object is looked for \
                         by its header",
                        parts[0]
                    );
                    OFFSET_UNKNOWN
                },
                Err(_) => {
                    log::warn!("Failed to parse offset at index {}: {:?}", i, parts[0]);
                    // Add free entry to maintain numbering
                    let entry = XRefEntry::free(0, 65535);
                    xref.add_entry(start_obj + i, entry);
                    i += 1;
                    continue;
                },
            };

            let generation: u16 = match parts[1].parse() {
                Ok(v) => v,
                Err(_) if says_in_use => {
                    log::warn!(
                        "Failed to parse generation at index {i}: {:?}; read as 0",
                        parts[1]
                    );
                    0
                },
                Err(_) => {
                    log::warn!("Failed to parse generation at index {}: {:?}", i, parts[1]);
                    // Add free entry to maintain numbering
                    let entry = XRefEntry::free(0, 65535);
                    xref.add_entry(start_obj + i, entry);
                    i += 1;
                    continue;
                },
            };

            let type_flag = parts[2];

            // Validate type flag - be flexible with case and truncation
            // The flag's first character, lowercased: only `n` and `f` mean
            // anything, and no other character lowercases to either.
            let type_char = type_flag
                .chars()
                .next()
                .and_then(|c| c.to_lowercase().next())
                .unwrap_or('?');

            let in_use = match type_char {
                'n' => true,
                'f' => false,
                _ => {
                    log::warn!(
                        "Invalid type flag at index {}: {:?}, treating as free",
                        i,
                        type_flag
                    );
                    // Treat as free entry instead of skipping
                    false
                },
            };

            let entry = XRefEntry::new(offset, generation, in_use);
            xref.add_entry(start_obj + i, entry);
            i += 1;
        }
    }

    // Parse the trailer dictionary from the remaining lines.
    // After the "trailer" keyword, the lines contain the trailer dict (e.g., "<< /Size 100 /Root 1 0 R /Prev 12345 >>").
    // We concatenate remaining lines and parse the dictionary so that /Prev and other
    // trailer entries are available via xref.trailer().
    // The raw bytes first: the lines below are a lossy UTF-8 view, and an
    // encrypted file's /ID strings do not survive it.
    if let Some(raw) = trailer_dict_bytes.as_deref() {
        if let Ok((_, trailer_obj)) = parse_object(raw) {
            if let Some(dict) = trailer_obj.as_dict() {
                xref.set_trailer(dict.clone());
                return Ok(xref);
            }
        }
    }
    let mut remaining_text: String = trailer_rest.to_string();
    if !remaining_text.is_empty() {
        remaining_text.push('\n');
    }
    remaining_text.push_str(&lines.join_from(line_idx));
    if !remaining_text.trim().is_empty() {
        // The trailer dict should start with "<<" after optional whitespace
        let trimmed = remaining_text.trim();
        // Only the dictionary itself is parsed, up to the `>>` that closes
        // it; the text after it is the `startxref` tail. A text in which
        // the depth never returns to zero is not a whole dictionary: since
        // an unterminated string reads to the end of the data, a
        // truncated trailer would otherwise parse as a dictionary of
        // whatever entries preceded the cut, and the recovery paths that
        // find the rest would never run.
        let dict_text = matching_dict_close(trimmed.as_bytes())
            .and_then(|end| trimmed.get(..end + 2))
            .unwrap_or("");
        if dict_text.starts_with("<<") {
            if let Ok((_, trailer_obj)) = parse_object(dict_text.as_bytes()) {
                if let Some(dict) = trailer_obj.as_dict() {
                    xref.set_trailer(dict.clone());
                }
            }
        }
    }

    Ok(xref)
}

/// The largest object number a cross-reference section may name: Annex C.2
/// gives 8,388,607 indirect objects as the least a reader supports, and
/// readers hold to it. A section reaching further is
/// refused, so a few bytes of declared ranges — a cross-reference stream's
/// `/Index`, a subsection header — cannot make the table hold hundreds of
/// millions of entries.
pub(crate) const MAX_OBJECT_NUMBER: u32 = 8_388_607;

/// The offset of an object in use whose entry gives none that can be read: the
/// largest a table's ten digits hold (§7.5.4), past the end of any file, so the
/// object is looked for by its own `N G obj` header.
pub(crate) const OFFSET_UNKNOWN: u64 = 9_999_999_999;

/// Refuse a cross-reference range `start .. start + count` reaching past
/// [`MAX_OBJECT_NUMBER`].
fn check_object_range(start: u32, count: u32, what: &str) -> Result<()> {
    if count > 0 && u64::from(start) + u64::from(count) - 1 > u64::from(MAX_OBJECT_NUMBER) {
        return Err(Error::InvalidPdf(format!(
            "{what} {start} + {count} names objects past {MAX_OBJECT_NUMBER} (Annex C.2)"
        )));
    }
    Ok(())
}

/// Refuse a cross-reference stream whose PNG predictor rows, cut at the
/// declared `/Columns`, carry a row tag outside 0–4 (§7.4.4.4): those rows
/// were written at another width, and what they decode to is not the
/// producer's entries. A short last row is the entries' end.
fn check_png_row_tags(
    stream_data: &[u8],
    chain: &[(String, Option<crate::decoders::DecodeParams>)],
    entry_size: usize,
) -> Result<()> {
    let Some(slot) = chain
        .iter()
        .position(|(_, p)| p.as_ref().is_some_and(|p| p.predictor >= 10))
    else {
        return Ok(());
    };
    let Some(params) = chain[slot].1.as_ref() else {
        return Ok(());
    };
    let bits = params
        .columns
        .saturating_mul(params.colors)
        .saturating_mul(params.bits_per_component);
    let row = bits.div_ceil(8) + 1;
    // The data the predictor would see: every filter up to and including the
    // predictor's own, without the prediction.
    let mut raw_chain: Vec<(String, Option<crate::decoders::DecodeParams>)> =
        chain[..=slot].to_vec();
    if let Some(p) = raw_chain[slot].1.as_mut() {
        p.predictor = 1;
    }
    let raw = crate::decoders::decode_stream_chain(stream_data, &raw_chain)?;
    let tagged = |row: usize| raw.chunks(row).all(|r| r.first().is_some_and(|&t| t <= 4));
    let tags_valid = tagged(row);
    // A last row shorter than the rest is the end of the entries (a
    // producer stops at the last entry's last byte, as readers of the
    // predictor allow): it still opens with a row tag. A row of one byte is
    // a tag over nothing. Unless rows one entry wide, `/W`'s, fit the data
    // whole with valid tags: then the rows were written at that width and
    // the declared one only meets tags by chance.
    let whole = |row: usize| row > 1 && raw.len() % row == 0;
    let written_at_w = entry_size + 1 != row && whole(entry_size + 1) && tagged(entry_size + 1);
    let rows_fit =
        whole(row) || (row > 1 && raw.len() >= row && raw.len() % row != 1 && !written_at_w);
    if rows_fit && tags_valid {
        return Ok(());
    }
    Err(Error::InvalidPdf(format!(
        "xref stream predictor rows of {} bytes (/Columns {}) do not fit its {} bytes of data \
         or carry a row tag outside 0-4; the section is rebuilt from the file's objects",
        row,
        params.columns,
        raw.len()
    )))
}

/// Parse a cross-reference stream (PDF 1.5+).
///
/// Cross-reference streams are stream objects with `/Type /XRef` that contain
/// binary encoded xref data. They replace traditional xref tables in modern PDFs.
///
/// The stream dictionary contains:
/// - `/W [w1 w2 w3]` - Field widths in bytes
/// - `/Size` - Total number of entries
/// - `/Index [start1 count1 start2 count2...]` - Optional subsection ranges
///
/// Each entry consists of 3 fields:
/// - Field 1: Entry type (0=free, 1=uncompressed, 2=compressed)
/// - Field 2: Offset (type 1) or stream object number (type 2)
/// - Field 3: Generation (type 1) or index within stream (type 2)
fn parse_stream_within<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    sections: &SectionBytes,
) -> Result<CrossRefTable> {
    let table = read_stream_within(reader, offset, sections);
    if table.is_err() {
        // Where there is no such stream, looking for it is not free either.
        sections.take_read(INITIAL_READ)?;
    }
    table
}

/// What is read at first of a cross-reference stream. It is not counted for one that can
/// be read, so it is short.
const INITIAL_READ: usize = 16 * 1024;

fn read_stream_within<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    sections: &SectionBytes,
) -> Result<CrossRefTable> {
    use crate::lexer::token;

    reader.seek(SeekFrom::Start(offset))?;

    // Read a bounded amount of data for the xref stream object.
    // We avoid read_to_end because for linearized PDFs the first xref may be
    // near the start of the file, and reading to end would load the entire file.
    //
    // Strategy: read an initial chunk, then check /Length to see if we need
    // more.
    let file_len = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(offset))?;

    // An offset past the end of the file points at nothing.
    let remaining = file_len.checked_sub(offset).ok_or_else(|| {
        Error::InvalidPdf(format!(
            "xref stream offset {offset} is past the end of the {file_len}-byte file"
        ))
    })?;
    let remaining = usize::try_from(remaining).unwrap_or(usize::MAX);
    let initial_read = remaining.min(INITIAL_READ);
    let mut content = vec![0u8; initial_read];
    let bytes_read = reader.read(&mut content)?;
    content.truncate(bytes_read);

    // Check if we need more data based on /Length or endobj presence
    let needs_more = if let Some(length_val) = find_stream_length(&content) {
        let stream_kw_pos = content.windows(6).position(|w| w == b"stream").unwrap_or(0);
        let needed = stream_kw_pos.saturating_add(50).saturating_add(length_val);
        if needed > bytes_read {
            Some(needed)
        } else {
            None
        }
    } else if content.windows(6).any(|w| w == b"endobj") {
        None
    } else {
        // No /Length and no endobj in the chunk — read more (capped at 16MB)
        Some(remaining.min(16 * 1024 * 1024))
    };

    if let Some(needed) = needs_more {
        let total = needed.min(remaining);
        sections.take_read(total)?;
        reader.seek(SeekFrom::Start(offset))?;
        content = vec![0u8; total];
        let mut total_read = 0;
        while total_read < total {
            let n = reader.read(&mut content[total_read..])?;
            if n == 0 {
                break;
            }
            total_read += n;
        }
        content.truncate(total_read);
    }

    // Parse the indirect object wrapper: "obj_num gen obj"
    let input = &content[..];

    // Skip object number
    let (rest, _obj_num_token) = token(input).map_err(|e| {
        Error::InvalidPdf(format!(
            "failed to parse xref object number: {}",
            crate::parser::describe_nom_error(&e)
        ))
    })?;

    // Skip generation number
    let (rest, _gen_token) = token(rest).map_err(|e| {
        Error::InvalidPdf(format!(
            "failed to parse xref generation: {}",
            crate::parser::describe_nom_error(&e)
        ))
    })?;

    // Skip 'obj' keyword
    let (rest, obj_keyword_token) = token(rest).map_err(|e| {
        Error::InvalidPdf(format!(
            "failed to parse 'obj' keyword: {}",
            crate::parser::describe_nom_error(&e)
        ))
    })?;

    // Verify it's actually the obj keyword
    if !matches!(obj_keyword_token, crate::lexer::Token::ObjStart) {
        return Err(Error::InvalidPdf("expected 'obj' keyword in xref stream".to_string()));
    }

    // Now parse the actual object (should be a stream)
    let parse_result = parse_object(rest).map_err(|e| {
        Error::InvalidPdf(format!(
            "failed to parse xref stream object: {}",
            crate::parser::describe_nom_error(&e)
        ))
    })?;

    // Extract the Object from the IResult tuple (remaining_input, parsed_object)
    let (after, obj) = parse_result;
    sections.take_read(input.len() - after.len())?;

    // Extract the stream dict and data
    let (stream_dict, stream_data) = match obj {
        Object::Stream { dict, data } => (dict, data),
        _ => return Err(Error::InvalidPdf("xref stream is not a stream object".to_string())),
    };

    // Verify this is an xref stream
    if let Some(type_obj) = stream_dict.get("Type") {
        if let Some(type_name) = type_obj.as_name() {
            if type_name != "XRef" {
                return Err(Error::InvalidPdf(format!(
                    "expected /Type /XRef, got /Type /{}",
                    type_name
                )));
            }
        }
    }

    // Get field widths
    let w_array = stream_dict
        .get("W")
        .and_then(|o| o.as_array())
        .ok_or_else(|| Error::InvalidPdf("missing /W array in xref stream".to_string()))?;

    if w_array.len() != 3 {
        return Err(Error::InvalidPdf("invalid /W array length".to_string()));
    }

    // Table 17: each width is a non-negative byte count, and a field is read
    // into 64 bits, so no width past eight bytes can be honoured.
    let width = |k: usize| -> Result<usize> {
        let w = non_negative::<usize>(w_array[k].as_integer(), "/W")?;
        if w > 8 {
            return Err(Error::InvalidPdf(format!(
                "xref stream /W[{k}] is {w} bytes; a field is read into 64 bits"
            )));
        }
        Ok(w)
    };
    let (w1, w2, w3) = (width(0)?, width(1)?, width(2)?);

    let entry_size = w1 + w2 + w3;
    if entry_size == 0 {
        return Err(Error::InvalidPdf("xref stream entry size is 0".to_string()));
    }

    // Get size
    let size = non_negative::<u32>(stream_dict.get("Size").and_then(|o| o.as_integer()), "/Size")?;

    // Get index array (or default to [0 Size])
    let index_ranges = if let Some(index_obj) = stream_dict.get("Index") {
        let index_array = index_obj
            .as_array()
            .ok_or_else(|| Error::InvalidPdf("invalid /Index".to_string()))?;

        if index_array.len() % 2 != 0 {
            return Err(Error::InvalidPdf("xref stream /Index array has odd length".to_string()));
        }
        let mut ranges = Vec::new();
        for i in (0..index_array.len()).step_by(2) {
            let start = non_negative::<u32>(index_array[i].as_integer(), "/Index start")?;
            let count = non_negative::<u32>(index_array[i + 1].as_integer(), "/Index count")?;
            if start.checked_add(count).is_none() {
                return Err(Error::InvalidPdf(format!(
                    "xref stream /Index range {start} + {count} runs past the last object number"
                )));
            }
            check_object_range(start, count, "xref stream /Index range")?;
            ranges.push((start, count));
        }
        ranges
    } else {
        check_object_range(0, size, "xref stream /Size")?;
        vec![(0, size)]
    };

    // §7.4.1: the /Filter array is applied in order, and a /DecodeParms array
    // pairs its entries with the filters. The predictor belongs to the
    // Flate or LZW filter, whichever slot that is.
    let filters: Vec<String> = match stream_dict.get("Filter") {
        None => Vec::new(),
        Some(Object::Name(name)) => vec![name.clone()],
        Some(Object::Array(arr)) => arr
            .iter()
            .map(|f| match f {
                Object::Name(name) => Ok(name.clone()),
                _ => Err(Error::InvalidPdf("invalid filter array".to_string())),
            })
            .collect::<Result<_>>()?,
        Some(_) => return Err(Error::InvalidPdf("invalid /Filter in xref stream".to_string())),
    };
    // Each filter with its own parameters (Table 5): an array pairs its
    // entries with the filters by position; a lone dictionary is the
    // predictor's, so it goes to the Flate or LZW filter's slot. Each
    // predictor is undone at its own filter's stage (§7.4.4.4), not after
    // the whole chain.
    let predictor_slot = filters
        .iter()
        .position(|f| matches!(f.as_str(), "FlateDecode" | "Fl" | "LZWDecode" | "LZW"))
        .unwrap_or(0);
    let mut chain: Vec<(String, Option<crate::decoders::DecodeParams>)> = Vec::new();
    for (slot, filter) in filters.iter().enumerate() {
        let params = match stream_dict.get("DecodeParms") {
            Some(Object::Array(params)) => match params.get(slot) {
                Some(p) => extract_decode_params(p)?,
                None => None,
            },
            Some(p) if slot == predictor_slot => extract_decode_params(p)?,
            _ => None,
        };
        chain.push((filter.clone(), params));
    }
    // The predictor's rows are `/Columns` samples wide (§7.4.4.4, Table 8),
    // whatever `/W` says an entry's width is: an entry may run across rows.
    // A PNG predictor tags every row with its filter, 0 to 4; a row whose tag
    // is anything else was cut at the wrong width, and the entries read from
    // it would be wrong offsets. Such a stream is refused, so the table is
    // rebuilt from the file's objects, as for any unreadable section.
    let decoded_before = crate::decoders::bytes_decoded();
    let decoded_data = check_png_row_tags(&stream_data, &chain, entry_size).and_then(|()| {
        if filters.is_empty() {
            Ok(stream_data.to_vec())
        } else {
            crate::decoders::decode_stream_chain(&stream_data, &chain)
        }
    });
    let decoded = crate::decoders::bytes_decoded().saturating_sub(decoded_before);
    sections.take_decoded(usize::try_from(decoded).unwrap_or(usize::MAX))?;
    let decoded_data = decoded_data?;

    // Parse the binary xref data
    let mut xref = CrossRefTable::new();
    let mut data_pos = 0;

    for (start_obj, count) in index_ranges {
        for i in 0..count {
            if data_pos + entry_size > decoded_data.len() {
                return Err(Error::InvalidPdf("truncated xref stream data".to_string()));
            }

            let entry_data = &decoded_data[data_pos..data_pos + entry_size];
            data_pos += entry_size;

            // Read field 1 (type)
            let entry_type = if w1 > 0 {
                read_int(&entry_data[0..w1])
            } else {
                1 // Default to type 1 if width is 0
            };

            // Read field 2
            let field2 = read_int(&entry_data[w1..w1 + w2]);

            // Read field 3: a generation (types 0 and 1) or an index within
            // an object stream (type 2, Table 18), kept in 16 bits. One that
            // does not fit would name another object.
            let field3 =
                u16::try_from(read_int(&entry_data[w1 + w2..w1 + w2 + w3])).map_err(|_| {
                    Error::InvalidPdf(format!(
                        "xref stream entry for object {} has a third field past 65 535",
                        start_obj + i
                    ))
                })?;

            let entry = match entry_type {
                0 => {
                    // Type 0: Free object
                    XRefEntry::free(field2, field3)
                },
                1 => {
                    // Type 1: Uncompressed object at byte offset
                    XRefEntry::uncompressed(field2, field3)
                },
                2 => {
                    // Type 2: Compressed object in object stream
                    XRefEntry::compressed(field2, field3)
                },
                // §7.5.8.3, Table 18: any other type "shall be interpreted
                // as a reference to the null object", which a free entry is.
                _ => {
                    log::debug!(
                        "xref stream entry of type {entry_type} for object {} reads as null",
                        start_obj + i
                    );
                    XRefEntry::free(0, 0)
                },
            };

            xref.add_entry(start_obj + i, entry);
        }
    }

    // For xref streams, the stream dictionary serves as the trailer
    xref.set_trailer(stream_dict);

    Ok(xref)
}

/// Extract decode parameters from a DecodeParms object.
///
/// DecodeParms can be either a dictionary or an array of dictionaries.
/// For simplicity, we only extract from the first dictionary if it's an array.
fn extract_decode_params(
    decode_params_obj: &Object,
) -> Result<Option<crate::decoders::DecodeParams>> {
    let dict = match decode_params_obj {
        Object::Dictionary(d) => d,
        Object::Array(arr) => {
            // For array of params, use first one
            if let Some(Object::Dictionary(d)) = arr.first() {
                d
            } else {
                return Ok(None);
            }
        },
        _ => return Ok(None),
    };

    let predictor = dict
        .get("Predictor")
        .and_then(|o| o.as_integer())
        .unwrap_or(1);

    // Table 8: /Columns, /Colors and /BitsPerComponent are positive integers;
    // a negative one cast to `usize` sized the predictor's rows past memory.
    let param = |key: &str, default: i64| -> Result<usize> {
        let v = dict
            .get(key)
            .and_then(|o| o.as_integer())
            .unwrap_or(default);
        usize::try_from(v).map_err(|_| {
            Error::InvalidPdf(format!("xref stream /DecodeParms /{key} {v} is out of range"))
        })
    };
    let columns = param("Columns", 1)?;
    let colors = param("Colors", 1)?;
    let bits_per_component = param("BitsPerComponent", 8)?;

    Ok(Some(crate::decoders::DecodeParams {
        predictor,
        columns,
        colors,
        bits_per_component,
    }))
}

/// Read an integer from a byte slice (big-endian).
/// A trailer's `/Prev` or `/XRefStm` as a byte offset. A negative one points
/// nowhere: it is reported and the chain stops there, rather than cast to an
/// offset past the end of any file.
fn file_offset(v: i64, key: &str) -> Option<u64> {
    let offset = u64::try_from(v).ok();
    if offset.is_none() {
        log::warn!("trailer {key} {v} is negative; not followed");
    }
    offset
}

/// A dictionary integer as a non-negative `T`, or an error naming `key`.
/// ISO 32000-1:2008 §7.5.8.2 gives the xref stream's counts and widths as
/// non-negative integers; a negative or oversized one cast with `as` wrapped
/// onto a value the file never gave.
fn non_negative<T: TryFrom<i64>>(value: Option<i64>, key: &str) -> Result<T> {
    let v = value
        .ok_or_else(|| Error::InvalidPdf(format!("missing or invalid {key} in xref stream")))?;
    T::try_from(v).map_err(|_| Error::InvalidPdf(format!("xref stream {key} {v} is out of range")))
}

fn read_int(bytes: &[u8]) -> u64 {
    let mut result: u64 = 0;
    for &byte in bytes {
        result = (result << 8) | (byte as u64);
    }
    result
}

/// Split a string into lines, handling all PDF line ending styles (LF, CRLF, CR).
///
/// Standard .lines() only handles LF and CRLF, but some PDFs use
/// standalone CR (Mac-style line endings). This function handles all three.
#[cfg(test)]
fn split_lines(text: &str) -> Vec<String> {
    line_ranges(text)
        .into_iter()
        .map(|(start, end)| text[start..end].to_string())
        .collect()
}

/// The byte ranges of `text`'s lines, ending at LF, CRLF or a lone CR; a
/// last line with no line ending is one when it is not empty. CR and LF are
/// single bytes in UTF-8 and never part of another character, so the lines
/// are found in the bytes and every range falls on a character boundary.
fn line_ranges(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut ranges = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while let Some(at) = memchr::memchr2(b'\r', b'\n', &bytes[i..]) {
        let end = i + at;
        ranges.push((start, end));
        i = if bytes[end] == b'\r' && bytes.get(end + 1) == Some(&b'\n') {
            end + 2
        } else {
            end + 1
        };
        start = i;
    }
    if start < bytes.len() {
        ranges.push((start, bytes.len()));
    }
    ranges
}

/// A cross-reference section's text and its lines, each a range of it: the
/// section read once, its lines not copied out of it one by one.
struct SectionLines {
    text: String,
    /// Start and end of each line, as `u32`: half the size of `usize` for a
    /// table of millions of lines. [`read_until_trailer`] refuses a section
    /// too long for that (it reads 32 MiB at most), so no offset is cut.
    ranges: Vec<(u32, u32)>,
}

impl SectionLines {
    /// The section `text` and its lines; a section too long for `u32`
    /// positions is refused, never cut.
    fn new(text: String) -> std::io::Result<Self> {
        let at = |x: usize| {
            u32::try_from(x).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "cross-reference section longer than 4 GiB",
                )
            })
        };
        let ranges = line_ranges(&text)
            .into_iter()
            .map(|(a, b)| Ok((at(a)?, at(b)?)))
            .collect::<std::io::Result<_>>()?;
        Ok(Self { text, ranges })
    }

    fn line(&self, (a, b): (u32, u32)) -> &str {
        &self.text[a as usize..b as usize]
    }

    fn len(&self) -> usize {
        self.ranges.len()
    }

    fn get(&self, i: usize) -> Option<&str> {
        self.ranges.get(i).map(|&r| self.line(r))
    }

    /// The lines from `i` on, joined by LF.
    fn join_from(&self, i: usize) -> String {
        let mut out = String::new();
        for (k, &r) in self.ranges.iter().enumerate().skip(i) {
            if k > i {
                out.push('\n');
            }
            out.push_str(self.line(r));
        }
        out
    }
}

impl std::ops::Index<usize> for SectionLines {
    type Output = str;

    fn index(&self, i: usize) -> &str {
        self.line(self.ranges[i])
    }
}

/// Read a line from a BufReader, handling all PDF line ending styles (LF, CRLF, CR).
///
/// Standard BufReader::read_line() only handles LF and CRLF, but some PDFs use
/// standalone CR (Mac-style line endings). This function handles all three by
/// reading the entire buffer and splitting manually.
/// Read the xref table and trailer from reader, bounded by finding "trailer" + dict.
///
/// This avoids `read_to_end` which would read the entire remaining file for
/// linearized PDFs where the first xref is near byte 0. Instead, we read in
/// chunks and search for the "trailer" keyword in raw bytes, which correctly
/// handles all line ending styles (CR, LF, CRLF).
/// Offset of the `>>` that closes the first dictionary in `data`, tracking
/// `<<`/`>>` depth so a nested dictionary's close is not taken for it.
/// Literal strings (`(…)`, with `\` escapes and nested parentheses) and hex
/// strings (`<…>`) are stepped over, so the bytes of an encrypted file's
/// `/ID` cannot throw the count off. `None` when the data ends before the
/// depth returns to zero (the caller then reads more).
fn matching_dict_close(data: &[u8]) -> Option<usize> {
    let start = find_bytes(data, b"<<")?;
    let mut depth = 0usize;
    let mut i = start;
    while i < data.len() {
        match data[i] {
            b'<' if data.get(i + 1) == Some(&b'<') => {
                depth += 1;
                i += 2;
            },
            b'>' if data.get(i + 1) == Some(&b'>') => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i);
                }
                i += 2;
            },
            b'<' => {
                // Hex string: to the closing `>`.
                i += 1;
                while i < data.len() && data[i] != b'>' {
                    i += 1;
                }
                i += 1;
            },
            b'(' => {
                // Literal string: balanced parentheses, `\` escapes a byte.
                let mut paren = 1usize;
                i += 1;
                while i < data.len() && paren > 0 {
                    match data[i] {
                        b'\\' => i += 2,
                        b'(' => {
                            paren += 1;
                            i += 1;
                        },
                        b')' => {
                            paren -= 1;
                            i += 1;
                        },
                        _ => i += 1,
                    }
                }
            },
            _ => i += 1,
        }
    }
    None
}

/// The lines of the cross-reference section, and the raw bytes of the
/// trailer dictionary when its closing `>>` was found.
///
/// The lines are a lossy UTF-8 view — fine for the numeric xref entries,
/// wrong for the trailer: an encrypted file's `/ID` strings are arbitrary
/// bytes, every byte outside UTF-8 becomes U+FFFD in the view, and the key
/// derived from that `/ID` opens nothing. The trailer is parsed from these
/// raw bytes instead.
type XrefSection = (SectionLines, Option<Vec<u8>>);

fn read_until_trailer<R: Read + Seek>(reader: &mut R) -> std::io::Result<XrefSection> {
    // Read in chunks until we find "trailer" keyword followed by a dict,
    // followed by "startxref" or ">>" closing the dict.
    // Most xref tables are <1MB. We cap at 32MB to prevent runaway reads.
    const CHUNK_SIZE: usize = 256 * 1024;
    const MAX_TOTAL: usize = 32 * 1024 * 1024;

    // Grown to what is read, not reserved and zeroed a chunk at a time: most
    // sections are a few hundred bytes, and a 256 KB block zeroed before each
    // read was most of what opening a small file allocated.
    let mut data = Vec::new();
    let mut total_read = 0usize;
    let mut found_end = false;
    let mut trailer_dict: Option<Vec<u8>> = None;
    // Where the search for `trailer` resumes: bytes already searched are not
    // searched again as the section grows, which made a long table cost the
    // square of its chunks.
    let mut searched = 0usize;

    loop {
        let n = reader
            .by_ref()
            .take(CHUNK_SIZE as u64)
            .read_to_end(&mut data)?;
        total_read += n;

        if n == 0 {
            break; // EOF
        }

        // Search for the end of the trailer section: the `>>` that closes
        // the trailer dictionary, then "startxref" or "%%EOF".
        //
        // The closing `>>` is the one that brings the `<<`/`>>` depth back
        // to zero, not the first `>>` after the keyword. §7.5.5 puts no
        // limit on what the trailer dictionary nests, and a writer that
        // carries `/DecodeParms<</Columns 7/Predictor 12>>` in it is
        // conforming; cutting at the inner `>>` left the text ending inside
        // the `/ID` strings that followed, and every entry after them —
        // `/Encrypt` on an AES-encrypted pdfium test file — was lost.
        let found = memchr::memmem::find(&data[searched..], b"trailer").map(|at| searched + at);
        // A keyword cut by the chunk's end is found once the rest arrives.
        searched = match found {
            Some(at) => at,
            None => data.len().saturating_sub(b"trailer".len() - 1),
        };
        if let Some(trailer_pos) = found {
            let after_trailer = &data[trailer_pos + 7..];
            if let Some(dict_end) = matching_dict_close(after_trailer) {
                // Check if we also have "startxref" after ">>"
                let after_dict = &after_trailer[dict_end + 2..];
                if find_bytes(after_dict, b"startxref").is_some() || after_dict.len() > 20 {
                    found_end = true;
                    if let Some(dict_start) = find_bytes(after_trailer, b"<<") {
                        trailer_dict = Some(after_trailer[dict_start..dict_end + 2].to_vec());
                    }
                    // Truncate to just past the trailer dict + a bit more
                    let end_pos = trailer_pos + 7 + dict_end + 2 + 50.min(after_dict.len());
                    data.truncate(end_pos);
                    break;
                }
            }
        }

        if total_read >= MAX_TOTAL {
            break;
        }
    }

    if !found_end {
        // Fallback: if we didn't find trailer end in 32MB, use what we have
        log::warn!(
            "Could not find trailer end marker within {}MB of xref",
            total_read / (1024 * 1024)
        );
    }

    crate::work::add(crate::work::Work::XrefBufferBytes, data.capacity());
    // The buffer grew by doubling; the room left over is handed back before
    // the entries are parsed, so the parse holds the section's size.
    data.shrink_to_fit();
    // Split into lines handling CR, LF, and CRLF. Valid UTF-8 becomes the
    // text without a copy; any other byte is replaced, as before.
    let text = match String::from_utf8(data) {
        Ok(text) => text,
        Err(e) => String::from_utf8_lossy(e.as_bytes()).into_owned(),
    };
    Ok((SectionLines::new(text)?, trailer_dict))
}

/// Find the position of a byte pattern in a byte slice.
fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[cfg(test)]
#[path = "_tests/xref__tests.rs"]
mod tests;
