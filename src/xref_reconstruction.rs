//! Cross-reference table reconstruction for damaged PDFs.
//!
//! When the xref table is corrupted, missing, or incomplete, this module
//! provides functionality to reconstruct it by scanning the entire PDF file
//! for object markers.
//!
//! This is a fallback mechanism used only when standard xref parsing fails.

// Values read from the file enter here: a cast that truncates, wraps or drops
// a sign turns an out-of-range value into a plausible wrong one.
#![deny(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
use crate::error::{Error, Result};
use crate::object::{Object, ObjectRef};
use crate::parser::parse_object;
use crate::xref::{CrossRefTable, XRefEntry, XRefEntryType};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::sync::LazyLock;

static RE_OBJ_PATTERN: LazyLock<regex::bytes::Regex> =
    LazyLock::new(|| regex::bytes::Regex::new(r"(\d+)\s+(\d+)\s+obj").unwrap());
static RE_TRAILER: LazyLock<regex::bytes::Regex> =
    LazyLock::new(|| regex::bytes::Regex::new(r"trailer\s*<<").unwrap());
static RE_XREF_TYPE: LazyLock<regex::bytes::Regex> =
    LazyLock::new(|| regex::bytes::Regex::new(r"/Type\s*/XRef\b").unwrap());

/// Entries of a cross-reference stream's dictionary that describe the stream
/// itself (Tables 5 and 17), not the document; the rest are the trailer's
/// (§7.5.8.2).
const XREF_STREAM_KEYS: [&str; 7] = [
    "Type",
    "W",
    "Index",
    "Filter",
    "DecodeParms",
    "Length",
    "DL",
];

/// The dictionaries of the file's cross-reference streams, each as a trailer
/// with the stream's own entries removed, with the offset of its object. A
/// file that uses cross-reference streams has no `trailer` keyword; its
/// trailer entries are in these dictionaries (§7.5.8.1–2).
///
/// `headers` are the `(start, end)` of every `N G obj` match in file order,
/// and `xref_types` the start of every `/Type /XRef` match, from the scan in
/// [`reconstruct_xref`]; `len` is the file's length.
fn xref_stream_trailers<R: Read + Seek>(
    reader: &mut R,
    headers: &[(u64, u64)],
    xref_types: &[u64],
    len: u64,
) -> Result<Vec<(u64, Object)>> {
    let mut found = Vec::new();
    let mut parsed_up_to = None;
    for &m in xref_types {
        // The object this dictionary belongs to: the last header before it.
        let at = headers.partition_point(|&(h, _)| h < m);
        let Some(&(start, end)) = at.checked_sub(1).and_then(|i| headers.get(i)) else {
            continue;
        };
        if parsed_up_to == Some(start) {
            continue;
        }
        parsed_up_to = Some(start);
        // An object ends before the next one begins. Read as far as the end
        // of the file, a stream with no `endstream` was searched to the end
        // once per object: quadratic in their number.
        let next = headers.get(at).map_or(len, |&(h, _)| h);
        let Ok(parsed) = parse_object_between(reader, end, next)? else {
            continue;
        };
        let Some(dict) = parsed.as_dict() else {
            continue;
        };
        if dict.get("Type").and_then(|t| t.as_name()) != Some("XRef") {
            continue;
        }
        let mut trailer = dict.clone();
        for key in XREF_STREAM_KEYS {
            trailer.remove(key);
        }
        found.push((start, Object::Dictionary(trailer)));
    }
    Ok(found)
}

/// The bytes a window of the reconstruction scan advances by.
const SCAN_STEP: usize = 8 << 20;

/// The bytes each window reads past its step, so a match that starts in
/// the step is wholly in the window: far more than an object header or a
/// `trailer <<` is long.
const SCAN_OVERLAP: usize = 64 << 10;

/// Up to `n` of the reader's bytes from `offset`, fewer at its end.
fn read_bytes_at<R: Read + Seek>(reader: &mut R, offset: u64, n: usize) -> Result<Vec<u8>> {
    reader.seek(SeekFrom::Start(offset))?;
    let mut buf = Vec::with_capacity(n);
    reader.by_ref().take(n as u64).read_to_end(&mut buf)?;
    Ok(buf)
}

/// Parse the object that begins at `start`, reading no further than `end`:
/// the bytes are read a part at a time, more until the object parses with
/// bytes to spare after it, or `end` is reached. A parse of the whole range
/// gives the same object, and the error it gives is the `Err` returned.
fn parse_object_between<R: Read + Seek>(
    reader: &mut R,
    start: u64,
    end: u64,
) -> Result<std::result::Result<Object, String>> {
    // Bytes that must follow a parsed object before `end`, so that the
    // parse could not have read differently with more.
    const SETTLED: usize = 32;
    let span = end.saturating_sub(start);
    let mut want = 64u64 << 10;
    loop {
        let n = usize::try_from(want.min(span)).unwrap_or(usize::MAX);
        let buf = read_bytes_at(reader, start, n)?;
        let at_end = n as u64 == span || buf.len() < n;
        match parse_object(&buf) {
            Ok((rest, obj)) if at_end || rest.len() >= SETTLED => return Ok(Ok(obj)),
            Err(e) if at_end => return Ok(Err(e.to_string())),
            _ => want = want.saturating_mul(2),
        }
    }
}

/// White space and comments skipped a byte at a time — §7.2.3: "a comment
/// ... shall be treated as a single white-space character".
#[derive(Default)]
struct WhiteSpaceSkip {
    in_comment: bool,
}

impl WhiteSpaceSkip {
    /// Whether `b`, the next byte, is the first that is neither white space
    /// nor in a comment. The line end that ends a comment is white space.
    fn significant(&mut self, b: u8) -> bool {
        if self.in_comment {
            if b == b'\n' || b == b'\r' {
                self.in_comment = false;
            }
            return false;
        }
        if b.is_ascii_whitespace() {
            return false;
        }
        if b == b'%' {
            self.in_comment = true;
            return false;
        }
        true
    }
}

/// The first byte at or after `idx` of `window` (the reader's bytes from
/// `base`; `len` is the file's length) that is neither white space nor in a
/// comment, reading on past the window when they run to its end. `None` at
/// the end of the file.
fn first_byte_after_white_space<R: Read + Seek>(
    reader: &mut R,
    window: &[u8],
    idx: usize,
    base: u64,
    len: u64,
) -> Result<Option<u8>> {
    let mut skip = WhiteSpaceSkip::default();
    if let Some(&b) = window
        .get(idx..)
        .unwrap_or_default()
        .iter()
        .find(|&&b| skip.significant(b))
    {
        return Ok(Some(b));
    }
    let mut at = base + window.len() as u64;
    while at < len {
        let chunk = read_bytes_at(reader, at, SCAN_OVERLAP)?;
        if chunk.is_empty() {
            break;
        }
        if let Some(&b) = chunk.iter().find(|&&b| skip.significant(b)) {
            return Ok(Some(b));
        }
        at += chunk.len() as u64;
    }
    Ok(None)
}

/// Reconstruct the cross-reference table by scanning the entire PDF file.
///
/// This function scans for "N G obj" patterns throughout the file and builds
/// an xref table from the discovered objects. It also attempts to find the
/// trailer dictionary and identify the catalog.
///
/// # Memory
///
/// The file is scanned in windows of a few MiB, never read whole, so a
/// damaged file of any size is repaired in bounded memory. Each object and
/// trailer the scan finds is read on its own.
///
/// # Returns
///
/// The reconstructed cross-reference table, the trailer, and any SYNTHETIC
/// objects the caller must inject (they have no byte offset in the file).
/// Synthetic objects appear only when the file's own Catalog / page-tree root did
/// not survive and one had to be rebuilt from the orphaned pages; the vector is
/// empty in every ordinary reconstruction.
///
/// # Errors
///
/// Returns an error if:
/// - The file cannot be read
/// - No objects are found during scanning
/// - No catalog, page-tree root, or page object survived to rebuild from
///
/// # Example
///
/// ```no_run
/// # use std::fs::File;
/// # use std::io::BufReader;
/// # use pdf_oxide::xref_reconstruction::reconstruct_xref;
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let file = File::open("damaged.pdf")?;
/// let mut reader = BufReader::new(file);
/// let (xref, trailer, _synthetic) = reconstruct_xref(&mut reader)?;
/// println!("Reconstructed {} objects", xref.len());
/// # Ok(())
/// # }
/// ```
pub fn reconstruct_xref<R: Read + Seek>(
    reader: &mut R,
) -> Result<(CrossRefTable, Object, Vec<(ObjectRef, Object)>)> {
    log::info!("Reconstructing xref table by scanning file...");

    // The file is scanned a window at a time, not read whole: a damaged
    // file is as large as any other. Each pattern's scan resumes where its
    // last match ended, as a scan of the whole file does, and a match that
    // starts in a window's step lies wholly in the window (`SCAN_OVERLAP`),
    // so the windows find the matches the whole file would.
    let len = reader.seek(SeekFrom::End(0))?;

    log::debug!("File size: {} bytes", len);

    let mut xref = CrossRefTable::new();
    let mut objects_found = 0;
    // Every `N G obj` match, `(start, end)`, in file order; and where each
    // `trailer <<` and `/Type /XRef` starts.
    let mut headers: Vec<(u64, u64)> = Vec::new();
    let mut trailer_starts: Vec<u64> = Vec::new();
    let mut xref_types: Vec<u64> = Vec::new();
    let (mut obj_resume, mut trailer_resume, mut xref_type_resume) = (0u64, 0u64, 0u64);

    // The last object of the file, and the entry its number had before it.
    let mut last_object: Option<(u32, u64, Option<XRefEntry>)> = None;

    let mut at = 0u64;
    while at < len {
        let window = read_bytes_at(reader, at, SCAN_STEP + SCAN_OVERLAP)?;
        if window.is_empty() {
            break;
        }
        let last = at + window.len() as u64 >= len;
        // The matches this window owns start before `to`.
        let to = if last {
            window.len()
        } else {
            SCAN_STEP.min(window.len())
        };
        let resume_in = |resume: u64| {
            usize::try_from(resume.saturating_sub(at)).map_or(window.len(), |r| r.min(window.len()))
        };

        // Scan for "N G obj" patterns
        // Pattern: one or more digits, whitespace, one or more digits, whitespace, "obj"
        let mut pos = resume_in(obj_resume);
        while let Some(capture) = RE_OBJ_PATTERN.captures_at(&window, pos) {
            let Some(full_match) = capture.get(0) else {
                break;
            };
            if full_match.start() >= to {
                break;
            }
            pos = full_match.end();
            obj_resume = at + full_match.end() as u64;
            headers.push((at + full_match.start() as u64, obj_resume));

            let obj_num_bytes = match capture.get(1) {
                Some(m) => m.as_bytes(),
                None => continue,
            };
            let gen_num_bytes = match capture.get(2) {
                Some(m) => m.as_bytes(),
                None => continue,
            };

            let offset = at + full_match.start() as u64;

            // Parse object and generation numbers
            let obj_num: u32 = match std::str::from_utf8(obj_num_bytes)
                .ok()
                .and_then(|s| s.parse().ok())
            {
                Some(n) => n,
                None => {
                    log::warn!("Failed to parse object number at offset {}", offset);
                    continue;
                },
            };

            // Annex C (Table C.1): a file holds at most 8,388,607 indirect
            // objects, so a larger number is not an object header but digits
            // that happen to precede `0 obj` (a date string, say). Kept, it
            // made every number up to it an object of the file, and a writer
            // keeping the numbering wrote a table that long.
            if obj_num > crate::xref::MAX_OBJECT_NUMBER {
                log::warn!(
                    "Skipping object number {obj_num} at offset {offset}: past the limit of {}",
                    crate::xref::MAX_OBJECT_NUMBER
                );
                continue;
            }

            let gen_num: u16 = match std::str::from_utf8(gen_num_bytes)
                .ok()
                .and_then(|s| s.parse().ok())
            {
                Some(n) => n,
                None => {
                    log::warn!("Failed to parse generation number at offset {}", offset);
                    continue;
                },
            };

            // SPEC COMPLIANCE FIX: Validate that this is actually an object header
            // PDF Spec: ISO 32000-1:2008, Section 7.5.4 - Cross-Reference Table
            //
            // Previous implementation would add ANY "N G obj" pattern to the xref table,
            // even if it appeared inside strings, comments, or corrupted data.
            //
            // This creates security risks:
            // 1. False positives can point to invalid object locations
            // 2. Can cause crashes when trying to parse non-object data as objects
            // 3. Malicious PDFs can craft fake object headers to confuse parsers
            //
            // Correct behavior: Validate that the pattern is followed by valid object syntax
            //
            // Check if the next bytes after "obj" form a valid PDF object
            // We do basic validation: look for dictionary start, array start, or primitive values
            //
            // Skip whitespace — and comments, which §7.2.3 makes white
            // space: "a comment ... shall be treated as a single white-space
            // character". Hand-written fixtures annotate their headers
            // (`5 0 obj      % Page object`), and judging the header by the
            // `%` rejected every such object as a false positive, so a file
            // with no usable xref lost its pages. The end of the file
            // there validates nothing and rejects nothing.
            if let Some(next_byte) =
                first_byte_after_white_space(reader, &window, full_match.end(), at, len)?
            {
                // Valid object should start with:
                // - << (dictionary)
                // - [ (array)
                // - < (hex string or dict - ambiguous at this point)
                // - ( (literal string)
                // - / (name)
                // - t, f, n (true, false, null)
                // - digit or - (number)
                let is_valid_object_start =
                    matches!(next_byte, b'<' | b'[' | b'(' | b'/' | b't' | b'f' | b'n' | b'-')
                        || next_byte.is_ascii_digit();

                if !is_valid_object_start {
                    log::debug!(
                        "Skipping false positive object header at offset {} (next byte: 0x{:02x} '{}')",
                        offset,
                        next_byte,
                        if next_byte.is_ascii_graphic() {
                            next_byte as char
                        } else {
                            '?'
                        }
                    );
                    continue;
                }

                log::debug!("Validated object {} gen {} at offset {}", obj_num, gen_num, offset);
            }

            // Add to xref table
            let entry = XRefEntry::uncompressed(offset, gen_num);
            last_object = Some((obj_num, obj_resume, xref.get(obj_num).cloned()));
            xref.add_entry(obj_num, entry);
            objects_found += 1;
        }

        let mut pos = resume_in(trailer_resume);
        while let Some(m) = RE_TRAILER.find_at(&window, pos) {
            if m.start() >= to {
                break;
            }
            pos = m.end();
            trailer_resume = at + m.end() as u64;
            trailer_starts.push(at + m.start() as u64);
        }

        let mut pos = resume_in(xref_type_resume);
        while let Some(m) = RE_XREF_TYPE.find_at(&window, pos) {
            if m.start() >= to {
                break;
            }
            pos = m.end();
            xref_type_resume = at + m.end() as u64;
            xref_types.push(at + m.start() as u64);
        }

        if last {
            break;
        }
        at += SCAN_STEP as u64;
    }

    // An update that was being written when the file broke off ends in a part of an
    // object, which takes nothing from the whole one before it (§7.5.6).
    if let Some((number, start, Some(before))) = last_object {
        if is_cut_off(reader, start, len)? {
            log::warn!(
                "Object {number} is cut off by the end of the file; its definition at offset {} \
                 is used",
                before.offset
            );
            xref.add_entry(number, before);
        }
    }

    log::info!("Reconstructed xref with {} objects", objects_found);

    if objects_found == 0 {
        return Err(Error::InvalidPdf("No objects found during xref reconstruction".to_string()));
    }

    // Try to find the trailer dictionary
    let found = FoundInScan {
        headers: &headers,
        trailer_starts: &trailer_starts,
        xref_types: &xref_types,
        len,
    };
    let (trailer, synthetic) = find_trailer(reader, &mut xref, &found)?;

    Ok((xref, trailer, synthetic))
}

/// Whether the file, of `len` bytes, ends within the object whose value starts at `start`:
/// the value has no end, or it may go on after the last byte of the file.
fn is_cut_off<R: Read + Seek>(reader: &mut R, start: u64, len: u64) -> Result<bool> {
    let tail_start = start.max(len.saturating_sub(SCAN_OVERLAP as u64));
    let tail = read_bytes_at(reader, tail_start, SCAN_OVERLAP)?;
    if memchr::memmem::find(&tail, b"endobj").is_some() {
        return Ok(false);
    }
    let body = read_bytes_at(reader, start, usize::try_from(len - start).unwrap_or(usize::MAX))?;
    Ok(match parse_object(&body) {
        Ok((rest, _)) if !rest.trim_ascii().is_empty() => false,
        Ok(_) => !is_closed(body),
        Err(_) => true,
    })
}

/// Whether the value that `body` is has an end of its own, as a number or a name has not.
fn is_closed(mut body: Vec<u8>) -> bool {
    body.truncate(body.trim_ascii_end().len());
    let is_stream = body.ends_with(b"endstream");
    if !is_stream && !matches!(body.last(), Some(b'>' | b']' | b')')) {
        return false;
    }
    // One that is open takes in what comes next.
    body.extend_from_slice(b" null");
    match parse_object(&body) {
        // The dictionary of a stream whose data was not written is no value yet.
        Ok((rest, Object::Dictionary(entries))) => {
            rest.trim_ascii() == b"null" && !entries.contains_key("Length")
        },
        Ok((rest, _)) => rest.trim_ascii() == b"null",
        Err(_) => false,
    }
}

/// What the reconstruction scan found besides objects, for the trailer
/// search: every `N G obj` match `(start, end)`, the starts of `trailer <<`
/// and of `/Type /XRef`, all in file order, and the file's length.
struct FoundInScan<'a> {
    headers: &'a [(u64, u64)],
    trailer_starts: &'a [u64],
    xref_types: &'a [u64],
    len: u64,
}

/// Find and parse the trailer dictionary.
///
/// Searches for "trailer" keyword in the file and attempts to parse the
/// dictionary that follows. If not found, attempts to reconstruct a minimal
/// trailer by finding the catalog object.
fn find_trailer<R: Read + Seek>(
    reader: &mut R,
    xref: &mut CrossRefTable,
    found: &FoundInScan<'_>,
) -> Result<(Object, Vec<(ObjectRef, Object)>)> {
    log::debug!("Searching for trailer dictionary...");

    // Search for all "trailer" keywords and prefer the last valid one.
    // Per ISO 32000-1:2008 Section 7.5.5, the most recent trailer (from the
    // latest incremental update) takes precedence. Using the first trailer can
    // miss /Encrypt entries added in later revisions.
    // The chosen /Root-bearing trailer plus the byte offset it was parsed
    // from (RE_TRAILER yields matches in ascending file order, so a later
    // offset = a more recent incremental update).
    let mut best_trailer: Option<(Object, u64)> = None;
    // /Encrypt /ID /Info salvaged from /Root-less parsed trailers, each
    // tracked with the offset it came from. If no /Root-bearing trailer
    // exists and we synthesize a minimal one, an encrypted file's /Encrypt
    // (and /ID, used for the encryption key) would otherwise be lost, making
    // the document undecryptable. Per ISO 32000-1 §7.5.5 the most recent
    // occurrence wins — including over a /Root-bearing trailer that appears
    // earlier in the file.
    let mut salvaged: HashMap<String, (Object, u64)> = HashMap::new();
    // A trailer's dictionary ends before the next `trailer <<`. Parsing each
    // one as far as the end of the file parsed the rest of a file of
    // unterminated `trailer <<` once for each of them.
    let trailer_starts = found.trailer_starts;
    let mut candidates: Vec<(u64, Object)> = Vec::new();
    for (k, &trailer_start) in trailer_starts.iter().enumerate() {
        log::debug!("Found trailer keyword at offset {}", trailer_start);
        let trailer_keyword_end = trailer_start + 7; // len("trailer")
        let end = trailer_starts.get(k + 1).copied().unwrap_or(found.len);
        match parse_object_between(reader, trailer_keyword_end, end)? {
            Ok(obj) => candidates.push((trailer_start, obj)),
            Err(e) => {
                log::warn!("Failed to parse trailer dictionary at offset {}: {}", trailer_start, e);
            },
        }
    }
    // A cross-reference stream's dictionary is a trailer too, and the two
    // kinds are taken in file order: a hybrid file or an update can mix them.
    candidates.extend(xref_stream_trailers(reader, found.headers, found.xref_types, found.len)?);
    candidates.sort_by_key(|(off, _)| *off);
    for (trailer_start, obj) in candidates {
        // Only accept a parsed trailer that actually carries /Root.
        // A Linearized file's sparse end-of-file trailer legitimately
        // omits /Root — the Catalog is reachable via the linearization
        // parameters / first xref chain, not the trailing trailer. Accepting
        // a /Root-less trailer here would short-circuit Catalog discovery and
        // fail downstream with "Trailer missing /Root entry". The *last*
        // /Root-bearing trailer still wins for /Root itself.
        if obj.as_dict().is_some_and(|d| d.get("Root").is_some()) {
            best_trailer = Some((obj, trailer_start));
        } else {
            if let Some(d) = obj.as_dict() {
                for key in ["Encrypt", "ID", "Info"] {
                    if let Some(v) = d.get(key) {
                        salvaged.insert(key.to_string(), (v.clone(), trailer_start));
                    }
                }
            }
            log::debug!(
                "Parsed trailer at offset {} has no /Root — skipping (Catalog located by object scan; /Encrypt /ID /Info preserved)",
                trailer_start
            );
        }
    }
    if let Some((mut trailer, best_off)) = best_trailer {
        // Merge salvaged /Encrypt /ID /Info from /Root-less trailers using
        // most-recent-occurrence-wins (ISO 32000-1 §7.5.5): a salvaged value
        // overrides the /Root-bearing trailer's only when it was parsed from
        // a *later* offset (a newer incremental update — e.g. a sparse
        // trailer that adds encryption or rotates the file ID), and always
        // fills a key the /Root-bearing trailer lacks. An earlier /Root-less
        // value never clobbers a newer explicit one.
        if !salvaged.is_empty() {
            if let Object::Dictionary(d) = &mut trailer {
                #[expect(
                    clippy::iter_over_hash_type,
                    reason = "the keys are distinct, and each is judged by its own offset"
                )]
                for (key, (value, off)) in &salvaged {
                    match d.get(key) {
                        Some(_) if *off <= best_off => {}, // existing is newer/equal
                        _ => {
                            d.insert(key.clone(), value.clone());
                        },
                    }
                }
            }
        }
        log::info!("Successfully parsed trailer dictionary (last /Root-bearing occurrence)");
        // A parsed /Root-bearing trailer needs no synthesis.
        return Ok((trailer, Vec::new()));
    }

    // No /Root-bearing trailer found — synthesize one by scanning objects
    // for /Type /Catalog (handles Linearized files whose only trailer is the
    // sparse, /Root-less end-of-file trailer).
    log::info!(
        "No /Root-bearing trailer found; reconstructing minimal trailer via Catalog scan..."
    );
    let salvaged_values: HashMap<String, Object> =
        salvaged.into_iter().map(|(k, (v, _))| (k, v)).collect();
    reconstruct_minimal_trailer(reader, xref, &salvaged_values)
}

/// Reconstruct a minimal trailer dictionary.
///
/// Scans objects to find the catalog (object with /Type /Catalog) and
/// creates a minimal trailer with the required entries, plus any
/// `salvaged` entries (/Encrypt, /ID, /Info) carried over from a
/// /Root-less parsed trailer so encrypted documents remain decryptable.
fn reconstruct_minimal_trailer<R: Read + Seek>(
    reader: &mut R,
    xref: &mut CrossRefTable,
    salvaged: &HashMap<String, Object>,
) -> Result<(Object, Vec<(ObjectRef, Object)>)> {
    log::debug!("Scanning objects to find catalog...");

    // We need to find the catalog object
    // The catalog is an object with /Type /Catalog
    let mut catalog_ref = None;

    // Scan objects looking for the catalog. `all_object_numbers()` is
    // `HashMap`-backed, so iterating it directly is nondeterministic: a
    // bounded scan over an arbitrary subset can miss the Catalog on
    // different runs (even for a ~114-object Linearized file).
    // `smallest_object_numbers` is deterministic, visits low-numbered
    // objects first (where the Catalog conventionally lives), and bounds the
    // candidate set *before* sorting so a maliciously sparse/huge xref stays
    // O(n log MAX_SCAN) time / O(MAX_SCAN) memory.
    const MAX_SCAN: usize = 4096;
    let mut reads = ObjectReads::new(reader, xref);
    let obj_nums = xref.smallest_object_numbers(MAX_SCAN);
    let mut checked = 0usize;
    for obj_num in obj_nums {
        if checked >= MAX_SCAN {
            break;
        }

        if let Some(entry) = xref.get(obj_num) {
            if !entry.in_use {
                continue;
            }
            checked += 1;

            // Try to load and check this object
            match load_object_within(reader, entry.offset, &mut reads) {
                Ok(obj) => {
                    if is_catalog(&obj) {
                        log::info!("Found catalog: object {} gen {}", obj_num, entry.generation);
                        catalog_ref = Some((obj_num, entry.generation));
                        break;
                    }
                },
                Err(e) => {
                    log::debug!(
                        "Failed to load object {} at offset {}: {}",
                        obj_num,
                        entry.offset,
                        e
                    );
                    continue;
                },
            }
        }
    }

    // No Catalog anywhere in the surviving objects. This is the truncated-file
    // case (a web crawl capped mid-stream, an incremental update lost its tail):
    // the Catalog and page-tree root lived at the end and are gone, but the page
    // objects themselves survived. Rebuild a Catalog from those pages rather than
    // declaring the whole document a total loss. `synthetic` carries the objects
    // we invent - they have no byte offset, so the caller injects them into the
    // object cache.
    let (root_ref, synthetic) = match catalog_ref {
        Some((cat_num, cat_gen)) => (ObjectRef::new(cat_num, cat_gen), Vec::new()),
        None => synthesize_catalog_from_pages(reader, xref)?,
    };

    // Create minimal trailer dictionary
    let mut trailer_dict = HashMap::new();
    trailer_dict.insert("Root".to_string(), Object::Reference(root_ref));
    // Table 15: /Size is "1 greater than the highest object number defined in
    // the file" — not the number of objects found. A sparsely numbered file
    // has fewer, and a writer that takes new numbers from /Size then reuses
    // one that exists.
    let highest = xref
        .entries
        .keys()
        .copied()
        .chain(synthetic.iter().map(|(r, _)| r.id))
        .max()
        .unwrap_or(0);
    trailer_dict.insert("Size".to_string(), Object::Integer(i64::from(highest) + 1));

    // Carry over /Encrypt, /ID, /Info salvaged from a skipped /Root-less
    // trailer. Never clobber the Root/Size we just computed.
    #[expect(clippy::iter_over_hash_type, reason = "the keys are distinct")]
    for (key, value) in salvaged {
        if key != "Root" && key != "Size" {
            trailer_dict.insert(key.clone(), value.clone());
        }
    }

    Ok((Object::Dictionary(trailer_dict), synthetic))
}

/// Rebuild a Catalog (and, if needed, a page-tree root) from the surviving page
/// objects of a truncated file, returning the Root reference and the SYNTHETIC
/// objects to inject.
///
/// Two cases, in order of fidelity:
///  1. A `/Type /Pages` node survived (the page-tree root, or any internal node).
///     Prefer a root - a `/Pages` with no `/Parent` - and point a synthesized
///     Catalog at it, preserving the file's own tree and its inherited attributes.
///  2. No `/Pages` survived: collect every `/Type /Page` object and hang them off
///     a synthesized flat `/Pages` node, then a Catalog. Page order follows object
///     number (the conventional page order). The flat node carries a default
///     `/MediaBox` so a page that relied on inheritance from its lost parent still
///     has a media box to fall back to.
///
/// Returns `Error::InvalidPdf` only when NEITHER a `/Pages` nor any `/Type /Page`
/// survived - there is genuinely nothing to show.
fn synthesize_catalog_from_pages<R: Read + Seek>(
    reader: &mut R,
    xref: &mut CrossRefTable,
) -> Result<(ObjectRef, Vec<(ObjectRef, Object)>)> {
    // Free object numbers for the objects we invent: above every surviving one.
    //
    // The numbers come from the file's own object numbering, and this path
    // runs only on files that are already malformed — so hostile input is
    // guaranteed here rather than merely possible. `max_obj + 1` on a file
    // containing `4294967295 0 obj` panics in debug and wraps in release (no
    // profile sets `overflow-checks`), and the wrapped number then collides
    // with a real object, placing the synthetic page tree on top of it.
    //
    // A number the file only NAMES is not free either: a page whose /Contents
    // points at an object the file lost still names it, and a synthetic
    // Catalog numbered there would read as that content stream (and the save
    // would write the number twice). Such numbers are stepped over, not
    // numbered past: the names are read from raw bytes, where a page's text or
    // binary data can look like a reference to any number at all.
    let max_obj = xref.all_object_numbers().max().unwrap_or(0);
    let named = referenced_object_numbers_above(reader, max_obj);
    let next_free = |after: u32| -> Option<u32> {
        let mut n = after.checked_add(1)?;
        while named.contains(&n) {
            n = n.checked_add(1)?;
        }
        Some(n)
    };
    let Some(catalog_num) = next_free(max_obj) else {
        return Err(Error::InvalidPdf(
            "Cannot reconstruct: the file's object numbering leaves no free number \
             for a synthesized Catalog"
                .to_string(),
        ));
    };

    // Deterministic, low-first scan (the same bound the Catalog scan uses).
    const MAX_SCAN: usize = 4096;
    let mut reads = ObjectReads::new(reader, xref);
    let obj_nums = xref.smallest_object_numbers(MAX_SCAN);

    // Look for a surviving /Type /Pages node - prefer a genuine ROOT (no /Parent).
    let mut pages_root: Option<u32> = None;
    let mut pages_any: Option<u32> = None;
    let mut page_objs: Vec<u32> = Vec::new();
    for obj_num in obj_nums {
        let Some(entry) = xref.get(obj_num) else {
            continue;
        };
        if !entry.in_use {
            continue;
        }
        let Ok(obj) = load_object_within(reader, entry.offset, &mut reads) else {
            continue;
        };
        let Some(dict) = obj.as_dict() else { continue };
        match dict.get("Type").and_then(|t| t.as_name()) {
            Some("Pages") => {
                pages_any.get_or_insert(obj_num);
                if dict.get("Parent").is_none() {
                    pages_root.get_or_insert(obj_num);
                }
            },
            Some("Page") => page_objs.push(obj_num),
            _ => {},
        }
    }

    // Case 1: a /Pages node survived - point a Catalog at the best one.
    if let Some(root) = pages_root.or(pages_any) {
        log::info!("Recovery: synthesizing Catalog -> surviving /Pages object {root}");
        let catalog = catalog_dict(ObjectRef::new(root, 0));
        return Ok((
            ObjectRef::new(catalog_num, 0),
            vec![(ObjectRef::new(catalog_num, 0), catalog)],
        ));
    }

    // Case 2: no uncompressed page survived. Before giving up, look inside any
    // surviving object streams (/Type /ObjStm): PDF 1.5+ files routinely pack the
    // Catalog, page-tree nodes and page dictionaries into ObjStms, which the
    // offset scan above cannot see (it only finds `N G obj` markers). Each object
    // has its real number there, so an entry for it lets the refs - including
    // those to /Contents streams, which live UNCOMPRESSED in the rebuilt xref -
    // resolve normally.
    if page_objs.is_empty() {
        if let Some(found) = recover_from_objstms(reader, xref, catalog_num) {
            // An object that stands after the stream was written by an update, and is
            // the newer one of its number (§7.5.6).
            let place = |xref: &CrossRefTable, id: u32| {
                xref.get(id)
                    .filter(|entry| entry.in_use && entry.entry_type == XRefEntryType::Uncompressed)
                    .map(|entry| entry.offset)
            };
            for (member, stream) in found.packed {
                if place(xref, member) > place(xref, stream) {
                    continue;
                }
                xref.add_entry(
                    member,
                    XRefEntry::compressed(u64::from(stream), XRefEntry::NO_INDEX),
                );
            }
            return Ok((found.root, found.synthetic));
        }
        return Err(Error::InvalidPdf(
            "Could not find catalog or any page in reconstructed xref".to_string(),
        ));
    }
    page_objs.sort_unstable();
    log::info!("Recovery: synthesizing flat /Pages over {} orphan pages", page_objs.len());
    let Some(pages_num) = next_free(catalog_num) else {
        return Err(Error::InvalidPdf(
            "Cannot reconstruct: the file's object numbering leaves no free number \
             for a synthesized /Pages node"
                .to_string(),
        ));
    };
    let kids: Vec<Object> = page_objs
        .iter()
        .map(|&n| Object::Reference(ObjectRef::new(n, 0)))
        .collect();
    let mut pages = HashMap::new();
    pages.insert("Type".to_string(), Object::Name("Pages".to_string()));
    pages.insert(
        "Count".to_string(),
        Object::Integer(i64::try_from(page_objs.len()).unwrap_or(i64::MAX)),
    );
    pages.insert("Kids".to_string(), Object::Array(kids));
    // Fallback media box for any page that inherited its size from the lost parent.
    pages.insert(
        "MediaBox".to_string(),
        Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(612),
            Object::Integer(792),
        ]),
    );
    let catalog = catalog_dict(ObjectRef::new(pages_num, 0));
    Ok((
        ObjectRef::new(catalog_num, 0),
        vec![
            (ObjectRef::new(pages_num, 0), Object::Dictionary(pages)),
            (ObjectRef::new(catalog_num, 0), catalog),
        ],
    ))
}

/// Every object number above `floor` that an `N G R` indirect reference in the
/// file names. Scanned over the raw bytes, so it also sees references inside
/// bodies the reader cannot parse, and text that merely looks like one. A
/// number past Annex C.2's limit is no object's and is left out.
pub(crate) fn referenced_object_numbers_above<R: Read + Seek>(
    reader: &mut R,
    floor: u32,
) -> std::collections::HashSet<u32> {
    // A reference is at most two numbers and `R`; this much carries over
    // between reads so one split across a chunk edge is still seen.
    const CARRY: usize = 40;
    const CHUNK: usize = 1 << 20;
    let mut named = std::collections::HashSet::new();
    if reader.seek(SeekFrom::Start(0)).is_err() {
        return named;
    }
    let mut buf: Vec<u8> = Vec::new();
    let mut chunk = vec![0u8; CHUNK];
    loop {
        let n = match reader.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        buf.extend_from_slice(&chunk[..n]);
        scan_references(&buf, |id| {
            if id > floor && id <= crate::xref::MAX_OBJECT_NUMBER {
                named.insert(id);
            }
        });
        let keep = buf.len().saturating_sub(CARRY);
        buf.drain(..keep);
    }
    named
}

/// Calls `found` with the object number of each reference in one buffer.
fn scan_references(buf: &[u8], mut found: impl FnMut(u32)) {
    let is_ws = |b: u8| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0c | 0);
    for (r, &b) in buf.iter().enumerate() {
        if b != b'R' || r == 0 || !is_ws(buf[r - 1]) {
            continue;
        }
        // Walk back over `<id> <ws> <gen> <ws>` from the R.
        let mut i = r;
        while i > 0 && is_ws(buf[i - 1]) {
            i -= 1;
        }
        let gen_end = i;
        while i > 0 && buf[i - 1].is_ascii_digit() {
            i -= 1;
        }
        if i == gen_end || i == 0 || !is_ws(buf[i - 1]) {
            continue;
        }
        while i > 0 && is_ws(buf[i - 1]) {
            i -= 1;
        }
        let id_end = i;
        while i > 0 && buf[i - 1].is_ascii_digit() {
            i -= 1;
        }
        if i == id_end {
            continue;
        }
        if let Some(id) = std::str::from_utf8(&buf[i..id_end])
            .ok()
            .and_then(|t| t.parse::<u32>().ok())
        {
            found(id);
        }
    }
}

/// A minimal `<< /Type /Catalog /Pages ref >>`.
fn catalog_dict(pages: ObjectRef) -> Object {
    let mut d = HashMap::new();
    d.insert("Type".to_string(), Object::Name("Catalog".to_string()));
    d.insert("Pages".to_string(), Object::Reference(pages));
    Object::Dictionary(d)
}

/// What the object streams of a damaged file hold.
struct PackedObjects {
    root: ObjectRef,
    /// The objects made up for the root, which the file does not have.
    synthetic: Vec<(ObjectRef, Object)>,
    /// Each object found, by its number, and the stream that holds it. They are not
    /// kept: a few kilobytes may hold gigabytes of them, and each is read from its
    /// stream when it is asked for, as in a file whose table is whole.
    packed: Vec<(u32, u32)>,
}

/// Recover pages packed inside object streams when no uncompressed page survived.
///
/// Decompresses every surviving `/Type /ObjStm` and names ALL objects it
/// contains (by their real numbers) so their cross-references resolve, then
/// anchors a Root: a real Catalog if one was packed in, otherwise a synthesized
/// Catalog over the ObjStm's own `/Pages` root or a flat `/Pages` of the packed
/// page dictionaries. `None` when no ObjStm yields a page.
fn recover_from_objstms<R: Read + Seek>(
    reader: &mut R,
    xref: &CrossRefTable,
    catalog_num: u32,
) -> Option<PackedObjects> {
    const MAX_SCAN: usize = 4096;
    let mut reads = ObjectReads::new(reader, xref);
    let mut packed: Vec<(u32, u32)> = Vec::new();
    let mut synthetic: Vec<(ObjectRef, Object)> = Vec::new();
    let mut catalog: Option<u32> = None;
    let mut pages_root: Option<u32> = None;
    let mut pages_any: Option<u32> = None;
    let mut page_objs: Vec<u32> = Vec::new();

    // First pass: which object streams there are, and the stream each one
    // extends. Only the numbers are kept; each stream is read again, one at a
    // time, in the second pass.
    let mut containers: Vec<u32> = Vec::new();
    let mut extends: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    for obj_num in xref.smallest_object_numbers(MAX_SCAN) {
        let Some(entry) = xref.get(obj_num) else {
            continue;
        };
        if !entry.in_use {
            continue;
        }
        let Ok(container) = load_object_within(reader, entry.offset, &mut reads) else {
            continue;
        };
        // Only /Type /ObjStm streams carry other objects.
        let Some(dict) = container.as_dict() else {
            continue;
        };
        if dict.get("Type").and_then(|t| t.as_name()) != Some("ObjStm") {
            continue;
        }
        if let Some(base) = dict.get("Extends").and_then(|e| e.as_reference()) {
            extends.insert(obj_num, base.id);
        }
        containers.push(obj_num);
    }
    // §7.5.7 Table 16: a stream naming another with /Extends follows it in
    // their collection. Read bases before their extensions, so an object
    // number defined in both is the extension's (the objects are listed in
    // order and a later one replaces an earlier). Each stream's depth along
    // its /Extends chain is found once, memoised, and bounded so a cycle ends.
    let mut depth: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
    for &start in &containers {
        let mut chain = Vec::new();
        let mut seen = std::collections::HashSet::new();
        let mut num = start;
        let base_depth = loop {
            if let Some(&d) = depth.get(&num) {
                break d;
            }
            match extends.get(&num) {
                Some(&base) if chain.len() <= containers.len() && seen.insert(num) => {
                    chain.push(num);
                    num = base;
                },
                _ => {
                    // A stream that extends nothing (or closes a cycle) is a base.
                    break 0;
                },
            }
        };
        for (i, n) in chain.iter().rev().enumerate() {
            depth.insert(*n, base_depth + i + 1);
        }
        depth.entry(num).or_insert(base_depth);
    }
    containers.sort_by_key(|num| (depth.get(num).copied().unwrap_or(0), *num));
    let streams: std::collections::HashSet<u32> = containers.iter().copied().collect();
    for obj_num in containers {
        let Some(entry) = xref.get(obj_num) else {
            continue;
        };
        let Ok(container) = load_object_within(reader, entry.offset, &mut reads) else {
            continue;
        };
        let container = crate::objstm::with_numbers_in_place(&container, |number| {
            let entry = xref.get(number.id).filter(|entry| {
                entry.in_use && entry.entry_type == crate::xref::XRefEntryType::Uncompressed
            })?;
            let number = load_object_within(reader, entry.offset, &mut reads).ok()?;
            number.as_integer()
        });
        let container = crate::object::with_filters_in_place(&container, &mut |at| {
            let entry = xref.get(at.id).filter(|entry| {
                entry.in_use && entry.entry_type == crate::xref::XRefEntryType::Uncompressed
            })?;
            let object = load_object_within(reader, entry.offset, &mut reads).ok()?;
            Some(std::sync::Arc::new(object))
        });
        let Ok(contained) = crate::objstm::parse_object_stream(&container) else {
            continue;
        };
        // `parse_object_stream` returns a HashMap, and the selections below are
        // all `get_or_insert` — first one seen wins. Walking it in hash order
        // therefore let the same damaged bytes recover a *different* /Root
        // between runs of the same binary. Ascending object number is the order
        // the sibling non-object-stream path already uses
        // (`smallest_object_numbers`), so use it here too.
        let mut contained: Vec<(u32, Object)> = contained.into_iter().collect();
        contained.sort_by_key(|(num, _)| *num);
        for (num, obj) in contained {
            match obj
                .as_dict()
                .and_then(|d| d.get("Type"))
                .and_then(|t| t.as_name())
            {
                Some("Catalog") => {
                    catalog.get_or_insert(num);
                },
                Some("Pages") => {
                    pages_any.get_or_insert(num);
                    if obj.as_dict().and_then(|d| d.get("Parent")).is_none() {
                        pages_root.get_or_insert(num);
                    }
                },
                Some("Page") => page_objs.push(num),
                _ => {},
            }
            // A stream stands for itself, whatever one says it holds (§7.5.7: no
            // stream is packed in another).
            if !streams.contains(&num) {
                packed.push((num, obj_num));
            }
        }
    }

    // A real Catalog was packed in - use it directly.
    if let Some(cat) = catalog {
        log::info!("Recovery: Catalog {cat} recovered from an object stream");
        return Some(PackedObjects {
            root: ObjectRef::new(cat, 0),
            synthetic,
            packed,
        });
    }

    // Free object numbers for anything we synthesize must clear EVERY packed
    // number too, not just the uncompressed max (compressed objects can outrank
    // it), or a synthetic Catalog could shadow a real recovered object.
    // Same hazard as `catalog_num` above: a packed object numbered at the
    // top of the range must not wrap when we reach past it. Saturating is the
    // right disposition here — this helper returns Option and its caller
    // simply declines to synthesize, rather than failing the whole recovery.
    let free_base = packed
        .iter()
        .map(|&(num, _)| num)
        .max()
        .map_or(catalog_num, |m| m.max(catalog_num.saturating_sub(1)).saturating_add(1));

    // Else anchor a synthesized Catalog on the best page tree we found.
    if let Some(root) = pages_root.or(pages_any) {
        let catalog = ObjectRef::new(free_base, 0);
        synthetic.push((catalog, catalog_dict(ObjectRef::new(root, 0))));
        return Some(PackedObjects {
            root: catalog,
            synthetic,
            packed,
        });
    }
    if page_objs.is_empty() {
        return None;
    }
    page_objs.sort_unstable();
    log::info!("Recovery: flat /Pages over {} ObjStm-packed pages", page_objs.len());
    let synth_catalog = free_base;
    let pages_num = free_base + 1;
    let kids: Vec<Object> = page_objs
        .iter()
        .map(|&n| Object::Reference(ObjectRef::new(n, 0)))
        .collect();
    let mut pages = HashMap::new();
    pages.insert("Type".to_string(), Object::Name("Pages".to_string()));
    pages.insert(
        "Count".to_string(),
        Object::Integer(i64::try_from(page_objs.len()).unwrap_or(i64::MAX)),
    );
    pages.insert("Kids".to_string(), Object::Array(kids));
    pages.insert(
        "MediaBox".to_string(),
        Object::Array(vec![
            Object::Integer(0),
            Object::Integer(0),
            Object::Integer(612),
            Object::Integer(792),
        ]),
    );
    let root = ObjectRef::new(synth_catalog, 0);
    synthetic.push((ObjectRef::new(pages_num, 0), Object::Dictionary(pages)));
    synthetic.push((root, catalog_dict(ObjectRef::new(pages_num, 0))));
    Some(PackedObjects {
        root,
        synthetic,
        packed,
    })
}

/// Load an object at a specific byte offset.
///
/// This is a standalone function that doesn't require the full PdfDocument
/// context, used during trailer reconstruction.
fn load_object_at_offset<R: Read + Seek>(reader: &mut R, offset: u64) -> Result<Object> {
    load_object_until(reader, offset, None).0
}

/// How far a scan over a damaged file's objects reads for each.
///
/// An object ends at its `endobj`; one without it was read on for up to
/// 1 MiB, over every object after it, so a file of such objects cost their
/// number times its length. Objects do not overlap: read whole, they come to
/// the file's length. Once a scan has read several times that, an object is
/// read no further than where the next begins.
struct ObjectReads {
    /// Where the objects in use begin, ascending.
    offsets: Vec<u64>,
    left: u64,
}

impl ObjectReads {
    fn new<R: Read + Seek>(reader: &mut R, xref: &CrossRefTable) -> Self {
        let mut offsets: Vec<u64> = xref
            .all_object_numbers()
            .filter_map(|n| xref.get(n))
            .filter(|e| e.in_use)
            .map(|e| e.offset)
            .collect();
        offsets.sort_unstable();
        let length = reader.seek(SeekFrom::End(0)).unwrap_or(0);
        Self {
            offsets,
            left: length.saturating_mul(4).saturating_add(1024 * 1024),
        }
    }
}

/// [`load_object_at_offset`] as part of a scan.
fn load_object_within<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    reads: &mut ObjectReads,
) -> Result<Object> {
    let end = (reads.left == 0)
        .then(|| {
            let next = reads.offsets.partition_point(|&o| o <= offset);
            reads.offsets.get(next).copied()
        })
        .flatten();
    let (object, read) = load_object_until(reader, offset, end);
    reads.left = reads.left.saturating_sub(read as u64);
    object
}

/// The object at `offset`, read no further than `end`, and how many bytes were
/// read for it.
fn load_object_until<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    end: Option<u64>,
) -> (Result<Object>, usize) {
    let mut read = 0;
    let object = read_object_until(reader, offset, end, &mut read);
    (object, read)
}

fn read_object_until<R: Read + Seek>(
    reader: &mut R,
    offset: u64,
    end: Option<u64>,
    bytes_read: &mut usize,
) -> Result<Object> {
    reader.seek(SeekFrom::Start(offset))?;

    // Read enough data to parse the object
    let length = end.map_or(u64::MAX, |end| end.saturating_sub(offset));
    let mut buf_reader = BufReader::new(reader.take(length));
    let mut content = Vec::new();
    let mut object_end = crate::object_end::ObjectEnd::new();
    let mut found = None;

    // Read up to 1MB or until we find endobj
    // This is a conservative limit to avoid memory issues
    const MAX_OBJECT_SIZE: usize = 1024 * 1024; // 1MB

    loop {
        let mut line = Vec::new();
        match buf_reader.read_until(b'\n', &mut line) {
            Ok(0) => break, // EOF
            Ok(n) => {
                content.extend_from_slice(&line);
                *bytes_read += n;

                if *bytes_read > MAX_OBJECT_SIZE {
                    if object_end.passed_over().is_some() {
                        break;
                    }
                    return Err(Error::InvalidPdf("Object too large".to_string()));
                }

                // Check if we've found endobj
                found = object_end.find_in(&line);
                if found.is_some() {
                    break;
                }
            },
            Err(e) => return Err(Error::Io(e)),
        }
    }

    let value_at = memchr::memmem::find(&content, b"obj").map_or(0, |at| at + 3);
    content.truncate(match found {
        Some(found) => object_end.of_ended(&content, value_at, found),
        None => object_end.of_unended(&content, value_at),
    });

    // Parse: "obj_num gen obj <object> endobj"
    use crate::lexer::token;

    let input = &content[..];

    // Skip object number
    let (rest, _) = token(input).map_err(|e| Error::ParseError {
        offset: 0,
        reason: format!("failed to parse object number: {}", crate::parser::describe_nom_error(&e)),
    })?;

    // Skip generation number
    let (rest, _) = token(rest).map_err(|e| Error::ParseError {
        offset: 0,
        reason: format!("failed to parse generation: {}", crate::parser::describe_nom_error(&e)),
    })?;

    // Skip 'obj' keyword
    let (rest, _) = token(rest).map_err(|e| Error::ParseError {
        offset: 0,
        reason: format!("failed to parse 'obj' keyword: {}", crate::parser::describe_nom_error(&e)),
    })?;

    // Parse the actual object
    let (_, obj) = parse_object(rest).map_err(|e| Error::ParseError {
        offset: 0,
        reason: format!("failed to parse object: {}", crate::parser::describe_nom_error(&e)),
    })?;

    Ok(obj)
}

/// Check if an object is the document catalog.
///
/// The catalog has /Type /Catalog in its dictionary.
fn is_catalog(obj: &Object) -> bool {
    if let Some(dict) = obj.as_dict() {
        if let Some(type_obj) = dict.get("Type") {
            if let Some(type_name) = type_obj.as_name() {
                return type_name == "Catalog";
            }
        }
    }
    false
}

/// Search for an object near a given offset.
///
/// When the reconstructed xref has slightly incorrect offsets, this function
/// searches within a ±1KB window to find the actual object.
pub fn search_nearby_for_object<R: Read + Seek>(
    reader: &mut R,
    obj_id: u32,
    approx_offset: u64,
) -> Result<Object> {
    log::debug!("Searching for object {} near offset {}", obj_id, approx_offset);

    // Search ±1KB from the expected offset
    let search_range = 1024u64;
    let start = approx_offset.saturating_sub(search_range);
    let end = approx_offset.saturating_add(search_range);

    reader.seek(SeekFrom::Start(start))?;
    // At most twice the search range.
    let mut buffer = vec![0u8; usize::try_from(end - start).unwrap_or(usize::MAX)];
    let bytes_read = reader.read(&mut buffer)?;
    let buffer = &buffer[..bytes_read];

    // Look for "N G obj" marker
    let pattern = format!(r"{} \d+ obj", obj_id);
    let re = match regex::bytes::Regex::new(&pattern) {
        Ok(r) => r,
        Err(_) => return Err(Error::ObjectNotFound(obj_id, 0)),
    };

    if let Some(mat) = re.find(buffer) {
        let obj_offset = start + mat.start() as u64;
        log::debug!(
            "Found object {} at offset {} (expected {})",
            obj_id,
            obj_offset,
            approx_offset
        );

        return load_object_at_offset(reader, obj_offset);
    }

    Err(Error::ObjectNotFound(obj_id, 0))
}

#[cfg(test)]
#[path = "_tests/xref_reconstruction__tests.rs"]
mod tests;
