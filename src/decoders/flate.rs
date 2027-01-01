//! FlateDecode (zlib/deflate) implementation.
//!
//! This is the most common PDF compression filter, used in ~90% of PDFs.
//! Uses the flate2 crate for zlib decompression.

#![forbid(unsafe_code)]

use crate::decoders::StreamDecoder;
use crate::error::{Error, Result};
use flate2::{Decompress, FlushDecompress, Status};
use std::cell::RefCell;
use std::io::Read;

/// One inflate state per thread and header kind, kept between streams and
/// reset before each one (`Decompress::reset`).
///
/// A decoder built per stream allocated two blocks of about 32 KB every time,
/// the zlib window and state and the reader's input buffer, whatever the
/// stream's size: on a book of tens of thousands of small form XObjects that
/// was gigabytes allocated and zeroed for megabytes decoded. The state is
/// reset at the start of every use, so a stream that failed or stopped early
/// leaves nothing behind for the next. A nested use (none exists today) gets
/// a state of its own.
fn with_inflate_state<T>(zlib_header: bool, f: impl FnOnce(&mut Decompress) -> T) -> T {
    thread_local! {
        static STATES: RefCell<[Option<Decompress>; 2]> = const { RefCell::new([None, None]) };
    }
    STATES.with(|cell| match cell.try_borrow_mut() {
        Ok(mut states) => {
            let slot = &mut states[usize::from(zlib_header)];
            let state = match slot {
                Some(state) => {
                    state.reset(zlib_header);
                    state
                },
                None => slot.insert(Decompress::new(zlib_header)),
            };
            f(state)
        },
        Err(_) => f(&mut Decompress::new(zlib_header)),
    })
}

/// A reader of a compressed slice through a borrowed inflate state: the
/// loop of flate2's own reader (`zio::read`) over the slice in place, so the
/// bytes, the errors and the counts are those of `ZlibDecoder::new(slice)` /
/// `DeflateDecoder::new(slice)`, without the reader's 32 KB input buffer.
///
/// The input is offered in the blocks that buffer would hold: the rest of
/// the current 32 KB block, a new one only once it is used up. On a damaged
/// stream that decides what is kept: a call that meets the damage returns an
/// error and the output it produced is dropped, so the blocks decoded before
/// it must have been returned already, as they are through flate2's reader.
struct SliceInflate<'a, 'd> {
    input: &'a [u8],
    /// End of the current block within `input`.
    block_end: usize,
    state: &'d mut Decompress,
}

/// The input buffer of flate2's reader, whose blocks [`SliceInflate`] keeps.
const READER_BLOCK: usize = 32 * 1024;

impl Read for SliceInflate<'_, '_> {
    fn read(&mut self, dst: &mut [u8]) -> std::io::Result<usize> {
        loop {
            if self.block_end == 0 {
                self.block_end = self.input.len().min(READER_BLOCK);
            }
            let block = &self.input[..self.block_end];
            let eof = block.is_empty();
            let (before_out, before_in) = (self.state.total_out(), self.state.total_in());
            let flush = if eof {
                FlushDecompress::Finish
            } else {
                FlushDecompress::None
            };
            let ret = self.state.decompress(block, dst, flush);
            let read = (self.state.total_out() - before_out) as usize;
            let consumed = (self.state.total_in() - before_in) as usize;
            self.input = &self.input[consumed..];
            self.block_end -= consumed;
            match ret {
                Ok(Status::Ok | Status::BufError) if read == 0 && !eof && !dst.is_empty() => {
                    continue
                },
                Ok(Status::Ok | Status::BufError) if read == 0 && eof && !dst.is_empty() => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "incomplete deflate stream",
                    ));
                },
                Ok(Status::Ok | Status::BufError | Status::StreamEnd) => return Ok(read),
                Err(..) => {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "corrupt deflate stream",
                    ))
                },
            }
        }
    }
}

/// Hand back room the output's growth left unused when it is more than an
/// eighth of the stream, so that a decoded stream kept in a cache holds its size: the
/// pages and forms a document keeps decoded are what its peak memory is.
fn trim_slack(output: &mut Vec<u8>) {
    if output.capacity() - output.len() > (output.len() / 8).max(64) {
        output.shrink_to_fit();
    }
}

/// Inflate `input` onto the end of `output`, at most `limit` bytes, with the
/// zlib wrapper (`zlib_header`) or as raw deflate: `read_to_end` of
/// `Decoder::new(input).take(limit)`. Returns that result and the compressed
/// bytes the state consumed.
fn inflate_into(
    input: &[u8],
    zlib_header: bool,
    limit: u64,
    output: &mut Vec<u8>,
) -> (std::io::Result<usize>, u64) {
    with_inflate_state(zlib_header, |state| {
        let read = SliceInflate {
            input,
            block_end: 0,
            state: &mut *state,
        }
        .take(limit)
        .read_to_end(output);
        (read, state.total_in())
    })
}

/// Default cap for [`FlateDecoder`]: 256 MB per stream.
///
/// Prevents zip-bomb / flate-bomb attacks where a tiny compressed stream
/// expands to an arbitrarily large output, exhausting virtual memory and
/// triggering an allocator abort (SIGABRT / exit 134).
///
/// 256 MB accommodates A4 @ 600 DPI RGB (~99 MB) with headroom.
///
/// Override via:
/// - `PDF_OXIDE_MAX_DECOMPRESS_MB` environment variable (e.g. `64` for 64 MB)
/// - [`FlateDecoder::with_limit`] for programmatic control
pub const DEFAULT_MAX_DECOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;

/// The range `PDF_OXIDE_MAX_DECOMPRESS_MB` may set, in MiB: from 1 MiB, below
/// which every real image would fail, to 64 GiB.
const DECOMPRESS_LIMIT_MB_RANGE: (u64, u64) = (1, 64 * 1024);

/// The limit `PDF_OXIDE_MAX_DECOMPRESS_MB` sets. An unset variable gives the
/// default. A value that is no whole number of MiB, or zero (which would fail
/// every stream as a "decompression bomb"), is rejected with a warning naming
/// it, and the default applies; a value outside 1 MiB–64 GiB is clamped into
/// it with a warning. Never a silent fallback.
fn effective_limit_from_str(val: Option<&str>) -> u64 {
    let Some(raw) = val else {
        return DEFAULT_MAX_DECOMPRESSED_BYTES;
    };
    let mb = match raw.trim().parse::<u64>() {
        Ok(0) => {
            log::warn!(
                "PDF_OXIDE_MAX_DECOMPRESS_MB=0 would fail every stream; using the default {} MiB",
                DEFAULT_MAX_DECOMPRESSED_BYTES / (1024 * 1024)
            );
            return DEFAULT_MAX_DECOMPRESSED_BYTES;
        },
        Ok(mb) => mb,
        Err(_) => {
            log::warn!(
                "PDF_OXIDE_MAX_DECOMPRESS_MB={raw:?} is not a whole number of MiB; using the default {} MiB",
                DEFAULT_MAX_DECOMPRESSED_BYTES / (1024 * 1024)
            );
            return DEFAULT_MAX_DECOMPRESSED_BYTES;
        },
    };
    let (lo, hi) = DECOMPRESS_LIMIT_MB_RANGE;
    let clamped = mb.clamp(lo, hi);
    if clamped != mb {
        log::warn!(
            "PDF_OXIDE_MAX_DECOMPRESS_MB={mb} is outside {lo}–{hi} MiB; using {clamped} MiB"
        );
    }
    clamped
        .checked_mul(1024 * 1024)
        .unwrap_or(DEFAULT_MAX_DECOMPRESSED_BYTES)
}

/// The decompression limit every filter that can expand its input applies
/// while it decodes: `PDF_OXIDE_MAX_DECOMPRESS_MB`, or 256 MiB.
pub(crate) fn decompression_limit() -> u64 {
    effective_limit()
}

/// The error a filter returns when its output reaches `limit`.
pub(crate) fn limit_reached(filter: &str, limit: u64) -> Error {
    Error::Decode(format!(
        "{filter} output reached the {} MB safety limit; stream may be a \
         decompression bomb or an unusually large image",
        limit / (1024 * 1024)
    ))
}

/// Read the decompression limit from the environment, falling back to the
/// compile-time default.
fn effective_limit() -> u64 {
    let val = std::env::var("PDF_OXIDE_MAX_DECOMPRESS_MB");
    effective_limit_from_str(val.as_deref().ok())
}

/// Heuristic validator for partial-recovery output from a failing decompress.
///
/// Returns `true` if the decoded bytes look like a plausible PDF stream — any
/// of: a content-stream operator (BT/ET/Tj/TJ/Tm/Td), a common PDF object
/// marker (<</>>/stream/obj/endobj), or a `%PDF-` prefix. The set is kept
/// intentionally broad because FlateDecode also wraps object streams, xref
/// streams, font programs, and image data, none of which carry text operators.
///
/// The guard exists to distinguish genuine partially-decoded output from
/// `deflate` "success" on a misaligned input — the latter produces short runs
/// of pseudo-random bytes (symptom: 128 bytes of `P\xffj!}` repeating)
/// that contain none of these markers.
///
/// Conservative fallback: if the decoded bytes are mostly ASCII (printable
/// plus whitespace), the output is also treated as plausible, because stream
/// contents in the wild include ASCII-only data (hex-encoded images, small
/// object streams) that do not hit any specific marker.
/// A deflate stream that simply stops — no final block — rather than one
/// whose bits are corrupt. Newer flate2 releases reject these at EOF where
/// earlier ones returned what they had decoded; zlib-based readers return
/// the decoded prefix, and a cut can only shorten it, not corrupt it.
fn is_truncation(e: &std::io::Error) -> bool {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        return true;
    }
    // zlib-rs / miniz_oxide say so in the message rather than the kind.
    let msg = e.to_string();
    msg.contains("incomplete deflate stream") || msg.contains("unexpected end")
}

fn looks_like_real_stream(output: &[u8]) -> bool {
    if output.is_empty() {
        return false;
    }
    // Cheap, content-stream-oriented markers first.
    const MARKERS: &[&[u8]] = &[
        b"BT", b"ET", b"Tj", b"TJ", b"Tm", b"Td", b"stream", b"endobj", b"%PDF-",
    ];
    for m in MARKERS {
        if output.windows(m.len()).any(|w| w == *m) {
            return true;
        }
    }
    // Fallback: accept outputs that are ≥ 80% printable/whitespace ASCII.
    // This catches legitimate but marker-less content (hex palettes, short
    // object streams) while still rejecting the high-bit-heavy garbage the
    // partial-recovery path produces on misaligned deflate input.
    let printable = output
        .iter()
        .filter(|&&b| (0x20..=0x7E).contains(&b) || b == b'\t' || b == b'\n' || b == b'\r')
        .count();
    printable * 5 >= output.len() * 4
}

/// Returns `Err` if `output` reached the decompression cap, indicating that the
/// stream was truncated rather than fully decoded.
#[inline]
fn check_limit(output: &[u8], limit: u64) -> Result<()> {
    if output.len() as u64 >= limit {
        return Err(Error::Decode(format!(
            "FlateDecode output reached the {} MB safety limit; \
             stream may be a flate bomb or an unusually large image",
            limit / (1024 * 1024)
        )));
    }
    Ok(())
}

/// FlateDecode filter implementation.
///
/// Decompresses data using the zlib/deflate algorithm. The decompression cap
/// defaults to `DEFAULT_MAX_DECOMPRESSED_BYTES` and can be overridden with
/// [`FlateDecoder::with_limit`].
pub struct FlateDecoder {
    /// Maximum number of decompressed bytes accepted per stream.
    pub max_decompressed_bytes: u64,
}

impl Default for FlateDecoder {
    fn default() -> Self {
        Self {
            max_decompressed_bytes: effective_limit(),
        }
    }
}

impl FlateDecoder {
    /// Creates a decoder that rejects any stream decompressing to more than
    /// `limit` bytes. Use this to tighten or relax the default 256 MB cap.
    pub fn with_limit(limit: u64) -> Self {
        Self {
            max_decompressed_bytes: limit,
        }
    }
}

impl StreamDecoder for FlateDecoder {
    fn decode(&self, input: &[u8]) -> Result<Vec<u8>> {
        // A zero-length stream decodes to zero bytes. Rejecting incomplete
        // streams at EOF made it an error, and the partial-recovery path
        // below needs a non-empty buffer to inspect; an empty Form XObject
        // (a zero-area transparency group) then aborted its parent content
        // stream part-way through.
        if input.is_empty() {
            return Ok(Vec::new());
        }

        // Grown from empty, as flate2's reader grows it: how much a read is
        // offered decides what a damaged stream keeps, since the read that
        // meets the damage drops what it produced. A presized buffer offered
        // the first read room for the whole guess and a damaged page lost
        // the text recovered before the damage.
        let mut output = Vec::new();

        // Try to read all data with standard zlib
        let (read, consumed) = inflate_into(input, true, self.max_decompressed_bytes, &mut output);
        match read {
            Ok(_) => {
                check_limit(&output, self.max_decompressed_bytes)?;
                // The decoder also stops without an error where the input
                // runs out mid-stream. A whole zlib stream ends in the
                // Adler-32 of what it holds (RFC 1950 §2.2); without it the
                // bytes are a prefix.
                trim_slack(&mut output);
                if !ends_in_its_checksum(input, consumed as usize, &output) {
                    report_partial_recovery(format!(
                        "the stream ends after {} bytes without its checksum",
                        output.len()
                    ));
                }
                Ok(output)
            },
            Err(e) => {
                // Partial recovery: return only if output *looks like* a
                // plausible stream. The pre-fix behaviour accepted any
                // non-empty buffer, which let strategies 2 and 3 return
                // misaligned-deflate garbage (`P\xffj!}` × 16 on
                // several pages of one file) that the text extractor then
                // emitted as zero bytes of output.
                //
                // `looks_like_real_stream` is a content-stream test (`BT`/`Tj`
                // markers or mostly printable ASCII). A truncated xref or
                // object stream is binary and fails it, and the file then
                // falls back to xref reconstruction and loses objects. So the
                // failure mode decides too: a truncated stream's prefix is
                // valid, a corrupt one's is not.
                if !output.is_empty() && (is_truncation(&e) || looks_like_real_stream(&output)) {
                    check_limit(&output, self.max_decompressed_bytes)?;
                    // A partial is not the best available answer when only the
                    // zlib TRAILER is damaged. One malformed file's object is a
                    // 480-byte `/ToUnicode` CMap whose Adler-32 is wrong and
                    // whose deflate payload is intact; this path returned 256
                    // bytes of it, truncated mid-`beginbfchar`, so the CMap
                    // declared ten mappings and carried none. Its Type0 font
                    // then fell back to raw CIDs and the page read
                    // `+HOOR ZRUOG` where the document says `Hello world`
                    // — `+HOOR` is exactly `Hello` under the ten
                    // mappings that were sitting in the file unused.
                    //
                    // Raw deflate over the same bytes, with the two header
                    // bytes skipped, has no checksum to disagree with and
                    // recovers all 480. Trying it HERE rather than relying on
                    // the strategy below it is deliberate: the early return was
                    // the whole defect, and moving it would change which
                    // recovery every other malformed stream gets.
                    // This only ever replaces the partial with a STRICTLY
                    // LONGER buffer that passes the same plausibility test, so
                    // a stream that this path already handled keeps its answer.
                    //
                    // §7.4.4 defers the Flate parameters to the zlib format and
                    // says nothing about a stream whose payload survives and
                    // whose trailer does not; every other engine in the panel
                    // reads this file.
                    if input.len() > 2 {
                        let mut whole = Vec::new();
                        let _ = inflate_into(
                            &input[2..],
                            false,
                            self.max_decompressed_bytes,
                            &mut whole,
                        );
                        if whole.len() > output.len() && looks_like_real_stream(&whole) {
                            check_limit(&whole, self.max_decompressed_bytes)?;
                            report_recovery(format!(
                                "the zlib trailer is damaged ({e}); raw deflate recovered {} bytes \
                                 where zlib stopped at {}",
                                whole.len(),
                                output.len()
                            ));
                            return Ok(whole);
                        }
                    }
                    report_partial_recovery(format!(
                        "FlateDecode partial recovery: extracted {} bytes before corruption: {}",
                        output.len(),
                        e
                    ));
                    return Ok(output);
                }

                // Strategy 2: Try raw deflate (no zlib wrapper)
                // Some PDFs have corrupt zlib headers but valid deflate data
                log::info!("Zlib decode failed, trying raw deflate");
                output.clear();
                match inflate_into(input, false, self.max_decompressed_bytes, &mut output).0 {
                    Ok(_) => {
                        check_limit(&output, self.max_decompressed_bytes)?;
                        report_recovery(format!(
                            "the stream has no valid zlib header ({e}); read as raw deflate, {} bytes",
                            output.len()
                        ));
                        Ok(output)
                    },
                    Err(deflate_err) => {
                        if !output.is_empty()
                            && (is_truncation(&deflate_err) || looks_like_real_stream(&output))
                        {
                            check_limit(&output, self.max_decompressed_bytes)?;
                            report_partial_recovery(format!(
                                "Raw deflate partial recovery: extracted {} bytes before error",
                                output.len()
                            ));
                            return Ok(output);
                        }

                        // Strategy 3: Try skipping zlib header (2 bytes) and reading deflate
                        if input.len() > 2 {
                            log::info!(
                                "Trying deflate after skipping potential corrupt zlib header"
                            );
                            output.clear();
                            match inflate_into(
                                &input[2..],
                                false,
                                self.max_decompressed_bytes,
                                &mut output,
                            )
                            .0
                            {
                                Ok(_) => {
                                    check_limit(&output, self.max_decompressed_bytes)?;
                                    report_recovery(format!(
                                        "the zlib header is damaged ({e}); read as raw deflate \
                                         after its two header bytes, {} bytes",
                                        output.len()
                                    ));
                                    return Ok(output);
                                },
                                Err(_) => {
                                    if !output.is_empty() && looks_like_real_stream(&output) {
                                        check_limit(&output, self.max_decompressed_bytes)?;
                                        report_partial_recovery(format!(
                                            "Deflate with header skip partial recovery: {} bytes",
                                            output.len()
                                        ));
                                        return Ok(output);
                                    }
                                },
                            }
                        }

                        // Strategy 4: Try fixing corrupt zlib header byte
                        // If first byte has invalid compression method, replace with 0x78 (standard deflate)
                        if input.len() >= 2 {
                            let first_byte = input[0];
                            let compression_method = first_byte & 0x0F;
                            if compression_method != 8 {
                                log::info!(
                                    "Detected invalid compression method {} in header byte 0x{:02x}, trying with corrected header",
                                    compression_method,
                                    first_byte
                                );
                                // Create new buffer with corrected header
                                let mut corrected = input.to_vec();
                                // Replace CM bits (0-3) with 8 (deflate), keep CINFO bits (4-7)
                                corrected[0] = (first_byte & 0xF0) | 0x08;

                                output.clear();
                                match inflate_into(
                                    &corrected,
                                    true,
                                    self.max_decompressed_bytes,
                                    &mut output,
                                )
                                .0
                                {
                                    Ok(_) if !output.is_empty() => {
                                        check_limit(&output, self.max_decompressed_bytes)?;
                                        report_recovery(format!(
                                            "the zlib header names compression method {} \
                                             (byte 0x{:02x}); read as deflate, method 8, {} bytes",
                                            compression_method,
                                            first_byte,
                                            output.len()
                                        ));
                                        return Ok(output);
                                    },
                                    Err(_)
                                        if !output.is_empty()
                                            && looks_like_real_stream(&output) =>
                                    {
                                        check_limit(&output, self.max_decompressed_bytes)?;
                                        report_partial_recovery(format!(
                                            "Header correction partial recovery: {} bytes",
                                            output.len()
                                        ));
                                        return Ok(output);
                                    },
                                    _ => {
                                        log::info!("Header correction failed");
                                    },
                                }
                            }
                        }

                        // Strategy 5: Brute-force scan for valid deflate data
                        // Try starting deflate decompression from offsets 0-20
                        // BUT validate the output contains valid PDF operators
                        log::info!("Trying brute-force scan for valid deflate data");
                        let max_offset = std::cmp::min(20, input.len());
                        for offset in 0..max_offset {
                            if offset == 0 || offset == 2 {
                                continue; // Already tried these
                            }

                            output.clear();
                            match inflate_into(
                                &input[offset..],
                                false,
                                self.max_decompressed_bytes,
                                &mut output,
                            )
                            .0
                            {
                                Ok(_) if !output.is_empty() => {
                                    check_limit(&output, self.max_decompressed_bytes)?;
                                    // Validate output quality - check for PDF operators
                                    let decoded_str = String::from_utf8_lossy(&output);
                                    let has_pdf_operators = decoded_str.contains("BT")
                                        || decoded_str.contains("ET")
                                        || decoded_str.contains("Tj")
                                        || decoded_str.contains("TJ")
                                        || decoded_str.contains("Tm")
                                        || decoded_str.contains("Td");

                                    if has_pdf_operators {
                                        report_recovery(format!(
                                            "no zlib or deflate data at the start of the stream \
                                             ({e}); read as raw deflate from byte {}, {} bytes",
                                            offset,
                                            output.len()
                                        ));
                                        return Ok(output);
                                    } else {
                                        log::info!(
                                            "Brute-force at offset {} produced {} bytes but no valid PDF operators - trying next offset",
                                            offset,
                                            output.len()
                                        );
                                        continue;
                                    }
                                },
                                Err(_) if !output.is_empty() => {
                                    check_limit(&output, self.max_decompressed_bytes)?;
                                    // Validate partial recovery too
                                    let decoded_str = String::from_utf8_lossy(&output);
                                    let has_pdf_operators = decoded_str.contains("BT")
                                        || decoded_str.contains("ET")
                                        || decoded_str.contains("Tj")
                                        || decoded_str.contains("TJ")
                                        || decoded_str.contains("Tm")
                                        || decoded_str.contains("Td");

                                    if has_pdf_operators {
                                        report_partial_recovery(format!(
                                            "Brute-force partial recovery at offset {}: {} bytes (validated PDF content)",
                                            offset,
                                            output.len()
                                        ));
                                        return Ok(output);
                                    } else {
                                        log::info!(
                                            "Partial recovery at offset {} but no valid PDF operators - trying next offset",
                                            offset
                                        );
                                        continue;
                                    }
                                },
                                _ => continue,
                            }
                        }

                        // SPEC COMPLIANCE FIX: Removed strategies 8-9 that violated PDF spec
                        //
                        // Previous strategies 8-9 would return raw uncompressed data for streams
                        // labeled as /FlateDecode. This violates PDF Spec ISO 32000-1:2008,
                        // Section 7.3.8.2 which states that if a stream has /Filter /FlateDecode,
                        // it MUST be compressed with the FlateDecode algorithm.
                        //
                        // Returning raw data creates security risks:
                        // 1. Malicious PDFs could bypass compression validation
                        // 2. Type confusion attacks (treating compressed data as raw)
                        // 3. Inconsistent behavior across PDF processors
                        //
                        // Correct behavior: If all decompression strategies fail, return an error.
                        // The stream is either corrupted or malicious, and should not be processed.

                        log::error!(
                            "All FlateDecode recovery strategies failed. Zlib: {}, Deflate: {}",
                            e,
                            deflate_err
                        );
                        log::error!(
                            "Stream labeled as FlateDecode but cannot be decompressed - this violates PDF spec"
                        );
                        // The stream's content is lost to whatever reads it;
                        // say so where a caller reads warnings.
                        crate::extractors::warnings::push_global_warning(
                            crate::extractors::warnings::Warning {
                                category:
                                    crate::extractors::warnings::WarningCategory::ContentSkipped,
                                page: None,
                                message: format!(
                                    "FlateDecode stream of {} bytes could not be decoded \
                                     (zlib: {e}; deflate: {deflate_err}); its content is lost",
                                    input.len()
                                ),
                                spec_section: Some("7.4.4"),
                            },
                        );

                        Err(Error::Decode(format!(
                            "FlateDecode decompression failed: stream is labeled as compressed but all decompression attempts failed. \
                            This violates PDF Spec ISO 32000-1:2008, Section 7.3.8.2. \
                            Zlib error: {}, Deflate error: {}. Compressed size: {} bytes.",
                            e,
                            deflate_err,
                            input.len()
                        )))
                    },
                }
            },
        }
    }

    fn name(&self) -> &str {
        "FlateDecode"
    }
}

/// Whether the zlib stream that ends at `consumed` closes with the Adler-32
/// of `output` (RFC 1950 §2.2, §8.2) — as a whole stream does and a cut one
/// does not.
fn ends_in_its_checksum(input: &[u8], consumed: usize, output: &[u8]) -> bool {
    let Some(tail) = consumed.checked_sub(4).and_then(|s| input.get(s..consumed)) else {
        return false;
    };
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in output.chunks(5552) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    tail == ((b << 16) | a).to_be_bytes()
}

/// A stream decoded whole, but only by reading its bytes as something other
/// than the zlib stream §7.4.4 calls for (RFC 1950: a two-byte header naming
/// compression method 8, deflate data, an Adler-32 trailer), is kept — other
/// readers recover such streams too — and reported, so a caller can tell it
/// from one that decoded as written.
fn report_recovery(message: String) {
    log::warn!("FlateDecode: {message}");
    crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::SpecViolation,
        page: None,
        message: format!("FlateDecode stream read through a recovery: {message}"),
        spec_section: Some("7.4.4"),
    });
}

/// A stream decoded only in part is kept — a reader shows what survives — and
/// reported where the caller can see it: the bytes returned are a prefix of
/// the stream, and nothing in them says so (§7.4.4 defers to zlib, which
/// ends the stream at the damage).
fn report_partial_recovery(message: String) {
    crate::extractors::warnings::note_stream_cut();
    log::warn!("{message}");
    crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::ContentSkipped,
        page: None,
        message: format!("FlateDecode stream recovered only in part, the rest is lost: {message}"),
        spec_section: Some("7.4.4"),
    });
}

#[cfg(test)]
#[path = "_tests/flate__tests.rs"]
mod tests;
