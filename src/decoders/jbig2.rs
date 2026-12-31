//! JBIG2Decode implementation.
//!
//! JBIG2 (Joint Bi-level Image Experts Group 2) compression for monochrome
//! (bi-level) images. JBIG2 provides significantly better compression than
//! CCITT Fax for scanned documents and is optimized for text and halftones.
//!
//! ## Current Status
//!
//! This is a pass-through decoder for JBIG2 data. JBIG2 images are
//! binary image compression formats typically used for scanned documents.
//! For text extraction purposes, the data is kept in compressed format.
//!
//! ## Implementation Options
//!
//! Full JBIG2 decoding requires one of:
//! - **jbig2dec crate**: Rust bindings to C library (GPL-3.0 licensed)
//! - **pdfium-render**: BSD-licensed, but heavy dependency
//! - **Custom implementation**: Complex, no pure Rust MIT/Apache decoder exists
//!
//! For applications requiring actual JBIG2 image rendering:
//! - Enable the `rendering` feature which uses tiny-skia for rasterization
//! - Or use `pdfium-render` feature for full PDF rendering including JBIG2
//!
//! PDF Spec: ISO 32000-1:2008, Section 7.4.7 - JBIG2Decode Filter

use crate::decoders::StreamDecoder;
use crate::error::{Error, Result};

/// JBIG2Decode filter implementation.
///
/// Pass-through for JBIG2 data - no actual decoding performed.
/// JBIG2 images are kept in their compressed format for later extraction.
///
/// JBIG2 is a modern compression standard for bi-level (black and white)
/// images, offering much better compression ratios than older formats like
/// CCITT Fax. It's commonly used in PDF/A for archival documents.
pub struct Jbig2Decoder;

impl StreamDecoder for Jbig2Decoder {
    fn decode(&self, input: &[u8]) -> Result<Vec<u8>> {
        // JBIG2 data is kept in compressed format.
        // Text extraction doesn't require image decompression.
        // Phase 5 will handle actual image extraction/decoding if needed.
        log::debug!("JBIG2Decode: Pass-through {} bytes", input.len());
        Ok(input.to_vec())
    }

    fn name(&self) -> &str {
        "JBIG2Decode"
    }
}

/// The part of a JBIG2 stream that can be decoded at a cost its page warrants:
/// all of it, or what comes before a region segment whose size does not fit.
///
/// Each region segment (§7.4: generic, text, halftone and refinement regions)
/// opens with its own width and height, which the decoder allocates and fills
/// whatever the page says: a few bytes naming a region tens of thousands of
/// pixels on a side cost minutes. The segment headers are read here, as far
/// as they are well formed. A region must fit the budget every other image
/// buffer is held to, and may not be far larger than the page it is drawn on.
/// Encoders do round a region up to a byte or a strip, so it is refused only
/// past both [`REGION_FREE_AREA`] and four times the page. Until the page gives
/// its size it is the image of `image_area` pixels that counts; `None` is data
/// that several images share. The same goes for the grid of a halftone region
/// (§7.4.5.1.2) and for the bitmap a pattern dictionary (§7.4.4.1) holds its
/// patterns in, side by side.
///
/// A region that does not fit ends the stream there, and the regions before it
/// are kept, as for any region that fails to decode; with none before it there
/// is no image, and that is an error.
///
/// ISO 32000-1:2008 §7.4.7 and ITU-T T.88 §7.2 (segment header), §7.4.1
/// (region segment information field).
#[cfg_attr(not(feature = "rendering"), allow(dead_code))]
pub(crate) fn decodable_part(data: &[u8], image_area: Option<u64>) -> Result<&[u8]> {
    let be32 = |at: usize| -> Option<u32> {
        data.get(at..at.checked_add(4)?)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    };
    let mut at = 0usize;
    let of_image = image_area.map(|area| (area, "image"));
    // The area a region may not be far larger than, and whose it is.
    let mut of_page: Option<(u64, &str)> = None;
    let mut drawn = false;
    let mut total = 0u64;
    // A segment that  cannot be read is left to the decoder to report.
    while let Some((kind, body, length)) = segment_header(data, at) {
        // The page information segment (§7.4.8) gives the page bitmap's size;
        // a height of 0xFFFFFFFF is a page of unknown height (striped), which
        // counts as the image. The data holds one page; where it names more,
        // the smallest counts.
        if kind == 48 {
            if let (Some(w), Some(h)) = (be32(body), be32(body + 4)) {
                let stated = match h {
                    u32::MAX => of_image,
                    _ => Some((u64::from(w) * u64::from(h), "page")),
                };
                of_page = of_page.into_iter().chain(stated).min();
            }
        }
        // An unknown length (immediate generic region, §7.2.7) ends at a
        // marker, and the row count after it replaces the declared height,
        // which is only an upper bound (§7.4.6.4).
        let (length, rows) = if length == u32::MAX {
            let Some(length) = unknown_length(&data[body..]) else {
                break;
            };
            (length, be32(body + length - 4))
        } else {
            (length as usize, None)
        };
        let is_region = matches!(kind, 4 | 6 | 7 | 20 | 22 | 23 | 36 | 38 | 39 | 40 | 42 | 43);
        // The size of the grid follows the region's own fields (17 bytes) and
        // the halftone flags.
        let inner = match kind {
            20 | 22 | 23 => be32(body + 18).zip(be32(body + 22)),
            16 => pattern_bitmap(data, body),
            _ => None,
        };
        let region = is_region
            .then(|| be32(body).zip(rows.or_else(|| be32(body + 4))))
            .flatten();
        if is_region || inner.is_some() {
            for (w, h) in region.into_iter().chain(inner) {
                total += u64::from(w) * u64::from(h);
                if let Err(refused) =
                    check_region(w, h, of_page.or(of_image)).and_then(|()| check_total(total))
                {
                    if !drawn {
                        return Err(refused);
                    }
                    log::warn!("{refused}; the regions before it are kept");
                    return Ok(&data[..at]);
                }
            }
            // The other kinds are intermediate: kept for a later segment.
            drawn |= is_region && !matches!(kind, 4 | 20 | 36 | 40);
        }
        at = match body.checked_add(length) {
            Some(next) => next,
            None => break,
        };
    }
    Ok(data)
}

/// The width and height of the bitmap that holds the patterns of the pattern
/// dictionary segment at `body` (§7.4.4.1, §6.7.5): flags, the width and
/// height of a pattern, and the number of the last one.
fn pattern_bitmap(data: &[u8], body: usize) -> Option<(u32, u32)> {
    let &[_, width, height, a, b, c, d] = data.get(body..body.checked_add(7)?)? else {
        return None;
    };
    let count = u32::from_be_bytes([a, b, c, d]).saturating_add(1);
    Some((count.saturating_mul(u32::from(width)), u32::from(height)))
}

/// A region up to this many pixels (a letter page is 8.4 million at 300 dpi)
/// is decoded whatever its page: it costs a fraction of a second.
const REGION_FREE_AREA: u64 = 1 << 22;

/// The most pixels of a region on a page, or of a page in an image, of `area`.
fn most_beside(area: u64) -> u64 {
    REGION_FREE_AREA.max(area.saturating_mul(4))
}

/// Refuses a page of `page` pixels, width and height, that is far larger than
/// the image of `image_area` it is the data of. The decoder fills all of it.
///
/// ISO 32000-1:2008 §7.4.7: the data of an image holds the one page that the
/// image represents, so the two have one size. Rounding up is let pass, as for
/// a region.
#[cfg(feature = "rendering")]
pub(crate) fn check_page(page: (u32, u32), image_area: u64) -> Result<()> {
    let (w, h) = page;
    if u64::from(w) * u64::from(h) <= most_beside(image_area) {
        return Ok(());
    }
    Err(Error::Decode(format!(
        "JBIG2 page of {w}x{h} pixels is far larger than its {image_area}-pixel image"
    )))
}

fn check_region(w: u32, h: u32, bound: Option<(u64, &str)>) -> Result<()> {
    crate::limits::sample_buffer_len(w, h, 1, "JBIG2 region")?;
    let area = u64::from(w) * u64::from(h);
    match bound {
        Some((most, whose)) if area > most_beside(most) => Err(Error::Decode(format!(
            "JBIG2 region of {w}x{h} pixels is far larger than its {most}-pixel {whose}"
        ))),
        _ => Ok(()),
    }
}

/// The most work one image may ask the decoder for, its own segments and those
/// it shares with others together. The decoder asks whether to go on about once
/// for each 65,536 pixels it decodes or 16,384 words of 32 pixels it copies: this
/// is a gigapixel at least, eight letter pages at 1200 dpi. In fax-coded data it
/// asks for each row, however short.
#[cfg(feature = "rendering")]
const MAX_WORK: u32 = 1 << 15;

/// The rows of an image past which no more work is allowed for them: a strip
/// chart of 12 metres at 200 dpi.
#[cfg(feature = "rendering")]
const MAX_ROWS_COUNTED: u32 = 100_000;

/// Ends the decoding of an image of `rows` rows past [`MAX_WORK`]. A few bytes can name the
/// same large pattern, symbol or region over and over, each within the limits
/// of [`decodable_part`].
#[cfg(feature = "rendering")]
pub(crate) fn work_limit(rows: u32) -> hayro_jbig2::CancelHandle {
    let most = MAX_WORK + rows.min(MAX_ROWS_COUNTED);
    let asked = std::sync::atomic::AtomicU32::new(0);
    hayro_jbig2::CancelHandle::new(move || {
        asked.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= most
    })
}

/// All the regions of a stream together are held to the pixels that eight of
/// the largest images have.
fn check_total(pixels: u64) -> Result<()> {
    if pixels <= 8 * crate::limits::MAX_SAMPLE_BUFFER_BYTES as u64 {
        return Ok(());
    }
    Err(Error::Decode(format!("JBIG2 regions of {pixels} pixels in all are too many")))
}

/// The type, data offset and data length of the segment at `at` (§7.2).
fn segment_header(data: &[u8], at: usize) -> Option<(u8, usize, u32)> {
    let be32 = |at: usize| -> Option<u32> {
        data.get(at..at.checked_add(4)?)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    };
    let number = be32(at)?;
    let flags = *data.get(at + 4)?;
    let page_assoc_len = if flags & 0x40 != 0 { 4 } else { 1 };
    let counts = *data.get(at + 5)?;
    let (referred, refs_at) = if counts >> 5 == 7 {
        let n = (be32(at + 5)? & 0x1FFF_FFFF) as usize;
        (n, at + 9 + (n + 1).div_ceil(8))
    } else {
        ((counts >> 5) as usize, at + 6)
    };
    let width_of_number = match number {
        0..=256 => 1,
        257..=65536 => 2,
        _ => 4,
    };
    let length_at = referred
        .checked_mul(width_of_number)?
        .checked_add(refs_at)?
        .checked_add(page_assoc_len)?;
    let length = be32(length_at)?;
    Some((flags & 0x3F, length_at + 4, length))
}

/// The data length of an immediate generic region that does not state it: up
/// to its end marker and the four-byte row count after it (§7.2.7). `None`
/// when there is no marker.
fn unknown_length(body: &[u8]) -> Option<usize> {
    // The eighteenth byte holds the coding flags; the adaptive template
    // positions (§7.4.6.3) follow it and may contain the marker's bytes.
    let flags = *body.get(17)?;
    let mmr = flags & 1 != 0;
    let template_bytes = match (mmr, (flags >> 1) & 3, flags & 0x10 != 0) {
        (true, _, _) => 0,
        (false, 0, false) => 8,
        (false, 0, true) => 24,
        (false, _, _) => 2,
    };
    let marker: &[u8] = if mmr { &[0, 0] } else { &[0xFF, 0xAC] };
    let start = 18 + template_bytes;
    let found = body
        .get(start..)?
        .windows(6)
        .position(|w| w[..2] == *marker)?;
    Some(start + found + 6)
}

#[cfg(test)]
#[path = "_tests/jbig2__tests.rs"]
mod tests;
