//! CCITT Group 4 decompression for bilevel images.
//!
//! This module handles decompression of CCITT Group 4 encoded bilevel (1-bit) images
//! extracted from PDF documents, and converts them to 8-bit grayscale for OCR processing.
//!
//! PDF Spec: ISO 32000-1:2008, Section 7.4.6 - CCITTFaxDecode Filter
//! CCITT Spec: ITU-T Recommendation T.6 - Facsimile coding schemes and coding control functions

use crate::decoders::CcittParams;
use crate::error::{Error, Result};

/// Decompresses CCITT encoded data (Group 3 or Group 4).
///
/// CCITT (Consultative Committee for International Telegraphy and Telephony) is a binary
/// compression format used in TIFF and PDF for bilevel (1-bit) images. This is the standard
/// compression for scanned documents.
///
/// # Arguments
///
/// * `data` - CCITT compressed data
/// * `params` - CCITT decompression parameters from PDF /DecodeParms dictionary
///
/// # Returns
///
/// A vector of bytes representing the decompressed bilevel image.
/// Each byte contains 8 pixels (MSB = leftmost pixel, LSB = rightmost pixel).
/// Pixels are encoded as: 0 = white, 1 = black (unless /BlackIs1=true, then inverted).
///
/// Data the decoder cannot read is an error. A blank bitmap of the declared
/// size would come back as an image nothing in the stream described, and a
/// caller could not tell it from a blank scan (ISO 32000-1:2008 §7.4.6: the
/// data is coded per ITU-T T.4/T.6 under the given parameters).
pub fn decompress_ccitt(data: &[u8], params: &CcittParams) -> Result<Vec<u8>> {
    match decode_rows(data, params)? {
        Ok((out, _)) => Ok(out),
        Err(e) => Err(Error::Decode(format!(
            "CCITTFaxDecode: the data of a {}x{} image could not be decoded ({e})",
            params.columns,
            params.rows.unwrap_or(0)
        ))),
    }
}

/// As [`decompress_ccitt`], but reports whether the data actually decoded.
///
/// The blank fallback below is a *substitute*, not a decode result, and a
/// caller that treats it as one can be badly wrong: for an `/ImageMask` the
/// all-zero buffer is a sample value like any other, so under `/Decode [1 0]`
/// it reads as "paint every pixel" and an undecodable stencil covers its whole
/// footprint in the fill colour. The caller needs to know the difference to
/// choose a value that draws nothing under the mask's own `/Decode`.
///
/// Returns `(data, rows_valid)` — the number of leading rows that came from
/// the stream. Rows beyond that are padding or a blank substitute, and a
/// caller that must not paint what it could not read should overwrite them.
pub fn decompress_ccitt_reporting(data: &[u8], params: &CcittParams) -> Result<(Vec<u8>, usize)> {
    match decode_rows(data, params)? {
        Ok(decoded) => Ok(decoded),
        Err(e) => blank_substitute(data, params, e),
    }
}

/// Decode `data`: the outer error is a parameter or size refusal, made before
/// any decoder runs; the inner one says the decoder could not read the data.
/// On success, the packed rows with `/BlackIs1` applied and the number of
/// leading rows that came from the stream.
fn decode_rows(
    data: &[u8],
    params: &CcittParams,
) -> Result<std::result::Result<(Vec<u8>, usize), Error>> {
    // Validate required parameters
    if params.columns == 0 {
        return Err(Error::Decode("CCITT decompression requires /Columns parameter".to_string()));
    }

    let width = params.columns;
    let height_opt = params.rows;

    // The cap, at the one entry point every decoder in this function
    // shares.
    //
    // `crate::decoders::ccitt::packed_output_buffer` applies it at the
    // allocation site, which is right and is not enough: when the decoder
    // declines, this function allocates a blank buffer of exactly the size the
    // decoder just refused. A guard the caller can fall past is not a guard,
    // and here the caller is thirty lines below.
    //
    // So the size is decided once, before any decoder runs, from the same
    // `/Columns` x `/Rows` the file declared.
    if let Some(rows) = height_opt {
        let bytes_per_row = (width as usize).div_ceil(8);
        let packed = usize::try_from(rows)
            .ok()
            .and_then(|rows| bytes_per_row.checked_mul(rows));
        match packed {
            None => return Err(Error::Decode("CCITT packed output size overflow".to_string())),
            Some(packed) if packed > crate::decoders::ccitt::MAX_CCITT_PACKED_BYTES => {
                return Err(Error::Decode(format!(
                    "CCITT image of {width}x{rows} would need {packed} bytes, above the {}-byte decoder cap",
                    crate::decoders::ccitt::MAX_CCITT_PACKED_BYTES
                )));
            },
            Some(_) => {},
        }
    }

    log::debug!(
        "CCITT decompression: {} bytes, {}x{} pixels, K={}, BlackIs1={}",
        data.len(),
        params.columns,
        params.rows.unwrap_or(0),
        params.k,
        params.black_is_1
    );

    // Support both Group 3 and Group 4
    if params.is_group_3() {
        log::debug!("CCITT Group 3 decompression requested (K={})", params.k);
    } else {
        log::debug!("CCITT Group 4 decompression requested");
    }

    // The in-house decoder (Group 4 T.6, and Group 3 T.4 for K >= 0). It
    // honors /EncodedByteAlign and recovers partial content from truncated or
    // damaged streams instead of blanking the page. A stream that begins with
    // zero bytes no code starts with is read again from its first non-zero
    // byte, as some producers pad the start of the data.
    let mut rows_valid: Option<usize> = None;
    let decoded = crate::decoders::ccitt::decode(data, params).or_else(|first_err| {
        let first_nonzero = data.iter().position(|b| *b != 0).unwrap_or(data.len());
        if first_nonzero == 0 || first_nonzero == data.len() {
            return Err(first_err);
        }
        log::debug!(
            "CCITT decode declined ({first_err}); retrying past {first_nonzero} zero bytes"
        );
        crate::decoders::ccitt::decode(&data[first_nonzero..], params)
    });
    let result = match decoded {
        Ok(decoded) => {
            rows_valid = Some(decoded.rows_decoded);
            if decoded.recovered_partial {
                log::warn!(
                    "CCITT: recovered {} rows then padded white (truncated/damaged stream, {}x{}, {} bytes)",
                    decoded.rows_decoded,
                    params.columns,
                    params.rows.unwrap_or(0),
                    data.len()
                );
            }
            Ok(decoded.data)
        },
        Err(e) => Err(e),
    };

    Ok(result.map(|mut output| {
        if params.black_is_1 {
            invert_bilevel_pixels(&mut output);
        }
        (output, rows_valid.unwrap_or(usize::MAX))
    }))
}

/// The blank buffer [`decompress_ccitt_reporting`] returns, with zero valid
/// rows, for data the decoder could not read.
fn blank_substitute(data: &[u8], params: &CcittParams, e: Error) -> Result<(Vec<u8>, usize)> {
    // The decoder failed. Do NOT silently return an all-white page
    // (the old behavior that produced the blank-page bug) — warn loudly
    // and surface a controlled white fallback only as a last resort so
    // the failure is visible in logs rather than masked as success.
    log::warn!(
        "CCITT decompression failed ({}x{}, {} bytes, K={}, EncodedByteAlign={}): {} — substituting blank image (DECODE FAILED, not a blank scan)",
        params.columns,
        params.rows.unwrap_or(0),
        data.len(),
        params.k,
        params.encoded_byte_align,
        e
    );
    let bytes_per_row = (params.columns as usize).div_ceil(8);
    let rows = usize::try_from(params.rows.unwrap_or(1))
        .map_err(|_| Error::Decode("CCITT row count exceeds platform limits".to_string()))?;
    let expected_bytes = rows
        .checked_mul(bytes_per_row)
        .ok_or_else(|| Error::Decode("CCITT fallback size overflow".to_string()))?;
    let fallback_len = expected_bytes.max(bytes_per_row);
    let mut fallback = Vec::new();
    fallback.try_reserve_exact(fallback_len).map_err(|_| {
        Error::Decode(format!("Unable to allocate {fallback_len} bytes for CCITT fallback"))
    })?;
    fallback.resize(fallback_len, 0);
    // Nothing in this buffer came from the stream.
    Ok((fallback, 0))
}

/// Convert run-length transition positions to byte-packed pixels.
///
/// The transitions array contains positions where the color changes from white to black
/// or black to white, starting with white. For example, [3, 5, 8] means:
/// - Pixels 0-2: white
/// - Pixels 3-4: black
/// - Pixels 5-7: white
///
/// Generic over the transition scalar so a producer's own width needs no
/// conversion. Positions are compared in `usize`, so no width is truncated.
pub(crate) fn transitions_to_bytes<T: Copy + Into<u32>>(
    transitions: &[T],
    width: usize,
) -> Result<Vec<u8>> {
    let bytes_per_row = width.div_ceil(8);
    let mut row_bytes = Vec::new();
    row_bytes.try_reserve_exact(bytes_per_row).map_err(|_| {
        Error::Decode(format!("Unable to allocate {bytes_per_row} bytes for a CCITT row"))
    })?;
    row_bytes.resize(bytes_per_row, 0);

    let mut is_black = false; // Start with white
    let mut start_pos: usize = 0;

    for &transition_pos in transitions {
        let transition_pos = Into::<u32>::into(transition_pos) as usize;
        if is_black {
            // Fill black pixels from start_pos to transition_pos
            for pixel_idx in start_pos..transition_pos.min(width) {
                let byte_idx = pixel_idx / 8;
                let bit_idx = 7 - (pixel_idx % 8);
                row_bytes[byte_idx] |= 1 << bit_idx;
            }
        }
        // Switch color for next run
        is_black = !is_black;
        start_pos = transition_pos;
    }

    // Handle remaining pixels in the last run
    if is_black && start_pos < width {
        for pixel_idx in start_pos..width {
            let byte_idx = pixel_idx / 8;
            let bit_idx = 7 - (pixel_idx % 8);
            row_bytes[byte_idx] |= 1 << bit_idx;
        }
    }

    Ok(row_bytes)
}

pub(crate) fn append_transition_row<T: Copy + Into<u32>>(
    output: &mut Vec<u8>,
    transitions: &[T],
    width: usize,
) -> Result<()> {
    let row = transitions_to_bytes(transitions, width)?;
    // The one place every CCITT decoder grows its output. `/Rows` is optional,
    // and without it nothing bounded the total before decoding: a Group 4 row
    // that repeats the row above costs one bit, so a few kilobytes of stream
    // decoded to gigabytes. The same bound the declared size is held to.
    let cap = crate::decoders::ccitt::MAX_CCITT_PACKED_BYTES;
    if output.len().saturating_add(row.len()) > cap {
        return Err(Error::Decode(format!(
            "CCITT output passed the {cap}-byte decoder cap with no /Rows to bound it"
        )));
    }
    output.try_reserve(row.len()).map_err(|_| {
        Error::Decode(format!("Unable to grow CCITT output by {} bytes", row.len()))
    })?;
    output.extend_from_slice(&row);
    Ok(())
}

/// Decompresses CCITT Group 4 encoded data (legacy API for backwards compatibility).
///
/// This is a convenience function that uses default CCITT parameters.
#[deprecated(
    since = "0.1.5",
    note = "Use decompress_ccitt with CcittParams instead"
)]
pub fn decompress_ccitt_group4(data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let params = CcittParams {
        columns: width,
        rows: Some(height),
        // ISO 32000-1:2008 Table 11: K < 0 selects pure two-dimensional
        // (Group 4) encoding. `CcittParams::default()` carries the *filter's*
        // default of K = 0, which is Group 3 one-dimensional — so taking the
        // default here handed Group 4 data to the Group 3 decoder, and this
        // function never decoded anything its name promises. The failure is
        // silent: callers fall back to the still-compressed bytes, and a mask
        // built from them samples past the end of its own data at almost every
        // pixel.
        k: -1,
        ..Default::default()
    };
    decompress_ccitt(data, &params)
}

/// Invert all bits in a bilevel image.
///
/// This is used when /BlackIs1=true to convert from:
/// - white=1, black=0 (inverted representation)
///
/// to standard PDF representation:
/// - white=0, black=1
fn invert_bilevel_pixels(data: &mut [u8]) {
    for byte in data.iter_mut() {
        *byte = !*byte;
    }
}

/// Convert 1-bit bilevel image to 8-bit grayscale.
///
/// Each bit in the input is expanded to a full byte where:
/// - 0 (white) -> 0xFF (white in 8-bit)
/// - 1 (black) -> 0x00 (black in 8-bit)
///
/// # Arguments
///
/// * `bilevel_data` - Packed bilevel image data (1 bit per pixel)
/// * `width` - Image width in pixels
/// * `height` - Image height in pixels
///
/// # Returns
///
/// A vector of 8-bit grayscale pixels suitable for image processing and OCR,
/// or an error when `width` × `height` is over the crate's decode limit: the
/// dimensions come from the image dictionary, and a CCITT stream with no
/// `/Rows` does not bound them.
pub fn bilevel_to_grayscale(bilevel_data: &[u8], width: u32, height: u32) -> Result<Vec<u8>> {
    let len = crate::limits::sample_buffer_len(width, height, 1, "CCITT grey samples")?;
    let width = width as usize;
    let height = height as usize;
    let mut grayscale = Vec::with_capacity(len);

    for row_idx in 0..height {
        // Each row in bilevel data is padded to byte boundary
        let row_start = row_idx * width.div_ceil(8);

        for col_idx in 0..width {
            let byte_idx = row_start + (col_idx / 8);
            if byte_idx < bilevel_data.len() {
                let bit_pos = 7 - (col_idx % 8);
                let bit = (bilevel_data[byte_idx] >> bit_pos) & 1;
                // 0 (white) -> 0xFF, 1 (black) -> 0x00
                // Standard interpretation for CCITT/fax images
                grayscale.push(if bit == 0 { 0xFF } else { 0x00 });
            } else {
                // Out of bounds - default to white
                grayscale.push(0xFF);
            }
        }
    }

    Ok(grayscale)
}

#[cfg(test)]
#[path = "_tests/ccitt_bilevel__tests.rs"]
mod tests;

#[cfg(test)]
#[path = "_tests/ccitt_bilevel__group4_entry_point_tests.rs"]
mod group4_entry_point_tests;
