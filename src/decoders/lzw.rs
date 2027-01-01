//! LZWDecode implementation for PDF.
//!
//! Decompresses data using the Lempel-Ziv-Welch (LZW) algorithm as specified
//! in the PDF Reference (Section 7.4.4).
//!
//! PDF's LZW implementation:
//! - Uses MSB-first bit ordering
//! - Starts with 9-bit codes
//! - Increases code size when table fills up: one code early by default
//!   (`/EarlyChange 1`, as TIFF does), or as late as possible with
//!   `/EarlyChange 0` (as GIF does)
//! - Clear code is 256, EOD code is 257
//! - First available code is 258

// Values read from the file enter here: a cast that truncates, wraps or drops
// a sign turns an out-of-range value into a plausible wrong one.
#![deny(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
use crate::decoders::StreamDecoder;
use crate::error::{Error, Result};

/// LZWDecode filter implementation.
///
/// Decompresses data using the LZW algorithm.
pub struct LzwDecoder;

impl StreamDecoder for LzwDecoder {
    fn decode(&self, input: &[u8]) -> Result<Vec<u8>> {
        decode_lzw(input, true)
    }

    fn name(&self) -> &str {
        "LZWDecode"
    }
}

/// Decode an LZW stream whose code length grows one code early when
/// `early_change` is set (ISO 32000-1:2008 Table 8, `/EarlyChange`, default
/// 1) and as late as possible otherwise.
///
/// The declared switch is tried first. Only when it fails is the other
/// switch tried, for a producer that declared the wrong one, and a structured
/// warning says so. A stream that ends without its end-of-data code decodes
/// to what it holds. A stream with an invalid code under both switches keeps
/// what was decoded before that code, reported as content lost; with
/// nothing before it, the stream is an error.
pub(crate) fn decode_lzw(input: &[u8], early_change: bool) -> Result<Vec<u8>> {
    // Both decoders stop at the decompression limit while they decode, as
    // FlateDecode does: LZW can repeat a 4,096-byte string per 12-bit
    // code. Reaching the limit is an answer, not a decode failure, so it
    // does not fall back to another decoder.
    let limit = super::flate::decompression_limit();
    let (msg, prefix) = match decode_with_switch(input, limit, early_change) {
        Ok(data) => return Ok(data),
        Err(LzwFailure::LimitReached) => {
            return Err(super::flate::limit_reached("LZWDecode", limit))
        },
        Err(LzwFailure::Decode { message, decoded }) => (message, decoded),
    };
    match decode_with_switch(input, limit, !early_change) {
        Ok(data) => {
            report(
                crate::extractors::warnings::WarningCategory::SpecViolation,
                format!(
                    "LZWDecode stream read through a recovery: it does not decode with \
                     /EarlyChange {} ({msg}); read with /EarlyChange {}, {} bytes",
                    u8::from(early_change),
                    u8::from(!early_change),
                    data.len()
                ),
            );
            Ok(data)
        },
        Err(LzwFailure::LimitReached) => Err(super::flate::limit_reached("LZWDecode", limit)),
        Err(LzwFailure::Decode { decoded, .. }) => {
            // Both switches read the same codes until the table first grows
            // and part there. The wrong switch misreads the codes after that
            // and meets an invalid one within a few; the switch the stream
            // was written with reads on to the damage. So the longer prefix
            // is the one written, and the declared one on a tie.
            let prefix = if decoded.len() > prefix.len() {
                decoded
            } else {
                prefix
            };
            if prefix.is_empty() {
                return Err(Error::Decode(msg));
            }
            crate::extractors::warnings::note_stream_cut();
            report(
                crate::extractors::warnings::WarningCategory::ContentSkipped,
                format!(
                    "LZWDecode stream recovered only in part, the rest is lost: {} bytes \
                     decoded before an invalid code ({msg})",
                    prefix.len()
                ),
            );
            Ok(prefix)
        },
    }
}

/// Log `message` and record it as a structured warning citing §7.4.4.
fn report(category: crate::extractors::warnings::WarningCategory, message: String) {
    log::warn!("{message}");
    crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
        category,
        page: None,
        message,
        spec_section: Some("7.4.4"),
    });
}

/// Decode with one code-size switch.
fn decode_with_switch(
    input: &[u8],
    limit: u64,
    early_change: bool,
) -> std::result::Result<Vec<u8>, LzwFailure> {
    crate::work::add(crate::work::Work::LzwPasses, 1);
    decode_lzw_custom(input, limit, early_change)
}

/// Why a decode did not produce the stream.
enum LzwFailure {
    /// The output reached the decompression limit.
    LimitReached,
    /// A code did not decode: why, and what the codes before it decoded to.
    Decode {
        /// Why.
        message: String,
        /// The output up to the invalid code.
        decoded: Vec<u8>,
    },
}

/// Decode an LZW stream (§7.4.4.2).
///
/// The table holds each string as its prefix code and last byte, with its
/// length, so a code is written by walking its prefixes back to front into
/// the output, without a copy of the string per entry.
fn decode_lzw_custom(
    input: &[u8],
    limit: u64,
    early_change: bool,
) -> std::result::Result<Vec<u8>, LzwFailure> {
    const CLEAR_CODE: u16 = 256;
    const EOD_CODE: u16 = 257;
    const FIRST_CODE: u16 = 258;
    const TABLE_SIZE: u16 = 4096;
    const MAX_CODE_BITS: u8 = 12;

    let mut prefix = [0u16; TABLE_SIZE as usize];
    let mut suffix = [0u8; TABLE_SIZE as usize];
    let mut length = [0u16; TABLE_SIZE as usize];
    for byte in 0..=255u8 {
        suffix[usize::from(byte)] = byte;
        length[usize::from(byte)] = 1;
    }

    let mut output = Vec::new();
    let mut code_bits = 9;
    let mut next_code = FIRST_CODE;
    let mut bit_reader = BitReader::new(input);
    let mut prev_code: Option<u16> = None;

    // Append the string for `code` (a code below `next_code`, not CLEAR or
    // EOD) to the output and return its first byte.
    let emit = |output: &mut Vec<u8>, code: u16, prefix: &[u16], suffix: &[u8], length: &[u16]| {
        let len = usize::from(length[usize::from(code)]);
        let start = output.len();
        output.resize(start + len, 0);
        let mut c = code;
        for i in (0..len).rev() {
            output[start + i] = suffix[usize::from(c)];
            c = prefix[usize::from(c)];
        }
        output[start]
    };

    loop {
        // Increase the code size BEFORE reading. With EarlyChange 1 it grows
        // when next_code == 2^code_bits - 1 (511, 1023, 2047), one code
        // earlier than with EarlyChange 0, which waits until 2^code_bits.
        if code_bits < MAX_CODE_BITS {
            let increase_at = (1 << code_bits) - u16::from(early_change);
            if next_code == increase_at {
                code_bits += 1;
            }
        }

        let code = match bit_reader.read_bits(code_bits) {
            // A code of at most 12 bits.
            Some(c) => match u16::try_from(c) {
                Ok(code) => code,
                Err(_) => break,
            },
            None => break, // End of data
        };

        if code == EOD_CODE {
            break;
        }

        if code == CLEAR_CODE {
            code_bits = 9;
            next_code = FIRST_CODE;
            prev_code = None;
            continue;
        }

        let first_byte = if code < next_code {
            emit(&mut output, code, &prefix, &suffix, &length)
        } else if let (true, Some(prev)) = (code == next_code, prev_code) {
            // The code being defined: the previous string and its own first
            // byte.
            let first = emit(&mut output, prev, &prefix, &suffix, &length);
            output.push(first);
            first
        } else {
            return Err(LzwFailure::Decode {
                message: format!(
                    "Invalid LZW code: {} (next_code={}, code_bits={})",
                    code, next_code, code_bits
                ),
                decoded: output,
            });
        };
        if output.len() as u64 > limit {
            return Err(LzwFailure::LimitReached);
        }

        // Add new entry to table
        if let Some(prev) = prev_code {
            if next_code < TABLE_SIZE {
                let at = usize::from(next_code);
                prefix[at] = prev;
                suffix[at] = first_byte;
                length[at] = length[usize::from(prev)] + 1;
                next_code += 1;
            }
        }

        prev_code = Some(code);
    }

    Ok(output)
}

/// Bit reader for MSB-first bit ordering.
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8, // 0-7, position within current byte (0 = MSB)
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
        }
    }

    fn read_bits(&mut self, n: u8) -> Option<u32> {
        if n == 0 || n > 16 {
            return None;
        }

        let mut result = 0u32;
        let mut remaining = n;

        while remaining > 0 {
            if self.byte_pos >= self.data.len() {
                return None;
            }

            let bits_in_current_byte = 8 - self.bit_pos;
            let bits_to_read = remaining.min(bits_in_current_byte);

            // Extract bits from current byte
            let byte = self.data[self.byte_pos];
            let shift_amount = bits_in_current_byte - bits_to_read;
            let mask = if bits_to_read == 8 {
                0xFF
            } else {
                ((1u8 << bits_to_read) - 1) << shift_amount
            };
            let bits = (byte & mask) >> shift_amount;

            result = (result << bits_to_read) | (bits as u32);

            self.bit_pos += bits_to_read;
            if self.bit_pos >= 8 {
                self.byte_pos += 1;
                self.bit_pos = 0;
            }

            remaining -= bits_to_read;
        }

        Some(result)
    }
}

#[cfg(test)]
#[path = "_tests/lzw__tests.rs"]
mod tests;
