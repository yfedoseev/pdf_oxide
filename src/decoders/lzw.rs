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
mod tests {
    use super::*;
    use weezl::{encode::Encoder as LzwEncoder, BitOrder};

    /// `n` CLEAR codes (256, nine bits each), then EOD.
    fn clear_codes(n: usize) -> Vec<u8> {
        let mut bits: Vec<bool> = Vec::with_capacity(9 * (n + 1));
        for code in std::iter::repeat_n(256u16, n).chain([257]) {
            bits.extend((0..9).rev().map(|b| code >> b & 1 == 1));
        }
        bits.chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << (7 - i)))
            })
            .collect()
    }

    /// A CLEAR code resets the table to its 258 initial codes. Rebuilding
    /// those from scratch at every CLEAR made a stream of CLEARs cost 256
    /// allocations per nine bits. A comparison, not a duration: the same
    /// number of literal codes sets the scale on any machine.
    #[test]
    fn test_clear_codes_cost_no_more_than_literal_codes() {
        let n = 200_000;
        let clears = clear_codes(n);
        // The same number of nine-bit codes, each a literal byte, with a CLEAR
        // before the table fills.
        let mut bits: Vec<bool> = Vec::new();
        for i in 0..n {
            let code: u16 = if i % 200 == 0 { 256 } else { 65 };
            bits.extend((0..9).rev().map(|b| code >> b & 1 == 1));
        }
        bits.extend((0..9).rev().map(|b| 257u16 >> b & 1 == 1));
        let literals: Vec<u8> = bits
            .chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << (7 - i)))
            })
            .collect();
        let time = |data: &[u8]| {
            (0..3)
                .map(|_| {
                    let start = crate::test_clock::thread_cpu();
                    let _ = decode_lzw_custom(data, u64::MAX, true);
                    crate::test_clock::thread_cpu().saturating_sub(start)
                })
                .min()
                .expect("three runs")
        };
        let (clear, literal) = (time(&clears), time(&literals));
        assert!(
            clear.as_secs_f64() < 4.0 * literal.as_secs_f64().max(1e-4),
            "{n} CLEAR codes took {clear:?}, {n} literal codes {literal:?}"
        );
    }

    /// Text long enough for the table to pass 511 and 1023 entries, so the
    /// code-size switch matters.
    fn switch_crossing_text() -> Vec<u8> {
        (0..400u32)
            .flat_map(|i| format!("{} {} ", i * 7919 % 1000, i * 31).into_bytes())
            .collect()
    }

    /// A stream cut before its end-of-data code: its last byte, which holds
    /// that code, dropped. The last code may lose its bits with it.
    fn without_eod(encoded: &[u8]) -> &[u8] {
        &encoded[..encoded.len() - 1]
    }

    /// `/EarlyChange` chooses the switch: each stream decodes under the switch
    /// it was encoded with, with or without its end-of-data code.
    #[test]
    fn test_early_change_selects_the_code_size_switch() {
        let data = switch_crossing_text();
        let early = LzwEncoder::with_tiff_size_switch(BitOrder::Msb, 8)
            .encode(&data)
            .unwrap();
        let late = LzwEncoder::new(BitOrder::Msb, 8).encode(&data).unwrap();
        assert_ne!(early, late, "the text crosses a code-size switch");
        assert_eq!(decode_lzw(&early, true).unwrap(), data);
        assert_eq!(decode_lzw(&late, false).unwrap(), data);
        for (stream, switch) in [(&early, true), (&late, false)] {
            let decoded = decode_lzw(without_eod(stream), switch).unwrap();
            assert!(data.starts_with(&decoded) && decoded.len() + 8 > data.len());
        }
    }

    /// A stream that does not decode under its declared switch is read with
    /// the other one rather than lost.
    #[test]
    fn test_a_stream_with_the_wrong_switch_declared_still_decodes() {
        let data = switch_crossing_text();
        let late = LzwEncoder::new(BitOrder::Msb, 8).encode(&data).unwrap();
        assert_eq!(decode_lzw(&late, true).unwrap(), data);
    }

    /// A stream written with the switch it declares is decoded in one pass:
    /// the other switch is tried only after the declared one fails. A
    /// decoder that tried one reader and fell back to another decoded every
    /// such stream twice.
    #[test]
    fn test_a_stream_with_its_declared_switch_is_decoded_in_one_pass() {
        let data: Vec<u8> = (0..20_000u32).map(|k| (k * 7 % 251) as u8).collect();
        let early = LzwEncoder::with_tiff_size_switch(BitOrder::Msb, 8)
            .encode(&data)
            .unwrap();
        let late = LzwEncoder::new(BitOrder::Msb, 8).encode(&data).unwrap();
        for (stream, declared) in [(&early, true), (&late, false)] {
            crate::work::reset();
            let _ = crate::extractors::warnings::drain_global_warnings();
            assert_eq!(decode_lzw(stream, declared).unwrap(), data);
            // No reader was tried and given up on: nothing is reported.
            assert!(crate::extractors::warnings::drain_global_warnings().is_empty());
            assert_eq!(
                crate::work::count(crate::work::Work::LzwPasses),
                1,
                "passes over a stream that decodes with its declared switch"
            );
        }
    }

    /// The decoder against the external encoder: pseudo-random data of many
    /// lengths and alphabets, both code-size switches, past the table's
    /// 4,096 entries and its clearing, round-trips exactly.
    #[test]
    fn test_decoder_matches_the_reference_encoder() {
        let mut state = 0x2545_F491_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        for len in [0usize, 1, 2, 3, 255, 4_096, 20_000, 120_000] {
            for alphabet in [2u32, 16, 256] {
                let data: Vec<u8> = (0..len)
                    .map(|_| (next() % alphabet).to_le_bytes()[0])
                    .collect();
                let early = LzwEncoder::with_tiff_size_switch(BitOrder::Msb, 8)
                    .encode(&data)
                    .unwrap();
                let late = LzwEncoder::new(BitOrder::Msb, 8).encode(&data).unwrap();
                assert_eq!(decode_lzw(&early, true).unwrap(), data, "len {len} /{alphabet}");
                assert_eq!(decode_lzw(&late, false).unwrap(), data, "len {len} /{alphabet}");
            }
        }
    }

    #[test]
    fn test_lzw_decode_simple() {
        let decoder = LzwDecoder;

        // Compress some data
        let original = b"ABCABCABCABC";
        let mut encoder = LzwEncoder::new(BitOrder::Msb, 8);
        let compressed = encoder.encode(original).unwrap();

        // Decompress
        let decoded = decoder.decode(&compressed).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn test_lzw_decode_empty() {
        let decoder = LzwDecoder;

        let original = b"";
        let mut encoder = LzwEncoder::new(BitOrder::Msb, 8);
        let compressed = encoder.encode(original).unwrap();

        let decoded = decoder.decode(&compressed).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn test_lzw_decode_repeated_pattern() {
        let decoder = LzwDecoder;

        // LZW is efficient with repeated patterns
        let original = b"The quick brown fox jumps over the lazy dog. ".repeat(10);
        let mut encoder = LzwEncoder::new(BitOrder::Msb, 8);
        let compressed = encoder.encode(&original).unwrap();

        let decoded = decoder.decode(&compressed).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn test_lzw_decode_invalid_data() {
        let decoder = LzwDecoder;

        // Invalid LZW data: its first nine bits are the code 168, its next
        // nine the code 417, which no table holds yet. The one byte decoded
        // before it is kept and the loss reported.
        let invalid = b"This is not LZW compressed data";
        let _ = crate::extractors::warnings::drain_global_warnings();
        assert_eq!(decoder.decode(invalid).unwrap(), [168]);
        assert_eq!(lost_reports().len(), 1);

        // A first code no table holds decodes to nothing: an error.
        let _ = crate::extractors::warnings::drain_global_warnings();
        assert!(decoder.decode(&codes(&[300, 65])).is_err());
    }

    /// Nine-bit codes, MSB first, padded with zero bits.
    fn codes(codes: &[u16]) -> Vec<u8> {
        let bits: Vec<bool> = codes
            .iter()
            .flat_map(|&c| (0..9).rev().map(move |b| c >> b & 1 == 1))
            .collect();
        bits.chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u8, |acc, (i, &b)| acc | (u8::from(b) << (7 - i)))
            })
            .collect()
    }

    fn lost_reports() -> Vec<crate::extractors::warnings::Warning> {
        crate::extractors::warnings::drain_global_warnings()
            .into_iter()
            .filter(|w| {
                w.category == crate::extractors::warnings::WarningCategory::ContentSkipped
                    && w.message.contains("recovered only in part")
            })
            .collect()
    }

    /// The text decoded before an invalid code is kept, and the loss is
    /// reported.
    #[test]
    fn test_a_stream_broken_by_an_invalid_code_keeps_what_was_decoded() {
        // CLEAR, "BT (", then a code past the table, then more text.
        let mut stream = vec![256, u16::from(b'B'), u16::from(b'T'), 32, u16::from(b'(')];
        stream.extend([500, u16::from(b'x'), 257]);
        let _ = crate::extractors::warnings::drain_global_warnings();
        assert_eq!(decode_lzw(&codes(&stream), true).unwrap(), b"BT (");
        let reports = lost_reports();
        assert_eq!(reports.len(), 1, "{reports:?}");
        assert_eq!(reports[0].spec_section, Some("7.4.4"));
    }

    /// A stream read only under the switch it did not declare is reported.
    #[test]
    fn test_a_stream_read_with_the_other_switch_is_reported() {
        let data = switch_crossing_text();
        let late = LzwEncoder::new(BitOrder::Msb, 8).encode(&data).unwrap();
        let _ = crate::extractors::warnings::drain_global_warnings();
        assert_eq!(decode_lzw(&late, true).unwrap(), data);
        let warnings = crate::extractors::warnings::drain_global_warnings();
        assert!(
            warnings
                .iter()
                .any(|w| w.category == crate::extractors::warnings::WarningCategory::SpecViolation
                    && w.message.contains("/EarlyChange 0")),
            "{warnings:?}"
        );

        // **The control.** Read under its own switch, nothing is reported.
        assert_eq!(decode_lzw(&late, false).unwrap(), data);
        assert!(crate::extractors::warnings::drain_global_warnings().is_empty());
    }

    #[test]
    fn test_lzw_decoder_name() {
        let decoder = LzwDecoder;
        assert_eq!(decoder.name(), "LZWDecode");
    }
}
