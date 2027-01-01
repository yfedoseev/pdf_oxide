//! ASCIIHexDecode implementation.
//!
//! Decodes hexadecimal-encoded data (e.g., "48656C6C6F" -> "Hello").
//! Whitespace is ignored, and odd-length input is padded with implicit '0'.

use crate::decoders::StreamDecoder;
use crate::error::{Error, Result};

/// ASCIIHexDecode filter implementation.
///
/// Decodes data encoded as pairs of hexadecimal digits.
pub struct AsciiHexDecoder;

impl StreamDecoder for AsciiHexDecoder {
    fn decode(&self, input: &[u8]) -> Result<Vec<u8>> {
        let mut output = Vec::new();
        // §7.4.2: white space is ignored, and `>` is the end-of-data marker:
        // nothing after it is data.
        let data = input
            .iter()
            .position(|&c| c == b'>')
            .map_or(input, |eod| &input[..eod]);
        let mut chars = data
            .iter()
            .filter(|&&c| !crate::lexer::is_pdf_whitespace(c))
            .peekable();

        while let Some(&high) = chars.next() {
            // If odd length, pad with '0'
            let low = chars.next().copied().unwrap_or(b'0');

            // Convert hex digits to byte
            let (Some(high_nibble), Some(low_nibble)) =
                (hex_digit_to_value(high), hex_digit_to_value(low))
            else {
                let bad = if hex_digit_to_value(high).is_none() {
                    high
                } else {
                    low
                };
                return recovered_prefix(output, bad);
            };

            let byte = (high_nibble << 4) | low_nibble;
            output.push(byte);
        }

        Ok(output)
    }

    fn name(&self) -> &str {
        "ASCIIHexDecode"
    }
}

/// A bad digit (§7.4.2 says nothing of recovery): the bytes decoded before
/// it are the stream, as LZWDecode keeps its prefix, and the loss is
/// reported. Nothing decoded is still an error.
fn recovered_prefix(output: Vec<u8>, bad: u8) -> Result<Vec<u8>> {
    if output.is_empty() {
        return Err(Error::Decode(format!("ASCIIHexDecode: invalid hex digit '{}'", bad as char)));
    }
    crate::extractors::warnings::note_stream_cut();
    let message = format!(
        "ASCIIHexDecode stream recovered only in part, the rest is lost: {} bytes decoded \
         before the invalid digit '{}'",
        output.len(),
        bad.escape_ascii()
    );
    log::warn!("{message}");
    crate::extractors::warnings::push_global_warning(crate::extractors::warnings::Warning {
        category: crate::extractors::warnings::WarningCategory::ContentSkipped,
        page: None,
        message,
        spec_section: Some("7.4.2"),
    });
    Ok(output)
}

/// Convert a hexadecimal ASCII character to its numeric value.
fn hex_digit_to_value(digit: u8) -> Option<u8> {
    match digit {
        b'0'..=b'9' => Some(digit - b'0'),
        b'A'..=b'F' => Some(digit - b'A' + 10),
        b'a'..=b'f' => Some(digit - b'a' + 10),
        _ => None,
    }
}

#[cfg(test)]
#[path = "_tests/ascii_hex__tests.rs"]
mod tests;
