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
mod tests {

    #[test]
    fn test_a_bad_digit_keeps_the_bytes_before_it() {
        assert_eq!(AsciiHexDecoder.decode(b"41 4Z 42>").unwrap(), b"A");
    }

    #[test]
    fn test_a_bad_first_digit_is_still_an_error() {
        assert!(AsciiHexDecoder.decode(b"Z1>").is_err());
    }
    use super::*;

    /// §7.4.2: `>` ends the data; what follows it is not decoded.
    #[test]
    fn test_ascii_hex_decode_stops_at_the_end_of_data_marker() {
        let output = AsciiHexDecoder.decode(b"4142>4344").unwrap();
        assert_eq!(output, b"AB");
    }

    /// Table 1: NUL is white space, ignored like the others.
    #[test]
    fn test_ascii_hex_decode_skips_nul() {
        let output = AsciiHexDecoder.decode(b"41\x004\x002>").unwrap();
        assert_eq!(output, b"AB");
    }

    #[test]
    fn test_ascii_hex_decode_simple() {
        let decoder = AsciiHexDecoder;
        let input = b"48656C6C6F";
        let output = decoder.decode(input).unwrap();
        assert_eq!(output, b"Hello");
    }

    #[test]
    fn test_ascii_hex_decode_with_whitespace() {
        let decoder = AsciiHexDecoder;
        let input = b"48 65 6C 6C 6F"; // "Hello" with spaces
        let output = decoder.decode(input).unwrap();
        assert_eq!(output, b"Hello");
    }

    #[test]
    fn test_ascii_hex_decode_odd_length() {
        let decoder = AsciiHexDecoder;
        let input = b"486"; // Odd length - should pad with 0 -> "48 60"
        let output = decoder.decode(input).unwrap();
        assert_eq!(output, b"H`");
    }

    #[test]
    fn test_ascii_hex_decode_with_end_marker() {
        let decoder = AsciiHexDecoder;
        let input = b"48656C6C6F>"; // "Hello" with EOD marker
        let output = decoder.decode(input).unwrap();
        assert_eq!(output, b"Hello");
    }

    #[test]
    fn test_ascii_hex_decode_lowercase() {
        let decoder = AsciiHexDecoder;
        let input = b"48656c6c6f"; // lowercase hex
        let output = decoder.decode(input).unwrap();
        assert_eq!(output, b"Hello");
    }

    #[test]
    fn test_ascii_hex_decode_mixed_case() {
        let decoder = AsciiHexDecoder;
        let input = b"48656C6c6F"; // mixed case
        let output = decoder.decode(input).unwrap();
        assert_eq!(output, b"Hello");
    }

    #[test]
    fn test_ascii_hex_decode_empty() {
        let decoder = AsciiHexDecoder;
        let input = b"";
        let output = decoder.decode(input).unwrap();
        assert_eq!(output, b"");
    }

    #[test]
    fn test_ascii_hex_decode_invalid_digit() {
        let decoder = AsciiHexDecoder;
        let input = b"4G"; // 'G' is not a valid hex digit
        let result = decoder.decode(input);
        assert!(result.is_err());
    }

    #[test]
    fn test_ascii_hex_decoder_name() {
        let decoder = AsciiHexDecoder;
        assert_eq!(decoder.name(), "ASCIIHexDecode");
    }

    #[test]
    fn test_hex_digit_to_value() {
        assert_eq!(hex_digit_to_value(b'0'), Some(0));
        assert_eq!(hex_digit_to_value(b'9'), Some(9));
        assert_eq!(hex_digit_to_value(b'A'), Some(10));
        assert_eq!(hex_digit_to_value(b'F'), Some(15));
        assert_eq!(hex_digit_to_value(b'a'), Some(10));
        assert_eq!(hex_digit_to_value(b'f'), Some(15));
        assert_eq!(hex_digit_to_value(b'G'), None);
        assert_eq!(hex_digit_to_value(b'z'), None);
    }
}
