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
