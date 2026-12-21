use super::*;

#[test]
fn test_encode_identity_h() {
    let mut encoder = UnicodeEncoder::new();
    // Simple lookup: A=1, B=2
    let lookup = |cp: u32| match cp {
        0x41 => Some(1_u16),
        0x42 => Some(2_u16),
        _ => None,
    };

    let result = encoder.encode_identity_h("AB", lookup);
    assert_eq!(result, "<00010002>");
}

#[test]
fn test_encode_identity_h_missing_glyph() {
    let mut encoder = UnicodeEncoder::new();
    let lookup = |_: u32| None;

    let result = encoder.encode_identity_h("A", lookup);
    assert_eq!(result, "<0000>"); // .notdef
}

#[test]
fn test_encode_literal_simple() {
    let result = UnicodeEncoder::encode_literal("Hello");
    assert_eq!(result, "(Hello)");
}

#[test]
fn test_encode_literal_escapes() {
    let result = UnicodeEncoder::encode_literal("(test)");
    assert_eq!(result, "(\\(test\\))");

    let result = UnicodeEncoder::encode_literal("back\\slash");
    assert_eq!(result, "(back\\\\slash)");
}

#[test]
fn test_encode_utf16be() {
    // Simple ASCII
    let result = UnicodeEncoder::encode_utf16be("A");
    assert_eq!(result, "<FEFF0041>");

    // BMP character (Euro sign)
    let result = UnicodeEncoder::encode_utf16be("\u{20AC}");
    assert_eq!(result, "<FEFF20AC>");
}

#[test]
fn test_encode_utf16be_supplementary() {
    // Emoji (U+1F600 = GRINNING FACE)
    let result = UnicodeEncoder::encode_utf16be("\u{1F600}");
    // U+1F600 = surrogate pair D83D DE00
    assert_eq!(result, "<FEFFD83DDE00>");
}

#[test]
fn test_encode_text_auto() {
    // Pure ASCII -> literal
    let result = UnicodeEncoder::encode_text("Hello");
    assert_eq!(result, "(Hello)");

    // Unicode -> UTF-16BE
    let result = UnicodeEncoder::encode_text("Hello\u{20AC}World");
    assert!(result.starts_with("<FEFF"));
}

#[test]
fn test_winansi_mapping() {
    assert_eq!(unicode_to_winansi(0x41), Some(0x41)); // 'A'
    assert_eq!(unicode_to_winansi(0x20AC), Some(0x80)); // Euro
    assert_eq!(unicode_to_winansi(0x2019), Some(0x92)); // Right single quote
    assert_eq!(unicode_to_winansi(0x10000), None); // Outside range
}

#[test]
fn test_math_alphanumeric_basic() {
    // Italic small x (U+1D465) → 'x'
    assert_eq!(math_alphanumeric_base(0x1D465), Some(0x78));
    // Italic capital A (U+1D434) → 'A'
    assert_eq!(math_alphanumeric_base(0x1D434), Some(0x41));
    // Bold small a (U+1D41A) → 'a'
    assert_eq!(math_alphanumeric_base(0x1D41A), Some(0x61));
    // Math italic h hole (U+1D455) → 'h'
    assert_eq!(math_alphanumeric_base(0x1D455), Some(0x68));
    // Outside the block
    assert_eq!(math_alphanumeric_base(0x41), None);
    assert_eq!(math_alphanumeric_base(0x1D800), None);
}

#[test]
fn test_math_alphanumeric_greek() {
    // Mathematical italic small beta (U+1D6FD) → β (U+03B2)
    assert_eq!(math_alphanumeric_base(0x1D6FD), Some(0x03B2));
    // Mathematical italic small sigma (U+1D70E) → σ (U+03C3)
    assert_eq!(math_alphanumeric_base(0x1D70E), Some(0x03C3));
    // Mathematical italic capital Alpha (U+1D6E2) → Α (U+0391)
    assert_eq!(math_alphanumeric_base(0x1D6E2), Some(0x0391));
}

#[test]
fn test_math_alphanumeric_digits() {
    // Bold zero (U+1D7CE) → '0'
    assert_eq!(math_alphanumeric_base(0x1D7CE), Some(0x30));
    // Mono nine (U+1D7FF) → '9'
    assert_eq!(math_alphanumeric_base(0x1D7FF), Some(0x39));
}

#[test]
fn test_is_winansi_char() {
    assert!(is_winansi_char('A'));
    assert!(is_winansi_char('\u{20AC}')); // Euro
    assert!(!is_winansi_char('\u{4E2D}')); // Chinese character
}

#[test]
fn test_encode_bytes_as_hex() {
    let result = encode_bytes_as_hex(&[0x41, 0x42, 0x43]);
    assert_eq!(result, "<414243>");
}

#[test]
fn test_encode_bytes_as_literal() {
    let result = encode_bytes_as_literal(b"ABC");
    assert_eq!(result, "(ABC)");

    let result = encode_bytes_as_literal(&[0x28, 0x29]); // '(' ')'
    assert_eq!(result, "(\\(\\))");
}

#[test]
fn test_encoder_caching() {
    let mut encoder = UnicodeEncoder::new();
    let lookup = |cp: u32| Some(cp as u16);

    encoder.encode_identity_h("AAA", lookup);
    assert_eq!(encoder.cache_size(), 1); // Only 'A' cached

    encoder.encode_identity_h("ABC", lookup);
    assert_eq!(encoder.cache_size(), 3); // A, B, C cached

    encoder.clear_cache();
    assert_eq!(encoder.cache_size(), 0);
}
