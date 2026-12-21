use super::*;

#[test]
fn test_utf16be_with_mark() {
    assert_eq!(decode_text_string(&[0xFE, 0xFF, 0x00, 0xE9, 0x27, 0x13]), "é✓");
}

/// §7.9.2.2: `ESC ja ESC` before the text names its language.
#[test]
fn test_language_escape_is_removed() {
    let mut bytes = vec![0xFE, 0xFF, 0x00, 0x1B];
    bytes.extend_from_slice(&[0x00, b'j', 0x00, b'a', 0x00, 0x1B, 0x30, 0x42]);
    assert_eq!(decode_text_string(&bytes), "\u{3042}");
}

#[test]
fn test_an_unpaired_surrogate_is_a_replacement_character() {
    assert_eq!(decode_text_string(&[0xFE, 0xFF, 0xD8, 0x00, 0x00, 0x41]), "\u{FFFD}A");
}

#[test]
fn test_utf8_with_mark() {
    assert_eq!(decode_text_string(b"\xEF\xBB\xBFGr\xC3\xB6\xC3\x9Fe"), "Größe");
}

#[test]
fn test_pdfdocencoding() {
    assert_eq!(decode_text_string(&[0xA0, b' ', b'5', 0x18]), "\u{20AC} 5\u{02D8}");
}

/// §7.9.2.2: without a byte order mark a text string is PDFDocEncoding,
/// even where its bytes happen to be valid UTF-8 (`C9 83` is `É…`, not
/// U+0243; `C3 85` is `Ã–`, not U+00C5).
#[test]
fn test_pdfdocencoding_bytes_that_are_valid_utf8_stay_pdfdocencoding() {
    assert_eq!(decode_text_string(b"CAF\xC9\x83"), "CAF\u{C9}\u{2026}");
    assert_eq!(decode_text_string(b"\xC3\x85"), "\u{C3}\u{2013}");
    assert_eq!(decode_text_string(b"Plain"), "Plain");
}
