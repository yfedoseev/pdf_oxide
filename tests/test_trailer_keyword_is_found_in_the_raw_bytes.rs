//! The trailer keyword is located in the file's bytes, not in a lossy UTF-8
//! copy of them.
//!
//! `parse_trailer` searched `String::from_utf8_lossy(&buffer)` and sliced the
//! raw buffer with the offset it found. Each invalid UTF-8 byte before the
//! keyword is three bytes (U+FFFD) in the lossy copy, so the offset pointed
//! past the real keyword and the dictionary was read from the wrong place.

use pdf_oxide::document::parse_trailer;
use std::io::Cursor;

#[test]
fn test_trailer_after_binary_bytes_is_read_from_its_keyword() {
    let mut file = vec![0xFF, 0xFE, 0xFD, 0xFC, b'\n'];
    file.extend_from_slice(b"trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n");
    let trailer = parse_trailer(&mut Cursor::new(file)).expect("trailer parses");
    let dict = trailer.as_dict().expect("a dictionary");
    assert_eq!(dict.get("Size").and_then(|v| v.as_integer()), Some(3));
    assert!(dict.get("Root").is_some());
}
