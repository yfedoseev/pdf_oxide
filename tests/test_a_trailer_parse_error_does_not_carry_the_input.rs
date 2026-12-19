//! A failed trailer parse reports where and why, not the rest of the file.
//!
//! The error was the `Debug` form of the parser's error, which carries the
//! unparsed input as a list of decimal bytes: a damaged file made an error
//! message about four times the size of whatever followed the failure.

use pdf_oxide::document::parse_trailer;
use std::io::Cursor;

#[test]
fn test_a_trailer_parse_error_is_short() {
    let mut file = b"trailer\n<< /Size 3 ] ".to_vec();
    file.extend(std::iter::repeat_n(b'\xcc', 100_000));
    let err = parse_trailer(&mut Cursor::new(file)).expect_err("not a dictionary");
    let message = err.to_string();
    assert!(message.len() < 1024, "error message is {} bytes", message.len());
    assert!(message.contains("trailer"), "{message}");
}
