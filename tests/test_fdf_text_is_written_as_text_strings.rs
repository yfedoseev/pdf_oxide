//! An FDF file writes field names and values as text strings.
//!
//! §7.9.2.2 applies to the FDF `/T` and `/V` strings as to a PDF's: they are
//! PDFDocEncoding or UTF-16BE with a byte-order mark. The FDF writer copied
//! every character into a literal string as its UTF-8 bytes, which a reader
//! decodes as PDFDocEncoding: `Grüße` came back as `GrÃ¼Ã\u{9f}e`.

use pdf_oxide::fdf::{FdfField, FdfValue, FdfWriter};
use pdf_oxide::object::encode_pdf_text_string;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect()
}

#[test]
fn test_non_ascii_names_and_values_are_text_strings() {
    let mut writer = FdfWriter::new();
    writer.add_field(FdfField::new("Straße", FdfValue::Text("Grüße 5€".to_string())));
    let bytes = writer.to_bytes().unwrap();
    let text = String::from_utf8_lossy(&bytes).into_owned();

    assert!(
        !bytes
            .windows("Grüße".len())
            .any(|w| w == "Grüße".as_bytes()),
        "the value was written as UTF-8 bytes:\n{text}"
    );
    for s in ["Straße", "Grüße 5€"] {
        let expected = format!("<{}>", hex(&encode_pdf_text_string(s)));
        assert!(text.contains(&expected), "{s} is not written as {expected}:\n{text}");
    }
}

#[test]
fn test_ascii_text_stays_a_literal_string() {
    let mut writer = FdfWriter::new();
    writer.add_field(FdfField::new("name", FdfValue::Text("plain (text)".to_string())));
    let text = String::from_utf8_lossy(&writer.to_bytes().unwrap()).into_owned();
    assert!(text.contains("/T (name)") && text.contains("(plain \\(text\\))"), "{text}");
}
