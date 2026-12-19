//! A text string without a byte order mark is PDFDocEncoding.
//!
//! ISO 32000-1:2008 §7.9.2.2: a text string is encoded in UTF-16BE when its
//! first two bytes are FE FF, and in PDFDocEncoding otherwise (ISO 32000-2
//! adds UTF-8, marked by EF BB BF). Strings were decoded as UTF-8 whenever
//! their bytes happened to be valid UTF-8, so a PDFDocEncoding capital with
//! an accent followed by a PDFDocEncoding punctuation mark (`É…`, stored
//! `C9 83`) read as one unrelated character (`Ƀ`). The crate's own writer
//! stores Latin-1 text in PDFDocEncoding, so its titles did not round-trip.

use pdf_oxide::PdfDocument;

fn with_title(title: &[u8]) -> Vec<u8> {
    let mut info = b"<< /Title <".to_vec();
    info.extend(title.iter().flat_map(|b| format!("{b:02X}").into_bytes()));
    info.extend_from_slice(b"> >>");
    let objects: Vec<Vec<u8>> = vec![
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>".to_vec(),
        info,
    ];
    let mut out = b"%PDF-1.4\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(out.len());
        out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
        out.extend_from_slice(body);
        out.extend_from_slice(b"\nendobj\n");
    }
    let xref = out.len();
    let n = objects.len() + 1;
    out.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    out.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R /Info 4 0 R >>\nstartxref\n{xref}\n%%EOF\n")
            .as_bytes(),
    );
    out
}

fn title(raw: &[u8]) -> String {
    PdfDocument::from_bytes(with_title(raw))
        .unwrap()
        .document_info()
        .unwrap()
        .title
        .unwrap()
}

#[test]
fn test_pdfdoc_capital_and_ellipsis_are_not_read_as_utf8() {
    // PDFDocEncoding: C9 is É, 83 is the horizontal ellipsis (Table D.2).
    assert_eq!(title(b"CAF\xC9\x83"), "CAF\u{C9}\u{2026}");
}

#[test]
fn test_pdfdoc_accented_letter_and_dash_are_not_read_as_utf8() {
    // C3 is Ã, 85 is the en dash; together they are valid UTF-8 for U+00C5.
    assert_eq!(title(b"\xC3\x85"), "\u{C3}\u{2013}");
}

#[test]
fn test_utf16_with_its_byte_order_mark_is_utf16() {
    assert_eq!(title(b"\xFE\xFF\x00C\x00a\x00f\x00\xE9"), "Caf\u{E9}");
}

#[test]
fn test_utf8_with_its_byte_order_mark_is_utf8() {
    // ISO 32000-2 §7.9.2.2.1: UTF-8 text strings begin with EF BB BF.
    assert_eq!(title(b"\xEF\xBB\xBFCaf\xC3\xA9"), "Caf\u{E9}");
}

#[test]
fn test_plain_ascii_is_unchanged() {
    assert_eq!(title(b"Plain title"), "Plain title");
}
