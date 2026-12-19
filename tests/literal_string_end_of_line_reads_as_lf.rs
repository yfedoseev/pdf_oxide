//! An end-of-line inside a literal string reads as a single line feed.
//!
//! ISO 32000-1:2008 §7.3.4.2: "An end-of-line marker appearing within a
//! literal string without a preceding REVERSE SOLIDUS shall be treated as a
//! byte value of (0Ah), irrespective of whether the end-of-line marker was a
//! CARRIAGE RETURN (0Dh), a LINE FEED (0Ah), or both." The escapes `\r` and
//! `\n` stand for their own bytes, and a REVERSE SOLIDUS before an
//! end-of-line continues the string onto the next line.

use pdf_oxide::PdfDocument;

/// A one-page file whose `/Info /Title` is the literal string `title` (raw
/// bytes, between the parentheses).
fn with_title(title: &[u8]) -> Vec<u8> {
    let mut info = b"<< /Title (".to_vec();
    info.extend_from_slice(title);
    info.extend_from_slice(b") >>");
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
fn test_cr_lf_inside_a_literal_string_reads_as_lf() {
    assert_eq!(title(b"first\r\nsecond"), "first\nsecond");
}

#[test]
fn test_lone_cr_inside_a_literal_string_reads_as_lf() {
    assert_eq!(title(b"first\rsecond"), "first\nsecond");
}

#[test]
fn test_lf_inside_a_literal_string_stays_lf() {
    assert_eq!(title(b"first\nsecond"), "first\nsecond");
}

#[test]
fn test_escaped_cr_keeps_its_own_byte() {
    // `\r` is the escape for CARRIAGE RETURN itself, not an end-of-line.
    assert_eq!(title(b"first\\rsecond"), "first\rsecond");
}

#[test]
fn test_escaped_end_of_line_continues_the_string() {
    assert_eq!(title(b"first\\\r\nsecond"), "firstsecond");
    assert_eq!(title(b"first\\\rsecond"), "firstsecond");
}
