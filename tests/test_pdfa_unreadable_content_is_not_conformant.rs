//! Content a PDF/A check cannot read is a failure, not a pass.
//!
//! The font and colour checks skipped a page, resource or content stream they
//! could not load or decode (`Err(_) => continue`), so a document whose content
//! could not be read validated as conformant over content nobody inspected.
//! Each such place is now an error, and the document is not compliant.

use pdf_oxide::compliance::{validate_pdf_a, ErrorCode, PdfALevel};
use pdf_oxide::PdfDocument;

/// One page; object 4 is its content stream, object 5 (when `font_at_garbage`)
/// a font whose cross-reference entry points at bytes that are not an object.
fn document(content: &[u8], content_filter: &str, font_at_garbage: bool) -> Vec<u8> {
    let resources = if font_at_garbage {
        "/Resources << /Font << /F1 5 0 R >> >>"
    } else {
        "/Resources << >>"
    };
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    let mut push = |pdf: &mut Vec<u8>, body: &[u8]| {
        offsets.push(pdf.len());
        pdf.extend_from_slice(body);
    };
    push(&mut pdf, b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n");
    push(&mut pdf, b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n");
    push(
        &mut pdf,
        format!("3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R {resources} >>\nendobj\n").as_bytes(),
    );
    let mut stream =
        format!("4 0 obj\n<< /Length {} {content_filter} >>\nstream\n", content.len()).into_bytes();
    stream.extend_from_slice(content);
    stream.extend_from_slice(b"\nendstream\nendobj\n");
    push(&mut pdf, &stream);
    // Object 5's entry points here, at bytes that are no object at all.
    push(&mut pdf, b"%%%% not an object %%%%\n");
    let xref = pdf.len();
    pdf.extend_from_slice(b"xref\n0 6\n0000000000 65535 f \n");
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

fn unreadable(bytes: Vec<u8>) -> (bool, bool) {
    let doc = PdfDocument::from_bytes(bytes).unwrap();
    let r = validate_pdf_a(&doc, PdfALevel::A2b).unwrap();
    (
        r.errors
            .iter()
            .any(|e| e.code == ErrorCode::UnreadableContent),
        r.is_compliant,
    )
}

#[test]
fn test_a_content_stream_that_does_not_decode_is_an_error() {
    let (flagged, compliant) =
        unreadable(document(b"this is not zlib data at all", "/Filter /FlateDecode", false));
    assert!(flagged && !compliant);
}

#[test]
fn test_a_font_that_does_not_load_is_an_error() {
    let (flagged, compliant) = unreadable(document(b"BT ET", "", true));
    assert!(flagged && !compliant);
}

/// **The control.** Readable content raises no such error.
#[test]
fn test_readable_content_is_not_flagged() {
    let (flagged, _) = unreadable(document(b"0 0 m 10 10 l S", "", false));
    assert!(!flagged);
}
