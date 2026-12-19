//! Operators after a text object with no `ET` are read, and the text object is
//! reported.
//!
//! ISO 32000-1:2008 §9.4: a text object ends with `ET`, and path construction
//! is not allowed inside one, so content with a `BT` and no `ET` is malformed.
//! The path and image scanners skip a text object whole, and on a `BT` with no
//! `ET` they stopped: every path or image after it was dropped with no report.
//! They now read on past the `BT`, as the full parser does, and raise a
//! structured warning.

mod common;

use common::{obj, one_page, write_xref};
use pdf_oxide::extractors::warnings::WarningCategory;
use pdf_oxide::PdfDocument;

fn unended_text_reported(doc: &PdfDocument) -> bool {
    doc.structured_warnings()
        .iter()
        .any(|w| w.category == WarningCategory::SpecViolation && w.message.contains("with no ET"))
}

#[test]
fn test_a_line_after_a_text_object_with_no_end_is_extracted_and_reported() {
    let doc =
        PdfDocument::from_bytes(one_page("BT /F1 12 Tf 72 700 Td (Words) Tj\n10 10 m 90 90 l S\n"))
            .unwrap();
    let paths = doc.extract_paths(0).unwrap();
    assert!(
        paths
            .iter()
            .any(|p| p.bbox.x <= 10.5 && p.bbox.x + p.bbox.width >= 89.5),
        "the path operators after a text object with no ET were dropped: {paths:?}"
    );
    assert!(unended_text_reported(&doc), "the text object with no ET was not reported");
}

/// **The control.** A whole text object is skipped with no report.
#[test]
fn test_a_line_after_a_whole_text_object_is_not_reported() {
    let doc = PdfDocument::from_bytes(one_page(
        "BT /F1 12 Tf 72 700 Td (Words) Tj ET\n10 10 m 90 90 l S\n",
    ))
    .unwrap();
    assert!(!doc.extract_paths(0).unwrap().is_empty());
    assert!(!unended_text_reported(&doc));
}

#[test]
fn test_an_image_after_a_text_object_with_no_end_is_extracted() {
    let mut buf = b"%PDF-1.7\n".to_vec();
    let mut off = vec![0usize; 7];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] \
         /Resources << /Font << /F1 5 0 R >> /XObject << /Im0 6 0 R >> >> /Contents 4 0 R >>",
    );
    let content = b"BT /F1 12 Tf 20 150 Td (Words) Tj\nq 64 0 0 64 20 20 cm /Im0 Do Q\n";
    off[4] = buf.len();
    buf.extend_from_slice(format!("4 0 obj\n<< /Length {} >>\nstream\n", content.len()).as_bytes());
    buf.extend_from_slice(content);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    let pixels = [0x80u8; 64];
    off[6] = buf.len();
    buf.extend_from_slice(
        b"6 0 obj\n<< /Type /XObject /Subtype /Image /Width 8 /Height 8 \
          /ColorSpace /DeviceGray /BitsPerComponent 8 /Length 64 >>\nstream\n",
    );
    buf.extend_from_slice(&pixels);
    buf.extend_from_slice(b"\nendstream\nendobj\n");
    write_xref(&mut buf, &off);

    let doc = PdfDocument::from_bytes(buf).unwrap();
    let images = doc.extract_images(0).unwrap();
    assert_eq!(images.len(), 1, "the image after a text object with no ET was dropped");
    assert!(unended_text_reported(&doc));
}
