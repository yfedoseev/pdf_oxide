//! PDF/UA validation checks the sequence of numbered headings.
//!
//! ISO 14289-1 §7.4.2 (Matterhorn Protocol checkpoints 14-002 and 14-003): a
//! document using numbered headings begins at H1 and does not skip a level on
//! the way down. The check was a stub that raised a warning on every tagged
//! document and never an error.

use pdf_oxide::compliance::{validate_pdf_ua, PdfUaLevel, UaErrorCode};
use pdf_oxide::PdfDocument;

/// A tagged one-page document whose structure tree holds `headings`, in order.
fn tagged(headings: &[&str]) -> Vec<u8> {
    let first = 6;
    let kids: String = (0..headings.len())
        .map(|i| format!("{} 0 R ", first + i))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /Lang (en) \
         /StructTreeRoot 5 0 R >>"
            .to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R \
         /StructParents 0 >>"
            .to_string(),
        "<< /Length 0 >>\nstream\n\nendstream".to_string(),
        format!("<< /Type /StructTreeRoot /K [{kids}] >>"),
    ];
    for (i, s) in headings.iter().enumerate() {
        objects.push(format!("<< /Type /StructElem /S /{s} /P 5 0 R /Pg 3 0 R /K {i} >>"));
    }
    let mut pdf = b"%PDF-1.7\n".to_vec();
    let mut offsets = Vec::new();
    for (i, body) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.extend_from_slice(format!("{} 0 obj\n{body}\nendobj\n", i + 1).as_bytes());
    }
    let xref = pdf.len();
    let n = objects.len() + 1;
    pdf.extend_from_slice(format!("xref\n0 {n}\n0000000000 65535 f \n").as_bytes());
    for off in &offsets {
        pdf.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
    }
    pdf.extend_from_slice(
        format!("trailer\n<< /Size {n} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").as_bytes(),
    );
    pdf
}

/// The heading-sequence errors, and whether the old stub warning appeared.
fn check(headings: &[&str]) -> (usize, bool) {
    let doc = PdfDocument::from_bytes(tagged(headings)).expect("open");
    let result = validate_pdf_ua(&doc, PdfUaLevel::Ua1).expect("validate");
    let skipped = result
        .errors
        .iter()
        .filter(|e| e.code == UaErrorCode::HeadingLevelSkipped)
        .count();
    let stub = result
        .warnings
        .iter()
        .any(|w| w.message.contains("requires full structure tree traversal"));
    (skipped, stub)
}

#[test]
fn test_a_skipped_heading_level_is_an_error() {
    assert_eq!(check(&["H1", "H3"]), (1, false));
}

#[test]
fn test_numbered_headings_that_do_not_begin_at_h1_are_an_error() {
    assert_eq!(check(&["H2", "H3"]), (1, false));
}

#[test]
fn test_a_proper_heading_sequence_passes() {
    assert_eq!(check(&["H1", "H2", "H3", "H2", "H1", "H2"]), (0, false));
}
