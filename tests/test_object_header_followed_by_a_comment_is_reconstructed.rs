//! An object whose header is followed by a comment is found when the
//! cross-reference table has to be rebuilt.
//!
//! ISO 32000-1:2008 §7.2.3: a comment "shall be treated as a single
//! white-space character", and may appear anywhere white space may. A
//! hand-written test file — pdfium's corpus is full of them — annotates
//! its objects as `5 0 obj      % Page object` and ships no usable xref, so
//! every object is found by scanning. The scanner validated a header by the
//! first byte after the white space that follows `obj`, and `%` is not how
//! an object begins, so the page object was rejected as a false positive
//! and the document reported `Page index 0 not found by scanning`.
//! Ten pdfium fixtures failed this way on 0.3.78 and this branch alike.

use pdf_oxide::PdfDocument;

/// A one-page document with no offsets in its xref. With `commented` the
/// page, resource and content objects carry a comment on their header
/// lines, as a hand-written fixture does.
fn hand_written(commented: bool) -> Vec<u8> {
    let header = |num: u32, note: &str| -> String {
        if commented {
            format!("{num} 0 obj\t\t\t\t\t% {note}\n")
        } else {
            format!("{num} 0 obj\n")
        }
    };
    let mut out = String::from("%PDF-1.7\n");
    out.push_str("1 0 obj\n<<\n  /Type /Catalog\n  /Pages 2 0 R\n>>\nendobj\n");
    out.push_str("2 0 obj\n<<\n  /Type /Pages\n  /Kids [5 0 R]\n  /Count 1\n>>\nendobj\n");
    out.push_str(&header(5, "Page object"));
    out.push_str(
        "<<\n  /Type /Page\n  /Parent 2 0 R\n  /Resources 10 0 R\n  /Contents 30 0 R\n  \
         /MediaBox [0 0 200 200]\n>>\nendobj\n",
    );
    out.push_str(&header(10, "Resource dictionary for page"));
    out.push_str("<< /Font << /F1 20 0 R >> >>\nendobj\n");
    out.push_str("20 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n");
    let content = "BT /F1 24 Tf 20 100 Td (Commented header) Tj ET\n";
    out.push_str(&header(30, "Page content"));
    out.push_str(&format!(
        "<< /Length {} >>\nstream\n{content}endstream\nendobj\n",
        content.len()
    ));
    out.push_str("xref\ntrailer\n<<\n  /Size 0\n  /Root 1 0 R\n>>\nstartxref\n%%EOF\n");
    out.into_bytes()
}

fn text(pdf: Vec<u8>) -> String {
    let doc = PdfDocument::from_bytes(pdf).expect("opens by reconstruction");
    assert_eq!(doc.page_count().expect("pages"), 1);
    doc.extract_text(0).expect("extracts")
}

#[test]
fn test_premise_the_plain_header_is_found() {
    assert!(text(hand_written(false)).contains("Commented header"));
}

#[test]
fn test_a_header_followed_by_a_comment_is_found() {
    assert!(text(hand_written(true)).contains("Commented header"));
}
