//! A bare `(` in a string, which needs a backslash there (ISO 32000-1:2008 §7.3.4.2), leaves
//! the string open. The object still ends at its keyword `endobj` (§7.3.10), and the next
//! begins after it: read on, it took in the objects after it up to a stray `)`, and was lost.

mod common;

use common::{build_pdf_from_objects, stream_body};
use pdf_oxide::PdfDocument;

/// A page whose label has one parenthesis too many; the content after it has the other.
fn with_an_open_string() -> Vec<u8> {
    let page = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 100] /Contents 4 0 R \
                 /Resources << /Font << /F1 5 0 R >> >> /Label (a(b) >>";
    let bodies: [(u32, Vec<u8>); 5] = [
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec()),
        (3, page.to_vec()),
        (4, stream_body("", b"BT /F1 12 Tf 20 50 Td (Read) Tj ET\n) Q\n")),
        (5, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec()),
    ];
    build_pdf_from_objects(&bodies.map(|(id, body)| (id, 0, body)))
}

fn text(pdf: Vec<u8>) -> String {
    let document = PdfDocument::from_bytes(pdf).expect("document");
    document.extract_text(0).expect("text")
}

#[test]
fn test_the_page_is_read_by_the_table_of_objects() {
    assert_eq!(text(with_an_open_string()), "Read");
}

#[test]
fn test_the_page_is_read_when_the_table_is_rebuilt() {
    let pdf = with_an_open_string();
    let table = pdf.windows(5).rposition(|w| w == b"xref\n").expect("xref");
    let table = pdf[..table]
        .windows(5)
        .rposition(|w| w == b"xref\n")
        .unwrap_or(table);
    let mut rebuilt = pdf[..table].to_vec();
    rebuilt.extend_from_slice(b"trailer\n<< /Size 6 /Root 1 0 R >>\n%%EOF\n");
    assert_eq!(text(rebuilt), "Read");
}
