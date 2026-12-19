//! One malformed dictionary entry costs that entry, not the whole object.
//!
//! A producer wrote a page's resources as `/ProcSet[s ]  [ /PDF /Text ]` — a
//! bracketed junk token, then the real array where the next key belongs. The
//! parser gave up on the whole page object and read it as `null`, so the page
//! tree skipped it and every word on the page was lost. MuPDF and pypdf both
//! drop the broken entry and keep the page.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

fn document() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] \
         /Resources << /ProcSet[s ]  [ /PDF /Text /ImageB ] /Font << /F1 5 0 R >> >> \
         /Contents 4 0 R >>",
    );
    stream(&mut buf, &mut off, 4, b"BT /F1 12 Tf 20 150 Td (Kept despite the junk) Tj ET");
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_page_with_one_malformed_resource_entry_still_extracts() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    assert_eq!(doc.page_count().expect("page count"), 1);
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("Kept despite the junk"), "{text:?}");
}

#[test]
fn test_the_dropped_entry_is_reported() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let _ = doc.extract_text(0);
    let notes: Vec<String> = doc
        .take_structured_warnings()
        .into_iter()
        .map(|w| w.message)
        .collect();
    assert!(
        notes.iter().any(|m| m.contains("ProcSet")),
        "the malformed /ProcSet entry was dropped in silence: {notes:?}"
    );
}
