//! Each character records where the page draws it, so the order the page was
//! drawn in can be recovered from the top-to-bottom list `extract_chars`
//! returns.
//!
//! ISO 32000-1:2008 §9.4: text shows in the order the operators appear in the
//! content stream, which a table drawn column by column does not make the
//! reading order.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// An amount, then the label to its left, then a line above, drawn in that order.
fn page() -> Vec<u8> {
    let mut buf = b"%PDF-1.4\n".to_vec();
    let mut off = vec![0usize; 6];
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R >> >> >>",
    );
    stream(
        &mut buf,
        &mut off,
        4,
        b"BT /F1 10 Tf 300 700 Td (Amount) Tj ET \
          BT /F1 10 Tf 72 700 Td (Label) Tj ET \
          BT /F1 10 Tf 72 720 Td (Above) Tj ET",
    );
    obj(&mut buf, &mut off, 5, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    write_xref(&mut buf, &off);
    buf
}

fn text(chars: &[pdf_oxide::layout::TextChar]) -> String {
    chars.iter().map(|c| c.char).collect()
}

#[test]
fn test_the_default_order_is_top_to_bottom_and_sequence_restores_the_drawing_order() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let mut chars = doc.extract_chars(0).unwrap();
    assert_eq!(text(&chars), "AboveLabelAmount");
    chars.sort_by_key(|c| c.sequence);
    assert_eq!(text(&chars), "AmountLabelAbove");
}

#[test]
fn test_sequence_counts_from_zero_without_gaps() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let mut seq: Vec<usize> = doc
        .extract_chars(0)
        .unwrap()
        .iter()
        .map(|c| c.sequence)
        .collect();
    seq.sort_unstable();
    assert_eq!(seq, (0..seq.len()).collect::<Vec<_>>());
}
