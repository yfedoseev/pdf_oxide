//! A line that ends in a space the page draws, followed by a line opening
//! with a drawn soft hyphen (U+00AD): the space ends the word, so the next
//! line's word is not joined to it. Joined, the word before the space and the
//! one after the marker were read as one (`loweredKeX2`). Invented text.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"q BT /F1 10 Tf 1 0 0 1 56.00 700.00 Tm (the quiet river bends past the old mill where morning light) Tj ET Q\n\
    q BT /F1 10 Tf 1 0 0 1 56.00 687.50 Tm (falls on the stones and small boats drift slowly toward the) Tj ET Q\n\
    q BT /F1 10 Tf 1 0 0 1 56.00 675.00 Tm (the stone river showed that lowered ) Tj ET Q\n\
    q BT /F1 10 Tf 1 0 0 1 56.00 662.50 Tm (\xadKeX) Tj ET Q\n\
    q BT /F1 7 Tf 1 0 0 1 80.00 660.50 Tm (2) Tj ET Q\n\
    q BT /F1 10 Tf 1 0 0 1 86.00 662.50 Tm ( was set beside the mill on the shore and) Tj ET Q\n\
    q BT /F1 10 Tf 1 0 0 1 56.00 650.00 Tm (the village wakes to another ordinary day of work and trade) Tj ET Q\n\
    q BT /F1 10 Tf 1 0 0 1 56.00 637.50 Tm (along the shore the quiet river bends past the old mill) Tj ET Q\n";

fn page() -> Vec<u8> {
    let mut buf = Vec::new();
    let mut off = vec![0usize; 11];
    buf.extend_from_slice(b"%PDF-1.4\n");
    obj(&mut buf, &mut off, 1, "<< /Type /Catalog /Pages 2 0 R >>");
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [ 9 0 R ] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        4,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        7,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        8,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>",
    );
    obj(&mut buf, &mut off, 9, "<< /Type /Page /Parent 2 0 R /MediaBox [ 0 0 595 842 ] /Contents 10 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R /F5 7 0 R /F6 8 0 R >> >> >>");
    stream(&mut buf, &mut off, 10, STREAM_10);
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_soft_hyphen_after_a_drawn_space_joins_no_word() {
    let text = PdfDocument::from_bytes(page())
        .expect("open")
        .extract_text(0)
        .expect("text");
    assert!(!text.contains("loweredKeX"), "the drawn space ends the word: {text}");
    assert!(text.contains("lowered"), "{text}");
}
