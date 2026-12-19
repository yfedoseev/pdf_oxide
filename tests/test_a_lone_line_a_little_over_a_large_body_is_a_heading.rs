//! A line set alone, a block of its own, in a regular face a little larger
//! than a large body (20 pt over 17 pt) is a heading, though it is under the
//! ratio a heading needs over a smaller body. Invented text.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"BT /F2 24 Tf 1 0 0 1 185.00 673.50 Tm (THE LONG WINTER) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 631.30 Tm (the quiet river bends past the old mill where) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 608.80 Tm (morning light falls on the stones and) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 569.40 Tm (small boats drift slowly toward the harbour while gulls) Tj ET\n\
    BT /F1 20 Tf 1 0 0 1 72.00 527.10 Tm (First Part) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 487.40 Tm (the village wakes to another ordinary day of) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 448.30 Tm (trade along the shore the quiet river bends past) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 425.80 Tm (shore the quiet river bends past the old mill) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 403.30 Tm (river bends past the old mill where morning light) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 380.80 Tm (the old mill where morning light falls on the) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 358.30 Tm (where morning light falls on the stones and small) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 335.80 Tm (falls on the stones and small boats drift slowly) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 313.30 Tm (stones and small boats drift slowly toward the harbour) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 290.80 Tm (boats drift slowly toward the harbour while gulls circle) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 268.30 Tm (toward the harbour while gulls circle over the water) Tj ET\n\
    BT /F1 17 Tf 1 0 0 1 72.00 245.80 Tm (while gulls circle over the water and the village) Tj ET\n";

fn document() -> Vec<u8> {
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
    obj(&mut buf, &mut off, 9, "<< /Type /Page /Parent 2 0 R /MediaBox [ 0 0 612 792 ] /Contents 10 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R /F5 7 0 R /F6 8 0 R >> >> >>");
    stream(&mut buf, &mut off, 10, STREAM_10);
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_lone_line_a_little_over_a_large_body_is_a_heading() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("First Part")),
        "the lone line is a heading: {md}"
    );
}
