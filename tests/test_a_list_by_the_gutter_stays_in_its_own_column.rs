//! Two columns of prose on one baseline grid, and in the left column a short list of
//! figures set right-aligned against the gutter, on the same baselines as the right
//! column's lines. The figures are a column's own; they are not labels of the right
//! column's lines across the gutter, and the left column is read whole before the
//! right one. The words are invented.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"BT /F3 10 Tf 1 0 0 1 72.00 720.00 Tm (the quiet river bends past the old mill) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 708.00 Tm (bends past the old mill where morning light) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 696.00 Tm (old mill where morning light falls on the) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 684.00 Tm (morning light falls on the stones and small) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 672.00 Tm (on the stones and small boats drift slowly) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 660.00 Tm (and small boats drift slowly toward the harbour) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 648.00 Tm (drift slowly toward the harbour while gulls circle) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 636.00 Tm (the harbour while gulls circle over the water) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 624.00 Tm (gulls circle over the water and the village) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 612.00 Tm (the water and the village wakes to another) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 600.00 Tm (the village wakes to another ordinary day of) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 588.00 Tm (to another ordinary day of work and trade) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 576.00 Tm (day of work and trade along the shore) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 564.00 Tm (and trade along the shore the quiet river) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 720.00 Tm (quiet river bends past the old mill where) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 708.00 Tm (old mill where morning light falls on the) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 696.00 Tm (falls on the stones and small boats drift) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 684.00 Tm (small boats drift slowly toward the harbour while) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 672.00 Tm (the harbour while gulls circle over the water) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 660.00 Tm (over the water and the village wakes to) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 648.00 Tm (village wakes to another ordinary day of work) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 636.00 Tm (day of work and trade along the shore) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 624.00 Tm (along the shore the quiet river bends past) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 612.00 Tm (river bends past the old mill where morning) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 600.00 Tm (mill where morning light falls on the stones) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 588.00 Tm (on the stones and small boats drift slowly) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 576.00 Tm (boats drift slowly toward the harbour while gulls) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 564.00 Tm (harbour while gulls circle over the water and) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 552.00 Tm (the water and the village wakes to another) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 540.00 Tm (wakes to another ordinary day of work and) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 528.00 Tm (of work and trade along the shore the) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 516.00 Tm (the shore the quiet river bends past the) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 504.00 Tm (bends past the old mill where morning light) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 492.00 Tm (where morning light falls on the stones and) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 480.00 Tm (the stones and small boats drift slowly toward) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 468.00 Tm (drift slowly toward the harbour while gulls circle) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 456.00 Tm (while gulls circle over the water and the) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 444.00 Tm (water and the village wakes to another ordinary) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 432.00 Tm (to another ordinary day of work and trade) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 420.00 Tm (work and trade along the shore the quiet) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 408.00 Tm (shore the quiet river bends past the old) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 396.00 Tm (past the old mill where morning light falls) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 384.00 Tm (morning light falls on the stones and small) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 314.00 372.00 Tm (stones and small boats drift slowly toward the) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 528.00 Tm (Item 1) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 272.00 528.00 Tm (10.0) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 516.00 Tm (Item 2) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 272.00 516.00 Tm (11.3) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 504.00 Tm (Item 3) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 272.00 504.00 Tm (12.6) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 492.00 Tm (Item 4) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 272.00 492.00 Tm (13.9) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 480.00 Tm (Item 5) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 272.00 480.00 Tm (14.2) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 468.00 Tm (Item 6) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 272.00 468.00 Tm (15.5) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 456.00 Tm (Item 7) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 272.00 456.00 Tm (16.8) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 72.00 444.00 Tm (Item 8) Tj ET\n\
    BT /F3 10 Tf 1 0 0 1 272.00 444.00 Tm (17.1) Tj ET\n";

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
fn test_a_list_by_the_gutter_stays_in_its_own_column() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let last_figure = text.find("17.1").expect("the list's last figure");
    let right = text
        .find("quiet river bends past the old mill where")
        .expect("the right column");
    assert!(last_figure < right, "{text}");
    for f in ["10.0", "13.9", "17.1"] {
        assert!(
            !text.lines().any(|l| l.contains(f) && l.contains("harbour")),
            "{f} spliced into a line of the right column:\n{text}"
        );
    }
}
