//! A title set flush left over three lines at its own leading, its first
//! line broken by design after a colon, is one heading. Whether the next
//! line's first word would have fitted before the page's right edge says
//! nothing about where the designer broke it, and the title was split into
//! one heading per line. Invented text.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"BT /F1 9 Tf 1 0 0 1 36.00 725.00 Tm (Regional Office of Field Studies) Tj ET\n\
    BT /F2 26 Tf 1 0 0 1 37.00 640.00 Tm (Harbour Notes:) Tj ET\n\
    BT /F2 26 Tf 1 0 0 1 37.00 608.80 Tm (A Shared Shelf for Measured) Tj ET\n\
    BT /F2 26 Tf 1 0 0 1 37.00 577.60 Tm (Records and Samples) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 540.00 Tm (the quiet river bends past the old mill) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 540.00 Tm (quiet river bends past the old mill where) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 528.60 Tm (bends past the old mill where morning light) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 528.60 Tm (old mill where morning light falls on the) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 517.20 Tm (old mill where morning light falls on the) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 517.20 Tm (falls on the stones and small boats drift) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 505.80 Tm (morning light falls on the stones and small) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 505.80 Tm (small boats drift slowly toward the harbour while) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 494.40 Tm (on the stones and small boats drift slowly) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 494.40 Tm (the harbour while gulls circle over the water) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 483.00 Tm (and small boats drift slowly toward the harbour) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 483.00 Tm (over the water and the village wakes to) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 471.60 Tm (drift slowly toward the harbour while gulls circle) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 471.60 Tm (village wakes to another ordinary day of work) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 460.20 Tm (the harbour while gulls circle over the water) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 460.20 Tm (day of work and trade along the shore) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 448.80 Tm (gulls circle over the water and the village) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 448.80 Tm (along the shore the quiet river bends past) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 437.40 Tm (the water and the village wakes to another) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 437.40 Tm (river bends past the old mill where morning) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 426.00 Tm (the village wakes to another ordinary day of) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 426.00 Tm (mill where morning light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 414.60 Tm (to another ordinary day of work and trade) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 414.60 Tm (on the stones and small boats drift slowly) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 403.20 Tm (day of work and trade along the shore) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 403.20 Tm (boats drift slowly toward the harbour while gulls) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 391.80 Tm (and trade along the shore the quiet river) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 391.80 Tm (harbour while gulls circle over the water and) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 380.40 Tm (the shore the quiet river bends past the) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 380.40 Tm (the water and the village wakes to another) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 369.00 Tm (quiet river bends past the old mill where) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 369.00 Tm (wakes to another ordinary day of work and) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 357.60 Tm (past the old mill where morning light falls) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 357.60 Tm (of work and trade along the shore the) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 346.20 Tm (mill where morning light falls on the stones) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 346.20 Tm (the shore the quiet river bends past the) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 334.80 Tm (light falls on the stones and small boats) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 334.80 Tm (bends past the old mill where morning light) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 323.40 Tm (the stones and small boats drift slowly toward) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 323.40 Tm (where morning light falls on the stones and) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 312.00 Tm (small boats drift slowly toward the harbour while) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 312.00 Tm (the stones and small boats drift slowly toward) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 300.60 Tm (slowly toward the harbour while gulls circle over) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 300.60 Tm (drift slowly toward the harbour while gulls circle) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 289.20 Tm (harbour while gulls circle over the water and) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 289.20 Tm (while gulls circle over the water and the) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 277.80 Tm (circle over the water and the village wakes) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 277.80 Tm (water and the village wakes to another ordinary) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 266.40 Tm (water and the village wakes to another ordinary) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 266.40 Tm (to another ordinary day of work and trade) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 255.00 Tm (village wakes to another ordinary day of work) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 255.00 Tm (work and trade along the shore the quiet) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 243.60 Tm (another ordinary day of work and trade along) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 243.60 Tm (shore the quiet river bends past the old) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 232.20 Tm (of work and trade along the shore the) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 232.20 Tm (past the old mill where morning light falls) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 220.80 Tm (trade along the shore the quiet river bends) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 220.80 Tm (morning light falls on the stones and small) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 37.00 209.40 Tm (shore the quiet river bends past the old) Tj ET\n\
    BT /F1 9.5 Tf 1 0 0 1 310.00 209.40 Tm (stones and small boats drift slowly toward the) Tj ET\n";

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
    obj(&mut buf, &mut off, 9, "<< /Type /Page /Parent 2 0 R /MediaBox [ 0 0 612 792 ] /Contents 10 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R /F5 7 0 R /F6 8 0 R >> >> >>");
    stream(&mut buf, &mut off, 10, STREAM_10);
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_flush_left_title_wrapped_at_its_leading_is_one_heading() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    let headings: Vec<&str> = md
        .lines()
        .filter(|l| l.starts_with('#') && l.contains("Harbour"))
        .collect();
    assert_eq!(headings.len(), 1, "one heading: {md}");
    assert!(headings[0].contains("Records and Samples"), "the whole title: {md}");
}
