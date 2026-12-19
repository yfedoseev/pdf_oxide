//! A callout drawn as a coloured title bar over a white body box of the same width
//! is no table: the body box stands alone in its row, so it is no cell of a grid.
//! The words are invented.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"0.2 0.3 0.7 rg 72 700 300 18 re f\n\
    1 1 1 rg 72 610 300 90 re f\n\
    1 g\n\
    BT /F2 11 Tf 1 0 0 1 80.00 705.00 Tm (Note on the harbour) Tj ET\n\
    0 g\n\
    BT /F1 10 Tf 1 0 0 1 80.00 685.00 Tm (The small boats drift slowly toward the harbour while the) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 80.00 671.00 Tm (gulls circle over the water and the village wakes to) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 80.00 657.00 Tm (another ordinary day of work and trade along the shore.) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 80.00 643.00 Tm (Morning light falls on the stones by the old mill.) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 72.00 580.00 Tm (The paragraph after the callout reads on as the page goes.) Tj ET\n";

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
fn test_a_callout_under_its_title_bar_is_no_table() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let tables = doc.extract_tables(0).expect("tables");
    assert!(tables.is_empty(), "{tables:#?}");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(!md.lines().any(|l| l.starts_with('|')), "{md}");
}
