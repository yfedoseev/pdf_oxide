//! A stamp word in the open space between two boxes of a ruled form's row, where the
//! rows above and below draw no box over that space either, stays out of the
//! table's cells. The words are invented.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"0.5 w\n\
    50 700 100 20 re S 150 700 150 20 re S 300 700 100 20 re S\n\
    50 680 100 20 re S 300 680 100 20 re S\n\
    50 660 100 20 re S 300 660 100 20 re S\n\
    50 640 100 20 re S 300 640 100 20 re S\n\
    BT /F2 9 Tf 1 0 0 1 55.00 706.00 Tm (Item) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 155.00 706.00 Tm (Remark) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 305.00 706.00 Tm (Value) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 55.00 686.00 Tm (Name) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 305.00 686.00 Tm (Boat) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 55.00 666.00 Tm (Port) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 305.00 666.00 Tm (Mast) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 55.00 646.00 Tm (Date) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 305.00 646.00 Tm (Keel) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 195.00 666.00 Tm (RECEIVED) Tj ET\n";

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
fn test_a_stamp_between_two_boxes_of_a_form_row_stays_out_of_the_table() {
    let doc = PdfDocument::from_bytes(document()).expect("open");
    let tables = doc.extract_tables(0).expect("tables");
    for t in &tables {
        for r in &t.rows {
            for c in &r.cells {
                assert!(!c.text.contains("RECEIVED"), "{tables:#?}");
            }
        }
    }
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('|') && l.contains("RECEIVED")),
        "{md}"
    );
    assert!(md.contains("RECEIVED"), "{md}");
}
