//! A table shaded a row at a time, a box per cell, keeps the text of an unshaded
//! row's middle cell in that cell. The unshaded row draws nothing; its cells take
//! their corners from the rows above and below, and the shaded row above spans its
//! last two columns with one box, so the middle cell has no corner of its own. The
//! run there stands between two cells of its row: it is that row's cell, not text
//! left out and read after the table. Course codes and titles are invented.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"0.93 0.93 0.93 rg 54.0 607.9 66.0 22.0 re f\n\
    0.93 0.93 0.93 rg 120.0 607.9 146.2 22.0 re f\n\
    0.93 0.93 0.93 rg 266.2 607.9 23.6 22.0 re f\n\
    0.93 0.93 0.93 rg 54.0 595.9 66.0 12.0 re f\n\
    0.93 0.93 0.93 rg 120.0 595.9 169.8 12.0 re f\n\
    0.93 0.93 0.93 rg 54.0 571.9 66.0 12.0 re f\n\
    0.93 0.93 0.93 rg 120.0 571.9 146.2 12.0 re f\n\
    0.93 0.93 0.93 rg 266.2 571.9 23.6 12.0 re f\n\
    0.93 0.93 0.93 rg 54.0 547.9 66.0 12.0 re f\n\
    0.93 0.93 0.93 rg 120.0 547.9 146.2 12.0 re f\n\
    0.93 0.93 0.93 rg 266.2 547.9 23.6 12.0 re f\n\
    0 g\n\
    BT /F3 8 Tf 1 0 0 1 55.00 622.10 Tm (ABCD 242) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 121.00 622.10 Tm (Second Year Studies) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 284.80 622.10 Tm (4) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 121.00 612.10 Tm (\\(Advised\\)) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 65.00 600.10 Tm (or ABCD 222) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 121.00 600.10 Tm (Second Year Basics) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 55.00 588.10 Tm (ABCD 224) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 121.00 588.10 Tm (Third Studies) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 284.80 588.10 Tm (4) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 55.00 576.10 Tm (ABCD 301) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 121.00 576.10 Tm (Intro Theory) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 284.80 576.10 Tm (3) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 55.00 564.10 Tm (ABCD 343) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 121.00 564.10 Tm (Modern Studies) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 284.80 564.10 Tm (3) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 55.00 552.10 Tm (ABCD 345) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 121.00 552.10 Tm (Late Studies) Tj ET\n\
    BT /F3 8 Tf 1 0 0 1 284.80 552.10 Tm (2) Tj ET\n";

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
    obj(&mut buf, &mut off, 9, "<< /Type /Page /Parent 2 0 R /MediaBox [ 0 0 594 774 ] /Contents 10 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R /F5 7 0 R /F6 8 0 R >> >> >>");
    stream(&mut buf, &mut off, 10, STREAM_10);
    write_xref(&mut buf, &off);
    buf
}

fn open() -> PdfDocument {
    PdfDocument::from_bytes(document()).expect("open")
}

#[test]
fn test_an_unshaded_rows_middle_cell_keeps_its_text() {
    let tables = open().extract_tables(0).expect("tables");
    let row = tables
        .iter()
        .flat_map(|t| t.rows.iter())
        .find(|r| r.cells.iter().any(|c| c.text.trim() == "ABCD 224"))
        .expect("the unshaded row is a row of the table");
    let cells: Vec<&str> = row.cells.iter().map(|c| c.text.trim()).collect();
    assert_eq!(cells, vec!["ABCD 224", "Third Studies", "4"], "{tables:#?}");
}

#[test]
fn test_an_unshaded_rows_middle_cell_is_read_in_its_row_in_markdown_and_html() {
    let doc = open();
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(md.contains("| ABCD 224 | Third Studies | 4 |"), "{md}");
    assert_eq!(md.matches("Third Studies").count(), 1, "{md}");
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    assert!(html.contains("<td>Third Studies</td>"), "{html}");
    assert_eq!(html.matches("Third Studies").count(), 1, "{html}");
}
