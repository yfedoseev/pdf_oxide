//! A ruled table in the left column, under a running head whose rule crosses the
//! whole page, takes no column boundary from a figure in the right column: the head's
//! rule is not one of the table's row rules, and measured with it every upright
//! stroke on the page was in the rules' reach. Words and figures are invented.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"0 G\n\
    0.5 w 36.00 752.00 m 576.00 752.00 l S\n\
    0.74 w 51.60 739.10 m 298.30 739.10 l S\n\
    0.46 w 51.60 725.80 m 298.30 725.80 l S\n\
    0.74 w 51.60 695.90 m 298.30 695.90 l S\n\
    0.37 w 111.70 727.70 m 111.70 736.10 l S\n\
    0.37 w 111.70 714.60 m 111.70 722.90 l S\n\
    0.37 w 111.70 706.20 m 111.70 714.60 l S\n\
    0.37 w 111.70 697.90 m 111.70 706.20 l S\n\
    0.7 w 534.2 708.2 m 535.3 700.2 l S\n\
    0.7 w 522.7 702.3 m 523.2 693.9 l S\n\
    0.7 w 515.6 713.0 m 521.5 707.8 l S\n\
    0.7 w 524.4 697.5 m 531.6 692.2 l S\n\
    0 g\n\
    BT /F3 7.4 Tf 1 0 0 1 57.10 730.00 Tm (Benchmark) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 120.00 730.00 Tm (Alpha) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 160.00 730.00 Tm (Beta) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 205.00 730.00 Tm (Gamma) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 250.00 730.00 Tm (Delta) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 57.10 717.00 Tm (Task-One [6]) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 120.00 717.00 Tm (32.25) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 160.00 717.00 Tm (27.25) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 205.00 717.00 Tm (32.50) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 250.00 717.00 Tm (34.00) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 57.10 708.60 Tm (Task-Two [94]) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 120.00 708.60 Tm (32.13) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 160.00 708.60 Tm (29.86) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 205.00 708.60 Tm (26.80) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 250.00 708.60 Tm (46.46) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 57.10 700.20 Tm (Task-Three [205]) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 120.00 700.20 Tm (23.75) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 160.00 700.20 Tm (17.00) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 205.00 700.20 Tm (18.75) Tj ET\n\
    BT /F3 7.4 Tf 1 0 0 1 250.00 700.20 Tm (26.25) Tj ET\n\
    BT /F2 9.0 Tf 1 0 0 1 340.00 720.00 Tm (Input) Tj ET\n\
    BT /F2 9.0 Tf 1 0 0 1 345.00 708.00 Tm (Scene) Tj ET\n\
    BT /F2 9.0 Tf 1 0 0 1 430.00 720.00 Tm (Memory) Tj ET\n\
    BT /F2 9.0 Tf 1 0 0 1 500.00 682.00 Tm (Output) Tj ET\n";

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

fn open() -> PdfDocument {
    PdfDocument::from_bytes(document()).expect("open")
}

#[test]
fn test_a_table_under_a_page_wide_head_rule_takes_no_column_from_a_figure() {
    let tables = open().extract_tables(0).expect("tables");
    for t in &tables {
        let b = t.bbox.expect("bbox");
        assert!(b.x + b.width <= 305.0, "a table reaching into the figure: {tables:#?}");
    }
}

#[test]
fn test_a_table_under_a_page_wide_head_rule_keeps_the_figure_labels_out() {
    let doc = open();
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('|') && (l.contains("Memory") || l.contains("Scene"))),
        "{md}"
    );
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let in_cell = html
        .split("<td")
        .skip(1)
        .any(|c| c.split("</td>").next().unwrap_or("").contains("Memory"));
    assert!(!in_cell, "{html}");
}
