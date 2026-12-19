//! A ruled table's title row, spanning every column, reads in the order it is set
//! when it holds a lowered script: `(T` with its subscript, then the rest of the
//! line. The run that takes the script in reports the script's lowered box, and
//! ordered by a row band of that box it was read after the rest of the title.
//! Markdown and HTML read the cell as the table's own text does. Invented wording.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"0.80 0.90 0.95 rg 53.7 209.2 504.6 15.6 re f\n\
    0 g\n\
    53.5 134.4 0.4 90.1 re f\n\
    558.1 134.4 0.4 90.1 re f\n\
    206.6 133.9 0.4 75.6 re f\n\
    359.7 133.9 0.4 75.6 re f\n\
    416.4 133.9 0.4 75.6 re f\n\
    501.4 133.9 0.4 75.6 re f\n\
    53.5 224.55 505.0 0.45 re f\n\
    53.5 208.95 505.0 0.45 re f\n\
    53.5 196.45 505.0 0.45 re f\n\
    53.5 184.00 505.0 0.45 re f\n\
    53.5 171.45 505.0 0.45 re f\n\
    53.5 158.95 505.0 0.45 re f\n\
    53.5 146.50 505.0 0.45 re f\n\
    53.5 133.95 505.0 0.45 re f\n\
    BT /F2 10 Tf 1 0 0 1 61.00 213.10 Tm (BOOK SHELVES ) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 228.30 213.10 Tm (\\(T) Tj ET\n\
    BT /F1 7.5 Tf 1 0 0 1 236.60 211.30 Tm (op) Tj ET\n\
    BT /F1 10 Tf 1 0 0 1 251.50 213.10 Tm ( = 2 m, unless noted\\)) Tj ET\n\
    BT /F2 8 Tf 1 0 0 1 57.70 200.00 Tm (TITLE) Tj ET\n\
    BT /F2 8 Tf 1 0 0 1 210.80 200.00 Tm (NOTE) Tj ET\n\
    BT /F2 8 Tf 1 0 0 1 363.90 200.00 Tm (SHELF) Tj ET\n\
    BT /F2 8 Tf 1 0 0 1 420.60 200.00 Tm (COPIES) Tj ET\n\
    BT /F2 8 Tf 1 0 0 1 505.60 200.00 Tm (ROOM) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 57.70 187.50 Tm (River tales) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 363.90 187.50 Tm (A1) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 420.60 187.50 Tm (12) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 505.60 187.50 Tm (B) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 57.70 175.00 Tm (Harbour songs) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 363.90 175.00 Tm (A2) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 420.60 175.00 Tm (3 to 7) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 505.60 175.00 Tm (C) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 57.70 162.50 Tm (Mill records) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 363.90 162.50 Tm (B4) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 420.60 162.50 Tm (2 to 8) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 505.60 162.50 Tm (C) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 57.70 150.00 Tm (Shore maps) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 210.80 150.00 Tm (Kept in the case) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 363.90 150.00 Tm (C1) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 420.60 150.00 Tm (24) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 505.60 150.00 Tm (D) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 57.70 137.50 Tm (Tide tables) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 210.80 137.50 Tm (Two sets, one lent) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 363.90 137.50 Tm (C2) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 420.60 137.50 Tm (2) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 505.60 137.50 Tm (D) Tj ET\n";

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

/// The text of `s` with its tags and emphasis markers removed.
fn plain(s: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            '*' if !in_tag => {},
            _ if !in_tag => out.push(ch),
            _ => {},
        }
    }
    out
}

#[test]
fn test_a_title_row_with_a_lowered_script_reads_in_order() {
    let doc = open();
    let tables = doc.extract_tables(0).expect("tables");
    let title = "BOOK SHELVES (Top = 2 m, unless noted)";
    assert!(
        tables.iter().any(|t| t
            .rows
            .iter()
            .any(|r| r.cells.iter().any(|c| c.text.contains(title)))),
        "{tables:#?}"
    );
    let md = plain(
        &doc.to_markdown(0, &ConversionOptions::default())
            .expect("markdown"),
    );
    assert!(md.contains(title), "{md}");
}

#[test]
fn test_a_title_row_with_a_lowered_script_reads_in_order_in_html() {
    let html = open()
        .to_html(0, &ConversionOptions::default())
        .expect("html");
    let text = plain(&html);
    assert!(text.contains("BOOK SHELVES (Top = 2 m, unless noted)"), "{html}");
}
