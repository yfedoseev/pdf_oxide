//! The white cells of a line-item table, side by side under the dark cells of its
//! header row, bound their cells: the item's description wrapping to a second line
//! stays one cell of its row, and the totals set right-aligned under the table,
//! with no rules, stay out of it. Taken as unseen, the white cells left the row
//! open below and the table took the wrapped line and the totals as rows of its
//! own. The wording is invented.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

const STREAM_10: &[u8] = b"1 1 1 rg 0 0 595.4 841.7 re f\n\
    0.235 0.239 0.227 rg 45.6 335.7 25.7 24.0 re f\n\
    0.235 0.239 0.227 rg 71.3 335.7 298.8 24.0 re f\n\
    0.235 0.239 0.227 rg 370.1 335.7 56.7 24.0 re f\n\
    0.235 0.239 0.227 rg 426.8 335.7 56.6 24.0 re f\n\
    0.235 0.239 0.227 rg 483.4 335.7 77.2 24.0 re f\n\
    1 1 1 rg 45.6 296.5 25.7 39.2 re f\n\
    1 1 1 rg 71.3 296.5 298.8 39.2 re f\n\
    1 1 1 rg 370.1 296.5 56.7 39.2 re f\n\
    1 1 1 rg 426.8 296.5 56.6 39.2 re f\n\
    1 1 1 rg 483.4 296.5 77.2 39.2 re f\n\
    0.678 0.678 0.678 rg 45.6 296.2 25.7 0.7 re f\n\
    0.678 0.678 0.678 rg 71.3 296.2 298.8 0.7 re f\n\
    0.678 0.678 0.678 rg 370.1 296.2 56.7 0.7 re f\n\
    0.678 0.678 0.678 rg 426.8 296.2 56.6 0.7 re f\n\
    0.678 0.678 0.678 rg 483.4 296.2 77.2 0.7 re f\n\
    1 1 1 rg\n\
    BT /F1 9 Tf 1 0 0 1 57.50 344.20 Tm (#) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 86.30 344.20 Tm (Item and Notes) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 404.50 344.20 Tm (Qty) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 457.00 344.20 Tm (Rate) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 519.40 344.20 Tm (Amount) Tj ET\n\
    0 g\n\
    BT /F1 9 Tf 1 0 0 1 57.80 318.80 Tm (1) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 86.30 318.80 Tm (Three hours of rowing lessons on the lake \\(one hour = two laps) Tj ET\n\
    BT /F1 8 Tf 1 0 0 1 86.30 306.90 Tm (of the harbour\\)) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 391.10 318.80 Tm (531.00) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 458.10 318.80 Tm (1.00) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 525.00 318.80 Tm (531.00) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 429.00 278.60 Tm (Total) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 507.30 278.60 Tm (ABC574.01) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 388.80 251.60 Tm (Amount Paid) Tj ET\n\
    BT /F1 9 Tf 1 0 0 1 514.50 251.60 Tm (\\(-\\) 574.01) Tj ET\n\
    0.96 0.957 0.953 rg 303.1 211.6 156.3 30.0 re f 459.4 211.6 101.2 30.0 re f\n\
    0 g\n\
    BT /F2 9 Tf 1 0 0 1 396.10 223.10 Tm (Balance Due) Tj ET\n\
    BT /F2 9 Tf 1 0 0 1 517.60 223.10 Tm (ABC0.00) Tj ET\n";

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
    obj(&mut buf, &mut off, 9, "<< /Type /Page /Parent 2 0 R /MediaBox [ 0 0 595.4 841.7 ] /Contents 10 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R /F4 6 0 R /F5 7 0 R /F6 8 0 R >> >> >>");
    stream(&mut buf, &mut off, 10, STREAM_10);
    write_xref(&mut buf, &off);
    buf
}

fn open() -> PdfDocument {
    PdfDocument::from_bytes(document()).expect("open")
}

#[test]
fn test_white_cells_under_a_dark_header_row_keep_a_wrapped_cell_and_leave_the_totals_out() {
    let tables = open().extract_tables(0).expect("tables");
    let whole = "Three hours of rowing lessons on the lake (one hour = two laps of the harbour)";
    assert!(
        tables
            .iter()
            .flat_map(|t| t.rows.iter())
            .any(|r| r.cells.iter().any(|c| c
                .text
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                == whole)),
        "{tables:#?}"
    );
    for t in &tables {
        for r in &t.rows {
            for c in &r.cells {
                assert!(
                    !c.text.contains("Total") && !c.text.contains("Amount Paid"),
                    "{tables:#?}"
                );
            }
        }
    }
}

#[test]
fn test_white_cells_under_a_dark_header_row_leave_the_totals_out_in_markdown_and_html() {
    let doc = open();
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('|') && l.contains("Total")),
        "{md}"
    );
    let html = doc.to_html(0, &ConversionOptions::default()).expect("html");
    let in_cell = html
        .split("<td")
        .skip(1)
        .any(|c| c.split("</td>").next().unwrap_or("").contains("Total"));
    assert!(!in_cell, "{html}");
}
