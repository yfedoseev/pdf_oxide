//! A section heading a producer lays out as a one-row table — the number in
//! one cell, the title in the next, both set larger and bold than the body —
//! reads as a heading line, not as a table, on every surface. A one-row table
//! of body-size cells is data and stays a table.
//!
//! A table is a two-dimensional arrangement of data (ISO 32000-1:2008
//! §14.8.4.3.3); one row of heading-sized cells arranges nothing.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

/// A tagged page: a one-row table of two cells (number, title) at `size`
/// in `font` (1 regular, 2 bold), then three body lines. MCID 0 and 1 are
/// the cells, 2.. the body.
fn page(number: &str, title: &str, size: f32, font: u8) -> Vec<u8> {
    let mut content = format!(
        "/TD <</MCID 0>> BDC BT /F{font} {size} Tf 1 0 0 1 54 700 Tm ({number}) Tj ET EMC\n\
         /TD <</MCID 1>> BDC BT /F{font} {size} Tf 1 0 0 1 100 700 Tm ({title}) Tj ET EMC\n"
    );
    let body = [
        "Every lantern is made of a glass, a wick, and a brass frame. These three parts must be set",
        "in place first to light the lamp at the end of the pier and keep it steady, and then the",
        "oil and the wick are chosen to suit the length of the night on the water.",
    ];
    for (k, line) in body.iter().enumerate() {
        content.push_str(&format!(
            "/P <</MCID {}>> BDC BT /F1 9 Tf 1 0 0 1 100 {} Tm ({line}) Tj ET EMC\n",
            2 + k,
            670 - 12 * k
        ));
    }
    let mut buf = Vec::new();
    let mut off = vec![0usize; 20];
    buf.extend_from_slice(b"%PDF-1.7\n");
    obj(
        &mut buf,
        &mut off,
        1,
        "<< /Type /Catalog /Pages 2 0 R /MarkInfo << /Marked true >> /StructTreeRoot 9 0 R >>",
    );
    obj(&mut buf, &mut off, 2, "<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    obj(
        &mut buf,
        &mut off,
        3,
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R \
         /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /StructParents 0 >>",
    );
    stream(&mut buf, &mut off, 4, content.as_bytes());
    obj(
        &mut buf,
        &mut off,
        5,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        6,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>",
    );
    obj(
        &mut buf,
        &mut off,
        9,
        "<< /Type /StructTreeRoot /K [10 0 R 14 0 R 15 0 R 16 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        10,
        "<< /Type /StructElem /S /Table /P 9 0 R /Pg 3 0 R /K [11 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        11,
        "<< /Type /StructElem /S /TR /P 10 0 R /Pg 3 0 R /K [12 0 R 13 0 R] >>",
    );
    obj(
        &mut buf,
        &mut off,
        12,
        "<< /Type /StructElem /S /TD /P 11 0 R /Pg 3 0 R /K 0 >>",
    );
    obj(
        &mut buf,
        &mut off,
        13,
        "<< /Type /StructElem /S /TD /P 11 0 R /Pg 3 0 R /K 1 >>",
    );
    for k in 0..3 {
        obj(
            &mut buf,
            &mut off,
            14 + k,
            &format!("<< /Type /StructElem /S /P /P 9 0 R /Pg 3 0 R /K {} >>", 2 + k),
        );
    }
    write_xref(&mut buf, &off[..17]);
    buf
}

fn read(pdf: Vec<u8>) -> (String, String) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let opts = Default::default();
    (doc.to_markdown(0, &opts).unwrap(), doc.to_html(0, &opts).unwrap())
}

#[test]
fn test_a_numbered_heading_set_in_a_one_row_table_reads_as_a_heading() {
    let (md, html) = read(page("6.1", "Network analyzer preparation", 13.0, 2));
    assert!(!md.contains("|---"), "no table in markdown: {md}");
    assert!(!html.contains("<table"), "no table in html: {html}");
    assert!(md.contains("6.1 Network analyzer preparation"), "{md}");
    assert!(html.contains("6.1 Network analyzer preparation"), "{html}");
}

#[test]
fn test_a_one_row_table_of_body_size_cells_stays_a_table() {
    let (md, html) = read(page("Luminous transmittance", "89 percent at 2 mm", 9.0, 1));
    assert!(md.contains("| Luminous transmittance | 89 percent at 2 mm |"), "{md}");
    assert!(html.contains("<table"), "{html}");
}
