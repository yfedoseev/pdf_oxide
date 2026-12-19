//! A tagged one-row table whose cells are bold and a point above the body —
//! a totals row — stays a table in markdown and HTML.
//!
//! Page: a tagged page. A `/Table` of one `/TR` with two `/TD` cells,
//! `Total` and `1,250.00`, in Helvetica-Bold 10 pt; three body lines in
//! Helvetica 9 pt under it, each a `/P`.
//!
//! Expected: markdown writes the row as a table (`| Total | 1,250.00 |`) and
//! HTML writes a `<table>`; neither makes `Total` a heading. The structure
//! tree declares the table (ISO 32000-1:2008 §14.8.4.3.3, Table 337); weight
//! and a one-point size step are how a totals row is set, not evidence of a
//! heading. A section number and title laid out as a one-row table is a
//! different shape: its cells read as one numbered title line.

mod common;

use common::{obj, stream, write_xref};
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut content = String::from(
        "/TD <</MCID 0>> BDC BT /F2 10 Tf 1 0 0 1 100 700 Tm (Total) Tj ET EMC\n\
         /TD <</MCID 1>> BDC BT /F2 10 Tf 1 0 0 1 300 700 Tm (1,250.00) Tj ET EMC\n",
    );
    let body = [
        "Every amount above is the sum of the rows on the previous pages of this statement,",
        "rounded to the nearest cent, and the total is carried forward to the next period",
        "unless the account is closed before the period ends.",
    ];
    for (k, line) in body.iter().enumerate() {
        content.push_str(&format!(
            "/P <</MCID {}>> BDC BT /F1 9 Tf 1 0 0 1 100 {} Tm ({line}) Tj ET EMC\n",
            2 + k,
            670 - 12 * k
        ));
    }
    let mut buf = Vec::new();
    let mut off = vec![0usize; 17];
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
    // Objects 7 and 8 are free.
    obj(&mut buf, &mut off, 7, "null");
    obj(&mut buf, &mut off, 8, "null");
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
    write_xref(&mut buf, &off);
    buf
}

#[test]
fn test_a_tagged_one_row_table_of_bold_values_stays_a_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let opts = Default::default();
    let md = doc.to_markdown(0, &opts).expect("markdown");
    let html = doc.to_html(0, &opts).expect("html");

    let row = md
        .lines()
        .find(|l| l.contains("Total"))
        .unwrap_or_else(|| panic!("the row is missing:\n{md}"));
    assert!(
        row.trim_start().starts_with('|') && row.contains("1,250.00"),
        "the tagged totals row is no longer a table row: {row:?}\n{md}"
    );
    assert!(
        !md.lines()
            .any(|l| l.starts_with('#') && l.contains("Total")),
        "a totals row became a heading:\n{md}"
    );
    assert!(html.contains("<table"), "the tagged table is a <table>:\n{html}");
    assert!(
        !html
            .lines()
            .any(|l| l.starts_with("<h") && l.contains("Total")),
        "a totals row became a heading:\n{html}"
    );
}
