//! A ruled cell that spans rows is one cell of the row it starts in, with a
//! rowspan of the rows it covers; the rows it covers hold no cell in its
//! column.
//!
//! Page: a closed grid of three columns, a header row and three body rows.
//! The row rules between the body rows are drawn from the first divider
//! only, so the first column's three body cells are one cell, holding one
//! label set at the height of the middle body row. Expected from
//! `extract_tables`: the label is the first cell of the first body row with
//! `rowspan == 3`; the two body rows below it hold two cells each; and the
//! HTML writes `rowspan="3"`.
//!
//! ISO 32000-1:2008 §14.8.5.7, Table 349 (`RowSpan`: the number of rows in
//! the enclosing table that the cell spans), and §14.8.4.3.4 (table rows
//! hold their cells).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Dividers: group, item, count.
const XS: [f32; 4] = [72.0, 200.0, 320.0, 440.0];
/// Row lines, top first: header, three body rows.
const YS: [f32; 5] = [700.0, 678.0, 656.0, 634.0, 612.0];
const LABEL: &str = "Shared";
const BODY: [[&str; 2]; 3] = [["First", "4"], ["Second", "5"], ["Third", "6"]];

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    for y in [YS[0], YS[1], YS[4]] {
        c.push_str(&format!("{} {y} m {} {y} l S\n", XS[0], XS[3]));
    }
    for y in [YS[2], YS[3]] {
        c.push_str(&format!("{} {y} m {} {y} l S\n", XS[1], XS[3]));
    }
    for x in XS {
        c.push_str(&format!("{x} {} m {x} {} l S\n", YS[0], YS[4]));
    }
    for (i, h) in ["Group", "Item", "Count"].iter().enumerate() {
        c.push_str(&format!("BT /F1 9 Tf {} {} Td ({h}) Tj ET\n", XS[i] + 4.0, YS[0] - 15.0));
    }
    // The label sits in the middle of the cell, in the middle body row.
    c.push_str(&format!("BT /F1 9 Tf {} {} Td ({LABEL}) Tj ET\n", XS[0] + 4.0, YS[2] - 15.0));
    for (k, row) in BODY.iter().enumerate() {
        for (i, t) in row.iter().enumerate() {
            c.push_str(&format!(
                "BT /F1 9 Tf {} {} Td ({t}) Tj ET\n",
                XS[i + 1] + 4.0,
                YS[k + 1] - 15.0
            ));
        }
    }
    one_page(&c)
}

#[test]
fn test_the_spanning_cell_starts_the_first_row_it_covers_with_a_rowspan() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table: {tables:?}");
    let rows = &tables[0].rows;
    assert_eq!(rows.len(), 4, "a header and three body rows: {rows:?}");
    let first = &rows[1].cells[0];
    assert_eq!(first.text.trim(), LABEL, "the label starts the first body row: {rows:?}");
    assert_eq!(first.rowspan, 3, "the label spans the three body rows: {rows:?}");
}

#[test]
fn test_the_rows_the_spanning_cell_covers_hold_no_cell_in_its_column() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let tables = doc.extract_tables(0).unwrap();
    assert_eq!(tables.len(), 1, "one table: {tables:?}");
    let rows = &tables[0].rows;
    assert_eq!(rows.len(), 4, "a header and three body rows: {rows:?}");
    for (k, row) in rows[2..].iter().enumerate() {
        let texts: Vec<&str> = row.cells.iter().map(|c| c.text.trim()).collect();
        assert_eq!(texts, BODY[k + 1], "covered row {}: {rows:?}", k + 2);
    }
}

#[test]
fn test_the_html_writes_the_rowspan() {
    let doc = PdfDocument::from_bytes(page()).unwrap();
    let html = doc.to_html(0, &Default::default()).unwrap();
    assert!(html.contains("rowspan=\"3\""), "html: {html}");
    assert_eq!(html.matches(LABEL).count(), 1, "html: {html}");
}
