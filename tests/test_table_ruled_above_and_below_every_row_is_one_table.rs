//! A table ruled above and below every row is read as one table.
//!
//! The horizontal-rule detector first tries a family of x-coherent rules as a
//! single table and keeps that reading when it holds the region's text and has
//! a row for each rule. But `n` rules bound `n - 1` bands: a table ruled above
//! its first row and below every row has one rule more than it has rows, so it
//! could never qualify, and a booktabs table — a rule above the header, one
//! under it, one under the last row — with a single body row was not found at
//! all (each band between two rules holds one row, and a one-row band is not a
//! table on its own). The bound is a row per band.

mod common;

use pdf_oxide::PdfDocument;

fn rule(y: f32) -> String {
    format!("72 {y} m 372 {y} l S\n")
}

fn row(y: f32, a: &str, b: &str) -> String {
    format!("BT /F1 10 Tf 1 0 0 1 80 {y} Tm ({a}) Tj 1 0 0 1 240 {y} Tm ({b}) Tj ET\n")
}

#[test]
fn test_booktabs_rules_around_a_header_and_one_row_make_a_table() {
    let mut c = String::from("1 w\n");
    c.push_str(&rule(712.0));
    c.push_str(&row(700.0, "Region", "Revenue"));
    c.push_str(&rule(694.0));
    c.push_str(&row(682.0, "North", "1200"));
    c.push_str(&rule(676.0));
    let doc = PdfDocument::from_bytes(common::one_page(&c)).expect("open");
    let tables = doc.extract_tables(0).expect("tables");
    assert_eq!(tables.len(), 1, "no table found");
    assert_eq!(tables[0].rows.len(), 2);
}

#[test]
fn test_rules_above_and_below_every_row_make_one_table() {
    let mut c = String::from("1 w\n");
    let rows = [
        ("Region", "Revenue"),
        ("North", "1200"),
        ("South", "950"),
        ("East", "780"),
    ];
    let mut y = 712.0;
    c.push_str(&rule(y));
    for (a, b) in rows {
        c.push_str(&row(y - 12.0, a, b));
        y -= 18.0;
        c.push_str(&rule(y));
    }
    let doc = PdfDocument::from_bytes(common::one_page(&c)).expect("open");
    let tables = doc.extract_tables(0).expect("tables");
    assert_eq!(tables.len(), 1, "{} tables", tables.len());
    assert_eq!(tables[0].rows.len(), 4);
}
