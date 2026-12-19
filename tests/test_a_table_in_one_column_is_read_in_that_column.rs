//! A ruled table in one column of a two-column page is read in that column.
//!
//! The text surface inlines each detected table where the reading order
//! reaches it: before the first run whose top lies below the table's top.
//! That test measured height alone. On a datasheet's first page the right
//! column carries `Device Information` and its table while the left column's
//! `Features` list runs down past the table's top, so the first left-column
//! line below it pulled the whole table in — between `Features` and
//! `Applications`, pages away from its heading. ISO 32000-1:2008 §14.8.2.3
//! reads a multi-column page column by column; a table belongs to the column
//! it stands in, and only a run in that column can reach it.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const LEFT_X: f32 = 60.0;
const RIGHT_X: f32 = 322.0;
const MEASURE: f32 = 230.0;

fn line(x: f32, y: f32, text: &str) -> String {
    format!("BT /F1 9 Tf 1 0 0 1 {x:.2} {y:.2} Tm ({text}) Tj ET ")
}

/// A ruled table of three rows and two columns inside the right column.
fn right_column_table(top: f32) -> String {
    let xs = [RIGHT_X, RIGHT_X + 120.0, RIGHT_X + MEASURE];
    let row = 14.0;
    let mut s = String::from("0.5 w ");
    for x in xs {
        s += &format!("{x:.2} {:.2} m {x:.2} {top:.2} l S ", top - row * 3.0);
    }
    for r in 0..=3 {
        let y = top - row * r as f32;
        s += &format!("{:.2} {y:.2} m {:.2} {y:.2} l S ", xs[0], xs[2]);
    }
    let cells = [
        ["PART NUMBER", "PACKAGE"],
        ["LM324A", "D (SOIC)"],
        ["LM2902B", "PW (TSSOP)"],
    ];
    for (r, row_cells) in cells.iter().enumerate() {
        let y = top - row * (r as f32 + 1.0) + 4.0;
        for (c, t) in row_cells.iter().enumerate() {
            s += &format!("BT /F1 8 Tf 1 0 0 1 {:.2} {y:.2} Tm ({t}) Tj ET ", xs[c] + 4.0);
        }
    }
    s
}

fn page() -> Vec<u8> {
    let mut content = String::new();
    // Left column: a long features list, then Applications.
    for i in 0..30 {
        content +=
            &line(LEFT_X, 740.0 - i as f32 * 11.0, &format!("Feature item number {i} of the list"));
    }
    content += &line(LEFT_X, 740.0 - 30.0 * 11.0, "Applications begin here");
    // Right column: description prose, the heading, then the table.
    for i in 0..12 {
        content += &line(
            RIGHT_X,
            740.0 - i as f32 * 11.0,
            &format!("Description sentence {i} for the part"),
        );
    }
    content += &line(RIGHT_X, 740.0 - 13.0 * 11.0, "Device Information");
    content += &right_column_table(740.0 - 14.0 * 11.0);
    one_page(&content)
}

#[test]
fn test_the_table_follows_its_heading_in_its_own_column() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let at = |needle: &str| {
        text.find(needle)
            .unwrap_or_else(|| panic!("{needle:?} missing from {text:?}"))
    };
    let (table, heading) = (at("LM324A"), at("Device Information"));
    assert!(table > heading, "the table came before its own heading:\n{text}");
    let applications = at("Applications begin here");
    assert!(table > applications, "the table landed inside the other column:\n{text}");
}
