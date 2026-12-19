//! A form's header row of column boxes, stroked side by side, is a table.
//!
//! A form sets the head of an empty table as one stroked box per column,
//! the boxes sharing their sides across the page, each holding the column's
//! number and a label of two lines. The boxes are as tall as three lines
//! of their text, and with their labels inside them they read like the
//! frames of a figure's plots: the header was dropped as figure labels and
//! its words were left scattered in the page's text. A figure's plot frames
//! stand apart, their labels between them; a table's column boxes share
//! their sides.
//! The page: five column boxes 42 pt tall in a row, the first three
//! numbered only, the last two numbered over a two-line label.
//! Expected: the column numbers are one row of a Markdown table.

mod common;

use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let mut c = String::from("0.5 w\n");
    for (x, w) in [
        (21.0, 27.0),
        (48.0, 327.0),
        (375.0, 72.0),
        (447.0, 72.0),
        (519.0, 72.0),
    ] {
        c.push_str(&format!("{x} 105 {w} 42 re S\n"));
    }
    for (x, n) in [
        (32.67, 1),
        (209.68, 2),
        (409.18, 3),
        (481.18, 4),
        (553.18, 5),
    ] {
        c.push_str(&format!("BT /F1 8 Tf {x} 137.8 Td ({n} ) Tj ET\n"));
    }
    for (x, first, second) in [
        (463.5, "Personal use", "\\(if any here\\)"),
        (535.13, "Business use", "\\(column 3 less"),
    ] {
        c.push_str(&format!("BT /F1 8 Tf {x} 128.8 Td ({first} ) Tj ET\n"));
        c.push_str(&format!("BT /F1 8 Tf {x} 119.8 Td ({second}) Tj ET\n"));
    }
    common::one_page(&c)
}

#[test]
fn test_a_form_header_of_column_boxes_side_by_side_is_a_table() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let md = doc
        .to_markdown(0, &ConversionOptions::default())
        .expect("markdown");
    assert!(
        md.lines().any(|l| l.replace(' ', "") == "|1|2|3|4|5|"),
        "the column numbers are not one table row: {md}"
    );
}
