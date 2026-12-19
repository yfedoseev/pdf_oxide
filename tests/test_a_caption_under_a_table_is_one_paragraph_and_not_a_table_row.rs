//! A caption set in the line under a table's last row is a caption: one
//! paragraph, written once, and not cells of the table's last row.
//!
//! Page (ruled): a two-column table of a header and four rows with a rule
//! under each, and under the last rule, 5 pt below it, in type of 4.7 pt, and centred across the
//! table, a caption line. Page (unruled): the same table with no rules.
//! Expected: the table's rows are its five rows, the caption is outside them,
//! and the caption's words appear once in the markdown and once in the text.
//!
//! ISO 32000-1:2008 §14.8.4.3.4 (a table is its rows of cells; a line set
//! beneath it and across its columns is a caption), §9.4.4 (runs are placed
//! where the page puts them).

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

const ROWS: [[&str; 2]; 5] = [
    ["Feature", "Setback"],
    ["Native growth protection easement", "20 feet or more"],
    ["Top of slopes over 20 percent", "50 feet or more"],
    ["Underground storage tanks", "10 to 100 feet"],
    [
        "Wellheads, basements, foundations",
        "Consult local guidelines",
    ],
];
const CAPTION: &str = "Setbacks (source: Example Infeasibility Criteria)";

fn page(ruled: bool) -> Vec<u8> {
    let mut c = String::new();
    for (k, row) in ROWS.iter().enumerate() {
        let y = 700.0 - 20.0 * k as f32;
        c.push_str(&format!("BT /F1 10 Tf 76 {} Td ({}) Tj ET\n", y - 14.0, row[0]));
        c.push_str(&format!("BT /F1 10 Tf 330 {} Td ({}) Tj ET\n", y - 14.0, row[1]));
        if ruled {
            c.push_str(&format!("0.5 w 72 {y} m 540 {y} l S\n"));
        }
    }
    if ruled {
        let bottom = 700.0 - 20.0 * ROWS.len() as f32;
        c.push_str(&format!("0.5 w 72 {bottom} m 540 {bottom} l S\n"));
        for x in [72.0, 320.0, 540.0] {
            c.push_str(&format!("{x} 700 m {x} {bottom} l S\n"));
        }
    }
    c.push_str(&format!(
        "BT /F1 4.7 Tf 190 {} Td ({CAPTION}) Tj ET\n",
        700.0 - 20.0 * ROWS.len() as f32 - 5.0
    ));
    one_page(&c)
}

fn check(ruled: bool) {
    let doc = PdfDocument::from_bytes(page(ruled)).unwrap();
    for t in doc.extract_tables(0).unwrap() {
        assert_eq!(t.rows.len(), ROWS.len(), "{t:?}");
        assert!(
            !t.rows
                .iter()
                .flat_map(|r| &r.cells)
                .any(|c| c.text.contains("source:")),
            "the caption is in a cell: {t:?}"
        );
    }
    let md = doc.to_markdown(0, &Default::default()).unwrap();
    assert_eq!(md.matches("Infeasibility").count(), 1, "{md}");
    assert!(
        !md.lines()
            .any(|l| l.starts_with('|') && l.contains("source:")),
        "the caption is in a table row: {md}"
    );
    let text = doc.extract_text(0).unwrap();
    assert_eq!(text.matches("Infeasibility").count(), 1, "{text}");
}

#[test]
fn test_a_caption_under_a_ruled_table_is_not_a_row_of_it() {
    check(true);
}

#[test]
fn test_a_caption_under_an_unruled_table_is_not_a_row_of_it() {
    check(false);
}
