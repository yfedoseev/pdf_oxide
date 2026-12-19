//! A table of figures written in a script's own digits reads row by row,
//! as a table written in `0`–`9` does: Arabic-Indic, Devanagari and Thai
//! digits, and the numerals Chinese and Japanese write figures with, are
//! digits.

mod common;

use common::scripts::{rows_read_whole, table_of_short_cells, Script, ALL_SCRIPTS};
use pdf_oxide::PdfDocument;

/// The scripts written left to right; the order of a right-to-left table's
/// cells is a question of its own.
fn left_to_right() -> impl Iterator<Item = Script> {
    ALL_SCRIPTS.into_iter().filter(|s| !s.rtl())
}

#[test]
fn test_a_table_of_figures_reads_by_rows_in_every_script() {
    let mut failures = Vec::new();
    for script in left_to_right() {
        let (pdf, rows) = table_of_short_cells(script);
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let opts = Default::default();
        for (surface, out) in [
            ("text", doc.extract_text(0).unwrap()),
            ("markdown", doc.to_markdown(0, &opts).unwrap()),
            ("html", doc.to_html(0, &opts).unwrap()),
        ] {
            if let Err(e) = rows_read_whole(&out, &rows) {
                failures.push(format!("{script:?} {surface}: {e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
