//! A table on a right-to-left page reads each row from its first logical
//! cell, the rightmost, as its script does: label, then the figures right
//! to left, on every surface.

mod common;

use common::scripts::{rows_read_whole, table_of_short_cells, ALL_SCRIPTS};
use pdf_oxide::PdfDocument;

#[test]
fn test_a_right_to_left_table_reads_its_rows_from_the_right() {
    let mut failures = Vec::new();
    for script in ALL_SCRIPTS.into_iter().filter(|s| s.rtl()) {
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
