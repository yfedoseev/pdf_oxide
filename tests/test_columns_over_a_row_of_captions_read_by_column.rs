//! Two columns of text over a row of figure captions read column by column,
//! whatever script they are set in.
//!
//! Whether a page is columns or a table was decided by counting the
//! space-separated words of each block: a block of fewer than four was a
//! fragment, and when fragments outnumbered the rest the page was read
//! across. A caption in a script written without spaces is one such word,
//! however long, so three Chinese captions under two columns turned the
//! page into a table and its columns were read across, line by line. Words
//! are now counted by Unicode word segmentation where a script does not
//! space them.

mod common;

use common::scripts::{columns_over_captions, columns_read_whole, ALL_SCRIPTS};
use pdf_oxide::PdfDocument;

#[test]
fn test_columns_over_captions_read_by_column_in_every_script() {
    let mut failures = Vec::new();
    for script in ALL_SCRIPTS {
        let (pdf, columns) = columns_over_captions(script);
        let doc = PdfDocument::from_bytes(pdf).unwrap();
        let text = doc.extract_text(0).unwrap();
        if let Err(e) = columns_read_whole(&text, &columns) {
            failures.push(format!("{script:?}: {e}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
