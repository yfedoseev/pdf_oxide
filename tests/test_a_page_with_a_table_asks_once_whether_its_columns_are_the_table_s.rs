//! A page with a table asks once whether its columns are the table's.
//!
//! The text assembly decides whether a page is read in columns, and on a page
//! with a table it first asks whether the page's column signal is the
//! table's own (`multicol_signal_is_tabular`) and whether two column starts
//! stand outside the tables. Both were asked, with the same arguments, at
//! the gutter search and again at the single-column branch.
//!
//! The work is counted, not timed: the times the pair of tests is asked
//! at those two places.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::PdfDocument;

/// A page of two columns of short figures above a ruled table of four
/// columns: the gutter search finds no gutter between such columns, and the
/// single-column branch then asks again whether the columns are the table's.
fn page() -> Vec<u8> {
    let mut content = String::from("0.5 w\n");
    for l in 0..30 {
        content.push_str(&format!(
            "BT /F1 9 Tf 72 {} Td ({}.{}) Tj ET\n",
            740 - 12 * l,
            l,
            l * 7 % 10
        ));
        content.push_str(&format!(
            "BT /F1 9 Tf 330 {} Td ({}.{}) Tj ET\n",
            740 - 12 * l,
            l * 3,
            l % 10
        ));
    }
    for r in 0..8 {
        let y = 340.0 - 18.0 * r as f64;
        for c in 0..4 {
            let x = 72.0 + 110.0 * c as f64;
            content.push_str(&format!("{x} {} 110 18 re S\n", y - 18.0));
            content.push_str(&format!(
                "BT /F1 8 Tf {} {} Td (r{r}c{c}) Tj ET\n",
                x + 3.0,
                y - 13.0
            ));
        }
    }
    common::sized_page(&content, (612.0, 792.0), "", "", &[])
}

#[test]
fn test_a_page_with_a_table_tests_its_columns_against_the_table_once() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    let tests = pdf_oxide::work::count(pdf_oxide::work::Work::TableColumnTests);
    assert!(text.contains("r7c3"), "the table is read: {text:.300}");
    assert!(tests <= 1, "the page's columns were tested against its tables {tests} times");
}
