//! A number written in digit groups after a line-end hyphen is kept.
//!
//! The text surface rejoins a word hyphenated at a line break, and steps over
//! a list of citation numbers glued to the hyphen (`ab-12,13` / `cd`). A
//! quantity written in groups of three digits has the same characters, and
//! it was stepped over too: the number was deleted from the text and the
//! word before it was glued to the first word of the next line.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

fn line(y: f32, text: &str) -> String {
    format!("BT /F1 10 Tf 1 0 0 1 72 {y:.2} Tm ({text}) Tj ET ")
}

fn page() -> Vec<u8> {
    let mut content = line(700.0, "the limit for each holder is set at-1,000,000");
    content += &line(688.0, "units, counted over the whole of a year");
    one_page(&content)
}

#[test]
fn test_the_number_stays_in_the_text() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("1,000,000"), "the number was deleted: {text:?}");
    assert!(!text.contains("atunits"), "two words were glued over the number: {text:?}");
}
