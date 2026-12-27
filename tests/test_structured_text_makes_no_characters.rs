//! A structured page is made of the page's runs of text: its characters are
//! not placed one by one only to be thrown away.

#![cfg(feature = "test-support")]

mod common;

use common::form_pages::form_of_pages;
use pdf_oxide::work::{self, Work};
use pdf_oxide::PdfDocument;

#[test]
fn test_a_structured_page_is_made_of_runs_alone() {
    let doc = PdfDocument::from_bytes(form_of_pages(1)).expect("open");

    work::reset();
    let page = doc.extract_structured(0).expect("structured");
    assert_eq!(work::count(Work::SpanCharsBuilt), 0);
    let texts: Vec<&str> = page
        .regions
        .iter()
        .map(|region| region.text.as_str())
        .collect();
    assert_eq!(texts, ["Page 0"]);

    let text = doc.extract_page_text(0).expect("text");
    assert_eq!((page.page_width, page.page_height), (text.page_width, text.page_height));
    let runs: String = text.spans.iter().map(|span| span.text.as_str()).collect();
    let chars: String = text.chars.iter().map(|c| c.char).collect();
    assert_eq!(chars, runs);
    assert_eq!(work::count(Work::SpanCharsBuilt), text.chars.len());
}
