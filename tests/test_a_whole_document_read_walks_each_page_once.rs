//! A whole-document read walks each page's content once.
//!
//! On a document long enough for the running-artifact pass to read its pages
//! on threads, the pass read every page and let it go, and the read then
//! walked each page again: twice the walks for the same text. When every
//! page is asked for, the pages the pass reads are the pages the read is
//! served, within the pass's memory bound.
#![cfg(feature = "test-support")]

mod common;

use common::text_pages::{line, text_pdf, Line};
use pdf_oxide::PdfDocument;

/// Pages enough for the pass to read on two threads (128 pages a thread).
const PAGES: usize = 262;

fn book() -> Vec<u8> {
    let pages: Vec<Vec<Line>> = (0..PAGES)
        .map(|page| {
            vec![
                line(72.0, 760.0, 9.0, "Running head of the volume"),
                line(72.0, 600.0, 11.0, &format!("Body text of page {page} with several words")),
                line(300.0, 40.0, 9.0, &format!("{}", page + 1)),
            ]
        })
        .collect();
    text_pdf(&pages, &[])
}

#[test]
fn test_a_whole_document_read_walks_each_page_once() {
    let doc = PdfDocument::from_bytes(book()).expect("open");
    let text = doc.extract_all_text().expect("text");
    assert!(text.contains("Body text of page 200 with several words"));
    assert_eq!(doc.content_interpretation_count(), PAGES, "each page is walked once");
    // The same text as the pages read one by one, last to first.
    let alone = PdfDocument::from_bytes(book()).expect("open");
    let mut pages: Vec<String> = (0..PAGES)
        .rev()
        .map(|p| alone.extract_text(p).expect("text"))
        .collect();
    pages.reverse();
    assert_eq!(text.split('\x0c').collect::<Vec<_>>(), pages);
}
