//! A document longer than the page budget of the document-wide statistics
//! reads an evenly spaced sample of its pages for them, and still finds a
//! running footer that stands on every page, on pages the sample did not read.
//! The budget bounds the cost of the first call; it must not change what a
//! plainly repeated footer does. (A guard: it holds with and without the
//! budget; the work bound itself is counted by the unit tests of the
//! document.)

mod common;

use common::build_pdf_with_page_extras;
use pdf_oxide::PdfDocument;

/// Twice the budget of 1024 pages, so that half the pages are not read for
/// the statistics.
const PAGES: usize = 2048;

fn footer(i: usize) -> String {
    format!("BT /F1 10 Tf 1 0 0 1 72 30 Tm (Annual report page {}) Tj ET\n", i + 1)
}

#[test]
fn test_a_footer_on_every_page_of_a_long_document_is_recognised_on_every_page() {
    let doc = PdfDocument::from_bytes(build_pdf_with_page_extras(PAGES, footer)).expect("opens");
    let footer_is_artifact = |p: usize| -> Option<bool> {
        let spans = doc.extract_spans(p).expect("spans");
        spans
            .iter()
            .find(|s| s.text.contains("Annual report"))
            .map(|s| s.artifact_type.is_some())
    };
    // Pages the sample read and pages it did not, the first included: a
    // footer that stands at its place on the first page is page furniture
    // there as on every other page.
    for p in [0usize, 1, 2, 3, 700, 1001, 1500, 2047] {
        assert_eq!(footer_is_artifact(p), Some(true), "the footer of page {p} is page furniture");
        let body = doc
            .extract_spans(p)
            .expect("spans")
            .into_iter()
            .find(|s| s.text.contains("Body text placeholder"))
            .expect("the body is there");
        assert!(body.artifact_type.is_none(), "page {p}: the body is not page furniture");
    }
}
