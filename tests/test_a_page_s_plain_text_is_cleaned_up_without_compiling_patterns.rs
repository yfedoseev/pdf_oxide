//! A page's plain text is cleaned up without compiling a pattern.
//!
//! The plain-text cleanup collapses runs of spaces inside a line and of blank
//! lines. Both were regular expressions compiled on first use, so every process
//! that read one page's text compiled two of them, and the compiling allocated
//! more than the cleanup itself on a small document. The work is counted, not
//! timed: the patterns compiled. The test runs alone in its own process, so a
//! pattern compiled for it is counted here.

#![cfg(feature = "test-support")]

mod common;

use pdf_oxide::work::Work;
use pdf_oxide::PdfDocument;

#[test]
fn test_extracting_a_page_s_text_compiles_no_cleanup_pattern() {
    let content = "BT /F1 12 Tf 72 700 Td (first   line) Tj 0 -40 Td (after a gap) Tj \
                   0 -200 Td (after a larger gap) Tj ET";
    let doc = PdfDocument::from_bytes(common::one_page(content)).expect("open");
    pdf_oxide::work::reset();
    let text = doc.extract_text(0).expect("text");
    assert!(text.contains("after a larger gap"), "the page is read: {text:?}");
    assert!(!text.contains("\n\n\n\n"), "blank lines are collapsed: {text:?}");
    assert_eq!(pdf_oxide::work::count(Work::PlainTextPatterns), 0, "patterns compiled");
}
