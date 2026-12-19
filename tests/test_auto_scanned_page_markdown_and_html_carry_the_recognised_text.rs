//! A purely scanned page gives Markdown and HTML, not an empty string.
//!
//! `AutoExtractor::extract_text` recognised a scanned page, but
//! `extract_markdown` and `extract_html` only enriched pages that also had a
//! native layer; on a scan they converted the empty text layer and returned
//! nothing.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{line, scan_page, Placed, Scripted};
use pdf_oxide::extractors::auto::{AutoExtractor, PageKind};
use pdf_oxide::PdfDocument;
use std::sync::Arc;

/// A full-page scan: a large title line and two body lines, 2 samples a point.
fn scanned() -> (PdfDocument, AutoExtractor) {
    let bytes = scan_page("", &[Placed::upright(1224, 1584, 0.0, 0.0, 612.0, 792.0, 205)]);
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let engine = Scripted::new(vec![(
        205,
        vec![
            line("Annual Report", 200.0, 150.0, 1000.0, 270.0),
            line("Revenue grew in every region this year.", 200.0, 400.0, 1000.0, 440.0),
            line("Costs were flat against the previous year.", 200.0, 452.0, 1000.0, 492.0),
            line("Fees < 5 & rising", 200.0, 560.0, 700.0, 600.0),
        ],
    )]);
    (doc, AutoExtractor::new().with_ocr_engine(Arc::new(engine)))
}

#[test]
fn test_the_fixture_is_a_scanned_page() {
    let (doc, _) = scanned();
    assert_eq!(doc.classify_page(0).expect("classify").kind, PageKind::Scanned);
}

#[test]
fn test_markdown_of_a_scanned_page_carries_the_recognised_lines() {
    let (doc, ae) = scanned();
    let md = ae.extract_markdown(&doc, 0).expect("markdown");
    assert!(md.contains("Annual Report"), "{md:?}");
    assert!(md.contains("Revenue grew in every region this year."), "{md:?}");
    assert!(md.contains("Costs were flat against the previous year."), "{md:?}");
    // The title is set larger than the body: a heading, not body text.
    assert!(
        md.lines()
            .any(|l| l.starts_with('#') && l.contains("Annual Report")),
        "{md:?}"
    );
    // The title is not run into the body.
    assert!(!md.contains("Annual Report Revenue"), "{md:?}");
}

#[test]
fn test_html_of_a_scanned_page_carries_the_recognised_lines_escaped() {
    let (doc, ae) = scanned();
    let html = ae.extract_html(&doc, 0).expect("html");
    assert!(html.contains("Annual Report"), "{html:?}");
    assert!(html.contains("Revenue grew in every region this year."), "{html:?}");
    assert!(
        html.contains("Fees &lt; 5 &amp; rising"),
        "recognised text is escaped: {html:?}"
    );
    assert!(!html.contains("Fees < 5"), "{html:?}");
}

#[test]
fn test_markdown_and_text_of_a_scanned_page_agree_on_the_words() {
    let (doc, ae) = scanned();
    let text = ae.extract_text(&doc, 0).expect("text");
    let md = ae.extract_markdown(&doc, 0).expect("markdown");
    for word in text
        .split_whitespace()
        .filter(|w| w.chars().all(char::is_alphanumeric))
    {
        assert!(md.contains(word), "{word:?} missing from {md:?}");
    }
}
