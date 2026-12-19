//! CSS counters advance through the document.
//!
//! Generated content was evaluated against a fresh, empty counter state for
//! every element, so `counter(section)` read 0 before every heading and
//! `counter-reset`, `counter-increment` and `counter-set` had no effect. The
//! counters are now carried through the document in order, with the scoping of
//! CSS Lists 3 §4: a counter an element instantiates is seen by the element,
//! its descendants and its following siblings.

use pdf_oxide::api::Pdf;
use pdf_oxide::PdfDocument;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

fn text_of(html: &str, css: &str) -> String {
    let pdf = Pdf::from_html_css(html, css, DEJAVU.to_vec()).expect("convert");
    let doc = PdfDocument::from_bytes(pdf.into_bytes()).expect("re-open");
    doc.extract_text(0).expect("text")
}

#[test]
fn test_headings_are_numbered_in_order() {
    let text = text_of(
        "<body><h2>Alpha</h2><h2>Beta</h2><h2>Gamma</h2></body>",
        "body { counter-reset: section } \
         h2::before { counter-increment: section; content: \"Part \" counter(section) }",
    );
    for label in ["Part 1", "Part 2", "Part 3"] {
        assert!(text.contains(label), "{label} missing from {text:?}");
    }
    assert!(!text.contains("Part 0"), "a counter read 0: {text:?}");
}

#[test]
fn test_nested_lists_number_with_counters() {
    let text = text_of(
        "<ol><li>one</li><li>two<ol><li>inner</li></ol></li><li>three</li></ol>",
        "ol { counter-reset: item } li { counter-increment: item } \
         li::before { content: \"#\" counters(item, \".\") }",
    );
    for label in ["#1", "#2", "#2.1", "#3"] {
        assert!(text.contains(label), "{label} missing from {text:?}");
    }
}
