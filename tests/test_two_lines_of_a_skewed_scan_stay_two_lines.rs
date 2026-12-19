//! Two lines of a skewed scan stay two lines.
//!
//! On a skewed page each line climbs as it runs right, so the row assigner
//! chains a line's runs through their nearest neighbours — and the far end of
//! one line comes within reach of the start of the next. What keeps the two
//! apart is that their runs sit one above the other across the same span of
//! the page: two runs cannot share a line and share its space. A change that
//! relaxes that rule for vertically disjoint runs — to keep a fraction's
//! numerator over its denominator on one row — has to leave this intact, or
//! the two lines read word by word into each other.

mod common;

use common::one_page;
use pdf_oxide::PdfDocument;

/// Two lines of eight words, each word 2 pt higher than the one before, the
/// second line 13 pt above the first.
fn page() -> Vec<u8> {
    one_page(
        "BT /F1 10 Tf 1 0 0 1 90 600 Tm (The) Tj ET \
         BT /F1 10 Tf 1 0 0 1 90 613 Tm (and) Tj ET \
         BT /F1 10 Tf 1 0 0 1 142 602 Tm (first) Tj ET \
         BT /F1 10 Tf 1 0 0 1 142 615 Tm (second) Tj ET \
         BT /F1 10 Tf 1 0 0 1 194 604 Tm (line) Tj ET \
         BT /F1 10 Tf 1 0 0 1 194 617 Tm (row) Tj ET \
         BT /F1 10 Tf 1 0 0 1 246 606 Tm (climbs) Tj ET \
         BT /F1 10 Tf 1 0 0 1 246 619 Tm (rises) Tj ET \
         BT /F1 10 Tf 1 0 0 1 298 608 Tm (to) Tj ET \
         BT /F1 10 Tf 1 0 0 1 298 621 Tm (just) Tj ET \
         BT /F1 10 Tf 1 0 0 1 350 610 Tm (the) Tj ET \
         BT /F1 10 Tf 1 0 0 1 350 623 Tm (like) Tj ET \
         BT /F1 10 Tf 1 0 0 1 402 612 Tm (right) Tj ET \
         BT /F1 10 Tf 1 0 0 1 402 625 Tm (it) Tj ET \
         BT /F1 10 Tf 1 0 0 1 454 614 Tm (edge) Tj ET \
         BT /F1 10 Tf 1 0 0 1 454 627 Tm (does) Tj ET",
    )
}

#[test]
fn test_two_lines_of_a_skewed_scan_stay_two_lines() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let text = doc.extract_text(0).expect("text");
    let words = text.split_whitespace().collect::<Vec<_>>().join(" ");
    assert!(
        words.contains("first line climbs to the right edge")
            && words.contains("second row rises just like it does"),
        "the two lines were read into each other: {text:?}"
    );
}
