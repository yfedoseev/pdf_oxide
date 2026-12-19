//! The document analyzer and the page statistics agree on a page's body size.
//!
//! `DocumentProperties` took the median of every glyph's size and
//! `PageFontStats` the size most characters are set in. On a page whose text
//! is spread over three sizes the two disagree: the median falls on the middle
//! size, though more of the page is set in the smallest. The analyzer's body
//! size, glyph width and leading now come from the page statistics' one pass.
//!
//! The page: four 40-character lines at 10 pt, three at 12 pt, three at
//! 14 pt. The most characters are at 10 pt; the median glyph is 12 pt.
//! Expected: both report 10 pt.

mod common;

use pdf_oxide::geometry::Rect;
use pdf_oxide::layout::DocumentProperties;
use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    let line = "Amber basalt cobalt dune ember fjord gale";
    let mut c = String::new();
    let mut y = 720.0;
    for (size, n) in [(10.0, 4), (12.0, 3), (14.0, 3)] {
        for _ in 0..n {
            c.push_str(&format!("BT /F1 {size} Tf 72 {y} Td ({line}) Tj ET\n"));
            y -= 24.0;
        }
    }
    common::one_page(&c)
}

#[test]
fn test_the_document_analyzer_and_the_page_statistics_agree_on_the_body_size() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let stats = doc.page_font_stats(0).expect("stats");
    let chars = doc.extract_chars(0).expect("chars");
    let props =
        DocumentProperties::analyze(&chars, Rect::new(0.0, 0.0, 612.0, 792.0)).expect("analyze");
    assert_eq!(stats.dominant_em, 10.0);
    assert_eq!(props.median_font_size, stats.dominant_em, "the analyzer's body size");
}
