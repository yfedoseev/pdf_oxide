//! One large heading on a page of thousands of one-glyph text objects does
//! not make the page slower to read.
//!
//! The superscript pass looks for each run's base among the runs a little
//! below it; how far below was set by the page's largest font, so a single
//! large heading widened every run's search to many lines of small type, and
//! a page drawn one glyph per `BT … ET` paid that for every glyph.

mod common;

use pdf_oxide::PdfDocument;

/// A page of one-glyph text objects at 6 pt on a 9 × 7 pt grid, a word space apart, and, when
/// `heading`, one 200 pt run above them.
fn page(heading: bool) -> Vec<u8> {
    let mut content = String::new();
    if heading {
        content.push_str("BT /F1 200 Tf 1 0 0 1 20 700 Tm (Head) Tj ET\n");
    }
    for row in 0..95 {
        for col in 0..60 {
            let (x, y) = (20 + 9 * col, 30 + 7 * row);
            let c = (b'a' + ((row * 7 + col) % 26) as u8) as char;
            content.push_str(&format!("BT /F1 6 Tf 1 0 0 1 {x} {y} Tm ({c}) Tj ET\n"));
        }
    }
    common::one_page(&content)
}

fn spans_time(pdf: Vec<u8>) -> (std::time::Duration, usize) {
    let doc = PdfDocument::from_bytes(pdf).unwrap();
    let start = common::cost::thread_cpu();
    let spans = doc.extract_spans(0).unwrap();
    (common::cost::thread_cpu().saturating_sub(start), spans.len())
}

#[test]
fn test_a_large_heading_costs_a_page_of_one_glyph_objects_little_more() {
    let (plain, plain_spans) = spans_time(page(false));
    let (headed, headed_spans) = spans_time(page(true));
    eprintln!(
        "without heading: {plain:?} ({plain_spans} spans); with: {headed:?} ({headed_spans} spans)"
    );
    assert!(plain_spans > 1000 && headed_spans > plain_spans);
    assert!(
        headed <= plain * 2 + std::time::Duration::from_millis(300),
        "the heading made the page take {headed:?} against {plain:?}"
    );
}
