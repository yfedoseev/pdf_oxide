//! A CSS length cannot make HTML-to-PDF pagination produce unbounded pages.
//!
//! Pagination gives every page a box reaches its own fragment, so the page
//! count follows from the tallest box. A box's height comes straight from its
//! CSS: `height: 200000000px` asked for about 290 000 A4 pages and got them,
//! `height: 20000000000px` for 29 million, and `3.4e38px` overflowed the page
//! index to `usize::MAX` and pushed pages until memory ran out. The document
//! is refused past a page limit instead, and a length that is not a finite
//! number is dropped as an invalid value.

use pdf_oxide::api::Pdf;

const DEJAVU: &[u8] = include_bytes!("fixtures/fonts/DejaVuSans.ttf");

fn build(css: &str) -> pdf_oxide::Result<Pdf> {
    Pdf::from_html_css("<div>tall</div>", css, DEJAVU.to_vec())
}

#[test]
fn test_a_box_taller_than_the_page_limit_is_refused() {
    let result = build("div { width: 100px; height: 200000000px }");
    assert!(result.is_err(), "a ~290 000-page document was produced");
}

#[test]
fn test_a_height_that_overflows_is_refused() {
    for css in [
        "div { width: 100px; height: 20000000000px }",
        "div { width: 100px; height: 3.4e38px }",
    ] {
        assert!(build(css).is_err(), "{css} was paginated");
    }
}

/// `1e39px` is past f32: the length is not a finite number, so the declaration
/// is invalid and dropped, and the box takes its content's height.
#[test]
fn test_a_length_past_f32_is_dropped() {
    let pdf = build("div { width: 100px; height: 1e39px }").expect("the declaration is dropped");
    let doc = pdf_oxide::PdfDocument::from_bytes(pdf.into_bytes()).unwrap();
    assert_eq!(doc.page_count().unwrap(), 1);
}

/// **The control.** A box a few pages tall paginates.
#[test]
fn test_a_few_pages_tall_paginates() {
    build("div { width: 100px; height: 3000px }").expect("a few pages");
}
