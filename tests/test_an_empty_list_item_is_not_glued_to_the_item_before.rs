//! An item with a label and no text (`2.` alone on its line) between two
//! items is read on its own line, not as the tail of the item before it.

mod common;

use common::text_pages::{line, text_pdf};
use pdf_oxide::converters::ConversionOptions;
use pdf_oxide::PdfDocument;

#[test]
fn test_an_empty_list_item_is_not_glued_to_the_item_before() {
    let page = vec![
        line(72.0, 700.0, 11.0, "1. the first item of the list"),
        line(72.0, 686.0, 11.0, "2."),
        line(72.0, 672.0, 11.0, "3. the third item of the list"),
    ];
    let doc = PdfDocument::from_bytes(text_pdf(&[page], &[])).unwrap();
    let md = doc.to_markdown(0, &ConversionOptions::default()).unwrap();
    assert!(
        !md.lines().any(|l| l.contains("first item of the list 2.")),
        "the empty item was glued to the one before: {md:?}"
    );
    assert!(md.lines().any(|l| l.trim_end() == "2."), "{md:?}");
    let html = doc.to_html(0, &ConversionOptions::default()).unwrap();
    assert!(!html.contains("first item of the list 2."), "{html:?}");
}
