//! The page-level OCR functions take any recogniser, not only the model
//! engine, so their geometry is testable without models.
//!
//! This is a guard for the seam: a scripted recogniser answers in sample
//! coordinates, and `ocr_page_spans` puts the answer on the page through the
//! image's matrix (ISO 32000-1:2008 8.9.4), whatever the scan's resolution.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{line, scan_page, Placed, Scripted};
use pdf_oxide::ocr::{ocr_page_spans, OcrExtractOptions};
use pdf_oxide::PdfDocument;

#[test]
fn test_a_scripted_recogniser_places_text_through_the_image_matrix() {
    // 1000 x 500 samples drawn 500 x 250 pt from (50, 100): 2 samples a point.
    let page = scan_page("", &[Placed::upright(1000, 500, 50.0, 100.0, 500.0, 250.0, 200)]);
    let doc = PdfDocument::from_bytes(page).expect("open");
    let engine = Scripted::new(vec![(200, vec![line("top", 100.0, 50.0, 300.0, 100.0)])]);

    let spans =
        ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default()).expect("recognised");

    assert_eq!(spans.len(), 1);
    let b = spans[0].bbox;
    assert_eq!((b.x, b.y, b.width, b.height), (100.0, 300.0, 100.0, 25.0));
    assert_eq!(engine.calls().len(), 1);
}
