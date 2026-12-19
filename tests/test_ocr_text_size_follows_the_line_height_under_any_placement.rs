//! The size given to recognised text follows the height of its line as the
//! page shows it, whatever the image's placement: an image drawn turned a
//! quarter has its lines running up the page, and a line that is long must
//! not make the text big.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{line, scan_page, Placed, Scripted};
use pdf_oxide::ocr::{ocr_page_spans, OcrExtractOptions};
use pdf_oxide::PdfDocument;

/// 1000 x 200 samples drawn turned a quarter counter-clockwise: the image's
/// width runs up the page over 600 pt and its height across it over 300 pt.
fn turned_scan() -> PdfDocument {
    let mut image = Placed::upright(1000, 200, 0.0, 0.0, 0.0, 0.0, 99);
    image.cm = [0.0, 600.0, -300.0, 0.0, 400.0, 100.0];
    PdfDocument::from_bytes(scan_page("", &[image])).expect("open")
}

#[test]
fn test_text_in_an_image_drawn_turned_has_the_size_of_its_line_height() {
    // A line 800 samples long and 40 high: 40 / 200 of the image's height,
    // which is 300 pt on the page, so the box is 60 pt thick and the text
    // 45 pt, not the 360 the 480 pt it runs for would give.
    let engine =
        Scripted::new(vec![(99, vec![line("a long turned line", 100.0, 80.0, 900.0, 120.0)])]);
    let spans =
        ocr_page_spans(&turned_scan(), 0, &engine, &OcrExtractOptions::default()).expect("spans");
    assert_eq!(spans.len(), 1);
    assert!((spans[0].font_size - 45.0).abs() < 0.5, "size {}", spans[0].font_size);
    // The line runs up the page: tall and thin.
    assert!(spans[0].bbox.height > spans[0].bbox.width * 4.0, "{:?}", spans[0].bbox);
}

#[test]
fn test_text_in_an_upright_image_keeps_its_size_from_the_line_height() {
    // Guard: 1000 x 200 samples over 500 x 100 pt; a 40 high box is 20 pt.
    let image = Placed::upright(1000, 200, 50.0, 100.0, 500.0, 100.0, 98);
    let doc = PdfDocument::from_bytes(scan_page("", &[image])).expect("open");
    let engine = Scripted::new(vec![(98, vec![line("level", 100.0, 80.0, 900.0, 120.0)])]);
    let spans = ocr_page_spans(&doc, 0, &engine, &OcrExtractOptions::default()).expect("spans");
    assert!((spans[0].font_size - 15.0).abs() < 0.1, "size {}", spans[0].font_size);
}
