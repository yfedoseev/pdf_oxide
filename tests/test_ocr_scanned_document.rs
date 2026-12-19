//! A scanned book with an OCR layer: a public-domain grammar from
//! Archive.org, 175 pages of page-sized scan images under a text
//! layer.
//!
//! The document is not vendored, so the tests that read it are corpus tests:
//! with the `corpus-tests` feature they find it by name under
//! `PDF_OXIDE_CORPUS` (`tests/common/corpus.rs`) and fail if it is not there;
//! without the feature they are reported as ignored — never a pass that
//! checked nothing.

#![cfg(feature = "ocr")]

#[path = "common/corpus.rs"]
mod corpus;

use pdf_oxide::ocr::OcrConfig;
use pdf_oxide::PdfDocument;

const SCANNED_PDF: &str = "grammar_vulgate.pdf";

fn open() -> PdfDocument {
    PdfDocument::open(corpus::document(SCANNED_PDF)).expect("open the scanned book")
}

#[test]
#[cfg_attr(not(feature = "corpus-tests"), ignore)]
fn test_the_scanned_book_opens_with_all_its_pages() {
    let pages = open().page_count().expect("page count");
    assert_eq!(pages, 175, "the book's pages");
}

/// A scanned page is an image, and this book's carries the text layer the
/// archive's OCR added: both reach the extractor.
#[test]
#[cfg_attr(not(feature = "corpus-tests"), ignore)]
fn test_a_scanned_page_has_its_image_and_its_text_layer() {
    let doc = open();
    let page = 20;
    let images = doc.extract_images(page).expect("extract_images");
    assert!(!images.is_empty(), "page {page} is a scan: an image");
    let text = doc.extract_text(page).expect("extract_text");
    assert!(text.split_whitespace().count() > 50, "page {page} text layer: {text:?}");
}

#[test]
#[cfg_attr(not(feature = "corpus-tests"), ignore)]
fn test_the_first_pages_of_the_scanned_book_extract() {
    let doc = open();
    let chars: usize = (0..10)
        .map(|p| doc.extract_text(p).expect("extract_text").len())
        .sum();
    assert!(chars > 1000, "ten pages of a book yield text, got {chars} bytes");
}

/// The lenient thresholds a degraded historical scan needs are what the
/// builder keeps.
#[test]
fn test_ocr_config_keeps_lenient_thresholds() {
    let config = OcrConfig::builder()
        .det_threshold(0.30)
        .box_threshold(0.45)
        .rec_threshold(0.45)
        .num_threads(4)
        .detect_styles(false)
        .build();
    assert_eq!(config.det_threshold, 0.30);
    assert_eq!(config.box_threshold, 0.45);
    assert_eq!(config.rec_threshold, 0.45);
    assert_eq!(config.num_threads, 4);
    assert!(!config.detect_styles);
}
