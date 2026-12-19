//! A children's novel: a public-domain scanned book from Archive.org, 202 pages of
//! page-sized scan images under the archive's OCR text layer.
//!
//! The book is not vendored, so these are corpus tests: with the
//! `corpus-tests` feature they find it by name under `PDF_OXIDE_CORPUS`
//! (`tests/common/corpus.rs`) and fail if it is not there; without the
//! feature they are reported as ignored — never a pass that checked nothing.

#[path = "common/corpus.rs"]
mod corpus;

use pdf_oxide::PdfDocument;

fn open() -> PdfDocument {
    PdfDocument::open(corpus::document("alice_wonderland.pdf")).expect("open the scanned book")
}

#[test]
#[cfg_attr(not(feature = "corpus-tests"), ignore)]
fn test_the_book_opens_with_all_its_pages() {
    assert_eq!(open().page_count().expect("page count"), 202);
}

/// A scanned page is an image under a text layer, and both reach the
/// extractor.
#[test]
#[cfg_attr(not(feature = "corpus-tests"), ignore)]
fn test_a_scanned_page_has_its_image_and_its_text_layer() {
    let doc = open();
    let page = 10;
    let images = doc.extract_images(page).expect("extract_images");
    assert!(!images.is_empty(), "page {page}: a scan");
    let text = doc.extract_text(page).expect("extract_text");
    assert!(text.split_whitespace().count() > 20, "page {page} text layer: {text:?}");
}

/// The first pages extract in turn — a scanned book once overflowed the
/// stack here — and yield text.
#[test]
#[cfg_attr(not(feature = "corpus-tests"), ignore)]
fn test_the_first_ten_pages_extract() {
    let doc = open();
    let chars: usize = (0..10)
        .map(|p| doc.extract_text(p).expect("extract_text").len())
        .sum();
    assert!(chars > 1000, "ten pages yield text, got {chars} bytes");
}
