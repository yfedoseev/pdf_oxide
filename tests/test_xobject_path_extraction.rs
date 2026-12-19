//! Integration tests for path extraction through Form XObjects.
//!
//! `extract_paths` recurses into Form XObjects and must terminate on every
//! page. The fixture is tracked (`tests/fixtures/TRACKED_PDFS.txt`), so a
//! missing file is a broken checkout and fails loudly rather than skipping.

use pdf_oxide::document::PdfDocument;

const FIXTURE: &str = "tests/fixtures/1008.3918v2.pdf";

fn open_fixture() -> PdfDocument {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    PdfDocument::open(&path).expect("the tracked fixture opens")
}

#[test]
fn test_xobject_path_extraction_no_hang() {
    let doc = open_fixture();
    // Returning at all is the property: a cycle through Form XObjects would
    // never come back.
    let _paths = doc.extract_paths(0).expect("extract_paths on page 0");
}

#[test]
fn test_extract_paths_from_multiple_pages() {
    let doc = open_fixture();
    let page_count = doc.page_count().expect("page_count");
    assert!(page_count >= 2, "premise: a multi-page fixture, got {page_count}");
    for page_idx in 0..page_count.min(3) {
        doc.extract_paths(page_idx)
            .unwrap_or_else(|e| panic!("extract_paths on page {page_idx}: {e}"));
    }
}
