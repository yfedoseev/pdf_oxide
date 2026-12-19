//! Integration tests for the `extract_chars` API on a real document.
//!
//! The fixture is tracked (`tests/fixtures/TRACKED_PDFS.txt`), so a missing
//! file is a broken checkout and fails loudly rather than skipping.

use pdf_oxide::document::PdfDocument;

const FIXTURE: &str = "tests/fixtures/1008.3918v2.pdf";

fn open_fixture() -> PdfDocument {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE);
    PdfDocument::open(&path).expect("the tracked fixture opens")
}

#[test]
fn test_extract_chars_character_properties() {
    let doc = open_fixture();
    let chars = doc.extract_chars(0).expect("extract_chars on page 0");

    assert!(!chars.is_empty(), "the first page of the fixture has text");
    assert!(
        chars.iter().any(|c| !c.char.is_whitespace()),
        "the page yields non-whitespace characters"
    );
    for c in &chars {
        assert!(c.bbox.x.is_finite() && c.bbox.y.is_finite(), "{:?} has a finite origin", c.char);
        assert!(
            c.bbox.width >= 0.0 && c.bbox.height >= 0.0,
            "{:?} has a non-negative box",
            c.char
        );
    }
}

#[test]
fn test_extract_chars_bbox_format() {
    let doc = open_fixture();
    let chars = doc.extract_chars(0).expect("extract_chars on page 0");
    let glyph = chars
        .iter()
        .find(|c| c.char.is_alphanumeric())
        .expect("an alphanumeric glyph on the first page");
    // A glyph's box is a Rect in page space: a real width and height.
    assert!(glyph.bbox.width > 0.0, "glyph {:?} has width", glyph.char);
    assert!(glyph.bbox.height > 0.0, "glyph {:?} has height", glyph.char);
}
