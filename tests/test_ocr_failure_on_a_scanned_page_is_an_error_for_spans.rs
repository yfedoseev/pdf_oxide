//! `extract_spans_with_recogniser` on a page the classifier calls scanned:
//! a recogniser that fails is an error to the caller, not a quiet return of
//! the page's own (garbage) spans. A page the classifier calls text is not
//! sent to the recogniser at all, so a failing recogniser cannot hurt it.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{scan_page, Placed};
use image::DynamicImage;
use pdf_oxide::ocr::{ImageOcr, OcrError, OcrExtractOptions, OcrOutput};
use pdf_oxide::PdfDocument;

/// A recogniser that always fails.
struct Failing;

impl ImageOcr for Failing {
    fn ocr_image(&self, _: &DynamicImage) -> Result<OcrOutput, OcrError> {
        Err(OcrError::InferenceError("model not available".to_string()))
    }
}

/// An invisible layer of codes with no Unicode value (WinAnsiEncoding leaves
/// 0x81, 0x8D, 0x8F, 0x90 and 0x9D undefined, §9.10.2): the classifier sends
/// the page to the recogniser.
const GARBAGE: &str = "BT 3 Tr /F1 10 Tf 72 700 Td \
    (\\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235) \
    Tj ET\n";

#[test]
fn test_a_failing_recogniser_on_a_scanned_page_is_an_error() {
    let bytes = scan_page(GARBAGE, &[Placed::upright(1224, 1584, 0.0, 0.0, 612.0, 792.0, 205)]);
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let result =
        doc.extract_spans_with_recogniser(0, Some(&Failing), &OcrExtractOptions::default());
    assert!(result.is_err(), "the failure is reported, not hidden: {result:?}");
}

/// Guard: a text page with a recogniser that would fail never reaches it.
#[test]
fn test_a_failing_recogniser_is_not_asked_about_a_text_page() {
    let native =
        "BT /F1 12 Tf 72 700 Td (A plain paragraph of real text on a page of text.) Tj ET\n\
                  BT /F1 12 Tf 72 680 Td (And a second line that follows the first one.) Tj ET\n";
    let doc = PdfDocument::from_bytes(scan_page(native, &[])).expect("open");
    let spans = doc
        .extract_spans_with_recogniser(0, Some(&Failing), &OcrExtractOptions::default())
        .expect("native spans stand");
    assert!(!spans.is_empty());
}
