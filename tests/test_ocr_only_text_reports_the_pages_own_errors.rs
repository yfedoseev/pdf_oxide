//! Reading a page's text by OCR alone reports the page's own errors: a page
//! index past the end is the error any text read gives, and a recogniser
//! that fails gives its failure. None of them is the OCR backend being
//! unavailable, which a recogniser already built cannot be.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{scan_page, Placed, Scripted};
use pdf_oxide::ocr::{ImageOcr, OcrError, OcrExtractOptions, OcrOutput};
use pdf_oxide::{Error, PdfDocument};

fn scan() -> PdfDocument {
    let page = scan_page("", &[Placed::upright(40, 20, 100.0, 600.0, 200.0, 100.0, 90)]);
    PdfDocument::from_bytes(page).expect("parse")
}

#[test]
fn test_a_page_past_the_end_gives_the_page_error() {
    let doc = scan();
    let engine = Scripted::new(vec![]);
    let ocr = doc.extract_text_ocr_only(5, &engine, OcrExtractOptions::default());
    let text = doc.extract_text(5);
    let (Err(ocr), Err(text)) = (ocr, text) else {
        panic!("a page past the end was read");
    };
    assert!(!matches!(ocr, Error::OcrUnavailable { .. }), "{ocr:?}");
    assert_eq!(ocr.to_string(), text.to_string());
    assert!(engine.calls().is_empty(), "the recogniser was run on no page");
}

struct Failing;

impl ImageOcr for Failing {
    fn ocr_image(&self, _: &image::DynamicImage) -> Result<OcrOutput, OcrError> {
        Err(OcrError::InferenceError("the model gave no output".into()))
    }
}

#[test]
fn test_a_failing_recogniser_gives_its_failure() {
    let doc = scan();
    let result = doc.extract_text_ocr_only(0, &Failing, OcrExtractOptions::default());
    let err = result.expect_err("a failed recognition was read as text");
    assert!(!matches!(err, Error::OcrUnavailable { .. }), "{err:?}");
    assert!(err.to_string().contains("the model gave no output"), "{err}");
}
