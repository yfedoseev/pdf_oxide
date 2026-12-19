//! `extract_spans_with_ocr` makes the page classifier's decision.
//!
//! It used to return the native spans whenever they held 50 bytes, without
//! asking the classifier, so a scan with a hidden text layer of garbage was
//! never recognised while `extract_text_with_ocr` and the auto extractor
//! recognised it. And a hybrid page, native text plus a figure with text,
//! lost its native spans when they were short.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{line, scan_page, Placed, Scripted};
use pdf_oxide::ocr::OcrExtractOptions;
use pdf_oxide::PdfDocument;

/// An invisible (render mode 3) layer of codes WinAnsiEncoding leaves
/// undefined (0x81, 0x8D, 0x8F, 0x90, 0x9D): no Unicode value can be found
/// for them (ISO 32000-1:2008 §9.10.2, Annex D), so it is a hidden layer a
/// recogniser should replace, whatever its length.
const GARBAGE: &str = "BT 3 Tr /F1 10 Tf 72 700 Td \
    (\\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235 \\201\\215\\217\\220\\235) \
    Tj ET\n";

#[test]
fn test_a_scan_with_a_garbage_text_layer_is_recognised_not_returned_as_is() {
    let bytes = scan_page(GARBAGE, &[Placed::upright(1224, 1584, 0.0, 0.0, 612.0, 792.0, 205)]);
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let engine =
        Scripted::new(vec![(205, vec![line("recognised heading", 200.0, 150.0, 1000.0, 230.0)])]);
    let native = doc.extract_spans(0).expect("native");
    assert!(!native.is_empty(), "the page has a native text layer: {native:?}");

    let spans = doc
        .extract_spans_with_recogniser(0, Some(&engine), &OcrExtractOptions::default())
        .expect("spans");
    let text: String = spans
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert_eq!(text, "recognised heading");
    assert_eq!(engine.calls().len(), 1);
}

#[test]
fn test_a_page_with_real_text_and_no_image_never_reaches_the_recogniser() {
    // Guard: a text page is returned as is and the engine is not consulted.
    let native_page = "BT /F1 12 Tf 72 700 Td (A plain paragraph of real text on a page of text.) Tj ET\n\
                       BT /F1 12 Tf 72 680 Td (And a second line that follows the first one.) Tj ET\n";
    let doc = PdfDocument::from_bytes(scan_page(native_page, &[])).expect("open");
    let engine = Scripted::new(vec![]);
    let spans = doc
        .extract_spans_with_recogniser(0, Some(&engine), &OcrExtractOptions::default())
        .expect("spans");
    let texts = |v: &[pdf_oxide::layout::TextSpan]| -> Vec<String> {
        v.iter().map(|s| s.text.clone()).collect()
    };
    assert_eq!(texts(&spans), texts(&doc.extract_spans(0).expect("native")));
    assert!(engine.calls().is_empty());
}

#[test]
fn test_a_short_native_caption_beside_a_figure_keeps_its_spans_and_gains_the_figure_text() {
    let caption = "BT /F1 12 Tf 72 740 Td (Short note on the chart.) Tj ET\n";
    let bytes = scan_page(
        &format!("{caption}{GARBAGE_FREE_FILLER}"),
        &[Placed::upright(1000, 600, 72.0, 300.0, 300.0, 180.0, 201)],
    );
    let doc = PdfDocument::from_bytes(bytes).expect("open");
    let engine =
        Scripted::new(vec![(201, vec![line("Revenue by region", 100.0, 250.0, 700.0, 330.0)])]);
    let spans = doc
        .extract_spans_with_recogniser(0, Some(&engine), &OcrExtractOptions::default())
        .expect("spans");
    let texts: Vec<&str> = spans.iter().map(|s| s.text.as_str()).collect();
    assert!(texts.iter().any(|t| t.contains("Short note on the chart.")), "{texts:?}");
    assert!(texts.contains(&"Revenue by region"), "{texts:?}");
}

/// Enough clean native text to make the page a text page with an image.
const GARBAGE_FREE_FILLER: &str =
    "BT /F1 12 Tf 72 715 Td (The chart below was prepared for the annual review.) Tj ET\n";
