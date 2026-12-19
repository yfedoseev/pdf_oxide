//! A hybrid page whose images hold only text the native layer already
//! carries has nothing recovered from OCR: the text is the native text and
//! the page is not reported as OCR-read.
#![cfg(feature = "ocr")]

mod common;

use common::scan::{line, scan_page, Placed, Scripted};
use pdf_oxide::extractors::auto::{AutoExtractor, ExtractSource, RegionKind};
use pdf_oxide::PdfDocument;
use std::sync::Arc;

const NATIVE: &str = "BT /F1 12 Tf 72 740 Td (Quarterly summary of the regional results.) Tj ET\n\
     BT /F1 12 Tf 72 715 Td (As shown above the figures are rounded to the nearest unit.) Tj ET\n\
     BT /F1 12 Tf 72 470 Td (Body text between the two figures continues in this paragraph.) Tj ET\n";

/// The recogniser reads, from the figure, the words of the native line that
/// is drawn over it.
fn page_and_extractor() -> (PdfDocument, AutoExtractor) {
    let bytes = scan_page(NATIVE, &[Placed::upright(1000, 600, 72.0, 612.0, 300.0, 180.0, 201)]);
    let engine = Scripted::new(vec![(
        201,
        vec![line(
            "Quarterly summary of the regional results.",
            0.0,
            128.0,
            780.0,
            178.0,
        )],
    )]);
    (
        PdfDocument::from_bytes(bytes).expect("open"),
        AutoExtractor::new().with_ocr_engine(Arc::new(engine)),
    )
}

#[test]
fn test_a_figure_whose_text_is_already_native_is_not_reported_as_read_by_ocr() {
    let (doc, extractor) = page_and_extractor();
    let page = extractor.extract_page(&doc, 0).expect("page");
    assert_eq!(page.text, doc.extract_text(0).expect("native"));
    assert!(!page.ocr_used, "{page:?}");
    assert!(
        page.regions
            .iter()
            .all(|r| r.source != ExtractSource::Ocr && r.kind != RegionKind::Figure),
        "{:?}",
        page.regions
    );
}
