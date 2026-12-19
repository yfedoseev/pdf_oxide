//! `to_markdown_with_ocr` on a page that has its own text is `to_markdown`.
//!
//! The OCR entry point takes the page's native spans when they carry enough
//! text and only reaches for the recogniser on a scanned page. It then handed
//! those spans to the deprecated `converters::MarkdownConverter` — a second
//! markdown writer with no heading detection, no table detection and no
//! structure roles — while `to_markdown` writes through the pipeline
//! converter. The same text layer gave two different documents depending on
//! which method a caller picked, and the OCR one is what a caller reaches for
//! precisely when they do not know whether a page is scanned.
//!
//! A heading over a paragraph shows it: `to_markdown` marks the 24 pt line as
//! a heading, the deprecated writer did not. No OCR engine is needed, since
//! the native text is enough and the recogniser is never consulted.
#![cfg(feature = "ocr")]

mod common;

use pdf_oxide::PdfDocument;

fn page() -> Vec<u8> {
    common::one_page(
        "BT /F1 24 Tf 1 0 0 1 72 700 Tm (Quarterly Report) Tj ET\n\
         BT /F1 11 Tf 1 0 0 1 72 660 Tm (Revenue grew in every region during the quarter.) Tj ET\n\
         BT /F1 11 Tf 1 0 0 1 72 646 Tm (Costs held flat against the previous year.) Tj ET\n",
    )
}

#[test]
fn test_markdown_with_ocr_is_markdown_when_the_page_has_text() {
    let doc = PdfDocument::from_bytes(page()).expect("open");
    let options = Default::default();
    let plain = doc.to_markdown(0, &options).expect("to_markdown");
    let with_ocr = doc
        .to_markdown_with_ocr(0, &options, None, &pdf_oxide::ocr::OcrExtractOptions::default())
        .expect("to_markdown_with_ocr");
    assert!(plain.contains("# Quarterly Report"), "control: {plain}");
    assert_eq!(with_ocr, plain);
}
