//! A build without the `office` feature carries no office converter; asking
//! it for a DOCX, PPTX or XLSX conversion is an unsupported-feature error
//! that names the feature, never an empty result.

#![cfg(not(feature = "office"))]

use pdf_oxide::error::Error;
use pdf_oxide::writer::DocumentBuilder;
use pdf_oxide::PdfDocument;

fn one_page() -> PdfDocument {
    let mut builder = DocumentBuilder::new();
    builder.letter_page().at(72.0, 720.0).text("Hello").done();
    PdfDocument::from_bytes(builder.build().expect("builds")).expect("opens")
}

fn assert_needs_office<T>(what: &str, result: Result<T, Error>) {
    match result {
        Err(Error::Unsupported(reason)) => {
            assert!(reason.contains("office"), "{what}: the error names the feature: {reason}")
        },
        Err(other) => panic!("{what}: expected an unsupported-feature error, got {other:?}"),
        Ok(_) => panic!("{what}: expected an unsupported-feature error, got a conversion"),
    }
}

#[test]
fn test_office_conversion_without_its_feature_is_unsupported() {
    let doc = one_page();
    assert_needs_office("to_docx_bytes", doc.to_docx_bytes());
    assert_needs_office("to_pptx_bytes", doc.to_pptx_bytes());
    assert_needs_office("to_xlsx_bytes", doc.to_xlsx_bytes());
    assert_needs_office("to_docx_bytes_layout", doc.to_docx_bytes_layout());
    let out = std::env::temp_dir().join("office_conversion_without_its_feature.docx");
    assert_needs_office("to_docx", doc.to_docx(&out));
    assert!(!out.exists(), "no file is written");
}
