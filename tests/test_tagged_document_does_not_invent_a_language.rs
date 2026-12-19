//! A tagged document declares `/Lang` only when the caller supplied one, and
//! the writer reports the missing language instead of guessing.

use pdf_oxide::writer::{PdfWriter, PdfWriterConfig, WriterWarning};
use pdf_oxide::PdfDocument;

fn tagged(config: PdfWriterConfig) -> (Vec<u8>, Vec<WriterWarning>) {
    let mut writer = PdfWriter::with_config(config);
    writer
        .add_page(595.0, 842.0)
        .add_text("Hallo Welt", 72.0, 700.0, "Helvetica", 12.0);
    writer.finish_with_warnings().expect("finish")
}

#[test]
fn test_tagged_document_without_language_is_refused_not_written_or_guessed() {
    let mut writer = PdfWriter::with_config(PdfWriterConfig::default().tagged_pdf_ua1());
    writer
        .add_page(595.0, 842.0)
        .add_text("Hallo Welt", 72.0, 700.0, "Helvetica", 12.0);
    let err = writer
        .finish()
        .expect_err("a PDF/UA claim needs a language");
    assert!(err.to_string().contains("natural language"), "{err}");
}

#[test]
fn test_tagged_document_with_language_writes_it_without_warning() {
    let (bytes, warnings) = tagged(
        PdfWriterConfig::default()
            .tagged_pdf_ua1()
            .with_language("de-DE"),
    );
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    let catalog = doc.catalog().expect("catalog");
    let lang = catalog.as_dict().unwrap().get("Lang").expect("/Lang");
    assert_eq!(lang.as_string().unwrap(), b"de-DE");
    assert!(warnings.is_empty(), "{warnings:?}");
}

#[test]
fn test_untagged_document_has_no_lang_and_no_warning() {
    let (bytes, warnings) = tagged(PdfWriterConfig::default());
    let doc = PdfDocument::from_bytes(bytes).expect("parse");
    assert!(!doc
        .catalog()
        .unwrap()
        .as_dict()
        .unwrap()
        .contains_key("Lang"));
    assert!(warnings.is_empty());
}

#[test]
fn test_document_builder_pdf_ua_without_language_fails_to_build() {
    use pdf_oxide::writer::{DocumentBuilder, DocumentMetadata};
    let mut builder =
        DocumentBuilder::new().metadata(DocumentMetadata::new().title("T").tagged_pdf_ua1());
    builder.letter_page().at(72.0, 720.0).text("Hello").done();
    let err = builder.build().expect_err("no language");
    assert!(err.to_string().contains("natural language"), "{err}");

    let mut builder = DocumentBuilder::new().metadata(
        DocumentMetadata::new()
            .title("T")
            .tagged_pdf_ua1()
            .language("en"),
    );
    builder.letter_page().at(72.0, 720.0).text("Hello").done();
    assert!(builder.build().is_ok());
}
